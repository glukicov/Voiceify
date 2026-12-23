"""Stage 6: run ``jobs/train.py`` on a throwaway L4 VM and fetch what it wrote.

Vertex AI custom jobs would be the managed choice, but its L4 quota is separate from Compute Engine's and
starts at 0. So each run is a Compute Engine VM booted from a Deep Learning VM image (which brings the
NVIDIA driver): its startup script (``jobs/vm_startup.sh``) installs the pinned stack with uv, runs the
script, uploads the outputs to the bucket and deletes the VM. ``--max-run-duration`` deletes it anyway if
the script hangs, so a bug costs at most a few GPU hours rather than a month.
"""

import json
import logging
import re
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from google.cloud import storage

from voiceify.candidates import candidate_root
from voiceify.config import Settings

log = logging.getLogger(__name__)

JOBS_DIR = Path(__file__).resolve().parents[2] / "jobs"
JOB_FILES = ("train.py", "requirements.txt")
RUN_FILES = (
    "base.jsonl",
    "finetuned.jsonl",
    "probes.jsonl",
    "metrics.json",
    "train.log",
    "preference_provenance.json",
    "preferences.jsonl",
    "DONE",
)
STOCKOUT = "ZONE_RESOURCE_POOL_EXHAUSTED"


class GpuUnavailableError(RuntimeError):
    """No zone in the region had an L4 free when asked."""


def model_slug(model_id: str) -> str:
    """``google/gemma-4-E4B-it`` -> ``gemma-4-e4b-it``: safe in bucket paths, VM names and labels."""
    return model_id.rsplit("/", 1)[-1].lower()


def run_prefix(model_id: str, smoke: bool) -> str:
    """Where one model's outputs live in the bucket; smoke runs never overwrite a real run."""
    return f"runs/{model_slug(model_id)}{'-smoke' if smoke else ''}"


def candidate_paths(model_id: str, smoke: bool, candidate: str | None) -> tuple[str, str]:
    """Separate candidate data and weights from previous runs while retaining legacy paths."""
    if candidate is None:
        return "datasets", run_prefix(model_id, smoke)
    prefix = candidate_root(candidate)
    return f"{prefix}/datasets", f"{prefix}/{run_prefix(model_id, smoke)}"


def train_args(model_id: str, limit: int, epochs: float) -> list[str]:
    """Arguments for ``train.py``; a smoke run (``limit`` > 0) skips the slow CPU merge."""
    args = [f"--model={model_id}", f"--epochs={epochs}", f"--limit={limit}"]
    return [*args, "--no-merge"] if limit else args


def create_vm_command(settings: Settings, name: str, zone: str, metadata: dict[str, str]) -> list[str]:
    """The ``gcloud compute instances create`` call for one self-deleting training VM."""
    return [
        "gcloud",
        "compute",
        "instances",
        "create",
        name,
        f"--project={settings.gcp_project_id}",
        f"--zone={zone}",
        f"--machine-type={settings.gpu_machine_type}",
        "--accelerator=type=nvidia-l4,count=1",
        "--maintenance-policy=TERMINATE",
        f"--image-family={settings.gpu_image_family}",
        "--image-project=deeplearning-platform-release",
        "--boot-disk-size=200GB",
        "--boot-disk-type=pd-ssd",
        f"--service-account=voiceify-trainer@{settings.gcp_project_id}.iam.gserviceaccount.com",
        "--scopes=cloud-platform",
        f"--max-run-duration={settings.gpu_max_run_hours}h",
        "--instance-termination-action=DELETE",
        "--labels=app=voiceify",
        f"--metadata-from-file=startup-script={JOBS_DIR / 'vm_startup.sh'}",
        "--metadata=" + ",".join(f"{key}={value}" for key, value in metadata.items()),
        "--format=json",
    ]


def submit_training(
    settings: Settings,
    model_id: str,
    limit: int = 0,
    epochs: float = 2,
    *,
    candidate: str | None = None,
    preference_from: str | None = None,
) -> str:
    """Upload the job files and boot a training VM in the first zone with a free L4; returns the VM name."""
    dataset, run = candidate_paths(model_id, limit > 0, candidate)
    stamp = f"{datetime.now(UTC):%Y%m%d-%H%M%S-%f}"
    job = f"jobs/{stamp}"
    bucket = storage.Client(project=settings.gcp_project_id).bucket(settings.gcs_bucket)
    parent_run = None
    if preference_from is not None:
        if not candidate or limit or re.fullmatch(r"\d{8}-\d{6}-\d{6}", preference_from) is None:
            raise ValueError("preference training needs a named candidate and a complete timestamped SFT run")
        parent_run = f"{run}/{preference_from}"
        parent = bucket.blob(f"{parent_run}/DONE")
        if not parent.exists() or json.loads(parent.download_as_bytes()).get("model") != model_id:
            raise ValueError("the parent SFT adapter must be complete and match the base model")
        run += "-dpo"
    if candidate:
        marker = bucket.blob(f"{candidate_root(candidate)}/manifest.json")
        if not marker.exists():
            raise ValueError(f"publish candidate {candidate} before starting its training VM")
        run = f"{run}/{stamp}"
        log.info("Candidate outputs will be written to gs://%s/%s", settings.gcs_bucket, run)
    files = (*JOB_FILES, "preference.py", "preferences.py") if parent_run else JOB_FILES
    for file in files:
        bucket.blob(f"{job}/{file}").upload_from_filename(JOBS_DIR / file)
    name = f"voiceify-{model_slug(model_id).replace('.', '-')}-{stamp}"
    metadata = {
        "bucket": settings.gcs_bucket,
        "job": job,
        "run": run,
        "dataset": dataset,
        "train-args": " ".join(train_args(model_id, limit, epochs)),
    }
    if parent_run:
        metadata["parent-run"] = parent_run
        metadata["train-args"] += " --learning-rate=0.000025"
    for zone in settings.gpu_zones:
        result = subprocess.run(  # noqa: S603
            create_vm_command(settings, name, zone, metadata), capture_output=True, text=True, check=False
        )
        if result.returncode == 0:
            log.info("Started %s in %s: %s", name, zone, json.loads(result.stdout)[0]["status"])
            return name
        if STOCKOUT not in result.stderr and "does not have enough resources" not in result.stderr:
            raise RuntimeError(result.stderr.strip())
        log.warning("No L4 free in %s, trying the next zone", zone)
    raise GpuUnavailableError(f"no L4 free in any of {', '.join(settings.gpu_zones)}")


def pull_run(
    settings: Settings, model_id: str, smoke: bool = False, *, candidate: str | None = None, preference: bool = False
) -> Path:
    """Download a run's generations, metrics and log (not its weights) into ``runs_dir``."""
    _, prefix = candidate_paths(model_id, smoke, candidate)
    if preference:
        if smoke or not candidate:
            raise ValueError("preference runs require a named candidate and a full fit")
        prefix += "-dpo"
    bucket = storage.Client(project=settings.gcp_project_id).bucket(settings.gcs_bucket)
    if candidate:
        completed = [
            blob.name.removesuffix("/DONE")
            for blob in bucket.list_blobs(prefix=f"{prefix}/")
            if blob.name.endswith("/DONE") and len(blob.name.removeprefix(f"{prefix}/").split("/")) == 2
        ]
        if not completed:
            raise ValueError(f"no completed training attempt under {prefix}")
        prefix = max(completed)
    target = settings.artifacts_dir / prefix
    target.mkdir(parents=True, exist_ok=True)
    for name in RUN_FILES:
        blob = bucket.blob(f"{prefix}/{name}")
        if blob.exists():
            blob.download_to_filename(target / name)
    return target
