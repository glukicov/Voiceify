from uuid import uuid4

import pytest
from google.cloud import storage

from voiceify.config import Settings
from voiceify.gpu import (
    JOBS_DIR,
    candidate_paths,
    create_vm_command,
    model_slug,
    pull_run,
    run_prefix,
    submit_training,
    train_args,
)


def test_model_slug_is_lowercase_and_drops_the_org() -> None:
    assert model_slug("google/gemma-4-E4B-it") == "gemma-4-e4b-it"
    assert model_slug("plain-name") == "plain-name"


def test_smoke_runs_never_share_a_prefix_with_real_runs() -> None:
    assert run_prefix("google/gemma-4-12B-it", smoke=False) == "runs/gemma-4-12b-it"
    assert run_prefix("google/gemma-4-12B-it", smoke=True) == "runs/gemma-4-12b-it-smoke"


def test_a_smoke_run_skips_the_merge() -> None:
    assert train_args("m", limit=6, epochs=1) == ["--model=m", "--epochs=1", "--limit=6", "--no-merge"]
    assert train_args("m", limit=0, epochs=3) == ["--model=m", "--epochs=3", "--limit=0"]


def test_the_vm_has_one_l4_deletes_itself_and_carries_the_job_metadata() -> None:
    settings = Settings()
    command = create_vm_command(settings, "vm", "us-west1-a", {"bucket": "b", "train-args": "--limit=0"})
    assert command[:5] == ["gcloud", "compute", "instances", "create", "vm"]
    assert "--accelerator=type=nvidia-l4,count=1" in command
    assert f"--max-run-duration={settings.gpu_max_run_hours}h" in command
    assert "--instance-termination-action=DELETE" in command
    assert "--zone=us-west1-a" in command
    assert f"--service-account=voiceify-trainer@{settings.gcp_project_id}.iam.gserviceaccount.com" in command
    assert f"--project={settings.gcp_project_id}" in command
    assert "--metadata=bucket=b,train-args=--limit=0" in command
    assert f"--metadata-from-file=startup-script={JOBS_DIR / 'vm_startup.sh'}" in command
    assert (JOBS_DIR / "vm_startup.sh").is_file()
    assert (JOBS_DIR / "train.py").is_file()


@pytest.mark.skip(reason="Live Google Cloud tests are disabled")
def test_a_launch_error_that_is_not_a_stockout_stops_the_zone_search(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_GPU_ZONES", '["nowhere-1-a", "us-central1-a"]')
    with pytest.raises(RuntimeError, match="nowhere-1-a"):
        submit_training(Settings(), "google/gemma-4-E4B-it", limit=1)


def test_candidate_keeps_all_inputs_and_outputs_separate() -> None:
    assert candidate_paths("google/gemma-4-E4B-it", False, "my-voice") == (
        "candidates/my-voice/datasets",
        "candidates/my-voice/runs/gemma-4-e4b-it",
    )
    assert candidate_paths("m", True, None) == ("datasets", "runs/m-smoke")
    with pytest.raises(ValueError, match="candidate"):
        candidate_paths("m", False, "../datasets")


@pytest.mark.skip(reason="Live Google Cloud tests are disabled")
def test_partial_job_markers_never_hide_the_latest_completed_candidate() -> None:
    settings = Settings()
    name = f"test-{uuid4().hex}"
    _, prefix = candidate_paths("m", False, name)
    bucket = storage.Client(project=settings.gcp_project_id).bucket(settings.gcs_bucket)
    try:
        bucket.blob(f"{prefix}/latest/fit/DONE").upload_from_string('{"merge":false}', if_generation_match=0)
        with pytest.raises(ValueError, match="no completed training"):
            pull_run(settings, "m", candidate=name)
        bucket.blob(f"{prefix}/earlier/DONE").upload_from_string('{"merge":true}', if_generation_match=0)
        result = pull_run(settings, "m", candidate=name)
        assert result.name == "earlier"
        assert (result / "DONE").read_text() == '{"merge":true}'
    finally:
        for item in bucket.list_blobs(prefix=prefix + "/"):
            item.delete()
