"""Copy a completed fine-tune to a regional GCS bucket and verify the checkpoint vLLM will serve."""

import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import typer
from google.api_core.exceptions import PreconditionFailed
from google.cloud import storage
from pydantic import BaseModel

from voiceify.config import Settings


class FileDigest(BaseModel):
    """GCS supplies CRC32C for both ordinary and composite weight shards."""

    name: str
    size: int
    crc32c: str


class Release(BaseModel):
    """The exact serving prefix, its training run, and the checksums verified in both buckets."""

    source: str
    bucket: str
    prefix: str
    alias: str
    files: list[FileDigest]


def inventory(bucket: storage.Bucket, run: str) -> dict[str, storage.Blob]:
    """Reject partial training outputs, missing shard files, and accidental base weights in the serving folder."""
    arguments = json.loads(bucket.blob(f"{run}/DONE").download_as_bytes())
    if not arguments.get("merge") or arguments.get("limit") != 0:
        raise ValueError("Expected a completed, merged full training run")
    for required in (
        "adapter/adapter_model.safetensors",
        "adapter/adapter_config.json",
        "metrics.json",
        "probes.jsonl",
    ):
        if not bucket.blob(f"{run}/{required}").exists():
            raise ValueError(f"Training output is missing {required}")
    prefix = f"{run}/merged/"
    files = {b.name.removeprefix(prefix): b for b in bucket.list_blobs(prefix=prefix) if not b.name.endswith("/")}
    if not {"tokenizer.json", "config.json", "chat_template.jinja"} <= files.keys():
        raise ValueError("Expected model, tokenizer and chat template in the merged directory")
    index = files.get("model.safetensors.index.json")
    expected = set(json.loads(index.download_as_bytes())["weight_map"].values()) if index else {"model.safetensors"}
    actual = {name for name in files if name.endswith(".safetensors")}
    if not expected or actual != expected:
        raise ValueError("The merged weights do not match the shard index")
    return files


def verified_copy(source: storage.Blob, destination: storage.Blob) -> None:
    """Resume safely when another process is publishing the same content or a prior copy stopped early."""
    if not destination.exists():
        token = None
        try:
            while True:
                token, _, _ = destination.rewrite(
                    source, token=token, if_generation_match=0, if_source_generation_match=source.generation
                )
                if token is None:
                    break
        except PreconditionFailed:
            if not destination.exists():
                raise
    destination.reload()
    if (destination.size, destination.crc32c) != (source.size, source.crc32c):
        raise ValueError(f"Checksum or size mismatch for {destination.name}")


def publish(run: str, alias: str, target_bucket: str, report: Path) -> None:
    """Publish RUN (a path within the training bucket) under a checksum-derived prefix."""
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]+", alias) or not re.fullmatch(r"candidates/[a-z0-9_./-]+", run):
        raise ValueError("Expected a model alias and a candidate training run")
    settings = Settings()
    client = storage.Client(project=settings.gcp_project_id)
    source = client.bucket(settings.gcs_bucket)
    target = client.bucket(target_bucket)
    blobs = inventory(source, run)
    files = [FileDigest(name=n, size=b.size, crc32c=b.crc32c) for n, b in sorted(blobs.items())]
    identity = json.dumps([f.model_dump() for f in files], sort_keys=True, separators=(",", ":")).encode()
    prefix = f"releases/{alias}/{hashlib.sha256(identity).hexdigest()}"

    def copy(name: str) -> None:
        verified_copy(blobs[name], target.blob(f"{prefix}/{name}"))

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(copy, blobs))
    actual = {obj.name.removeprefix(prefix + "/") for obj in target.list_blobs(prefix=prefix + "/")}
    if actual != blobs.keys():
        raise ValueError(f"Unexpected files in {prefix}")
    release = Release(source=f"gs://{source.name}/{run}", bucket=target.name, prefix=prefix, alias=alias, files=files)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(release.model_dump_json(indent=2) + "\n")
    typer.echo(f"Verified {len(files)} files at gs://{target.name}/{prefix}")


if __name__ == "__main__":
    typer.run(publish)
