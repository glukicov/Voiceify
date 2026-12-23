from pathlib import Path
from uuid import uuid4

import pytest
from google.cloud import storage
from scripts.publish_weights import publish, verified_copy

from voiceify.config import Settings


@pytest.mark.skip(reason="Live Google Cloud tests are disabled")
def test_ready_weight_copy_is_idempotent_and_detects_a_different_target() -> None:
    settings = Settings()
    bucket = storage.Client(project=settings.gcp_project_id).bucket(settings.gcs_bucket)
    prefix = f"tests/publish-weights/{uuid4().hex}"
    source = bucket.blob(f"{prefix}/source.json")
    target = bucket.blob(f"{prefix}/target.json")
    manifest = Path("manifest.json")
    manifest.write_text('{"files": {}}')
    try:
        source.upload_from_filename(manifest, if_generation_match=0)
        source.reload()
        verified_copy(source, target)
        generation = target.generation
        verified_copy(source, target)
        assert target.generation == generation
        assert target.download_as_bytes() == manifest.read_bytes()
        target.upload_from_string("previous diagnostic", if_generation_match=target.generation)
        with pytest.raises(ValueError, match="Checksum or size mismatch"):
            verified_copy(source, target)
        assert target.download_as_bytes() == b"previous diagnostic"
    finally:
        for blob in bucket.list_blobs(prefix=prefix):
            blob.delete()


def test_weight_publication_rejects_unversioned_source(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="candidate training run"):
        publish("runs/default", "tuned", "bucket", tmp_path / "manifest.json")
