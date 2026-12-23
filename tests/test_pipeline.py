import json
import uuid
from pathlib import Path

import pytest
from google.cloud import storage

from voiceify.config import Settings
from voiceify.datasets import ChatRecord
from voiceify.documents import read_documents
from voiceify.pipeline import (
    Counts,
    datasets_step,
    features_step,
    index_step,
    pairs_step,
    scrape_step,
    upload_tree,
)
from voiceify.store import read_jsonl

LINK = "https://example.org/posts/backup-story"
PASSAGE = (
    "I had backups. I want that on the record. Every night at 2am a little script copied my photos to another disk "
    'and wrote "done" in a log file, and every so often I\'d look at the log and feel like a responsible adult. '
    "Then the main disk died, and all 4,000 files turned out to be zero bytes 😅"
)


@pytest.fixture
def tiny_corpus(monkeypatch: pytest.MonkeyPatch) -> None:
    """One passage as a manual article, so the whole chain costs three Meta calls."""
    Path("manual").mkdir()
    Path("manual/backups.md").write_text(f"---\nlink: {LINK}\ntitle: My backups\n---\n{PASSAGE}\n")
    Path("seeds.json").write_text(json.dumps({"user_full_name": "Ada", "links": {"web": [LINK]}}))
    monkeypatch.setenv("APP_SEED_LINKS", "seeds.json")
    monkeypatch.setenv("APP_MANUAL_DIR", "manual")
    monkeypatch.setenv("APP_TEST_FRACTION", "0")


def test_steps_chain_from_seed_file_to_datasets(tiny_corpus: None, meta_env: None) -> None:
    scraped = scrape_step.entrypoint()
    assert scraped.scraped == [LINK]
    chunked = features_step.entrypoint(scraped)
    assert chunked == Counts(items=1)
    assert index_step.entrypoint(chunked) == Counts(items=1)
    paired = pairs_step.entrypoint(Counts(items=1))
    assert paired.generated + paired.rejected + paired.failed == 3
    built = datasets_step.entrypoint(paired)
    assert built.items == paired.generated
    settings = Settings()
    assert read_documents(settings.documents_path)[0].text == PASSAGE
    assert len(read_jsonl(settings.datasets_dir / "train.jsonl", ChatRecord)) == paired.generated


@pytest.mark.skip(reason="Live Google Cloud tests are disabled")
def test_upload_tree_copies_every_file_under_a_prefix() -> None:
    settings = Settings()
    Path("tree/sub").mkdir(parents=True)
    Path("tree/a.txt").write_text("a")
    Path("tree/sub/b.txt").write_text("b")
    prefix = f"tests/{uuid.uuid4().hex}"
    bucket = storage.Client(project=settings.gcp_project_id).bucket(settings.gcs_bucket)
    try:
        assert upload_tree(settings, Path("tree"), prefix) == 2
        names = sorted(blob.name.removeprefix(prefix) for blob in bucket.list_blobs(prefix=prefix))
        assert names == ["/a.txt", "/sub/b.txt"]
    finally:
        for blob in bucket.list_blobs(prefix=prefix):
            blob.delete()
