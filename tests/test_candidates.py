from pathlib import Path
from uuid import uuid4

import pytest
from google.cloud import storage

from voiceify.candidates import Manifest, candidate_manifest, publish_candidate
from voiceify.config import Settings
from voiceify.datasets import Example, write_examples
from voiceify.documents import Document
from voiceify.features import Chunk
from voiceify.prompting import build_prompt
from voiceify.rag import FastEmbedder, VectorIndex
from voiceify.registers import Probe, ProbePrompt
from voiceify.store import read_jsonl, write_jsonl

SOURCES = Path("sources.jsonl")
PROBES = Path(__file__).resolve().parents[1] / "data/eval/register_transfer.jsonl"


@pytest.fixture
def candidate(embedder: FastEmbedder, sample_documents: list[Document]) -> tuple[str, Path]:
    name = f"test-{uuid4().hex}"
    directory = Settings().artifacts_dir / "candidates" / name
    write_jsonl(SOURCES, sample_documents)
    docs = sample_documents[:2]
    rows = []
    for i, doc in enumerate(docs):
        excerpt = doc.text.split("\n")[0]
        rows.append(
            Example(
                id=str(i),
                link=doc.link,
                style="plain",
                neutral=excerpt,
                prompt=build_prompt(excerpt, []),
                target=excerpt,
            )
        )
    original = Chunk(id="0", link=rows[0].link, source=docs[0].source, index=0, text=rows[0].target)
    VectorIndex.build([original], embedder, embedder.model_name).save(directory / "index")
    write_examples({"train": rows[:1], "test": rows[1:]}, directory / "datasets")
    write_jsonl(
        directory / "datasets/probe_examples.jsonl",
        [ProbePrompt(id=c.id, prompt=build_prompt(c.input, [original.text])) for c in read_jsonl(PROBES, Probe)],
    )
    return name, directory


def test_rejects_contaminated_prompts_chat_files_and_shared_sources(candidate: tuple[str, Path]) -> None:
    _, directory = candidate
    ds = directory / "datasets"
    train, test = (read_jsonl(ds / f"{split}_examples.jsonl", Example) for split in ("train", "test"))
    assert candidate_manifest(Settings(), directory, SOURCES, PROBES).train_docs == 1
    with pytest.raises(ValueError, match="source cases"):
        candidate_manifest(Settings(), directory, SOURCES, None)
    write_examples({"train": train, "test": [test[0].model_copy(update={"link": train[0].link})]}, ds)
    with pytest.raises(ValueError, match="sources also occur"):
        candidate_manifest(Settings(), directory, SOURCES, PROBES)
    write_examples(
        {
            "train": train,
            "test": [test[0].model_copy(update={"prompt": build_prompt(test[0].neutral, [test[0].target])})],
        },
        ds,
    )
    with pytest.raises(ValueError, match="exemplar"):
        candidate_manifest(Settings(), directory, SOURCES, PROBES)
    write_examples({"train": train, "test": [test[0].model_copy(update={"id": train[0].id})]}, ds)
    with pytest.raises(ValueError, match="unique"):
        candidate_manifest(Settings(), directory, SOURCES, PROBES)
    write_examples({"train": [train[0].model_copy(update={"target": test[0].target})], "test": test}, ds)
    with pytest.raises(ValueError, match="authentic training"):
        candidate_manifest(Settings(), directory, SOURCES, PROBES)
    probe = read_jsonl(PROBES, Probe)[0]
    contaminated = test[0].model_copy(update={"neutral": probe.input, "prompt": build_prompt(probe.input, [])})
    write_examples({"train": train, "test": [contaminated]}, ds)
    with pytest.raises(ValueError, match="exclusively"):
        candidate_manifest(Settings(), directory, SOURCES, PROBES)
    write_examples({"train": train, "test": test}, ds)
    rendered = ds / "probe_examples.jsonl"
    write_jsonl(rendered, [])
    with pytest.raises(ValueError, match="one-to-one"):
        candidate_manifest(Settings(), directory, SOURCES, PROBES)
    rendered.unlink()
    assert candidate_manifest(Settings(), directory, SOURCES, None).probes_post_training_only == []
    write_jsonl(Settings().datasets_dir / "test_examples.jsonl", [contaminated.model_copy(update={"id": "previous"})])
    with pytest.raises(ValueError, match="historical evaluation"):
        candidate_manifest(Settings(), directory, SOURCES, None)
    write_jsonl(ds / "train.jsonl", [])
    with pytest.raises(ValueError, match="chat rows"):
        candidate_manifest(Settings(), directory, SOURCES, PROBES)


@pytest.mark.skip(reason="Live Google Cloud tests are disabled")
def test_real_publish_resumes_matching_partial_upload_and_refuses_different_release(
    candidate: tuple[str, Path],
) -> None:
    settings = Settings()
    name, directory = candidate
    prefix = f"candidates/{name}/"
    bucket = storage.Client(project=settings.gcp_project_id).bucket(settings.gcs_bucket)
    first = "datasets/train.jsonl"
    try:
        blob = bucket.blob(prefix + first)
        blob.upload_from_filename(directory / first, if_generation_match=0)
        result = publish_candidate(settings, name, SOURCES, PROBES)
        assert result.endswith(prefix + "manifest.json")
        assert publish_candidate(settings, name, SOURCES, PROBES) == result
        assert Manifest.model_validate_json(bucket.blob(prefix + "manifest.json").download_as_bytes()) == (
            candidate_manifest(settings, directory, SOURCES, PROBES)
        )
        other = directory / "other-source.jsonl"
        write_jsonl(other, read_jsonl(SOURCES, Document)[:1])
        with pytest.raises(ValueError, match="already identifies different data"):
            publish_candidate(settings, name, other, PROBES)
        assert blob.download_as_bytes() == (directory / first).read_bytes()
    finally:
        for owned in bucket.list_blobs(prefix=prefix):
            owned.delete()
