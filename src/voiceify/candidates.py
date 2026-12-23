"""Verify and publish the exact data and retrieval index used in one candidate release."""

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from google.api_core.exceptions import PreconditionFailed
from google.cloud import storage
from pydantic import BaseModel

from voiceify.config import Settings
from voiceify.datasets import ChatRecord, Example
from voiceify.evaluate import PASSAGE
from voiceify.prompting import build_prompt
from voiceify.rag import VectorIndex
from voiceify.registers import Probe, ProbePrompt
from voiceify.store import read_jsonl


def candidate_root(name: str) -> str:
    """Keep candidate artifacts in a distinct bucket prefix identifiable from a CLI argument."""
    if re.fullmatch(r"[a-z0-9][a-z0-9-]{0,62}", name) is None:
        raise ValueError("candidate must be 1-63 lowercase letters, numbers or hyphens")
    return f"candidates/{name}"


class Manifest(BaseModel, frozen=True):
    """File hashes and corpus counts that identify the approved training data."""

    files: dict[str, str]
    frozen_sources_sha256: str
    train: dict[str, int]
    test: dict[str, int]
    train_docs: int
    train_chunks: int
    test_docs: int
    test_chunks: int
    new_train_docs: int
    probes_post_training_only: list[str]


def _verify_prompt(prompt: str, text: str, eligible: set[str]) -> None:
    """Every displayed exemplar must come verbatim from a permitted training document."""
    passages = PASSAGE.findall(prompt)
    if not set(passages) <= eligible or build_prompt(text, passages) != prompt:
        raise ValueError("prompt contains an invalid exemplar or differs from the shared training template")


def candidate_manifest(
    settings: Settings,
    directory: Path,
    sources: Path,
    probes: Path | None,
) -> Manifest:
    """Check actual chat rows, document splits and evaluation-only probes before uploading anything."""
    ds = directory / "datasets"
    splits: dict[str, list[Example]] = {}
    paths = [directory / "index" / name for name in ("chunks.jsonl", "meta.json", "vectors.npy")]
    for split in ("train", "test"):
        source = ds / f"{split}_examples.jsonl"
        chats = ds / f"{split}.jsonl"
        paths.extend((source, chats))
        examples = read_jsonl(source, Example)
        records = read_jsonl(chats, ChatRecord)
        if not examples or [row.messages for row in examples] != [row.messages for row in records]:
            raise ValueError(f"{split} chat rows must match the examples exactly")
        splits[split] = examples
    train, test = splits["train"], splits["test"]
    all_rows = train + test
    if len({r.id for r in all_rows}) != len(all_rows):
        raise ValueError("training and evaluation IDs must be unique")
    train_links, test_links = {r.link for r in train}, {r.link for r in test}
    if train_links & test_links:
        raise ValueError("training sources also occur in evaluation")
    index = VectorIndex.load(directory / "index")
    originals = {(c.link, c.text) for c in index.chunks}
    if {c.link for c in index.chunks} != train_links or any((r.link, r.target) not in originals for r in train):
        raise ValueError("the index must contain the authentic training targets and only training sources")
    for row in all_rows:
        _verify_prompt(row.prompt, row.neutral, {text for link, text in originals if link != row.link})
    prior_test = read_jsonl(settings.datasets_dir / "test_examples.jsonl", Example)
    if not {(r.id, r.target) for r in prior_test} <= {(r.id, r.target) for r in test}:
        raise ValueError("a frozen historical evaluation example changed or disappeared")
    cases: list[Probe] = []
    rendered = ds / "probe_examples.jsonl"
    if rendered.exists():
        if probes is None or not probes.is_file():
            raise ValueError("supply the source cases to verify post-training probes")
        cases = read_jsonl(probes, Probe)
        prompts = read_jsonl(rendered, ProbePrompt)
        if not cases or [c.id for c in cases] != [p.id for p in prompts] or len({c.id for c in cases}) != len(cases):
            raise ValueError("the rendered probes must correspond one-to-one with the source cases")
        for case, prompt in zip(cases, prompts, strict=True):
            _verify_prompt(prompt.prompt, case.input, {text for _, text in originals})
            if any(case.input in r.prompt or case.input in r.target for r in all_rows):
                raise ValueError(f"probe {case.id} must occur exclusively in post-training generation")
        paths.append(rendered)
    prior_train = read_jsonl(settings.datasets_dir / "train_examples.jsonl", Example)
    return Manifest(
        files={p.relative_to(directory).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)},
        frozen_sources_sha256=hashlib.sha256(sources.read_bytes()).hexdigest(),
        train=dict(Counter(r.style for r in train)),
        test=dict(Counter(r.style for r in test)),
        train_docs=len(train_links),
        test_docs=len(test_links),
        train_chunks=len({r.target for r in train}),
        test_chunks=len({r.target for r in test}),
        new_train_docs=len(train_links - {r.link for r in prior_train}),
        probes_post_training_only=[case.id for case in cases],
    )


def _create_once(blob: storage.Blob, content: bytes) -> None:
    """Permit retries and simultaneous identical publishers, while refusing to replace data."""
    try:
        blob.upload_from_string(content, if_generation_match=0)
    except PreconditionFailed:
        if blob.download_as_bytes() != content:
            raise ValueError(f"existing object differs from the candidate release: {blob.name}") from None


def publish_candidate(settings: Settings, name: str, sources: Path, probes: Path | None) -> str:
    """Claim the name, verify each uploaded file, and publish a completion manifest last."""
    prefix = candidate_root(name)
    directory = settings.artifacts_dir / prefix
    manifest = candidate_manifest(settings, directory, sources, probes)
    payload = json.dumps(manifest.model_dump(), ensure_ascii=False, indent=2, sort_keys=True).encode()
    bucket = storage.Client(project=settings.gcp_project_id).bucket(settings.gcs_bucket)
    published = bucket.blob(f"{prefix}/manifest.json")
    complete = published.exists()
    if complete:
        if Manifest.model_validate_json(published.download_as_bytes()) != manifest:
            raise ValueError(f"candidate {name} already identifies different data")
    else:
        _create_once(bucket.blob(f"{prefix}/freeze-intent.sha256"), hashlib.sha256(payload).hexdigest().encode())
    for relative, expected in manifest.files.items():
        blob = bucket.blob(f"{prefix}/{relative}")
        content = (directory / relative).read_bytes()
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError(f"local candidate file changed during publication: {relative}")
        if not complete or not blob.exists():
            _create_once(blob, content)
        if hashlib.sha256(blob.download_as_bytes()).hexdigest() != expected:
            raise ValueError(f"published candidate file failed SHA-256 verification: {relative}")
    if not complete:
        _create_once(published, payload)
    (directory / "manifest.json").write_bytes(payload + b"\n")
    return f"gs://{bucket.name}/{published.name}"
