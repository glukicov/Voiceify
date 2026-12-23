from pathlib import Path

from typer.testing import CliRunner

from voiceify.cli import app
from voiceify.config import Settings
from voiceify.datasets import Example
from voiceify.documents import Document
from voiceify.features import Chunk, clean_text
from voiceify.llm import MetaChat
from voiceify.pairs import Pair, assign_split
from voiceify.rag import VectorIndex
from voiceify.registers import (
    Probe,
    ProbePrompt,
    additional_chunks,
    audit_inputs,
    register_mix,
    usable_target,
    wording_overlap,
)
from voiceify.store import read_jsonl, write_jsonl

LINK = "https://example.org/posts/radio-exam"
ORIGINAL = "Passing the amateur radio exam is a great way to prove your knowledge of antennas and wavelengths."
ALT = "reckon you know your aerials? theres an amateur radio exam, pass it and nobody can say you dont"


def pair(style: str, alternate: str, *, split: str = "train", chunk: str = "chunk") -> Pair:
    return Pair.model_validate(
        {"chunk_id": chunk, "link": LINK, "split": split, "style": style, "neutral": alternate, "original": ORIGINAL}
    )


def test_edit_filter_rejects_punctuation_only_and_stale_sources_but_preserves_all_holdouts() -> None:
    base = pair("plain", "An examination can demonstrate radio knowledge.")
    formal = base.model_copy(update={"style": "formal"})
    heldout = pair("notes", ALT, split="test", chunk="held")
    mixed = register_mix(
        [base, formal, heldout],
        [
            pair("forum", ALT),
            pair("chat", ORIGINAL.swapcase() + "!!"),
            pair("dictation", ALT).model_copy(update={"original": "a superseded source"}),
            pair("chat", ALT, split="test"),
        ],
    )
    assert len(mixed) == 3
    assert heldout in mixed
    assert pair("forum", ALT) in mixed
    assert sum(row.style in ("plain", "formal") for row in mixed) == 1
    assert wording_overlap(ORIGINAL, ORIGINAL.upper() + "!!") == 1


def test_excludes_mirrored_original_in_new_source() -> None:
    existing = Chunk(id="old", index=0, link=LINK, source="medium", text=ORIGINAL)
    mirror = Document(source="web", link="https://example.org/mirror", author="Ada", text=ORIGINAL)
    newer = mirror.model_copy(update={"link": "https://example.org/new", "text": ALT})
    assert [item.link for item in additional_chunks([existing], [mirror, newer], Settings())] == [newer.link]


def test_sampled_links_keep_evenly_spaced_passages_of_a_long_document() -> None:
    link = "https://example.org/thesis.pdf"
    paragraphs = [" ".join(f"section{i}word{j}" for j in range(40)) for i in range(20)]
    document = Document(source="web", link=link, author="Ada", text="\n\n".join(paragraphs))
    everything = additional_chunks([], [document], Settings())
    sampled = additional_chunks([], [document], Settings(sampled_links=frozenset({link}), sampled_link_chunks=3))
    assert [c.index for c in sampled] == [0, round((len(everything) - 1) / 2), len(everything) - 1]


def test_excluded_links_and_capture_debris_are_not_targets() -> None:
    chunk = Chunk(id="a", index=0, link=LINK, source="web", text=ORIGINAL)
    assert usable_target(chunk)
    assert not usable_target(chunk, frozenset({LINK}))
    assert not usable_target(chunk.model_copy(update={"text": "Photo by someone on Unsplash"}))


def test_real_fact_judge_accepts_equivalence_and_rejects_reverse_claim(meta_chat: MetaChat) -> None:
    good = pair("forum", ALT)
    bad = pair("dictation", "The amateur radio exam proves that a candidate knows absolutely nothing about antennas.")
    cache = Path("audit.jsonl")
    model = Settings().meta_judge_model_id
    assert audit_inputs([good, bad], meta_chat, model, cache) == [good]
    assert audit_inputs([bad, good], meta_chat, model, cache) == [good]
    assert cache.is_file()


def test_cli_builds_an_isolated_register_dataset_from_attributed_sources(
    meta_env: None, sample_documents: list[Document]
) -> None:
    settings = Settings()
    root = Path(__file__).resolve().parents[1]
    original = "Introducing the shed radio project 🥁"
    held = Chunk(id="held", link="https://x.com/ada/status/1", text=original, index=0, source="x")
    write_jsonl(settings.chunks_path, [held])
    write_jsonl(
        settings.pairs_path,
        [
            Pair(
                chunk_id=held.id,
                link=held.link,
                split="test",
                style="plain",
                neutral="The shed radio project is introduced.",
                original=original,
            )
        ],
    )
    source = next(d for d in sample_documents if assign_split(d.link, settings.test_fraction) == "train")
    write_jsonl(Path("additions.jsonl"), [source])
    cases = root / "data/eval/register_transfer.jsonl"
    directory = Path("candidate")
    result = CliRunner().invoke(
        app, ["register-datasets", str(directory), "--documents", "additions.jsonl", "--probes", str(cases)]
    )
    assert result.exit_code == 0, result.exception
    train = read_jsonl(directory / "datasets/train_examples.jsonl", Example)
    test = read_jsonl(directory / "datasets/test_examples.jsonl", Example)
    assert {r.link for r in train} == {source.link}
    assert {r.target for r in train} == {clean_text(source.text)}
    assert [r.target for r in test] == [original]
    assert original not in train[0].prompt
    assert {c.link for c in VectorIndex.load(directory / "index").chunks} == {source.link}
    probes = read_jsonl(directory / "datasets/probe_examples.jsonl", ProbePrompt)
    assert [r.id for r in probes] == [c.id for c in read_jsonl(cases, Probe)]
    assert all(clean_text(source.text) in r.prompt for r in probes)
