import json
from pathlib import Path

import pytest

from voiceify.datasets import ChatRecord, Example, build_examples, write_examples
from voiceify.features import Chunk
from voiceify.pairs import Pair, Split
from voiceify.rag import FastEmbedder, VectorIndex
from voiceify.store import read_jsonl

RADIO = "https://a.test/radio"
GPU = "https://a.test/gpu"
BIKE = "https://a.test/bike"
HELD_OUT = "https://a.test/held-out"

TEXTS = {
    RADIO: "I passed the amateur radio exam 🎉 My trick: learn the band plan first, then guess with confidence.",
    GPU: "Building my own GPU box for deep learning was cheaper than the cloud, if you ignore my weekends.",
    BIKE: "Planned a cycling route around the reservoir with an app. It got the hills right and the cafés wrong.",
    HELD_OUT: "Radio licence tips: practise the wavelength formula until you can do it on a napkin.",
}


@pytest.fixture(scope="module")
def index(embedder: FastEmbedder) -> VectorIndex:
    chunks = [
        Chunk(id=f"c{i}", link=link, source="web", index=0, text=text) for i, (link, text) in enumerate(TEXTS.items())
    ]
    return VectorIndex.build(chunks, embedder, embedder.model_name)


def pair(link: str, split: Split, neutral: str) -> Pair:
    return Pair(
        chunk_id=link.rsplit("/", 1)[-1], link=link, split=split, style="plain", neutral=neutral, original=TEXTS[link]
    )


PAIRS = [
    pair(RADIO, "train", "The author passed the amateur radio exam after learning the band plan first."),
    pair(GPU, "train", "The author built a GPU computer for deep learning, which cost less than cloud services."),
    pair(HELD_OUT, "test", "Practising the wavelength formula helps with the radio licence exam."),
]


def exemplars(example: Example) -> str:
    return example.prompt.split("Text to rewrite:")[0]


def test_exemplars_never_come_from_test_documents_or_the_pair_itself(
    index: VectorIndex, embedder: FastEmbedder
) -> None:
    examples = build_examples(PAIRS, index, embedder, k=2)
    assert [e.id for e in examples["train"]] == ["radio-plain", "gpu-plain"]
    assert [e.id for e in examples["test"]] == ["held-out-plain"]
    for example in examples["train"] + examples["test"]:
        shown = exemplars(example)
        assert example.target not in shown
        assert TEXTS[HELD_OUT] not in shown
        assert shown.count("<passage>") == 2
        assert example.neutral in example.prompt


def test_the_held_out_radio_text_retrieves_the_radio_exemplar_first(index: VectorIndex, embedder: FastEmbedder) -> None:
    (held_out,) = build_examples(PAIRS, index, embedder, k=1)["test"]
    assert TEXTS[RADIO] in exemplars(held_out)


def test_messages_put_the_prompt_in_and_the_original_out(index: VectorIndex, embedder: FastEmbedder) -> None:
    example = build_examples(PAIRS[:1], index, embedder)["train"][0]
    assert example.messages == [
        {"role": "user", "content": example.prompt},
        {"role": "assistant", "content": TEXTS[RADIO]},
    ]


def test_write_examples_writes_training_and_provenance_files(index: VectorIndex, embedder: FastEmbedder) -> None:
    directory = Path("artifacts/datasets")
    write_examples(build_examples(PAIRS, index, embedder), directory)
    assert sorted(p.name for p in directory.iterdir()) == [
        "test.jsonl",
        "test_examples.jsonl",
        "train.jsonl",
        "train_examples.jsonl",
    ]
    train = read_jsonl(directory / "train.jsonl", ChatRecord)
    assert len(train) == 2
    assert set(json.loads((directory / "train.jsonl").read_text().splitlines()[0])) == {"messages"}
    assert [e.link for e in read_jsonl(directory / "test_examples.jsonl", Example)] == [HELD_OUT]
