"""Stage 5: turn pairs into chat-format training and test sets, with retrieved style exemplars in every prompt.

Exemplars never come from a test document, for train or test prompts alike, so the held-out documents
stay unseen until the model is asked to reproduce them. A pair never retrieves its own document either,
or the "exemplar" would be the answer.
"""

from pathlib import Path

from pydantic import BaseModel

from voiceify.pairs import Pair
from voiceify.prompting import build_prompt
from voiceify.rag import Embedder, VectorIndex
from voiceify.store import write_jsonl

EXEMPLARS_PER_PROMPT = 2


class Example(BaseModel, frozen=True):
    """One chat example plus the provenance the blind test needs to group and reveal results."""

    id: str
    link: str
    style: str
    neutral: str
    prompt: str
    target: str

    @property
    def messages(self) -> list[dict[str, str]]:
        """User prompt in, the author's original out."""
        return [{"role": "user", "content": self.prompt}, {"role": "assistant", "content": self.target}]


class ChatRecord(BaseModel, frozen=True):
    """What the training job reads: just the messages, the format TRL's SFTTrainer expects."""

    messages: list[dict[str, str]]


def build_examples(
    pairs: list[Pair], index: VectorIndex, embedder: Embedder, k: int = EXEMPLARS_PER_PROMPT
) -> dict[str, list[Example]]:
    """Split pairs into train and test examples, each prompt carrying ``k`` retrieved exemplars."""
    test_links = frozenset(pair.link for pair in pairs if pair.split == "test")
    examples: dict[str, list[Example]] = {"train": [], "test": []}
    for pair in pairs:
        query = embedder.embed_query(pair.neutral)
        hits = index.search(query, k, exclude_links=test_links | {pair.link})
        examples[pair.split].append(
            Example(
                id=f"{pair.chunk_id}-{pair.style}",
                link=pair.link,
                style=pair.style,
                neutral=pair.neutral,
                prompt=build_prompt(pair.neutral, [chunk.text for chunk, _ in hits]),
                target=pair.original,
            )
        )
    return examples


def write_examples(examples: dict[str, list[Example]], directory: Path) -> None:
    """Write ``{split}.jsonl`` for training (messages only) and ``{split}_examples.jsonl`` with provenance."""
    for split, items in examples.items():
        write_jsonl(directory / f"{split}.jsonl", [ChatRecord(messages=example.messages) for example in items])
        write_jsonl(directory / f"{split}_examples.jsonl", items)
