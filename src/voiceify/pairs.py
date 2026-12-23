"""Stage 4: build (neutral text -> the author's original) training pairs.

The model must learn to rewrite *into* the author's voice, so the original passage is always the
target and an LLM only ever writes the neutral input side. Each chunk is neutralised in several
styles so the model sees varied inputs, not one flavour of plain prose.
"""

import hashlib
import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Literal

import openai
from pydantic import BaseModel

from voiceify.features import Chunk
from voiceify.llm import ChatClient
from voiceify.store import append_jsonl, read_jsonl, write_jsonl

log = logging.getLogger(__name__)

type Split = Literal["train", "test"]

MIN_PAIR_CHARS = 100
LENGTH_RATIO = (0.4, 2.5)
STYLES = {
    "plain": "plain, textbook-like prose",
    "formal": "formal corporate prose, as in a press release",
    "notes": "terse factual notes, one short sentence per idea",
}
NEUTRALISE_PROMPT = """Rewrite the passage below as {style}.
Keep every fact, name, number and claim. Remove all personality: no humour, idioms, emoji, exclamation marks, \
rhetorical questions or first-person flourishes. Do not add information. Return only the rewritten text.

Passage:
{passage}"""
PREAMBLES = ("here is", "here's", "sure", "certainly")


class Pair(BaseModel, frozen=True):
    """One training example, with enough provenance to resume a run and to split without leakage."""

    chunk_id: str
    link: str
    split: Split
    style: str
    neutral: str
    original: str


class PairReport(BaseModel):
    """What a run did: pairs written, pairs already stored, outputs the quality filter rejected, and API failures."""

    generated: int = 0
    skipped: int = 0
    rejected: int = 0
    failed: int = 0


def assign_split(link: str, test_fraction: float) -> Split:
    """Assign a whole document to train or test by hashing its link, so chunks of one article never straddle."""
    bucket = int(hashlib.sha1(link.encode(), usedforsecurity=False).hexdigest(), 16) % 1000
    return "test" if bucket < test_fraction * 1000 else "train"


def is_usable(neutral: str, original: str) -> bool:
    """Reject empty replies, chatty preambles, copies of the original, and wildly different lengths."""
    neutral = neutral.strip()
    if not neutral or neutral.lower().startswith(PREAMBLES) or neutral.lower() == original.strip().lower():
        return False
    low, high = LENGTH_RATIO
    return low <= len(neutral) / len(original) <= high


def generate_pairs(
    chunks: list[Chunk],
    client: ChatClient,
    store: Path,
    test_fraction: float,
    styles: dict[str, str] | None = None,
    workers: int = 8,
    on_pair: Callable[[Pair], None] | None = None,
    prompt_template: str = NEUTRALISE_PROMPT,
    source_texts: dict[str, str] | None = None,
) -> PairReport:
    """Neutralise each chunk in each style and append usable pairs to ``store``.

    Pairs already in the store (same chunk and style) are skipped, so an interrupted run resumes
    without paying for finished work. A rejected or failed call is counted and the run continues;
    only an authentication error aborts, because every remaining call would fail the same way.
    """
    styles = styles or STYLES
    current = {chunk.id: chunk.text for chunk in chunks}
    stored = read_jsonl(store, Pair)
    fresh = [pair for pair in stored if current.get(pair.chunk_id, pair.original) == pair.original]
    if len(fresh) < len(stored):
        log.info("Dropping %d pairs whose chunk text changed since they were generated", len(stored) - len(fresh))
        write_jsonl(store, fresh)
    done = {(pair.chunk_id, pair.style) for pair in fresh}
    report = PairReport()
    jobs = []
    for chunk in chunks:
        if len(chunk.text) < MIN_PAIR_CHARS:
            continue
        for style in styles:
            if (chunk.id, style) in done:
                report.skipped += 1
            else:
                jobs.append((chunk, style))

    def neutralise(chunk: Chunk, style: str) -> str:
        source = (source_texts or {}).get(chunk.id, chunk.text)
        prompt = prompt_template.format(style=styles[style], passage=source)
        return client.complete("You rewrite text precisely and follow instructions exactly.", prompt, temperature=0.3)

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(neutralise, chunk, style): (chunk, style) for chunk, style in jobs}
        try:
            for future in as_completed(futures):
                chunk, style = futures[future]
                try:
                    neutral = future.result().strip()
                except openai.AuthenticationError:
                    raise
                except openai.OpenAIError as error:
                    log.warning("Failed %s/%s: %s", chunk.id, style, error)
                    report.failed += 1
                    continue
                if not is_usable(neutral, chunk.text):
                    log.warning("Rejected %s/%s: unusable output (%d chars)", chunk.id, style, len(neutral))
                    report.rejected += 1
                    continue
                pair = Pair(
                    chunk_id=chunk.id,
                    link=chunk.link,
                    split=assign_split(chunk.link, test_fraction),
                    style=style,
                    neutral=neutral,
                    original=chunk.text,
                )
                append_jsonl(store, [pair])
                report.generated += 1
                if on_pair:
                    on_pair(pair)
        except openai.AuthenticationError:
            executor.shutdown(wait=True, cancel_futures=True)
            raise
    return report
