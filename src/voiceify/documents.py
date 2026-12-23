"""The record type every stage after scraping consumes, and its JSONL store."""

from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from voiceify.store import append_jsonl, read_jsonl

type Source = Literal["medium", "linkedin", "github", "x", "web"]


class Document(BaseModel, frozen=True):
    """One piece of the author's writing, reduced to plain text.

    Source-specific structure (HTML, JSON-LD, oEmbed) is thrown away at the crawler boundary so that
    cleaning, chunking and dataset generation never need to know where a text came from.
    """

    source: Source
    link: str
    title: str | None = None
    text: str = Field(min_length=1)
    author: str
    scraped_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


def read_documents(path: Path) -> list[Document]:
    """Load every document in a JSONL file; a missing file is an empty store, not an error."""
    return read_jsonl(path, Document)


def append_documents(path: Path, documents: Iterable[Document]) -> None:
    """Append documents to a JSONL file, creating it and its parent directory on first use."""
    append_jsonl(path, documents)
