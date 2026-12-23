"""Stage 2: clean documents and cut them into passage-sized chunks.

The handbook's cleaner deletes everything except word characters and ``.,!?``, which also deletes
emoji, apostrophes, hyphens and line breaks. For a model that must reproduce a voice those *are* the
voice, so this cleaner only removes markup and boilerplate and leaves the prose alone.
"""

import hashlib
import re

from pydantic import BaseModel

from voiceify.documents import Document, Source

FENCED_CODE = re.compile(r"```.*?```", re.DOTALL)
MARKDOWN_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
MARKDOWN_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
HTML_TAG = re.compile(r"<[^>]+>")
BARE_URL = re.compile(r"https?://\S+")
INVISIBLE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff]")
INLINE_SPACES = re.compile(r"[ \t\u00a0]+")
BLANK_RUNS = re.compile(r"\n{3,}")
LINKEDIN_CHROME = re.compile(r"\s*\|\s*\d+ comments? on LinkedIn\s*$", re.MULTILINE)
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
CODE_INDENT = ("    ", "\t")
BOILERPLATE_LINES = frozenset({"back", "share", "menu", "next", "previous", "subscribe", "follow"})


class Chunk(BaseModel, frozen=True):
    """A passage of one document: the unit that is embedded, retrieved and turned into training pairs."""

    id: str
    link: str
    source: Source
    title: str | None = None
    index: int
    text: str


def clean_text(text: str) -> str:
    """Strip markup and boilerplate while keeping emoji, punctuation, casing and paragraph breaks."""
    text = LINKEDIN_CHROME.sub("", text)
    text = FENCED_CODE.sub("", text)
    text = MARKDOWN_IMAGE.sub("", text)
    text = MARKDOWN_LINK.sub(r"\1", text)
    text = HTML_TAG.sub("", text)
    text = BARE_URL.sub("", text)
    text = INVISIBLE.sub("", text)
    prose = (line for line in text.splitlines() if not line.startswith(CODE_INDENT))
    lines = (INLINE_SPACES.sub(" ", line).strip() for line in prose)
    kept = [line for line in lines if line.lower() not in BOILERPLATE_LINES]
    return BLANK_RUNS.sub("\n\n", "\n".join(kept)).strip()


def chunk_text(text: str, min_chars: int, max_chars: int) -> list[str]:
    """Pack paragraphs into chunks of at most ``max_chars``, splitting oversized paragraphs by sentence.

    A tail shorter than ``min_chars`` is merged into the previous chunk (which may then exceed
    ``max_chars`` by less than ``min_chars``) rather than emitted as a fragment. A text shorter than
    ``min_chars`` overall is one chunk: a whole tweet is a legitimate passage of the author's voice.
    """
    units: list[tuple[str, str]] = []
    for paragraph in (p.strip() for p in text.split("\n\n")):
        if len(paragraph) <= max_chars:
            units.append(("\n\n", paragraph))
        else:
            sentences = SENTENCE_END.split(paragraph)
            units.extend((" " if position else "\n\n", sentence) for position, sentence in enumerate(sentences))

    chunks: list[str] = []
    current, lead = "", "\n\n"
    for separator, unit in units:
        if not unit:
            continue
        if not current:
            current, lead = unit, separator
        elif len(current) + len(separator) + len(unit) > max_chars:
            chunks.append(current)
            current, lead = unit, separator
        else:
            current = f"{current}{separator}{unit}"
    if current:
        if chunks and len(current) < min_chars:
            chunks[-1] = f"{chunks[-1]}{lead}{current}"
        else:
            chunks.append(current)
    return chunks


def build_chunks(documents: list[Document], min_chars: int, max_chars: int) -> list[Chunk]:
    """Clean and chunk every document, with ids that are stable across runs for the same link and position."""
    chunks: list[Chunk] = []
    for document in documents:
        for index, text in enumerate(chunk_text(clean_text(document.text), min_chars, max_chars)):
            chunk_id = hashlib.sha1(f"{document.link}#{index}".encode(), usedforsecurity=False).hexdigest()[:12]
            chunks.append(
                Chunk(
                    id=chunk_id,
                    link=document.link,
                    source=document.source,
                    title=document.title,
                    index=index,
                    text=text,
                )
            )
    return chunks
