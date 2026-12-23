"""Shared crawler contract and HTML helpers."""

import re
from typing import Protocol

import html2text

from voiceify.documents import Document

BLANK_RUNS = re.compile(r"\n{3,}")


class ScrapeError(Exception):
    """A link that this crawler cannot turn into a document, with the reason in the message."""


class Crawler(Protocol):
    """Anything that can turn one link into one document."""

    def fetch(self, link: str) -> Document:
        """Return the document at ``link`` or raise ``ScrapeError``."""
        ...


def html_to_text(html: str) -> str:
    """Convert HTML to readable markdown-ish text without links, images or emphasis.

    Those are noise for voice modelling, and ``html2text`` pads emphasis with spaces (``_word_ ,``),
    which would teach the model a punctuation habit the author does not have. Headings and lists
    survive, and inline tags stay on the same line, which a plain ``get_text`` split would not.
    """
    converter = html2text.HTML2Text()
    converter.ignore_links = True
    converter.ignore_images = True
    converter.ignore_emphasis = True
    converter.body_width = 0
    return BLANK_RUNS.sub("\n\n", converter.handle(html)).strip()
