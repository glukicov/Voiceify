"""Articles pasted in by hand, for posts no crawler can reach.

Medium serves only the newest ~10 posts over RSS and answers plain HTTP (and headless browsers) with a
Cloudflare challenge, so older articles are copied from the page into ``data/manual/<slug>.md``:

    ---
    link: https://medium.com/@author/some-post-0123456789ab
    title: Some post
    ---
    The article text, exactly as copied.

A manual copy wins over crawling its link: it is complete, it never falls out of a feed window, and it
makes a rebuild from scratch reproducible.
"""

import re
from pathlib import Path
from urllib.parse import urlparse

from voiceify.documents import Document, Source

FRONT_MATTER = re.compile(r"\A---\nlink: (?P<link>\S+)\ntitle: (?P<title>[^\n]*)\n---\n(?P<text>.*)\Z", re.DOTALL)
SOURCES: dict[str, Source] = {
    "medium.com": "medium",
    "linkedin.com": "linkedin",
    "github.com": "github",
    "x.com": "x",
    "twitter.com": "x",
}


class ManualFileError(ValueError):
    """A file in the manual directory that does not follow the front-matter format."""


def parse_manual(path: Path, author: str) -> Document:
    """Read one manual article; the source is inferred from the link's host."""
    match = FRONT_MATTER.match(path.read_text())
    if match is None:
        raise ManualFileError(f"{path} must start with ---, link:, title:, --- lines")
    host = (urlparse(match["link"]).hostname or "").removeprefix("www.")
    return Document(
        source=SOURCES.get(host, "web"),
        link=match["link"],
        title=" ".join(match["title"].split()) or None,
        text=match["text"].strip(),
        author=author,
    )


def load_manual(directory: Path, author: str) -> dict[str, Document]:
    """Every ``*.md`` in ``directory``, keyed by link; a missing directory means no manual articles."""
    if not directory.is_dir():
        return {}
    documents = [parse_manual(path, author) for path in sorted(directory.glob("*.md"))]
    return {document.link: document for document in documents}
