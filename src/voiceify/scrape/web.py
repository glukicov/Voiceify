"""Fallback for any page that has no dedicated crawler."""

import httpx
from bs4 import BeautifulSoup

from voiceify.documents import Document
from voiceify.scrape.base import ScrapeError, html_to_text


class WebCrawler:
    """Convert the ``<article>`` (else ``<main>``, else ``<body>``) of a page to text.

    Preferring the semantic container keeps site navigation and footers out of the corpus.
    """

    def __init__(self, client: httpx.Client, author: str) -> None:
        """Bind the HTTP client and the author name stamped on every document."""
        self._client = client
        self._author = author

    def fetch(self, link: str) -> Document:
        """Return the page at ``link``."""
        response = self._client.get(link)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")
        container = soup.find("article") or soup.find("main") or soup.body
        text = html_to_text(str(container)) if container else ""
        if not text:
            raise ScrapeError(f"{link} has no readable text")
        title = soup.title.get_text().strip() if soup.title else None
        return Document(source="web", link=link, title=title, text=text, author=self._author)
