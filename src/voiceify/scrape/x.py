"""Posts on X via the unauthenticated oEmbed endpoint, since the page itself is an empty JavaScript shell."""

import httpx
from bs4 import BeautifulSoup

from voiceify.documents import Document
from voiceify.scrape.base import ScrapeError

OEMBED = "https://publish.x.com/oembed"


class XCrawler:
    """Take the post text from the ``<p>`` of the oEmbed blockquote, dropping the attribution line."""

    def __init__(self, client: httpx.Client, author: str) -> None:
        """Bind the HTTP client and the author name stamped on every document."""
        self._client = client
        self._author = author

    def fetch(self, link: str) -> Document:
        """Return the post at ``link``."""
        response = self._client.get(OEMBED, params={"url": link, "omit_script": "1"})
        response.raise_for_status()
        paragraph = BeautifulSoup(response.json()["html"], "html.parser").find("p")
        if paragraph is None:
            raise ScrapeError(f"{link} has no post text in its oEmbed payload")
        for line_break in paragraph.find_all("br"):
            line_break.replace_with("\n")
        text = paragraph.get_text().strip()
        if not text:
            raise ScrapeError(f"{link} has an empty post")
        return Document(source="x", link=link, text=text, author=self._author)
