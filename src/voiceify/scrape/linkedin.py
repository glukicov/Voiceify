"""LinkedIn posts via the public JSON-LD that the logged-out page embeds, so no login or browser is needed."""

import json

import httpx
from bs4 import BeautifulSoup

from voiceify.documents import Document
from voiceify.scrape.base import ScrapeError

POST_TYPES = {"SocialMediaPosting", "Article", "NewsArticle"}


class LinkedInCrawler:
    """Read ``articleBody`` from the page's JSON-LD, falling back to ``og:description``."""

    def __init__(self, client: httpx.Client, author: str) -> None:
        """Bind the HTTP client and the author name stamped on every document."""
        self._client = client
        self._author = author

    def fetch(self, link: str) -> Document:
        """Return the post at ``link``."""
        response = self._client.get(link)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")
        title, text = self._from_json_ld(soup)
        text = text or self._from_open_graph(soup)
        if not text:
            raise ScrapeError(f"{link} has no post text (login wall or a changed page layout)")
        return Document(source="linkedin", link=link, title=title, text=text, author=self._author)

    @staticmethod
    def _from_json_ld(soup: BeautifulSoup) -> tuple[str | None, str | None]:
        for script in soup.find_all("script", type="application/ld+json"):
            try:
                data = json.loads(script.get_text())
            except json.JSONDecodeError:
                continue
            if isinstance(data, dict) and data.get("@type") in POST_TYPES:
                return data.get("headline"), data.get("articleBody") or data.get("text")
        return None, None

    @staticmethod
    def _from_open_graph(soup: BeautifulSoup) -> str | None:
        tag = soup.find("meta", property="og:description")
        content = tag.get("content") if tag else None
        return content if isinstance(content, str) and content.strip() else None
