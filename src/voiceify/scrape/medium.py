"""Medium via its RSS feeds, because article pages answer plain HTTP clients with a Cloudflare 403."""

import re
from collections.abc import Iterable
from urllib.parse import urlparse

import httpx
from defusedxml import ElementTree

from voiceify.documents import Document
from voiceify.scrape.base import ScrapeError, html_to_text

ARTICLE_ID = re.compile(r"-([0-9a-f]{10,12})$")
CONTENT = "{http://purl.org/rss/1.0/modules/content/}encoded"


def _article_id(link: str) -> str | None:
    match = ARTICLE_ID.search(urlparse(link).path.rstrip("/"))
    return match.group(1) if match else None


def _feed_url(link: str) -> str:
    """Profiles (``/@name``) and publications (``/name``) both expose ``/feed/<first path segment>``."""
    segment = urlparse(link).path.strip("/").split("/")[0]
    return f"https://medium.com/feed/{segment}"


def profile_feeds(links: Iterable[str]) -> list[str]:
    """Feed URLs of every ``@handle`` profile that appears in ``links``, without duplicates.

    An article published in a publication is still in its author's profile feed, which is often the
    one that is recent enough to contain it.
    """
    medium = [link for link in links if urlparse(link).hostname in {"medium.com", "www.medium.com"}]
    return list(dict.fromkeys(_feed_url(link) for link in medium if urlparse(link).path.startswith("/@")))


class MediumCrawler:
    """Serve articles out of the newest ~10 items of the feed that owns them.

    The link's own feed is tried first, then the author's profile feeds. Feeds are cached per run,
    so scraping five articles by one author costs one request. Anything older than every feed window
    raises ``ScrapeError``; that limit is Medium's, not ours.
    """

    def __init__(self, client: httpx.Client, author: str, fallback_feeds: Iterable[str] = ()) -> None:
        """Bind the HTTP client, the author name stamped on documents, and the feeds to try after the link's own."""
        self._client = client
        self._author = author
        self._fallback_feeds = list(fallback_feeds)
        self._feeds: dict[str, dict[str, Document]] = {}
        self._errors: dict[str, str] = {}

    def fetch(self, link: str) -> Document:
        """Return the article at ``link`` from the first feed that contains it."""
        article_id = _article_id(link)
        if article_id is None:
            raise ScrapeError(f"{link} has no article id (a homepage or profile, not a post)")
        candidates = list(dict.fromkeys([_feed_url(link), *self._fallback_feeds]))
        for feed_url in candidates:
            if feed_url not in self._feeds:
                self._feeds[feed_url] = self._load_feed(feed_url)
            if article_id in self._feeds[feed_url]:
                return self._feeds[feed_url][article_id].model_copy(update={"link": link})
        detail = "; ".join(self._errors[url] for url in candidates if url in self._errors)
        raise ScrapeError(
            f"{link} is not among the newest posts of {', '.join(candidates)}; RSS serves ~10"
            + (f" ({detail})" if detail else "")
        )

    def _load_feed(self, feed_url: str) -> dict[str, Document]:
        """Fetch one feed; a feed that errors counts as empty so the next candidate still gets a turn.

        The empty result and its reason are cached, so a dead feed is requested once per run rather
        than once per link, and every link that misses still reports why.
        """
        try:
            response = self._client.get(feed_url)
            response.raise_for_status()
        except httpx.HTTPError as error:
            self._errors[feed_url] = f"{feed_url}: {error}"
            return {}
        articles: dict[str, Document] = {}
        for item in ElementTree.fromstring(response.content).iter("item"):
            link = (item.findtext("link") or "").split("?")[0]
            article_id = _article_id(link)
            html = item.findtext(CONTENT) or ""
            if article_id is None or not html.strip():
                continue
            articles[article_id] = Document(
                source="medium", link=link, title=item.findtext("title"), text=html_to_text(html), author=self._author
            )
        return articles
