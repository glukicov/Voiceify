"""Scrape a seed list into the document store, one crawler per link."""

import logging
from pathlib import Path
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel

from voiceify.documents import Document, append_documents, read_documents
from voiceify.scrape.base import Crawler, ScrapeError
from voiceify.scrape.github import GithubCrawler
from voiceify.scrape.linkedin import LinkedInCrawler
from voiceify.scrape.medium import MediumCrawler, profile_feeds
from voiceify.scrape.web import WebCrawler
from voiceify.scrape.x import XCrawler

log = logging.getLogger(__name__)


class SeedLinks(BaseModel):
    """The seed file: whose writing this is, and where it lives, grouped by platform."""

    user_full_name: str
    links: dict[str, list[str]]

    @classmethod
    def load(cls, path: Path) -> SeedLinks:
        """Read and validate a seed file."""
        return cls.model_validate_json(path.read_text())

    @property
    def flat(self) -> list[str]:
        """Every link, in file order, ignoring the platform grouping."""
        return [link for group in self.links.values() for link in group]


class ScrapeReport(BaseModel):
    """What one run did: new documents, links skipped as already stored, and links that failed with why."""

    scraped: list[str] = []
    skipped: list[str] = []
    failed: dict[str, str] = {}


def build_crawlers(client: httpx.Client, author: str, links: list[str]) -> dict[str, Crawler]:
    """Map a hostname (without ``www.``) to its crawler; anything unlisted goes to ``WebCrawler``."""
    x = XCrawler(client, author)
    return {
        "medium.com": MediumCrawler(client, author, profile_feeds(links)),
        "linkedin.com": LinkedInCrawler(client, author),
        "github.com": GithubCrawler(client, author),
        "x.com": x,
        "twitter.com": x,
    }


def scrape_links(
    links: list[str], client: httpx.Client, author: str, store: Path, manual: dict[str, Document] | None = None
) -> ScrapeReport:
    """Scrape each link not already in ``store`` and append the results.

    A link with a hand-copied article in ``manual`` uses that copy instead of the network. Documents
    already in the store are never replaced, so delete the store to rebuild from the manual copies.
    A failing link is recorded and the run continues: one dead page must not lose the other seven.
    """
    manual = manual or {}
    crawlers = build_crawlers(client, author, links)
    fallback = WebCrawler(client, author)
    known = {document.link for document in read_documents(store)}
    report = ScrapeReport()
    for link in links:
        if link in known:
            report.skipped.append(link)
            continue
        host = (urlparse(link).hostname or "").removeprefix("www.")
        try:
            document = manual[link] if link in manual else crawlers.get(host, fallback).fetch(link)
        except (ScrapeError, httpx.HTTPError, ValueError, KeyError) as error:
            log.warning("Failed %s: %s", link, error)
            report.failed[link] = str(error)
            continue
        append_documents(store, [document])
        report.scraped.append(link)
    return report
