"""GitHub repositories reduced to their README, which is the only part of a repo written as prose."""

from urllib.parse import urlparse

import httpx

from voiceify.documents import Document
from voiceify.scrape.base import ScrapeError

API = "https://api.github.com/repos/{owner}/{repo}/readme"


class GithubCrawler:
    """Fetch the raw README through the API; the unauthenticated rate limit is plenty for a seed list."""

    def __init__(self, client: httpx.Client, author: str) -> None:
        """Bind the HTTP client and the author name stamped on every document."""
        self._client = client
        self._author = author

    def fetch(self, link: str) -> Document:
        """Return the README of the repository at ``link``."""
        parts = urlparse(link).path.strip("/").split("/")
        if len(parts) < 2:
            raise ScrapeError(f"{link} is not a repository URL (expected github.com/<owner>/<repo>)")
        owner, repo = parts[0], parts[1]
        response = self._client.get(
            API.format(owner=owner, repo=repo), headers={"Accept": "application/vnd.github.raw+json"}
        )
        response.raise_for_status()
        return Document(source="github", link=link, title=repo, text=response.text, author=self._author)
