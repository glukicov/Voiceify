import os
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
from dotenv import dotenv_values

from voiceify.config import Settings
from voiceify.documents import Document
from voiceify.llm import MetaChat, build_chat_client
from voiceify.rag import FastEmbedder
from voiceify.scrape.manual import load_manual

REPO_ROOT = Path(__file__).resolve().parents[1]
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
USER_AGENT = "Mozilla/5.0 (compatible; voiceify-tests/0.1)"


@pytest.fixture(scope="session")
def sample_documents() -> list[Document]:
    """A fictional author's posts, separate from ``data/manual`` so replacing that corpus breaks no test."""
    return list(load_manual(REPO_ROOT / "tests/corpus", "Sample Author").values())


@pytest.fixture(autouse=True)
def isolated_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Run every test from an empty directory with no ``APP_*`` or ``META_*`` variables.

    Keeps a developer's own ``.env`` or shell exports from leaking into assertions; tests that need
    the real Meta API ask for it explicitly with the ``meta_env`` fixture.
    """
    monkeypatch.chdir(tmp_path)
    for key in [k for k in os.environ if k.startswith(("APP_", "META_"))]:
        monkeypatch.delenv(key)


@pytest.fixture
def meta_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Load the real ``META_*`` settings from the repository's ``.env`` into this test's environment."""
    values = {key: value for key, value in dotenv_values(REPO_ROOT / ".env").items() if key.startswith("META_")}
    if not values.get("META_API_KEY"):
        pytest.skip("META_API_KEY is not in the repository .env; this test calls the real Meta API")
    for key, value in values.items():
        monkeypatch.setenv(key, value or "")


@pytest.fixture
def meta_chat(meta_env: None) -> Iterator[MetaChat]:
    """A real Meta API client built exactly as the CLI builds it, closed after the test."""
    client = build_chat_client(Settings())
    yield client
    client.close()


@pytest.fixture
def web() -> Iterator[httpx.Client]:
    """A real HTTP client, configured like the one the CLI hands to the crawlers."""
    with httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=30, follow_redirects=True) as client:
        yield client


@pytest.fixture(scope="session")
def embedder() -> FastEmbedder:
    """The real embedding model, loaded once per session (the download is cached by fastembed)."""
    return FastEmbedder(EMBEDDING_MODEL)
