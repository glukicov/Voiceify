from pathlib import Path

import httpx
import pytest

from voiceify.documents import Document, read_documents
from voiceify.scrape.manual import ManualFileError, load_manual, parse_manual
from voiceify.scrape.run import SeedLinks, scrape_links

REPO_ROOT = Path(__file__).resolve().parents[1]
MANUAL_DIR = REPO_ROOT / "data" / "manual"
BACKUPS = "https://example.org/posts/backup-story"


def test_every_manual_article_parses_and_is_a_seed_link() -> None:
    path = REPO_ROOT / "data" / "scrape_links.json"
    if not path.is_file():
        pytest.skip("the corpus is kept out of git in this fork")
    seed = SeedLinks.load(path)
    for link, document in load_manual(MANUAL_DIR, seed.user_full_name).items():
        assert link in seed.flat
        assert document.link == link
        assert document.title
        assert not document.text.startswith("---")


def test_manual_copy_keeps_the_voice(sample_documents: list[Document]) -> None:
    document = next(d for d in sample_documents if d.link == BACKUPS)
    assert document.title == "My backups were fine (they were not)"
    assert "zero bytes 😅\n\nThe script" in document.text


def test_source_comes_from_the_host() -> None:
    path = Path("post.md")
    path.write_text("---\nlink: https://www.linkedin.com/feed/update/1/\ntitle: \n---\nHello there.\n")
    document = parse_manual(path, "Ada")
    assert (document.source, document.title, document.text) == ("linkedin", None, "Hello there.")
    path.write_text("---\nlink: https://example.org/post\ntitle: T\n---\nBody\n")
    assert parse_manual(path, "Ada").source == "web"


def test_malformed_file_is_rejected() -> None:
    path = Path("broken.md")
    path.write_text("no front matter here")
    with pytest.raises(ManualFileError):
        parse_manual(path, "Ada")


def test_missing_directory_means_no_manual_articles() -> None:
    assert load_manual(Path("nowhere"), "Ada") == {}


def test_scrape_prefers_the_manual_copy_to_the_network(web: httpx.Client, sample_documents: list[Document]) -> None:
    store = Path("artifacts/documents.jsonl")
    report = scrape_links([BACKUPS], web, "Ada", store, {d.link: d for d in sample_documents})
    assert report.scraped == [BACKUPS]
    assert read_documents(store)[0].text.startswith("I had backups.")
