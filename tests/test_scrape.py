import json
from pathlib import Path

import httpx
import pytest
from bs4 import BeautifulSoup

from voiceify.documents import read_documents
from voiceify.scrape.base import ScrapeError, html_to_text
from voiceify.scrape.github import GithubCrawler
from voiceify.scrape.linkedin import LinkedInCrawler
from voiceify.scrape.medium import MediumCrawler, profile_feeds
from voiceify.scrape.run import SeedLinks, scrape_links
from voiceify.scrape.web import WebCrawler
from voiceify.scrape.x import XCrawler

MOVED = "https://medium.com/tensorflow/the-tensorflow-blog-has-moved-3ec67b671229"
PROFILE = "https://medium.com/@Medium"
RULES = "https://medium.com/blog/updating-our-rules-june-2023-62edea66ffa4"
OLD_POST = "https://medium.com/tensorflow/not-in-any-feed-0123456789ab"
TWEET = "https://x.com/jack/status/20"
REPO = "https://github.com/astral-sh/uv"
PAGE = "https://peps.python.org/pep-0020/"


def test_html_to_text_drops_links_and_keeps_inline_text() -> None:
    assert html_to_text('<p>Pass the <em>exam</em>, <a href="x">now</a>.</p>') == "Pass the exam, now."


class TestMedium:
    def test_article_comes_from_the_live_feed_once_per_run(self, web: httpx.Client) -> None:
        requests: list[httpx.Request] = []
        web.event_hooks["request"].append(requests.append)
        crawler = MediumCrawler(web, "Ada")
        document = crawler.fetch(MOVED)
        crawler.fetch(MOVED)
        assert len(requests) == 1
        assert document.link == MOVED
        assert document.title is not None
        assert "blog has moved" in document.title
        assert document.text
        assert document.author == "Ada"

    def test_publication_link_falls_back_to_the_author_feed_and_keeps_the_requested_link(
        self, web: httpx.Client
    ) -> None:
        document = MediumCrawler(web, "Ada", profile_feeds([PROFILE])).fetch(RULES)
        assert document.link == RULES
        assert document.title is not None
        assert "rules" in document.title.lower()

    def test_post_older_than_every_feed_window_is_a_clear_error(self, web: httpx.Client) -> None:
        with pytest.raises(ScrapeError, match="RSS serves ~10"):
            MediumCrawler(web, "Ada", profile_feeds([PROFILE])).fetch(OLD_POST)

    def test_profile_feeds_come_from_profile_links_only(self) -> None:
        links = [PROFILE, PROFILE + "/a-post-0123456789ab", RULES, "https://blog.test/@no"]
        assert profile_feeds(links) == ["https://medium.com/feed/@Medium"]

    @pytest.mark.parametrize("link", ["https://medium.com/", PROFILE])
    def test_non_post_links_are_rejected_before_any_request(self, link: str) -> None:
        with httpx.Client() as client, pytest.raises(ScrapeError, match="no article id"):
            MediumCrawler(client, "Ada").fetch(link)


class TestLinkedIn:
    def test_post_text_comes_from_json_ld(self) -> None:
        post = {"@type": "SocialMediaPosting", "headline": "A talk", "articleBody": "I gave a talk today."}
        page = f'<script type="application/ld+json">{json.dumps(post)}</script>'
        assert LinkedInCrawler._from_json_ld(BeautifulSoup(page, "html.parser")) == ("A talk", "I gave a talk today.")

    @pytest.mark.parametrize("json_ld", ["{oops", '{"@type": "Person"}', "[1, 2]"])
    def test_unusable_json_ld_is_skipped(self, json_ld: str) -> None:
        soup = BeautifulSoup(f'<script type="application/ld+json">{json_ld}</script>', "html.parser")
        assert LinkedInCrawler._from_json_ld(soup) == (None, None)

    def test_open_graph_is_the_fallback(self) -> None:
        soup = BeautifulSoup('<meta property="og:description" content="Only the teaser.">', "html.parser")
        assert LinkedInCrawler._from_open_graph(soup) == "Only the teaser."
        assert LinkedInCrawler._from_open_graph(BeautifulSoup("<html></html>", "html.parser")) is None


class TestX:
    def test_post_text_without_attribution(self, web: httpx.Client) -> None:
        document = XCrawler(web, "Ada").fetch(TWEET)
        assert document.source == "x"
        assert document.text == "just setting up my twttr"


class TestGithub:
    def test_readme_is_the_document(self, web: httpx.Client) -> None:
        document = GithubCrawler(web, "Ada").fetch(REPO)
        assert document.title == "uv"
        assert "python" in document.text.lower()

    def test_owner_only_link_is_rejected_before_any_request(self) -> None:
        with httpx.Client() as client, pytest.raises(ScrapeError, match="not a repository"):
            GithubCrawler(client, "Ada").fetch("https://github.com/astral-sh")


class TestWeb:
    def test_article_text_without_site_chrome(self, web: httpx.Client) -> None:
        document = WebCrawler(web, "Ada").fetch(PAGE)
        assert document.title is not None
        assert "Zen of Python" in document.title
        assert "Beautiful is better than ugly" in document.text


class TestRun:
    def test_dispatches_stores_reports_survives_failures_and_skips_on_rerun(self, web: httpx.Client) -> None:
        store = Path("artifacts/documents.jsonl")
        links = [MOVED, REPO, PAGE, "https://medium.com/"]
        report = scrape_links(links, web, "Ada", store)
        assert report.scraped == links[:3]
        assert set(report.failed) == {"https://medium.com/"}
        assert {d.source for d in read_documents(store)} == {"medium", "github", "web"}

        again = scrape_links(links, web, "Ada", store)
        assert (again.scraped, again.skipped) == ([], links[:3])
        assert len(read_documents(store)) == 3

    def test_twitter_host_is_routed_to_the_x_crawler(self, web: httpx.Client) -> None:
        link = TWEET.replace("x.com", "twitter.com")
        report = scrape_links([link], web, "Ada", Path("d.jsonl"))
        assert report.scraped == [link]
        assert read_documents(Path("d.jsonl"))[0].source == "x"


def test_seed_links_flatten_in_file_order() -> None:
    path = Path("seed.json")
    path.write_text(json.dumps({"user_full_name": "Ada", "links": {"a": ["1", "2"], "b": ["3"]}}))
    seed = SeedLinks.load(path)
    assert (seed.user_full_name, seed.flat) == ("Ada", ["1", "2", "3"])
