import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from voiceify import __version__
from voiceify.cli import app, build_client, build_embedder
from voiceify.datasets import Example
from voiceify.documents import Document, append_documents
from voiceify.prompting import build_prompt
from voiceify.rag import FastEmbedder
from voiceify.store import write_jsonl

LIVE_PAGE = "https://peps.python.org/pep-0020/"

runner = CliRunner()

RADIO = (
    "I passed the amateur radio exam last week 🎉 and my strategy was embarrassingly simple: learn the band plan by "
    "heart, and read the rule book only when I had to. Twenty-six questions, one biro, and a village hall that felt "
    "like a fridge. The best trick? Draw the wavelength triangle in the margin before you even open the paper."
)
BIKE = (
    "Today I let an app plan a cycling route around the reservoir. It nailed the hills, invented a café that closed "
    "in 2019, and sent me down a towpath that was more puddle than path. Still, the bike ride was lovely, if a bit "
    "wet, and I now know which canal locks double as excellent places to eat a soggy sandwich."
)


def write_documents() -> None:
    documents = [
        Document(source="medium", link="https://a.test/radio", title="Radio", text=RADIO, author="Ada"),
        Document(source="x", link="https://a.test/bike", text=BIKE, author="Ada"),
    ]
    append_documents(Path("artifacts/documents.jsonl"), documents)


def test_version() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert result.output.strip() == __version__


def test_no_arguments_shows_help() -> None:
    result = runner.invoke(app, [])
    assert result.exit_code == 2
    assert "Usage" in result.output


def test_build_client_sends_the_configured_user_agent() -> None:
    with build_client("custom-agent") as client:
        assert client.headers["User-Agent"] == "custom-agent"
        assert client.follow_redirects


def test_build_embedder_is_the_lazy_fastembed_wrapper() -> None:
    embedder = build_embedder("some/model")
    assert isinstance(embedder, FastEmbedder)
    assert embedder.model_name == "some/model"


def test_scrape_reports_counts_and_failures_and_is_idempotent() -> None:
    seed = Path("seed.json")
    seed.write_text(json.dumps({"user_full_name": "Ada", "links": {"medium": [LIVE_PAGE, "https://medium.com/"]}}))
    first = runner.invoke(app, ["scrape", "--links", str(seed)])
    assert first.exit_code == 0
    assert "scraped 1, skipped 0, failed 1" in first.output
    assert "FAILED https://medium.com/" in first.output
    assert Path("artifacts/documents.jsonl").read_text().count("\n") == 1

    second = runner.invoke(app, ["scrape", "--links", str(seed)])
    assert "scraped 0, skipped 1, failed 1" in second.output


def test_scrape_defaults_to_the_configured_seed_file(monkeypatch: pytest.MonkeyPatch) -> None:
    Path("links.json").write_text(json.dumps({"user_full_name": "Ada", "links": {"other": []}}))
    monkeypatch.setenv("APP_SEED_LINKS", "links.json")
    result = runner.invoke(app, ["scrape"])
    assert result.exit_code == 0
    assert "scraped 0, skipped 0, failed 0" in result.output


@pytest.mark.parametrize("command", [["pipeline"], ["train", "--model", "m"], ["pull", "--model", "m"]])
def test_cloud_commands_say_what_to_configure_before_doing_anything(command: list[str]) -> None:
    result = runner.invoke(app, command)
    assert result.exit_code == 1
    assert "APP_GCP_PROJECT_ID" in result.output
    assert not Path("artifacts").exists()


class TestFeatures:
    def test_without_documents_it_says_what_to_run_first(self) -> None:
        result = runner.invoke(app, ["features"])
        assert result.exit_code == 1
        assert "run `scrape` first" in result.output

    def test_it_writes_chunks_and_rebuilding_does_not_duplicate_them(self) -> None:
        write_documents()
        first = runner.invoke(app, ["features"])
        assert first.exit_code == 0
        assert "2 documents -> 2 chunks" in first.output
        assert runner.invoke(app, ["features"]).output == first.output
        assert Path("artifacts/chunks.jsonl").read_text().count("\n") == 2


class TestIndexAndSearch:
    def test_index_without_chunks_says_what_to_run_first(self) -> None:
        result = runner.invoke(app, ["index"])
        assert result.exit_code == 1
        assert "run `features` first" in result.output

    def test_search_finds_the_relevant_passage(self) -> None:
        write_documents()
        runner.invoke(app, ["features"])
        built = runner.invoke(app, ["index"])
        assert built.exit_code == 0
        assert "indexed 2 chunks, 384 dims" in built.output

        hits = runner.invoke(app, ["search", "amateur radio exam", "-k", "1"])
        assert hits.exit_code == 0
        assert "[medium] Radio" in hits.output
        assert "bike" not in hits.output


class TestPairs:
    def test_without_chunks_says_what_to_run_first(self) -> None:
        result = runner.invoke(app, ["pairs"])
        assert result.exit_code == 1
        assert "run `features` first" in result.output

    def test_without_an_api_key_it_fails_before_doing_anything(self) -> None:
        write_documents()
        runner.invoke(app, ["features"])
        result = runner.invoke(app, ["pairs"])
        assert result.exit_code == 1
        assert "META_API_KEY" in result.output
        assert not Path("artifacts/pairs.jsonl").exists()

    def test_limit_bounds_the_chunks_used_and_a_rerun_is_free(self, meta_env: None) -> None:
        write_documents()
        runner.invoke(app, ["features"])

        first = runner.invoke(app, ["pairs", "--limit", "1"])
        assert first.exit_code == 0
        assert "skipped 0, rejected 0, failed 0" in first.output
        stored = Path("artifacts/pairs.jsonl").read_text().count("\n")
        assert stored == 3

        second = runner.invoke(app, ["pairs", "--limit", "1"])
        assert "generated 0, skipped 3, rejected 0, failed 0" in second.output

        runner.invoke(app, ["index"])
        built = runner.invoke(app, ["datasets"])
        assert built.exit_code == 0
        assert "train 0, test 3 examples" in built.output
        test_examples = Path("artifacts/datasets/test_examples.jsonl").read_text().splitlines()
        for line in test_examples:
            exemplars = json.loads(line)["prompt"].split("Text to rewrite:")[0]
            assert "cycling route" in exemplars
            assert "practise the commands" not in exemplars


class TestDatasets:
    def test_without_pairs_says_what_to_run_first(self) -> None:
        result = runner.invoke(app, ["datasets"])
        assert result.exit_code == 1
        assert "run `pairs` first" in result.output


@pytest.mark.skip(reason="Live Google Cloud tests are disabled")
def test_pull_of_a_run_that_does_not_exist_creates_an_empty_folder() -> None:
    result = runner.invoke(app, ["pull", "--model", "nobody/no-such-model", "--smoke"])
    assert result.exit_code == 0
    folder = Path("artifacts/runs/no-such-model-smoke")
    assert folder.is_dir()
    assert list(folder.iterdir()) == []


def write_test_examples() -> None:
    examples = [
        Example(
            id=f"radio0-{style}",
            link="https://a.test/radio",
            style=style,
            neutral="The author passed the radio exam by learning the band plan and drawing the wavelength triangle.",
            prompt=build_prompt("The author passed the radio exam.", [BIKE]),
            target=RADIO,
        )
        for style in ("plain", "formal")
    ]
    write_jsonl(Path("artifacts/datasets/test_examples.jsonl"), examples)


class TestEvaluation:
    @pytest.mark.parametrize("command", ["judge", "blind"])
    def test_without_test_examples_says_what_to_run_first(self, command: str) -> None:
        result = runner.invoke(app, [command])
        assert result.exit_code == 1
        assert "run `datasets` first" in result.output

    def test_blind_writes_items_and_a_separate_key(self) -> None:
        write_test_examples()
        Path("artifacts/runs/m").mkdir(parents=True)
        Path("artifacts/runs/m/finetuned.jsonl").write_text(
            "".join(json.dumps({"id": f"radio0-{s}", "output": "tuned"}) + "\n" for s in ("plain", "formal"))
        )
        result = runner.invoke(app, ["blind", "--seed", "3"])
        assert result.exit_code == 0, result.output
        assert "1 items" in result.output
        key = json.loads(Path("artifacts/eval/blind_key.json").read_text())
        assert sorted(next(iter(key.values())).values()) == ["m/finetuned", "original"]

    def test_judge_without_an_api_key_fails_before_calling_anything(self) -> None:
        write_test_examples()
        result = runner.invoke(app, ["judge"])
        assert result.exit_code == 1
        assert "META_API_KEY" in result.output

    def test_judge_scores_the_original_with_the_real_judge(self, meta_env: None) -> None:
        write_test_examples()
        result = runner.invoke(app, ["judge"])
        assert result.exit_code == 0, result.output
        assert "original" in result.output
        assert Path("artifacts/eval/scores.jsonl").exists()


@pytest.mark.skip(reason="Live Google Cloud tests are disabled")
def test_train_surfaces_a_launch_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_GPU_ZONES", '["nowhere-1-a"]')
    result = runner.invoke(app, ["train", "--model", "google/gemma-4-E4B-it", "--limit", "1"])
    assert result.exit_code != 0
    assert isinstance(result.exception, RuntimeError)
