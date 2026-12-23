import json
from pathlib import Path

from voiceify.datasets import Example
from voiceify.evaluate import (
    ORIGINAL,
    Judged,
    Verdict,
    build_blind,
    judge,
    load_candidates,
    parse_verdict,
    summarise,
    write_blind,
)
from voiceify.llm import MetaChat
from voiceify.prompting import build_prompt

EXEMPLAR = "Radio exam tip: draw the triangle before the clock starts. Future you will thank you 😅"
NEUTRAL = "The author built a home GPU server. It is loud. Training runs on it cost only electricity."
ORIGINAL_TEXT = "I built a GPU server at home 🔥 It sounds like a jet engine, but hey, training is free(ish)!"
BLAND = "A home GPU server was built. It produces noise. Training costs consist of electricity."


def example(passage: str, style: str) -> Example:
    return Example(
        id=f"{passage}-{style}",
        link=f"https://example.org/{passage}",
        style=style,
        neutral=NEUTRAL,
        prompt=build_prompt(NEUTRAL, [EXEMPLAR]),
        target=ORIGINAL_TEXT,
    )


def write_run(runs: Path, name: str, stage: str, rows: dict[str, str]) -> None:
    (runs / name).mkdir(parents=True, exist_ok=True)
    (runs / name / f"{stage}.jsonl").write_text(
        "".join(json.dumps({"id": key, "output": value}) + "\n" for key, value in rows.items())
    )


def test_load_candidates_adds_the_original_and_skips_smoke_runs(tmp_path: Path) -> None:
    examples = [example("p1", "plain")]
    write_run(tmp_path, "gemma-a", "base", {"p1-plain": "base text"})
    write_run(tmp_path, "gemma-a", "finetuned", {"p1-plain": "tuned text"})
    write_run(tmp_path, "gemma-a-smoke", "base", {"p1-plain": "ignored"})
    candidates = load_candidates(examples, tmp_path)
    assert candidates == {
        ORIGINAL: {"p1-plain": ORIGINAL_TEXT},
        "gemma-a/base": {"p1-plain": "base text"},
        "gemma-a/finetuned": {"p1-plain": "tuned text"},
    }


def test_parse_verdict_accepts_fenced_json_and_rejects_nonsense() -> None:
    assert parse_verdict('```json\n{"meaning": 5, "voice": 2, "reason": "flat"}\n```') == Verdict(
        meaning=5, voice=2, reason="flat"
    )
    assert parse_verdict('{"meaning": 9, "voice": 2}') is None
    assert parse_verdict("I think it is good") is None


def test_real_judge_prefers_the_original_voice_over_a_bland_rewrite(meta_chat: MetaChat) -> None:
    examples = [example("p1", "plain")]
    candidates = {ORIGINAL: {"p1-plain": ORIGINAL_TEXT}, "bland": {"p1-plain": BLAND}}
    judged = judge(examples, candidates, meta_chat, model="muse-spark-1.3")
    scores = {score.candidate: score for score in summarise(judged)}
    assert scores[ORIGINAL].graded == scores["bland"].graded == 1
    assert scores[ORIGINAL].voice > scores["bland"].voice


def test_judge_records_failures_instead_of_raising() -> None:
    unreachable = MetaChat(api_key="unused", base_url="http://127.0.0.1:9/v1", model="none")
    judged = judge([example("p1", "plain")], {"bland": {"p1-plain": BLAND}}, unreachable)
    unreachable.close()
    assert judged == [Judged(id="p1-plain", candidate="bland", verdict=None)]
    assert summarise(judged)[0].failed == 1


def test_blind_test_has_one_item_per_passage_and_a_key_that_maps_back(tmp_path: Path) -> None:
    examples = [example(passage, style) for passage in ("p1", "p2") for style in ("plain", "formal", "notes")]
    candidates = {
        ORIGINAL: {e.id: e.target for e in examples},
        "m/base": {e.id: f"base {e.id}" for e in examples},
        "m/finetuned": {e.id: f"tuned {e.id}" for e in examples},
    }
    items, key = build_blind(examples, candidates, seed=1)
    assert len(items) == 2
    for item in items:
        assert set(item.options) == {"A", "B", "C"}
        for letter, name in key[item.id].items():
            assert item.options[letter] == candidates[name][item.id]
    assert build_blind(examples, candidates, seed=1) == (items, key)
    write_blind(items, key, tmp_path)
    assert (tmp_path / "blind.jsonl").read_text().count("\n") == 2
    assert json.loads((tmp_path / "blind_key.json").read_text()) == key


def test_load_candidates_without_any_runs_is_just_the_original(tmp_path: Path) -> None:
    examples = [example("p1", "plain")]
    assert load_candidates(examples, tmp_path / "missing") == {ORIGINAL: {"p1-plain": ORIGINAL_TEXT}}
