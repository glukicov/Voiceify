from pathlib import Path

import pytest
from scripts.compare_voice import Answer, Case, Rating, assess, compare


def test_case_and_punctuation_only_edits_still_count_as_copying() -> None:
    case = Case(id="bus", register="slang", input="bruv no cap the bus stopped", alien=["bruv", "no cap"], facts=["A"])
    rating = Rating(voice=1, facts_kept=[True], added_claims=[], reason="source slang")
    result = assess("Bruv! No cap, the bus stopped. 😅", case, rating)
    assert result.word_sequence_similarity == 1.0
    assert result.residual_slang == ["bruv", "no cap"]
    assert assess("The bus stopped in Brussels.", case, rating).residual_slang == []


def test_incomplete_fact_verdict_fails_closed() -> None:
    case = Case(id="bus", register="control", input="The bus stopped.", alien=[], facts=["The bus stopped."])
    with pytest.raises(ValueError, match="fact score"):
        assess(case.input, case, Rating(voice=4, facts_kept=[], added_claims=[], reason="clear"))


def test_polishing_a_slang_phrase_still_counts_as_retaining_it() -> None:
    case = Case(
        id="gpu", register="slang", input="catchin strays nah bro", alien=["catchin strays", "nah bro"], facts=[]
    )
    rating = Rating(voice=1, facts_kept=[], added_claims=[], reason="same slang")
    assert assess("The model was catching strays. Nah, bro!", case, rating).residual_slang == case.alien
    assert assess("The team blamed the model.", case, rating).residual_slang == []


def test_comparison_refuses_missing_duplicate_or_overwritten_outputs(tmp_path: Path) -> None:
    case = Case(id="bus", register="control", input="The bus stopped.", alien=[], facts=["The bus stopped."])
    cases = tmp_path / "cases.jsonl"
    cases.write_text(case.model_dump_json(by_alias=True) + "\n")
    output = tmp_path / "output.jsonl"
    report = tmp_path / "report.jsonl"
    with pytest.raises(ValueError, match="exactly one response"):
        compare(output, output, report, cases)
    answer = Answer(id=case.id, text=case.input)
    output.write_text((answer.model_dump_json() + "\n") * 2)
    with pytest.raises(ValueError, match="exactly one response"):
        compare(output, output, report, cases)
    report.write_text("earlier run")
    with pytest.raises(ValueError, match="existing result"):
        compare(output, output, report, cases)
    assert report.read_text() == "earlier run"


def test_quote_heavy_news_requires_changes_outside_the_quotations() -> None:
    from voiceify.store import read_jsonl

    path = Path(__file__).resolve().parents[1] / "data/eval/quoted_reporting.jsonl"
    for case in read_jsonl(path, Case):
        grade = Rating(voice=1, facts_kept=[True] * len(case.facts), added_claims=[], reason="unchanged narration")
        formatting_only = assess(case.input.replace(". ", ".\n\n"), case, grade)
        assert formatting_only.narration_similarity == 1
        assert formatting_only.missing_quotations == []
        removed = assess(case.input.replace(case.quotations[0], "altered words"), case, grade)
        assert removed.missing_quotations == [case.quotations[0]]
