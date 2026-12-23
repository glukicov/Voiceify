from pathlib import Path

import pytest
from scripts.compare_voice import Case

from voiceify.quotes import (
    edit_narration,
    editable_narration,
    interleave_quotations,
    missing_quotations,
    narration_gaps,
    narration_similarity,
    quotation_spans,
    quotations,
    quote_safe,
    report_quotations,
    reporting_layout,
    verified_narration,
)
from voiceify.store import read_jsonl

CASES = read_jsonl(Path(__file__).resolve().parents[1] / "data/eval/quoted_reporting.jsonl", Case)
UK_EU = next(case for case in CASES if case.id == "uk-eu-deal")


def test_quotations_are_the_double_quoted_spans_of_every_news_case() -> None:
    for case in CASES:
        assert quotations(case.input) == case.quotations


def test_curly_marks_apostrophes_and_spacing_do_not_count_as_misquotes() -> None:
    opening, closing, apostrophe = (
        "\N{LEFT DOUBLE QUOTATION MARK}",
        "\N{RIGHT DOUBLE QUOTATION MARK}",
        "\N{RIGHT SINGLE QUOTATION MARK}",
    )
    text = f"Holloway said the deal {opening}isn{apostrophe}t  fair{closing}. Marek said it was {opening}good{closing}."
    assert quotations(text) == ["isn't fair", "good"]
    assert missing_quotations(["isn't fair"], text) == []


def test_a_quotation_survives_inside_a_longer_quoted_span_but_not_as_paraphrase_or_unquoted_text() -> None:
    expected = ["good day"]
    assert missing_quotations(expected, 'He called it "a good day for Britain".') == []
    assert missing_quotations(expected, "He called it a good day.") == expected
    assert missing_quotations(expected, 'He called it a "great day".') == expected
    assert missing_quotations(expected, 'He called it a "Good day".') == expected


def test_a_rewrite_that_reorders_and_retells_the_narration_keeps_every_quotation() -> None:
    rewrite = (
        "The Treasury believes the deal could add up to £12bn a year to the UK economy, and the prime minister "
        'called it a "good day" for Britain and Europe. In Brussels, Ilse Marek said the EU remains "open to '
        'have the closest possible relationship". At home, Tess Holloway said it "isn\'t fair", while Owen '
        'Birch went further and called it a "betrayal of the British people".'
    )
    assert missing_quotations(UK_EU.quotations, rewrite) == []
    assert narration_similarity(UK_EU.input, rewrite) < 0.75


def test_reflowing_the_source_is_still_a_copy_and_dropping_a_quote_is_caught() -> None:
    reflowed = UK_EU.input.replace("\n", "\n\n")
    assert narration_similarity(UK_EU.input, reflowed) == 1
    assert missing_quotations(UK_EU.quotations, reflowed) == []
    softened = UK_EU.input.replace('"betrayal of the British people"', "a betrayal")
    assert missing_quotations(UK_EU.quotations, softened) == ["betrayal of the British people"]


def test_quote_safe_keeps_the_indices_of_drafts_with_every_quotation() -> None:
    reflowed = UK_EU.input.replace("\n", "\n\n")
    softened = UK_EU.input.replace('"isn\'t fair"', "unfair")
    assert quote_safe(UK_EU.quotations, [softened, reflowed, softened, UK_EU.input]) == [1, 3]
    assert quote_safe(UK_EU.quotations, [softened]) == []
    assert quote_safe([], [softened]) == [0]


def test_preserve_spoken_punctuation_and_spaces_when_rewriting_attribution() -> None:
    source = 'Ivo (projectionist): \u201cStart  at frame eight.\u201d Mei (composer): "Which take?"'
    spans = quotation_spans(source)
    gaps = ["At rehearsal, projectionist Ivo said,", "Composer Mei asked,", ""]
    assert interleave_quotations(spans, gaps) == (
        'At rehearsal, projectionist Ivo said, \u201cStart  at frame eight.\u201d Composer Mei asked, "Which take?"'
    )


def test_preserve_repeated_words_as_distinct_quotations_and_curly_single_quotes() -> None:
    source = "Mira said, \u2018We\u2019ll see.\u2019 Adam said, \u2018We\u2019ll see.\u2019"
    spans = quotation_spans(source)
    assert spans == ["\u2018We\u2019ll see.\u2019", "\u2018We\u2019ll see.\u2019"]
    assert interleave_quotations(spans, ["Mira said,", "\n\nAdam added,", ""]) == (
        "Mira said, \u2018We\u2019ll see.\u2019\n\nAdam added, \u2018We\u2019ll see.\u2019"
    )


@pytest.mark.parametrize(
    "source", ['She measured an 8" disc and a 3" disc.', 'She said \u201cwait.\u201d He added "more.']
)
def test_uncertain_delimiters_keep_the_ordinary_path(source: str) -> None:
    assert quotation_spans(source) == []


@pytest.mark.parametrize("gaps", [["Mira said,"], ["Mira said then quoted 'no',", "."], ["Mira said,", '" and left.']])
def test_malformed_or_inserted_direct_speech_is_rejected(gaps: list[str]) -> None:
    with pytest.raises(ValueError, match="quotation"):
        interleave_quotations(['"tomorrow"'], gaps)


def test_report_keeps_an_uncertain_schedule_and_the_scope_of_its_pronoun() -> None:
    source = 'Lila said "safe to unpack" but added the next firing might slip by one day. Nobody has moved it yet.'
    spans = quotation_spans(source)
    gaps = narration_gaps(source, spans)
    assert (
        edit_narration(
            spans,
            gaps,
            ["Lila called it", "; nobody has moved the batch yet."],
        )
        == 'Lila called it "safe to unpack" but added the next firing might slip by one day. Nobody has moved it yet.'
    )


def test_an_editor_cannot_strengthen_a_condition_or_attach_a_new_cause() -> None:
    source = 'At the dock, Jo said "ready" only if the permit comes in. Lee asked "Today?" We filed both sheets.'
    spans = quotation_spans(source)
    gaps = narration_gaps(source, spans)
    assert (
        edit_narration(
            spans,
            gaps,
            ["Jo said at the dock,", " if and only if the permit comes in. Lee asked", " So we filed both sheets."],
        )
        == 'Jo said at the dock, "ready" only if the permit comes in. Lee asked "Today?" We filed both sheets.'
    )


def test_unowned_notes_do_not_become_a_personal_report() -> None:
    source = 'Rehearsal notes. Ivo: "Start." Mei: "Where?"'
    spans = quotation_spans(source)
    gaps = narration_gaps(source, spans)
    assert edit_narration(spans, gaps, ["According to my rehearsal notes, our Ivo said,", " Mei asked,", ""]) == (
        'Rehearsal notes. Ivo: "Start." Mei: "Where?"'
    )


def test_report_restores_an_invented_audience_without_losing_supported_role_edits() -> None:
    source = 'The bridge inspector, Rana Pei, said, "Fine." Observer Mo: "Which side?"'
    spans = quotation_spans(source)
    gaps = narration_gaps(source, spans)
    assert edit_narration(spans, gaps, ["Bridge inspector Rana Pei told reporters,", " Observer Mo asked,", ""]) == (
        'The bridge inspector, Rana Pei, said, "Fine." Observer Mo: "Which side?"'
    )


def test_equivalence_check_reverts_only_disputed_narration() -> None:
    source = 'The reader, Mel, said, "Wait." Mo: "Where?"'
    proposal = 'Reader Mel said with concern, "Wait." Mo asked, "Where?"'
    spans = quotation_spans(source)
    assert verified_narration(source, proposal, spans, [False, True, True]) == (
        'The reader, Mel, said, "Wait." Mo asked, "Where?"'
    )
    with pytest.raises(ValueError, match="verdict"):
        verified_narration(source, proposal, spans, [True])


def test_labels_in_a_log_keep_the_words_without_assigning_a_writer_or_reporter() -> None:
    source = 'Intake log / Tuesday. Clerk Ben Dai: "Red jar." Analyst Ira Moss: "Which shelf?" No answer arrived.'
    spans = quotation_spans(source)
    gaps = narration_gaps(source, spans)
    proposal = edit_narration(spans, gaps, ["Clerk Ben Dai wrote,", " Analyst Ira Moss heard,", ""])
    assert reporting_layout(source, proposal, spans) == (
        'Intake log / Tuesday.\n\nClerk Ben Dai: "Red jar."\nAnalyst Ira Moss: "Which shelf?"\n\nNo answer arrived.'
    )


def test_attribution_in_the_minutes_leaves_their_author_unspecified() -> None:
    source = 'Eve said, "Dry." In the minutes, Mo called the second one "damp".'
    spans = quotation_spans(source)
    gaps = narration_gaps(source, spans)
    assert edit_narration(spans, gaps, ["Eve said,", " Mo wrote in the minutes that the second one was", "."]) == source


def test_explicit_record_routes_and_renders_even_under_an_ordinary_plan() -> None:
    source = (
        'Intake log / Tuesday. Clerk Ben Dai: "Only the red jar." Analyst Ira Moss: "Which shelf?" '
        "No answer arrived before five. We left the jar at intake."
    )
    spans = report_quotations(source, classified=False)
    assert len(spans) == 2
    assert not any(editable_narration(gap) for gap in narration_gaps(source, spans))
    assert reporting_layout(source, source, spans) == (
        'Intake log / Tuesday.\n\nClerk Ben Dai: "Only the red jar."\nAnalyst Ira Moss: "Which shelf?"\n\n'
        "No answer arrived before five. We left the jar at intake."
    )


@pytest.mark.parametrize(
    "source",
    [
        'I changed "red" to "blue" and closed the editor.',
        'The clerk wrote: "Wait." We left the jar alone.',
        'Field label: "Name" Example: "Jo"',
        'Ben: "Red." / Ira: "Where?"',
        'Ben: "Wait." Ira: "Where?". The next note was illegible.',
    ],
)
def test_ordinary_quotation_mentions_and_unsupported_layouts_stay_on_normal_path(source: str) -> None:
    assert report_quotations(source, classified=False) == []
