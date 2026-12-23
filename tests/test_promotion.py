import pytest

from voiceify.promotion import ClaimCorrection, PromotionReview, corrected_promotion


def test_restore_a_hypothetical_and_drop_an_unsupported_retention_claim() -> None:
    source = "I think paid swaps could help. Flexible teams will win the race for the best staff."
    draft = "We are offering paid swaps. Flexible teams will hire and retain the best staff."
    corrections = [
        ClaimCorrection(
            source_span="I think paid swaps could help.",
            draft_span="We are offering paid swaps.",
            replacement="I think paid swaps could help.",
        ),
        ClaimCorrection(
            source_span="win the race for the best staff", draft_span="hire and retain", replacement="hire"
        ),
    ]
    assert corrected_promotion(source, draft, corrections) == (
        "I think paid swaps could help. Flexible teams will hire the best staff."
    )
    assert corrected_promotion(source, draft, []) == draft


def test_refuse_corrections_without_unique_draft_text_and_literal_source_evidence() -> None:
    with pytest.raises(ValueError, match="unanchored"):
        corrected_promotion(
            "may try",
            "will try; will try",
            [ClaimCorrection(source_span="may try", draft_span="will try", replacement="may try")],
        )
    with pytest.raises(ValueError, match="unanchored"):
        corrected_promotion(
            "may try",
            "will try",
            [ClaimCorrection(source_span="has tried", draft_span="will try", replacement="has tried")],
        )


def test_corrections_cannot_overlap_or_remove_the_entire_rewrite() -> None:
    source = "We tried the shift."
    with pytest.raises(ValueError, match="overlapping"):
        corrected_promotion(
            source,
            source,
            [
                ClaimCorrection(source_span=source, draft_span="We tried", replacement="We tried"),
                ClaimCorrection(source_span=source, draft_span="tried the shift", replacement="tried the shift"),
            ],
        )
    with pytest.raises(ValueError, match="empty"):
        corrected_promotion(source, source, [ClaimCorrection(source_span=source, draft_span=source, replacement="")])


def test_independent_reader_can_remove_an_invented_action_without_losing_the_hypothesis() -> None:
    source = "I think publishing the late timetable might help. We have not asked yet."
    draft = "We are changing how we run the buses. Publishing a late timetable might help. We have not asked yet."
    review = PromotionReview(
        confirmed_actions="No changed bus operation or offer is announced.",
        comparative_outcome="none",
        corrections=[
            ClaimCorrection(
                source_span="I think publishing the late timetable might help.",
                draft_span="We are changing how we run the buses. Publishing a late timetable might help.",
                replacement="I think publishing the late timetable might help.",
            )
        ],
    )
    assert corrected_promotion(source, draft, review.corrections) == source
