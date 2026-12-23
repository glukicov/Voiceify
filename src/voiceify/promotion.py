"""Apply the independent promotional fidelity reader's local corrections to the completed piece."""

from pydantic import BaseModel, Field


class ClaimCorrection(BaseModel):
    """Pin each proposed change to both the actual rewrite and its evidence in the original."""

    source_span: str
    draft_span: str
    replacement: str


class PromotionReview(BaseModel):
    """Require a fresh reading of actual commitments and comparison outcomes before correcting the draft."""

    confirmed_actions: str = Field(min_length=1)
    comparative_outcome: str = Field(min_length=1)
    corrections: list[ClaimCorrection]


def corrected_promotion(source: str, draft: str, corrections: list[ClaimCorrection]) -> str:
    """Retain the drafted voice outside independently flagged spans, applying offsets from the same original draft."""
    changes = []
    for correction in corrections:
        old, evidence = correction.draft_span, correction.source_span
        if not old.strip() or not evidence.strip() or evidence not in source or draft.count(old) != 1:
            raise ValueError("unanchored promotional correction")
        start = draft.index(old)
        changes.append((start, start + len(old), correction.replacement))
    end = len(draft)
    result = draft
    for start, stop, replacement in sorted(changes, reverse=True):
        if stop > end:
            raise ValueError("overlapping promotional corrections")
        result = result[:start] + replacement + result[stop:]
        end = start
    if not result.strip():
        raise ValueError("empty corrected promotion")
    return result.strip()
