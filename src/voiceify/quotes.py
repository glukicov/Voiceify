"""Direct quotations in reported speech, shared by the gateway's guard and the voice evaluator."""

import re
from collections.abc import Sequence
from difflib import SequenceMatcher

MARKS = str.maketrans({"\u201c": '"', "\u201d": '"', "\u201e": '"', "\u2018": "'", "\u2019": "'"})
QUOTED = re.compile(r'"([^"\n]+)"')


def quotations(text: str) -> list[str]:
    """Every double-quoted span, with curly marks and apostrophes normalised and whitespace collapsed."""
    return [" ".join(span.split()) for span in QUOTED.findall(text.translate(MARKS))]


def missing_quotations(expected: list[str], rewrite: str) -> list[str]:
    """The expected quotations that no quoted span of the rewrite contains word for word."""
    kept = quotations(rewrite)
    return [quote for quote in expected if not any(" ".join(quote.translate(MARKS).split()) in span for span in kept)]


def narration_similarity(original: str, rewrite: str) -> float:
    """Ordered word reuse outside the quotations, so a quote-heavy copy edit still scores as copying."""
    narration = [re.findall(r"\w+", QUOTED.sub(" ", text.translate(MARKS)).casefold()) for text in (original, rewrite)]
    return round(SequenceMatcher(None, *narration, autojunk=False).ratio(), 3)


def quote_safe(expected: list[str], drafts: Sequence[str]) -> list[int]:
    """Indices of the drafts that keep every expected quotation, in order."""
    return [index for index, draft in enumerate(drafts) if not missing_quotations(expected, draft)]


_DELIMITED = re.compile(
    r"""(?<!\w)(?:"(?=\S)[^"]+?(?<=\S)"|\u201c(?=\S)[^\u201c\u201d]+?(?<=\S)\u201d|"""
    r"""\u2018(?=\S)[^\u2018]+?(?<=\S)\u2019|'(?=\S)[^\n]+?(?<=\S)')(?!\w)"""
)
_DOUBLE_OR_OPENING = re.compile(r'["\u201c\u201d\u201e\u2018\u00ab\u00bb]')


def quotation_spans(source: str) -> list[str]:
    """Keep literal source delimiters and contents, declining ambiguous pairings or measurements."""
    spans = []
    offset = 0
    for match in _DELIMITED.finditer(source):
        if _DOUBLE_OR_OPENING.search(source, offset, match.start()):
            return []
        spans.append(match[0])
        offset = match.end()
    return [] if _DOUBLE_OR_OPENING.search(source, offset) else spans


def interleave_quotations(spans: Sequence[str], gaps: Sequence[str]) -> str:
    """Render each immutable quotation once with the editor's opening, transitions and closing."""
    if not spans or len(gaps) != len(spans) + 1:
        raise ValueError("expected one narration slot before, between and after the quotations")
    if any(_DOUBLE_OR_OPENING.search(gap) or _DELIMITED.search(gap) for gap in gaps):
        raise ValueError("unexpected quotation in narration")
    pieces = [gaps[0]]
    for span, gap in zip(spans, gaps[1:], strict=True):
        if pieces[-1] and not pieces[-1][-1].isspace() and pieces[-1][-1] not in "([":
            pieces.append(" ")
        pieces.append(span)
        if gap[:1].isalnum():
            pieces.append(" ")
        pieces.append(gap)
    return "".join(pieces).strip()


_REPORT_LIMIT = re.compile(
    r"\b(?:may|might|could|would|unless|if|whether|only|until|at most|at least|up to|"
    r"estimate[ds]?|believe[ds]?|suggest(?:s|ed)?|perhaps|possible|possibly|not|no|none|nobody|neither|never)\b|n't\b",
    re.IGNORECASE,
)
_RECORD = re.compile(
    r"\b(?:logbooks?|logs?|notebooks?|minutes|transcripts?|ledgers?|registers?|diaries|diary|"
    r"records?|reports?|entries|notes?|memos?|messages?|letters?|emails?)\b",
    re.IGNORECASE,
)
_NEW_RELATION = re.compile(
    r"\b(?:so|because|since|therefore|thus|hence|as a result|which is why|that's why|"
    r"told|informed|warned|reminded|addressed|insisted|admitted|immediately|eventually|already|finally|all|every|"
    r"wrote|heard|recorded|penned|emailed|texted|whispered|shouted|aloud|only|i|my|me|our|ours|us|we)\b",
    re.IGNORECASE,
)


def narration_gaps(source: str, spans: Sequence[str]) -> list[str]:
    """Keep the opening, transitions and ending with the quotations they originally introduced or followed."""
    gaps = []
    offset = 0
    for span in spans:
        start = source.index(span, offset)
        gaps.append(source[offset:start])
        offset = start + len(span)
    return [*gaps, source[offset:]]


def editable_narration(gap: str) -> bool:
    """Leave a reporter's uncertainty, bounds and negation in their original sentence context."""
    return bool(re.search(r"\w", gap)) and not (
        gap.rstrip().endswith(":") or _RECORD.search(gap) or _REPORT_LIMIT.search(gap.translate(MARKS))
    )


def edit_narration(spans: Sequence[str], originals: Sequence[str], edits: Sequence[str]) -> str:
    """Keep each edit in its source position, restoring the local text when a new relationship appears."""
    if len(edits) != len(originals):
        raise ValueError("wrong number of narration slots for the quotations")
    gaps = []
    for original, edit in zip(originals, edits, strict=True):
        source_relations = set(_NEW_RELATION.findall(original.translate(MARKS).casefold()))
        new_relations = set(_NEW_RELATION.findall(edit.translate(MARKS).casefold())) - source_relations
        if editable_narration(original) and editable_narration(edit) and not new_relations:
            gaps.append(edit)
        else:
            gaps.append(original)
    return interleave_quotations(spans, gaps)


def verified_narration(original: str, proposal: str, spans: Sequence[str], keep: Sequence[bool]) -> str:
    """Restore the exact local wording for any slot that failed independent comparison with the original."""
    sources, edits = narration_gaps(original, spans), narration_gaps(proposal, spans)
    if len(keep) != len(sources):
        raise ValueError("wrong number of narration verdicts")
    verified = [edit if accepted else source for source, edit, accepted in zip(sources, edits, keep, strict=True)]
    return interleave_quotations(spans, verified)


def _turn_layout(gaps: Sequence[str]) -> bool:
    """Recognise the supported source boundaries around two or more labelled turns."""
    tail = gaps[-1].lstrip()
    return (
        len(gaps) >= 3
        and all(gap.rstrip().endswith(":") for gap in gaps[:-1])
        and all(gap.lstrip()[:1].isalnum() for gap in gaps[1:-1])
        and (not tail or tail[:1].isalnum())
    )


def report_quotations(original: str, *, classified: bool) -> list[str]:
    """Also protect explicit quotation turns when an otherwise clear record is planned as everyday prose."""
    spans = quotation_spans(original)
    if classified or len(spans) < 2:
        return spans if classified else []
    gaps = narration_gaps(original, spans)
    if _turn_layout(gaps) and (_RECORD.search(gaps[0]) or any(quote[-2] in ".!?" for quote in spans)):
        return spans
    return []


def reporting_layout(original: str, proposal: str, spans: Sequence[str]) -> str:
    """Display a sequence of labelled quotations as turns while keeping any following narrative separate."""
    gaps = narration_gaps(original, spans)
    if not _turn_layout(gaps):
        return proposal
    labels = [gap.strip() for gap in gaps[:-1]]
    heading = re.fullmatch(r"(.+?(?:\s/\s|\b(?:log|notes|minutes)\b)[^.!?\n]*[.!?])\s+(.+:)", labels[0], re.I)
    lines = []
    if heading:
        lines.extend([heading[1], ""])
        labels[0] = heading[2]
    lines.extend(f"{label} {quote}" for label, quote in zip(labels, spans, strict=True))
    tail = narration_gaps(proposal, spans)[-1].strip()
    if tail and not tail[:1].isalnum():
        return proposal
    if tail:
        lines.extend(["", tail])
    return "\n".join(lines)
