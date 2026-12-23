"""Measure common tells of generic AI prose, for regression tests and evaluation reports only.

Generation never reads these lists: the writer and editor are steered by the author's own passages. This module only
checks the result, so a release that reintroduces the tells fails its gate instead of shipping.
"""

import re
from collections import Counter

from pydantic import BaseModel

from voiceify.quotes import MARKS

QUOTED = re.compile(r'"[^"\n]*"|`[^`\n]*`')
DASHES = re.compile(r"\u2014|\s\u2013\s|\s--\s")
CONTRASTS = re.compile(
    r"\b(?:isn't|is not|wasn't|was not|aren't|are not|doesn't|don't|it's not|not just|not only|not simply|not merely)"
    r"\b[^.!?\n]{0,80}?(?:[;,:\u2014]\s*|\s)(?:it's|it is|it was|it can|but|we're|they're|this is|that's)\b",
    re.IGNORECASE,
)
FRAGMENT_TRIPLET = re.compile(r"(?:^|[.!?]\s+)((?:[A-Z][^.!?\n]{0,30}[.!?]\s+){2}[A-Z][^.!?\n]{0,30}[.!?])")
BUZZWORDS = (
    "delve",
    "leverage",
    "seamless",
    "seamlessly",
    "robust",
    "game-changer",
    "game-changing",
    "paradigm shift",
    "unlock",
    "empower",
    "empowering",
    "journey",
    "landscape",
    "tapestry",
    "testament",
    "elevate",
    "supercharge",
    "cutting-edge",
    "revolutionize",
    "revolutionise",
    "transformative",
    "synergy",
)
OPENERS = (
    "in today's",
    "here's the thing",
    "let's dive in",
    "moreover",
    "furthermore",
    "it's worth noting",
    "in conclusion",
    "at the end of the day",
)


class SlopReport(BaseModel):
    """Counts of each tell found outside quotations and code spans."""

    dashes: int
    contrasts: int
    triplets: int
    buzzwords: dict[str, int]
    openers: dict[str, int]

    @property
    def total(self) -> int:
        """All tells together, for comparing an output with its input."""
        return self.dashes + self.contrasts + self.triplets + sum(self.buzzwords.values()) + sum(self.openers.values())


def slop(text: str) -> SlopReport:
    """Count the tells in ``text``; quoted speech and code are ignored because they are not the writer's choice."""
    prose = QUOTED.sub(" ", text.translate(MARKS))
    lowered = prose.casefold()
    words = Counter(re.findall(r"[a-z][a-z'-]*", lowered))
    phrases = {term: lowered.count(term) for term in BUZZWORDS if " " in term}
    buzz = {term: words[term] for term in BUZZWORDS if " " not in term} | phrases
    return SlopReport(
        dashes=len(DASHES.findall(prose)),
        contrasts=len(CONTRASTS.findall(prose)),
        triplets=len(FRAGMENT_TRIPLET.findall(prose)),
        buzzwords={term: count for term, count in buzz.items() if count},
        openers={term: lowered.count(term) for term in OPENERS if term in lowered},
    )
