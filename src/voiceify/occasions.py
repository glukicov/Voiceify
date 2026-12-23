"""Select writing examples by occasion using the training index's own scores."""

import re
from collections.abc import Mapping, Sequence

from voiceify.config import Occasion
from voiceify.features import Chunk
from voiceify.quotes import MARKS, QUOTED

SPEAKER = re.compile(
    r"\b(?:i(?:'ll be|'m| will be| am)|we(?:'ll be|'re| will be| are))\s+"
    r"(?:speaking at|hosting|presenting at|organising|organizing|giving\b[^.!?\n]{0,32}\b(?:talk|keynote|workshop))\b"
)
HOST = re.compile(
    r"\b(?:our\b[^.!?\n]{0,45}\b(?:event|meet[ -]?up|workshop|session|conference)|"
    r"(?:we|i)(?:'ve| have|'re| are|'m| am)? (?:booked|arranged|reserved|hosting|meeting))\b"
)
INVITATION = re.compile(r"\b(?:join|welcome|welcoming|rsvp|come|drop in|book|reply|next|back on|see you)\b")
INVESTIGATION = re.compile(
    r"\b(?:i|we)\s+(?:(?:then|also|just|first)\s+)?(?:measured|timed|profiled|benchmarked|tested|"
    r"ran|reran|traced|debugged|compared|reproduced|instrumented|checked|swapped|replaced|unplugged|put|retried)\b"
)
TECHNICAL_SUBJECT = re.compile(
    r"\b(?:data|database|query|queries|storage|cache|latency|throughput|memory|cpu|gpu|model|sensor|camera|"
    r"hardware|device|driver|build|compiler|deployment|service|server|queue|request|dashboard|file|log|"
    r"logger|export|import|network|process|code|script|pipeline|cluster|container|software|firmware)s?\b"
)
COMPARISON = re.compile(r"\b(?:same|both|only|still|again|before|after|instead|against|twice|from|back to)\b")
DECIMAL = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
NUMBER = rf"(?<![\w.]){DECIMAL}(?!\w)"
MEASUREMENT = re.compile(
    rf"(?<![\w.])(?P<value>{DECIMAL})\s*(?:"
    r"(?P<time>milliseconds?|microseconds?|seconds?|minutes?|hours?|ms|us|ns|mins?|secs?|s)|"
    r"(?P<memory>(?:[kmgt]i?)?bytes?|[kmgt]i?b)|"
    r"(?P<rate>fps|hz|khz|mhz|ghz|(?:frames?|requests?|rows?|tokens?|samples?) (?:a|per) second)|"
    r"(?P<percent>%|percent))(?=\W|$)"
)
SHARED_UNIT_AFTER = re.compile(
    rf"(?:[ \t]+[\w'-]+){{0,6}}[ \t]+(?:and|to|versus|vs\.?|against)[ \t]+(?P<value>{NUMBER})"
    r"(?=$|[^\w\s]|\s+(?:in|on|with|without|before|after|today|yesterday|now|then|this|last)\b)"
)
SHARED_UNIT_BEFORE = re.compile(rf"\bfrom\s+(?P<value>{NUMBER})\s+to\s+$")
MEASURED_RUNS = re.compile(
    r"\b(?:i|we)\s+(?:timed|benchmarked|profiled|measured)\s+"
    r"(?:(?:both|two|each)\s+(?:[\w-]+\s+){0,3}(?:runs?|queries|builds?|requests?|versions?|passes|trials?)\b"
    r"|(?:[\w-]+\s+){0,6}twice\b)"
)
SINGLE_QUOTE = re.compile(r"(?<!\w)'(?=\S).*?(?<=\S)'(?!\w)", re.DOTALL)
REPORTED_QUOTE = re.compile(r"""\b(?:said|reported|wrote|announced|posted|quoted)\s*[:,]?\s*["']""")

PROFILE_CONTEXT = re.compile(r"\bmy (?:name is|homepage|website|site|portfolio)\b")
PERSONAL_CONTACT = re.compile(
    r"\b(?:contact me|(?:e-?mail|message) me|send me (?:a message|an? e-?mail)|write to me|"
    r"get in touch with me|reach out to me)\b"
)
NEGATED_CONTACT = re.compile(r"\b(?:never|not|don't|cannot|can't)\b[^.!?\n]{0,35}$")

PERSONAL_NARRATOR = re.compile(r"\b(?:i|my|we|our)\b", re.IGNORECASE)
EXPRESSIVE_MARK = re.compile(r"(?:[\U0001F300-\U0001FAFF]|[…]|\.{3}|[!?]{2})")
PARENTHETICAL = re.compile(r"\(([^()\n]+)\)")
ASIDE_PROSE = re.compile(r"\b(?:[A-Z]?[a-z]+|I)(?:\s+(?:[a-z']+|I)){2}\b|\b(?:I|we|it|my|our) [a-z']+|^[a-z]+ly$|[!?]$")
UNIT_RATIO = re.compile(r"(?:[a-z]+ ){1,2}per [a-z]+(?: squared| cubed)?", re.I)
SELF_REFERENCE = re.compile(r"\b(?i:I|we|me|my|mine|our|ours|myself|ourselves)\b|\bus\b")
QUESTION_ANSWER = re.compile(
    r"(?:^|(?<=[.!?])\s+)([^.!?\n]+)\?"
    r"(?!\s*\n[ \t]*[0-9]{1,3}[.)][ \t])\s+(\w[^.!?\n]*)(?=[.!]|$)"
)
REFERENCE_FRAME = re.compile(
    r"\b(?:FAQs?|(?:help|support|policy) (?:pages?|desks?|questions?)|(?:the|our) (?:manual|handbook|instructions)|"
    r"(?:his|her|their|\w+'s) (?:question|message|email|query)|"
    r"(?!i\b|we\b)\w+ (?:ask(?:s|ed)|wrote|want(?:s|ed) to know))\b",
    re.I,
)
REQUEST_QUESTION = re.compile(r"\b(?:your?|can|could|may|will|shall|should|must|do I)\b", re.I)
REQUEST_ANSWER = re.compile(r"(?:please )?(?:(?:tell|send|show|let) (?:me|us)|reply|any ideas)\b", re.I)


def personal_aside(source: str) -> bool:
    """Route a speaker's aside or self-answered narrative question, outside quoted speech and notation."""
    narration = SINGLE_QUOTE.sub(" ", QUOTED.sub(" ", source.translate(MARKS)))
    if PERSONAL_NARRATOR.search(narration) and (
        EXPRESSIVE_MARK.search(narration)
        or any(
            ASIDE_PROSE.search(aside) and not UNIT_RATIO.fullmatch(aside.strip())
            for aside in PARENTHETICAL.findall(narration)
        )
    ):
        return True
    for turn in QUESTION_ANSWER.finditer(narration):
        sentence, answer = turn.groups()
        question = re.split(r"[,;\u2013\u2014]|\s-\s", sentence)[-1].strip()
        setup = re.split(r"[.!?\n]", narration[: turn.start()].rstrip(".!? \n"))[-1].strip()
        if ":" in sentence or REFERENCE_FRAME.search(f"{setup} {sentence}"):
            continue
        if REQUEST_QUESTION.search(question) or REQUEST_ANSWER.match(answer):
            continue
        if SELF_REFERENCE.search(question):
            if re.match(r"\w+ we\b", question, re.I) and not re.search(
                r"\b(?:I|we|me|us)\b", f"{setup} {answer}", re.I
            ):
                continue
            return True
        if re.search(r"\b(?:who|whose)\b", question, re.I) and re.fullmatch(r"me|us|mine|ours", answer, re.I):
            return True
        if question.strip().lower() == "why" and re.match(r"(?:I|we)\b", setup, re.I):
            return True
    return False


def _event_invitation(text: str) -> bool:
    return bool(SPEAKER.search(text) or (HOST.search(text) and INVITATION.search(text)))


def investigation_candidate(source: str) -> bool:
    """Keep reported quotations and invitations on the ordinary plan, and request evidence only for personal figures."""
    text = source.translate(MARKS).casefold()
    return bool(
        re.search(r"\b(?:i|we|my|our)\b", text)
        and re.search(r"\d", text)
        and not (
            QUOTED.search(text) or SINGLE_QUOTE.search(text) or REPORTED_QUOTE.search(text) or _event_invitation(text)
        )
    )


NUMBERED_ITEM = re.compile(r"^[ \t]*([0-9]{1,3})[.)][ \t]+\S", re.MULTILINE)


def numbered_passage(source: str) -> bool:
    """Recognise a narrator who sets out distinct numbered items for a reader to follow."""
    normalized = source.translate(MARKS)
    if '"' in normalized:
        return False
    narration = SINGLE_QUOTE.sub(" ", normalized)
    items = list(NUMBERED_ITEM.finditer(narration))
    if len(items) < 2 or not PERSONAL_NARRATOR.search(narration, 0, items[0].start()):
        return False
    return all(int(item[1]) == expected for expected, item in enumerate(items, start=1))


def measured_comparison(narration: str) -> bool:
    """Recognise independent measurements or a shared unit in comparisons such as 'from 12 to 5 ms'."""
    if MEASURED_RUNS.search(narration):
        return True
    observed: dict[str, set[float]] = {}
    for measurement in MEASUREMENT.finditer(narration):
        value = float(measurement["value"].replace(",", ""))
        values = observed.setdefault(measurement.lastgroup or "", set())
        values.add(value)
        if len(values) > 1:
            return True
        adjacent = SHARED_UNIT_AFTER.match(narration, measurement.end()) or SHARED_UNIT_BEFORE.search(
            narration, 0, measurement.start()
        )
        if adjacent and float(adjacent["value"].replace(",", "")) != value:
            return True
    return False


def occasion_exemplars(
    source: str,
    *,
    reported: bool,
    enabled: frozenset[Occasion],
    ranked: Sequence[tuple[Chunk, float]],
    retrieved: list[str],
    performed_investigation: bool | None = None,
    references: Mapping[Occasion, Mapping[str, int]] | None = None,
) -> tuple[list[str], Occasion | None]:
    """Use complete opening paragraphs from two distinct training documents when role and affinity agree.

    The frozen BGE index supplies the scores for free. A weak match (cosine below 0.60) or a close content
    match across occasions (margin below 0.05) leaves topical retrieval in place. ``references`` names the event and
    technical chunks to score, and how many opening paragraphs of each to quote; without them those two are inactive.
    """
    if not enabled or reported or not retrieved:
        return retrieved, None
    text = source.translate(MARKS).casefold()
    if REPORTED_QUOTE.search(text):
        return retrieved, None
    narration = SINGLE_QUOTE.sub(" ", QUOTED.sub(" ", text))
    if "profile" in enabled and PROFILE_CONTEXT.search(narration):
        contact = PERSONAL_CONTACT.search(narration)
        if contact and not NEGATED_CONTACT.search(narration[: contact.start()]):
            return retrieved, "profile"
    event = _event_invitation(narration)
    technical = performed_investigation
    if technical is None:
        technical = bool(
            INVESTIGATION.search(narration) and COMPARISON.search(narration) and TECHNICAL_SUBJECT.search(narration)
        )
    if event == technical:
        return retrieved, None
    occasion: Occasion = "event" if event else "technical"
    if occasion not in enabled or (
        occasion == "technical" and performed_investigation is None and not measured_comparison(narration)
    ):
        return retrieved, None
    by_id = {chunk.id: (chunk.text, score) for chunk, score in ranked}
    references = references or {}
    own = references.get(occasion, {})
    rival = references.get("technical" if event else "event", {})
    if not own or not by_id.keys() >= own.keys() | rival.keys():
        return retrieved, None
    score = max(by_id[key][1] for key in own)
    other = max((by_id[key][1] for key in rival), default=-1.0)
    if score < 0.60 or score - other < 0.05:
        return retrieved, None
    excerpts = []
    originals = set()
    for key, paragraphs in own.items():
        if not paragraphs:
            continue
        original = by_id[key][0]
        excerpts.append("\n\n".join(original.split("\n\n")[:paragraphs]))
        originals.add(original)
    return (excerpts + [passage for passage in retrieved if passage not in originals])[: len(retrieved)], occasion
