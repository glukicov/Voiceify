"""Place a single mark at the social or comic beat chosen by the voice editor."""

from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import regex

from voiceify.quotes import narration_gaps, quotation_spans

MARKS = ("🤠", "🎉", "😅", "🙌", "👀", "🎤", "🚀")
GRAPHEME = regex.compile(r"\X")
EMOJI_GLYPH = regex.compile(
    r"(?V1)\p{Emoji_Presentation}|[\p{Extended_Pictographic}&&[^\u0000-\uFFFF]]|"
    r"\p{Emoji}\ufe0f|[#*0-9]\ufe0f?\u20e3|\p{Extended_Pictographic}\u200d"
)
PLAN_INSTRUCTION = """
After the usual content plan, decide whether THIS author has given a reader a specific moment that would carry
a social or expressive emoji in the author's writing. It could be a genuine welcome, a personal milestone worth sharing,
the narrator's excitement or thanks, a concrete comic reversal, or wordplay tied to something that actually happened.
A neutrally phrased social post can still have that moment. In a mixed piece, distinguish the author's reaction from
the technical or practical information around it.

For emoji_evidence copy one exact span of the original, long enough to show that moment. The writer will decide
how to express it. If the grounds are just a generic maxim interchangeable with any company's slogan, a sales
superlative, an event name, a booking procedure, a measurement, sensitive news, or somebody ELSE's reaction,
return the empty string. A concrete operational change next to a motivational slogan does not turn that slogan into
a personal achievement or a joke. Do not infer pride, excitement or humour that the text doesn't convey."""
INSTRUCTION = """
Write the complete repair in the author's voice and use no new emoji in that field. The source beat supplied after the
drafts is the only candidate for a new mark. Keep what makes it work: if the joke turns on a particular word, keep
the setup and that word together. Preserve the actual point of a milestone or invitation. A mark cannot compensate
for losing the punchline or make generic business framing sound personal. Trim that framing as usual.

When the rewritten beat still earns a wink, put ONE fitting mark in emoji. Prefer a mark the author's
excerpts already use for a playful payoff, an earned moment of excitement or a warm aside. Copy the last few unique
words from that sentence or line of repair into emoji_after, including its final punctuation. If the cited moment would
read better plain or its meaning did not survive, set emoji to 'none' and leave emoji_after empty. Do not move the mark
to a different line or to practical details."""


def grounded_beat(source: str, evidence: str, *, promotional_frame: str = "") -> str:
    """The planner must point to the narrator's own words in a passage that still needs a mark."""
    evidence = evidence.strip()
    if not evidence or has_emoji(source):
        return ""
    if promotional_frame and (evidence in promotional_frame or promotional_frame in evidence):
        return ""
    return evidence if any(evidence in gap for gap in narration_gaps(source, quotation_spans(source))) else ""


def emoji_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Preserve the ordinary editor's required fields and request placement after it has written the passage."""
    order = [*schema.get("propertyOrdering", schema["required"]), "emoji", "emoji_after"]
    return {
        **schema,
        "properties": {
            **schema["properties"],
            "emoji": {"type": "STRING", "enum": ["none", *MARKS]},
            "emoji_after": {"type": "STRING"},
        },
        "required": [*schema["required"], "emoji", "emoji_after"],
        "propertyOrdering": order,
    }


def place_emoji(rewrite: str, *, anchor: str, mark: str) -> str:
    """Leave prose intact if the optional mark cannot be placed at an unambiguous, unquoted sentence or line end."""
    anchor = anchor.strip()
    if mark not in MARKS or not anchor or has_emoji(rewrite) or rewrite.count(anchor) != 1:
        return rewrite
    masked = rewrite
    for quote in quotation_spans(rewrite):
        masked = masked.replace(quote, " " * len(quote))
    if anchor not in masked:
        return rewrite
    end = rewrite.index(anchor) + len(anchor)
    tail = rewrite[end:]
    if tail and not (tail.startswith("\n") or (tail[0].isspace() and anchor.endswith((".", "!", "?", "…")))):
        return rewrite
    return f"{rewrite[:end]} {mark}{tail}"


@dataclass(frozen=True)
class _Mark:
    text: str
    start: int
    end: int


def _marks(text: str) -> Iterator[_Mark]:
    for cluster in GRAPHEME.finditer(text):
        glyph = cluster.group()
        if "\ufe0e" not in glyph and EMOJI_GLYPH.search(glyph):
            yield _Mark(glyph, cluster.start(), cluster.end())


def has_emoji(text: str) -> bool:
    """Count emoji presentation and pictographic sequences as whole Unicode graphemes."""
    return next(_marks(text), None) is not None


def _source_stop(source: str, before: str, after: str) -> str:
    """Recover sentence punctuation only when the source identifies that same word boundary uniquely."""
    left = regex.search(r"(?<!\w)(\w+(?:[ \t]+\w+){1,2})$", before)
    if not source or not left:
        return ""
    words = left[1].split()
    phrase = r"\s+".join(map(regex.escape, words))
    if after and not after.startswith(("\n", "\r")):
        right = regex.match(r"(\w+)[ \t]+(\w+)\b", after)
        if not right:
            return ""
        following = r"\s+" + r"\s+".join(map(regex.escape, right.groups())) + r"\b"
    elif len(words) == 3:
        following = r"(?=\s|$)"
    else:
        return ""
    pattern = rf"(?<!\w){phrase}([.!?…]+){following}"
    matches = list(regex.finditer(pattern, source, flags=regex.I))
    return matches[0][1] if len(matches) == 1 else ""


def _remove(text: str, spans: list[tuple[int, int]], *, source: str = "") -> str:
    """Remove marked intervals, repairing only the space immediately touching each deletion."""
    if not spans:
        return text
    runs: list[tuple[int, int]] = []
    for start, end in spans:
        if runs and not text[runs[-1][1] : start].strip(" \t"):
            runs[-1] = (runs[-1][0], end)
        else:
            runs.append((start, end))
    pieces = []
    cursor = 0
    for start, end in runs:
        left, right = start, end
        while left > cursor and text[left - 1] in " \t":
            left -= 1
        while right < len(text) and text[right] in " \t":
            right += 1
        before, after = text[left - 1 : left], text[right : right + 1]
        if not before or before in "\r\n":
            space = text[left:start]
        elif not after or after in ".,;:!?…)]}\u201d\u2019'\"\r\n":
            space = ""
        else:
            space = text[left:start] or text[end:right] or (" " if before.isalnum() and after.isalnum() else "")
        stop = _source_stop(source, text[max(0, left - 120) : left], text[right : right + 120]) if source else ""
        pieces.extend((text[cursor:left], stop, space))
        cursor = right
    return "".join([*pieces, text[cursor:]])


def plain_text(text: str, *, source: str = "") -> str:
    """Read a proposed anchor without any marks the generator leaked into the prose."""
    return _remove(text, [(m.start, m.end) for m in _marks(text)], source=source)


def _protect_quotes(source: str, text: str) -> tuple[str, list[tuple[int, int]]]:
    """Keep verbatim source quotations ahead of any competing uses of their marks in the narration."""
    saved: dict[str, list[str]] = defaultdict(list)
    for quote in quotation_spans(source):
        saved[plain_text(quote[1:-1])].append(quote)
    pieces: list[str] = []
    protected = []
    cursor = size = 0
    for quote in quotation_spans(text):
        start = text.index(quote, cursor)
        gap = text[cursor:start]
        pieces.append(gap)
        size += len(gap)
        cursor = start + len(quote)
        available = saved.get(plain_text(quote[1:-1]))
        if available:
            quote = available.pop(available.index(quote) if quote in available else 0)
            protected.append((size, size + len(quote)))
        pieces.append(quote)
        size += len(quote)
    return "".join([*pieces, text[cursor:]]), protected


def _restore_anchored(source: str, cleaned: str, missing: Counter[str]) -> str:
    """Restore a dropped source mark only beside a unique surviving phrase on the same side of it."""
    if not missing:
        return cleaned
    narration = cleaned
    for quote in quotation_spans(cleaned):
        narration = narration.replace(quote, " " * len(quote))
    changes: dict[int, list[str]] = defaultdict(list)
    for gap in narration_gaps(source, quotation_spans(source)):
        for mark in _marks(gap):
            if missing[mark.text] < 1:
                continue
            before = gap[: mark.start].rstrip(" \t").split("\n")[-1]
            after = gap[mark.end :].lstrip(" \t").split("\n")[0]
            for phrase, preceding in ((before, True), (after, False)):
                words = list(regex.finditer(r"\w+", phrase))
                if len(words) < 2:
                    continue
                anchor = (
                    phrase[words[max(0, len(words) - 3)].start() :]
                    if preceding
                    else phrase[: words[min(2, len(words) - 1)].end()]
                )
                hits = list(regex.finditer(regex.escape(anchor), narration, flags=regex.I))
                if len(hits) != 1:
                    continue
                position = hits[0].end() if preceding else hits[0].start()
                if preceding and cleaned[position : position + 1].isalnum():
                    continue
                if not preceding and position and cleaned[position - 1].isalnum():
                    continue
                changes[position].append((" " + mark.text) if preceding else (mark.text + " "))
                missing[mark.text] -= 1
                break
    for position in sorted(changes, reverse=True):
        cleaned = cleaned[:position] + "".join(changes[position]) + cleaned[position:]
    return cleaned


@dataclass
class EmojiChoice:
    """One request's separately nominated mark, applied after every model and factuality pass."""

    mark: str = ""
    anchor: str = ""

    def finish(self, source: str, body: str) -> str:
        """Allow source graphemes up to their source counts and at most one independently authorized new mark."""
        if not has_emoji(source):
            cleaned = plain_text(body, source=source)
            return place_emoji(cleaned, anchor=plain_text(self.anchor, source=source), mark=self.mark) or source
        text, protected = _protect_quotes(source, body)
        allowance = Counter(
            mark.text for gap in narration_gaps(source, quotation_spans(source)) for mark in _marks(gap)
        )
        excluded = []
        for mark in _marks(text):
            if any(left <= mark.start < right for left, right in protected):
                continue
            if allowance[mark.text] > 0:
                allowance[mark.text] -= 1
            else:
                excluded.append((mark.start, mark.end))
        return _restore_anchored(source, _remove(text, excluded, source=source), +allowance) or source
