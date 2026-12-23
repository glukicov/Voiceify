"""Render announced speakers in programme order without asking a generator to typeset names or newlines."""

from typing import Any, Self

from pydantic import BaseModel, model_validator

from voiceify.emoji import EmojiChoice, emoji_schema, plain_text

type SpeakerGroups = tuple[tuple[str, ...], ...]

INSTRUCTION = """Write the announcement as the author might send it to someone deciding whether to come. Use the source
for every fact and the excerpts for rhythm. The names for the speaker lines are already typeset in programme order.
Write opening, descriptions, closing and invitation. Open with a short natural introduction to the event, its date,
venue and anything the original says about the lineup as a whole. Keep who hosts it exactly as stated.

Give each named speaker or joint presentation their own line by supplying one description for each fixed label,
in exactly the order given. The gateway prints the name and then the description. Write the words that read
naturally AFTER the name, such as "(full role at employer), on the topic" or "will show ...". Keep the actual title,
affiliation, topic, number and level of commitment together. Do not repeat the fixed name in its description.
A speaker with no details needs only the fixed name; its description can be empty. Keep co-presenters together.

Use closing for any remaining facts such as a moderator's role, the running order, cost, booking instructions,
permission to attend or restrictions. Use invitation only for a separate, genuinely social closing the original
supports. Keep merely practical RSVP instructions in closing. Leave either field empty where there is no such
content. Preserve the author's point of view and draw warmth from the source without adding a greeting or excitement."""

EMOJI_INSTRUCTION = """
Write the fields without adding new emoji directly. If the original warrants a playful or excited opening or a warm
social invitation, choose one fitting mark for just that moment, ideally one the excerpts already use. Copy a short,
unique phrase from opening or invitation ending at the right sentence or line break into emoji_after, including
punctuation. Set emoji to none and leave emoji_after empty for routine logistics, speaker details and booking terms, or
if an existing mark already does the job."""


def speaker_labels(source: str, groups: SpeakerGroups) -> tuple[str, ...]:
    """Build each line's label exclusively from the names actually present in the announcement."""
    if len(groups) < 2 or not all(groups):
        return ()
    labels = []
    for names in groups:
        if any(not name.strip() or name != name.strip() or "\n" in name or name not in source for name in names):
            return ()
        labels.append(" and ".join([", ".join(names[:-1]), names[-1]]) if len(names) > 1 else names[0])
    return tuple(labels)


def announcement_schema(size: int, *, expressive_emoji: bool) -> dict[str, Any]:
    """Constrain the number of descriptions to the number of distinct presenting slots."""
    schema = {
        "type": "OBJECT",
        "properties": {
            "opening": {"type": "STRING"},
            "descriptions": {"type": "ARRAY", "items": {"type": "STRING"}, "minItems": size, "maxItems": size},
            "closing": {"type": "STRING"},
            "invitation": {"type": "STRING"},
        },
        "required": ["opening", "descriptions", "closing", "invitation"],
        "propertyOrdering": ["opening", "descriptions", "closing", "invitation"],
    }
    return emoji_schema(schema) if expressive_emoji else schema


class Announcement(BaseModel):
    """The editor supplies prose around the fixed speaker names."""

    opening: str
    descriptions: list[str]
    closing: str
    invitation: str = ""
    emoji: str = ""
    emoji_after: str = ""

    @model_validator(mode="after")
    def _opening_present(self) -> Self:
        if not self.opening.strip():
            raise ValueError("missing announcement opening")
        return self

    def render(self, labels: tuple[str, ...], *, choice: EmojiChoice | None = None) -> str:
        """Keep the roster on distinct lines and limit any new social mark to the prose around it."""
        lines = []
        for name, description in zip(labels, self.descriptions, strict=True):
            detail = " ".join(description.split())
            space = " " if detail and detail[0] not in ",.;:" else ""
            lines.append(f"{name}{space}{detail}")
        opening, invitation = self.opening.strip(), self.invitation.strip()
        roster, closing = "\n".join(lines), self.closing.strip()
        text = "\n\n".join(filter(None, (opening, roster, closing, invitation)))
        if choice is not None:
            anchor = plain_text(self.emoji_after).strip()
            if anchor and (anchor in plain_text(opening) or anchor in plain_text(invitation)):
                choice.mark, choice.anchor = self.emoji, anchor
        return text
