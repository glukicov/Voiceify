import pytest

from voiceify.emoji import place_emoji


@pytest.mark.parametrize(
    ("rewrite", "anchor", "emoji", "expected"),
    [
        ("The lift worked. Finally!", "Finally!", "🤠", "The lift worked. Finally! 🤠"),
        ("It ran!\nSix bolts held it.", "ran!", "🎉", "It ran! 🎉\nSix bolts held it."),
        ("It worked.", "", "", "It worked."),
        ("It worked 🔦.", "worked", "🤠", "It worked 🔦."),
        ("A plan. A plan.", "A plan.", "🤠", "A plan. A plan."),
        ("It lay flat.", "It lay", "🤠", "It lay flat."),
        ("The door opened.", "The doors opened.", "🤠", "The door opened."),
        ("We sent it.", "sent it.", "!!!", "We sent it."),
        ("Rue said, “It worked! On Tuesday.”", "It worked!", "🤠", "Rue said, “It worked! On Tuesday.”"),
    ],
)
def test_an_optional_emoji_follows_only_one_unambiguous_beat(
    rewrite: str, anchor: str, emoji: str, expected: str
) -> None:
    assert place_emoji(rewrite, anchor=anchor, mark=emoji) == expected


def test_placement_schema_provides_a_nonempty_choice_for_no_emoji() -> None:
    from voiceify.emoji import emoji_schema

    schema = emoji_schema({"properties": {"repair": {"type": "STRING"}}, "required": ["repair"]})
    choices = schema["properties"]["emoji"]["enum"]
    assert "none" in choices
    assert all(choices)
    assert place_emoji("Hello.", anchor="Hello.", mark="none") == "Hello."


@pytest.mark.parametrize(
    ("source", "beat", "grounded"),
    [
        ("At last, I can wear both shoes!", "I can wear both shoes!", True),
        ("At last, I can wear both shoes!", "I love my new shoes!", False),
        ("Mara wrote, “The box is finally here!” I filed the slip.", "The box is finally here!", False),
        ("Come see the print on Sunday.", "", False),
        ("I tried the key. Finally. 🔑", "I tried the key.", False),
    ],
)
def test_new_placement_requires_a_verbatim_beat_outside_quoted_speech(source: str, beat: str, grounded: bool) -> None:
    from voiceify.emoji import grounded_beat

    assert bool(grounded_beat(source, beat)) is grounded


@pytest.mark.parametrize(("investigation", "lineup"), [(False, False), (True, False), (False, True), (True, True)])
def test_optional_beat_does_not_change_the_other_planning_fields(investigation: bool, lineup: bool) -> None:
    from voiceify.source_editor import planning_request

    _, baseline = planning_request(assess_investigation=investigation, assess_lineup=lineup)
    _, candidate = planning_request(assess_investigation=investigation, assess_lineup=lineup, assess_emoji=True)
    assert set(candidate["required"]) == set(baseline["required"]) | {"emoji_evidence"}
    assert "emoji_evidence" not in baseline["properties"]


def test_a_promotional_slogan_cannot_double_as_a_beat_while_a_separate_personal_aside_can() -> None:
    from voiceify.emoji import grounded_beat

    source = "Small shifts, big futures. I did a lap of the shed when the bulb lit."
    frame = "Small shifts, big futures."
    assert not grounded_beat(source, "big futures", promotional_frame=frame)
    assert grounded_beat(source, "I did a lap of the shed", promotional_frame=frame)


def test_body_cannot_inject_marks_in_operational_claims_or_between_a_number_and_unit() -> None:
    from voiceify.emoji import EmojiChoice

    source = "We switched two desks to forms. The other 15 bookings are open."
    generated = "🛠️ We switched two 💻 desks to forms 😎.\n\nThe other 15🔧bookings are open. 🏁"
    assert (
        EmojiChoice().finish(source, generated) == "We switched two desks to forms.\n\nThe other 15 bookings are open."
    )


def test_guard_recognises_whole_unicode_sequences_and_preserves_text_presentation_and_symbols() -> None:
    from voiceify.emoji import EmojiChoice

    source = "© 2026, ™, 1 → 2, ∆, ☀︎ and x². Good."
    generated = "© 2026, ™, 1 → 2, ∆, ☀︎ and x². 👩🏽‍🔧 🇬🇧 1️⃣ 🏴\U000e0067\U000e0062\U000e007f Good."
    assert EmojiChoice().finish(source, generated) == source


def test_author_mark_keeps_its_sequence_budget_and_quotes_take_priority_over_freeform_prose() -> None:
    from voiceify.emoji import EmojiChoice

    source = "A note: “Ready, team 👩🏽‍🔧!” Then we finished. 👍🏽 👍🏽"
    generated = "👩🏽‍🔧 A note: “Ready, team 👩🏽‍🔧!” Then we finished. 👍🏽 👍🏽 👍🏽"
    assert EmojiChoice().finish(source, generated) == source


def test_replaced_torch_can_return_to_its_preserved_beat_without_overwriting_a_nontrivial_edit() -> None:
    from voiceify.emoji import EmojiChoice

    source = "yoooo my shed got a LIGHT. hit the switch again. 🔦"
    generated = "The shed finally has a light! 💡 I hit the switch again."
    assert EmojiChoice().finish(source, generated) == "The shed finally has a light! I hit the switch again. 🔦"
    assert EmojiChoice().finish("fr bruh 😳 ngl", "I was surprised.") == "I was surprised."


def test_render_an_approved_mark_only_after_cleaning_the_body_and_anchor() -> None:
    from voiceify.emoji import EmojiChoice

    body = "The trip took one hour. 💻 The car 😎 finally ran!"
    assert EmojiChoice("🤠", "car 😎 finally ran!").finish("The car finally ran!", body) == (
        "The trip took one hour. The car finally ran! 🤠"
    )


def test_recover_source_full_stops_only_where_an_added_tool_or_reaction_replaced_them() -> None:
    from voiceify.emoji import EmojiChoice

    source = (
        "Our tool library is turning the page. We sharpened 26 blades before the spring open day. "
        "Members who return tools on time will get first choice of the new kit. "
        "This is what a culture of excellence looks like."
    )
    body = (
        "We sharpened 26 blades at our tool library before the spring open day 🛠️ "
        "Members who return tools on time will get first choice of the new kit 😎"
    )
    assert EmojiChoice().finish(source, body) == (
        "We sharpened 26 blades at our tool library before the spring open day. "
        "Members who return tools on time will get first choice of the new kit."
    )


@pytest.mark.parametrize(
    ("source", "body", "expected"),
    [
        (
            "We visited North Ward Market Hall.",
            "We visited North Ward 🧭 Market Hall.",
            "We visited North Ward Market Hall.",
        ),
        (
            "We read the label: Section 3.14 applies.",
            "We read the label: Section 3 🧭 14 applies.",
            "We read the label: Section 3 14 applies.",
        ),
        (
            "The left tray is ready. We booked seats.",
            "We booked the left tray 🧭 We booked seats.",
            "We booked the left tray We booked seats.",
        ),
        (
            "Will the hatch open? Come and see.",
            "Will the hatch open 🧭\n\nCome and see.",
            "Will the hatch open?\n\nCome and see.",
        ),
    ],
)
def test_recovered_punctuation_requires_the_source_context(source: str, body: str, expected: str) -> None:
    from voiceify.emoji import EmojiChoice

    assert EmojiChoice().finish(source, body) == expected
