from voiceify.emoji import EmojiChoice
from voiceify.lineups import Announcement, speaker_labels


def test_loom_speakers_get_separate_lines_in_the_rendered_client_text() -> None:
    parts = Announcement(
        opening="Loom Circle meets at the East Gallery on 6 February.",
        descriptions=["from Wren Mill, on shuttle repair.", "(conservator at Bell House) with two mended samples."],
        closing="Observers can watch. The bench is for apprentices.",
    )
    assert parts.render(("Otis Moon", "Vera Yi")) == (
        "Loom Circle meets at the East Gallery on 6 February.\n\n"
        "Otis Moon from Wren Mill, on shuttle repair.\n"
        "Vera Yi (conservator at Bell House) with two mended samples.\n\n"
        "Observers can watch. The bench is for apprentices."
    )


def test_only_named_source_presenters_can_supply_fixed_labels() -> None:
    source = "Ali Wong of Gray Bakery and Ona Reid will bake together after Nell Dean speaks."
    assert speaker_labels(source, (("Nell Dean",), ("Ali Wong", "Ona Reid"))) == ("Nell Dean", "Ali Wong and Ona Reid")
    assert not speaker_labels(source, (("Nell Dean",), ("Alex",)))
    assert not speaker_labels(source, (("Ali Wong", "Ona Reid"),))
    assert not speaker_labels(source, (("Ali Wong",), ()))


def test_emoji_can_only_land_in_the_social_opening_or_invitation() -> None:
    parts = Announcement(
        opening="Clock Circle is back!",
        descriptions=["(restorer) on escapements.", "will show the new dial."],
        closing="Book by 4 May.",
        invitation="Come say hello!",
        emoji="🤠",
    )
    for anchor in ("on escapements.", "by 4 May."):
        parts.emoji_after = anchor
        choice = EmojiChoice()
        assert "🤠" not in choice.finish("Clock Circle is back!", parts.render(("A. B.", "R. S."), choice=choice))
    parts.emoji_after = "say hello!"
    choice = EmojiChoice()
    assert choice.finish("Clock Circle is back!", parts.render(("A. B.", "R. S."), choice=choice)).endswith(
        "Come say hello! 🤠"
    )
    assert "🤠" not in parts.render(("A. B.", "R. S."))


def test_listening_evening_routes_using_the_source_plans_presenter_groups() -> None:
    from voiceify.serve import planned_occasion
    from voiceify.source_editor import EditPlan

    source = (
        "The Tape Club is holding a listening evening at Gold Room on 5 May. "
        "Cass Neri, a field recordist at Fen Audio, will play the dawn tape. "
        "Tom Wei from Border Radio will talk about editing the tape by hand."
    )
    plan = EditPlan.model_validate(
        {
            "register": "everyday",
            "agency": "Tape Club, Cass Neri and Tom Wei",
            "facts": [source],
            "draft": "",
            "speaker_groups": [["Cass Neri"], ["Tom Wei"]],
        }
    )
    assert planned_occasion(source, plan, lineup_enabled=True, personal=False) == "lineup"
    assert planned_occasion(source, plan, lineup_enabled=False, personal=False) is None
    assert (
        planned_occasion(source, plan.model_copy(update={"speaker_groups": ()}), lineup_enabled=True, personal=False)
        is None
    )
    assert (
        planned_occasion(source, plan.model_copy(update={"register_": "reported"}), lineup_enabled=True, personal=False)
        is None
    )
