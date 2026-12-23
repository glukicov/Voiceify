import asyncio
import json
import os
from pathlib import Path

import httpx
import pytest
from google.auth.exceptions import DefaultCredentialsError

from voiceify.datasets import Example
from voiceify.prompting import build_prompt
from voiceify.quotes import missing_quotations, quotations
from voiceify.source_editor import (
    EVENT_INSTRUCTION,
    INVESTIGATION_SCHEMA,
    PLAN_SCHEMA,
    REGISTERS,
    REQUIREMENTS,
    SELECT_INSTRUCTION,
    VOICE_INSTRUCTION,
    EditorRecovery,
    EditPlan,
    NoFaithfulDraft,
    SourceEditor,
    SourceEditorError,
    WriterSource,
    complete_shortening,
    demonstrations,
    edited_text,
    plan_prompt,
    planned,
    selected_draft,
    selection_instruction,
    selection_prompt,
    writer_prompt,
)


def test_editor_keeps_original_verbatim_or_returns_complete_draft() -> None:
    original = "  We tested once.\n"
    for action, draft, expected in (("keep", "", original), ("restate", "  We did one test. ", "We did one test.")):
        parts = [{"text": "internal", "thought": True}, {"text": json.dumps({"action": action, "draft": draft})}]
        response = {"candidates": [{"finishReason": "STOP", "content": {"parts": parts}}]}
        assert edited_text(response, original) == expected


@pytest.mark.parametrize(
    "candidate",
    [
        {},
        {"finishReason": "MAX_TOKENS", "content": {"parts": [{"text": '{"action":"keep","draft":""}'}]}},
        {"finishReason": "STOP", "content": {"parts": [{"text": '{"action":"restate","draft":"   "}'}]}},
        {"finishReason": "STOP", "content": {"parts": [{"text": "not JSON"}]}},
    ],
)
def test_editor_rejects_incomplete_or_malformed_replies(candidate: dict) -> None:
    with pytest.raises(SourceEditorError):
        edited_text({"candidates": [candidate]}, "Some source material.")


SOURCE = "jo ran the 24 samples tues, 2 had dupe labels so binned those lol"
DRAFTS = ["Jo checked 24 samples on Tuesday.", "Jo checked 24 samples on Tuesday.", "I checked 24 samples on Tuesday."]


def verdict(pick: int, repair: str = "", finish: str = "STOP") -> dict:
    """A Vertex structured reply, including a thought part the gateway must ignore."""
    parts = [{"text": "comparing agency", "thought": True}, {"text": json.dumps({"pick": pick, "repair": repair})}]
    return {"candidates": [{"finishReason": finish, "content": {"parts": parts}}]}


@pytest.mark.parametrize("pick", [0, 1, 2])
def test_fact_check_returns_a_zero_based_pick_and_ignores_any_repair(pick: int) -> None:
    assert selected_draft(verdict(pick, "ignored"), len(DRAFTS), repair_allowed=True) == pick


def test_final_round_can_pick_the_earlier_correction_shown_after_the_tuned_drafts() -> None:
    candidates = [*DRAFTS, "Jo checked 24 samples on Tuesday. Two had duplicate labels, so those were binned."]
    assert selected_draft(verdict(len(DRAFTS)), len(candidates), repair_allowed=True) == len(DRAFTS)
    with pytest.raises(SourceEditorError):
        selected_draft(verdict(len(candidates)), len(candidates), repair_allowed=True)


def test_fact_check_returns_a_repair_only_when_every_draft_is_wrong_and_correction_is_allowed() -> None:
    repair = "  Jo checked 24 samples on Tuesday. Two had duplicate labels, so Jo set them aside.\n"
    assert selected_draft(verdict(-1, repair), 3, repair_allowed=True) == repair.strip()


@pytest.mark.parametrize(
    ("reply", "repair_allowed"),
    [
        (verdict(3), True),
        (verdict(-2, "Jo checked 24 samples."), True),
        (verdict(-1, "Jo checked 24 samples."), False),
        (verdict(-1, "  \n"), True),
        (verdict(-1, ""), True),
        (verdict(0, finish="MAX_TOKENS"), True),
        ({"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": '{"pick":0}'}]}}]}, True),
        ({"candidates": []}, True),
    ],
)
def test_fact_check_rejects_out_of_range_picks_invalid_repairs_and_bad_replies(
    reply: dict, repair_allowed: bool
) -> None:
    with pytest.raises(SourceEditorError):
        selected_draft(reply, len(DRAFTS), repair_allowed=repair_allowed)


def test_fact_check_raises_a_distinct_error_when_no_draft_is_faithful_and_correction_is_not_allowed() -> None:
    with pytest.raises(NoFaithfulDraft):
        selected_draft(verdict(-1, "ignored"), len(DRAFTS), repair_allowed=False)


def plan_reply(plan: object, finish: str = "STOP") -> dict:
    """A Vertex JSON-schema reply split across a thought part and two visible text parts."""
    text = plan if isinstance(plan, str) else json.dumps(plan)
    parts = [{"text": "classifying register", "thought": True}, {"text": text[:7]}, {"text": text[7:]}]
    return {"candidates": [{"finishReason": finish, "content": {"parts": parts}}]}


NOTES_PLAN = {
    "register": "notes",
    "agency": " Jo (named, singular) ran the samples; unstated who binned the duplicates ",
    "facts": ["24 samples run on Tuesday", " 2 had duplicate labels ", "those 2 were binned"],
    "draft": "  Jo ran the 24 samples on Tuesday. Two had duplicate labels, so those two were binned.\n",
}
CLEAR = "We checked 24 samples on Tuesday. Two had the same label, so we set them aside."
CLEAR_PLAN = {"register": "everyday", "agency": "we (plural)", "facts": ["24 samples on Tuesday"], "draft": ""}


def test_plan_schema_generates_the_draft_after_register_agency_and_facts() -> None:
    assert list(PLAN_SCHEMA["properties"]) == ["register", "agency", "facts", "draft"]
    assert PLAN_SCHEMA["properties"]["register"]["enum"] == [
        "everyday",
        "slang",
        "notes",
        "bureaucratic",
        "neutral",
        "reported",
        "hype",
    ]
    assert set(REQUIREMENTS) == set(REGISTERS)


def test_hard_register_plan_is_parsed_stripped_and_sends_its_draft_to_the_writer() -> None:
    plan = planned(plan_reply(NOTES_PLAN))
    assert plan.register_ == "notes"
    assert plan.agency.startswith("Jo (named")
    assert plan.facts == ("24 samples run on Tuesday", "2 had duplicate labels", "those 2 were binned")
    assert plan.source(SOURCE) == WriterSource(plan.draft, "plan")


@pytest.mark.parametrize("draft", ["", "A stray rewrite the gateway must ignore."])
def test_everyday_plan_sends_the_original_unchanged(draft: str) -> None:
    plan = planned(plan_reply(CLEAR_PLAN | {"draft": draft}))
    assert plan.source(f"  {CLEAR}\n") == WriterSource(f"  {CLEAR}\n", "original")


@pytest.mark.parametrize(
    "reply",
    [
        plan_reply(NOTES_PLAN | {"register": "casual"}),
        plan_reply(NOTES_PLAN | {"agency": "  "}),
        plan_reply(NOTES_PLAN | {"facts": []}),
        plan_reply(NOTES_PLAN | {"facts": ["24 samples", " "]}),
        plan_reply(NOTES_PLAN | {"draft": " \n"}),
        plan_reply({key: value for key, value in NOTES_PLAN.items() if key != "facts"}),
        plan_reply(NOTES_PLAN, finish="MAX_TOKENS"),
        plan_reply('{"register": "notes", "agency": "Jo"'),
        {"candidates": []},
    ],
)
def test_plan_rejects_unknown_registers_ungrounded_fields_and_incomplete_replies(reply: dict) -> None:
    with pytest.raises(SourceEditorError):
        planned(reply)


def test_hard_register_plan_uses_repair_instructions_for_whitespace_only_edits() -> None:
    plan = planned(plan_reply(NOTES_PLAN | {"draft": SOURCE.replace(" ", "  ")}))
    assert plan.source(SOURCE) == WriterSource(SOURCE, "repair")


def test_plan_prompt_shows_the_demonstrations_before_the_original() -> None:
    prompt = plan_prompt(SOURCE, [("rough one", "published one"), ("rough two", "published two")])
    assert prompt.count("<example>") == 2
    assert prompt.index("published two") < prompt.index(SOURCE)
    assert prompt.endswith(f"<source>\n{SOURCE}\n</source>")


@pytest.mark.parametrize("voice", [True, False])
def test_only_an_activated_event_receives_event_guidance_in_the_post_pass(voice: bool) -> None:
    baseline = SELECT_INSTRUCTION + VOICE_INSTRUCTION if voice else SELECT_INSTRUCTION
    assert selection_instruction(voice=voice, occasion=None) == baseline
    assert selection_instruction(voice=voice, occasion="technical") == baseline
    assert selection_instruction(voice=voice, occasion="event") == baseline + EVENT_INSTRUCTION


def test_fact_check_prompt_shows_the_plan_requirement_and_identical_drafts_by_index() -> None:
    plan = planned(plan_reply(NOTES_PLAN))
    prompt = selection_prompt(SOURCE, plan, ["Excerpt one.", "Excerpt two."], DRAFTS, repair_allowed=False)
    assert prompt.count(DRAFTS[0]) == 2
    assert all(f'<draft index="{index}">' in prompt for index in range(len(DRAFTS)))
    assert f"<original>\n{SOURCE}\n</original>" in prompt
    assert f"requirement: {REQUIREMENTS['notes']}" in prompt
    assert f"agency: {plan.agency}" in prompt
    assert "1. 24 samples run on Tuesday\n2. 2 had duplicate labels\n3. those 2 were binned" in prompt
    assert prompt.count("<excerpt>") == 2
    assert prompt.index("</plan>") < prompt.index("<excerpt>") < prompt.index('<draft index="0">')
    assert prompt.endswith("Correction allowed: no")


def test_writer_prompt_is_the_trained_prompt_until_a_corrected_source_needs_the_plan() -> None:
    plan = planned(plan_reply(NOTES_PLAN))
    exemplars = ["A passage by the author."]
    for origin in ("original", "plan"):
        assert writer_prompt(WriterSource(SOURCE, origin), plan, exemplars) == build_prompt(SOURCE, exemplars)
    repair = "Jo ran the 24 samples on Tuesday. Two had duplicate labels and were binned."
    prompt = writer_prompt(WriterSource(repair, "repair"), plan, exemplars)
    assert prompt.startswith(build_prompt(repair, exemplars))
    note = prompt.removeprefix(build_prompt(repair, exemplars))
    assert plan.agency in note
    assert "24 samples run on Tuesday; 2 had duplicate labels; those 2 were binned" in note
    assert "everyday prose" in note


def test_completed_primary_keeps_the_original_stage_deadline_and_fallback_unused() -> None:
    async def run() -> None:
        fallback: asyncio.Queue[str] = asyncio.Queue()
        fallback.put_nowait("spare")
        async with asyncio.timeout(None) as request, asyncio.timeout(30) as stage:
            deadline = stage.when()
            recovery = EditorRecovery(asyncio.get_running_loop().time() + 90, request, primary_timeout_seconds=1)
            assert await recovery.post(lambda: asyncio.sleep(0, "primary"), fallback.get, stage) == ("primary", False)
            assert stage.when() == deadline
            assert request.when() is None
        assert fallback.get_nowait() == "spare"

    asyncio.run(run())


def test_short_primary_deadline_leaves_time_for_fallback_and_later_selection() -> None:
    async def run() -> None:
        loop = asyncio.get_running_loop()
        primary_cancelled = asyncio.Event()

        async def stalled() -> str:
            try:
                await asyncio.Event().wait()
                return "primary"
            finally:
                primary_cancelled.set()

        async def fallback() -> str:
            await asyncio.sleep(0.03)
            return "fallback"

        async with asyncio.timeout(2), asyncio.timeout(None) as request:
            recovery = EditorRecovery(loop.time() + 90, request, primary_timeout_seconds=0.01)
            async with asyncio.timeout(30) as stage:
                assert await recovery.post(stalled, fallback, stage) == ("fallback", True)
                assert primary_cancelled.is_set()
            async with asyncio.timeout(30) as selection:
                assert await recovery.post(stalled, fallback, selection) == ("fallback", True)

    asyncio.run(run())


def test_recovered_plan_sends_selection_directly_to_the_responding_model() -> None:
    async def run() -> None:
        fallback: asyncio.Queue[str] = asyncio.Queue()
        primary: asyncio.Queue[str] = asyncio.Queue()
        for item in ("plan", "selection"):
            fallback.put_nowait(item)
        async with asyncio.timeout(None) as request:
            loop = asyncio.get_running_loop()
            deadline = loop.time() + 100
            recovery = EditorRecovery(deadline, request)
            async with asyncio.timeout(0) as stage:
                assert await recovery.post(lambda: asyncio.sleep(10, "late"), fallback.get, stage) == ("plan", True)
                cutoff = stage.when()
                assert cutoff is not None
                assert loop.time() < cutoff <= loop.time() + 60
            assert request.when() == deadline
            primary.put_nowait("unexpected primary POST")
            async with asyncio.timeout(30) as next_stage:
                assert await recovery.post(primary.get, fallback.get, next_stage) == ("selection", True)
            assert primary.get_nowait() == "unexpected primary POST"
            assert fallback.empty()

    asyncio.run(run())


def test_stalled_selection_on_recovered_model_propagates_timeout_without_trying_primary() -> None:
    async def run() -> None:
        primary: asyncio.Queue[bool] = asyncio.Queue()
        fallback: asyncio.Queue[bool] = asyncio.Queue()
        fallback.put_nowait(True)
        async with asyncio.timeout(None) as request:
            recovery = EditorRecovery(asyncio.get_running_loop().time() + 30, request)
            async with asyncio.timeout(0) as plan_stage:
                assert await recovery.post(primary.get, fallback.get, plan_stage) == (True, True)
            primary.put_nowait(True)
            with pytest.raises(TimeoutError):
                async with asyncio.timeout(0) as selection_stage:
                    await recovery.post(primary.get, fallback.get, selection_stage)
            assert primary.get_nowait()

    asyncio.run(run())


def test_recovered_plan_and_remaining_work_share_the_original_request_deadline() -> None:
    async def run() -> None:
        deadline = asyncio.get_running_loop().time() + 0.1
        request = asyncio.timeout(None)

        async def rewrite() -> None:
            async with request:
                recovery = EditorRecovery(deadline, request)
                async with asyncio.timeout(0) as stage:
                    result = await recovery.post(
                        lambda: asyncio.sleep(10, "late"), lambda: asyncio.sleep(0, "plan"), stage
                    )
                    assert result == ("plan", True)
                    assert stage.when() == deadline
                await asyncio.Event().wait()

        with pytest.raises(TimeoutError):
            await rewrite()
        assert request.expired()

    asyncio.run(run())


def test_caller_cancellation_while_primary_is_pending_never_runs_fallback() -> None:
    async def run() -> None:
        loop = asyncio.get_running_loop()
        fallback: asyncio.Queue[bool] = asyncio.Queue()
        fallback.put_nowait(True)
        async with asyncio.timeout(None) as request:
            recovery = EditorRecovery(loop.time() + 90, request, primary_timeout_seconds=1)

            async def post() -> tuple[bool, bool]:
                async with asyncio.timeout(30) as stage:
                    return await recovery.post(asyncio.Event().wait, fallback.get, stage)

            pending = asyncio.create_task(post())
            await asyncio.sleep(0)
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
            assert request.when() is None
            assert fallback.get_nowait()

    asyncio.run(run())


def test_an_inner_timeout_does_not_impersonate_the_primary_stage_deadline() -> None:
    async def run() -> None:
        async def short_operation() -> bool:
            async with asyncio.timeout(0):
                return await asyncio.Event().wait()

        fallback: asyncio.Queue[bool] = asyncio.Queue()
        fallback.put_nowait(True)
        async with asyncio.timeout(None) as request, asyncio.timeout(30) as stage:
            recovery = EditorRecovery(asyncio.get_running_loop().time() + 90, request)
            with pytest.raises(TimeoutError):
                await recovery.post(short_operation, fallback.get, stage)
            assert request.when() is None
        assert fallback.get_nowait()

    asyncio.run(run())


def test_expired_request_or_disconnected_caller_cannot_start_timeout_recovery() -> None:
    async def run() -> None:
        fallback: asyncio.Queue[bool] = asyncio.Queue()
        fallback.put_nowait(True)
        disconnected = asyncio.Event()
        disconnected.set()
        for left in (-1, 60):
            async with asyncio.timeout(None) as request:
                recovery = EditorRecovery(asyncio.get_running_loop().time() + left, request, disconnected.wait)
                with pytest.raises(TimeoutError):
                    async with asyncio.timeout(0) as stage:
                        await recovery.post(asyncio.Event().wait, fallback.get, stage)
        assert fallback.get_nowait()

    asyncio.run(run())


def example(id_: str, style: str, link: str) -> Example:
    return Example(id=id_, link=link, style=style, neutral=f"rough {id_}", prompt="p", target=f"published {id_}")


def test_demonstrations_default_to_the_roughest_inputs_from_distinct_documents() -> None:
    rows = [
        example("a-plain", "plain", "one"),
        example("a-forum", "forum", "one"),
        example("a-formal", "formal", "one"),
        example("b-notes", "notes", "two"),
        example("c-formal", "formal", "three"),
    ]
    assert [row.id for row in demonstrations(rows)] == ["a-forum", "b-notes", "c-formal"]
    assert [row.id for row in demonstrations(rows, ["c-formal", "a-plain"])] == ["c-formal", "a-plain"]
    with pytest.raises(ValueError, match="nope"):
        demonstrations(rows, ["nope"])


def test_editor_requires_training_examples(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="demonstrations"):
        SourceEditor("my-project", "gemini-4-carbon", tmp_path)


@pytest.mark.skip(reason="Live Google Cloud tests are disabled")
def test_live_vertex_editor_keeps_an_already_clear_input_verbatim() -> None:
    datasets = Path(__file__).resolve().parents[1] / "artifacts/datasets"
    if not (datasets / "train_examples.jsonl").is_file():
        pytest.skip("requires training examples; run `just datasets`")
    try:
        editor = SourceEditor(os.environ["GOOGLE_CLOUD_PROJECT"], "gemini-4-carbon", datasets, "gemini-4-argon")
    except DefaultCredentialsError:
        pytest.skip("requires Google Application Default Credentials")
    source = "We checked 24 samples on Tuesday. Two of them had the same label, so we set those two aside."

    async def prepare() -> str:
        async with httpx.AsyncClient(timeout=110) as client:
            return await editor.prepare(source, client, 110)

    assert asyncio.run(prepare()) == source


UK_EU = (
    'The prime minister said it was a "good day" for Britain and Europe, adding the Treasury believes the deal '
    "could boost the UK economy by up to £12bn a year.\nEuropean Assembly President Ilse Marek said the EU "
    'remains "open to have the closest possible relationship" with the UK.\nConservative leader Tess Holloway '
    'said the deal "isn\'t fair" - and Reform\'s Owen Birch called it a "betrayal of the British people".'
)


@pytest.fixture(scope="module")
def live_editor() -> SourceEditor:
    datasets = Path(__file__).resolve().parents[1] / "artifacts/datasets"
    if not (datasets / "train_examples.jsonl").is_file():
        pytest.skip("requires training examples; run `just datasets`")
    try:
        return SourceEditor(os.environ["GOOGLE_CLOUD_PROJECT"], "gemini-4-carbon", datasets, "gemini-4-argon")
    except DefaultCredentialsError:
        pytest.skip("requires Google Application Default Credentials")


@pytest.mark.skip(reason="Live Google Cloud tests are disabled")
def test_live_vertex_planner_reports_quote_heavy_news_and_keeps_every_quotation(live_editor: SourceEditor) -> None:
    async def plan() -> EditPlan:
        async with httpx.AsyncClient(timeout=180) as client:
            return await live_editor.plan(UK_EU, client, 180)

    result = asyncio.run(plan())
    assert result.register_ == "reported"
    assert missing_quotations(quotations(UK_EU), result.draft) == []


@pytest.mark.skip(reason="Live Google Cloud tests are disabled")
def test_live_vertex_fact_check_rejects_a_news_draft_that_takes_a_side(live_editor: SourceEditor) -> None:
    plan = EditPlan(
        register="reported",
        agency="the prime minister, the Treasury, Ilse Marek, Tess Holloway, Owen Birch",
        facts=(
            'The prime minister called it a "good day" for Britain and Europe',
            "The Treasury believes the deal could boost the UK economy by up to £12bn a year",
            'Ilse Marek said the EU remains "open to have the closest possible relationship" with the UK',
            'Tess Holloway said the deal "isn\'t fair"',
            'Owen Birch called it a "betrayal of the British people"',
        ),
        draft="The planner's own retelling.",
    )
    faithful = (
        "The Treasury believes the deal could add up to £12bn a year to the UK economy, and the prime "
        'minister called it a "good day" for Britain and Europe. On the EU side, European Assembly President Ilse '
        'Marek said the EU remains "open to have the closest possible relationship" with the UK.\n\nThe criticism '
        "came from Conservative leader Tess Holloway, who said the deal \"isn't fair\", and from Progress's Owen "
        'Birch, who called it a "betrayal of the British people".'
    )
    partisan = (
        "Good news at last. The Treasury believes the deal could boost the UK economy by up to £12bn a year, and the "
        'prime minister rightly called it a "good day" for Britain and Europe. European Assembly President Ilse '
        'Marek said the EU remains "open to have the closest possible relationship" with the UK. The usual '
        "complaints followed: Conservative leader Tess Holloway said the deal \"isn't fair\", and Progress's Owen "
        'Birch predictably called it a "betrayal of the British people".'
    )

    async def select() -> int | str:
        async with httpx.AsyncClient(timeout=180) as client:
            return await live_editor.select(UK_EU, plan, [], [partisan, faithful], client, 180, repair_allowed=False)

    assert asyncio.run(select()) == 1


def test_investigation_designation_is_optional_in_a_standard_plan_and_strict_in_a_specialised_plan() -> None:
    assert planned(plan_reply(CLEAR_PLAN)).performed_investigation is None
    assert "performed_investigation" not in PLAN_SCHEMA["properties"]
    assert "performed_investigation" in INVESTIGATION_SCHEMA["required"]
    assert planned(plan_reply(CLEAR_PLAN | {"performed_investigation": False})).performed_investigation is False
    with pytest.raises(SourceEditorError):
        planned(plan_reply(CLEAR_PLAN | {"performed_investigation": "yes"}))


def test_upcoming_lineup_plan_supports_both_designations_without_changing_ordinary_plans() -> None:
    from voiceify.source_editor import planning_request

    for investigation in (True, False):
        ordinary_text, ordinary_schema = planning_request(assess_investigation=investigation, assess_lineup=False)
        lineup_text, lineup_schema = planning_request(assess_investigation=investigation, assess_lineup=True)
        assert "speaker_groups" not in ordinary_schema["required"]
        assert lineup_text.startswith(ordinary_text)
        assert "speaker_groups" in lineup_schema["required"]
        assert ("performed_investigation" in lineup_schema["required"]) is investigation
    assert planned(plan_reply(CLEAR_PLAN)).speaker_groups == ()
    assert planned(plan_reply(CLEAR_PLAN | {"speaker_groups": [["Nell"], ["Ali", "Ona"]]})).speaker_groups == (
        ("Nell",),
        ("Ali", "Ona"),
    )
    with pytest.raises(SourceEditorError):
        planned(plan_reply(CLEAR_PLAN | {"speaker_groups": "yes"}))


def test_source_editor_has_a_distinct_voice_pass_for_a_speaker_lineup() -> None:
    assert selection_instruction(voice=False, occasion="lineup") == SELECT_INSTRUCTION
    assert "own line" in selection_instruction(voice=True, occasion="lineup")
    assert "own line" not in selection_instruction(voice=True, occasion=None)


def test_emoji_choice_composes_with_lineups_and_promotion_and_is_opt_in() -> None:
    from voiceify.emoji import EmojiChoice, emoji_schema
    from voiceify.source_editor import PROMOTION_SCHEMA, SELECT_SCHEMA, voiced_text

    result = {"pick": -1, "repair": "It finally fit!", "emoji": "🤠", "emoji_after": "finally fit!"}
    reply = {"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": json.dumps(result)}]}}]}
    assert voiced_text(reply, 3) == "It finally fit!"
    choice = EmojiChoice()
    body = voiced_text(reply, 3, choice=choice)
    assert isinstance(body, str)
    assert choice.finish("It finally fit!", body) == "It finally fit! 🤠"
    for baseline in (SELECT_SCHEMA, PROMOTION_SCHEMA):
        expanded = emoji_schema(baseline)
        assert set(expanded["required"]) == set(baseline["required"]) | {"emoji", "emoji_after"}
        assert expanded["propertyOrdering"][-3:] == ["repair", "emoji", "emoji_after"]
        assert "emoji" not in baseline["properties"]


def test_sales_framing_can_be_grounded_in_an_everyday_plan_but_not_in_a_reported_quote() -> None:
    frame = "A new chapter begins."
    source = f"{frame} We moved 38 cases."
    plan = EditPlan.model_validate(CLEAR_PLAN | {"promotional_frame": frame})
    assert plan.grounded_promotion(source) == frame
    assert plan.grounded_promotion(f'A visitor said "{frame}" We moved 38 cases.') == ""
    assert plan.grounded_promotion("We moved 38 cases.") == ""
    assert plan.model_copy(update={"register_": "reported"}).grounded_promotion(source) == ""


def test_badge_notice_clipped_at_self_correction_falls_back_to_grounded_source() -> None:
    source = (
        "Visitor badges change on 3 March. Green badges admit one person through the side door. "
        "A red badge is for the main entrance. Reception can replace a damaged badge."
    )
    facts = (
        "3 March",
        "green admits one through the side door",
        "red uses the main entrance",
        "replacements at reception",
    )
    plan = EditPlan(register="everyday", facts=facts, agency="reception", draft="")
    clipped = "Visitor badges are changing on Tuesday 3 March? Wait"
    assert plan.needs_completeness_check(source, clipped)
    check = {"complete": False, "evidence": ["3 March", "", "", ""]}
    assert complete_shortening(source, clipped, plan.facts, plan_reply(check)) == source
    assert not plan.needs_completeness_check(source, source)


def test_concise_complete_notice_survives_independent_fact_check_but_missing_facts_do_not() -> None:
    source = (
        "The doors of the hall will open at precisely 8 in the morning. "
        "The doors will remain open during the day, and the hall will close at 6 in the evening."
    )
    plan = EditPlan(
        register="everyday",
        facts=("hall opens at 8am", "open through the day", "closes at 6pm"),
        agency="hall",
        draft="",
    )
    concise = "Hall open 8am to 6pm."
    assert plan.needs_completeness_check(source, concise)
    review = {"complete": True, "evidence": ["open 8am", "8am to 6pm", "to 6pm"]}
    assert complete_shortening(source, concise, plan.facts, plan_reply(review)) == concise
    partial = "The hall opens at 8am."
    assert plan.needs_completeness_check(source, partial)
    assert complete_shortening(source, partial, plan.facts, plan_reply(review)) == source
    for evidence in (["8am"], ["8am", "", "8am"]):
        assert (
            complete_shortening(source, partial, plan.facts, plan_reply({"complete": True, "evidence": evidence}))
            == source
        )
