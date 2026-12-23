from functools import partial

import pytest

from voiceify.config import Occasion, Settings
from voiceify.features import Chunk
from voiceify.occasions import (
    investigation_candidate,
    measured_comparison,
    numbered_passage,
    personal_aside,
)
from voiceify.occasions import (
    occasion_exemplars as select_exemplars,
)
from voiceify.rag import FastEmbedder, VectorIndex
from voiceify.serve import voice_exemplars

BOTH: frozenset[Occasion] = frozenset({"event", "technical"})
INVITE = "We're hosting the autumn astronomy meetup next Friday. Join us for the talk."
DEBUG = "I timed two database queries on the same index, before and after rebuilding it."


PASSAGES = {
    "talk": "We're hosting an astronomy evening next Friday and I'd love you to join us for the talk.\n\n"
    "Bring a coat.\n\nThe telescope is outside.",
    "meetup": "Our monthly meetup is back! Come along, there will be a talk and biscuits.",
    "query": "I timed the slow database query before and after adding an index. It fell from 9 seconds to 2.\n\n"
    "The cache had nothing to do with it.",
    "footer": "The rendering bug followed scaling, not the monitor. At 125% the footer was cropped on both screens.",
    "bread": "I baked the same loaf twelve times and nobody at the table could tell them apart.",
}
REFERENCES: dict[Occasion, dict[str, int]] = {"event": {"talk": 2, "meetup": 1}, "technical": {"query": 1, "footer": 1}}
occasion_exemplars = partial(select_exemplars, references=REFERENCES)


@pytest.fixture(scope="module")
def index(embedder: FastEmbedder) -> VectorIndex:
    chunks = [
        Chunk(id=id_, link=f"https://example.org/{id_}", source="web", index=0, text=text)
        for id_, text in PASSAGES.items()
    ]
    return VectorIndex.build(chunks, embedder, embedder.model_name)


def test_without_configured_references_retrieval_stays_topical(index: VectorIndex, embedder: FastEmbedder) -> None:
    hits = index.search(embedder.embed_query(INVITE), len(index.chunks))
    assert select_exemplars(INVITE, reported=False, enabled=BOTH, ranked=hits, retrieved=["Passage"]) == (
        ["Passage"],
        None,
    )


@pytest.mark.parametrize(("source", "expected"), [(INVITE, "event"), (DEBUG, "technical")])
def test_each_enabled_occasion_uses_distinct_verbatim_training_excerpts(
    index: VectorIndex, embedder: FastEmbedder, source: str, expected: Occasion
) -> None:
    hits = index.search(embedder.embed_query(source), len(index.chunks))
    ordinary = [chunk.text for chunk, _ in voice_exemplars(hits, 2)]
    for enabled in (BOTH, frozenset({expected})):
        chosen, occasion = occasion_exemplars(source, reported=False, enabled=enabled, ranked=hits, retrieved=ordinary)
        assert occasion == expected
        assert len(chosen) == len(ordinary)
        passages = [next(c for c in index.chunks if c.text.startswith(excerpt)) for excerpt in chosen]
        assert len({c.link for c in passages}) == 2
        for chunk, excerpt in zip(passages, chosen, strict=True):
            assert chunk.text == excerpt or chunk.text.startswith(excerpt + "\n\n")
    for enabled in (frozenset(), BOTH - {expected}):
        assert occasion_exemplars(source, reported=False, enabled=enabled, ranked=hits, retrieved=ordinary) == (
            ordinary,
            None,
        )


@pytest.mark.parametrize(
    ("source", "reported"),
    [
        ("The speaker said, \u201cI'm giving the keynote. I'd love you to join us.\u201d", False),
        (
            "The guest gave this written reply: \u2018We are hosting the autumn astronomy meetup next Friday. "
            "Join us for the talk.\u2019",
            False,
        ),
        ("I booked a ticket to the conference. I'll be in the audience for the keynote.", False),
        ("I checked the import file against all 6 rows. I swapped the two fields and reran the same import.", False),
        ("I tested two sourdough recipes. Same flour, same baking time, different crumb.", False),
        ("I bought a new GPU for my personal computer. It has 12 GB of memory.", False),
        ("The transport committee meets on Thursday to review six bids.", False),
        (INVITE, True),
        (INVITE + " " + DEBUG, False),
    ],
)
def test_reported_unrelated_and_ambiguous_interests_preserve_topical_retrieval(
    index: VectorIndex, embedder: FastEmbedder, source: str, reported: bool
) -> None:
    hits = index.search(embedder.embed_query(source), len(index.chunks))
    ordinary = [chunk.text for chunk, _ in voice_exemplars(hits, 2)]
    assert occasion_exemplars(source, reported=reported, enabled=BOTH, ranked=hits, retrieved=ordinary) == (
        ordinary,
        None,
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("I clocked 220 ms on the old database and 75 on the new one.", True),
        ("After reordering the index, we cut the query from 12 to 4 seconds.", True),
        ("The first upload took 1.5 minutes. The second finished in 40 seconds.", True),
        ("We profiled both firmware builds on the same device.", True),
        ("I timed the same request twice, once from each rack.", True),
        ("I checked 12 files for the wrong permissions before restarting 2 workers.", False),
        ("We tested step 1, checked step 2 and repeated step 3 on the same device.", False),
        ("The warmup took 8 seconds and 2 engineers signed off the build.", False),
        ("We rechecked the same 50 ms target. The target is still 50 milliseconds.", False),
        ("We checked the same file on firmware version 3.2.1.", False),
    ],
)
def test_technical_evidence_requires_comparable_readings_or_measured_runs(text: str, expected: bool) -> None:
    assert measured_comparison(text.casefold()) is expected


def test_old_index_and_disabled_exemplars_still_work() -> None:
    assert occasion_exemplars(INVITE, reported=False, enabled=BOTH, ranked=[], retrieved=[]) == ([], None)
    assert occasion_exemplars(DEBUG, reported=False, enabled=BOTH, ranked=[], retrieved=["Passage"]) == (
        ["Passage"],
        None,
    )


def test_occasions_are_opt_in_and_independently_configurable(monkeypatch: pytest.MonkeyPatch) -> None:
    assert not Settings().serve_occasions
    assert Settings().serve_technical_router == "lexical"
    monkeypatch.setenv("APP_SERVE_TECHNICAL_ROUTER", "planner")
    assert Settings().serve_technical_router == "planner"
    monkeypatch.setenv("APP_SERVE_OCCASIONS", '["technical"]')
    assert Settings().serve_occasions == {"technical"}


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("My traces showed 7 retries on the slow path.", True),
        ("We have two candidate explanations but no observations yet.", False),
        ("Nine samples took 7 seconds on the bench.", False),
        ('The reviewer said, "I got 7 retries on that path."', False),
        ("I am speaking at the 4th Rails meetup. Join us.", False),
    ],
)
def test_first_person_quantitative_material_is_eligible_for_the_optional_plan(source: str, expected: bool) -> None:
    assert investigation_candidate(source) is expected


def test_planner_routing_respects_performed_work_and_preserves_both_original_excerpts(
    index: VectorIndex, embedder: FastEmbedder
) -> None:
    source = (
        "I figured the rendering bug depended on the monitor. At 125% it cropped the footer on both displays. "
        "Switching back to 100% fixed it on both."
    )
    hits = index.search(embedder.embed_query(source), len(index.chunks))
    ordinary = [chunk.text for chunk, _ in voice_exemplars(hits, 2)]
    chosen, occasion = occasion_exemplars(
        source, reported=False, enabled=BOTH, ranked=hits, retrieved=ordinary, performed_investigation=True
    )
    assert occasion == "technical"
    assert len(chosen) == 2
    origins = [next(c for c in index.chunks if c.text.startswith(excerpt)) for excerpt in chosen]
    assert [c.id for c in origins] == ["query", "footer"]
    assert len({c.link for c in origins}) == 2
    for reported, designated in [(False, False), (True, True), (False, None)]:
        assert occasion_exemplars(
            source, reported=reported, enabled=BOTH, ranked=hits, retrieved=ordinary, performed_investigation=designated
        ) == (ordinary, None)


def test_negative_designation_vetoes_a_lexically_eligible_investigation(
    index: VectorIndex, embedder: FastEmbedder
) -> None:
    hits = index.search(embedder.embed_query(DEBUG), len(index.chunks))
    ordinary = [chunk.text for chunk, _ in voice_exemplars(hits, 2)]
    assert occasion_exemplars(DEBUG, reported=False, enabled=BOTH, ranked=hits, retrieved=ordinary)[1] == "technical"
    assert occasion_exemplars(
        DEBUG, reported=False, enabled=BOTH, ranked=hits, retrieved=ordinary, performed_investigation=False
    ) == (ordinary, None)


@pytest.mark.parametrize(
    ("text", "applies"),
    [
        ("I ran it on my laptop...because...why not!?", True),
        ("🤔 I always wished I could turn my blog posts into videos.", True),
        ("The fan stopped (finally). We could hear ourselves again.", True),
        ("The director said “I wanted this... yesterday”. We have the delivery note.", False),
        ("I ran the same experiment again.", False),
        ("The doors open at seven 🎉", False),
    ],
)
def test_expressive_mark_and_narrator_must_belong_to_the_source(text: str, applies: bool) -> None:
    assert personal_aside(text) is applies


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("I wrote down two questions.\n1. Will the ink dry?\n2. Will it rub off?", True),
        ("Our sequence was short.\n  1) Open the dial.\n\n  2) Record the reading.", True),
        ("I used 1.2 volts, then 2.4 volts.", False),
        ("We looked at two pages: 1. the table, 2. the index.", False),
        ("Two checks:\n1. Read the label.\n2. Wait for me.", False),
        ("I have two labels.\n1. First bin\n3. Third bin", False),
        ("She wrote “I did this:\n1. Opened it.\n2. Closed it.”", False),
    ],
)
def test_numbered_passage_requires_a_narrator_and_separate_ordered_items(source: str, expected: bool) -> None:
    assert numbered_passage(source) is expected


@pytest.mark.parametrize(
    "source",
    [
        "I kept the photo (the dog has better timing than I do).",
        "We shared the attic (it wasn't exactly roomy) for a week.",
        "I kept pedalling (a career highlight for the spaniel on the pavement).",
        "I checked the bag twice. The one thing I left behind? My passport.",
        "We got to the gig an hour early. Why? The clocks had gone back.",
        "How did I break the zip? I sat on the bag to make it close.",
        "My reward for carrying a pump up the hill? Another puncture.",
        "I arrived after the lights went out. How did I get inside? They let me in through the kitchen.",
        "I emptied both drawers. Guess whose keys turned up? Mine.",
    ],
)
def test_prose_asides_and_answered_questions_in_a_story(source: str) -> None:
    assert personal_aside(source)


@pytest.mark.parametrize(
    "source",
    [
        "I dragged a spare tyre upstairs. Where did it fit? Nowhere.",
        "I've emptied both drawers twice. The missing key? It was in the lock.",
        "We report temperature (°C), pressure (kPa) and payload size (bytes).",
        "I copied the ticket reference (STN-19B) and the file name (station_log.csv).",
        "We published the transfer rate (bits per second) in the panel.",
        "Our valves use the Standard Bore Coupler (SBC).",
        "I compared the surveys (Brooks, 2016) and (Patel, 2019).",
        "I entered the totals (eight full, two empty) in the form.",
        "Our help page explains renewals. Did I miss the cutoff? There's a thirty-day grace period.",
        "We offer two subscriptions. What's included? Monthly phone support.",
        "We sell visitor passes. Which one applies? The evening pass.",
        "We opened the kiosk in May. How can I get a replacement card? Fill in the form.",
        "I have two policy questions. Why did I receive a letter? It confirms the annual renewal.",
        "I counted the drawers. Where should the comb go? Send me a suggestion.",
        "I reached the shed. Which key opened it?",
        "I reached the shed. Which key opened it? Was it the old one?",
        "I kept a clipping. She wrote \u2018I was late. Which bus did I miss? The last one.\u2019",
    ],
)
def test_identifiers_faqs_and_unanswered_questions_stay_on_the_ordinary_route(source: str) -> None:
    assert not personal_aside(source)


@pytest.mark.parametrize(
    "source",
    [
        "The organ was silent. Which chord had I been waiting for? The last one in the hymn.",
        "How much had that detour cost us? Twenty minutes.",
        "The guests were already seated. Which table had my name on it? The tiny one by the piano.",
        "Which question did I leave until last? The one about the broken greenhouse.",
        "Our caravan lurched forward. Where had our mugs gone? Straight into the washing-up bowl.",
        "Who was keeping me company? A ginger tomcat.",
        "We filled a box with cables. Which of ours survived the trip? Only the short one.",
    ],
)
def test_ownership_is_in_the_question_independent_of_the_leading_action(source: str) -> None:
    assert personal_aside(source)


@pytest.mark.parametrize(
    "source",
    [
        "I noted a second item in the log \u2014 where had the boxes gone? They were upstairs.",
        "I repeated the last line, which badge had expired? The orange one.",
        "I relayed a message from reception. Does the bicycle fit in the lift? It does.",
        "I found a note from a tenant: Why was I charged for a second key? The ledger showed a duplicate entry.",
        "I transcribed the applicant's question. Where had my passport been sent? The address was on the form.",
        "I copied her message. Why was my code changed? There had been an audit.",
        "Our instructions explain the forms. Why is my surname printed twice? Each copy carries the same name.",
        "The visitor wanted to know. Which entrance had I paid for? The ticket showed the east entrance.",
        "May the driver leave my bag downstairs? Please ask at reception.",
        "When will the council need us again? Next week.",
        "Where had I parked the van? Can anyone tell me?",
        "How long did the US trial last? Eight weeks.",
    ],
)
def test_third_party_and_reader_questions_stay_unrouted(source: str) -> None:
    assert not personal_aside(source)


@pytest.mark.parametrize(
    "source",
    [
        "I still have two questions.\n1. Which shelf held my parcel?\n2. Which key opens the locker?",
        "We put two questions on the board.\n  1) Where did our labels go?\n  2) Find out after the meeting.",
    ],
)
def test_separate_numbered_items_do_not_answer_one_another(source: str) -> None:
    assert numbered_passage(source)
    assert not personal_aside(source)


def test_a_narrator_can_answer_across_a_line_break() -> None:
    assert personal_aside("Where did my ticket turn up?\nUnder the seat.")


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("I'm a brass player. My portfolio has rehearsal clips. Email me about teaching.", "profile"),
        ("My name is Sam. I make maps. Contact me if you want to talk about survey work.", "profile"),
        ("My website has field notes. Contact our office to book a survey.", None),
        ("I am the contact for tomorrow's inspection. Email me the lift reference.", None),
        ("I read her profile. She wrote “My site is about glass. Email me to buy a bowl.”", None),
        ("I collect prints. My portfolio includes two. Please do not contact me about sales.", None),
    ],
)
def test_contact_in_a_personal_profile(source: str, expected: str | None) -> None:
    excerpts = ["An authentic excerpt"]
    assert occasion_exemplars(
        source, reported=False, enabled=frozenset({"profile"}), ranked=[], retrieved=excerpts
    ) == (
        excerpts,
        expected,
    )
