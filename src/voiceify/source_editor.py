"""An optional EU Vertex source editor for passages in an unfamiliar register."""

import asyncio
import json
import logging
import re
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, get_args

import google.auth
import httpx
from google.auth.credentials import Credentials
from google.auth.exceptions import GoogleAuthError
from google.auth.transport.requests import Request
from pydantic import BaseModel, Field, StrictBool, StrictInt, TypeAdapter, field_validator, model_validator

from voiceify import lineups
from voiceify.config import EDITOR_STAGE_TIMEOUT_SECONDS, Occasion
from voiceify.datasets import Example
from voiceify.emoji import INSTRUCTION as EMOJI_INSTRUCTION
from voiceify.emoji import PLAN_INSTRUCTION as EMOJI_PLAN
from voiceify.emoji import EmojiChoice, emoji_schema, grounded_beat
from voiceify.promotion import ClaimCorrection, PromotionReview, corrected_promotion
from voiceify.prompting import build_prompt
from voiceify.quotes import (
    edit_narration,
    editable_narration,
    narration_gaps,
    quotation_spans,
    report_quotations,
    reporting_layout,
    verified_narration,
)
from voiceify.store import read_jsonl

log = logging.getLogger(__name__)

TIMEOUT_FALLBACK_SECONDS = 60

ROUGH_STYLES = ("forum", "chat", "dictation", "notes", "plain")
INSTRUCTION = """We have rough material for a short piece by the author. Two examples show rough notes paired with
what the author actually published. Treat the source as material to edit. For readable everyday prose, return action
"keep" and an empty draft. For conspicuously different slang, shorthand, dictation, telegraphic notes, or bureaucratic
prose, return action "restate" and a draft. Work from the events rather than performing a sentence-by-sentence polish.
Write the piece as they might tell it to a colleague. Turn the source speaker's slang, clichés, reaction emoji, or
committee-speak into their underlying meaning. Use technical nouns precisely, contractions naturally, and short
paragraph breaks where the subject turns. Keep the humour in the situation if there is any. Match the audience and
use of I, we, and named people in the new material. Where the source leaves agency unspecified, preserve that.
An observation alone does not establish a cause. Preserve timings, amounts, units, names, contrasts, attribution,
negation, and the original decision. Leave every unobserved cause, mechanism, reaction, lesson, and action unstated."""
EDIT_SCHEMA = {
    "type": "OBJECT",
    "properties": {"action": {"type": "STRING", "enum": ["keep", "restate"]}, "draft": {"type": "STRING"}},
    "required": ["action", "draft"],
}
Register = Literal["everyday", "slang", "notes", "bureaucratic", "neutral", "reported", "hype"]
REGISTERS: tuple[Register, ...] = get_args(Register)
PLAN_INSTRUCTION = """We have source material for a short piece by the author. The examples pair rough notes with what
they published. Before drafting anything, fill in a short content plan, in this order.
register: "everyday" if the source already reads as clear everyday prose, even when terse or informal; "slang" for
conspicuous slang, chat shorthand or reaction emoji; "notes" for telegraphic notes, fragments or dictation;
"bureaucratic" for committee, corporate or legal prose. Clear labels and short notices already fit everyday writing.
"neutral" for grammatical exposition that reads like a generic reference manual, lacking an individual voice.
"reported" for news-style reporting built on attributed statements: direct quotations, named speakers with titles, or
estimates attributed to an organisation. Choose it over "everyday" whenever the source reports what people or bodies
said, however clearly it reads.
"hype" for thought-leadership or marketing prose: grand claims, "this isn't just X, it's Y" contrasts, em-dash asides,
rhetorical triplets or buzzwords such as paradigm shift, game-changer or talent war. Choose it over "everyday" and
"bureaucratic" for such prose, however grammatical it is.
A clear personal anecdote, label or plain factual update can already work as everyday prose.
agency: one short line recording who acts. Name named people as named; record I, we, or any other singular or plural
agent only where the source states it explicitly; write "unstated" for actions the source gives no subject.
facts: concise factual constraints in source order: events, labels, names, dates, timings, amounts with units,
contrasts, attribution, each direct quotation word for word, negation, uncertainty and the decision. Nothing the
source does not say.
draft: for everyday, leave it empty; the original goes forward unchanged. Otherwise restate the source from the plan as
readily readable everyday prose, as they might tell it to a colleague, rather than polishing it sentence by sentence.
Turn slang, emoji and committee-speak into their underlying meaning. Keep every fact and the recorded agency; where it
is unstated, use agentless phrasing and never supply I, we, people or a team. Add no cause, mechanism, reaction or
lesson. For reported, keep each direct quotation word for word inside double quotation marks with its speaker and role,
and keep every figure and hedge (believes, could, up to). Tell it around the issue and then the attributed reactions,
in plain spoken prose rather than the source's sentence order; independent reactions may change order, but events keep
theirs. Take no side and give the author no view of anyone quoted. For hype, say each underlying claim once, plainly,
as they would to a colleague: drop the contrasts, triplets, em-dashes and buzzwords instead of rewording them, and keep
every concrete fact. A short, dry qualifier is fine; a new fact is not."""
PLAN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "register": {"type": "string", "enum": list(REGISTERS)},
        "agency": {"type": "string"},
        "facts": {"type": "array", "items": {"type": "string"}, "minItems": 1},
        "draft": {"type": "string"},
    },
    "required": ["register", "agency", "facts", "draft"],
}
INVESTIGATION_INSTRUCTION = """
After completing the content plan, set performed_investigation to true only when the narrator personally investigated
a technical question or discrepancy and gives a result from that work. A measured quantity must help establish the
observation, comparison or conclusion. The result can be inconclusive. Reading someone else's results, proposing a
test, logging counts without investigating, announcing an improvement, or comparing everyday nontechnical activities
does not qualify. Base this decision only on what the narrator actually did in the source."""
INVESTIGATION_SCHEMA: dict[str, Any] = {
    **PLAN_SCHEMA,
    "properties": {**PLAN_SCHEMA["properties"], "performed_investigation": {"type": "boolean"}},
    "required": [*PLAN_SCHEMA["required"], "performed_investigation"],
}
LINEUP_PLAN = """
After writing the plan, fill speaker_groups from the original only if it announces an upcoming event to potential
attendees and introduces at least two distinct named speakers, panel members or presenting groups. In programme order,
copy each presenter's exact name from the source, with no added titles. Give one list of names per separate speaker
or presentation, putting co-presenters of a joint talk in the same list. A moderator, booking contact, or person
mentioned in a topic is not a presenter. Leave speaker_groups empty for a single talk, retrospective, third-party
report of remarks, call for speakers, unconfirmed programme or unrelated text."""
REQUIREMENTS: dict[Register, str] = {
    "everyday": "The original is already clear everyday prose. Prefer a proportionate edit that keeps its meaning and "
    "tone. A short, clear label can stay verbatim. Reject added or dropped content.",
    "neutral": "Give neutral prose the author's rhythm. Keep qualifications, terminology and attribution.",
    "slang": "The original is slang. Accept only readily readable everyday prose; reject a draft that keeps the slang, "
    "shorthand or emoji, or merely copy-edits the original sentences.",
    "notes": "The original is telegraphic notes. Require connected everyday prose and reject a draft "
    "that merely copy-edits the fragments.",
    "bureaucratic": "The source is formal committee prose. Accept only plain, readily readable everyday prose, as "
    "someone would say it aloud; reject a draft that still reads as formal or corporate after light copy edits.",
    "reported": "The source is reported news. Require every direct quotation word for word with its original speaker "
    "and role, and every figure and hedge. Accept a draft that retells the narration in plain spoken prose; reject one "
    "that merely copy-edits or re-breaks the source sentences, or that takes a side or judges anyone quoted.",
    "hype": "The source is hype. Accept only a draft that states its claims plainly, in a spoken voice. Reject one "
    "that keeps the 'not X, it's Y' contrasts, rhetorical triplets, em-dash asides or buzzwords, even reworded: a "
    "'fundamental change in approach' is still a paradigm shift. Dropping emphasis that carries no fact is fine.",
}
SELECT_INSTRUCTION = """The original is authoritative. Check each draft against it, using the plan as a guide.
The excerpts are authentic passages by the author that only illustrate voice; reject any draft that borrows facts
from them. Accept a draft only if it meets the plan's register requirement and keeps every plan fact, label, name,
date, amount, unit, timing, sequence, outcome, negation and uncertainty. Judge meaning, not wording: an accurate
paraphrase, a different word order, contractions, punctuation or paragraph breaks are fine, and sharing words or
technical terms with the original is no reason to reject a draft.
Check attribution action by action. An action the original gives an explicit agent keeps that agent, and a pronoun is
fine where it plainly refers to that agent. An action the original leaves without an agent stays without one; reject a
draft that supplies I, we, people, a team or anyone else for it. Where the original is ambiguous, keep it ambiguous.
Keep what was observed apart from what caused it: reject a draft that turns an observation into a cause or adds an
event, mechanism, lesson or reaction. Check identical drafts too.
Of the accepted drafts, choose the one that sounds most like the author: plain and spoken, as told to a colleague,
not a corporate restatement. Return its zero-based index in pick. If no draft qualifies, or none is shown, return -1.
Only if pick is -1 and a correction is allowed, take the draft closest to qualifying and make the smallest edits that
fix it, keeping its wording and voice: every plan fact, observations kept as observations, each action with exactly
the agent the original names or none where it names none, and nothing inferred. If no draft is shown, write one from
the original and the plan in the author's plain spoken voice. Put it in repair; otherwise leave repair empty."""
VOICE_INSTRUCTION = """
Voice pass: after choosing, always put in repair the final text for the reader, rewritten so it sounds like the author.
Be eager about voice: a light polish of the source's sentences is a failure. Study the excerpts for how they write (how
long the sentences run, how they open and link, the choice of technical words, the punctuation, where I or we is used,
the humour) and rebuild the text in that manner, changing sentence shapes, word choice and framing
wherever the source sounds like someone else or like a generic AI assistant. Do not carry over the source's stylistic
habits; carry over only its content. Facts stay locked: keep every plan fact, number, name, direct quotation, agent
and hedge exactly, and add no fact, event, experience, opinion, emoji or call to action. Keep pick as the index of the
draft you started from, or -1 if you wrote the text yourself."""
PROFILE_INSTRUCTION = """
Write a first-person introduction for the author's own page. Start directly with their name or what they do, without
an invented greeting. Use a few short sentences. Put the work and what readers can find on the page in the author's
own words. Preserve each destination as given; a link to the author's homepage does not place the reader there.
Leave the personal detail room to sound like something they would say, without inventing a reaction.
End by speaking to the actual reader. Turn 'people with questions may contact me' into a direct invitation.
If it is limited to a particular group, address that group conditionally: 'If you ...'. Keep the exact subject,
channel, timing and any other limits. State an optional offer explicitly: 'If you ..., you can ...'. An optional
message before a visit never becomes a required step. Reserve imperatives for real instructions. Do not promise a
response or offer services. Use the source's concrete contact verb. Return the whole passage in repair."""
NUMBERED_INSTRUCTION = """
The author has given the reader a short setup and a numbered set of questions, steps, checks or cases.
Use the excerpts to hear the voice in the setup and individual lines. Let the reader scan the items: give each its own
numbered line in the original order, with its own action, condition or question. Keep an open question open. Preserve
who is doing what and any limits of the evidence. Tighten the wording where that helps, without adding answers,
destinations, headings, a sign-off or another step. If the phrasing already sounds like the author it can stay.
In repair return the complete reader-facing passage, with the actual draft index or -1 if you worked from the source."""
PERSONAL_INSTRUCTION = """
Read the source aloud next to the authentic excerpts. Find the moment where this person sounds like themselves:
a dry afterthought, a question they actually wanted answered, an aside to the reader, a change of pace or a reaction.
When it fits how the author writes, keep its actual words, punctuation, line breaks or emoji. Moving the speaker's
reaction into a polished description of that reaction loses their voice. If the source already works throughout, you can
return it as written. If only part works, keep that part and edit the surrounding prose. Where the flourish is sales
patter or obscures the point, use the underlying claim and the specifics. A row of emoji does not supply a claim or
opinion. Use the writer drafts for clearer phrasing where it helps. Preserve every source fact, scope, uncertainty,
agent and attribution. No extra jokes, emojis or invitations. Return the complete final text in repair, with the index
of a draft you used or -1 if you worked from the source."""
EVENT_INSTRUCTION = """
Let the author address someone who might attend. A speaker can describe their own contribution; give them the host's
role only if the source does. Arrange the practical details, what the author will do and any invitation in the order
that suits this event. Use natural contractions and break a paragraph where it helps the reader. Keep distinct actions,
specific terms, degrees of certainty and conditions for taking part. Draw warmth from the source. Avoid borrowed
phrasing or decorations from the excerpts, promotional slogans, and invented excitement or urgency."""
SELECT_SCHEMA = {
    "type": "OBJECT",
    "properties": {"pick": {"type": "INTEGER"}, "repair": {"type": "STRING"}},
    "required": ["pick", "repair"],
}


NARRATION_INSTRUCTION = """Write the narration around the original quotations in the author's voice.
You have the original and a numbered sequence of narration slots. Each sits in its original place before, between
or after the fixed quotations. Some slots already contain the finished narration. The application copies their
text verbatim, including all punctuation. For each fixed slot return an empty string. For each editable slot,
rewrite only the meaning of THAT slot, in that position. An empty string leaves its original wording in place.
Never transfer words, facts or names between slots. Read the complete piece aloud with the fixed text in place.

Keep who said, did or observed each thing, the speaker's full role and the precise claim. A reader should be able
to tell what happened and what is still undecided. Adjacent events can simply follow each other on the page; do not
supply their cause, exact timing, or an answer that the report did not give. The writer drafts can suggest phrasing,
but the original is authoritative. A heading like a notebook date doesn't give the narrator ownership of the notes.
Use the author's excerpts for rhythm. Add a paragraph break when the speaker or focus changes. Include exterior
punctuation and spacing, leaving quoted text out of every slot. Output just the array of narration strings."""
NARRATION_AUDIT = """Independently compare the assembled proposed story with the original. The source alone is
evidence. For every pair of narration slots decide whether to keep the proposed wording in that position or restore
the source wording. Check both in the context of the complete story, including the fixed quotations.
Keep an equivalent retelling; accept useful changes of rhythm, wording and order within the slot. Restore any slot
that adds, drops or changes a speaker, role, recipient, observer, location, reason, emotion, degree of certainty,
quantity, attribution, unresolved reference or chronology. Reporting speech alone supplies no audience or attitude.
A question alone supplies neither the answer nor the reason for the next action. Punctuation has to fit the surrounding
slots. For every slot return a brief reason naming the source detail you checked, then a boolean keep decision."""
PROMOTION_PLAN = """
Set promotional_frame independently of register: copy one exact unquoted passage of sales language that could frame
almost any achievement or announcement. Choose wording that adds applause or a sweeping theme around the real point,
even if the rest is a plain factual update. Leave it empty for reporting, ordinary descriptions, a concrete forecast
or promise, a personal joke or a particular reaction. Detect what the phrase does, rather than any specific wording."""
PROMOTION_INSTRUCTION = """Edit the promotional source into the short piece the author might actually send. Go back to
the original. A fluent draft can carry a weaker claim than the speaker makes. Before writing, identify the concrete
outcome behind the biggest promise and a nearby, weaker interpretation a reader might mistakenly take away. Make the
actual outcome unmistakable in the piece. What is being compared, on which dimension, with what certainty, by whom?
Quality, quantity, effort, speed, and retention are different outcomes. If the original predicts a winner, name what
they win. Keep an explicit belief as a belief, a prediction as a prediction, a measured result as a measured result.

Start with the telling detail, in the speaker's own person. State each actual claim once, in everyday language. If
a catchphrase surrounds a result, separate its flourish from what it tells the reader. The opening may be the only
place that names the subject of a later reference. Keep that name with the reference. When the speaker expressly says
an activity changed, keep the qualitative effect in plain words even if the source gives no measure or mechanism.
Leave an empty cheer out. A rhetorical question can express an
attitude without describing something the team actually asked or did. End when the last real point lands. Preserve
every source fact and any real invitation; a new lesson, promise or call to action changes the piece.
Use the excerpts for rhythm and the drafts only for phrases faithful to the source. Write a proposed rewrite, then audit
it before returning the final version. For each quantity, check what it counts. A measured or moved subset need not
be the entire stock: changing '18 parcels' to 'the depot's 18 parcels' asserts an inventory total. Keep scope and
ownership separate. Check every causal link against what the source actually says. A closing cheer after an achievement
supplies no mechanism for how it happened. Remove any invented explanation, even an abstract one about attitude.
In claim_check name the specific drift you will correct, or say 'faithful'. Put the complete checked version in repair
and the index of the draft it began from in pick, or -1 if you worked from the original."""
COMPLETENESS_INSTRUCTION = """Independently compare a short rewrite with the original and the listed facts.
For each fact in order, copy the shortest exact piece of the rewrite that expresses the complete fact, or an empty
string when it is absent or incomplete. Concise equivalents count, including a single phrase that conveys several
facts. The source is authoritative. Set complete true only if the whole rewrite reads as the intended reader-facing
piece, retains all material information and adds no unsupported detail. Distinguish an intentional brief ending or
question from an abandoned sentence, unfinished self-correction or note to the writer."""
PROMOTION_AUDIT = """Compare the final reader-facing rewrite directly with the source. Read each substantive claim in
both directions. First read the source on its own and fill in confirmed_actions and comparative_outcome, writing
"none" if absent. In confirmed_actions identify what the piece concerns, what actually happened or was promised,
and any effect the speaker explicitly attributes to that action. If a discarded flourish supplied the only name of a
service, object or group, restore it to the relevant claim so the rewrite makes sense to a reader seeing it alone.
A new-era flourish around a proposal does not establish that it is under way. An explicit assertion that the work
changed a particular practice IS an outcome, even inside an emphatic contrast: preserve what changed in ordinary
words, without inventing how, why, or by how much. Facts and numbers alone need not convey that effect.
For a comparison spell out the prize
in plain concrete terms: what exactly will the winner obtain, how good or how many, and compared with whom? Saying
only that someone will gain an edge or win a competition can hide a stronger actual outcome. Compare the draft
against those readings. Leave corrections empty when faithful. Ignore differences of taste and omitted applause.
For each material factual error or missing claim, give one small non-overlapping correction: copy source_span exactly
from the source as evidence, copy draft_span exactly from the rewrite to locate the error, and return its replacement.
Use a unique passage, including punctuation or enough context to locate it. To add a missing claim, extend a nearby
sentence. To drop a baseless claim, use an empty replacement, including adjacent space in draft_span as needed.

Distinguish merely considering or predicting an action's effect from offering it, doing it or committing to it. Check
the action itself as well as its possible benefit. A speaker thinking that doing X might help is not yet doing X.
Preserve comparative outcomes: who wins, on which dimension, against whom, and with what certainty? Winning the
competition for talent is about hiring better people than competitors. Retaining employees, making hiring easier, or
getting more applicants are distinct claims and require their own evidence. Check whether a count applies to a tested
subset or the entire group. Remove any invented causal explanation attached to an achievement. Prefer the speaker's
concrete wording when restoring a conditional. Preserve the voice and any warmth in the unaffected wording.
Do not add decorative marks. The corrected sentences should read smoothly when pasted into the draft."""
PROMOTION_SCHEMA = {
    **SELECT_SCHEMA,
    "properties": {
        "weaker_misreading": {"type": "STRING"},
        "actual_claim": {"type": "STRING"},
        "proposed_text": {"type": "STRING"},
        "claim_check": {"type": "STRING"},
        **SELECT_SCHEMA["properties"],
    },
    "propertyOrdering": ["weaker_misreading", "actual_claim", "proposed_text", "claim_check", "pick", "repair"],
    "required": ["weaker_misreading", "actual_claim", "proposed_text", "claim_check", "pick", "repair"],
}


class SourceEditorError(Exception):
    """An unusable source edit should produce the gateway's existing upstream error."""


class NoFaithfulDraft(SourceEditorError):
    """The fact check rejected every draft and no correction was allowed."""


class NarrationDecision(BaseModel):
    """An independent reading of a proposed narration slot in the complete delivered story."""

    reason: str
    keep: StrictBool


class EditPlan(BaseModel):
    """The editor's content plan, validated so the drafting stage can rely on it."""

    register_: Register = Field(alias="register")
    agency: str
    facts: tuple[str, ...]
    draft: str
    performed_investigation: StrictBool | None = None
    speaker_groups: lineups.SpeakerGroups = ()
    emoji_evidence: str = ""
    promotional_frame: str = ""

    @field_validator("agency", "draft")
    @classmethod
    def _strip(cls, value: str) -> str:
        return value.strip()

    @field_validator("facts")
    @classmethod
    def _concise_facts(cls, facts: tuple[str, ...]) -> tuple[str, ...]:
        stripped = tuple(fact.strip() for fact in facts)
        if not stripped or not all(stripped):
            raise ValueError("the plan needs nonempty facts")
        return stripped

    @model_validator(mode="after")
    def _grounded(self) -> EditPlan:
        if not self.agency:
            raise ValueError("the plan records no agency")
        if self.register_ != "everyday" and not self.draft:
            raise ValueError(f"a {self.register_} source needs a draft")
        return self

    def needs_completeness_check(self, original: str, proposal: str) -> bool:
        """Shortening triggers a check, rather than rejecting a concise edit on its length alone."""
        if self.register_ not in {"everyday", "neutral"} or proposal.strip() == original.strip():
            return False
        source_words, output_words = len(original.split()), len(proposal.split())
        if output_words >= source_words or (len(self.facts) < 2 and not re.search(r"[.!?]\s+\S", original)):
            return False
        dangling_tail = re.search(r"[.!?]\s+[\w'-]+(?:\s+[\w'-]+){0,2}$", proposal.rstrip())
        return output_words * 2 <= source_words or (dangling_tail is not None and original.rstrip()[-1:] in ".!?")

    def grounded_promotion(self, original: str) -> str:
        """Recognise framing only where the planner located the author's actual words outside direct speech."""
        evidence = self.promotional_frame.strip()
        if not evidence or self.register_ == "reported":
            return ""
        return evidence if any(evidence in gap for gap in narration_gaps(original, quotation_spans(original))) else ""

    def source(self, original: str) -> WriterSource:
        """Clear everyday prose goes to the writer untouched; any other register goes as the editor's draft."""
        if self.register_ == "everyday":
            return WriterSource(original, "original")
        if " ".join(self.draft.split()) == " ".join(original.split()):
            return WriterSource(original, "repair")
        return WriterSource(self.draft, "plan")


@dataclass(frozen=True)
class WriterSource:
    """What the fine-tuned writer rewrites, and where it came from."""

    text: str
    origin: Literal["original", "plan", "repair"]


class Edit(BaseModel):
    """The editor can leave an already readable passage intact."""

    action: Literal["keep", "restate"]
    draft: str


class Selection(BaseModel):
    """The fact check's verdict: a draft index, or -1 with an optional corrected source for the writer."""

    pick: StrictInt
    repair: str
    emoji: str = ""
    emoji_after: str = ""


def structured_reply(response: dict[str, Any]) -> str:
    """The visible JSON text of a complete reply. Truncated responses can lose facts even if their JSON parses."""
    try:
        candidate = response["candidates"][0]
        if candidate["finishReason"] != "STOP":
            raise SourceEditorError(f"incomplete source editor response ({candidate['finishReason']})")
        return "".join(part.get("text", "") for part in candidate["content"]["parts"] if not part.get("thought"))
    except (IndexError, KeyError, TypeError, AttributeError) as error:
        raise SourceEditorError("malformed source editor response") from error


def edited_text(response: dict[str, Any], source: str) -> str:
    """Return the source verbatim, or a complete restatement of it."""
    try:
        edit = Edit.model_validate_json(structured_reply(response))
    except ValueError as error:
        raise SourceEditorError("malformed source editor response") from error
    if edit.action == "keep":
        return source
    if draft := edit.draft.strip():
        return draft
    raise SourceEditorError("incomplete source editor response")


def selected_draft(response: dict[str, Any], count: int, *, repair_allowed: bool) -> int | str:
    """The zero-based faithful draft, or a corrected source that must go back through the fine-tuned writer."""
    try:
        verdict = Selection.model_validate_json(structured_reply(response))
    except ValueError as error:
        raise SourceEditorError("malformed fact-check response") from error
    if 0 <= verdict.pick < count:
        return verdict.pick
    if verdict.pick != -1:
        raise SourceEditorError(f"fact check picked {verdict.pick} of {count} drafts")
    if repair_allowed and (repair := verdict.repair.strip()):
        return repair
    raise NoFaithfulDraft("no faithful draft")


def voiced_text(response: dict[str, Any], count: int, *, choice: EmojiChoice | None = None) -> str | int:
    """The voice pass's rewrite, or the plain verdict when the editor returned no rewrite."""
    try:
        verdict = Selection.model_validate_json(structured_reply(response))
    except ValueError as error:
        raise SourceEditorError("malformed fact-check response") from error
    if (rewrite := verdict.repair.strip()) and -1 <= verdict.pick < count:
        if choice is not None:
            choice.mark, choice.anchor = verdict.emoji, verdict.emoji_after
        return rewrite
    return selected_draft(response, count, repair_allowed=True)


class CompletenessReview(BaseModel):
    """A verdict and literal evidence in the proposed rewrite for each original fact."""

    complete: StrictBool
    evidence: list[str]


def complete_shortening(original: str, proposal: str, facts: Sequence[str], response: dict[str, Any]) -> str:
    """A compressed edit can go forward only when its independent reading is grounded in the returned text."""
    review = CompletenessReview.model_validate_json(structured_reply(response))
    if (
        review.complete
        and len(review.evidence) == len(facts)
        and all(span.strip() and span in proposal for span in review.evidence)
    ):
        return proposal
    return original


def planned(response: dict[str, Any]) -> EditPlan:
    """The editor's complete, validated content plan."""
    try:
        return EditPlan.model_validate_json(structured_reply(response))
    except ValueError as error:
        raise SourceEditorError("malformed content plan") from error


def plan_prompt(source: str, pairs: Sequence[tuple[str, str]]) -> str:
    """The authentic demonstrations, then the original to plan."""
    shown = "\n".join(
        f"<example>\n<notes>\n{notes}\n</notes>\n<published>\n{published}\n</published>\n</example>"
        for notes, published in pairs
    )
    return f"{shown}\n<source>\n{source}\n</source>"


def plan_block(plan: EditPlan) -> str:
    """The plan and its register requirement, as the fact check and a retry see it."""
    facts = "\n".join(f"{number}. {fact}" for number, fact in enumerate(plan.facts, 1))
    return (
        f"<plan>\nregister: {plan.register_}\nrequirement: {REQUIREMENTS[plan.register_]}\n"
        f"agency: {plan.agency}\nfacts:\n{facts}\n</plan>"
    )


def selection_instruction(*, voice: bool, occasion: Occasion | None) -> str:
    """Choose the post-pass instructions for the occasion the gateway established."""
    if voice and occasion == "lineup":
        return lineups.INSTRUCTION
    if voice and occasion == "profile":
        return SELECT_INSTRUCTION + PROFILE_INSTRUCTION
    if voice and occasion == "numbered":
        return SELECT_INSTRUCTION + NUMBERED_INSTRUCTION
    if voice and occasion == "personal":
        return SELECT_INSTRUCTION + PERSONAL_INSTRUCTION
    instruction = SELECT_INSTRUCTION + VOICE_INSTRUCTION if voice else SELECT_INSTRUCTION
    return instruction + EVENT_INSTRUCTION if occasion == "event" else instruction


def planning_request(
    *, assess_investigation: bool, assess_lineup: bool, assess_emoji: bool = False
) -> tuple[str, dict[str, Any]]:
    """Only request designations that the input and the enabled serving treatments could use."""
    instruction = PLAN_INSTRUCTION + INVESTIGATION_INSTRUCTION if assess_investigation else PLAN_INSTRUCTION
    schema: dict[str, Any] = INVESTIGATION_SCHEMA if assess_investigation else PLAN_SCHEMA
    if assess_emoji:
        instruction += EMOJI_PLAN
        schema = {
            **schema,
            "properties": {**schema["properties"], "emoji_evidence": {"type": "string"}},
            "required": [*schema["required"], "emoji_evidence"],
        }
    if not assess_lineup:
        return instruction, schema
    return instruction + LINEUP_PLAN, {
        **schema,
        "properties": {
            **schema["properties"],
            "speaker_groups": {"type": "array", "items": {"type": "array", "items": {"type": "string"}}},
        },
        "required": [*schema["required"], "speaker_groups"],
    }


def selection_prompt(
    original: str, plan: EditPlan, excerpts: Sequence[str], drafts: Sequence[str], *, repair_allowed: bool
) -> str:
    """Show the fact check the original, its plan, the voice references and every draft by index."""
    style = "\n".join(f"<excerpt>\n{excerpt}\n</excerpt>" for excerpt in excerpts)
    numbered = "\n".join(f'<draft index="{index}">\n{draft}\n</draft>' for index, draft in enumerate(drafts))
    allowed = "yes" if repair_allowed else "no"
    head = f"<original>\n{original}\n</original>\n{plan_block(plan)}"
    return f"{head}\n{style}\n{numbered}\nCorrection allowed: {allowed}"


def writer_prompt(source: WriterSource, plan: EditPlan, exemplars: list[str]) -> str:
    """The trained prompt; a corrected source is followed by a short reminder of the plan."""
    prompt = build_prompt(source.text, exemplars)
    if source.origin != "repair":
        return prompt
    return (
        f"{prompt}\nKeep who did what as recorded ({plan.agency}) and these facts in order: {'; '.join(plan.facts)}. "
        "Write readily readable everyday prose and add no people, causes or reactions."
    )


@dataclass
class EditorRecovery:
    """Share a single timeout recovery across a rewrite's planning and selection stages."""

    request_deadline: float
    request_timer: asyncio.Timeout
    disconnected: Callable[[], Awaitable[bool]] | None = None
    primary_timeout_seconds: float = EDITOR_STAGE_TIMEOUT_SECONDS

    _prefer_fallback: bool = field(default=False, init=False)

    async def post[T](
        self,
        primary: Callable[[], Awaitable[T]],
        fallback: Callable[[], Awaitable[T]],
        stage_timer: asyncio.Timeout,
    ) -> tuple[T, bool]:
        """Cap only the recoverable primary POST so fallback and subsequent stages keep their own deadlines.

        A recovery arms the previously dormant whole-request timer. Remaining writer/editor work must still finish
        by the original request deadline. After recovery, later stages go straight to the responding model.
        """
        if self._prefer_fallback:
            log.info("Source editor continuing this rewrite on the recovered model")
            return await fallback(), True
        stage_deadline = stage_timer.when()
        post_deadline = asyncio.get_running_loop().time() + self.primary_timeout_seconds
        if stage_deadline is not None:
            post_deadline = min(post_deadline, stage_deadline)
        stage_timer.reschedule(None)
        post_timer = asyncio.timeout_at(post_deadline)
        try:
            async with post_timer:
                result = await primary()
        except TimeoutError:
            now = asyncio.get_running_loop().time()
            if not post_timer.expired() or self.request_timer.when() is not None or now >= self.request_deadline:
                raise
            self.request_timer.reschedule(self.request_deadline)
            if self.disconnected and await self.disconnected():
                raise
            log.warning(
                "Source editor primary POST exceeded its stage deadline (configured POST cap %.1fs); "
                "trying the configured fallback once",
                self.primary_timeout_seconds,
            )
            stage_timer.reschedule(min(self.request_deadline, now + TIMEOUT_FALLBACK_SECONDS))
            result = await fallback()
            self._prefer_fallback = True
            return result, True
        stage_timer.reschedule(stage_deadline)
        return result, False


def demonstrations(rows: Sequence[Example], chosen: Sequence[str] = ()) -> list[Example]:
    """The rough-to-published pairs shown to the editor: the configured ids, or two rough inputs and a formal one.

    The automatic choice is deterministic and prefers the roughest inputs and distinct source documents. Hand-picked ids
    (``APP_SOURCE_EDITOR_DEMONSTRATIONS``) are worth the trouble once you have read the training set.
    """
    by_id = {row.id: row for row in rows}
    if chosen:
        if missing := set(chosen).difference(by_id):
            raise ValueError(f"missing source-editor demonstrations: {sorted(missing)}")
        return [by_id[id_] for id_ in chosen]
    rough = sorted((r for r in rows if r.style in ROUGH_STYLES), key=lambda r: (ROUGH_STYLES.index(r.style), r.id))
    formal = sorted((r for r in rows if r.style == "formal"), key=lambda r: r.id)
    picked: list[Example] = []
    for pool, count in ((rough, 2), (formal, 1)):
        taken = 0
        for row in pool:
            if taken < count and row.link not in {other.link for other in picked}:
                picked.append(row)
                taken += 1
    if not picked:
        raise ValueError("the source editor needs demonstrations; build the training examples first")
    return picked


class SourceEditor:
    """Read authentic demonstrations once and share one ADC token across concurrent requests."""

    def __init__(
        self,
        project: str,
        model: str,
        datasets: Path,
        fallback: str | None = None,
        *,
        demonstration_ids: Sequence[str] = (),
        quoted_narration: bool = False,
        promotion_claims: bool = False,
        expressive_emoji: bool = False,
    ) -> None:
        self._quoted_narration = quoted_narration
        self._promotion_claims = promotion_claims
        self._expressive_emoji = expressive_emoji
        shown = demonstrations(read_jsonl(datasets / "train_examples.jsonl", Example), demonstration_ids)
        self._examples = []
        self._pairs = [(example.neutral, example.target) for example in shown]
        for example in (row for row in shown if row.style != "formal"):
            self._examples.extend(
                [
                    {"role": "user", "parts": [{"text": example.neutral}]},
                    {
                        "role": "model",
                        "parts": [{"text": Edit(action="restate", draft=example.target).model_dump_json()}],
                    },
                ]
            )
        self._project = project
        self._urls = [
            f"https://aiplatform.eu.rep.googleapis.com/v1/projects/{project}/locations/eu/"
            f"publishers/google/models/{name}:generateContent"
            for name in (model, fallback)
            if name
        ]
        self._credentials: Credentials = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])[
            0
        ]
        self._auth_lock = asyncio.Lock()

    def _headers(self) -> dict[str, str]:
        headers: dict[str, str] = {}
        self._credentials.before_request(Request(), "POST", self._urls[0], headers)
        headers["x-goog-user-project"] = self._project
        return headers

    async def _generate(
        self,
        instruction: str,
        contents: list[dict[str, Any]],
        schema: dict[str, Any],
        temperature: float,
        client: httpx.AsyncClient,
        timeout: float,
        schema_field: str = "responseSchema",
        recovery: EditorRecovery | None = None,
    ) -> dict[str, Any]:
        """One bounded EU Vertex call with ADC credentials (never the model service's ID token).

        Gemini 4 models draw on shared capacity, so a 429 is retried once and then sent to the fallback model, and a
        reply that stopped early (a runaway generation hitting the token cap) is also retried on the fallback.
        A gateway request with time left can recover one expired primary POST on the same configured fallback.
        """
        payload = {
            "systemInstruction": {"parts": [{"text": instruction}]},
            "contents": contents,
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": 8192,
                "thinkingConfig": {"thinkingLevel": "LOW"},
                "responseMimeType": "application/json",
                schema_field: schema,
            },
        }
        try:
            async with asyncio.timeout(min(timeout, EDITOR_STAGE_TIMEOUT_SECONDS)) as stage_timer:
                async with self._auth_lock:
                    headers = await asyncio.to_thread(self._headers)

                async def post(url: str) -> httpx.Response:
                    return await client.post(url, headers=headers, json=payload)

                reply: dict[str, Any] | None = None
                for url in self._urls:
                    name = url.rsplit("/", 1)[1]
                    for attempt in range(2):
                        if recovery and url == self._urls[0] and self._urls[-1] != url:
                            response, used_fallback = await recovery.post(
                                lambda: post(self._urls[0]), lambda: post(self._urls[-1]), stage_timer
                            )
                            if used_fallback:
                                response.raise_for_status()
                                return response.json()
                        else:
                            response = await post(url)
                        if response.status_code != httpx.codes.TOO_MANY_REQUESTS:
                            break
                        log.warning("Source editor rate limited (%s, attempt %d)", name, attempt + 1)
                        await asyncio.sleep(1 + attempt)
                    else:
                        continue
                    response.raise_for_status()
                    reply = response.json()
                    finish = (reply.get("candidates") or [{}])[0].get("finishReason")
                    if finish == "STOP":
                        return reply
                    log.warning("Source editor stopped early (%s, %s)", name, finish)
                if reply is None:
                    raise SourceEditorError("every source editor model is rate limited")
                return reply
        except (GoogleAuthError, TimeoutError, ValueError) as error:
            raise SourceEditorError("source editor request failed") from error

    async def prepare(
        self, source: str, client: httpx.AsyncClient, timeout: float, *, recovery: EditorRecovery | None = None
    ) -> str:
        """Prepare the final writer's input with a bounded EU Vertex call, using the gateway's HTTP pool."""
        contents = [*self._examples, {"role": "user", "parts": [{"text": source}]}]
        response = await self._generate(INSTRUCTION, contents, EDIT_SCHEMA, 0.35, client, timeout, recovery=recovery)
        return edited_text(response, source)

    async def plan(
        self,
        original: str,
        client: httpx.AsyncClient,
        timeout: float,
        *,
        assess_investigation: bool = False,
        assess_lineup: bool = False,
        recovery: EditorRecovery | None = None,
    ) -> EditPlan:
        """Plan register, agency and facts from the original; the draft field is generated after them."""
        contents = [{"role": "user", "parts": [{"text": plan_prompt(original, self._pairs)}]}]
        instruction, schema = planning_request(
            assess_investigation=assess_investigation, assess_lineup=assess_lineup, assess_emoji=self._expressive_emoji
        )
        if self._promotion_claims:
            instruction += PROMOTION_PLAN
            schema = {
                **schema,
                "properties": {**schema["properties"], "promotional_frame": {"type": "string"}},
                "required": [*schema["required"], "promotional_frame"],
            }
        response = await self._generate(
            instruction,
            contents,
            schema,
            0.35,
            client,
            timeout,
            schema_field="responseJsonSchema",
            recovery=recovery,
        )
        return planned(response)

    async def _edit_report(
        self,
        original: str,
        prompt: str,
        spans: Sequence[str],
        client: httpx.AsyncClient,
        timeout: float,
        recovery: EditorRecovery | None,
    ) -> str:
        """Rewrite eligible narration, then independently audit only the assembled result against the source."""
        originals = narration_gaps(original, spans)
        slots = [
            {"text": gap, "editable": editable_narration(gap), "followed_by": quote}
            for gap, quote in zip(originals, [*spans, ""], strict=True)
        ]
        if not any(editable_narration(gap) for gap in originals):
            log.info("Preserved attribution and uncertainty around %d fixed quotations", len(spans))
            return reporting_layout(original, original, spans)
        size = len(slots)
        prompt += f"\nNarration slots, in order: {json.dumps(slots, ensure_ascii=False)}\nReturn {size} strings."
        schema = {"type": "array", "items": {"type": "string"}, "minItems": size, "maxItems": size}
        log.info("Editing narration around %d fixed quotations", len(spans))
        response = await self._generate(
            NARRATION_INSTRUCTION,
            [{"role": "user", "parts": [{"text": prompt}]}],
            schema,
            0.2,
            client,
            timeout,
            schema_field="responseJsonSchema",
            recovery=recovery,
        )
        try:
            edits = TypeAdapter(list[str]).validate_json(structured_reply(response))
            proposal = edit_narration(spans, originals, edits)
        except ValueError as error:
            raise NoFaithfulDraft("invalid narration around source quotations") from error
        if proposal == original.strip():
            return reporting_layout(original, proposal, spans)
        pairs = list(zip(originals, narration_gaps(proposal, spans), strict=True))
        audit_prompt = json.dumps({"original": original, "proposal": proposal, "slot_pairs": pairs}, ensure_ascii=False)
        review = {
            "type": "object",
            "properties": {"reason": {"type": "string"}, "keep": {"type": "boolean"}},
            "required": ["reason", "keep"],
        }
        log.info("Checking equivalence of %d narration slots", size)
        reply = await self._generate(
            NARRATION_AUDIT,
            [{"role": "user", "parts": [{"text": audit_prompt}]}],
            {"type": "array", "items": review, "minItems": size, "maxItems": size},
            0.0,
            client,
            timeout,
            schema_field="responseJsonSchema",
            recovery=recovery,
        )
        try:
            decisions = TypeAdapter(list[NarrationDecision]).validate_json(structured_reply(reply))
            log.info(
                "Restored %d narration slots after equivalence check", sum(not decision.keep for decision in decisions)
            )
            verified = verified_narration(original, proposal, spans, [decision.keep for decision in decisions])
            return reporting_layout(original, verified, spans)
        except ValueError as error:
            raise NoFaithfulDraft("invalid independent narration review") from error

    async def _check_shortening(
        self,
        original: str,
        proposal: str,
        facts: Sequence[str],
        client: httpx.AsyncClient,
        timeout: float,
        recovery: EditorRecovery | None,
    ) -> str:
        """Allow one short factual review; a clear original remains usable if the review is unavailable."""
        count = len(facts)
        schema = {
            "type": "object",
            "properties": {
                "evidence": {"type": "array", "items": {"type": "string"}, "minItems": count, "maxItems": count},
                "complete": {"type": "boolean"},
            },
            "required": ["evidence", "complete"],
        }
        prompt = json.dumps({"source": original, "rewrite": proposal, "facts": facts}, ensure_ascii=False)
        log.info("Checking compressed ordinary rewrite against %d plan facts", count)
        try:
            async with asyncio.timeout(min(timeout, TIMEOUT_FALLBACK_SECONDS)):
                response = await self._generate(
                    COMPLETENESS_INSTRUCTION,
                    [{"role": "user", "parts": [{"text": prompt}]}],
                    schema,
                    0.0,
                    client,
                    timeout,
                    schema_field="responseJsonSchema",
                    recovery=recovery,
                )
                return complete_shortening(original, proposal, facts, response)
        except SourceEditorError, ValueError, httpx.HTTPError, TimeoutError:
            log.warning("Compressed rewrite could not be verified; using original wording")
            return original

    async def _verify_promotion(
        self, original: str, proposal: str, client: httpx.AsyncClient, timeout: float, recovery: EditorRecovery | None
    ) -> str:
        """Independently check the rendered claims and repair supported spans within the request deadline."""
        contents = [
            {
                "role": "user",
                "parts": [{"text": json.dumps({"source": original, "rewrite": proposal}, ensure_ascii=False)}],
            }
        ]
        item = {
            "type": "object",
            "properties": {key: {"type": "string"} for key in ClaimCorrection.model_fields},
            "required": list(ClaimCorrection.model_fields),
        }
        log.info("Checking rendered promotional claims for equivalence")
        response = await self._generate(
            PROMOTION_AUDIT,
            contents,
            {
                "type": "object",
                "properties": {
                    "confirmed_actions": {"type": "string"},
                    "comparative_outcome": {"type": "string"},
                    "corrections": {"type": "array", "items": item},
                },
                "required": list(PromotionReview.model_fields),
            },
            0.0,
            client,
            timeout,
            schema_field="responseJsonSchema",
            recovery=recovery,
        )
        try:
            corrections = PromotionReview.model_validate_json(structured_reply(response)).corrections
            result = corrected_promotion(original, proposal, corrections)
        except ValueError:
            log.warning("Promotional correction lacked source evidence; using original wording")
            return original
        log.info("Applied %d grounded promotional corrections", len(corrections))
        return result

    async def select(
        self,
        original: str,
        plan: EditPlan,
        excerpts: Sequence[str],
        drafts: Sequence[str],
        client: httpx.AsyncClient,
        timeout: float,
        *,
        repair_allowed: bool,
        voice: bool = False,
        occasion: Occasion | None = None,
        recovery: EditorRecovery | None = None,
        emoji_choice: EmojiChoice | None = None,
    ) -> int | str:
        """Post-pass: the most author-like faithful draft, a minimal fix, or (voice) a voiced rewrite."""
        prompt = selection_prompt(original, plan, excerpts, drafts, repair_allowed=repair_allowed)
        if (
            voice
            and repair_allowed
            and self._quoted_narration
            and (spans := report_quotations(original, classified=plan.register_ in {"reported", "notes"}))
        ):
            return await self._edit_report(original, prompt, spans, client, timeout, recovery)
        instruction = selection_instruction(voice=voice, occasion=occasion)
        schema: dict[str, Any] = SELECT_SCHEMA
        frame = plan.grounded_promotion(original) if voice and repair_allowed and self._promotion_claims else ""
        beat = ""
        if voice and repair_allowed and self._expressive_emoji and plan.register_ != "reported":
            beat = grounded_beat(original, plan.emoji_evidence, promotional_frame=frame)
        expressive_emoji = bool(beat)
        if beat:
            log.info("Source plan identified an unquoted beat for emoji placement")
            prompt += f"\nOriginal author's beat eligible for an emoji: {json.dumps(beat, ensure_ascii=False)}"
        labels = lineups.speaker_labels(original, plan.speaker_groups) if voice and occasion == "lineup" else ()
        promotion = (
            voice
            and repair_allowed
            and self._promotion_claims
            and occasion is None
            and (bool(frame) or plan.register_ == "hype")
        )
        if labels:
            prompt += f"\nFixed speaker labels in order: {json.dumps(labels, ensure_ascii=False)}"
            schema = lineups.announcement_schema(len(labels), expressive_emoji=expressive_emoji)
            if expressive_emoji:
                instruction += lineups.EMOJI_INSTRUCTION
        else:
            if promotion:
                instruction, schema = PROMOTION_INSTRUCTION, PROMOTION_SCHEMA
                if frame:
                    prompt += f"\nReconsider this source framing after stating its real point: {json.dumps(frame)}"
                log.info("Editing promotional claims against the source (grounded frame: %s)", bool(frame))
            if expressive_emoji:
                instruction += EMOJI_INSTRUCTION
                schema = emoji_schema(schema)
        contents = [{"role": "user", "parts": [{"text": prompt}]}]
        response = await self._generate(
            instruction, contents, schema, 0.2 if voice else 0.0, client, timeout, recovery=recovery
        )
        if labels:
            try:
                parts = lineups.Announcement.model_validate_json(structured_reply(response))
                return parts.render(labels, choice=emoji_choice if expressive_emoji else None)
            except ValueError as error:
                raise NoFaithfulDraft("invalid announcement around fixed speaker names") from error
        if voice:
            result = voiced_text(response, len(drafts), choice=emoji_choice if expressive_emoji else None)
        else:
            result = selected_draft(response, len(drafts), repair_allowed=repair_allowed)
        proposal = drafts[result] if isinstance(result, int) else result
        if promotion:
            verified = await self._verify_promotion(original, proposal, client, timeout, recovery)
        elif plan.needs_completeness_check(original, proposal):
            verified = await self._check_shortening(original, proposal, plan.facts, client, timeout, recovery)
            if verified == original:
                log.info("Restored source after compressed rewrite check")
                if emoji_choice:
                    emoji_choice.mark, emoji_choice.anchor = "", ""
        else:
            return result
        return result if verified == proposal else verified
