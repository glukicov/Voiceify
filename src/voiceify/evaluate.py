"""Stage 7: compare models on the held-out documents, by LLM judge and by the author's own blind vote.

Every candidate rewrites the same test prompts: each model before and after fine-tuning, plus the author's real
original as a hidden control. The original is the ceiling: a judge or a voter that does not rate it top
is telling you something about the judge or the voter.

The judge never sees the original passage it is grading against, only other passages the author wrote (the
exemplars in the prompt). With the original as a reference, "voice" would collapse into "closeness to
the target", and the control would score a free 5.
"""

import json
import logging
import random
import re
import string
from collections import defaultdict
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import openai
from pydantic import BaseModel, Field, ValidationError

from voiceify.datasets import Example
from voiceify.llm import ChatClient
from voiceify.store import read_jsonl, write_jsonl

log = logging.getLogger(__name__)

ORIGINAL = "original"
PASSAGE = re.compile(r"<passage>\n(.*?)\n</passage>", re.DOTALL)
FENCE = re.compile(r"^```(?:json)?\s*|\s*```$")
JUDGE_SYSTEM = "You are a strict, consistent writing judge. Reply with JSON only."
JUDGE_PROMPT = """Grade a rewrite of a neutral text into a specific author's voice.

Passages the author wrote (for voice only; they are about other topics):
{exemplars}

Neutral text (the facts that must survive):
<neutral>
{neutral}
</neutral>

Rewrite to grade:
<rewrite>
{rewrite}
</rewrite>

Score each from 1 (worst) to 5 (best):
- meaning: every fact, name, number and claim of the neutral text is kept, and nothing is invented.
- voice: it reads like the author of the passages wrote it (tone, humour, rhythm, emoji, formatting habits), \
not like a generic assistant.

Reply as JSON: {{"meaning": <1-5>, "voice": <1-5>, "reason": "<one sentence>"}}"""


class Generation(BaseModel, frozen=True):
    """One output line written by ``jobs/train.py``."""

    id: str
    output: str


class Verdict(BaseModel, frozen=True):
    """The judge's scores for one candidate on one example."""

    meaning: int = Field(ge=1, le=5)
    voice: int = Field(ge=1, le=5)
    reason: str = ""


class Judged(BaseModel, frozen=True):
    """A verdict with what it is about; ``verdict`` is ``None`` when the judge failed or replied nonsense."""

    id: str
    candidate: str
    verdict: Verdict | None


class Score(BaseModel, frozen=True):
    """Mean judge scores for one candidate over every example it was graded on."""

    candidate: str
    meaning: float
    voice: float
    graded: int
    failed: int


class BlindItem(BaseModel, frozen=True):
    """What the voter sees: the neutral input and anonymous options."""

    id: str
    neutral: str
    options: dict[str, str]


def load_candidates(examples: list[Example], runs_dir: Path) -> dict[str, dict[str, str]]:
    """``{candidate: {example id: text}}`` for every run's ``base`` and ``finetuned`` outputs, plus the original."""
    candidates = {ORIGINAL: {example.id: example.target for example in examples}}
    if not runs_dir.is_dir():
        return candidates
    for run in sorted(path for path in runs_dir.iterdir() if path.is_dir() and not path.name.endswith("-smoke")):
        for stage in ("base", "finetuned"):
            rows = read_jsonl(run / f"{stage}.jsonl", Generation)
            if rows:
                candidates[f"{run.name}/{stage}"] = {row.id: row.output for row in rows}
    return candidates


def parse_verdict(reply: str) -> Verdict | None:
    """Read the judge's JSON, tolerating a Markdown code fence around it."""
    try:
        return Verdict.model_validate_json(FENCE.sub("", reply.strip()))
    except ValidationError:
        return None


def judge(
    examples: list[Example],
    candidates: dict[str, dict[str, str]],
    client: ChatClient,
    model: str | None = None,
    workers: int = 8,
) -> list[Judged]:
    """Grade every candidate's output on every example it has; failures are kept, as ``verdict=None``."""
    jobs = [
        (example, name, outputs[example.id])
        for example in examples
        for name, outputs in candidates.items()
        if example.id in outputs
    ]

    def grade(example: Example, name: str, rewrite: str) -> Judged:
        prompt = JUDGE_PROMPT.format(
            exemplars="\n".join(f"<passage>\n{text}\n</passage>" for text in PASSAGE.findall(example.prompt)),
            neutral=example.neutral,
            rewrite=rewrite,
        )
        try:
            verdict = parse_verdict(client.complete(JUDGE_SYSTEM, prompt, model=model, temperature=0))
        except openai.OpenAIError as error:
            log.warning("Judge failed on %s/%s: %s", example.id, name, error)
            verdict = None
        return Judged(id=example.id, candidate=name, verdict=verdict)

    with ThreadPoolExecutor(max_workers=workers) as executor:
        return list(executor.map(lambda job: grade(*job), jobs))


def summarise(judged: Iterable[Judged]) -> list[Score]:
    """Mean scores per candidate, best voice first; failed verdicts are counted, not averaged in."""
    groups: dict[str, list[Judged]] = defaultdict(list)
    for item in judged:
        groups[item.candidate].append(item)
    scores = []
    for name, items in groups.items():
        verdicts = [item.verdict for item in items if item.verdict]
        scores.append(
            Score(
                candidate=name,
                meaning=sum(v.meaning for v in verdicts) / len(verdicts) if verdicts else 0,
                voice=sum(v.voice for v in verdicts) / len(verdicts) if verdicts else 0,
                graded=len(verdicts),
                failed=len(items) - len(verdicts),
            )
        )
    return sorted(scores, key=lambda score: (score.voice, score.meaning), reverse=True)


def build_blind(
    examples: list[Example], candidates: dict[str, dict[str, str]], seed: int = 0
) -> tuple[list[BlindItem], dict[str, dict[str, str]]]:
    """One item per test passage (a random style of it), with candidates shuffled into letters per item.

    Returns the items and the key (``{item id: {letter: candidate}}``), which belong in separate files so
    the voting notebook cannot show the answer before the votes are in.
    """
    rng = random.Random(seed)  # noqa: S311
    by_passage: dict[str, list[Example]] = defaultdict(list)
    for example in examples:
        by_passage[example.id.rsplit("-", 1)[0]].append(example)
    items, key = [], {}
    for passage in sorted(by_passage):
        example = rng.choice(sorted(by_passage[passage], key=lambda e: e.id))
        names = [name for name, outputs in candidates.items() if example.id in outputs]
        rng.shuffle(names)
        letters = dict(zip(string.ascii_uppercase, names, strict=False))
        items.append(
            BlindItem(
                id=example.id,
                neutral=example.neutral,
                options={letter: candidates[name][example.id] for letter, name in letters.items()},
            )
        )
        key[example.id] = letters
    return items, key


def write_blind(items: list[BlindItem], key: dict[str, dict[str, str]], directory: Path) -> None:
    """``blind.jsonl`` is what the notebook shows; ``blind_key.json`` is only opened to reveal."""
    write_jsonl(directory / "blind.jsonl", items)
    (directory / "blind_key.json").write_text(json.dumps(key, indent=2))
