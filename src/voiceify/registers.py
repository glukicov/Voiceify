"""Build a register-transfer dataset with real author targets and deliberately dissimilar input voices."""

import hashlib
import json
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from difflib import SequenceMatcher
from pathlib import Path

from pydantic import BaseModel, TypeAdapter

from voiceify.config import Settings
from voiceify.datasets import build_examples, write_examples
from voiceify.documents import Document, read_documents
from voiceify.evaluate import FENCE
from voiceify.features import Chunk, build_chunks
from voiceify.llm import ChatClient, build_chat_client
from voiceify.pairs import STYLES, Pair, assign_split, generate_pairs
from voiceify.prompting import build_prompt
from voiceify.rag import FastEmbedder, VectorIndex
from voiceify.store import append_jsonl, read_jsonl, write_jsonl

REGISTER_STYLES = {
    "chat": (
        "a casual group-chat message by a different speaker with a distinct vocabulary. Use informal slang, "
        "contractions, lowercase, and loose punctuation. Write natural messages rather than a list of slang words"
    ),
    "dictation": (
        "a rambling, unedited voice memo from someone remembering the same facts. Use interruptions, "
        "informal circumlocutions and some false starts. Tell the events from a different starting point "
        "when their timing permits"
    ),
}
FORUM_STYLE = {
    "forum": (
        "a terse, messy forum reply from a casual engineer using slang and abbreviations. Open with the outcome, "
        "then give supporting details out of the source order. Reconstruct sentences in your own wording from "
        "the supplied fact notes. Use fragments or run-ons and minimal punctuation. Keep every fact but avoid "
        "repeating more than four consecutive words except names, measurements and technical terms"
    )
}
HYPE_STYLE = {
    "hype": (
        "a LinkedIn thought-leadership post by a different author. Use grand claims, em-dash asides, "
        "'this isn't just X, it's Y' contrasts, rhetorical triplets and buzzwords such as game-changer, paradigm "
        "shift, unlock, journey and the future of work. Use short one-line paragraphs and no emoji. Bury every "
        "concrete fact inside the hype rather than dropping it"
    )
}
SLOP_STYLE = {
    "slop": (
        "generic AI-assistant prose, as a chatbot would write it: em dashes, 'it's not X, it's Y' contrasts, "
        "rhetorical triplets, stock openers such as 'In today's fast-paced world', and words such as delve, "
        "leverage, seamless, robust and unlock. Keep it fluent, confident and impersonal, with no emoji"
    )
}
DASH_INSTRUCTION = """Replace every em dash in the passage with the punctuation a careful writer who never uses em
dashes would choose: a comma, a colon, a full stop with a new sentence, or brackets. Fix '--' command flags that a
typesetter turned into an em dash back to '--'. Change nothing else: keep every word, emoji, line break and other
punctuation exactly. Return only the passage."""
EM_DASH = re.compile(r"\s*\u2014\s*")
WORDS = re.compile(r"[\w']+")


class Dashless(BaseModel, frozen=True):
    """A cached dash-free rewrite of one passage, keyed by the passage's SHA-256."""

    digest: str
    text: str


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def dashless(texts: list[str], client: ChatClient, cache: Path) -> dict[str, str]:
    """Map each passage to an em-dash-free version with identical words, using the pair model and a rule fallback.

    Publishing platforms typeset em dashes the author never typed; as targets they would teach dashes as voice.
    """
    done = {row.digest: row.text for row in read_jsonl(cache, Dashless)}
    todo = [text for text in dict.fromkeys(texts) if EM_DASH.search(text) and _digest(text) not in done]

    def clean(text: str) -> Dashless:
        reply = client.complete(DASH_INSTRUCTION, text, temperature=0).strip()
        if EM_DASH.search(reply) or WORDS.findall(reply.casefold()) != WORDS.findall(text.casefold()):
            reply = EM_DASH.sub(", ", text)
        return Dashless(digest=_digest(text), text=reply)

    with ThreadPoolExecutor(max_workers=8) as executor:
        for row in executor.map(clean, todo):
            append_jsonl(cache, [row])
            done[row.digest] = row.text
    return {text: done.get(_digest(text), text) for text in texts}


REGISTER_PROMPT = """Extract the meaning of the passage silently, then express it from scratch as {style}.
The input you write should sound completely unlike the author. Change sentence boundaries, word choices, transitions
and structure. You can move the conclusion to the start. Preserve every technical fact, name, quantity, time,
decision, negation and point of view. Keep all causal and chronological relationships intact. Preserve technical
identifiers verbatim. Never invent a detail, name, discussion, motive, quotation or result. Never describe the
rewriting process. Avoid the author's stylistic flourishes and emoji. Output only the alternate passage.

Author's original:
{passage}"""


def wording_overlap(original: str, alternate: str) -> float:
    """Measure ordered word reuse independent of case, emoji and punctuation."""
    words = re.compile(r"\w+")
    return SequenceMatcher(
        None, words.findall(original.casefold()), words.findall(alternate.casefold()), autojunk=False
    ).ratio()


def register_mix(ordinary: list[Pair], shifted: list[Pair]) -> list[Pair]:
    """Retain distinct register examples and one ordinary training input per original.

    All ordinary held-out inputs survive so results are comparable to prior runs. A document's
    assigned split and target come from the original pair store. A shift generated for a stale
    version of a target cannot enter the training set.
    """
    by_chunk: dict[str, list[Pair]] = defaultdict(list)
    for pair in ordinary:
        by_chunk[pair.chunk_id].append(pair)
    result: list[Pair] = []
    for chunk_id, variants in sorted(by_chunk.items()):
        if variants[0].split == "test":
            result.extend(variants)
        else:
            variants = sorted(variants, key=lambda item: item.style)
            digest = hashlib.sha256(chunk_id.encode()).digest()
            result.append(variants[int.from_bytes(digest[:4]) % len(variants)])
    for pair in shifted:
        if variants := by_chunk.get(pair.chunk_id):
            source = variants[0]
            if (pair.original, pair.split, pair.link) == (
                source.original,
                source.split,
                source.link,
            ) and wording_overlap(pair.original, pair.neutral) <= 0.65:
                result.append(pair)
    return result


AUDIT_INSTRUCTION = """Compare each alternative draft against the author's original. They should carry the same facts.
Ignore differences in tone, paragraph order, headings, rhetorical devices and idiom. Reject an invented factual claim,
wrong name, number, direction or chronology, or an omitted substantive claim required to reconstruct the original.
Accept equivalent spellings, rounded verbal expressions only if their numerical value is unchanged, and harmless
conversational filler. For each alternative key, return either the exact word "ok" or a short reason for rejection.
Return only a JSON object mapping every supplied key to its verdict."""


class Audit(BaseModel, frozen=True):
    """A semantic consistency verdict keyed to a particular pair and judge version."""

    digest: str
    verdict: str


def audit_inputs(pairs: list[Pair], client: ChatClient, model: str, cache: Path) -> list[Pair]:
    """Keep pairs in which a separate model found that the alternate input supports the authentic target."""
    verdicts = {item.digest: item.verdict for item in read_jsonl(cache, Audit)}

    def identity(pair: Pair) -> str:
        content = "\0".join((AUDIT_INSTRUCTION, model, pair.original, pair.neutral))
        return hashlib.sha256(content.encode()).hexdigest()

    groups: dict[str, list[Pair]] = defaultdict(list)
    for pair in pairs:
        if identity(pair) not in verdicts:
            groups[pair.chunk_id].append(pair)

    def review(group: list[Pair]) -> list[Audit]:
        alternatives = {item.style: item.neutral for item in group}
        prompt = json.dumps({"original": group[0].original, "alternatives": alternatives}, ensure_ascii=False)
        response = client.complete(AUDIT_INSTRUCTION, prompt, model=model, temperature=0)
        grades = TypeAdapter(dict[str, str]).validate_json(FENCE.sub("", response.strip()))
        if grades.keys() != alternatives.keys():
            raise ValueError("fact audit did not grade all supplied inputs")
        return [Audit(digest=identity(item), verdict=grades[item.style].strip().lower()) for item in group]

    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(review, group) for group in groups.values()]
        for future in as_completed(futures):
            results = future.result()
            append_jsonl(cache, results)
            verdicts.update({item.digest: item.verdict for item in results})
    return [pair for pair in pairs if verdicts[identity(pair)] == "ok"]


def additional_chunks(existing: list[Chunk], documents: list[Document], settings: Settings) -> list[Chunk]:
    """Deduplicate new source captures against the frozen corpus and cap long formal ones.

    Train/test assignment uses a document's URL. A close paraphrase or mirror from another URL
    would defeat this holdout, so match overlapping eight-word sequences across documents too.
    Evenly spaced excerpts of ``sampled_links`` keep a formal register from drowning out the shorter prose.
    """
    links = {chunk.link for chunk in existing}
    eligible = [doc for doc in documents if doc.link not in links]
    chunks = build_chunks(eligible, settings.chunk_min_chars, settings.chunk_max_chars)
    cap = settings.sampled_link_chunks
    for link in settings.sampled_links:
        passages = [chunk for chunk in chunks if chunk.link == link]
        if len(passages) > cap:
            positions = {round(i * (len(passages) - 1) / (cap - 1)) for i in range(cap)}
            selected = {chunk.id for i, chunk in enumerate(passages) if i in positions}
            chunks = [chunk for chunk in chunks if chunk.link != link or chunk.id in selected]

    def shingles(chunk: Chunk) -> set[tuple[str, ...]]:
        words = re.findall(r"\w+", chunk.text.casefold())
        return {tuple(words[i : i + 8]) for i in range(len(words) - 7)}

    seen = [shingles(chunk) for chunk in existing]
    retained = []
    for chunk in sorted(
        chunks, key=lambda c: (assign_split(c.link, settings.test_fraction) == "train", c.link, c.index)
    ):
        terms = shingles(chunk)
        if len(terms) < 8 or any(other and len(terms & other) >= 0.45 * min(len(terms), len(other)) for other in seen):
            continue
        seen.append(terms)
        retained.append(chunk)
    return retained


CAPTURE_DEBRIS = re.compile(
    r"unsplash|(?:photo|image) by|originally published in|highlighting and responding to|!\[",
    re.IGNORECASE,
)


def usable_target(chunk: Chunk, excluded: frozenset[str] = frozenset()) -> bool:
    """Exclude source duplicates of held-out stories and excerpts damaged by HTML/code removal."""
    return (
        chunk.link not in excluded
        and not CAPTURE_DEBRIS.search(chunk.text)
        and not chunk.text.rstrip().endswith((":", "—", "\u2013", "-", "(e.g."))
    )


class Probe(BaseModel, frozen=True):
    """Only the test input and identifier are admitted from a release case."""

    id: str
    input: str


class ProbePrompt(BaseModel, frozen=True, extra="forbid"):
    """The GPU runner uses this separate record only after training completes."""

    id: str
    prompt: str


def prepare_register_dataset(
    settings: Settings,
    directory: Path,
    documents: Path | None = None,
    probes: Path | None = None,
    *,
    normalise_dashes: bool = False,
) -> dict[str, int]:
    """Generate challenging inputs, preserve document holdouts, and materialize an isolated candidate dataset."""
    chunks = read_jsonl(settings.chunks_path, Chunk)
    ordinary = read_jsonl(settings.pairs_path, Pair)
    if not chunks or not ordinary:
        raise ValueError("prepare the source chunks and neutral pairs before generating register examples")
    extra = additional_chunks(chunks, read_documents(documents), settings) if documents else []
    frozen_holdout = {pair.link for pair in ordinary if pair.split == "test"}
    chunks = [
        chunk for chunk in chunks if chunk.link in frozen_holdout or usable_target(chunk, settings.excluded_links)
    ]
    extra = [chunk for chunk in extra if usable_target(chunk, settings.excluded_links)]
    chunks.extend(extra)
    client = build_chat_client(settings)
    try:
        if extra:
            generate_pairs(
                extra,
                client,
                directory / "extra-notes.jsonl",
                settings.test_fraction,
                styles={"notes": STYLES["notes"]},
            )
            ordinary.extend(read_jsonl(directory / "extra-notes.jsonl", Pair))
        generate_pairs(
            chunks,
            client,
            directory / "shifted.jsonl",
            settings.test_fraction,
            styles=REGISTER_STYLES,
            prompt_template=REGISTER_PROMPT,
        )
        generate_pairs(
            chunks,
            client,
            directory / "forum.jsonl",
            settings.test_fraction,
            styles=FORUM_STYLE,
            prompt_template=REGISTER_PROMPT,
            source_texts={item.chunk_id: item.neutral for item in ordinary if item.style == "notes"},
        )
        generate_pairs(
            chunks,
            client,
            directory / "hype.jsonl",
            settings.test_fraction,
            styles=HYPE_STYLE,
            prompt_template=REGISTER_PROMPT,
        )
        if normalise_dashes:
            generate_pairs(
                chunks,
                client,
                directory / "slop.jsonl",
                settings.test_fraction,
                styles=SLOP_STYLE,
                prompt_template=REGISTER_PROMPT,
            )
        current = {chunk.id: chunk.text for chunk in chunks}
        ordinary = [pair for pair in ordinary if current.get(pair.chunk_id) == pair.original]
        stores = ("shifted", "forum", "hype", "slop")
        shifted = [pair for name in stores for pair in read_jsonl(directory / f"{name}.jsonl", Pair)]
        mix = register_mix(ordinary, shifted)
        hard_styles = REGISTER_STYLES | FORUM_STYLE | HYPE_STYLE | SLOP_STYLE
        hard = [pair for pair in mix if pair.style in hard_styles]
        ordinary_mix = [pair for pair in mix if pair.style not in hard_styles]
        mix = ordinary_mix + audit_inputs(hard, client, settings.meta_judge_model_id, directory / "audit.jsonl")
        if normalise_dashes:
            clean = dashless([c.text for c in chunks] + [p.original for p in mix], client, directory / "dashless.jsonl")
            chunks = [chunk.model_copy(update={"text": clean[chunk.text]}) for chunk in chunks]
            mix = [
                pair.model_copy(update={"original": clean[pair.original]}) if pair.split == "train" else pair
                for pair in mix
            ]
    finally:
        client.close()
    mix = [pair.model_copy(update={"split": "train"}) if pair.link in settings.sampled_links else pair for pair in mix]
    training_links = {pair.link for pair in mix if pair.split == "train"}
    heldout_links = {pair.link for pair in mix if pair.split == "test"}
    if training_links & heldout_links:
        raise ValueError("a source document occurs in both dataset splits")
    embedder = FastEmbedder(settings.embedding_model)
    index = VectorIndex.build(
        [chunk for chunk in chunks if chunk.link in training_links], embedder, settings.embedding_model
    )
    index.save(directory / "index")
    examples = build_examples(mix, index, embedder)
    write_examples(examples, directory / "datasets")
    if probes:
        probe_prompts = []
        for probe in read_jsonl(probes, Probe):
            hits = index.search(embedder.embed_query(probe.input), 2)
            probe_prompts.append(ProbePrompt(id=probe.id, prompt=build_prompt(probe.input, [c.text for c, _ in hits])))
        write_jsonl(directory / "datasets" / "probe_examples.jsonl", probe_prompts)
    else:
        (directory / "datasets" / "probe_examples.jsonl").unlink(missing_ok=True)
    return {split: len(items) for split, items in examples.items()}
