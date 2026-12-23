"""Build preference pairs exclusively from rows in the frozen training split."""

import hashlib
import re
from collections import Counter
from typing import Any

NUMBER = re.compile(r"(?<![\w.,])\d+(?![\w.,])")
SENTENCES = re.compile(r"(?<=[.!?])\s+")


def factual_negative(target: str, source: str) -> tuple[str, str] | None:
    """Change a shared number, or remove a full sentence containing a name or number from the source."""
    for match in NUMBER.finditer(target):
        value = match.group()
        if value in NUMBER.findall(source) and int(value) < 1_000_000:
            return target[: match.start()] + str(int(value) + 1) + target[match.end() :], "changed_number"
    sentences = SENTENCES.split(target)
    if len(sentences) < 2:
        return None
    for i, sentence in enumerate(sentences):
        if len(sentence.split()) < 5:
            continue
        anchors = re.findall(r"\b(?:[A-Z][A-Za-z-]{2,}|\d+)\b", sentence)[1:]
        if any(re.search(rf"\b{re.escape(anchor)}\b", source, re.I) for anchor in anchors):
            negative = " ".join(sentences[:i] + sentences[i + 1 :])
            if len(negative) > len(target) / 2:
                return negative, "omitted_fact"
    return None


def build_preferences(examples: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Balance informal echo and factual negatives with clear, already-authored preservation controls."""
    ranked = sorted(examples, key=lambda r: hashlib.sha256(r["id"].encode()).digest())
    preferences: list[dict[str, str]] = []
    used: set[str] = set()
    documents: Counter[str] = Counter()
    for register, kind, limit in (
        ("chat", "echo", 20),
        ("forum", "echo", 20),
        ("chat", "fact", 12),
        ("forum", "fact", 12),
        ("clear", "fact", 16),
    ):
        count = 0
        for row in ranked:
            if row["id"] in used or documents[row["link"]] >= 5:
                continue
            clear = register == "clear"
            if (clear and row["style"] not in {"plain", "formal", "notes"}) or (not clear and row["style"] != register):
                continue
            source = row["target"] if clear else row["neutral"]
            if kind == "echo":
                negative, reason = source.strip().rstrip(".!?") + ".", "light_echo"
            elif result := factual_negative(row["target"], source):
                negative, reason = result
            else:
                continue
            prompt = row["prompt"]
            if clear:
                before, marker, after = prompt.rpartition(f"<text>\n{row['neutral'].strip()}\n</text>")
                if not marker:
                    raise ValueError(f"Cannot locate input in {row['id']}")
                prompt = f"{before}<text>\n{source}\n</text>{after}"
            preferences.append(
                {
                    "id": row["id"],
                    "link": row["link"],
                    "register": register,
                    "reason": reason,
                    "prompt": prompt,
                    "chosen": row["target"],
                    "rejected": negative,
                }
            )
            used.add(row["id"])
            documents[row["link"]] += 1
            count += 1
            if count == limit:
                break
    return preferences
