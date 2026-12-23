from pathlib import Path

import openai
import pytest

from voiceify.config import Settings
from voiceify.features import Chunk
from voiceify.llm import MetaChat
from voiceify.pairs import MIN_PAIR_CHARS, STYLES, Pair, assign_split, generate_pairs, is_usable
from voiceify.store import read_jsonl, write_jsonl

STORE = Path("artifacts/pairs.jsonl")
ORIGINAL = (
    "Honestly, the amateur radio exam was more fun than I expected 😅 Twenty-six questions, one biro, and a village "
    "hall that felt like a fridge. My trick: learn the band plan first, and never argue with a wavelength formula!"
)


def chunk(index: int, text: str = ORIGINAL, link: str | None = None) -> Chunk:
    return Chunk(id=f"c{index}", link=link or f"https://a.test/{index}", source="web", index=index, text=text)


class TestIsUsable:
    @pytest.mark.parametrize("neutral", ["", "   ", "Here is the rewritten text: x", "Sure! x", ORIGINAL.upper()])
    def test_unusable_replies(self, neutral: str) -> None:
        assert not is_usable(neutral, ORIGINAL)

    @pytest.mark.parametrize("neutral", ["x", "x" * 1000])
    def test_length_must_stay_close_to_the_original(self, neutral: str) -> None:
        assert not is_usable(neutral, ORIGINAL)

    def test_a_plain_rewrite_passes(self) -> None:
        assert is_usable(
            "The candidate found the examination enjoyable and instructive, learning more than expected.", ORIGINAL
        )


class TestAssignSplit:
    def test_is_deterministic_and_respects_the_extremes(self) -> None:
        assert assign_split("https://a.test/1", 0.5) == assign_split("https://a.test/1", 0.5)
        assert {assign_split(f"https://a.test/{i}", 0.0) for i in range(50)} == {"train"}
        assert {assign_split(f"https://a.test/{i}", 1.0) for i in range(50)} == {"test"}

    def test_fraction_is_roughly_honoured(self) -> None:
        splits = [assign_split(f"https://a.test/{i}", 0.2) for i in range(1000)]
        assert 150 < splits.count("test") < 250


class TestGeneratePairs:
    def test_real_run_resumes_and_a_rerun_pays_for_nothing(self, meta_chat: MetaChat) -> None:
        seen: list[Pair] = []
        first = generate_pairs([chunk(0)], meta_chat, STORE, test_fraction=0.0, styles={"plain": STYLES["plain"]})
        assert (first.generated, first.skipped, first.failed) == (1, 0, 0)

        second = generate_pairs([chunk(0)], meta_chat, STORE, test_fraction=0.0, on_pair=seen.append)
        assert (second.generated + second.rejected, second.skipped, second.failed) == (len(STYLES) - 1, 1, 0)
        assert len(seen) == second.generated

        pairs = read_jsonl(STORE, Pair)
        assert all(p.original == ORIGINAL and p.split == "train" and p.chunk_id == "c0" for p in pairs)
        assert all(is_usable(p.neutral, ORIGINAL) for p in pairs)
        assert all("😅" not in p.neutral for p in pairs)

        third = generate_pairs([chunk(0)], meta_chat, STORE, test_fraction=0.0)
        assert (third.generated, third.skipped) == (0, len(pairs))

    def test_pairs_with_a_changed_chunk_are_dropped_and_redone(self, meta_chat: MetaChat) -> None:
        stale = Pair(chunk_id="c0", link="https://a.test/0", split="train", style="plain", neutral="x", original="old")
        write_jsonl(STORE, [stale])
        report = generate_pairs([chunk(0)], meta_chat, STORE, test_fraction=0.0, styles={"plain": STYLES["plain"]})
        assert (report.generated, report.skipped) == (1, 0)
        assert [p.original for p in read_jsonl(STORE, Pair)] == [ORIGINAL]

    def test_short_chunks_are_not_worth_a_call(self) -> None:
        unreachable = MetaChat("unused", "http://127.0.0.1:9/v1", "m")
        report = generate_pairs([chunk(0, "x" * (MIN_PAIR_CHARS - 1))], unreachable, STORE, test_fraction=0.0)
        unreachable.close()
        assert (report.generated, report.failed) == (0, 0)

    def test_an_unreachable_api_is_counted_as_failures_and_nothing_is_stored(self) -> None:
        unreachable = MetaChat("unused", "http://127.0.0.1:9/v1", "m")
        report = generate_pairs([chunk(0)], unreachable, STORE, test_fraction=0.0, workers=1)
        unreachable.close()
        assert (report.generated, report.failed) == (0, len(STYLES))
        assert read_jsonl(STORE, Pair) == []

    def test_a_bad_key_aborts_the_run(self, meta_env: None) -> None:

        settings = Settings()
        bad = MetaChat("not-a-real-key", settings.meta_base_url, settings.meta_model_id)
        with pytest.raises(openai.AuthenticationError):
            generate_pairs([chunk(i) for i in range(3)], bad, STORE, test_fraction=0.0)
        bad.close()
