import pytest

from voiceify.documents import Document
from voiceify.features import build_chunks, chunk_text, clean_text


class TestCleanText:
    def test_markup_is_removed_but_link_text_is_kept(self) -> None:
        raw = '<div align="center"><img src="x.png"></div>\n![badge](https://b.test/x.svg)\nSee [the docs](https://d.test).'
        assert clean_text(raw) == "See the docs."

    def test_code_fences_and_bare_urls_are_dropped(self) -> None:
        assert (
            clean_text("Run this:\n```bash\nuv run x\n```\nThen visit https://a.test/x now.")
            == "Run this:\n\nThen visit now."
        )

    def test_indented_code_blocks_are_dropped_but_wrapped_prose_is_not(self) -> None:
        raw = (
            "Enable it:\n\n    sudo systemctl start ssh &&\n    sudo systemctl status ssh\n\t\tproject: my-app"
            "\n\nA wrapped\n  sentence stays."
        )
        assert clean_text(raw) == "Enable it:\n\nA wrapped\nsentence stays."

    def test_the_voice_survives(self) -> None:
        raw = "Let's go 🚀 — it's a dry-run!\n\n#Radio   (HAM) 😅"
        assert clean_text(raw) == "Let's go 🚀 — it's a dry-run!\n\n#Radio (HAM) 😅"

    def test_boilerplate_lines_and_invisible_characters_are_removed(self) -> None:
        assert clean_text("Back\n\nBack\n\n# Title\u200b\n\nShare\nBody\u00a0text") == "# Title\n\nBody text"

    def test_blank_runs_collapse_to_one_paragraph_break(self) -> None:
        assert clean_text("a\n\n\n\n\nb") == "a\n\nb"

    def test_markup_only_input_becomes_empty(self) -> None:
        assert clean_text("<br>\n![x](y)\n```\ncode\n```") == ""


class TestChunkText:
    def test_empty_text_has_no_chunks(self) -> None:
        assert chunk_text("", 10, 50) == []

    def test_short_text_is_one_chunk_even_below_the_minimum(self) -> None:
        assert chunk_text("A tweet.", 300, 1200) == ["A tweet."]

    def test_paragraphs_are_packed_up_to_the_maximum(self) -> None:
        paragraphs = ["a" * 40, "b" * 40, "c" * 40]
        assert chunk_text("\n\n".join(paragraphs), 20, 90) == ["a" * 40 + "\n\n" + "b" * 40, "c" * 40]

    def test_oversized_paragraph_is_split_by_sentence_and_sentences_stay_space_joined(self) -> None:
        text = "First sentence here. Second sentence here. Third sentence here."
        assert chunk_text(text, 10, 45) == ["First sentence here. Second sentence here.", "Third sentence here."]

    def test_short_tail_is_merged_into_the_previous_chunk(self) -> None:
        assert chunk_text("a" * 80 + "\n\n" + "tail", 30, 90) == ["a" * 80 + "\n\n" + "tail"]

    def test_a_tail_that_began_mid_paragraph_is_merged_with_a_space(self) -> None:
        text = "First sentence here. Second sentence here. Hi."
        assert chunk_text(text, 10, 45) == ["First sentence here. Second sentence here. Hi."]

    @pytest.mark.parametrize("max_chars", [60, 120, 400])
    def test_no_text_is_lost_or_duplicated(self, max_chars: int) -> None:
        text = "\n\n".join(f"Paragraph {i} says something. It also says more." for i in range(12))
        rejoined = "\n\n".join(chunk_text(text, 30, max_chars))
        assert rejoined.replace("\n\n", " ").split() == text.replace("\n\n", " ").split()


class TestBuildChunks:
    @staticmethod
    def document(link: str, text: str) -> Document:
        return Document(source="web", link=link, title="T", text=text, author="Ada")

    def test_ids_are_stable_unique_and_indexed(self) -> None:
        documents = [
            self.document("https://a.test/1", "x" * 100 + "\n\n" + "y" * 100),
            self.document("https://a.test/2", "z" * 50),
        ]
        first = build_chunks(documents, 20, 120)
        again = build_chunks(documents, 20, 120)
        assert [c.id for c in first] == [c.id for c in again]
        assert len({c.id for c in first}) == len(first) == 3
        assert [(c.link, c.index) for c in first] == [
            ("https://a.test/1", 0),
            ("https://a.test/1", 1),
            ("https://a.test/2", 0),
        ]

    def test_documents_that_clean_to_nothing_yield_no_chunks(self) -> None:
        assert build_chunks([self.document("https://a.test/1", "<br>")], 20, 120) == []
