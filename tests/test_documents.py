from pathlib import Path

import pytest
from pydantic import ValidationError

from voiceify.documents import Document, append_documents, read_documents


def make(link: str = "https://a.test/1", text: str = "hello") -> Document:
    return Document(source="web", link=link, text=text, author="Ada")


def test_missing_store_is_empty() -> None:
    assert read_documents(Path("nope/documents.jsonl")) == []


def test_append_creates_parents_and_round_trips() -> None:
    path = Path("deep/er/documents.jsonl")
    first, second = make("https://a.test/1"), make("https://a.test/2", "two")
    append_documents(path, [first])
    append_documents(path, [second])
    assert read_documents(path) == [first, second]


def test_blank_lines_are_ignored() -> None:
    path = Path("documents.jsonl")
    path.write_text(make().model_dump_json() + "\n\n   \n")
    assert len(read_documents(path)) == 1


def test_empty_text_is_rejected() -> None:
    with pytest.raises(ValidationError):
        make(text="")
