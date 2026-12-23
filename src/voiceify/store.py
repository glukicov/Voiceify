"""JSONL persistence shared by every stage, so each stage's output is a plain file you can ``jq``."""

from collections.abc import Iterable
from pathlib import Path

from pydantic import BaseModel


def read_jsonl[ModelT: BaseModel](path: Path, model: type[ModelT]) -> list[ModelT]:
    """Load every record in a JSONL file; a missing file is an empty store, not an error."""
    if not path.exists():
        return []
    return [model.model_validate_json(line) for line in path.read_text().splitlines() if line.strip()]


def append_jsonl(path: Path, records: Iterable[BaseModel]) -> None:
    """Append records to a JSONL file, creating it and its parent directory on first use."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        for record in records:
            handle.write(record.model_dump_json() + "\n")


def write_jsonl(path: Path, records: Iterable[BaseModel]) -> None:
    """Replace a JSONL file with ``records``, for stages whose output is derived and safe to rebuild."""
    path.unlink(missing_ok=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    append_jsonl(path, records)
    path.touch()
