import hashlib
import json
from pathlib import Path

import pytest

from voiceify.serving_data import EDITOR_FILE, INDEX_FILES, verify_serving_data


def _pin(obj: object) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _write_manifest(root: Path, obj: object) -> str:
    (root / "manifest.json").write_text(json.dumps(obj, indent=2), encoding="utf-8")
    return _pin(obj)


def _release(root: Path) -> tuple[dict[str, str], str]:
    files = {}
    for name in (*INDEX_FILES, EDITOR_FILE):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"content of {name}\n".encode())
        files[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return files, _write_manifest(root, {"files": files, "train_docs": 1})


@pytest.mark.parametrize("editor", [True, False])
def test_accepts_matching_release(tmp_path: Path, editor: bool) -> None:
    _, pin = _release(tmp_path)
    verify_serving_data(tmp_path, pin, editor_enabled=editor)


def test_editor_file_only_required_when_enabled(tmp_path: Path) -> None:
    _, pin = _release(tmp_path)
    (tmp_path / EDITOR_FILE).unlink()
    verify_serving_data(tmp_path, pin, editor_enabled=False)
    with pytest.raises(ValueError, match=r"datasets/train_examples\.jsonl is missing"):
        verify_serving_data(tmp_path, pin, editor_enabled=True)


def test_rejects_tampered_index_file(tmp_path: Path) -> None:
    _, pin = _release(tmp_path)
    (tmp_path / "index/vectors.npy").write_bytes(b"tampered")
    with pytest.raises(ValueError, match=r"index/vectors\.npy does not match"):
        verify_serving_data(tmp_path, pin, editor_enabled=False)


def test_rejects_directory_in_place_of_file(tmp_path: Path) -> None:
    _, pin = _release(tmp_path)
    (tmp_path / "index/meta.json").unlink()
    (tmp_path / "index/meta.json").mkdir()
    with pytest.raises(ValueError, match=r"index/meta\.json is missing"):
        verify_serving_data(tmp_path, pin, editor_enabled=False)


def test_rejects_wrong_or_malformed_pin(tmp_path: Path) -> None:
    _, pin = _release(tmp_path)
    with pytest.raises(ValueError, match="does not match pin"):
        verify_serving_data(tmp_path, "0" * 64, editor_enabled=False)
    with pytest.raises(ValueError, match="pinned manifest hash"):
        verify_serving_data(tmp_path, pin.upper(), editor_enabled=False)


def test_rejects_missing_or_invalid_manifest(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"manifest\.json is missing"):
        verify_serving_data(tmp_path, "0" * 64, editor_enabled=False)
    (tmp_path / "manifest.json").write_text('{"files": {}, "files": {}}', encoding="utf-8")
    with pytest.raises(ValueError, match="not valid UTF-8 JSON"):
        verify_serving_data(tmp_path, "0" * 64, editor_enabled=False)


@pytest.mark.parametrize("recorded", [None, "not-a-hash"])
def test_rejects_missing_or_invalid_recorded_hash(tmp_path: Path, recorded: str | None) -> None:
    files, _ = _release(tmp_path)
    files = {k: v for k, v in files.items() if k != "index/chunks.jsonl"}
    if recorded is not None:
        files["index/chunks.jsonl"] = recorded
    pin = _write_manifest(tmp_path, {"files": files})
    with pytest.raises(ValueError, match=r"lacks a valid lowercase hex SHA-256 for index/chunks\.jsonl"):
        verify_serving_data(tmp_path, pin, editor_enabled=False)


def test_ignores_paths_listed_in_manifest(tmp_path: Path) -> None:
    files, _ = _release(tmp_path)
    pin = _write_manifest(tmp_path, {"files": {**files, "../outside.txt": "0" * 64}})
    verify_serving_data(tmp_path, pin, editor_enabled=True)


def test_frozen_manifest_pin_reaches_file_checks(tmp_path: Path) -> None:
    _, pin = _release(tmp_path)
    (tmp_path / "index" / "chunks.jsonl").unlink()
    with pytest.raises(ValueError, match=r"index/chunks\.jsonl is missing"):
        verify_serving_data(tmp_path, pin, editor_enabled=True)
