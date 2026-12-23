"""Startup acceptance guard proving the served retrieval data matches a pinned release manifest."""

import hashlib
import hmac
import json
import re
from pathlib import Path

MANIFEST = "manifest.json"
INDEX_FILES = ("index/chunks.jsonl", "index/meta.json", "index/vectors.npy")
EDITOR_FILE = "datasets/train_examples.jsonl"
_SHA256 = re.compile(r"[0-9a-f]{64}")


def _require_file(root: Path, name: str) -> Path:
    """Resolve a fixed relative name under root, requiring an existing regular file."""
    path = root / name
    if not path.is_file():
        raise ValueError(f"{name} is missing or not a regular file; restore it from the pinned release")
    return path


def _file_sha256(root: Path, name: str) -> str:
    """Stream a fixed relative file through SHA-256 without exposing its absolute path in errors."""
    path = _require_file(root, name)
    try:
        with path.open("rb") as handle:
            return hashlib.file_digest(handle, "sha256").hexdigest()
    except OSError as error:
        raise ValueError(f"cannot read {name} ({type(error).__name__}); check permissions or restore it") from None


def _unique_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Reject duplicate JSON keys so the canonical hash covers every byte of meaning in the manifest."""
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate key")
    return obj


def verify_serving_data(root: Path, expected_manifest_hash: str, *, editor_enabled: bool) -> None:
    """Verify the manifest against a caller pin, then the index (and editor dataset) against the manifest.

    Only fixed relative names are read; paths listed in the manifest are never opened.

    Args:
        root: Directory containing ``manifest.json``, ``index/`` and ``datasets/``.
        expected_manifest_hash: Pinned lowercase hex SHA-256 of the canonical manifest JSON.
        editor_enabled: Whether the optional source editor runs, which also requires ``EDITOR_FILE``.

    Raises:
        ValueError: If the pin is malformed, a file is missing or unreadable, the manifest is not valid JSON,
            a recorded hash is missing or malformed, or any SHA-256 does not match.
    """
    if not isinstance(expected_manifest_hash, str) or _SHA256.fullmatch(expected_manifest_hash) is None:
        raise ValueError("pinned manifest hash must be a 64-character lowercase hex SHA-256")
    path = _require_file(root, MANIFEST)
    try:
        raw = path.read_bytes()
    except OSError as error:
        raise ValueError(f"cannot read {MANIFEST} ({type(error).__name__}); check permissions or restore it") from None
    try:
        manifest = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_keys)
    except ValueError:
        raise ValueError(f"{MANIFEST} is not valid UTF-8 JSON with unique keys; restore the approved one") from None
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    actual = hashlib.sha256(canonical).hexdigest()
    if not hmac.compare_digest(actual, expected_manifest_hash):
        raise ValueError(
            f"{MANIFEST} canonical SHA-256 {actual} does not match pin {expected_manifest_hash}; "
            "deploy the approved release or update the pin"
        )
    files = manifest.get("files") if isinstance(manifest, dict) else None
    if not isinstance(files, dict):
        raise ValueError(f"{MANIFEST} has no 'files' object of recorded SHA-256 hashes")
    for name in (*INDEX_FILES, EDITOR_FILE) if editor_enabled else INDEX_FILES:
        recorded = files.get(name)
        if not isinstance(recorded, str) or _SHA256.fullmatch(recorded) is None:
            raise ValueError(f"{MANIFEST} lacks a valid lowercase hex SHA-256 for {name}")
        if not hmac.compare_digest(_file_sha256(root, name), recorded):
            raise ValueError(f"{name} does not match its SHA-256 in {MANIFEST}; redeploy the pinned release files")
