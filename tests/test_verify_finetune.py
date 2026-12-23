import json
import struct

import httpx
import numpy as np
import pytest
from scripts.verify_finetune import SafetensorReader, bf16, check_window, reconstruct, upstream_revision


def test_reconstruct_scales_and_rounds_to_bf16_once() -> None:
    base, a, b = (np.array([[v]], dtype=np.float32) for v in (1.0, 2**-8 + 2**-17, 1.0))
    assert reconstruct(base, a, b, 1.0).item() == 1 + 2**-7
    assert bf16(base + bf16(b @ a)).item() == 1.0  # Rounding the delta first would lose this update.
    assert bf16(np.array([1 + 2**-8, 1 + 3 * 2**-8], dtype=np.float32)).tolist() == [1.0, 1 + 2**-6]
    a, b = np.ones((1, 1), dtype=np.float32), np.array([[0.25], [-0.5]], dtype=np.float32)
    assert reconstruct(np.zeros((2, 1), dtype=np.float32), a, b, 2.0).tolist() == [[0.5], [-1.0]]


def safetensors(header: object, data: bytes = b"") -> bytes:
    raw = json.dumps(header).encode()
    return struct.pack("<Q", len(raw)) + raw + data


def test_reader_decodes_bf16_and_f32() -> None:
    values = np.array([[1.5, -2.0], [0.0, 3.25]], dtype=np.float32)
    entries = {
        "b": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]},
        "f": {"dtype": "F32", "shape": [2, 2], "data_offsets": [8, 24]},
        "short": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 6]},
    }
    blob = safetensors(entries, (values.view(np.uint32) >> 16).astype("<u2").tobytes() + values.tobytes())
    reader = SafetensorReader(lambda start, stop: blob[start:stop])
    assert reader.tensor("b").tolist() == reader.tensor("f").tolist() == values.tolist()
    for bad in ("missing", "short"):
        with pytest.raises(ValueError, match="well-formed"):
            reader.tensor(bad)
    with pytest.raises(ValueError, match="Expected 8 bytes"):
        SafetensorReader(lambda start, stop: blob[start : stop - 1])


@pytest.mark.parametrize("blob", [struct.pack("<Q", 2**40), struct.pack("<Q", 5) + b"{oops", safetensors([1, 2])])
def test_reader_rejects_malformed_headers(blob: bytes) -> None:
    with pytest.raises(ValueError, match=r"header length|property name|JSON object"):
        SafetensorReader(lambda start, stop: blob[start:stop])


def test_window_requires_exact_partial_content() -> None:
    check_window(httpx.Response(206, headers={"Content-Range": "bytes 8-15/100"}), 8, 16)
    for status, content_range in (
        (200, "bytes 8-15/100"),
        (206, "bytes 0-15/100"),
        (206, "bytes 8-150/200"),
        (206, ""),
    ):
        with pytest.raises(ValueError, match=r"HTTP 206|Content-Range"):
            check_window(httpx.Response(status, headers={"Content-Range": content_range}), 8, 16)


def test_upstream_revision_from_done_or_unambiguous_log() -> None:
    model, sha = "google/gemma", "a" * 40
    assert upstream_revision({"model": model, "upstream_model": model, "upstream_revision": sha}, None) == sha
    log = f"GET https://huggingface.co/{model}/resolve/{sha}/model.safetensors\n"
    assert upstream_revision({"model": model}, log) == sha
    with pytest.raises(ValueError, match="2 revisions"):
        upstream_revision({"model": model}, log + log.replace(sha, "b" * 40))
