"""Check two query projections in a published Gemma checkpoint against its original weights and LoRA adapter.

Scope is deliberately limited to the two supported models: one upstream ``model.safetensors`` on Hugging Face, a
plain ``lora_alpha / r`` PEFT adapter, and the sharded release written by scripts/publish_weights.py. Two
language-model query projections are read whole and must equal ``bf16(base + float32(B @ A) * alpha / r)``.
"""

import json
import re
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import typer
from google.cloud import storage

from voiceify.config import Settings

LAYERS = (0, 7)
MAX_HEADER = 100_000_000
ROUNDING = "bf16(base + float32(B @ A) * lora_alpha / r), rounded once"


def bf16(values: np.ndarray) -> np.ndarray:
    """Round float32 values to the nearest bfloat16 (ties to even), kept as float32."""
    bits = np.asarray(values, dtype=np.float32).view(np.uint32)
    return (((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) << 16).view(np.float32)


def reconstruct(base: np.ndarray, lora_a: np.ndarray, lora_b: np.ndarray, scale: float) -> np.ndarray:
    """Merge LoRA in float32 and round to bfloat16 once, as the training merge does."""
    return bf16(base + (lora_b @ lora_a) * np.float32(scale))


class SafetensorReader:
    """Read whole 2-D BF16/F32 tensors through a ``read(start, stop)`` byte-range function."""

    def __init__(self, read: Callable[[int, int], bytes]) -> None:
        self._read = read
        length = int.from_bytes(self.read(0, 8), "little")
        if not 2 <= length <= MAX_HEADER:
            raise ValueError(f"Invalid safetensors header length {length}")
        header = json.loads(self.read(8, 8 + length))
        if not isinstance(header, dict):
            raise ValueError("Safetensors header is not a JSON object")
        self.header: dict[str, Any] = header
        self.data_start = 8 + length

    def read(self, start: int, stop: int) -> bytes:
        """Read exactly ``[start, stop)``, rejecting truncated or overlong responses."""
        data = self._read(start, stop)
        if len(data) != stop - start:
            raise ValueError(f"Expected {stop - start} bytes at offset {start}, got {len(data)}")
        return data

    def tensor(self, name: str) -> np.ndarray:
        """Return the named tensor as float32."""
        match self.header.get(name):
            case {
                "dtype": "BF16" | "F32" as dtype,
                "shape": [int() as rows, int() as cols],
                "data_offsets": [int() as begin, int() as end],
            } if rows > 0 and cols > 0 and begin >= 0 and end - begin == rows * cols * (2 if dtype == "BF16" else 4):
                data = self.read(self.data_start + begin, self.data_start + end)
                if dtype == "F32":
                    return np.frombuffer(data, dtype="<f4").reshape(rows, cols)
                return (np.frombuffer(data, dtype="<u2").astype(np.uint32) << 16).view(np.float32).reshape(rows, cols)
        raise ValueError(f"{name} is missing or not a well-formed 2-D BF16/F32 tensor")


def gcs_safetensors(blob: storage.Blob) -> SafetensorReader:
    """Open a private GCS object; CRC32C only covers whole objects, so range reads skip it."""
    return SafetensorReader(lambda start, stop: blob.download_as_bytes(start=start, end=stop - 1, checksum=None))


def check_window(response: httpx.Response, start: int, stop: int) -> None:
    """Accept only a 206 for exactly ``[start, stop)``, before any body is read."""
    if response.status_code != 206:
        raise ValueError(f"Expected HTTP 206 for bytes {start}-{stop - 1}, got {response.status_code}")
    content_range = response.headers.get("content-range", "")
    if not content_range.startswith(f"bytes {start}-{stop - 1}/"):
        raise ValueError(f"Content-Range {content_range!r} does not match bytes {start}-{stop - 1}")


def hf_read(client: httpx.Client, url: str, start: int, stop: int) -> bytes:
    """Stream one byte window from Hugging Face, never buffering more than its length."""
    headers = {"Range": f"bytes={start}-{stop - 1}", "Accept-Encoding": "identity"}
    # A unique query per window stops HF/CDN caches answering with another window or the whole file.
    with client.stream("GET", url, params={"voiceify-bytes": f"{start}-{stop}"}, headers=headers) as response:
        check_window(response, start, stop)
        body = bytearray()
        for chunk in response.iter_raw():
            body += chunk
            if len(body) > stop - start:
                raise ValueError(f"{url} sent more than {stop - start} bytes")
    return bytes(body)


def upstream_revision(done: dict[str, Any], train_log: str | None) -> str:
    """Return the exact base commit from DONE, or the single one train.log downloaded."""
    if "upstream_revision" in done:
        revision = done["upstream_revision"]
        if done.get("upstream_model") != done["model"] or not re.fullmatch(r"[0-9a-f]{40}", str(revision)):
            raise ValueError("DONE upstream_model/upstream_revision do not name an exact commit of its model")
        return revision
    revisions = set(re.findall(re.escape(done["model"]) + r"/resolve/([0-9a-f]{40})/", train_log or ""))
    if len(revisions) != 1:
        raise ValueError(f"train.log names {len(revisions)} revisions of {done['model']}, expected one")
    return revisions.pop()


def query_name(weight_map: dict[str, str], layer: int) -> str:
    """Find the language-model query projection of ``layer`` in the release shard map."""
    suffix = f".layers.{layer}.self_attn.q_proj.weight"
    names = [name for name in weight_map if "language_model" in name and name.endswith(suffix)]
    if len(names) != 1:
        raise ValueError(f"Expected one language-model tensor ending {suffix}, found {names}")
    return names[0]


def compare(
    name: str, base: np.ndarray, merged: np.ndarray, lora_a: np.ndarray, lora_b: np.ndarray, scale: float
) -> dict[str, Any]:
    """Count changed and exactly reconstructed weights of one tensor."""
    expected = reconstruct(base, lora_a, lora_b, scale)
    if merged.shape != expected.shape:
        raise ValueError(f"{name}: published shape {merged.shape} differs from base {base.shape}")
    return {
        "name": name,
        "shape": list(base.shape),
        "total": base.size,
        "changed": int(np.count_nonzero(merged != base)),
        "reconstructed": int(np.count_nonzero(merged == expected)),
    }


def main(release: Path, report: Path) -> None:
    """Verify RELEASE (from scripts/publish_weights.py) against base + LoRA and write a JSON result to REPORT."""
    published = json.loads(release.read_text())
    source = re.fullmatch(r"gs://([a-z0-9][a-z0-9._-]+)/(candidates/[a-z0-9_./-]+)", published["source"])
    if not source:
        raise ValueError(f"Release source {published['source']!r} is not a gs:// candidate run")
    run, prefix = source[2], published["prefix"]
    client = storage.Client(project=Settings().gcp_project_id)
    train, live = client.bucket(source[1]), client.bucket(published["bucket"])

    done = json.loads(train.blob(f"{run}/DONE").download_as_bytes())
    model = done["model"]
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", model):
        raise ValueError(f"DONE model {model!r} is not a Hugging Face model id")
    log = None if "upstream_revision" in done else train.blob(f"{run}/train.log").download_as_text()
    revision = upstream_revision(done, log)
    config = json.loads(train.blob(f"{run}/adapter/adapter_config.json").download_as_bytes())
    if config.get("use_rslora") or config.get("rank_pattern") or config.get("alpha_pattern"):
        raise ValueError("Only plain lora_alpha / r adapters are supported")
    rank, scale = config["r"], config["lora_alpha"] / config["r"]

    weight_map = json.loads(live.blob(f"{prefix}/model.safetensors.index.json").download_as_bytes())["weight_map"]
    names = [query_name(weight_map, layer) for layer in LAYERS]
    merged = {shard: gcs_safetensors(live.blob(f"{prefix}/{shard}")) for shard in {weight_map[n] for n in names}}
    adapter = gcs_safetensors(train.blob(f"{run}/adapter/adapter_model.safetensors"))
    url = f"https://huggingface.co/{model}/resolve/{revision}/model.safetensors"
    tensors = []
    # Hugging Face gets its own client: no credentials, no environment netrc/proxy auth, redirects followed.
    with httpx.Client(follow_redirects=True, trust_env=False, timeout=75) as hf:
        base = SafetensorReader(partial(hf_read, hf, url))
        for name in names:
            stem = "base_model.model." + name.removesuffix("weight")
            lora_a, lora_b = adapter.tensor(stem + "lora_A.weight"), adapter.tensor(stem + "lora_B.weight")
            if lora_a.shape[0] != rank:
                raise ValueError(f"{stem}lora_A has {lora_a.shape[0]} rows, adapter_config r={rank}")
            actual = merged[weight_map[name]].tensor(name)
            tensors.append(compare(name, base.tensor(name), actual, lora_a, lora_b, scale))

    passed = all(t["changed"] > 0 and t["reconstructed"] == t["total"] for t in tensors)
    result = {
        "passed": passed,
        "release": f"gs://{live.name}/{prefix}",
        "source": published["source"],
        "base_model": model,
        "base_revision": revision,
        "rank": rank,
        "scale": scale,
        "rounding": ROUNDING,
        **{key: sum(t[key] for t in tensors) for key in ("total", "reconstructed", "changed")},
        "tensors": tensors,
    }
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(result, indent=2) + "\n")
    for t in tensors:
        typer.echo(f"{t['name']}: {t['reconstructed']}/{t['total']} reconstructed, {t['changed']} changed")
    typer.echo(f"{'VERIFIED' if passed else 'NOT VERIFIED'}: {report}")
    if not passed:
        raise typer.Exit(1)


if __name__ == "__main__":
    typer.run(main)
