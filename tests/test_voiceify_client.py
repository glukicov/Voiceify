import contextlib
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import NamedTuple
from urllib.parse import parse_qs

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from google.auth import crypt, jwt
from scripts.voiceify_client import JOB_LIFETIME, rewrite

CLIENT = Path(__file__).resolve().parents[1] / "scripts/voiceify_client.py"


class Gateway(NamedTuple):
    url: str
    credentials: Path
    release: threading.Event
    received: list[str]
    audiences: list[str]


@pytest.fixture
def gateway(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Gateway]:
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048).private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
    )
    signer = crypt.RSASigner.from_string(key)
    release = threading.Event()
    received: list[str] = []
    audiences: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = self.rfile.read(int(self.headers["Content-Length"]))
            if self.path == "/token":
                assertion = parse_qs(body.decode())["assertion"][0]
                audiences.append(jwt.decode(assertion, verify=False)["target_audience"])
                response = {"id_token": jwt.encode(signer, {"exp": int(time.time()) + 600}).decode()}
            elif self.path == "/v1/rewrite":
                text = json.loads(body)["text"]
                received.append(text)
                if text == "http failure":
                    self.send_error(502)
                    return
                if text == "hold":
                    release.wait(12)
                response = {"text": text}
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.end_headers()
            with contextlib.suppress(BrokenPipeError, ConnectionResetError):
                self.wfile.write(json.dumps(response).encode())

        def log_message(self, format: str, *args: object) -> None:
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        url = f"http://127.0.0.1:{server.server_port}"
        creds = tmp_path / "service.json"
        creds.write_text(
            json.dumps(
                {"client_email": "test@example.invalid", "private_key": key.decode(), "token_uri": url + "/token"}
            )
        )
        monkeypatch.delenv("VOICEIFY_AUDIENCE", raising=False)
        monkeypatch.setenv("VOICEIFY_URL", url)
        monkeypatch.setenv("VOICEIFY_KEY_FILE", str(creds))
        monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            yield Gateway(url, creds, release, received, audiences)
        finally:
            release.set()
            server.shutdown()
            thread.join()


def cli(*args: str, stdin: str | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603
        [sys.executable, str(CLIENT), *args], input=stdin, capture_output=True, text=True, timeout=8, check=False
    )


def terminal(handle: str) -> subprocess.CompletedProcess[str]:
    end = time.monotonic() + 8
    while time.monotonic() < end:
        response = cli("result", handle)
        if json.loads(response.stdout)["status"] != "pending":
            return response
        time.sleep(0.02)
    pytest.fail("worker did not reach a terminal state")


def test_single_post_across_polls(gateway: Gateway, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    preview_audience = "https://canonical.example.invalid"
    monkeypatch.setenv("VOICEIFY_AUDIENCE", preview_audience)
    release, received = gateway.release, gateway.received
    started = cli("start", "-", stdin="hold")
    handle = started.stdout.strip()
    assert started.returncode == 0
    assert re.fullmatch(r"[0-9a-f]{32}", handle)
    job = tmp_path / "state/voiceify/jobs" / handle
    assert job.stat().st_mode & 0o077 == 0
    for _ in range(2):
        response = cli("result", handle)
        assert response.returncode == 0
        assert json.loads(response.stdout) == {"status": "pending"}
    release.set()
    for _ in range(2):
        response = terminal(handle)
        assert response.returncode == 0
        assert json.loads(response.stdout) == {"status": "done", "text": "hold"}
    assert received == ["hold"]
    assert gateway.audiences == [preview_audience]
    assert (job / "result.json").stat().st_mode & 0o077 == 0
    old = time.time() - JOB_LIFETIME - 1
    os.utime(job, (old, old))
    expired = cli("result", handle)
    assert expired.returncode == 1
    assert json.loads(expired.stdout)["error"] == "Unknown or expired job"
    assert not job.exists()


def test_errors_and_sync_compatibility(gateway: Gateway) -> None:
    url, creds, received = gateway.url, gateway.credentials, gateway.received
    assert cli("start").stdout == "start\n"
    assert rewrite("reference", url, str(creds)) == "reference"
    started = cli("start", "http failure")
    failed = terminal(started.stdout.strip())
    assert failed.returncode == 1
    assert json.loads(failed.stdout) == {"status": "error", "error": "HTTP 502"}
    invalid = cli("result", "../service.json")
    assert invalid.returncode == 1
    assert json.loads(invalid.stdout)["error"] == "Invalid job handle"
    assert received == ["start", "reference", "http failure"]
    assert gateway.audiences == [url] * 3
    with pytest.raises(TimeoutError):
        rewrite("hold", url, str(creds), timeout=0.03)


def test_worker_disappears(gateway: Gateway, tmp_path: Path) -> None:
    received = gateway.received
    started = cli("start", "-", stdin="hold")
    handle = started.stdout.strip()
    end = time.monotonic() + 8
    while not received and time.monotonic() < end:
        time.sleep(0.02)
    assert received == ["hold"]
    pid = int((tmp_path / "state/voiceify/jobs" / handle / "worker").read_text())
    os.kill(pid, signal.SIGKILL)
    failed = terminal(handle)
    assert failed.returncode == 1
    assert json.loads(failed.stdout)["error"] == "Worker exited without a result"
    assert received == ["hold"]
