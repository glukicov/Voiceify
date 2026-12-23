# /// script
# requires-python = ">=3.12"
# dependencies = ["google-auth>=2.40", "requests>=2.32"]
# ///
"""Minimal Voiceify client for a bot: rewrite text in the author's voice through the IAM-protected gateway.

Usage: ``uv run voiceify_client.py "Some neutral text."`` (uv installs the dependencies listed above).

On POSIX, ``start -`` reads stdin and returns a handle. ``result HANDLE`` prints JSON
with status pending, done (and text), or error. Use the same machine and user for both.
Subsequent commands prune jobs older than one hour.

Needs ``VOICEIFY_URL`` (the gateway URL) and ``VOICEIFY_KEY_FILE`` (the voiceify-caller service-account key).
For a tagged preview, set ``VOICEIFY_AUDIENCE`` to the canonical service URL. By default the key is
exchanged for a Google identity token for the gateway's URL, valid for an hour; Google's edge
checks that token before any server starts, so nobody without the key file can even wake the service.
"""

import json
import os
import re
import secrets
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from google.auth.transport.requests import Request
from google.oauth2 import service_account


def rewrite(text: str, url: str, key_file: str, timeout: float = 900, *, audience: str | None = None) -> str:
    """Return ``text`` rewritten in the author's voice; the first call after a quiet spell waits for a cold start."""
    credentials = service_account.IDTokenCredentials.from_service_account_file(
        key_file, target_audience=audience or url
    )
    credentials.refresh(Request())
    request = urllib.request.Request(  # noqa: S310
        f"{url.rstrip('/')}/v1/rewrite",
        data=json.dumps({"text": text}).encode(),
        headers={"Authorization": f"Bearer {credentials.token}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
        return json.load(response)["text"]


JOB_LIFETIME = 3600
HANDLE = re.compile(r"[0-9a-f]{32}")


def jobs_dir() -> Path:
    """Keep resumable results private and prune them when the client is used."""
    state = Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local/state"))
    if not state.is_absolute():
        state = Path.home() / ".local/state"
    app = state / "voiceify"
    jobs = app / "jobs"
    for directory in (app, jobs):
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        info = directory.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise PermissionError("Voiceify job storage must be a private, user-owned directory")
    cutoff = time.time() - JOB_LIFETIME
    for entry in jobs.iterdir():
        if HANDLE.fullmatch(entry.name):
            try:
                info = entry.lstat()
                if stat.S_ISDIR(info.st_mode) and info.st_mtime < cutoff:
                    shutil.rmtree(entry)
            except FileNotFoundError:
                pass
    return jobs


def start(text: str) -> str:
    """Hand one request and its lock to a detached worker before returning the handle."""
    import fcntl

    handle = secrets.token_hex(16)
    job = jobs_dir() / handle
    job.mkdir(mode=0o700)
    try:
        with (job / "worker").open("x+") as lease, tempfile.TemporaryFile() as source:
            source.write(text.encode())
            source.seek(0)
            fcntl.flock(lease, fcntl.LOCK_EX)
            worker = subprocess.Popen(  # noqa: S603
                [sys.executable, str(Path(__file__).resolve()), "_worker", handle, str(lease.fileno())],
                stdin=source,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                pass_fds=(lease.fileno(),),
                start_new_session=True,
            )
            lease.write(str(worker.pid))
    except OSError:
        shutil.rmtree(job)
        raise
    return handle


def configured_rewrite(text: str) -> str:
    """Use the same gateway and token audience for foreground and detached requests."""
    return rewrite(
        text, os.environ["VOICEIFY_URL"], os.environ["VOICEIFY_KEY_FILE"], audience=os.getenv("VOICEIFY_AUDIENCE")
    )


def worker_result() -> dict[str, str]:
    """Describe a failed request without persisting its contents or credential details."""
    try:
        text = configured_rewrite(sys.stdin.buffer.read().decode())
    except urllib.error.HTTPError as error:
        return {"status": "error", "error": f"HTTP {error.code}"}
    except Exception as error:
        return {"status": "error", "error": type(error).__name__}
    return {"status": "done", "text": text}


def result(handle: str) -> dict[str, str]:
    """Observe the worker's kernel-managed lock and its atomically published result."""
    import fcntl

    if not HANDLE.fullmatch(handle):
        return {"status": "error", "error": "Invalid job handle"}
    job = jobs_dir() / handle
    try:
        with (job / "worker").open("rb") as lease:
            try:
                fcntl.flock(lease, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return {"status": "pending"}
            try:
                return json.loads((job / "result.json").read_text())
            except FileNotFoundError:
                return {"status": "error", "error": "Worker exited without a result"}
    except FileNotFoundError:
        return {"status": "error", "error": "Unknown or expired job"}


def main(args: list[str]) -> int:
    """Keep the synchronous single-argument interface and add resumable commands."""
    if len(args) == 1:
        sys.stdout.write(configured_rewrite(args[0]) + "\n")
    elif len(args) == 2 and args[0] == "start":
        sys.stdout.write(start(sys.stdin.read() if args[1] == "-" else args[1]) + "\n")
    elif len(args) == 2 and args[0] == "result":
        outcome = result(args[1])
        sys.stdout.write(json.dumps(outcome, ensure_ascii=False) + "\n")
        return int(outcome["status"] == "error")
    elif len(args) == 3 and args[0] == "_worker" and HANDLE.fullmatch(args[1]):
        job = jobs_dir() / args[1]
        with os.fdopen(int(args[2]), "r+") as lease:
            held = os.fstat(lease.fileno())
            expected = (job / "worker").stat()
            if (expected.st_dev, expected.st_ino) != (held.st_dev, held.st_ino):
                return 1
            os.umask(0o077)
            value = worker_result()
            temp = job / "result.tmp"
            temp.write_text(json.dumps(value), encoding="utf-8")
            temp.replace(job / "result.json")
    else:
        sys.stderr.write("Usage: voiceify_client.py TEXT | start TEXT | start - | result HANDLE\n")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
