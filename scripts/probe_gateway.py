"""Capture held-out rewrites through the caller service account for a blind comparison."""

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Annotated

import httpx
import typer
from google.auth.transport.requests import Request
from google.oauth2 import service_account

from voiceify.registers import Probe
from voiceify.serve import RewriteResponse
from voiceify.store import read_jsonl


def capture(
    url: str,
    model: str,
    output: Path,
    cases: Path = Path("data/eval/register_transfer.jsonl"),
    key_file: Path = Path("~/.config/voiceify/caller-sa.json"),
    audience: str | None = None,
    concurrency: Annotated[int, typer.Option(min=1, max=4)] = 1,
) -> None:
    """Send the cases to a release and record which model answered each one and how long it took.

    For a tagged preview, pass its URL as the destination and the canonical service URL as the audience.
    An incomplete run raises and leaves the requested report path available for a retry.
    """
    if output.exists():
        raise ValueError(f"Choose a fresh output path: {output}")
    batch = read_jsonl(cases, Probe)
    if not batch or len({row.id for row in batch}) != len(batch):
        raise ValueError("Expected at least one probe and distinct case IDs")
    origin = httpx.URL(url)
    if origin.scheme != "https" or not origin.host.endswith(".run.app") or origin.path != "/":
        raise ValueError("Expected the HTTPS origin of a Cloud Run gateway")
    credentials = service_account.IDTokenCredentials.from_service_account_file(
        key_file.expanduser(), target_audience=audience or url.rstrip("/")
    )
    credentials.refresh(Request())
    headers = {"Authorization": f"Bearer {credentials.token}"}
    with httpx.Client(timeout=900, base_url=url, headers=headers) as client:

        def request(case: Probe) -> str:
            started = time.monotonic()
            response = client.post("/v1/rewrite", json={"text": case.input})
            while response.status_code == httpx.codes.TOO_MANY_REQUESTS:
                time.sleep(int(response.headers.get("Retry-After", "10")))
                response = client.post("/v1/rewrite", json={"text": case.input})
            response.raise_for_status()
            parsed = RewriteResponse.model_validate(response.json())
            if parsed.model != model or not parsed.text.strip() or parsed.exemplars < 1:
                raise ValueError(f"Invalid response from {case.id} using model {parsed.model}")
            result = GatewayProbe(
                **parsed.model_dump(),
                id=case.id,
                seconds=round(time.monotonic() - started, 3),
                status=response.status_code,
            )
            return result.model_dump_json()

        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            results = list(pool.map(request, batch))
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("x") as handle:
        handle.write("\n".join(results) + "\n")
    typer.echo(f"Captured {len(results)} rewrites in {output}")


class GatewayProbe(RewriteResponse):
    """A gateway response associated with a stable evaluation case and client-side latency."""

    id: str
    seconds: float
    status: int


if __name__ == "__main__":
    typer.run(capture)
