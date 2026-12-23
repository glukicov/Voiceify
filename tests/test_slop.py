import os
import time
from functools import partial
from pathlib import Path

import httpx
import pytest
from google.auth.transport.requests import Request
from google.oauth2 import service_account
from scripts.compare_voice import Case

from voiceify.documents import Document
from voiceify.slop import slop
from voiceify.store import read_jsonl

ROOT = Path(__file__).resolve().parents[1]
CASES = read_jsonl(ROOT / "data/eval/ai_slop.jsonl", Case)
TELLS = [case for case in CASES if case.source_register != "control"]


@pytest.mark.parametrize("case", TELLS, ids=lambda case: case.id)
def test_every_slop_input_carries_at_least_one_tell(case: Case) -> None:
    assert slop(case.input).total >= 2


def test_plain_prose_and_quoted_speech_carry_no_tells() -> None:
    control = next(case for case in CASES if case.source_register == "control")
    assert slop(control.input).total == 0
    quoted = 'Birch called it a "betrayal \N{EM DASH} not just a deal, it\'s a disaster" and left.'
    assert slop(quoted).total == 0


def test_each_family_of_tells_is_counted() -> None:
    report = slop(
        "In today's world this isn't just a tool \N{EM DASH} it's a game-changer. Moreover, we leverage it. "
        "Less noise. More signal. Happier engineers."
    )
    assert report.dashes == 1
    assert report.contrasts == 1
    assert report.triplets == 1
    assert report.buzzwords == {"game-changer": 1, "leverage": 1}
    assert set(report.openers) == {"in today's", "moreover"}


def test_human_passages_are_mostly_free_of_tells(sample_documents: list[Document]) -> None:
    assert sum(slop(document.text).total for document in sample_documents) / len(sample_documents) < 1


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.id)
@pytest.mark.skip(reason="Live Google Cloud tests are disabled")
def test_live_gateway_removes_ai_tells_without_hardcoded_rules(case: Case) -> None:
    """Release gate: set VOICEIFY_GATEWAY_URL (and VOICEIFY_GATEWAY_AUDIENCE for a tagged preview) to run it."""
    url = os.environ.get("VOICEIFY_GATEWAY_URL")
    key_file = Path("~/.config/voiceify/caller-sa.json").expanduser()
    if not url or not key_file.is_file():
        pytest.skip("set VOICEIFY_GATEWAY_URL and create the caller key file to run the live slop gate")
    audience = os.environ.get("VOICEIFY_GATEWAY_AUDIENCE", url.rstrip("/"))
    credentials = service_account.IDTokenCredentials.from_service_account_file(key_file, target_audience=audience)
    credentials.refresh(Request())
    request = partial(
        httpx.post,
        f"{url.rstrip('/')}/v1/rewrite",
        json={"text": case.input},
        headers={"Authorization": f"Bearer {credentials.token}"},
        timeout=900,
    )
    response = request()
    while response.status_code == httpx.codes.TOO_MANY_REQUESTS:
        time.sleep(int(response.headers.get("Retry-After", "10")))
        response = request()
    response.raise_for_status()
    output = response.json()["text"]
    report = slop(output)
    assert output.strip() != case.input.strip()
    assert report.dashes == 0, output
    assert report.contrasts == 0, output
    assert report.total <= 1, (report, output)
