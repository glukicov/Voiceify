import asyncio
import base64
import hashlib
import json
import shutil
import subprocess
import time
from collections.abc import Iterator
from functools import partial
from typing import Any

import pytest
from fastapi.testclient import TestClient

from voiceify.config import Settings
from voiceify.features import Chunk
from voiceify.rag import FastEmbedder, VectorIndex
from voiceify.serve import (
    VOICE_EXCLUDED,
    IdentityVerifier,
    RateLimiter,
    UpstreamAuth,
    UpstreamReplyError,
    caller_label,
    completion_text,
    completion_texts,
    create_app,
    key_ids,
    voice_exemplars,
)

PASSAGES = [
    "Radio exam tip: draw the wavelength triangle before the clock starts. Future you will be grateful 😅",
    "I set up a GPU server at home. The fans sound like a jet engine, but the training runs are free(ish).",
    "Sourdough or not sourdough? The oven is the answer, and the oven is mostly boring thermostat.",
]


@pytest.fixture
def gateway_env(monkeypatch: pytest.MonkeyPatch, meta_env: None, embedder: FastEmbedder) -> Settings:
    """A gateway whose upstream is the real Meta API (OpenAI-compatible, like vLLM) and whose index is real."""
    chunks = [
        Chunk(id=str(i), link=f"https://example.org/{i}", source="web", index=0, text=text)
        for i, text in enumerate(PASSAGES)
    ]
    settings = Settings()
    VectorIndex.build(chunks, embedder, embedder.model_name).save(settings.index_dir)
    monkeypatch.setenv("APP_API_KEYS", "first-key, second-key")
    monkeypatch.setenv("APP_MODEL_URL", settings.meta_base_url)
    monkeypatch.setenv("APP_MODEL_NAME", settings.meta_model_id)
    monkeypatch.setenv("APP_MODEL_API_KEY", settings.meta_api_key.get_secret_value() if settings.meta_api_key else "")
    return Settings()


@pytest.fixture
def client(gateway_env: Settings, embedder: FastEmbedder) -> Iterator[TestClient]:
    with TestClient(create_app(gateway_env, embedder)) as test_client:
        yield test_client


def test_health_needs_no_key(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok"}


@pytest.mark.parametrize("headers", [{}, {"Authorization": "Bearer wrong"}, {"Authorization": "Basic Zmlyc3Qta2V5"}])
def test_rewrite_rejects_missing_or_wrong_keys(client: TestClient, headers: dict[str, str]) -> None:
    response = client.post("/v1/rewrite", json={"text": "hello"}, headers=headers)
    assert response.status_code == 401


def test_rewrite_rejects_oversized_text(client: TestClient, gateway_env: Settings) -> None:
    text = "a" * (gateway_env.max_input_chars + 1)
    response = client.post("/v1/rewrite", json={"text": text}, headers={"Authorization": "Bearer second-key"})
    assert response.status_code == 413


def test_docs_are_not_exposed(client: TestClient) -> None:
    assert client.get("/docs").status_code == 404
    assert client.get("/openapi.json").status_code == 404


def test_rewrite_calls_the_real_model_with_retrieved_exemplars(client: TestClient) -> None:
    response = client.post(
        "/v1/rewrite",
        json={"text": "The amateur radio examination allows candidates to use a calculator."},
        headers={"Authorization": "Bearer first-key"},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["exemplars"] == 2
    assert "radio" in body["text"].lower()


def test_upstream_failure_is_a_502(
    monkeypatch: pytest.MonkeyPatch, gateway_env: Settings, embedder: FastEmbedder
) -> None:
    monkeypatch.setenv("APP_MODEL_API_KEY", "not-a-real-key")
    with TestClient(create_app(Settings(), embedder)) as test_client:
        response = test_client.post(
            "/v1/rewrite", json={"text": "hello"}, headers={"Authorization": "Bearer first-key"}
        )
    assert response.status_code == 502


def completion(content: object = "  Rewritten.\n", finish_reason: object = "stop", model: str = "voiceify") -> object:
    """A chat completion shaped like vLLM's OpenAI-compatible reply, decoded from JSON."""
    return {"model": model, "choices": [{"message": {"content": content}, "finish_reason": finish_reason}]}


def test_completion_text_returns_the_stripped_rewrite() -> None:
    assert completion_text(completion(), "voiceify") == "Rewritten."


def test_completion_text_skips_the_model_check_for_a_static_key_upstream() -> None:
    assert completion_text(completion(model="Llama-4-Maverick-17B-128E-Instruct-FP8-2025"), None) == "Rewritten."


def test_completion_text_rejects_a_wrong_model_alias() -> None:
    with pytest.raises(UpstreamReplyError, match="unexpected model"):
        completion_text(completion(model="voiceify-base"), "voiceify")


@pytest.mark.parametrize("finish_reason", ["length", None])
def test_completion_text_rejects_truncated_replies(finish_reason: object) -> None:
    with pytest.raises(UpstreamReplyError):
        completion_text(completion(finish_reason=finish_reason), "voiceify")


@pytest.mark.parametrize("content", ["", " \n ", None])
def test_completion_text_rejects_empty_replies(content: object) -> None:
    with pytest.raises(UpstreamReplyError):
        completion_text(completion(content=content), "voiceify")


@pytest.mark.parametrize("reply", [{"choices": []}, {"error": {"message": "overloaded"}}, [], "ok"])
def test_completion_text_rejects_malformed_replies(reply: object) -> None:
    with pytest.raises(UpstreamReplyError, match="malformed"):
        completion_text(reply, "voiceify")


DRAFTS = ["Jo checked 24 samples on Tuesday.", "On Tuesday Jo checked 24 samples.", "I checked 24 samples on Tuesday."]


def drafts_reply(model: str = "voiceify") -> dict[str, Any]:
    """An ``n=3`` vLLM chat completion as decoded from JSON; one draft swapped Jo for I."""
    choices = [
        {"index": index, "message": {"content": f" {text}\n"}, "finish_reason": "stop"}
        for index, text in enumerate(DRAFTS)
    ]
    return {"model": model, "choices": choices}


def test_completion_texts_returns_every_draft_in_index_order() -> None:
    reply = drafts_reply()
    assert completion_texts(reply, "voiceify", 3) == DRAFTS
    reply["choices"].reverse()
    assert completion_texts(reply, "voiceify", 3) == DRAFTS


def test_completion_texts_requires_the_explicit_model_alias() -> None:
    with pytest.raises(UpstreamReplyError, match="unexpected model"):
        completion_texts(drafts_reply(model="voiceify-base"), "voiceify", 3)
    reply = drafts_reply()
    del reply["model"]
    with pytest.raises(UpstreamReplyError, match="unexpected model"):
        completion_texts(reply, "voiceify", 3)


@pytest.mark.parametrize("finish_reason", ["length", None])
def test_completion_texts_rejects_any_unfinished_draft(finish_reason: object) -> None:
    reply = drafts_reply()
    reply["choices"][1]["finish_reason"] = finish_reason
    with pytest.raises(UpstreamReplyError):
        completion_texts(reply, "voiceify", 3)


def test_completion_texts_rejects_any_empty_draft() -> None:
    reply = drafts_reply()
    reply["choices"][2]["message"]["content"] = " \n"
    with pytest.raises(UpstreamReplyError, match="empty"):
        completion_texts(reply, "voiceify", 3)


@pytest.mark.parametrize("count", [2, 4])
def test_completion_texts_requires_exactly_n_choices(count: int) -> None:
    with pytest.raises(UpstreamReplyError, match=f"expected {count} choices"):
        completion_texts(drafts_reply(), "voiceify", count)


@pytest.mark.parametrize("indices", [(0, 1, 1), (1, 2, 3), (0, 1, -1), (0, 1, True), (0, 1, "2"), (0, 1, None)])
def test_completion_texts_requires_unique_indices_from_zero(indices: tuple[object, ...]) -> None:
    reply = drafts_reply()
    for choice, index in zip(reply["choices"], indices, strict=True):
        choice["index"] = index
    with pytest.raises(UpstreamReplyError):
        completion_texts(reply, "voiceify", 3)


@pytest.mark.parametrize("reply", [{"choices": "Jo checked."}, {"error": {"message": "overloaded"}}, [], "ok"])
def test_completion_texts_rejects_malformed_replies(reply: object) -> None:
    with pytest.raises(UpstreamReplyError):
        completion_texts(reply, "voiceify", 3)


@pytest.mark.parametrize("drafts", [0, 4])
def test_serve_drafts_is_bounded(drafts: int) -> None:
    with pytest.raises(ValueError, match="serve_drafts"):
        Settings(serve_drafts=drafts)


@pytest.mark.parametrize(
    "extra", [{}, {"model_api_key": "static"}, {"source_editor_model": "gemini-3.8-flash", "model_api_key": "static"}]
)
def test_several_drafts_need_the_editor_and_a_private_model(extra: dict[str, str]) -> None:
    with pytest.raises(RuntimeError, match="APP_SERVE_DRAFTS"):
        create_app(
            Settings.model_validate(
                {"api_keys": "k", "model_url": "https://model.example.org/v1", "serve_drafts": 2, **extra}
            )
        )


def test_several_drafts_start_with_the_editor_and_a_private_model() -> None:
    settings = Settings(
        api_keys="k",
        model_url="https://model.example.org/v1",
        model_api_key=None,
        gcp_project_id="my-project",
        source_editor_model="gemini-3.8-flash",
        serve_drafts=3,
    )
    assert create_app(settings).title == "voiceify"


def test_the_editor_needs_a_project_to_bill() -> None:
    settings = Settings(api_keys="k", model_url="https://model.example.org/v1", source_editor_model="gemini-4-carbon")
    with pytest.raises(RuntimeError, match="APP_GCP_PROJECT_ID"):
        create_app(settings)


def test_gateway_refuses_to_start_without_keys_or_model() -> None:
    with pytest.raises(RuntimeError, match="APP_API_KEYS"):
        create_app(Settings())
    with pytest.raises(RuntimeError, match="APP_MODEL_URL"):
        create_app(Settings(api_keys="k"))


def test_static_callers_are_identified_by_their_full_key_digests() -> None:
    ids = key_ids(Settings(api_keys=" alpha , ,beta"))
    assert ids == {key: hashlib.sha256(key.encode()).hexdigest() for key in ("alpha", "beta")}


class Clock:
    """A settable clock: the limiter's windows are hours long, so tests move time instead of waiting."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_rate_limiter_enforces_the_minute_window() -> None:
    clock = Clock()
    limiter = RateLimiter(per_minute=2, per_day=100, clock=clock)
    assert limiter.check("k") is None
    assert limiter.check("k") is None
    assert limiter.check("k") == 61
    assert limiter.check("other") is None
    clock.now = 60
    assert limiter.check("k") is None


def test_rate_limiter_enforces_the_daily_cap() -> None:
    clock = Clock()
    limiter = RateLimiter(per_minute=10, per_day=3, clock=clock)
    for minute in range(3):
        clock.now = minute * 60
        assert limiter.check("k") is None
    clock.now = 3600
    assert limiter.check("k") == 86_400 - 3600 + 1
    clock.now = 86_400
    assert limiter.check("k") is None


def test_upstream_auth_uses_a_static_key_when_given() -> None:
    auth = UpstreamAuth("https://model.example.org/v1", "secret")
    assert asyncio.run(auth.header()) == {"Authorization": "Bearer secret"}


@pytest.fixture(scope="module")
def google_identity() -> tuple[str, str]:
    """A real Google-signed identity token for the gcloud account running the tests, and its email."""
    gcloud = shutil.which("gcloud")
    if gcloud is None:
        pytest.skip("gcloud is not installed; this test needs a real Google identity token")
    run = partial(subprocess.run, capture_output=True, text=True, check=True)
    email = run([gcloud, "config", "get", "account"]).stdout.strip()
    token = run([gcloud, "auth", "print-identity-token"]).stdout.strip()
    return token, email


@pytest.mark.skip(reason="Live Google Cloud tests are disabled")
def test_identity_verifier_accepts_only_allowed_google_identities(google_identity: tuple[str, str]) -> None:
    token, email = google_identity
    assert IdentityVerifier([email.upper()]).caller(token) == email.lower()
    assert IdentityVerifier(["someone-else@example.org"]).caller(token) is None
    assert IdentityVerifier([email]).caller("not.a.jwt") is None


@pytest.mark.skip(reason="Live Google Cloud tests are disabled")
def test_identity_verifier_caches_verified_tokens(google_identity: tuple[str, str]) -> None:
    token, email = google_identity
    verifier = IdentityVerifier([email])
    assert verifier.caller(token) == email.lower()
    verifier._allowed = frozenset()
    assert verifier.caller(token) == email.lower()


@pytest.mark.skip(reason="Live Google Cloud tests are disabled")
def test_iam_mode_gateway_rejects_strangers_and_serves_the_allowed_caller(
    monkeypatch: pytest.MonkeyPatch, gateway_env: Settings, embedder: FastEmbedder, google_identity: tuple[str, str]
) -> None:
    token, email = google_identity
    monkeypatch.setenv("APP_AUTH_MODE", "iam")
    monkeypatch.delenv("APP_API_KEYS")
    monkeypatch.setenv("APP_ALLOWED_CALLERS", json.dumps([email]))
    with TestClient(create_app(Settings(), embedder)) as test_client:
        assert test_client.post("/v1/rewrite", json={"text": "hi"}).status_code == 403
        bad = test_client.post("/v1/rewrite", json={"text": "hi"}, headers={"Authorization": "Bearer first-key"})
        assert bad.status_code == 403
        good = test_client.post(
            "/v1/rewrite",
            json={"text": "The exam lets candidates open the official documentation."},
            headers={"Authorization": f"Bearer {token}"},
        )
    assert good.status_code == 200, good.text
    assert good.json()["text"]


def test_iam_mode_refuses_to_start_without_an_allow_list(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_AUTH_MODE", "iam")
    monkeypatch.setenv("APP_MODEL_URL", "https://model.example.org/v1")
    with pytest.raises(RuntimeError, match="APP_ALLOWED_CALLERS"):
        create_app(Settings())


def strip_signature(token: str) -> str:
    """What Cloud Run forwards after verifying a token at its edge: the signature replaced by a marker."""
    header, payload, _ = token.split(".")
    return f"{header}.{payload}.SIGNATURE_REMOVED_BY_GOOGLE"


def with_claims(token: str, **claims: object) -> str:
    header, payload, _ = token.split(".")
    decoded = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
    encoded = base64.urlsafe_b64encode(json.dumps(decoded | claims).encode()).decode().rstrip("=")
    return f"{header}.{encoded}."


@pytest.mark.skip(reason="Live Google Cloud tests are disabled")
def test_stripped_cloud_run_token_is_checked_for_issuer_expiry_and_email(google_identity: tuple[str, str]) -> None:
    token, email = google_identity
    verifier = IdentityVerifier([email])
    assert verifier.caller(strip_signature(token)) == email.lower()
    assert verifier.caller(with_claims(token, email="attacker@example.org")) is None
    assert verifier.caller(with_claims(token, exp=1)) is None
    assert verifier.caller(with_claims(token, iss="https://evil.example.org")) is None
    assert verifier.caller("a.%%%.") is None
    assert verifier.caller(strip_signature(token).replace("SIGNATURE_REMOVED_BY_GOOGLE", "forged")) is None


def stripped_token(**claims: object) -> str:
    """A token as Cloud Run forwards it: real structure, signature already removed at the edge."""
    base = {
        "iss": "https://accounts.google.com",
        "exp": time.time() + 600,
        "email": "bot@example.org",
        "aud": "https://gateway.example.org",
    }
    payload = base64.urlsafe_b64encode(json.dumps(base | claims).encode()).decode().rstrip("=")
    return f"e30.{payload}.SIGNATURE_REMOVED_BY_GOOGLE"


def test_a_configured_audience_must_match() -> None:
    allowed = ["bot@example.org"]
    assert IdentityVerifier(allowed).caller(stripped_token(aud="https://other.example.org")) == "bot@example.org"
    verifier = IdentityVerifier(allowed, ["https://gateway.example.org"])
    assert verifier.caller(stripped_token()) == "bot@example.org"
    assert verifier.caller(stripped_token(aud="https://other.example.org")) is None


def test_rejections_never_log_an_email_or_token_contents(caplog: pytest.LogCaptureFixture) -> None:
    verifier = IdentityVerifier(["bot@example.org"])
    unparseable = base64.urlsafe_b64encode(b"stranger@example.org is not json").decode().rstrip("=")
    assert verifier.caller(stripped_token(email="stranger@example.org")) is None
    assert verifier.caller(f"{unparseable}.{unparseable}.c2ln") is None
    assert len(caplog.records) == 2
    assert "stranger" not in caplog.text
    assert unparseable not in caplog.text


def test_iam_callers_are_logged_by_position_not_email() -> None:
    settings = Settings(auth_mode="iam", allowed_callers=("bot@example.org", "Me@example.org"))
    assert caller_label(settings, "me@example.org") == "caller 2"
    assert caller_label(Settings(), "0123456789abcdef") == "01234567"


def test_voice_exemplars_skip_papers_and_transcripts_that_topical_retrieval_prefers(embedder: FastEmbedder) -> None:
    texts = {
        "https://example.org/thesis.pdf": "Remote work is evolving, and companies that embrace flexibility win talent.",
        "https://example.org/bread": PASSAGES[0],
        "https://example.org/shed": PASSAGES[1],
    }
    chunks = [Chunk(id=link, link=link, source="web", index=0, text=text) for link, text in texts.items()]
    index = VectorIndex.build(chunks, embedder, embedder.model_name)
    hype = "Remote work isn't going anywhere — it's evolving. The ones that embrace flexibility will win the talent war"
    ranked = index.search(embedder.embed_query(hype), len(index.chunks))
    assert any(marker in ranked[0][0].link for marker in VOICE_EXCLUDED)
    chosen = voice_exemplars(ranked, 2)
    assert len(chosen) == 2
    assert not any(marker in chunk.link for chunk, _ in chosen for marker in VOICE_EXCLUDED)
    assert [hit[0].id for hit in chosen] == [hit[0].id for hit in ranked if hit in chosen]
