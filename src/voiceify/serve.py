"""Stage 8: the public API. A small CPU gateway in front of the private GPU model service.

The split is the security model. The GPU service only accepts Google-signed identity tokens, so Google's
front end rejects anonymous traffic before an instance (and its L4) is ever started; the only caller that
can mint such a token is this gateway's service account. The gateway is the only public surface: it checks
a bearer key, caps input size, rate-limits per key and per day, retrieves style exemplars, builds the same
prompt the model was trained on and forwards it. Anything a scanner sends costs a few CPU milliseconds.
"""

import asyncio
import base64
import binascii
import hashlib
import hmac
import json
import logging
import time
from collections import deque
from collections.abc import AsyncGenerator, Awaitable, Callable, Coroutine, Iterable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Annotated, Any
from urllib.parse import urlparse

import httpx
from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from voiceify import lineups
from voiceify.config import Occasion, Settings
from voiceify.emoji import EmojiChoice
from voiceify.features import Chunk
from voiceify.occasions import (
    investigation_candidate,
    numbered_passage,
    occasion_exemplars,
    personal_aside,
)
from voiceify.prompting import build_prompt
from voiceify.quotes import missing_quotations, quotations, quote_safe
from voiceify.rag import Embedder, FastEmbedder, VectorIndex
from voiceify.serving_data import verify_serving_data
from voiceify.source_editor import (
    EditorRecovery,
    EditPlan,
    NoFaithfulDraft,
    SourceEditor,
    SourceEditorError,
    writer_prompt,
)

log = logging.getLogger(__name__)

TOKEN_LIFETIME_SECONDS = 3000
STRIPPED_SIGNATURE = "SIGNATURE_REMOVED_BY_GOOGLE"
GOOGLE_ISSUERS = frozenset({"accounts.google.com", "https://accounts.google.com"})
DAY_SECONDS = 86_400
MINUTE_SECONDS = 60
MAX_PENDING_REWRITES = 16


class RewriteRequest(BaseModel):
    """Text to rewrite; the length cap is enforced again against settings in the handler."""

    text: str = Field(min_length=1, max_length=20_000)


class RewriteResponse(BaseModel):
    """The rewrite, plus which model wrote it and how many of the author's passages steered it."""

    text: str
    model: str
    exemplars: int


type DisconnectCheck = Callable[[], Awaitable[bool]]


@dataclass
class PendingRewrite[T]:
    """One writer pipeline and the HTTP requests still waiting for its result."""

    task: asyncio.Task[T]
    subscribers: dict[object, DisconnectCheck]


class PendingRewrites[T]:
    """Share work only while the same caller and exact input are still being processed."""

    def __init__(self, limit: int) -> None:
        self._limit = limit
        self._pending: dict[tuple[str, str], PendingRewrite[T]] = {}

    async def run(
        self,
        key: tuple[str, str],
        disconnected: DisconnectCheck,
        work: Callable[[DisconnectCheck], Coroutine[Any, Any, T]],
    ) -> T:
        """Start or join one operation, releasing it when the last subscriber leaves."""
        subscriber = object()
        pending = self._pending.get(key)
        if pending is None or pending.task.done():
            if pending is None and len(self._pending) >= self._limit:
                raise HTTPException(
                    status.HTTP_503_SERVICE_UNAVAILABLE, "rewrites busy; try again", {"Retry-After": "1"}
                )
            subscribers = {subscriber: disconnected}

            async def all_disconnected() -> bool:
                gone = {token for token, check in tuple(subscribers.items()) if await check()}
                return subscribers.keys() <= gone

            pending = PendingRewrite(asyncio.create_task(work(all_disconnected)), subscribers)
            self._pending[key] = pending
        else:
            pending.subscribers[subscriber] = disconnected
            log.info("Joined an in-flight rewrite")
        try:
            return await asyncio.shield(pending.task)
        finally:
            del pending.subscribers[subscriber]
            if not pending.subscribers:
                if self._pending.get(key) is pending:
                    del self._pending[key]
                if not pending.task.done():
                    pending.task.cancel()
                await asyncio.gather(pending.task, return_exceptions=True)

    async def close(self) -> None:
        """Drain remaining pipelines before the upstream HTTP client closes."""
        tasks = [pending.task for pending in self._pending.values()]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


@dataclass
class RateLimiter:
    """Sliding one-minute window and a rolling 24-hour cap, per key.

    In memory, which is only correct because the gateway runs with ``max-instances=1``. A restart resets
    the counts; the GPU service's own ``max-instances=1`` is the hard cost ceiling behind this.
    """

    per_minute: int
    per_day: int
    clock: Callable[[], float] = time.monotonic
    _hits: dict[str, deque[float]] = field(default_factory=dict)

    def check(self, key: str) -> int | None:
        """Record a hit and return ``None``, or return the seconds to wait if a limit is reached."""
        now = self.clock()
        hits = self._hits.setdefault(key, deque())
        while hits and now - hits[0] >= DAY_SECONDS:
            hits.popleft()
        if len(hits) >= self.per_day:
            return int(DAY_SECONDS - (now - hits[0])) + 1
        recent = [hit for hit in hits if now - hit < MINUTE_SECONDS]
        if len(recent) >= self.per_minute:
            return int(MINUTE_SECONDS - (now - recent[0])) + 1
        hits.append(now)
        return None


@dataclass
class Runtime:
    """What the lifespan loads once: the index, the embedder and the pooled upstream client."""

    index: VectorIndex | None = None
    embedder: Embedder | None = None
    client: httpx.AsyncClient | None = None
    editor: SourceEditor | None = None

    def ready(self) -> tuple[VectorIndex, Embedder, httpx.AsyncClient]:
        """Everything a request needs; fails loudly if called outside the app's lifespan."""
        if self.index is None or self.embedder is None or self.client is None:
            raise RuntimeError("the gateway has not finished starting")
        return self.index, self.embedder, self.client


class UpstreamAuth:
    """Bearer credentials for the model service: a static key, or a cached Google identity token."""

    def __init__(self, base_url: str, api_key: str | None) -> None:
        """Use ``api_key`` when given; otherwise mint ID tokens for the service's origin from the metadata server."""
        parsed = urlparse(base_url)
        self._audience = f"{parsed.scheme}://{parsed.netloc}"
        self._api_key = api_key
        self._token: str | None = None
        self._expires = 0.0

    async def header(self) -> dict[str, str]:
        """The ``Authorization`` header for one upstream call."""
        if self._api_key:
            return {"Authorization": f"Bearer {self._api_key}"}
        if self._token is None or time.monotonic() > self._expires:
            self._token = await asyncio.to_thread(self._fetch)
            self._expires = time.monotonic() + TOKEN_LIFETIME_SECONDS
        return {"Authorization": f"Bearer {self._token}"}

    def _fetch(self) -> str:
        from google.auth.transport.requests import Request as GoogleRequest
        from google.oauth2 import id_token

        return id_token.fetch_id_token(GoogleRequest(), self._audience)


def writer_health_url(settings: Settings) -> str | None:
    """Only wake a Cloud Run writer whose IAM-authenticated call follows a source-editor pass."""
    if not (settings.serve_wake_writer and settings.source_editor_model and settings.model_url):
        return None
    if settings.model_api_key is not None:
        return None
    url = httpx.URL(settings.model_url)
    if url.scheme != "https" or not url.host.endswith(".run.app") or url.userinfo or url.port is not None:
        return None
    return f"https://{url.host}/health"


class WriterWake:
    """Share one speculative health request across admitted rewrites within a gateway instance."""

    def __init__(self, url: str, auth: UpstreamAuth, timeout_seconds: float) -> None:
        self._timeout = timeout_seconds
        self._url = url
        self._auth = auth
        self._task: asyncio.Task[None] | None = None
        self._last_ready = -float("inf")

    def start(self, client: httpx.AsyncClient) -> None:
        """Start alongside the source plan, reusing an in-flight or recently successful probe."""
        if self._task is not None and not self._task.done():
            return
        if time.monotonic() - self._last_ready >= MINUTE_SECONDS:
            self._task = asyncio.create_task(self._probe(client))

    async def _probe(self, client: httpx.AsyncClient) -> None:
        try:
            async with asyncio.timeout(self._timeout):
                headers = await self._auth.header()
                async with client.stream("GET", self._url, headers=headers, follow_redirects=False) as response:
                    if response.is_success:
                        self._last_ready = time.monotonic()
                    else:
                        log.info("Writer wake returned HTTP %d", response.status_code)
        except Exception as error:
            log.info("Writer wake unavailable (%s)", type(error).__name__)

    async def close(self) -> None:
        """Release an unfinished probe before its lifespan-owned HTTP pool closes."""
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None


class IdentityVerifier:
    """Accept a Google-signed identity token only if it is valid and its email is on the allow-list.

    Cloud Run IAM already rejects unsigned traffic at Google's edge before an instance starts, and then
    forwards the token with its signature replaced by ``SIGNATURE_REMOVED_BY_GOOGLE``. Such a token is
    trusted for authenticity (Google checked it, which is why the service must stay
    ``--no-allow-unauthenticated``), and only its issuer, expiry and email are checked here. A token that
    still carries a real signature is fully verified. Verified tokens are cached until they expire, so
    Google's signing keys are not fetched per request. Anywhere other than behind Cloud Run IAM, a stripped
    token is a forgery anyone can write, so do not host IAM mode elsewhere.

    Rejections are logged without the email or the library's message, which can quote the token's contents.
    """

    def __init__(self, allowed: Iterable[str], audiences: Iterable[str] = ()) -> None:
        """``allowed`` holds the emails that may call the gateway; ``audiences``, if any, what tokens must be for."""
        self._allowed = frozenset(email.lower() for email in allowed)
        self._audiences = frozenset(audiences)
        self._cache: dict[str, tuple[str, float]] = {}

    def caller(self, token: str) -> str | None:
        """The caller's email, or ``None`` if the token is invalid, expired or not on the allow-list."""
        digest = hashlib.sha256(token.encode()).hexdigest()
        cached = self._cache.get(digest)
        if cached and cached[1] > time.time():
            return cached[0]
        signature = token.rsplit(".", 1)[1] if token.count(".") == 2 else ""
        signed = bool(signature) and signature != STRIPPED_SIGNATURE
        try:
            claims = self._verify(token) if signed else self._unsigned(token)
        except ValueError as error:
            log.warning(
                "Rejected token (%d segments, signed=%s): %s", token.count(".") + 1, signed, type(error).__name__
            )
            return None
        if self._audiences and claims.get("aud") not in self._audiences:
            log.warning("Rejected caller: token was issued for another audience")
            return None
        email = str(claims.get("email", "")).lower()
        if email not in self._allowed or not claims.get("email_verified", True):
            log.warning("Rejected caller: not on the allow-list")
            return None
        self._cache[digest] = (email, float(claims["exp"]))
        return email

    @staticmethod
    def _unsigned(token: str) -> Mapping[str, Any]:
        """Claims of a token whose signature Cloud Run removed after verifying it at the edge."""
        parts = token.split(".")
        if len(parts) < 2:
            raise ValueError("not a JWT")
        payload = parts[1] + "=" * (-len(parts[1]) % 4)
        try:
            claims = json.loads(base64.urlsafe_b64decode(payload))
        except (binascii.Error, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError("unreadable JWT payload") from error
        if claims.get("iss") not in GOOGLE_ISSUERS or float(claims.get("exp", 0)) <= time.time():
            raise ValueError("token is not a current Google identity token")
        return claims

    @staticmethod
    def _verify(token: str) -> Mapping[str, Any]:
        from google.auth.transport.requests import Request as GoogleRequest
        from google.oauth2 import id_token

        return id_token.verify_oauth2_token(token, GoogleRequest())


class UpstreamReplyError(ValueError):
    """The model service answered with a success status, but not with a complete rewrite."""


def choice_text(choice: object) -> str:
    """The stripped text of one complete, nonempty choice."""
    match choice:
        case {"message": {"content": str(content)}, "finish_reason": str(finish)}:
            text = content.strip()
        case _:
            raise UpstreamReplyError("malformed completion")
    if finish != "stop":
        raise UpstreamReplyError("truncated or unfinished completion")
    if not text:
        raise UpstreamReplyError("empty completion")
    return text


def require_model(reply: object, expected_model: str) -> None:
    """Only credit the private model's alias with a rewrite it actually produced."""
    if not (isinstance(reply, Mapping) and reply.get("model") == expected_model):
        raise UpstreamReplyError("completion came from an unexpected model")


def completion_text(reply: object, expected_model: str | None = None) -> str:
    """Return complete text and verify the private model's alias before crediting it with the rewrite."""
    match reply:
        case {"choices": [first, *_]}:
            text = choice_text(first)
        case _:
            raise UpstreamReplyError("malformed completion")
    if expected_model is not None:
        require_model(reply, expected_model)
    return text


def completion_texts(reply: object, expected_model: str, count: int) -> list[str]:
    """Return all ``count`` drafts of an ``n`` request in index order; each must be complete and indexed 0..n-1."""
    match reply:
        case {"choices": [*choices]}:
            pass
        case _:
            raise UpstreamReplyError("malformed completion")
    require_model(reply, expected_model)
    if len(choices) != count:
        raise UpstreamReplyError(f"expected {count} choices, got {len(choices)}")
    drafts: dict[int, str] = {}
    for choice in choices:
        index = choice.get("index") if isinstance(choice, Mapping) else None
        if type(index) is not int:
            raise UpstreamReplyError("malformed completion")
        drafts[index] = choice_text(choice)
    if sorted(drafts) != list(range(count)):
        raise UpstreamReplyError("choice indices are not unique and 0..n-1")
    return [drafts[index] for index in range(count)]


VOICE_EXCLUDED = (".pdf", "youtube.com/")


def voice_exemplars[T](hits: list[tuple[Chunk, T]], count: int) -> list[tuple[Chunk, T]]:
    """The closest passages that show how the author writes to people: no academic papers or speech transcripts.

    Retrieval ranks by topic, and vague or corporate input otherwise lands on a paper or thesis, whose formal
    register the writer then imitates.
    """
    return [hit for hit in hits if not any(marker in hit[0].link for marker in VOICE_EXCLUDED)][:count]


def caller_label(settings: Settings, key_id: str) -> str:
    """Name a caller in logs without personal data: a key's digest prefix, or a position on the allow-list."""
    if settings.auth_mode == "key":
        return key_id[:8]
    callers = [email.lower() for email in settings.allowed_callers]
    return f"caller {callers.index(key_id) + 1}"


def key_ids(settings: Settings) -> dict[str, str]:
    """Use a full digest for per-caller rate limits and sharing in-flight work."""
    raw = settings.api_keys.get_secret_value() if settings.api_keys else ""
    keys = [key.strip() for key in raw.split(",") if key.strip()]
    return {key: hashlib.sha256(key.encode()).hexdigest() for key in keys}


def planned_occasion(original: str, plan: EditPlan, *, lineup_enabled: bool, personal: bool) -> Occasion | None:
    """Prefer a grounded programme over a personal aside when the planner confirms the source is an announcement."""
    if plan.register_ == "reported":
        return None
    if lineup_enabled and lineups.speaker_labels(original, plan.speaker_groups):
        return "lineup"
    return "personal" if personal else None


def create_app(settings: Settings | None = None, embedder: Embedder | None = None) -> FastAPI:
    """Build the gateway; the index and embedder load once at startup, not per request.

    Logging goes to stdout at ``APP_LOG_LEVEL`` (Cloud Run ships it to Cloud Logging). Per request it
    records who called, how much text and how long the model took, never the text itself.
    """
    settings = settings or Settings()
    logging.basicConfig(level=settings.log_level, format="%(levelname)s %(name)s: %(message)s")
    keys = key_ids(settings)
    verifier = IdentityVerifier(settings.allowed_callers, settings.allowed_audiences)
    if settings.auth_mode == "key" and not keys:
        raise RuntimeError("APP_API_KEYS is empty; refusing to start an API that nobody can or everybody could call")
    if settings.auth_mode == "iam" and not settings.allowed_callers:
        raise RuntimeError("APP_ALLOWED_CALLERS is empty; refusing to start an API that nobody can call")
    if not settings.model_url:
        raise RuntimeError("APP_MODEL_URL is not set")
    completions_url = f"{settings.model_url.rstrip('/')}/chat/completions"
    limiter = RateLimiter(settings.rate_per_minute, settings.rate_per_day)
    upstream = asyncio.Semaphore(settings.upstream_concurrency)
    pending = PendingRewrites[tuple[RewriteResponse, dict[str, str]]](
        max(MAX_PENDING_REWRITES, settings.upstream_concurrency)
    )
    model_api_key = settings.model_api_key.get_secret_value() if settings.model_api_key else None
    auth = UpstreamAuth(settings.model_url, model_api_key)
    health_url = writer_health_url(settings)
    wake = WriterWake(health_url, auth, settings.upstream_timeout_seconds) if health_url else None
    expected_model = None if model_api_key else settings.model_name
    if settings.serve_drafts > 1 and (not settings.source_editor_model or model_api_key):
        raise RuntimeError(
            "APP_SERVE_DRAFTS > 1 needs APP_SOURCE_EDITOR_MODEL and a private model without a static key"
        )
    if settings.source_editor_model and not settings.gcp_project_id:
        raise RuntimeError("APP_SOURCE_EDITOR_MODEL needs APP_GCP_PROJECT_ID, the project billed for Vertex AI")
    lineup_enabled = settings.serve_voice_pass and "lineup" in settings.serve_occasions
    runtime = Runtime()

    async def write(prompt: str, client: httpx.AsyncClient, n: int, temperature: float) -> object:
        """One fine-tuned writer call; ``n`` is only sent when several drafts are wanted."""
        payload: dict[str, object] = {
            "model": settings.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
        }
        if n > 1:
            payload["n"] = n
        response = await client.post(completions_url, json=payload, headers=await auth.header())
        response.raise_for_status()
        return response.json()

    async def faithful_draft(
        original: str,
        exemplars: list[str],
        ranked: list[tuple[Chunk, float]],
        client: httpx.AsyncClient,
        recovery: EditorRecovery,
        *,
        emoji_choice: EmojiChoice | None,
        assess: bool,
        personal: bool,
    ) -> tuple[str, Occasion | None, list[str]]:
        """Pre-pass, one batched writer call and a post-pass, sharing one editor timeout recovery.

        The editor plans the source, the fine-tuned writer drafts ``serve_drafts`` versions at once, and the editor
        returns the draft that keeps the facts and sounds most like the author, or a minimal fix of the closest one.
        Reported news never reaches the post-pass with a draft that lost a direct quotation, and a fix that loses
        one is refused.
        """
        editor = runtime.editor
        if editor is None:
            raise RuntimeError("the source editor has not started")
        timeout = settings.upstream_timeout_seconds
        began = time.monotonic()
        if assess:
            log.info("Requested performed-investigation designation in source plan")
        plan = await editor.plan(
            original, client, timeout, assess_investigation=assess, assess_lineup=lineup_enabled, recovery=recovery
        )
        planned_at = time.monotonic()
        occasion = planned_occasion(original, plan, lineup_enabled=lineup_enabled, personal=personal)
        if occasion is None:
            exemplars, occasion = occasion_exemplars(
                original,
                reported=plan.register_ == "reported",
                enabled=settings.serve_occasions,
                references=settings.occasion_references,
                ranked=ranked,
                retrieved=exemplars,
                performed_investigation=plan.performed_investigation is True if assess else None,
            )
        if (
            occasion is None
            and settings.serve_voice_pass
            and "numbered" in settings.serve_occasions
            and plan.register_ != "reported"
            and numbered_passage(original)
        ):
            occasion = "numbered"
        source = plan.source(original)
        count = settings.serve_drafts
        reply = await write(writer_prompt(source, plan, exemplars), client, count, settings.serve_temperature)
        drafts = completion_texts(reply, settings.model_name, count)
        written_at = time.monotonic()
        voice = settings.serve_voice_pass
        if (
            not voice
            and plan.register_ == "everyday"
            and (same := [d for d in drafts if d.strip() == original.strip()])
        ):
            log.info("Writer preserved the clear original")
            return same[0], occasion, []
        quoted = quotations(original) if plan.register_ == "reported" else []
        kept = quote_safe(quoted, drafts)
        shown = [drafts[index] for index in kept]
        stages = f"plan {planned_at - began:.1f}s, writer {written_at - planned_at:.1f}s"
        verdict = await editor.select(
            original,
            plan,
            exemplars,
            shown,
            client,
            timeout,
            repair_allowed=True,
            voice=voice,
            occasion=occasion,
            emoji_choice=emoji_choice,
            recovery=recovery,
        )
        if isinstance(verdict, int):
            log.info(
                "Post-pass chose draft %d of %d (%s; %s, post-pass %.1fs)",
                kept[verdict],
                count,
                plan.register_,
                stages,
                time.monotonic() - written_at,
            )
            return drafts[kept[verdict]], occasion, quoted
        log.info(
            "Post-pass wrote the text (%s; %s, post-pass %.1fs)", plan.register_, stages, time.monotonic() - written_at
        )
        return verdict, occasion, quoted

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncGenerator[None]:
        if settings.serving_manifest_sha256:
            await asyncio.to_thread(
                verify_serving_data,
                settings.artifacts_dir,
                settings.serving_manifest_sha256,
                editor_enabled=bool(settings.source_editor_model),
            )
        runtime.index = VectorIndex.load(settings.index_dir)
        runtime.embedder = embedder or FastEmbedder(runtime.index.model_name)
        runtime.embedder.embed_query("warm up")
        if settings.source_editor_model:
            runtime.editor = await asyncio.to_thread(
                SourceEditor,
                settings.gcp_project_id,
                settings.source_editor_model,
                settings.datasets_dir,
                settings.source_editor_fallback_model,
                demonstration_ids=settings.source_editor_demonstrations,
                quoted_narration=settings.serve_quoted_narration,
                promotion_claims=settings.serve_promotion_claims,
                expressive_emoji=settings.serve_voice_pass and settings.serve_expressive_emoji,
            )
        async with httpx.AsyncClient(timeout=settings.upstream_timeout_seconds) as client:
            runtime.client = client
            try:
                yield
            finally:
                await pending.close()
                if wake is not None:
                    await wake.close()

    app = FastAPI(title="voiceify", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    bearer = HTTPBearer(auto_error=False)

    def caller(credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)]) -> str:
        presented = credentials.credentials if credentials else ""
        if settings.auth_mode == "iam":
            if not presented:
                log.warning("Rejected request with no bearer token")
            email = verifier.caller(presented) if presented else None
            if email is None:
                raise HTTPException(status.HTTP_403_FORBIDDEN, "caller is not allowed")
            return email
        for key, key_id in keys.items():
            if hmac.compare_digest(presented.encode(), key.encode()):
                return key_id
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "missing or invalid key", {"WWW-Authenticate": "Bearer"})

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    async def perform_rewrite(
        body: RewriteRequest, key_id: str, disconnected: DisconnectCheck
    ) -> tuple[RewriteResponse, dict[str, str]]:
        deadline = asyncio.get_running_loop().time() + settings.upstream_timeout_seconds
        log_caller = caller_label(settings, key_id)
        headers: dict[str, str] = {}
        index, embedder_, client = runtime.ready()
        query = await asyncio.to_thread(embedder_.embed_query, body.text)
        ranked = index.search(query, len(index.chunks))
        hits = voice_exemplars(ranked, settings.serve_exemplars)
        began = time.monotonic()
        try:
            async with upstream, asyncio.timeout(None) as timer:
                recovery = EditorRecovery(
                    deadline,
                    timer,
                    disconnected,
                    primary_timeout_seconds=settings.source_editor_primary_timeout_seconds,
                )
                if wake is not None:
                    wake.start(client)
                exemplars = [chunk.text for chunk, _ in hits]
                emoji_choice = EmojiChoice() if settings.serve_voice_pass and settings.serve_expressive_emoji else None
                quoted: list[str] = []
                if settings.serve_drafts == 1:
                    source = body.text
                    if runtime.editor:
                        source = await runtime.editor.prepare(
                            source, client, settings.upstream_timeout_seconds, recovery=recovery
                        )
                    reply = await write(build_prompt(source, exemplars), client, 1, settings.serve_temperature)
                    text = completion_text(reply, expected_model)
                else:
                    personal = (
                        settings.serve_voice_pass
                        and "personal" in settings.serve_occasions
                        and personal_aside(body.text)
                    )
                    assess = (
                        settings.serve_technical_router == "planner"
                        and "technical" in settings.serve_occasions
                        and bool(exemplars)
                        and not personal
                        and investigation_candidate(body.text)
                    )
                    text, occasion, quoted = await faithful_draft(
                        body.text,
                        exemplars,
                        ranked,
                        client,
                        recovery,
                        emoji_choice=emoji_choice,
                        assess=assess,
                        personal=personal,
                    )
                    if assess:
                        headers["X-Voiceify-Investigation-Plan"] = "used"
                    if occasion:
                        headers["X-Voiceify-Occasion"] = occasion
                        log.info("Applied occasion voice treatment (%s)", occasion)
                if emoji_choice is not None:
                    text = emoji_choice.finish(body.text, text)
                if missing_quotations(quoted, text):
                    raise NoFaithfulDraft("the post-pass fix lost a direct quotation")
        except (httpx.HTTPError, SourceEditorError, json.JSONDecodeError, UpstreamReplyError, TimeoutError) as error:
            log.warning("Upstream failed for key %s: %s", log_caller, error)
            raise HTTPException(status.HTTP_502_BAD_GATEWAY, "the model service failed; try again") from error
        log.info(
            "Rewrote %d chars into %d for %s in %.1fs", len(body.text), len(text), log_caller, time.monotonic() - began
        )
        return RewriteResponse(text=text, model=settings.model_name, exemplars=len(hits)), headers

    @app.post("/v1/rewrite")
    async def rewrite(
        body: RewriteRequest, request: Request, response: Response, key_id: Annotated[str, Depends(caller)]
    ) -> RewriteResponse:
        if len(body.text) > settings.max_input_chars:
            raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, f"text is over {settings.max_input_chars} chars")
        wait = limiter.check(key_id)
        if wait is not None:
            raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, "rate limit", {"Retry-After": str(wait)})
        result, headers = await pending.run(
            (key_id, body.text),
            request.is_disconnected,
            lambda disconnected: perform_rewrite(body, key_id, disconnected),
        )
        response.headers.update(headers)
        return result

    return app
