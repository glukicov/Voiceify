import asyncio
import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

import httpx
import pytest

from voiceify.config import Settings
from voiceify.serve import UpstreamAuth, WriterWake, writer_health_url

PRIVATE_URL = "https://writer.abcd-uc.a.run.app/v1/"
EDITOR = "gemini-3.8-flash"
Connection = tuple[asyncio.StreamReader, asyncio.StreamWriter]


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({}, "https://writer.abcd-uc.a.run.app/health"),
        ({"serve_wake_writer": False}, None),
        ({"source_editor_model": None}, None),
        ({"model_api_key": "static"}, None),
        ({"model_url": "https://api.meta.ai/v1"}, None),
        ({"model_url": "https://writer.run.app.example.org/v1"}, None),
        ({"model_url": "http://writer.run.app/v1"}, None),
        ({"model_url": "https://user@writer.run.app/v1"}, None),
    ],
)
def test_writer_wake_requires_private_cloud_run_and_an_editor(
    overrides: dict[str, object], expected: str | None
) -> None:
    settings = Settings.model_validate(
        {"source_editor_model": EDITOR, "model_url": PRIVATE_URL, "serve_wake_writer": True, **overrides}
    )
    assert writer_health_url(settings) == expected


def test_writer_wake_is_off_by_default() -> None:
    assert writer_health_url(Settings(source_editor_model=EDITOR, model_url=PRIVATE_URL)) is None


@asynccontextmanager
async def loopback() -> AsyncGenerator[tuple[str, asyncio.Queue[Connection]]]:
    incoming: asyncio.Queue[Connection] = asyncio.Queue()
    connections: list[asyncio.StreamWriter] = []

    def accept(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        connections.append(writer)
        incoming.put_nowait((reader, writer))

    async with await asyncio.start_server(accept, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        try:
            yield f"http://127.0.0.1:{port}", incoming
        finally:
            for writer in connections:
                writer.close()
                await writer.wait_closed()


def test_slow_or_failed_probe_leaves_real_concurrent_http_work_unblocked(caplog: pytest.LogCaptureFixture) -> None:
    async def exercise() -> None:
        async with asyncio.timeout(5), loopback() as (url, incoming), httpx.AsyncClient() as client:
            wake = WriterWake(url + "/health", UpstreamAuth(url, "loopback-only"), timeout_seconds=4)
            wake.start(client)
            reader, writer = await incoming.get()
            headers = await reader.readuntil(b"\r\n\r\n")
            assert headers.startswith(b"GET /health HTTP/1.1\r\n")
            assert b"Authorization: Bearer loopback-only" in headers
            wake.start(client)
            async with asyncio.TaskGroup() as work:
                request = work.create_task(client.get(url + "/source"))
                normal_reader, normal_writer = await incoming.get()
                assert (await normal_reader.readuntil(b"\r\n\r\n")).startswith(b"GET /source HTTP/1.1\r\n")
                normal_writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\n\r\ndone")
                await normal_writer.drain()
            assert request.result().text == "done"
            writer.write(b"HTTP/1.1 503 Unavailable\r\nConnection: close\r\nContent-Length: 0\r\n\r\n")
            await writer.drain()
            assert await reader.read() == b""
            await wake.close()

    with caplog.at_level(logging.INFO, logger="voiceify.serve"):
        asyncio.run(exercise())
    assert "Writer wake returned HTTP 503" in caplog.text
    assert "loopback-only" not in caplog.text


def test_teardown_cancels_an_unanswered_probe_and_closes_connection() -> None:
    async def exercise() -> None:
        async with asyncio.timeout(5), loopback() as (url, incoming), httpx.AsyncClient() as client:
            wake = WriterWake(url + "/health", UpstreamAuth(url, "loopback-only"), timeout_seconds=4)
            wake.start(client)
            reader, _ = await incoming.get()
            await reader.readuntil(b"\r\n\r\n")
            await wake.close()
            assert await reader.read() == b""

    asyncio.run(exercise())


def test_probe_deadline_allows_a_subsequent_request_to_wake_the_writer() -> None:
    async def exercise() -> None:
        async with asyncio.timeout(5), loopback() as (url, incoming), httpx.AsyncClient() as client:
            wake = WriterWake(url + "/health", UpstreamAuth(url, "loopback-only"), timeout_seconds=0.3)
            wake.start(client)
            reader, _ = await incoming.get()
            await reader.readuntil(b"\r\n\r\n")
            assert await reader.read() == b""
            wake.start(client)
            reader, _ = await incoming.get()
            assert (await reader.readuntil(b"\r\n\r\n")).startswith(b"GET /health HTTP/1.1")
            await wake.close()

    asyncio.run(exercise())


def test_successful_probe_is_reused_for_next_request() -> None:
    async def exercise() -> None:
        async with asyncio.timeout(5), loopback() as (url, incoming), httpx.AsyncClient() as client:
            wake = WriterWake(url + "/health", UpstreamAuth(url, "loopback-only"), timeout_seconds=4)
            wake.start(client)
            reader, writer = await incoming.get()
            await reader.readuntil(b"\r\n\r\n")
            writer.write(b"HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: 0\r\n\r\n")
            await writer.drain()
            assert await reader.read() == b""
            wake.start(client)
            async with asyncio.TaskGroup() as work:
                request = work.create_task(client.get(url + "/next"))
                reader, writer = await incoming.get()
                assert (await reader.readuntil(b"\r\n\r\n")).startswith(b"GET /next HTTP/1.1\r\n")
                writer.write(b"HTTP/1.1 204 No Content\r\n\r\n")
                await writer.drain()
            assert request.result().status_code == 204
            await wake.close()

    asyncio.run(exercise())
