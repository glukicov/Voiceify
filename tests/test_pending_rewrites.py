import asyncio

import pytest
from fastapi import HTTPException

from voiceify.serve import DisconnectCheck, PendingRewrites


async def connected() -> bool:
    return False


def test_overlapping_requests_share_only_the_exact_caller_and_text() -> None:
    async def run() -> None:
        pending = PendingRewrites[int](3)
        release = asyncio.Event()
        calls: list[int] = []

        async def work(_: DisconnectCheck) -> int:
            result = len(calls) + 1
            calls.append(result)
            await release.wait()
            return result

        async with asyncio.TaskGroup() as group:
            first, retry, other_caller, extra_space = [
                group.create_task(pending.run(key, connected, work))
                for key in (("one", "Text"), ("one", "Text"), ("two", "Text"), ("one", "Text "))
            ]
            await asyncio.sleep(0)
            release.set()
        assert [task.result() for task in (first, retry, other_caller, extra_space)] == [1, 1, 2, 3]
        assert await pending.run(("one", "Text"), connected, work) == 4

    asyncio.run(run())


def test_disconnecting_original_caller_keeps_an_attached_retry_and_its_editor_recovery_alive() -> None:
    async def run() -> None:
        pending = PendingRewrites[str](1)
        started = asyncio.Event()
        inspect_callers = asyncio.Event()

        async def disconnected() -> bool:
            return True

        async def work(all_disconnected: DisconnectCheck) -> str:
            started.set()
            await inspect_callers.wait()
            assert not await all_disconnected()
            return "checked rewrite"

        key = ("one", "Text")
        original = asyncio.create_task(pending.run(key, disconnected, work))
        await started.wait()
        retry = asyncio.create_task(pending.run(key, connected, work))
        await asyncio.sleep(0)
        original.cancel()
        with pytest.raises(asyncio.CancelledError):
            await original
        inspect_callers.set()
        assert await retry == "checked rewrite"

    asyncio.run(run())


@pytest.mark.parametrize("shutdown", [False, True])
def test_last_cancellation_and_shutdown_both_drain_pending_work(shutdown: bool) -> None:
    async def run() -> None:
        pending = PendingRewrites[bool](1)
        key = ("one", "Text")
        started = asyncio.Event()
        stopped = asyncio.Event()

        async def work(_: DisconnectCheck) -> bool:
            started.set()
            try:
                return await asyncio.Event().wait()
            finally:
                stopped.set()

        waiter = asyncio.create_task(pending.run(key, connected, work))
        await started.wait()
        with pytest.raises(HTTPException) as error:
            await pending.run(("two", "Other"), connected, work)
        assert error.value.status_code == 503
        if shutdown:
            await pending.close()
        else:
            waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
        assert stopped.is_set()
        assert await pending.run(key, connected, lambda _: asyncio.sleep(0, True))

    asyncio.run(run())


def test_failure_reaches_each_subscriber_and_next_request_starts_fresh() -> None:
    async def run() -> None:
        pending = PendingRewrites[int](1)
        release = asyncio.Event()
        attempts = 0

        async def work(_: DisconnectCheck) -> int:
            nonlocal attempts
            attempts += 1
            await release.wait()
            if attempts == 1:
                raise ValueError("writer unavailable")
            return attempts

        key = ("one", "Text")
        waiters = [asyncio.create_task(pending.run(key, connected, work)) for _ in range(2)]
        await asyncio.sleep(0)
        release.set()
        errors = await asyncio.gather(*waiters, return_exceptions=True)
        assert len(errors) == 2
        assert all(isinstance(error, ValueError) for error in errors)
        assert await pending.run(key, connected, work) == 2

    asyncio.run(run())
