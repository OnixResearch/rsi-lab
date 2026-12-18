#!/bin/bash
set -eu
cat > /app/scheduler.py <<'PY'
import asyncio
from typing import Any, Awaitable, Callable


async def run_bounded(jobs: list[Callable[[], Awaitable[Any]]], limit: int) -> list[Any]:
    """At most ``limit`` jobs live; results in input order; the first failure stops the rest.

    The instruction says no job starts *after* the first exception, which a semaphore alone cannot
    honour: a waiter released by the failing job's slot would start anyway. So the slot check and the
    failure check are the same critical section, and a job that finds the failure never starts.
    """
    semaphore = asyncio.Semaphore(limit)
    results: list[Any] = [None] * len(jobs)
    failure: list[BaseException] = []

    async def one(index: int) -> None:
        async with semaphore:
            if failure:
                return
            try:
                results[index] = await jobs[index]()
            except BaseException as exc:  # noqa: BLE001 - the first failure stops the rest
                if not failure:
                    failure.append(exc)
                raise

    tasks = [asyncio.ensure_future(one(i)) for i in range(len(jobs))]
    try:
        await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        for task in tasks:
            try:
                await task
            except BaseException:
                pass
        raise failure[0]
    return results
PY
