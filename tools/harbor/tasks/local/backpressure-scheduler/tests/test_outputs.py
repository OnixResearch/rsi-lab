"""Verifier for tools/harbor/tasks/local/backpressure-scheduler.

Authored in this repo, so the failing behaviour is ours to name: the counterexample family
(`rwkv_clm_harbor.counterexamples`) can declare scenarios from this file's own cases, which the
benchmark's hidden tests could never be.
"""
from __future__ import annotations

import asyncio
import importlib.util
import os

import pytest

MODULE = os.environ.get("SCHEDULER_PATH", "/app/scheduler.py")


def _load():
    spec = importlib.util.spec_from_file_location("scheduler", MODULE)
    assert spec and spec.loader, f"{MODULE} is missing"
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_module_and_function_exist() -> None:
    module = _load()
    assert callable(getattr(module, "run_bounded", None))


def test_concurrency_is_bounded() -> None:
    module = _load()
    state = {"live": 0, "peak": 0}

    async def job():
        state["live"] += 1
        state["peak"] = max(state["peak"], state["live"])
        await asyncio.sleep(0.02)
        state["live"] -= 1
        return 1

    asyncio.run(module.run_bounded([job] * 6, 2))
    assert state["peak"] <= 2, f"peak concurrency {state['peak']} exceeds limit 2"


def test_results_are_in_input_order() -> None:
    module = _load()

    def make(i: int):
        async def job():
            await asyncio.sleep(0.01 * (4 - i))
            return i
        return job

    got = asyncio.run(module.run_bounded([make(i) for i in range(4)], 2))
    assert got == [0, 1, 2, 3], got


def test_first_exception_propagates_and_stops_the_rest() -> None:
    module = _load()
    started: list[int] = []

    def make(i: int):
        async def job():
            started.append(i)
            if i == 2:
                raise ValueError("boom")
            await asyncio.sleep(0.01)
            return i
        return job

    with pytest.raises(ValueError):
        asyncio.run(module.run_bounded([make(i) for i in range(6)], 2))
    assert 4 not in started and 5 not in started, started


def test_cancellation_releases_slots() -> None:
    module = _load()
    state = {"cleaned": False}

    async def job():
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            state["cleaned"] = True
            raise

    async def main() -> None:
        task = asyncio.ensure_future(module.run_bounded([job, job], 2))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(main())
    assert state["cleaned"], "cancelled jobs did not clean up"
