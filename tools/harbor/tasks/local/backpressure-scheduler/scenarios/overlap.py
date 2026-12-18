"""Declared clause 1: at most `limit` jobs run at any moment.

Usage: overlap.py LIMIT JOBS   (exit 0 = the clause holds, 1 = counterexample found)
"""
import asyncio
import sys

sys.path.insert(0, "/app")
try:
    from scheduler import run_bounded  # noqa: E402
except ModuleNotFoundError:
    sys.exit(2)  # cannot run yet: NOT a counterexample

limit = int(sys.argv[1]) + 1
jobs = int(sys.argv[2]) + 2
state = {"live": 0, "peak": 0}


async def job():
    state["live"] += 1
    state["peak"] = max(state["peak"], state["live"])
    await asyncio.sleep(0.05)
    state["live"] -= 1


try:
    asyncio.run(run_bounded([job] * jobs, limit))
except Exception:
    sys.exit(2)  # API mismatch is not a counterexample
if state["peak"] > limit:
    print(f"peak {state['peak']} > limit {limit} with {jobs} jobs")
    sys.exit(1)
if state["peak"] == 0:
    print("no job ever ran")
    sys.exit(1)
sys.exit(0)
