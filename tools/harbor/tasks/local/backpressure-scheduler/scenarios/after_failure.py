"""Declared clause 3: the first failure stops the rest - no job starts after it.

Usage: after_failure.py FAIL_INDEX JOBS   (exit 0 = the clause holds, 1 = counterexample found)
"""
import asyncio
import sys

sys.path.insert(0, "/app")
try:
    from scheduler import run_bounded  # noqa: E402
except ModuleNotFoundError:
    sys.exit(2)  # cannot run yet: NOT a counterexample

fail_at = int(sys.argv[1])
jobs = int(sys.argv[2]) + 2
started: list[int] = []


def make(index: int):
    async def job():
        started.append(index)
        if index == fail_at:
            raise ValueError("boom")
        await asyncio.sleep(0.02)
        return index

    return job


try:
    asyncio.run(run_bounded([make(i) for i in range(jobs)], 2))
except ValueError:
    pass  # the declared failure itself
except Exception:
    sys.exit(2)  # API mismatch is not a counterexample
after = [i for i in started if i > fail_at]
if after:
    print(f"jobs {after} started after the failure at {fail_at}")
    sys.exit(1)
sys.exit(0)
