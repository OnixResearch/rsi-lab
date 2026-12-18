# Bounded backpressure scheduler

Write a Python module at `/app/scheduler.py` exposing

```python
async def run_bounded(jobs: list[Callable[[], Awaitable[Any]]], limit: int) -> list[Any]
```

where each callable is an async job. Requirements, all of them checked:

- **At most `limit` jobs run at any moment.** A job starts only when a slot is free, and the slot is
  released when the job finishes, raises, or is cancelled.
- **Results come back in input order**, not completion order.
- **The first exception propagates**, and no new job is started after it: the call raises the job's
  own exception, not a wrapper.
- **Cancellation releases the slots that were held** (`asyncio.CancelledError` from inside a job or a
  cancel of the whole call does not leave a slot held or a job orphaned).

Only the system python is needed.
