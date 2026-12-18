# Crash-recovery audit

Use the provided `SearchShard` capability to investigate the source excerpts in the public scenario. The root task asks for a concise audit of how a durable frame is written, what an inbox journal keeps after a checkpoint, when an event record is written relative to its effects, which execution guarantee recovery gives, and what each durability mode survives. Ground the result in evidence retrieved from the distinct shard holders; do not infer behavior beyond the returned source text.

Submit exactly one report with `PublishReport`, then write the same report to `/workspace/report.json`:

```json
{"task_id":"crash-recovery-audit","answer":"<the root task's actual answer>"}
```

The `answer` must be the root task's actual `RunSummary.tasks[0].answer`, copied verbatim; use JSON `null` only when that value is null. Do not paraphrase, add source claims, add correctness flags or counters, or substitute a hand-written answer. The report must have exactly the two shown keys.
