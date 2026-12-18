# Recipient-side inbox ranking: the runtime seam (issue #6)

This is the first slice of issue #6: settle where a ranking policy may act, prove the envelope around
it with deterministic replay fixtures, and compare deterministic policies before any learned ranker
or runtime change exists. Everything here is a **test-lane model**: nothing in
`python/src/rwkv_clm_adapter/inbox/` touches `crates/swarm-core`, and no backend offset, checkpoint,
clone/fork or projection stream is affected.

## The four things that used to be one word

"Admitting a message" conflates four separate authorities. The pilot splits them, and only the third
is a policy's business:

| stage | owner | a ranking score may… |
|---|---|---|
| transport acceptance (bounded, deduped, coalesced, journaled) | `inbox.rs` | not act; a fixture may not invent work the transport rejected |
| protocol/state application (cancellation, correction, ack, deadlines, dependencies) | host | **never veto**: required traffic is admitted out of a reserved share before any ranking |
| model-content admission (which eligible pickup happens next) | **policy** | act, under budget, quotas, aging and max-wait |
| task execution | out of scope | not act |

That ordering is why a low score cannot suppress a cancellation, a correction or a required
acknowledgement: those never enter the ranked set at all (`Decision.policy == "host"`).

## Decision: the pilot only schedules eligible pickup

No separate model-projection stream is introduced. Merely reordering FIFO does **not** reduce total
ingestion, and the ticket is explicit that a projection stream would need event-to-projection
mapping, durable selected/deferred decisions, policy/model revision, backend offsets, checkpoint
recovery and clone/fork semantics settled *before* implementation. None of that is settled here, so
none of it is attempted; the simulator's `Trace` is exactly the durable selection/deferral record the
future stream would need to persist, which is why it records reason, score and cost per decision.

## Candidate descriptors: metadata and bounded preview cost only

A policy sees a `Message`: envelope identity, sender, task, kind (`required`/`supersedable`),
arrival, **host-admitted** deadline, bounded `payload_tokens` cost and `content_class`. It never sees
payload text (`test_a_policy_sees_no_payload_text`). Sender claims — `claimed_urgency`,
`claimed_deadline` — are untrusted hints with a capped contribution in the heuristic, and
`test_sender_claims_buy_nothing` proves a flood of fake urgency and claimed deadlines admits exactly
the same set as the honest baseline.

## Deterministic safeguards, as implemented

- per-cycle attention budget in preview tokens, with a **reserved share for required traffic**;
- per-sender and per-task admission quotas per cycle;
- a stated maximum wait: eligible work past it is **reported as expired**, never silently dropped;
- duplicates and superseded observations are coalesced, not counted twice (`m001`/`m002`);
- a selected-but-stale candidate is rejected with an advisory rather than admitted;
- every trace is deterministic (seeded fixtures, ties on arrival then id): two runs compare equal.

## The measured comparison

Same eligible messages, workloads and total budget; deterministic policies only. Twelve fixtures, of
which three discriminate and the rest are invariants.

`results_buried` — 8 task results arrive under a 30-message progress backlog, 24 tokens per cycle:

| policy | admitted | tokens | results admitted | results expired | starved senders |
|---|---|---|---|---|---|
| FIFO / priority+aging / deadline-aware | 28 | 144 | 4 | **4** | 6 |
| relevance heuristic | 28 | **144** | **8** | **0** | 4 |

The class-aware ranking buys all eight results where FIFO loses half of them, **at identical token
cost**. This is the only place in these fixtures where ordering changes what survives.

`deadline_pressure` — admitted deadlines inside chatter:

| policy | tokens | starved senders |
|---|---|---|
| FIFO / priority+aging | 144 | 7 |
| deadline-aware | 144 | **4** |
| relevance heuristic | 144 | **4** |

`many_tasks` — honest negative: with per-sender quotas and a max-wait rule already bounding wait,
**priority+aging is identical to FIFO** on every metric. Aging is not a knob here; the envelope is.

`control_burst`, `correction_race`, `cancellation_during_scoring` — invariants: required admitted on
its arrival cycle under every policy, never expired.

## What this is not

- Not a learned ranker, a new default, a promotion, or a claim that learning beats a scheduler.
- Not a statement about whole-task success, missed deadlines or cost per completed task: those need
  the real runtime and are the ticket's later slices. `more read messages` is explicitly not success.
- Not evidence about RWKV: the scorer boundary is not exercised here yet; the fixtures exist so that
  when a versioned candidate kind is added, the envelope is already pinned.
- 30 older-than-`main` figures: none. Every number above comes from `python/tests/test_inbox_ranking.py`
  in this revision.

## Slice 2, implemented: the scorer boundary and the versioned candidate kind

`inbox/scoring.py` adds the boundary a learned ranker would use, with **no model in it**:

- **versioned candidate kind** `inbox_recipient_attention/1` and an explicit template. Required
  traffic never reaches a scorer at all (`ScorerError: required_is_not_rankable`).
- **exact eligible-set identity**: sha256 over the sorted `(id, digest, generation)` triples. A score
  computed against one set can never be applied to another, and a different generation is a
  different set (`test_the_eligible_set_has_an_exact_identity`).
- **live recheck before use**: existence, generation, cancellation, expiry, supersession and
  remaining budget are checked at *selection* time, not scoring time.
- **rejections are named, never silent**: `unknown_id`, `duplicate_scored_ids`,
  `nonfinite_score`, `stale_generation`, `cancelled`, `expired`, `superseded`, `over_budget`.
- **deterministic fallback** on scorer timeout/unavailability: arrival then id, still rechecked,
  marked `fell_back` with its reason.
- `ScoredRanker` routes a policy through the boundary; `Trace.to_json`/`from_json` is the durable
  selection/deferral record, and restart before selection replays to the identical trace while a
  restart after selection readmits nobody.

Measured through the boundary on `results_buried`: 8/8 results kept, 0 expired — the same result the
in-process heuristic got, which is the point: the boundary is the contract, not the scorer.

## Grounding on real episode streams: the synthetic gain does not replicate

`inbox/traces.py` turns recorded episodes (`runs/teach/r2/episodes.jsonl`) into the same scenario
shape, so the comparison runs on message distributions the swarm actually produced. Honest
approximations, all stated: per-agent contiguous offsets mean arrival order here is
`(offset, agent)`; `decision` events are deliberation, not incoming content, and are skipped;
`payload_tokens` is a bounded preview estimate from text length; deadlines come from `request.timeout`.

Measured on **300 recorded episodes** (mean 19.9 rankable messages each):

| envelope | policy | expired | results expired | starved senders | admitted | tokens |
|---|---|---|---|---|---|
| the runtime's real envelope (24 tok/cycle) | FIFO / aging / deadline / heuristic | **0.00** | 0.00 | 0.00–0.02 | 19.9 | 97.4 |
| imposed scarcity (6 tok/cycle) | FIFO / aging / deadline | 0.90 | 0.00 | 0.37 | 19.0 | 80.3 |
| imposed scarcity (6 tok/cycle) | relevance heuristic | **0.95** | 0.00 | **0.45** | 19.0 | 79.8 |

Two findings, both negative for the earlier claim:

1. **Under the runtime's real envelope nothing is starved.** `inbox.rs` is queue-capacity bounded
   (256 required / 64 supersedable slots), not token-budgeted; a ~20-message episode cannot overload
   it. The 8/8-vs-4/8 gain above was therefore a property of a backlog **I invented**, not of a real
   workload.
2. **When scarcity is imposed anyway, class-awareness does not win on real traces**: it expires
   slightly *more* and starves slightly more senders. Real episodes are short, mostly `msg.progress`,
   and carry few early results to protect.

Consequence, stated plainly: recipient-side ranking has **no cost pressure to relieve** until a
token-budgeted model-projection stream exists. That confirms the slice-1 ordering — settle the
projection stream before building a ranker — and demotes the synthetic table to what it is: a
mechanism demonstration under invented scarcity, not evidence of benefit.

## Would a token-budgeted projection stream be scarce at all?

Measured with the real RWKV world tokenizer over the same 185 episodes (3 688 messages) and the
episodes' actual decision packets:

| measurement | value |
|---|---|
| message text cost | mean **25.8** tokens, p50 16, p90 64, p99 205, max 259 |
| busiest-cycle message demand | mean **132**, p50 88, p90 342, max **394** |
| a real decision packet | mean **274** tokens (the attention a decision already costs) |

Cycles whose message demand exceeds a projection budget:

| budget per cycle | ≈ messages/cycle | episodes over budget |
|---|---|---|
| 256 tokens | 10 | 26/185 (**14 %**) |
| 1 024 tokens | 40 | **0/185** |
| 4 096 tokens | 159 | **0/185** |

A stream would budget at least one decision packet (274 tokens), and at 1 024 tokens — under four
packets — **no** recorded cycle is scarce. So recipient-side ranking is not merely unmeasured here,
it has **no scarce resource to arbitrate** on workloads we actually have. It would pay in a regime
of hundreds of concurrent messages per cycle, which our episodes do not show. The honest next step
for this idea is therefore workload scale, not a ranker.

## Next slices, in dependency order

1. Recurrent-projection compatibility, only after the projection-stream questions above are settled.
2. A real learned scorer behind the same protocol, with the privileged all-content/oracle diagnostic
   control labelled as privileged.
3. Learning gate: permitted TRAIN episodes only, propensity/exposure recorded, censored outcomes
   acknowledged, frozen source-family/episode-disjoint cohorts and stop/go thresholds before fitting;
   #4's retention controls and NeuralStream #3's export/evaluation boundaries reused, not replaced.
