# Runtime trace format (JSONL)

`swarm demo local --events-jsonl FILE` and the `trace_jsonl` key of a node config export
every runtime event as one JSON object per line; `swarm eval --traces-dir DIR` writes one
such file per (episode, condition, node) as
`DIR/<episode>-<hash>/<condition>/<node>-trace.jsonl` (condition label made filename-safe:
characters other than `[A-Za-z0-9_-]` become `_`; node `local` for the local transport,
`n1`/`n2` for loopback), next to `scenario.json` = the scenario variant that run used
(single-agent / flat / no-coordinator transform applied; `name` = the suite episode's
name), and lists the files in the result record's `traces`. The trace is for inspection, simulator
parity and dataset extraction; it is **not** the wire protocol (that is postcard over irpc)
and **not** the durable event log (binary, `agents/<id>/events.log`). Source of truth:
`crates/swarm-core/src/events.rs` (`RuntimeEvent`).

Every line has `t_ms` (milliseconds since the node started) and `event` (the tag below),
plus the fields of that event. Ids are plain strings (`AgentId`, `TaskId`); message ids
are shortened hex. Lines are written in emission order per node; with several nodes there
is one file per node and clocks are not synchronized.

## Records for training / simulator parity

### `ingest` — exactly what the backend ingested

```json
{"t_ms":12,"event":"ingest","agent":"a1","epoch":0,"offset":7,"kind":"msg.delegate",
 "text":"from a0 task t1/9910a9a8: For task t1, find the orbit fact ...","replay":false}
```

| field | meaning |
|---|---|
| `agent`, `epoch`, `offset` | recurrent-state key and event offset; offsets per agent are contiguous from 0 within an epoch |
| `kind`, `text` | `IngestEvent` exactly as passed to `InferenceBackend::ingest` (text already truncated to the backend's `max_event_bytes`) |
| `latent` | present only when the event carried a latent (issue #16): `{revision, rows, sha256}` of the vectors ingested right after this event's text; the vector bytes are never traced |
| `replay` | `true` when re-ingested while recovering from the event log after a restart (same offsets and text as the original) |

Emitted when the agent flushes its pending events to the node's cross-agent ingest batcher,
in offset order. Kinds: `task.assigned`, `msg.<body>` (`msg.finding`, `msg.delegate`, …),
`task.updated`, `decision`, `delivery`, `tool.done`, `tool.aborted`, `evidence`, `doc.updated`,
`task.cancel`, `request.timeout`, `request.lost` (a request accepted by the peer's node but
never acknowledged), `request.status` (a runtime status probe of a silent request), `correction.lost` (a
correction that was not acknowledged and is sent again), `request.stalled` (a request the transport
could not hand over to its unreachable peer within an ack round trip), `latent.composed` (the sender
composed a latent for the decision committed next, `task <task>: <k> vectors`; only with
`--latent-k`). Requests render attached payload items as
` [payload <fact>: "<exact text>" <reference label>]`; replies with unresolved placeholders
end in ` (unresolved placeholders: <keys>)`; a search that could not resolve its query is
`tool.done` with `... unresolved placeholders <keys>`.

### `decision` — one scoring call and its fate

```json
{"t_ms":40,"event":"decision","agent":"a0","task":"t1","backend":"deterministic-test",
 "actor":"worker","snapshot":{"epoch":0,"offset":5},
 "packet":{"question":"...","facts":[{"key":"task.origin","value":"root"}, ...],
           "evidence":[{"reference":"3fa2..@s1/orbit[18..57]","text":"The orbit altitude ..."}]},
 "candidates":[{"kind":"wait","description":"...","args":{}}, ...],
 "scores":[{"index":0,"score":0.50,"softmax_over_candidates":0.02}, ...],
 "chosen":3,"outcome":"committed","rejected":null,"latency_us":97,
 "snapshot_material":4,"live_material":4}
```

| field | meaning |
|---|---|
| `backend` | kind reported by the backend's `info()` (`reference`, `hybrid`, `deterministic-test`) |
| `actor` | `worker` or `coordinator`: the deciding agent's actor. Coordinator decisions (coordination kinds `assign_fact`, `reassign_fact`, `assign_subtask`, `ask_status`, `aggregate`, plus `wait`/`defer`/`search_local`/`fetch_evidence`/`share_finding`/`cancel_redundant`/`complete`) have exactly the same record shape; their packets add `agent.actor`, `team`, `assign.<fact>` (docs/ARCHITECTURE.md) |
| `snapshot` | version of the backend snapshot the scores were computed on |
| `packet` | the full `DecisionPacket` (question, status facts, exact evidence) given to the scorer |
| `candidates` | the full candidate definitions (`kind`, `description`, `args`) in scoring order |
| `scores` | raw backend `score` and `softmax_over_candidates` per candidate (candidate-relative, not calibrated probabilities) |
| `chosen` | index of the arg-max candidate (ties → lowest index) |
| `outcome` | `committed` (validated against live state and executed) or `stale` (the task changed while deciding; discarded and redone) |
| `rejected` | for a committed coordination action that failed validation at commit: the reason (e.g. `w1 is unavailable`, `the fact is already assigned`); nothing was executed (`invalid_actions`, `coordination_invalid`). `null` otherwise (older traces lack the field) |
| `untrained_kinds` | only when the adapter reports it: candidate kinds its serving head was never trained on (today the growth kinds, scored by the default head until teacher labels exist) |
| `component_scores`, `fusion`, `djev_ms` | only when the backend reports them (the adapter's djev fusion): per-component raw scores in candidate order (`{"hybrid": [..], "djev": [.. or null]}`; `null` = that component did not score the candidate), the fusion report `{applied, status, kinds, ms, reason}`, and djev's time in ms. `scores` stays the served (fused or hybrid) score. Omitted otherwise |
| `communication` | only for a chosen `request_information` (learned: always; deterministic: when committed): `{policy, request, scores, plan, payload, sent}`. `policy` = `"learned"`/`"deterministic"`. Learned only (else `null`): `request` = the full `CommRequest` (packet, `about` incl. the query with its `{fact}` placeholders, allowed `message_types`, `recipients` from current peer descriptors, `payload_items` = the exact evidence the task holds — own verified evidence + items it was sent with — as `{fact, reference, text}`), `scores` = the backend's `CommScores` (`send_gate` [send, don't], `message_types`, `recipients`, `payload_items`, each `{index, score, softmax_over_candidates}`). `plan` = policy output `[[agent, "Delegate"\|"EvidenceRequest"], …]` (`null` = don't send / no reachable peer; learned: before live validation). `payload` = payload item fact keys the policy chose (learned: `score >= 0.0`, best first; deterministic: the fact's `needs` it holds). `sent` = what the runtime executed after validating on live state, `{recipients, payload}` (payload keys actually attached), or `null` (stale / nothing sent) |
| `latency_us` | snapshot read + scoring time |
| `sensorium` | only with the sensorium on (docs/ARCHITECTURE.md, "Sensorium"): the live-only inputs of the packet's `self.*` facts, `{offset, now_ms, backoff_streak, liveness_redecisions, inference_left, growth_left: [agents, children] \| null, children: [{agent, available, load, retired}]}`; the same object is logged in the agent's `Committed` record. `offset` = the agent state offset the block was computed at (the log prefix it re-renders from) |
| `cases` | only with case memory on ("Case memory"): `{digest, hits: [{id, score}]}`: the store snapshot and the cases placed in the packet as evidence `case:<id>` (in order; `hits` may be empty) |
| `snapshot_material`, `live_material` | task's material-event counter at snapshot time and at commit time (equal iff committed) |

Ordering: a `decision` record is written after the `ingest` records of every event in its
snapshot (offsets `0..snapshot.offset` of that agent and epoch). The backend may take the
snapshot after an ingest that finished while the decision task was starting; such a record
is held until those ingest records are written (at shutdown, anything still held is written
as is).

Packet fact keys and action kinds are listed in docs/ARCHITECTURE.md ("Decision packet
and action catalog"). `search_local` / `request_information` candidates of a fact whose
query has placeholders carry an extra arg `needs` (comma list of fact keys); a task's
payload items for other facts appear in its packet as `fact.<key> = known` with their exact
text in `evidence`.

## Other records

| `event` | fields |
|---|---|
| `agent_started` | `agent`, `node`, `backend` |
| `agent_seeded` | `agent`, `source_agent` (whose memory was restored), `source_checkpoint`, `epoch`, `offset` (the seed's stream position, where this agent's own ingest continues), `digest` (the backend's state digest after the restore, when it has one) |
| `task_assigned` | `agent`, `task`, `origin` (`root`, `delegated`, `lookup`, `correction`) |
| `message_sent` | `from`, `to`, `task`, `kind`, `msg`, `bytes` (postcard size) |
| `message_received` | `agent`, `from`, `task`, `kind`, `msg`, `queue_wait_us` |
| `protocol_check` | `agent`, `peer`, `task`, `kind`, `msg`, `direction` (`send` / `receive`), `valid`, `reason` (`null` when valid); checks actor-kind admission, then receiver request/peer/subtask/kind/fact conformance. An authenticated `Ack`/`Progress` for an answered source is valid but stale, not a protocol rejection |
| `delivery_failed` | `from`, `to`, `kind`, `msg`, `reason` |
| `tool_started` / `tool_finished` / `tool_aborted` | `agent`, `task`, `tool` (+ `cached` on finish: served from the idempotency ledger) |
| `fact_known` | `agent`, `task`, `fact`, `from`, `reference` |
| `evidence_fetched` | `agent`, `task`, `fact`, `bytes`, `text` (exact verified span) |
| `stale_result` | `agent`, `task`, `kind`, `from` (late reply not applied, including a valid but closed-source `Ack`/`Progress`; it does not change task/status or extend the request timeout) |
| `contradiction` | `agent`, `task`, `fact`, `held`, `held_from`, `incoming`, `incoming_from`, `held_values`, `incoming_values`: a text arrived for a fact whose evidence was already held, and the two name no number in common (issue #53, step 1; rule = `swarm_core::contradiction::agreement`). Observational: the reply is then applied or dropped exactly as before and no decision reads this record. `held`/`incoming` are `EvidenceRef` labels and the values are the numbers each side names, so a flag can be split stale vs newer. Reachable only when the held evidence carries text (a fetched reference or a search hit): a repeated reply on the same request is already `stale_result`, and evidence a peer supplied carries a reference, not text |
| `correction_applied` | `agent`, `task`, `fact` |
| `command_proposed` | `agent`, `task`, `proposals` (the exact candidates the task environment offered for the coming step: `{id, command, rationale}`, or `{id, sql, rationale}` for a statement against the run's shared database), `error` (`null`, or the environment's refusal/timeout; proposals then `[]`) |
| `command_ran` | `agent`, `task`, `step` (1-based observation number), `command`, `exit_code` (`null` on a timeout), `timed_out`, `truncated`, `stdout_bytes`, `stderr_bytes`: one task-environment command executed exactly once (docs/ARCHITECTURE.md, "Task environments") |
| `sql_ran` | `agent`, `task`, `step`, `statement`, `rows_returned`, `rows_changed`, `truncated`, `elapsed_us`: one statement the **runtime** executed against the run's shared database (docs/ARCHITECTURE.md, "Shared database"). The statement's bounded result is the task's next observation and appears in the environment's following `propose` request; the DB's contents themselves are external state, so this record — not the file — is what replay reproduces. With `packet_notes` on, rows of the `notes` shape also become `note.<agent>/<task>.<key>` facts in every decision packet of the node, so the next `decision` rows show what the head read |
| `task_completed` | `agent`, `task`, `status`, `answer`, `root` |
| `task_cancelled` | `agent`, `task`, `reason` |
| `document_updated` | `agent`, `shard`, `doc` |
| `task_updated` | `agent`, `task`, `dropped` (fact keys), `added` (fact keys) |
| `agent_spawned` | `agent` (the parent), `child` (`<parent>/<n>`), `kind` (`spawn` = fresh state \| `clone` = state forked from the parent), `actor`, `supervisor`, `responsibilities`, `holdings_shard` (a clone's shared shard), `generation`, `fork_offset` (clones: the parent's offset the state was forked at). A clone's own `ingest` records start with its parent's records below `fork_offset` (same offsets and text, `replay: false`), so its decisions' streams are complete |
| `agent_forked` | `agent`, `child`, `offset` (the fork offset), `parent_digest`, `child_digest` (the backend's `state_digest` of the parent's state at the fork and of the clone right after the restore; `null` when the backend has none), `equal` |
| `agent_retired` | `agent` (the parent), `child`: the child stopped, its state was dropped; later deliveries to it fail with `recipient retired` |
| `agent_specialized` | `agent`, `responsibilities` (the new advertised topics) |
| `liveness_redecision` | `agent`, `task`, `last_choice` (kind of the task's last committed choice or `null`), `last_valid` (whether it passed validation, or `null`), `delay_ms`, `streak`: an open task had no pending work and no scheduled decision, so a re-decision was scheduled (docs/ARCHITECTURE.md, "Liveness") |
| `ingest_failed` | `agent`, `first_offset`, `events`, `error`, `retry_in_ms`: a model ingest failed; the events stay queued and are re-sent with the same offsets |
| `model_state_resync` | `agent`, `expected` (backend's next offset), `sent` (first offset sent), `action` (`dropped_applied` \| `reingested_from_log`) |
| `model_state_unhealthy` | `agent`, `reason`: the agent's model state cannot be kept in step with its event log; the agent stops deciding |
| `intervention` | `action` (`drop`, `delay`, `shuffle`, `peer-down`), `from`, `to`, `kind`, `msg` — evaluation ablations only |

Events of an agent that are re-applied during recovery are not re-emitted (only their
`ingest` records, with `replay: true`); work re-issued after recovery (tools, sends) is
emitted normally.

A shutdown that arrives between an event and its effects still writes the records those effects
carry: when `Control::Shutdown` wins the next select, the queued `RuntimeEvent`s are emitted before
the agent stops (sends, fetches and proposals are not — a stopping agent starts no work). Without
that flush the trace lost its last `command_ran` whenever the driver saw quiescence the moment the
last command's result was applied; measured on 114 Harbor trials whose receipt carries the command
and whose trace does not (ledger `trace-loses-last-command-ran`).

## Swarm graph

`python scripts/trace_graph.py TRACE.jsonl --out GRAPH.json [--dot GRAPH.dot] [--planted TEXT]`
rebuilds the swarm's graph from one trace alone (issue #17, V1). The JSON records the trace's
sha256, so a receipt can store the digest next to the export. `--dot` writes Graphviz.

- **Nodes.** Agents, and tasks with the agent each was assigned to. A subtask also names its parent.
- **Edges.** One per handoff message sent (`delegate`, `evidence_request`, `evidence_response`,
  `finding`, `result`, `correction`). Other message kinds are only counted.
- **Overlays**, each counted on its own:
  - `unresolved`: placeholder keys a reply reported, and keys an agent's own search could not
    resolve.
  - `transport`: `request.lost`, `request.timeout`, `request.stalled`, `correction.lost`,
    `delivery_failed` and interventions. A transport loss is not a semantic miss.
  - `rejected`: committed decisions whose action failed validation, and messages a
    `protocol_check` refused. Stale decisions are counted separately.
  - `planted`: with `--planted`, every message, other ingest and final answer whose text
    contains that text.
  - `missing`: placeholder keys a completed task's answer renders as `[missing: key]`, whether or
    not anything was asked for them. A fact nobody requested never reaches `unresolved`, so this is
    where it shows. The DOT export puts the count on the task's node.
  - `latent`: messages ingested with latent rows.
- **`active_agents`**: `[t_ms, started, active]` at each change, where an active agent holds at
  least one open task.

A reply joins its message through the receiver's `message_received` records, in order.
Replayed ingests are skipped.

## Where the model's own logs live (and what is not logged)

The trace is the per-decision record of what the **RWKV head** was asked and answered: the
`decision` row's `packet` (`question`, `facts`, `evidence`) is the exact read input, `candidates`
is what it scored, and `scores` is its per-candidate output (raw `score` +
`softmax_over_candidates`), with `backend` naming the head (`rwkv7-hybrid` vs
`deterministic-test`). Nothing else writes the model's input or output.

| artifact | where | holds | does not hold |
|---|---|---|---|
| runtime trace | `runs/**/trace.jsonl` (or `--trace-jsonl`) | every `decision` with packet, candidates, scores, chosen, `latency_us`, snapshot/live material digests; `ingest`; `command_ran` | model internals (hidden states, attention), per-token output |
| swarm receipt | `--swarm-receipt` path, swarm serving mode | one line per packed forward: `batch_of`, `packed`, `finished`, `forward_ms`, `agents`, `read_tokens`, `adapter_source_sha256` | the text served, scores |
| adapter lifecycle log | `runs/**/adapter.log` | load times per component, VRAM reservation, serving mode/batch window, socket | per-request anything |
| teacher calls | `teacher_calls.jsonl` (`--ak teacher_calls_log`) | per provider call: model, tokens, cost, durations, credential id/type | the prompt or reply text |
| adapter timing log | `--timing-log <path>.jsonl` (one line per op: `ingest`, `score_hybrid`, `snapshot`, `release_snapshot`, `init_state`) | `wall_ms`, queue, `components` (`read_and_project`, `actions`), `read_tokens`, `action_cache` hit/miss keys, `state_cache` | the text served, scores |
| runtime metrics | `summary.json` | `ingest_us`/`decision_us`/`transport_us` p50/p95/n, counters, and the split `decision served ms` / `ingest calls` / `ingest ms` (`backend ms` is decisions **plus** ingests) | per-event detail |

Gaps worth knowing: the **environment's** served observations (the shell stdout a proposal was
made from) are not persisted to disk — they live in the environment process's memory for the
trial; and the adapter itself keeps no request log, so a decision is auditable only through the
runtime's trace.
