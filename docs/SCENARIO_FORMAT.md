# Scenario format (v1)

Scenarios are JSON documents consumed by `swarm demo ... --scenario <file>` and produced by
`swarm scenario generate` or by the Python episode generator. Unknown fields are rejected
(`deny_unknown_fields`), so producers must emit exactly this schema. Runtime traces of a run
(ingest stream, full decision records) are described in docs/TRACE_FORMAT.md. Rust source of truth:
`crates/swarm-core/src/scenario.rs`; validate a file with `swarm scenario validate <file>`.

## Top level

| field | type | notes |
|---|---|---|
| `format` | string | must be `"rwkv-clm-swarm-scenario"` |
| `version` | int | must be `1`; bumped on incompatible changes |
| `name` | string | free text |
| `seed` | u64 | seed used to generate the episode (informational) |
| `agents` | [Agent] | ≥1, unique ids |
| `shards` | [Shard] | per-agent document shards |
| `tasks` | [Task] | root tasks handed to agents by the workload |
| `events` | [Event] | optional; triggered actions |
| `timeout_ms` | u64 | optional, default 20000 |

Ids (agent, shard, document, task, fact key) are 1–48 bytes and must not contain `/`
(the runtime uses `/` for subtask ids).

## Agent

```json
{"id": "a1", "role": "orbital analyst", "responsibilities": ["orbit"], "shard": "s1"}
```

- `responsibilities`: topics the agent accepts **delegated** work for (peers may send it `Delegate`).
- `shard`: optional; must be owned by this agent. The shard's `topics` become the agent's
  advertised *holdings* (peers may send it `EvidenceRequest`).
- `role`: free text, never interpreted by the runtime.
- `actor` (default `"worker"`, omitted when `worker`): `"worker"` or `"coordinator"`
  (docs/ARCHITECTURE.md, "Roles and hierarchy"). Coordinators coordinate their root tasks
  and subtasks with explicit assignment candidates instead of `request_information`.
- `supervisor` (optional, omitted when absent): id of the coordinator this agent reports
  to. Must name a `coordinator` agent; the supervisor chain must not cycle. A
  coordinator's team is the agents naming it as supervisor (if none: every worker). A
  sub-coordinator's `responsibilities` are the topics its team covers (that is how its
  supervisor routes facts and subtasks to it).

```json
{"id": "c1", "role": "team coordinator", "actor": "coordinator", "supervisor": "c0",
 "responsibilities": ["orbit", "power"]}
```

`actor`/`supervisor` were added without changing `version: 1` (additive, defaulted and
skipped when default, so older scenarios serialize byte-identically and keep their eval
resume hashes). Readers that predate them reject files using them (unknown field).

## Shard

```json
{"id": "s1", "owner": "a1", "topics": ["orbit", "schedule"], "latency_ms": 20,
 "documents": [{"id": "orbit", "media_type": "text/plain", "text": "The orbit altitude of Kestrel is 412 km."}]}
```

Exact document text lives in the node's content-addressed artifact store, **outside**
recurrent memory. Other agents only see it as evidence references (blake3 hash, size, media
type, source shard/doc, byte span) and fetch the bytes via the `FetchArtifact` RPC.
`latency_ms` simulates the cost of the `search_shard` tool on this shard. `media_type`
defaults to `text/plain`.

## Task

```json
{"id": "t1", "assignee": "a0",
 "question": "Prepare the launch brief for mission Kestrel ...",
 "facts": [{"key": "orbit_altitude", "topic": "orbit", "query": "orbit altitude Kestrel", "max_sources": 1}],
 "answer_template": "Brief: {orbit_altitude}",
 "expected": {"orbit_altitude": "430 km"},
 "communication_useful": true,
 "assign_at_start": true}
```

- `facts[].query`: conjunctive, case-insensitive terms; `search_shard` returns the sentences
  (split on `.`, `!`, `?`, newline) containing all terms. Design documents so exactly the
  intended sentence matches.
- `facts[].topic`: matched against peer responsibilities/holdings by the communication policy.
- `facts[].max_sources` (default 1): how many sources may be asked in parallel (hedging);
  redundant ones are cancelled once one answers.
- `facts[].needs` (default `[]`): keys of other facts of the same task whose *values* fill
  `{key}` placeholders in this fact's `query` (the placeholder set must equal `needs`;
  needs must be acyclic). Example: `"query": "orbit altitude {mission_codename}"`,
  `"needs": ["mission_codename"]`.
- `facts[].value` (optional; required on every fact another fact needs): explicit
  substring extractor `{"after": "Mission ", "before": " is"}` — the fact's value is the
  text between the first `after` and the next `before` in its exact evidence sentence
  (trimmed, non-empty). No regexes.
- `answer_template`: every fact must appear as `{key}`; placeholders are replaced with the
  exact evidence sentence.
- `expected`: fact key → substring the final answer must contain (after all corrections).
  Used for correctness in summaries and evaluation.
- `communication_useful: false` marks tasks the assignee can answer alone; the summary
  checks they caused zero messages.
- `assign_at_start` (default true): if false, the task is assigned by an `assign_task` event.

### Task environments (`run_command`)

A scenario needs no new fields. When the node runs with a task environment
(`--environment-socket`, node config `environment_socket`; docs/ARCHITECTURE.md, "Task
environments"), each **root** task's progress also depends on it: the environment is asked
for candidate commands whenever the task's step changes, `run_command` candidates join the
task's candidates, and `complete` is withheld while proposals are live or the environment
has not yet answered for the current step (`awaiting_environment`). The environment's empty
proposal list is what lets the root task complete; subtasks the swarm derives from it
(`lookup`/`delegated`/`correction`) never ask it. A scenario with no facts is rejected
(`task … has no facts`), so a terminal-style scenario carries one fact grounded in the
same materials the questions come from — the swarm's published answer then still comes
from the scenario's own evidence.

### Dependency chains and payload items

Whoever runs `search_shard` for a fact with `needs` must first resolve every placeholder
from exact evidence it actually holds: for each need, (1) a payload item for that fact key
the searching task holds (its own verified evidence, or an item attached to the request it
is serving), else (2) the first sentence of its own shard the need's `value` rule extracts
from. If any placeholder stays unresolved the search does not run and the fact is
*unresolved*: the peer replies `EvidenceResponse`/`Result` with `unresolved: [keys]`, the
requester marks that source `Unresolved` (retryable, at most two attempts per peer and
fact) and counts `requests_unresolved`. So a requester learns such a fact only after it has
found the needed fact and attaches its evidence as a payload item (ordering matters). A
payload item that is not exact evidence of the needed fact (another sentence, another key)
resolves nothing.

`needs`/`value` were added without changing `version: 1` (additive, defaulted fields).
Readers that predate them reject files using them (unknown field).

## Event

```json
{"trigger": {"type": "evidence_fetched", "agent": "a0", "fact": "orbit_altitude"},
 "action": {"type": "update_document", "shard": "s1", "doc": "orbit", "text": "... now 430 km ..."}}
```

Each event fires at most once, when its trigger is first observed.

Triggers (`type`):
- `start`
- `fact_known` `{agent, fact}` – the agent learned a reference for the fact
- `evidence_fetched` `{agent, fact}` – the agent fetched and verified exact evidence bytes
- `tool_started` `{agent, tool}` – e.g. `"tool": "search_shard"`
- `task_completed` `{agent, task}` – a root task completed

Actions (`type`):
- `update_document` `{shard, doc, text}` – replaces a document (new content hash); the owner
  sends `Correction`s to every agent it had shared evidence from the old version with.
- `cancel_task` `{agent, task}` – external cancellation; propagates to delegatees.
- `assign_task` `{task}`
- `update_task` `{task, question, facts?, answer_template?, expected?}` – "changed
  question" mid-episode. The assignee adopts the new question; omitted fields stay as they
  were. Facts no longer listed are dropped: their outstanding peer requests are cancelled
  (`Cancel`, counted in `cancels_sent`) and running local searches aborted
  (`facts_dropped`, `task_updates` counters). Facts kept retain their evidence; new facts
  are pursued. A finished task is reopened and answered again. Correctness is judged
  against the updated `expected`. The resulting task is validated like a task
  (template covers every fact, `expected` keys ⊆ facts).

`update_task` was added without changing `version: 1`: it is a purely additive action type.
Readers that predate it reject files using it (unknown `type`), so they never misread one.

## Built-in generator

`swarm scenario generate --agents N --seed S` (N in 2..=4) emits the cooperative workload:
`t1` needs a codename (coordinator's own shard), an orbit altitude (held by the agent
responsible for orbit → delegation + finding + artifact fetch) and a fuel type (hedged over
two holders, one slow decoy → cancellation of redundant work); the orbit document is revised
once the coordinator has fetched it (→ correction). `t2` is answerable locally (no
communication).

`--dependent` (scenario source `builtin:cooperative-dependent`) emits the **dependency
chain** variant: `t1` names the spacecraft ("the relay satellite") instead of the mission,
`mission_codename` (`query: "codename relay satellite"`, `value: {"after": "Mission ",
"before": " is"}`, expected = the mission name) must be found in the coordinator's shard,
and `orbit_altitude` / `fuel_type` have queries `orbit altitude {mission_codename}` /
`{mission_codename} fuel` with `needs: ["mission_codename"]`. Only the coordinator holds
the brief, so their holders answer only if the request carries the codename payload item.

`swarm eval --generate N --seed S` uses `scenario::random_episode(seed)`: the same content
with team size 2–4, random placement of the orbit / fuel / schedule documents over the
non-coordinator agents, a random slow decoy fuel holder, random search latencies, in
about one of three episodes an `update_task` (after the coordinator knows the codename,
`t1` drops the fuel fact and asks for the launch window — in dependent episodes with
`query: "launch window {mission_codename}"`), and in about half of the episodes the
dependency chain (name suffix `-dependent`; payload necessary). In the others no query
has placeholders and payload items are useless (attaching them only costs bytes). See
docs/EVALUATION.md.

## Hierarchical generator

`swarm scenario generate --hierarchical --hier-workers W --hier-depth D --hier-fanout F
--hier-replicas R [--dependent] --seed S` (`scenario::hierarchical`) and `swarm eval
--hier-generate N ...` (`scenario::random_hierarchical`: the codename dependency in
about half of the seeds) emit a coordination workload:

- **Coordinators**: root `c0` (holds the mission brief, topic `mission`) over a tree of
  `D` layers (1..=3) with `F` sub-coordinators each (`c1`, `c2`, … breadth first; C = 1
  + F + … + F^(D-1)). Each sub-coordinator's responsibilities are its subtree's topics.
- **Workers** `w0..w(W-1)` (W in 2..=64) in `W / R` holding groups of `R` clones: clones
  hold identical documents on one topic (`orbit`, `fuel`, `power`, …; a group index ≥ 16
  adds a digit). Group `g` reports to leaf coordinator `g mod leaves`; in about half the
  groups one clone is slow (400–900 ms search). Requires leaves ≤ groups.
- **Tasks** `t1, t2, …` (assigned to `c0`, at most 8 groups each, ≤ 16 facts): the
  mission codename (own shard), one `<topic>_reading` per group, and up to 3
  `<A>_lead` → `<B>_signoff` chains per task: the sign-off query
  `{<A>_lead} <B> signoff` needs the lead's name (value rule `lead of <mission> is ` …
  ` on duty`) from group A's document, and group B's document has a decoy sign-off by
  another name. When A and B belong to different teams, only the root can connect them
  (fetch the lead, then assign the sign-off with the lead as payload). With
  `--dependent`, every reading/lead query is `{mission_codename} …` and needs the codename
  only `c0` holds, so payload must travel down the tree.
- Name `hier-<seed>-w<W>-d<D>-f<F>-r<R>[-dependent]`, `timeout_ms` 30000, no events.

Evaluation variants (conditions in docs/EVALUATION.md): `scenario::flat` (every agent
reports to its tree's root; sub-coordinators that own nothing are removed) and
`scenario::no_coordinator` (flat, then every agent a worker: the pre-coordinator runtime
with `request_information`). A fixed suite written by the generator lives in
`configs/eval/suite-hier-v1/` (configs/README.md).

## Growth budgets and the small-team generator

Scenarios describe the **initial** topology only. With growth enabled, agents may spawn,
clone, specialize and retire at runtime (docs/ARCHITECTURE.md, "Dynamic growth"). A dynamic
agent `<parent>/<n>` is not a scenario agent, needs no binding, and never appears in a
scenario file. The budgets are node settings, not scenario fields:
- node TOML `[growth]`: `enabled`, `max_agents_per_node` (32), `max_children_per_agent` (4),
  `max_generation` (2), `spawn_cooldown_ms` (500), `max_state_bytes` (16 GiB),
  `overload_open_tasks` (3);
- `swarm eval --growth-*` flags.

`swarm eval --small-team-generate N --small-team T --small-team-pool P`
(`scenario::small_team(T, P, seed)`) emits a deliberately **too-small team**:
- the one-layer hierarchical workload over `T + P` single-copy holding groups;
- only `w0..w(T-1)` report to `c0`, while the `P` pool workers hold the other topics and
  belong to no team;
- the codename dependency in about half of the seeds;
- name `smallteam-<seed>-t<T>-p<P>[-dependent]`.

`swarm scenario generate --small-team T --small-team-pool P [--dependent] --seed S`
(`scenario::small_team_with_dependency`) writes one such team with the dependency set
explicitly, as `--hierarchical --dependent` does for trees.

With a static topology `c0` cannot reach the pool's facts. With growth it can spawn a child
whose team (no reports of its own) is every worker.
