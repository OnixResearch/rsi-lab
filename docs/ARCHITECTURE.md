# Swarm runtime architecture

Research prototype of a continuously running cooperative agent swarm. Logical agents share
model weights but have private recurrent (RWKV) state, tasks, inboxes and responsibilities.
Decisions rank explicitly supplied candidate actions with CLM-style contrastive scoring.

## Crates

| crate | contents |
|---|---|
| `swarm-model` | `InferenceBackend` trait, data types, action catalog, candidate-embedding cache, `DeterministicTestBackend`; `adapter/` = Rust client of the Python model adapter (models workstream) |
| `swarm-core` | protocol + irpc service, limits, inbox (+journal), node (routing, admission, outbound retries, ingest batching, artifact RPC, control RPC), agent runtime (event-sourced, persistent), policies, tools (durable ledger/sink), Iroh transport, deployment/config, driver, metrics, trace export, benchmarks |
| `swarm-cli` | `swarm` binary |

```mermaid
flowchart LR
  subgraph N1["node n1 (process)"]
    SVC1["SwarmHandler (admission)<br/>irpc: Hello / Deliver / FetchArtifact / Control / Subscribe"]
    subgraph A0["agent a0"]
      INB0["inbox + journal<br/>dedup, coalescing"] --> LOOP0["event loop<br/>log -> ingest -> apply"]
      LOOP0 -->|snapshot| DEC0["decision task"]
      DEC0 -->|choice, if not stale| LOOP0
    end
    OUT1["outbound queues<br/>per recipient, retry/backoff"]
    ING1["ingest batcher"] --> BE1["InferenceBackend"]
    DISK1[("events.log / checkpoint.bin<br/>tools.ledger / reports.lifecycle / shards.log")]
    LOOP0 --> OUT1
    SVC1 --> INB0
    LOOP0 --> ING1
    DEC0 --> BE1
    LOOP0 --> DISK1
  end
  N2["node n2"]
  CTL["controller (driver)"]
  OUT1 -- "irpc over Iroh (QUIC, direct addrs)" --> N2
  N2 -- "irpc over Iroh" --> SVC1
  CTL -- "Control / Subscribe" --> SVC1
  CTL -- "Control / Subscribe" --> N2
```

## Decisions

1. **Rust + Tokio; irpc only.** In-process calls use `irpc::Client::local` (tokio mpsc, no
   serialization). Remote calls use irpc over Iroh (`irpc-iroh` lazy connections + a custom
   `ProtocolHandler`) with irpc's postcard framing. JSON only for configs (TOML),
   scenarios, metrics and exported traces. The Python model adapter is a separate framed
   socket protocol owned by the models workstream, not irpc.
2. **Policies decide, runtime acts.** `DecisionPolicy` builds candidates and asks the backend
   to score them; `CommunicationPolicy` chooses send-or-not → type → recipients (scored from
   peer descriptors) → template payload with exact evidence. The agent validates every
   choice against live state before executing it; routing, delivery, identity, persistence
   and tools are runtime code.
3. **Targeted, asynchronous messaging.** One recipient per envelope, no broadcast. Agents keep
   ingesting while decisions run on snapshots.
4. **Payload classes.** (1) small typed bodies; (2) evidence references (blake3 + size
   + media type + source + span) whose bytes move only via `FetchArtifact` (bounded,
   chunked, hash-verified); (2b) **payload items** on `Delegate`/`EvidenceRequest`: exact
   evidence the requester holds (fact key + evidence reference + the exact span text,
   never a paraphrase), so the recipient can resolve `{fact}` placeholders in the request's
   query (see "Payload items" below); (3) `LatentPayload` (`dims = [k, dim]`, dtype, revision):
   **off by default**, opt-in with `--latent-k K` / `latent_k` (see "Latent messages" below).
   Raw RWKV states are never sent or merged.
5. **A frozen diffusion reader, fused per kind (reverses the earlier "no diffusion model").**
   The user reversed that constraint on 2026-09-28. djev (DiffusionGemma 26B-A4B NVFP4, served
   on the GB10 next to the adapter) is **frozen**: it is never fine-tuned here.
   - It answers one structured `choice` question over the same candidates, on the same agent
     view the teachers read. Its probabilities are **candidate-relative**, never calibrated
     probabilities.
   - It is a scorer component, not a policy. A bundle's `fusion` component holds a fitted
     per-candidate-kind `a·hybrid + b·log p_djev + c`, pinned to one djev revision (model,
     checkpoint, djev commit, canvas template, question template).
   - The adapter applies the fusion only against that exact deployment, and calls djev only for
     decisions with a candidate of a kind with b ≠ 0.
   - Any timeout, error or refusal serves the hybrid score, and every decision reports its
     component scores and fusion status (`score` response, decision trace).
   - The runtime's action choice, validation and execution are unchanged.
   - Measured value so far: the fit gives no measurable gain, and a read costs about 0.2 s
     (docs/RESULTS.md § Coordination specialisation).

## Protocol (`protocol.rs`, version 4, ALPN `rwkv-clm/swarm/4`)

Envelope: protocol version, deterministic `MessageId` = blake3(sender, epoch, seq),
correlation id, task id (subtasks `<parent>/<suffix>`), sender (agent + node id), recipient,
originating state stamp (epoch, event offset), per-sender seq + Lamport clock, sent time,
optional expiry/deadline, body, optional latent payload. Bodies: `Observation`, `Finding`,
`EvidenceRequest`, `EvidenceResponse`, `Delegate`, `Result`, `Correction`, `Cancel`, `Ack`,
`Progress`; only `Observation`/`Progress` are supersedable.
`FactRequest` = key, topic, query, `needs` (per placeholder: fact key + `ValueRule
{after, before}`); `Delegate`/`EvidenceRequest` carry `payload: [PayloadItem{fact,
reference, text}]`; `EvidenceResponse`/`Result` carry `unresolved: [fact keys]`.

**Actor protocol and receipts.** `ACTOR_PROTOCOLS` is the per-actor-kind request table:
workers may initiate `Delegate` or `EvidenceRequest` only to workers; coordinators may
initiate either request to workers or sub-coordinators. Requests have no correlation.
Both kinds of request receive an `Ack` whose `of` and envelope correlation equal the
request id; a `Correction` likewise receives an `Ack` whose `of` and correlation are the
correction's id. `Delegate` permits `Finding`, `Result`, `Progress`, and later `Correction`;
`EvidenceRequest` permits `EvidenceResponse`, `Progress`, and later `Correction`.
A delegated task's `Result` lists in `resolved` every fact it holds evidence for, and
the runtime always sends a `Finding` for each such fact that was not shared yet
**before** that `Result`, whichever terminal action closes the task (`aggregate`,
`complete`, or `complete` after earlier `share_finding`s). The delegator attaches
evidence only from Findings (and later Corrections); `Result` merely settles the
request's remaining sources. A source whose fact the `Result` lists as resolved but
whose Finding has not arrived (lost, or reordered behind the `Result`) is settled as
**lost**, not answered, so the fact may be asked again; a late Finding or
EvidenceResponse for a lost or failed source (after that, or after a request timeout) is
still applied while the fact has no evidence.
When that reply wins, outstanding retry attempts for the same fact and peer are retired.
Their request is cancelled or withdrawn only if no sibling fact still needs it; independent
holders remain under the policy's `cancel_redundant` choice. This prevents a same-peer retry
from reapplying the answer after an older attempt already supplied it.
`Cancel` and `status_request` (a coordinator's `ask_status`, or a worker runtime's probe
of a silent request) are correlated controls from the request owner to its delegatee.
At admission, actor kinds and envelope shape are checked; at
agent receipt, the durable outstanding source must match the request type, peer,
subtask, and fact. Only a still-pending source extends the request timeout.
An authenticated `Ack` or `Progress` for an answered/closed source remains
protocol-valid, but is recorded as `stale_result` without changing task or
status state. A repeated `Finding` or `EvidenceResponse` for an already-answered/cancelled
fact is likewise stale: it cannot reapply evidence or extend another pending fact's
timeout on the same request. A later `Correction` may still update that source's evidence.
Mismatched or unknown replies are counted stale and recorded as
`protocol_check {valid:false}`. Valid sends and receives also leave
`protocol_check` records. These are runtime-only changes to receipt handling,
not wire-type changes; the ALPN remains v4.

**Wire-version rule: bump `PROTOCOL_VERSION` (and with it the ALPN) on any change to a
type that crosses the wire** (anything reachable from `SwarmProtocol`: envelopes, bodies,
`Hello`, control requests/replies/events, artifact chunks). v2 = payload items, needs,
unresolved, resumable control subscriptions, `peer_errors`. v3 = typed `actor`
(`worker` / `coordinator`) and `supervisor` on `AgentDescriptor` ("Roles and hierarchy"
below). v4 = `RejectReason::Retired` and prefix binding of dynamic agent ids ("Dynamic
growth" below). The ALPN is derived from the
same literal (`rwkv-clm/swarm/<N>`), so two binaries of different wire versions never
exchange postcard. Each node also accepts the ALPNs of versions `1..=N+32` other than its
own, only to close such connections at once with QUIC application code `0x5657` and the
reason `rwkv-clm protocol version mismatch: this node speaks N, the peer M`
(`rejected_protocol_version`, warn log). The dialing node records the reason as its
`peer_errors` entry (in `NodeStatus`; counted once, warn log), and a controller waiting for
readiness fails with `node X not ready: peer errors: …` instead of a decode error. (Binaries
older than v2 do not have the gate; against them the dial fails at TLS ALPN negotiation.)

irpc service `SwarmProtocol`:

| request | reply | who may call |
|---|---|---|
| `Hello` | `Welcome(Hello)` / `Rejected` — node id, protocol version, backend kind + revisions, agent descriptors (role, actor, supervisor, responsibilities, holdings, availability, load) | peers |
| `Deliver` | `Accepted` / `Duplicate` / `Rejected{reason}` / `Overloaded{retry_after_ms}` | peers (sender binding checked) |
| `FetchArtifact` | stream of `ArtifactChunk` (start, ≤16 KiB chunks, end / error) | peers, controllers |
| `Control` | `Assign`, `UpdateDocument`, `CancelTask`, `Status`, `Shutdown` | local process, controllers |
| `Subscribe` | stream of `ControlEvent` (trigger-relevant events) | local process, controllers |

Limits (`limits.rs`) apply on build and on receipt: encoded envelope size, text/id lengths,
ref/fact counts, span bounds, payload items (≤ `max_payload_items` = 4 per request, each
text ≤ `max_payload_item_bytes` = 1024 and exactly as long as its reference's span; the
reference is checked like other refs), artifact/chunk size, latent shape/size. Version mismatch →
typed rejection + counter; `Hello` with other backend kind/revisions → `ModelRevisionMismatch`.

### Latent messages (issue #16)

A latent is `k` vectors in the backend model's input-embedding space, composed from the sender's
decision snapshot and ingested by the receiver as input embeddings right after the message's text.
The receiver's state therefore stays "own state + ingested inputs": nothing is merged and no state
crosses the wire. The backend construction (LatentMAS-style latent thoughts) is in
docs/MODEL_ADAPTER.md §3.5.
- **Off by default.** `latent_k = 0` changes nothing: no event, envelope, counter or adapter call.
  With `latent_k > 0` a node refuses to start unless its backend reports latent support
  (`BackendInfo.latent`) with `max_k >= latent_k` in bf16 and `latent_k * dim * 2 <= max_latent_bytes`.
  It then accepts exactly its backend's latent revision, so a latent never crosses models or
  constructions.
- **Sender.** After `decide`, the decision task calls `compose_latent(snapshot, packet, k)` before
  releasing the snapshot, but only when the action sends a body that can carry a latent:
  `share_finding`, `request_information`, `assign_fact`, `reassign_fact`, `assign_subtask`, and
  `complete` on a delegated or lookup task. Completing a root task publishes a report, and a
  correction sends a Correction, so neither composes. The latent is logged as
  `AgentEvent::LatentComposed` immediately
  before that decision's `Committed`. Eligible sends made while applying that `Committed` attach
  it, and it is cleared when the `Committed` finishes (`AgentState::pending_latent`, checkpoint
  format 13). So replay rebuilds the same envelopes from the log, and a message reissued after
  recovery is that stored envelope, latent included. Messages not caused by a decision (status
  replies) carry none. `Unsupported` or failed compositions only count and send text.
- **Receiver.** `check_envelope` runs every existing check unchanged. It also refuses a latent on any
  body that does not hand something over or ask for it (`Body::latent_text`: Finding, Delegate,
  EvidenceRequest, EvidenceResponse and Result may carry one), a latent beside empty text, and
  non-`[rows, dim]` dims. Sender and receiver use that one rule.
  Latent bytes count against `max_latent_bytes` (256 KiB, so `k <= 64` at `dim = 2048`) and not
  against the 64 KiB text envelope; a peer frame may grow by `max_latent_bytes` only where latents
  are accepted. The accepted envelope's latent rides on its `msg.*` ingest event (a pure function of
  the logged envelope and node config, so event-log replay and inbox recovery reproduce it).
- **What a latent never does.** It never satisfies an evidence check, resolves a `{fact}`
  placeholder or counts as a fact: only the model state reads it.
- **Counters** (reported only with latents on): `latent_composed`, `latent_compose_unsupported`,
  `latent_compose_failed`, `latent_sent`, `latent_bytes_sent`, `latent_ingested`,
  `latent_bytes_ingested`.

### Payload items (`tools.rs`, `task.rs`, `policy/`)

- A fact's query may contain `{fact}` placeholders (scenario `needs` + a `value` rule on
  the needed fact, docs/SCENARIO_FORMAT.md). `search_shard` resolves each from the exact
  text of a held item for that key (the task's own verified evidence, or payload items the
  task was sent with), else from its own shard via the value rule; anything unresolved →
  `ToolOutput::Unresolved` (no search, `placeholders_unresolved` counter). A lookup /
  delegated task then replies with `unresolved` keys; the requester marks the source
  `Unresolved` (may be retried, ≤ 2 attempts per peer and fact,
  `MAX_ATTEMPTS_PER_PEER`) and counts
  `requests_unresolved`. Payload items are stored in the receiving task (`Task::context`)
  and in shared-evidence records, so corrections can re-resolve the query.
- Choosing the payload is a policy decision, validated and executed by the runtime:
  the committed `Resolution::Send(SentPlan {recipients, payload})` names fact keys;
  at commit only keys the task actually holds with exact text within the item size limit
  are kept (never truncated), at most `max_payload_items`; `apply` builds the items from
  task state, so replay is deterministic. Deterministic mode: exactly the requested
  fact's `needs` it holds (an **oracle-style rule** — it reads the placeholder list).
  Learned mode: items whose payload-head raw score ≥ `payload_threshold` (0.0), best first.
  Ablations (`PayloadMode`): `none` (never attach), `all` (attach everything held).
  Counters `payload_items_sent`, `payload_bytes_sent` (item text bytes; the full cost is in
  the request's envelope bytes).
- The deterministic-test rule table scores `request_information` for a fact whose
  `needs` are not all `known` in the packet below `wait`, so the coordinator asks only
  after it has found the needed evidence.
- A local search that could not resolve its placeholders ends `LocalSearch::Unresolved`
  if some missing placeholder's evidence was not held yet; `search_local` is offered
  again once the task holds it (if the evidence was held and still did not resolve, the
  fact is simply not found — no retry loop).
- Searches racing document updates are searched again, never reported with the old text:
  a search whose shard revision was superseded between the decision and the tool run
  returns `ToolOutput::StaleRevision` (nothing searched); and a search during which the
  owner applied a document update (the agent counts applied updates, `doc_updates`, and
  each search records the count it started at) has its result discarded, since the tool
  may have searched the old text. Either way the fact goes back to "not tried". (Found by
  the measurement run — ~1 in 20 single-agent episodes with a changed question lost a
  fact — and by the models simulator for updates landing during the search latency.)
- Corrections through relays: a delegatee that passed on another peer's evidence as a
  Finding cannot notice that peer's document change, so when it receives a `Correction`
  for such a shared fact it forwards it (same `supersedes`/replacement) to its delegator;
  the delegator fetches the replacement from the holder itself.

## Roles and hierarchy (`policy/coordination.rs`, `agent.rs`, `scenario.rs`)

Every agent has a free-text `role` (never interpreted) and a typed **actor** plus an
optional **supervisor**, both advertised in its `AgentDescriptor` (wire v3) and taken
from the scenario (`actor`, `supervisor`; docs/SCENARIO_FORMAT.md).

- **Workers** (default) behave as before: local search, lookups, delegation and payload
  chosen by the communication policy (`request_information`), findings and results.
  Workers never route requests to coordinators (`score_recipient`, the learned recipient
  list and its commit check exclude coordinator actors): coordinators take work only from
  the workload or their supervisor.
- **Coordinators** own root tasks, or subtasks delegated by their supervisor, and
  coordinate them: their candidate sets never contain `request_information`; instead they
  get explicit, scored coordination candidates built from live task state and the
  current descriptors of their **team** = the peers whose `supervisor` is the coordinator
  (if nobody reports to it: every worker peer). A coordinator may also own a shard
  (`search_local` when its holdings cover the topic or no team member can take the
  fact), fetches evidence, cancels redundant work, shares findings with its supervisor
  and completes.
- **Layers and clones.** Coordinator trees have any depth the delegation budget allows
  (root tasks get depth 2, so up to 3 coordinator layers: a coordinator with depth 0 left
  still sends evidence requests to holders). Every hop spends one unit, so a received
  `Delegate` that claims the root budget is refused at admission (`check_actor_protocol`,
  a failed `protocol_check`): the receiver never trusts a depth no sender could have
  given it. A sub-coordinator advertises the topics its
  subtree covers as responsibilities. Worker **clones** are workers with the same shard
  documents and topics: shared model weights (one backend), private recurrent state,
  tasks and inboxes (as for every agent). Local-process runs were exercised with 1
  coordinator + 16 workers and with 2–3 coordinator layers.

Coordination action kinds (`swarm_model::catalog`, `COORDINATION_ACTIONS`), each with a
self-contained description naming the task, fact(s), query, the recipient's holdings /
responsibilities / team topics, load and availability (what CLM and djev score):

| kind | args | offered when | executes |
|---|---|---|---|
| `assign_fact` | `fact`, `topic`, `worker`, `via` (`evidence_request` \| `delegate`), `load`, [`needs`] | per available team member that can take the fact (holder → evidence request; responsible worker or sub-coordinator → delegate, needs depth), fact without evidence/fetch, **all its query needs already held as exact evidence**, fewer pending sources (+ running local search) than `max_sources`, member not asked yet; at most 6 per fact, least loaded first | one `EvidenceRequest` / `Delegate` with the fact's needs as payload |
| `reassign_fact` | `assign_fact` args + `previous` (`agent:failed\|lost\|unacked\|not_found\|unresolved`, comma list) | instead of `assign_fact` once an earlier source of the fact failed (rejection, timeout, lost evidence), was lost on the way, found nothing or could not resolve placeholders | as `assign_fact`; counts `reassignments` |
| `assign_subtask` | `facts`, `topic` (comma lists), `worker`, `via` = `delegate`, `load`, [`needs`] | per available sub-coordinator with ≥ 2 unassigned facts in its team's topics whose needs are in the group or held (a fact waiting for evidence from elsewhere is left out) | one multi-fact `Delegate` (the facts share one request id) with the group's external needs as payload |
| `ask_status` | `fact`, `topic`, `worker`, `waited_ms` | a request pending ≥ half the request timeout, status not asked yet | `Progress{key: "status_request"}` correlated to the request; the worker answers with `Progress{key: "status"}` naming its task's fact states (which also keeps the request alive: any correlated message resets its no-activity timer). A finished task answers with `permille` = 1000 (`PROGRESS_DONE_PERMILLE`): its reply went out earlier on the same ordered link, so if the request still waits, that reply was lost and the source becomes `lost` at once (the fact may be asked again) |
| `aggregate` | `facts` | every fact verified, nothing pending | root: publish the answer; delegated: remaining findings + `Result` to the supervisor (the same Findings-before-`Result` step a delegated `complete` takes) |

`wait` remains available only with pending work. A coordinator or peer-serving
worker may `defer` once without a material event; on the next decision it
waits for pending work or chooses an available search, evidence fetch,
assignment, share, cancellation or aggregation (unless a new child is
starting). An evidence lookup with no
work left replies rather than deferring indefinitely. `defer` stays available
for other tasks with neither work nor a runnable action (e.g. an unmet query
dependency or unavailable peers). Generic `complete` is offered only for a
currently unactionable, incomplete coordinator task with no pending work or
available search, assignment, fetch or share action.
Ready coordinated tasks use `aggregate` so delegated findings reach their
supervisor; a delegated worker's `complete` sends its unshared findings before the
`Result` too. A worker serving a lookup/delegation must search or fetch any
available evidence before it can return `NotFound`. A root worker must fetch
evidence it has located (a peer's reference, `known_unfetched`) before it can
finish, since its answer would otherwise render that fact as missing; beyond
that, root-worker completion remains a policy choice. A coordinator's pending request
schedules one live-only re-decision of its task when it becomes due for `ask_status`
(once per request), so the candidate is actually offered.

**Validation at commit.** The chosen coordination action is checked on live state before
the record is logged: task state (`coordination::check_state`: the fact exists, has no
evidence, is not fetched, has every external query need held (or included in the
same multi-fact subtask), is not already assigned up to `max_sources`, the worker was
not asked for it yet, `reassign_fact` only after an unsuccessful source and
`assign_fact` only without one, subtask facts unassigned, `ask_status` needs a pending
unasked request to that worker, `aggregate` a ready task without pending work) and, for
assignments, the live directory (`check_route`: recipient bound, a direct report, not
the coordinator itself, available, a coordinator for `assign_subtask`, and able to take
every fact by the `via` the candidate names). The result is logged in the `Committed`
record: `Resolution::Send` (recipient, type, payload keys) or `Resolution::Invalid(reason)`
(nothing happens; counted in `invalid_actions` and `coordination_invalid`; traced as the
decision record's `rejected`). Applying the record re-runs the task-state checks, so
replay reproduces state and message ids. Multi-fact requests are tracked as one
outstanding request with several facts (`AgentState::outstanding`); findings resolve
their fact, the `Result` the rest, a timeout or rejection fails them all (one `Cancel`),
and a changed question cancels a subtask only when none of its facts is kept.

Counters: `coordinator_decisions`, `coordination_invalid`, `reassignments`,
`status_requests`, `status_replies`, and per committed kind `decided.<kind>` (all kinds).

Deterministic-test rule version `deterministic-test/rules-v2-coord` (head revision):
rules-v1 unchanged for every earlier kind, plus `aggregate` 5.2, `assign_subtask` 3.2,
`assign_fact`/`reassign_fact` 2.0 + 0.25 if `via = evidence_request` − 0.05·min(load, 10),
any of these three with a `needs` key not `known` in the packet 0.3 (below `wait`), and
`ask_status` 0.6. Payload for assignments is the needs rule of the communication policy
(the oracle-style rule, also under `--comm-policy learned`; `PayloadMode` ablations
apply).

### Dynamic growth (`policy/growth.rs`, `agent.rs`, `node.rs`)

With growth enabled on a node (`GrowthConfig.enabled`, node TOML `[growth]`, eval
condition `dynamic-hierarchy`), agents can change the topology at runtime. Growth actions are
scored candidates like every other kind. They are offered only when there is a reason, and
the runtime validates them at commit, logs the outcome write-ahead in the caller's
`Committed` record (`Resolution::Grow(plan)` or `Resolution::Invalid(reason)`), and executes
them. Growth disabled (the default) leaves every candidate set, packet and outcome as before.

| kind | args | offered when | executes |
|---|---|---|---|
| `spawn_child` | `actor` (`worker` \| `coordinator`), `responsibilities` (comma list), `facts` (the facts it is for), `child` (the id it gets) | a coordinated task has a **coverage gap**: facts without evidence, work or local holdings that no available team member can take (the team is too small or a member is down), delegation depth left, budget open. Two or more gap facts → a coordinator child | a new agent under the caller (`supervisor` = caller) with a **fresh** recurrent state, no shard, and the given responsibilities (a subset of the task's or the caller's topics = its specialisation). A coordinator child with no reports of its own has every worker as its team, so it reaches holders outside the caller's team; the caller then assigns it facts or a subtask |
| `clone_self` | `child`, `holdings`, `load` | a worker holding a shard has at least `overload_open_tasks` open tasks, budget open | a new agent with the caller's role, responsibilities, supervisor (it joins the same team) and **shard** (node-local read access to the same documents, nothing more), whose recurrent state is a **fork of the caller's at the commit offset** |
| `specialize` | `responsibilities` | a dynamic coordinator serving a delegated subtask advertises topics the subtask does not use | the caller's advertised responsibilities change (within its own and its supervisor team's topics); peers see the new descriptor |
| `retire_child` | `child` | a live child is idle (no open tasks, nothing pending on it, no fact of this task left in its responsibilities), this task has no coverage gap, and the caller has fewer than `overload_open_tasks` open tasks | the child stops (`Control::Retire`: final checkpoint, `drop_state`, slot removed); its descriptor stays advertised unavailable; later deliveries to it are rejected `Retired`, so a requester marks the source failed and can `reassign_fact` |

While a child is starting (spawned or forked, not yet registered) its parent is offered
`wait` instead of `complete`, and the child's registration wakes the parent's open tasks.

**Budgets** (`GrowthConfig`, checked at commit for `spawn_child` / `clone_self`; defaults
in parentheses):
- `max_agents_per_node` (32): counts registered agents plus spawns in progress.
- `max_state_bytes` (16 GiB): agents × the backend's per-agent state bytes, estimated as
  `BackendInfo::state_bytes_per_agent()` = ∏ `state_dims` × 4.
- `max_children_per_agent` (4): live children.
- `max_generation` (2): configured agents are generation 0.
- `spawn_cooldown_ms` (500): per agent, from its last spawn or clone.
- `overload_open_tasks` (3).
- Spawns stop when the inference budget is exhausted.

Refusals are `Invalid(reason)` and are counted per reason as `growth_refused.<reason>`.
Candidates are only offered while the budget check passes, so a scorer cannot storm spawns.

**Identity and admission.**
- A child's id is `<parent>/<n>`, where `n` comes from the parent's logged counter
  (`AgentState::next_child`), so ids are deterministic and replayable.
- **Prefix binding:** a dynamic id is bound to the node its root agent is configured on
  (`Directory::node_of`). A peer may send as, and advertise, children of its own agents,
  never children of another node's agents (`UnboundSender`; descriptors ignored).
- New, changed and retired descriptors are announced right away: the node sends Hello to
  every admitted peer. Retired agents stay in Hello, marked unavailable.

**Clones' state.** Raw states never cross the wire and are never merged.
- **Live fork:** the parent stops ingesting at the fork offset (the offset after its
  `Committed` record). It then checkpoints its backend state and restores it under the
  clone's id, on the same node. The clone's event offsets continue from the fork offset.
- **Recovery** (or a checkpoint not at the offset): the clone's state is rebuilt from its
  lineage's durable logs. Its `Birth.fork.segments` list (agent, from, to) ranges, and their
  renderings are ingested in order before the clone's own log is replayed.
- **Tracing:** with growth and tracing on, a clone's trace starts with its parent's `ingest`
  records below the fork offset, so dataset extraction sees the history its state holds.
- **Adapter backend:** `checkpoint_state` / `restore_state` now carry the committed event
  stream together with the recurrent state (`rwkv-clm-state/3`), validated by a stream digest
  and length, so a restore into a different agent id resumes the exact prefix and its views.
  A checkpoint taken without a stream (past the registry bound, or a legacy blob) restores
  model state only and reports the gap; a restore invalidates that agent's snapshots.

**Persistence and recovery.**
- A spawn, specialize or retire is part of the caller's `Committed` record: the child spec
  with its `Birth`, the new responsibilities, or the retired id. Children and the spawn
  counter are in the caller's `AgentState` (checkpoint format 5). A child keeps its own log
  and checkpoint under `agents/<parent>/<n>/`.
- On restart, a recovered parent re-creates its live children: they recover from their own
  logs, and clones rebuild their forked state from the lineage. Retired children stay
  rejected. Replay reproduces the same state and message ids.

**Counters and trace records.**
- Counters: `agents_spawned`, `agents_cloned`, `agents_retired`, `agents_specialized`,
  `peak_agents` (a gauge), `growth_refused.*`, and `decided.<kind>` for the four kinds.
- Trace records: `agent_spawned`, `agent_retired`, `agent_specialized` (docs/TRACE_FORMAT.md).

**Deterministic-test rule version** `deterministic-test/rules-v3-grow`: every earlier kind
keeps its score, so old baselines reproduce. `clone_self` 2.6; `spawn_child` 2.4 for a
coordinator child, else 2.3; `retire_child` 0.55; `specialize` 0.4.

**Growth packet keys** (only with growth enabled): `agent.generation`, `agent.load`, and
`agent.children` (comma list `<id>:<actor>:load<N>`).

## Transport, admission, reconnect (`transport.rs`, `deploy.rs`)

- Endpoint: `presets::Minimal` (crypto provider only), `RelayMode::Disabled`, no address
  lookup (nothing published to third parties), port mapping off, net-report probes off,
  bound to exactly the configured `listen` address. Peers are dialed at configured direct
  addresses. QUIC idle timeout 5 s with 1 s keep-alive, so dead connections are detected.
- Admission: `SwarmHandler::accept` reads the **authenticated** remote endpoint id from the
  TLS handshake before reading any request; unknown ids are closed immediately
  (`rejected_not_admitted`). Per request the node checks the role (peer vs controller) and,
  for `Deliver`, that `envelope.sender.node` equals the connection's id **and** the sender
  agent is bound to that node in configuration (`UnboundSender` otherwise). Remote
  descriptors are accepted only for agents bound to the advertising node. Requests are then
  read with `wire::read_request` (the stock `IrohProtocol` hides the remote id).
- Frame bounds (`wire.rs`): irpc 0.17 checks a frame's varint length against its own
  16 MiB `MAX_MESSAGE_SIZE` and then allocates the full claimed length before the payload
  arrives (`vec![0; size]`), in `read_request` and in streamed-item receivers. We read
  requests and streamed items ourselves with the same wire format: the length is checked
  against our limits first (requests: `max_envelope_bytes` + 4 KiB from peers, plus
  `max_artifact_bytes` from controllers; `FetchArtifact` items: `max_chunk_bytes` + 4 KiB;
  `Subscribe` events: `max_envelope_bytes`) and the buffer grows only as bytes arrive (16 KiB
  steps). An oversize request closes the connection with application code `0x5346`
  (`rejected_oversize_frame`); an oversize streamed item fails that fetch/subscription.
  One-shot replies use irpc's `read_to_end(limit)`, which already grows with the data.
  `UpdateDocument` text is limited to `max_artifact_bytes`.
- Reconnect: `IrohLazyRemoteConnection` reconnects on demand. Each outbound attempt has a
  deadline (3 s); on transport error/timeout the message stays at the head of its bounded
  per-recipient queue, is retried with exponential backoff (≤1 s) and the peer's agents are
  marked `available = false` (the communication policy then defers instead of giving up);
  a later success or `Hello` marks them available again. Receivers dedup retried ids.
  A sender's withdrawal or passing the envelope's existing `expires_at_ms` releases its
  message from retry backoff, transport delay and an RPC still awaiting its admission
  reply, so later messages do not wait for retired work's longer RPC/backoff timeout.
  Expiry uses the same strict Unix-ms comparison as admission: the envelope remains valid
  throughout its expiry millisecond. Without an expiry, only withdrawal or the ordinary
  wait timeout ends the wait. Notifications for other messages do not shorten it.
  Dropping the local RPC wait cannot recall a message the receiver already
  admitted; ordinary cancellation and stale-receipt handling still apply there.
- Artifact-fetch ownership: the agent tracks the current Tokio job for each `(task, fact)`.
  Cancelling a task aborts its fetches; dropping a fact from a changed question or applying
  a Correction to its evidence aborts only that fact's obsolete fetch. Kept facts and
  other tasks retain their live fetches. Aborting drops the entire future, including a
  stalled artifact stream or retry sleep, without waiting for its timeout. A job's Tokio
  id is checked before committing its completion, so even an already-finished obsolete
  job cannot populate replacement evidence or retire its current job (including a changed
  span of the same content hash). No additional durable cancellation event is needed:
  the task cancellation, question update or Correction is already logged. Normal fetched
  events and tool completion/abort events are unchanged.
- Readiness: a node is `peers_ready` only after its **own** `Hello` to every peer succeeded
  (so its outbound connection exists). The driver waits for this before assigning work.
- Request timeouts: a `Delegate`/`EvidenceRequest` whose peer shows no activity (reply,
  `Ack`, `Progress`, finding) for `request_timeout` (default 5 s; `--request-timeout-ms`,
  node config `request_timeout_ms`; raise it for real-model peers) is logged as
  `RequestTimedOut`: the source is marked failed, the peer gets a `Cancel`, and the fact
  may be asked again or the task completes without it (`request_timeouts` counter).
  Timers are live-only and re-armed for pending requests after recovery. This is what
  keeps a lost reply (e.g. the `drop` ablation) from stalling a task forever.
- Lost messages: a source whose message was **detected** lost is not marked failed. A
  request never acknowledged within the ack timeout (below) becomes `unacked`
  (`SourceState::Unacked`, `requests_lost`); a reply lost after the peer had the
  request — a `Result` without the fact's Finding, or a finished peer's status reply —
  makes it `lost` (`SourceState::Lost`, `replies_lost`). A late reply for a failed,
  lost or unacked source is still applied while the fact has no evidence.
- Retry budget per peer and fact: a peer may be asked again while fewer than two of its
  attempts failed or came back unresolved (`MAX_ATTEMPTS_PER_PEER`) and it was asked
  fewer than twelve times in total (`MAX_TOTAL_ATTEMPTS_PER_PEER`). Lost requests and
  lost replies count only toward the total: a loss is detected within about a round trip
  (ack timeout; a finished peer's status answer, after which the repeat is answered from
  the evidence it holds) and re-sent without lost work. A lost message says nothing about
  the peer, while a peer that stays silent for the full timeout (slow, stuck) is retried
  once, as before. (Lost replies had a budget of six until a run of six coin-flip losses
  of a sub-coordinator's `Finding` made a root give up with time left.)
- Nested recovery: a delegated task that asks again for a fact after a failed or lost
  attempt sends its delegator a `Progress` note ("asking again for …") on the
  delegator's request, which keeps that request alive while the subtask recovers
  (otherwise the delegator times out at about the same moment and cancels the
  recovering subtask). First requests send no note.
- Idempotent retries: a peer asking again for a fact (a new `Delegate`/`EvidenceRequest`
  after its earlier request or our reply was lost) gets the verified evidence one of our
  earlier tasks for that peer already holds — same fact request, same payload text for
  each placeholder — instead of the search or subtask being redone; one lossy hop per
  retry instead of two in a coordinator tree. Own-shard evidence is not reused once any
  of our documents changed since it was found (finished tasks keep their old evidence),
  nor is a fact whose placeholders were resolved from anything but the payload.
- Ack timeouts: the receiving runtime acknowledges a request on receipt, before any work.
  A request the peer's node **accepted** (`Delivery` status `Accepted`) that got no
  receipt at all from the asked peer — no `Ack`, `Progress` or reply — within the ack
  timeout is logged `RequestLost` (`requests_lost`; the source becomes unacked) instead of
  timing out after the full request timeout. A missing receipt does not prove the work
  was lost: the possibly delivered work is left running so a useful late reply can win.
  Task completion, explicit cancellation, task replacement and policy-selected redundant
  work cancellation also retire these unacked attempts. Recovery remains a policy choice.
  If that choice sends the fact to a different peer, its abandoned unacked alternatives
  are retired at the assignment, before a late old answer can race the selected peer.
  A same-peer retry can still use the old work; unresolved sibling facts retain a shared
  request, and independently acknowledged work remains under policy control.
  Conversely any receipt from the asked peer
  acknowledges the request (`Agent::acknowledged_by_receipt`): a request whose `Ack` was
  lost but whose `Finding` or `Progress` arrived counts as acked, so it is probed like
  any other instead of waiting for the policy's half-timeout `ask_status` (a hierarchy
  run lost both a sub-coordinator's `Ack` and its final `Finding` + `Result` and idled
  2.4 s). The ack timeout follows the measured ack
  round trip to the peer's node (acceptance to `Ack`, smoothed per RFC 6298: SRTT + 4 ×
  RTTVAR), with Tokio's millisecond clock-granularity term and at most a fifth of the
  request timeout, which is also the value before the first measurement. Missing receipts back off that
  bound exponentially per peer, once per loss round rather than once per simultaneous
  expired request; an authenticated receipt resets the backoff. The backed-off absolute
  bound is combined with the latest measured bound, not multiplied into a newly enlarged
  estimate. This replaces the fixed 100 ms floor without repeatedly canceling useful work.
  Timers and backoff are live-only. The estimate is kept per node (`Node::round_trip`) and fed by
  all its agents' acks, so an agent's first request to a node is judged by what its
  neighbours measured (TCP-metrics-cache style); a node nobody measured yet is judged
  like the slowest measured node (acks wait in the same kinds of outbound queues and
  inboxes everywhere) rather than by the one-second cap, which a run of lost first
  requests to a second node otherwise paid per attempt. A request judged too early is
  re-sent, and its late `Ack` still measures the true round trip (`Agent::late_acks`:
  each message has its own id, so the sample is unambiguous), so a slower node is then
  judged by its own time. Only protocol-valid acknowledgements may supply these samples:
  an Ack naming a real pending id but the wrong task/correlation must not enlarge the
  recovery deadline or consume the late-Ack record. Valid late Acks remain measurable.
  While no agent of the node has been acknowledged by anyone
  (all its first requests lost), twice the time the transport took to hand the node's
  messages to that node over — from queueing through interventions to the delivery
  report — stands in for the round trip (an `Ack` makes the same trip back). Hello round
  trips are not used: they skip the agents' outbound queues and inboxes, and seeding from
  them made delayed or reordered first requests time out spuriously. A request still
  queued for an unreachable peer is not accepted yet, so partitions do not trigger it.
- Acknowledged corrections: a `Correction` is unsolicited, so its sender cannot tell a
  lost one from an applied one. The requester acknowledges every authentic correction
  (`Ack` whose `of` and correlation are the correction's id, on its subtask); the
  sender keeps it (`AgentState::corrections`, checkpoint format 7) and counts as busy
  (not quiescent) until then, and sends it again under a new id when the ack timeout
  passes (`CorrectionLost`, `corrections_lost`), up to twelve times. The current attempt
  retains the earlier identical attempts' receipt ids (`SentCorrection::previous`),
  bounded by that existing retry limit. An authentic Ack of any attempt settles only
  that lineage and withdraws its still-queued retry. Peer, subtask and correlation must
  still match; another correction revision or request is independent.
  The receiver keeps the incoming correction alongside its still-unconfirmed Ack
  (`AgentState::correction_acks`). An identical sender/task/request/body retry shares
  that queued Ack without restarting its wait; another revision gets its own Ack.
  When the transport finishes that Ack, the association is removed, so a retry after
  an accepted-but-lost Ack gets a fresh receipt. Both associations survive checkpoints
  (format 10). Required Acks still drain before genuine node quiescence; no Ack-of-Ack
  or undroppable message type is added. Relayed corrections
  are acknowledged hop by hop; after a restart, corrections that were delivered but not
  acknowledged get a fresh ack timer. A lost correction otherwise left the requester's
  answer on superseded evidence. This adds one `Ack` per correction to fault-free runs.
  An authenticated cancellation also retires that request's source-document subscription,
  ongoing correction checks and outstanding correction retries, even when its original
  lookup already completed. Another requester's subscription is unchanged. Cached verified
  evidence remains available for a later independent request.
- Superseded admission Acks: a ready `Finding`, `EvidenceResponse` or `Result` itself
  proves receipt. If its admission `Ack` is still unconfirmed, the sender withdraws that
  redundant Ack before queueing the normal lossy reply. This prevents backpressure from
  keeping the reply behind an unnecessary Ack; a handed-over Ack is not recalled. The
  transport tracks only live queued copies, including overlapping recovery reissues, so
  withdrawal covers every queued copy without poisoning a later reissue. No new receipt
  kind, payload channel or loss exemption is introduced.
- Status probes: an acknowledged request that stays silent gets a runtime status request
  (logged `StatusProbe`, counted in `status_requests`) after the asked peer's measured
  reply time for that kind of request — its `Ack` to its `EvidenceResponse`/`Result`,
  smoothed per RFC 6298 (SRTT + 4 × RTTVAR), at least 200 ms; a "still working" answer
  raises the estimate to the time already waited — or after half the request timeout
  while that peer was never measured for that kind (other peers' times say little about
  its work), unless an agent of the node detected a lost message (a lost reply, or a
  request or correction never acknowledged) within the last request timeout: then a
  silent request is likely a lost one, and the guess is the peer's reply
  time for another kind of request, else the reply time of that kind pooled over all
  peers the node's agents heard back from (`Node::pooled_reply_time`), else that of any
  kind. Fault-free runs lose no replies, so their probing is unchanged.
  Workers always probe; a coordinator's runtime probes only in the measured, earlier case
  and leaves the half-timeout point to its policy's `ask_status` (runtime probes do not set
  `status_asked`). A probe that got no answer at all (it or its answer was lost) is
  followed by another half an interval later, then at doubling intervals while the
  request has not timed out (exponential backoff, like a retransmission timer: a few
  probes for a dead peer, while a lossy link that swallowed two probes in a row no longer
  leaves the request to its full timeout); one answered "still working" is followed by
  another only within half the request timeout of sending (so a silent peer is not kept
  alive longer than by one answered probe at half the timeout). A
  finished peer answers with `permille` = 1000, which makes the still-waiting source lost
  at once; a peer still working keeps the request alive. Before that done status, a
  finished lookup resends its verified `EvidenceResponse` on the original request if
  its evidence is still current (own-shard evidence is invalidated by document updates,
  as for idempotent retries). This avoids a fresh request, Ack and model decision when
  the replay arrives. The payload stays in the normal lossy response type; if it is
  lost again, the done status leaves the existing retry choice available to the policy.
  Only the original requester with the original correlation may ask for this repair.
  A request asking a peer again
  for facts whose reply from it was lost (a "done" answer, or a `Result` without its
  `Finding`) is judged by the network round-trip bound instead of a reply time
  (`Agent::quick`): the peer answers from the evidence it holds (see "Idempotent retries")
  right with its `Ack`. Its reply is no reply-time sample (it says nothing about the peer's work).
  If a probe instead gets an authenticated "still working" answer (a lost negative
  result may require work again), that request returns to the measured reply cadence,
  including its elapsed-work lower bound, rather than continuing to probe once per
  Ack round trip. This is live-only probe state; the half-timeout limit on answered
  follow-up probes is unchanged. Once a probe was answered with work pending, expiry
  is no earlier than 1.5 request timeouts after the first receipt (the send time if no
  receipt was recorded), preserving the legacy half-timeout probe's patience even when
  its Ack was delayed. Later receipts still retain their full silence timeout. Fewer
  probes therefore cannot shorten a working peer's patience, and a silent peer is
  still bounded.
  For the same reason a coordinator's reassignment of such a fact is offered only to the
  member(s) whose reply was lost while one is still eligible (`fact_candidates`): asking
  another member would start the work over (a slow replica took a second where the
  holder answers at once). Once that member's retry budget is spent, the others are
  offered again. Fault-free runs have no lost sources, so their candidates are unchanged.
- Idle peers: a peer whose advertised load (open tasks) is zero while an acknowledged
  request to it is unanswered has finished or dropped the request, so its reply should
  already be on the way. The requester checks that load whenever an advertised load drops
  to zero (`Directory::idle_notified`: a local agent's status, or a Hello snapshot) and
  otherwise once per ack round trip while it waits, and probes once an ack round trip has
  passed since the peer was first seen idle
  without the reply (`Agent::idle_seen`), however long the peer's reply time is; while it
  stays idle, an unanswered probe is followed up on the ack cadence (backing off) rather
  than the reply time's, even if an earlier probe was answered with work still pending.
  The newer idle evidence supersedes that historical working answer for probe cadence,
  not for the request's patience floor. These cached-answer and idle-peer probes use the measured
  SRTT + max(4 × RTTVAR, clock granularity) bound, capped at one fifth of the request
  timeout, without the missing-receipt backoff: a probe cannot abandon work or cause an
  unacknowledged request to be retried. Working replies retain the patience above. A peer
  on the requester's node is judged by its live load; a peer on another node only by a
  Hello snapshot from a Hello sent after its latest authenticated receipt arrived
  (`Node::hello_sent`): an older idle snapshot cannot overrule a newer working answer.
  Fault-free runs never trigger it: the reply arrives within the
  round trip.
- Stalled requests: a request the transport has not handed over (still in
  `AgentState::unconfirmed`) an ack round trip after sending while deliveries to its peer
  fail (the peer is marked unavailable) is logged `RequestStalled` (`requests_stalled`,
  `SourceState::Stalled`, checkpoint format 9). It stays pending — the transport keeps
  trying, and a late `Ack` or reply counts — but no longer keeps the fact from another
  available holder: the coordination policy offers the fact to another team member as
  if it were unassigned (a hedge); the stalled peer itself is not offered again. Only a
  peer the transport cannot reach stalls a request; dropped, delayed or reordered
  messages are handed over and never stall.
- Withdrawn requests: cancelling a request the transport still holds (queued, or retried
  while its peer is unreachable) withdraws it (`Node::withdraw`, `requests_withdrawn`)
  instead of queueing a `Cancel` behind it: it is never delivered, its delivery is
  reported `Rejected(Expired)` at once — a delivery waiting out its retry backoff wakes
  for its own withdrawal (`Node::outgoing_wait`; other withdrawals do not shorten its
  wait), so a withdrawn message neither waits for its next retry nor keeps its node from
  quiescing (a rejection fails only sources that are still pending). If
  the transport had already handed the request over, its delivery report (`Accepted`
  for a cancelled request) sends the `Cancel` then. The run checklist counts a withdrawal
  as cancelled redundant work (`redundant_work_cancelled`): the work never starts. The
  unavailability marks a message's
  failed attempts set are lifted when it leaves the transport undelivered (withdrawn, or
  expired): only a successful delivery (or a Hello) clears such a mark, and with nothing
  left probing the peer a stale one kept every agent of the node from asking it again (a
  flat run livelocked until its episode timeout); the next message to a
  still-unreachable peer marks it again.
- Simulator parity (2026-10-17): `python/src/rwkv_clm_adapter/sim`, now
  `rwkv-clm-sim/15`, mirrors the worker receipt/loss rules: admission Acks for both request
  types, measured Ack/reply timers and adaptive/idle probes, Lost/Unacked/Stalled sources,
  separate failed-work versus total retry budgets, useful late replies, acknowledged
  corrections, verified-evidence reuse and queued-request withdrawal. Delegated `complete`
  flushes every unshared Finding before Result; a root holding `known_unfetched` evidence
  is not offered `complete` beside `fetch_evidence`. Peer-serving search/fetch and reply
  precedence also matches the current worker catalog. After missing/lost replies the
  policy still chooses retry, defer or complete: no recovery completion guard was added.
  `/7` adds the runtime's fallback from quick-repeat ACK cadence after a working reply,
  plus expiry at the later of last receipt + T and first receipt + 3T/2. Both timer
  arming and timeout handling use that deadline; delayed Acks do not consume the floor
  before receipt. Unanswered probes retain the ordinary silence timeout, and idle-peer
  observations can still trigger earlier probing. `/8` adds completed-lookup replay:
  resend the current verified EvidenceResponse before done status, only for the original
  request owner and current own-shard revision. Replays use ordinary lossy sends.
  Answered/cancelled-source Finding/EvidenceResponse retransmissions are stale before
  timer refresh; useful late evidence retires only pending same-fact/same-peer retries.
  Worker outgoing requests each cover one fact; independent-holder cancellation remains
  a policy choice and genuine duplicate work is still counted. `/9` preserves possibly
  delivered work after a missing Ack. The receipt-loss bound doubles per peer once per
  loss round, up to T/5; authenticated receipts reset it, and fresh RTT estimates are
  combined by max rather than multiplied. Quick/idle status probes keep their base
  round-trip cadence. Completion, explicit cancellation, removed facts and
  policy-selected redundant cancellation retire Unacked work; so does a successfully
  sent alternate-peer assignment. Same-peer retries, kept facts and independently
  acknowledged holders retain their existing ownership. Base RTT timing is unchanged.
  `/10` withdraws a still-unconfirmed admission Ack before queueing a valid ready
  Finding, EvidenceResponse or Result for its recipient/subtask/request. A refused or
  uncorrelated reply and ordinary Progress do not supersede it. Handed-over and
  unrelated/correction Acks remain unchanged; replies still use ordinary lossy sends.
  This uses the existing simulated withdrawal, not crash/replay or overlapping
  recovery-reissue modeling. `/11` retires a canceled lookup/delegation's correction
  subscription before the open-task guard, including completed requests. Match recipient,
  original request and original task; remove its shared watch, pending correction receipts
  and queued corrections, and cancel open correction checks/tools. Other subscribers and
  completed parent results remain unchanged; handed-over frames cannot be recalled.
  `/12` retains earlier ids in each correction's identical retry lineage. A matching
  older-attempt Ack must authenticate its own of/correlation, recipient and task before
  settling the current retry, clearing its receipt timers and withdrawing a queued send.
  Different revisions remain pending. Incoming identical retries share only a still-
  unconfirmed Ack matched by sender, task, original request and full correction body.
  Sharing does not restart the Ack; any delivery outcome removes its association so
  later retries can receive another ordinary lossy Ack. Light snapshots preserve this
  state; crash/replay and Rust checkpoint parity are not claimed.
  `/13` tracks the current artifact-fetch job id per agent/task/fact. Only its owned
  completion may ingest Fetched and remove the ownership. Task cancellation retires
  its fetches; authenticated corrections and dropping a fetching fact retire only
  that fact's job. Kept facts and other tasks keep their live fetches. An old completion
  cannot fill a replacement span of the same hash, finish an ABA replacement or keep
  a cancelled task busy. Obsolete queued completions are discarded before advancing
  the clock or consuming event/inference budget. Normal success/failure handling is
  unchanged, and light snapshots retain ownership and the monotone job sequence.
  `/14` bounds each simulated delay, retry-backoff and admission-link wait by the
  waiting envelope's expiry plus one millisecond. Admission remains valid throughout
  its expiry millisecond. Expiry reports one rejection, clears only that frame's
  unavailable-peer marks and releases the recipient queue. Deadline-less waits,
  explicit withdrawal, drop precedence and fixed shuffle collection windows retain
  their existing semantics. Light snapshots retain the shortened scheduled waits.
  `/15` retires a withdrawn frame's marker when its obsolete outgoing callback is
  discarded, before clock or event/inference-budget advancement. After the old queue
  drains, a later non-overlapping send of the same id is admitted normally. Original
  withdrawn frames remain suppressed, including simulated admission-link callbacks;
  another active frame keeps its own wait. Light snapshots preserve these outcomes.
  This does not model overlapping recovery reissues or durable crash/replay.
  The Rust clock term uses Tokio's millisecond timer granularity. Real transport RPC
  admission/overload waits and error/retry behavior are not simulated by this change.
  Artifact-fetch ownership is mirrored at the simulated job boundary, not the real
  RPC-stream/retry-sleep boundary. Durable correction receipt state and fetch recovery
  across crash/replay remain Rust-only; light snapshots do not establish that parity.
  The simulator has one in-process node, an integer-ms event clock and worker policies;
  it does not model Iroh/Hello propagation, crash/replay or the typed coordinator catalog
  (including alternative-member hedging of stalled work). Historical `/5` through `/13`
  datasets, trace/eval fixtures and recorded hashes remain immutable; they are not `/14` parity evidence.
  Current raw outputs and reusable rollout fingerprints carry the simulator version;
  old pools must be rebuilt in fresh directories. Historical datasets/manifests remain
  readable without relabelling, and existing model bundles are unchanged.

## Persistence and recovery (`persist.rs`, `agent.rs`, `inbox.rs`, `tools.rs`)

Per agent, under `data_dir/agents/<id>/`:

- `events.log`: append-only frames `len | blake3[..8] | postcard(LogRecord{offset, at_ms,
  event})`. The record is written **before** the event is applied and its effects run
  (write-ahead). `apply` is a pure function of (state, record): environment-dependent inputs
  of a decision (shard revision, the communication plan chosen from live descriptors) are
  resolved first and stored in the `Committed` record, and the record's `at_ms` is the
  agent clock, so replay reproduces identical state and message ids. A torn/corrupt tail is
  truncated on open. The log is never compacted (needed for replay from 0).
- `checkpoint.bin`: atomically replaced snapshot of `AgentState` (tasks, outstanding
  requests, shared-evidence records, seq/Lamport, unconfirmed sends, pending tool calls,
  processed-message-id set) + the backend `StateCheckpoint` at the same offset (tagged with
  kind and model/tokenizer/encoder/head/projection revisions). Written every
  `checkpoint_every` events and on graceful stop.
- `inbox.journal`: every admitted envelope is journaled before `Accepted` is returned;
  compacted to the unprocessed queue at each checkpoint.

Per node: `tools.ledger` (idempotency key → output), `reports.lifecycle` (report sink:
publications and invalidations, keyed; see "Report publication"), `shards.log` (document
updates), `shards.acks` (completed document-update obligations). A `reports.log` from before
report lifecycles is read as generation-0 publications and never written again.

**Document-update obligations.** A document update is durable once its `ShardUpdate` is
appended to `shards.log`; its identity is its position in that log (0-based, stable because
the log is append-only and replayed in order on restart). The owner's invalidation of the
superseded evidence (`apply_doc_update`: drop local evidence of the old version, reopen
roots, open correction tasks for every recipient) is an obligation that stays **pending**
until the owner has durably recorded the update: `Node::update_document` holds one lock over
the append, the in-memory apply and the pending entry (so identities, log order and in-memory
order agree), then sends `Control::DocumentUpdated { update, old, .. }`. The owner commits
`AgentEvent::DocumentUpdatedAt` (write-ahead, like every event) and only then reports the
obligation complete; the node appends the identity to `shards.acks` and stops tracking it.
On restart `install_shards` re-applies `shards.log` (recomputing each update's superseded
hash) and every update without a completion becomes pending again; it is redelivered, in
identity order, when its owner registers, i.e. after the owner recovered its own log. The
owner keeps the highest identity it recorded (`AgentState::doc_update_seen`, checkpoint
format 11): an update at or below it is a duplicate (or older than one already applied) and
is only re-acknowledged, never applied again, so redelivery cannot duplicate invalidations or
correction tasks or reinstall superseded evidence. Successive updates of one shard are applied
in log order; the first correction re-searches the current document, so an intermediate
version that nobody saw is never published. `Node::update_document_until` (stages `Logged`,
`Applied`) and `Node::hold_update_completions` are the fault-injection hooks the crash tests
use (`crates/swarm-core/tests/recovery.rs`); `doc_updates_redelivered` and
`doc_updates_duplicate` count redeliveries and recognised duplicates. Event logs written
before identities existed keep their old `AgentEvent::DocumentUpdated` records (still
decodable and applied as before); `shards.log`'s record format is unchanged.

Restart: open log → restore checkpoint if its kind/revisions match the backend and its offset
is covered by the log, else **refuse it and replay from offset 0** into a fresh backend
state (`checkpoint_refused` is reported) → replay remaining records (re-ingesting them;
effects suppressed) → restore the processed-id set into the inbox → re-queue journaled
envelopes not yet processed → register the agent (only now can messages arrive) → re-send
unconfirmed envelopes (same ids), re-issue unfinished tool calls and fetches, re-decide all
open tasks. Registration also redelivers the agent's pending document updates (queued behind
the recovery steps above).

### Crash / retry windows

| crash point | effect after restart | why it is safe |
|---|---|---|
| message admitted, not yet processed | re-queued from `inbox.journal` | journal written before `Accepted` |
| event logged, effects not yet run | effects re-derived by replay; sends re-sent from `unconfirmed`, tools from `pending_tools` | receivers dedup message ids; tool ledger / sink dedup keys |
| send done, delivery status not logged | re-sent | receiver answers `Duplicate` |
| tool side effect applied (sink), crash before ledger record | tool re-executed | sink dedups by idempotency key (`side_effects_suppressed`); no second current report |
| publication decided and committed, not yet applied | re-issued with its recorded generation and read set | validated again at the sink's linearization point; refused if a read changed meanwhile |
| root reopened or cancelled, retraction not yet recorded | recovery records it for roots no longer finished whose current report is older | `ReportSink::invalidate` is idempotent |
| tool output in ledger, `ToolDone` not logged | re-issued call returns the recorded output (`tools_cached`) | ledger |
| reply received for a request made before the crash | applied if its source is still pending | correlation state is in the log |
| document update appended to `shards.log`, not yet applied in memory | re-applied from `shards.log` and redelivered to the owner, which invalidates and corrects | no completion in `shards.acks`, so the obligation is pending |
| document update applied in memory, owner not yet notified | as above | as above |
| owner recorded the update, completion not yet in `shards.acks` | redelivered; the owner recognises the identity, applies nothing and re-acknowledges | `doc_update_seen` restored from the owner's log |

This is at-least-once execution of idempotent effects; nothing claims exactly-once. With
`durability = "os-buffered"` (default) records survive process crashes (kill -9), not power
loss; `durability = "fsync"` syncs every record. Metrics are per process lifetime (a
restarted node's counters start from zero); replayed events are not re-counted.

For document updates the two modes give different guarantees, because the obligation spans
three files (`shards.log`, the owner's `events.log`, `shards.acks`) written in that order:

- **Process crash, either mode** (what the crash tests exercise): every completed write
  survives, so an update in `shards.log` either has a completion, and then the owner's record
  of it exists, or it is redelivered. Owner invalidation is at-least-once and effectively
  once per identity.
- **Power loss with `fsync`**: each append is synced before the next step starts (the
  `shards.log` append before the update is applied or announced, the owner's record before
  the completion is appended), so a durable completion implies a durable owner record, and a
  durable update without one is redelivered. The same at-least-once guarantee holds, given
  that the files already exist: like every log here, a newly created file's directory entry
  is not synced.
- **Power loss with `os-buffered`**: no ordering holds across the three files. An update
  can be lost entirely (consistent), or its completion can survive while the owner's record
  is lost; the obligation is then considered done and the invalidation is lost. No
  power-loss guarantee is claimed in this mode.
### Report publication (`tools.rs`, `task.rs`, `agent.rs`)

A root's answer is the call `PublishReport { task, agent, answer, generation, reads }`,
committed with the decision that completes the task. Idempotency (the key covers the
whole call) makes replay safe; it is not a freshness guarantee, so the call also binds:

- **Read set** (`Task::read_set`): every content version the answer depends on. Per fact,
  its evidence (`EvidenceRef` source and hash) and every document of the searched shard
  that resolved one of its query placeholders (`Evidence::depends_on`, reported by
  `SearchShard` as `SearchHitsResolved`). A placeholder value taken from the task's own
  evidence is covered by that fact's read.
- **Generation**: the task's material version when the answer was decided.
- **Linearization point**: `ReportSink::publish`, called by the executor under the shards'
  read lock, validates and applies in one critical section; `Shards::update_document`
  takes the write lock, so no document update of the node interleaves. The publication
  is refused if its generation is below the task's invalidation floor or not newer than
  its newest publication, or if a read of the publishing agent's own shard no longer
  has the read version (or is gone).
- **Effect scope and freshness boundary**: validation covers the publishing agent's own
  shard. Reads of other agents' documents, on the same node or not, are recorded with the
  report, not validated: a content hash proves identity, not that the holder has not
  superseded it. Their freshness is the holder's correction. A holder that changes a
  document it gave out, or one that resolved a placeholder of it (`Shared::depends_on`),
  re-checks the fact and sends a `Correction`. The semantics are therefore the same on
  local-process and network transports. An unavailable holder sends no correction: the
  report stays current as of the last correction this node received. Local checks give
  no global freshness or serializability.
- **Stale outcome** (`ToolOutput::StalePublication { generation, changed, accepts_from }`,
  `publications_stale`): nothing is applied and nothing enters the ledger, so a re-issued
  identical call is validated again. The agent drops the evidence of each changed fact and
  of its dependents, raises the task's material to at least `accepts_from`, and decides
  again.
- **Dependents** (`Task::dependents_of`, `dependents_invalidated`): when a fact's
  evidence is dropped (its document or a placeholder source changed, or a stale
  publication) or replaced by a correction, every fact found with that fact's value is
  dropped too, transitively. Local evidence is a dependent only if the value came from
  the task (not from the shard). Remote evidence is one whenever its query needs the fact,
  because the holder does not report whether it used the payload value. Its peer becomes
  askable again as `Unresolved`. An update of a document outside these dependencies
  invalidates nothing. Each dropped fact emits `EvidenceDropped`.
- **Lifecycle** (`reports.lifecycle`, append-only, replayed on open): each publication
  carries its generation, read set and `supersedes`, the task's previous publication.
  When a root that published or was publishing is reopened (correction, change of its
  own document, changed question) or cancelled, its `Retract` effect records an
  invalidation (`ReportSink::invalidate`, `reports_retracted`). Publications of older
  generations still in flight are then refused, and the current report, if older,
  becomes `Retracted { reason }`. A later publication becomes `Current` and names its
  predecessor; a current report replaced directly becomes `Superseded { by }`. At most
  one report per task is current (`duplicate_current`). Consumers read
  `ReportSink::current` and `history`; `reports_published` still counts every applied
  publication.
- **Crash/restart**: see the table above. The retraction is an effect, which replay does
  not run, so recovery repeats it.

## Sharing one recurrent state between agents (`fork_state`; opt-in by backend)

RWKV has **no growing KV cache**: one agent's state is constant-size — for the shipped
G1j-1.5B/FLA memory, `state_nbytes` = **12 779 520 B (12.2 MiB)**: 24 layers × 32 heads × 64×64
fp32 `wkv` (12.0 MiB) plus two `(L, C)` shift vectors. N agents therefore cost N × 12.2 MiB, and
nothing grows with the context length.

A clone (`clone_self`) starts from its parent's state at the fork offset. The general path
serialises that state and its event stream and restores it under the child's id
(`checkpoint_state` + `restore_state`). `InferenceBackend::fork_state(source, child)` is the
sharing path: the backend hands the child the *same* tensors, so nothing is copied and nothing is
serialised. It is safe because `ingest` is functional — it returns new tensors, so neither agent
can see the other's later events. The runtime prefers it in `Agent::take_forks` and falls back to
checkpoint/restore for a backend that refuses (`ModelError::Unsupported`, which is also how an
older adapter's `UNKNOWN_OP` reads). The clone's trace prefix is unchanged either way.

A trial can enable it: `swarm demo local --growth` (with `--growth-max-agents` /
`--growth-max-children`), which the Harbor bridge forwards as `--ak growth=1`.

The adapter implements it as `fork_state {agent, source}`: the child gets the parent's state
tensors and (copy-on-write) its event stream, so the clone's stream is complete without copying
it. Measured on gfx1151 (12.2 MiB state, `runs/local_20261027/shared-db-e2e/state-sharing/`):
server-side **0.15 ms** for the shared fork against **20.7 ms** for checkpoint+restore
(10.67 + 10.06), client-observed 25.7 ms against 78.7 ms, with both children reading the parent's
state exactly. Counter `forks_shared`; `info.state_nbytes` reports the per-agent cost.

What is *not* shareable this way: two agents ingesting *different* events cannot share a state,
and a read is state-conditioned, so two agents with different states cannot share read features
even for the same question. What is already shared across agents, measured: the CLM candidate
embeddings (`--cache-db`, 98.1 % hits over 161 candidate embeddings in the recorded episode, 98.8 %
in the second) and read batching in one packed forward (2.3 reads per forward in the recorded
episode).

## Inference abstraction (`swarm-model`)

`InferenceBackend` (async, object safe via `async-trait`): `info`, `init_state`,
`ingest(&[IngestBatch])` (multi-agent batches; contiguous per-agent offsets), `snapshot`,
`release`, `read`, `score` (explicit `CandidateAction`s + bounded `DecisionPacket`; returns
`score` and `softmax_over_candidates`, optionally per-component scores and a fusion report
that decision traces keep), `checkpoint`/`restore` (kind + revisions + offset;
mismatch refused), `drop_state`, optional `generate`. `ActionEmbeddingCache` is keyed by
(encoder revision, head revision, blake3 of the complete candidate definition).
Every `ScoreRequest` also carries a `view` (`ScoreView`): the deciding agent, task id,
actor kind, and the role / responsibilities / holdings of itself and of every other bound
agent, sorted by agent id. These are the fields teacher-labelled views show, so a scorer
(the adapter's djev component) can render the same view at runtime; the deterministic-test
backend ignores it.

| backend | what it is | selection |
|---|---|---|
| `deterministic-test` | no ML: hash-chain + token counts as "state"; rule table over candidate kind + packet status | default |
| `reference` | real RWKV + CLM-v0.1-8B (Qwen3 encoder) via the Python adapter; CLM sees the explicit packet | `--backend reference --adapter-socket PATH` |
| `hybrid` | RWKV state → trained projection → CLM action space via the adapter | `--backend hybrid --adapter-socket PATH` (fails clearly if no projection is loaded) |

All labels (summaries, metrics, traces) use the kind the backend reports in `info()`, not
the CLI flag (an adapter running stand-ins reports `deterministic-test`).

### Learned communication hook

`InferenceBackend::score_communication(&Snapshot, &CommRequest) -> ModelResult<CommScores>`
(default `Unsupported`). The request is factorized: the decision packet, the fact it is
about (`CommTopic`), the allowed message types (`delegate`, `evidence_request`), recipient
candidates built from the sender's **current** peer descriptors (agent, role,
responsibilities, holdings, availability, load; self and already-asked peers excluded) and
payload items (the exact evidence the task holds — own verified evidence and items it was
sent with: fact, provenance label, text). The response
has four candidate-relative heads: a two-way send gate, per-type, per-recipient and
per-payload-item scores (`CandidateScore`; softmax within each head).

Communication modes (`--comm-policy`, node config `comm_policy`):
`deterministic` (rule table, default), `learned`, and `disabled` (evaluation baseline:
no peer messages, own shards only). With `learned`, when a decision chooses
`request_information`, the decision task calls `score_communication` on the same snapshot;
gate "no" → `NoSend`; else type = arg-max type head, recipients = arg-max plus near-ties
(0.25) up to the fact's `max_sources`. At commit the runtime validates the plan against
live state (recipient bound, available, not already asked; payload items held) before
logging it, so replay stays deterministic. Payload items = those with raw payload-head
score ≥ 0.0, best first, at most `max_payload_items`. The CLI probes support at start-up
and refuses to run if the backend returns `Unsupported` (no silent fallback). With the
adapter, learned communication requires `--backend hybrid`: the trained heads come with
the hybrid (Stage D) checkpoint, and `--backend reference` is refused with exactly that
message. When the adapter reports the comm checkpoint's `hedge_margin` /
`payload_threshold` (`info.hybrid.comm`), the CLI also refuses to start unless they equal
the runtime's `CommunicationPolicy` values. The
deterministic-test backend implements a labelled rule version for tests (payload item
score +1 if the query has a `{fact}` placeholder for it, else −1).

Other runtime additions used by evaluation (docs/EVALUATION.md): an inference **budget**
per node (`backend_calls + events_ingested`; agents stop deciding when it is reached,
reported as `budget_exhausted`), counters `backend_calls`, `backend_time_us`,
`invalid_actions`, `task_updates`, `facts_dropped`, and transport-layer **interventions**
(`drop`, `delay`, `shuffle`, `peer-down`) applied in the sending node's outbound worker,
seeded per message id and counted as `intervention_*`.

`swarm demo local --budget N` exposes that existing shared-node scheduling threshold;
already in-flight work can overshoot it. `--single-agent` reuses the standard scenario
merge, not a second solo implementation. The separate `tools/harbor` project runs this
same local driver as one external agent, passing its actual root answer to a separate
verifier. Task/verifier containers are network-disabled; the Rust process and Unix-socket
model adapter remain trusted host processes, not sandboxed task code (docs/EVALUATION.md).

### Liveness under fallible scorers (`agent.rs`, `policy/decision.rs`)

A scorer, especially an untrained learned one, may pick a bad but offered action. The
runtime keeps every open task moving:

- **Candidates.** `wait` ("do nothing until a new event arrives") is offered only while
  the task has pending work: a running local search, an outstanding peer request (which
  ends in a reply or a request timeout), or an artifact fetch. `defer` is always offered.
  `complete` is offered whenever no work is pending.
- **Invariant.** Every open task always has at least one of: pending work, a queued or
  running decision, or a scheduled one. After each loop turn the agent checks its open
  tasks. A task that has none of these gets a re-decision after the backoff delay. That
  happens when its last committed choice was a no-op (e.g. `wait`) or was rejected at
  validation (`invalid_actions`). The re-decision is counted in `liveness_redecisions`
  and traced as `liveness_redecision`.
- **Backoff.** When a task makes no progress it is re-decided after
  `50 ms · 2^streak`, capped at 2 s. This covers a `defer` choice, a failed decision (a
  backend error, a score vector whose indices do not name the candidates, a panicking
  decision task) and a liveness re-decision. The streak is per task and resets when the
  task changes (any material event). A scorer that always picks a no-op therefore
  decides each task about 5 times in its first 1.5 s and then every 2 s, never in a
  tight loop. Episodes end by completion, budget or timeout.
- **Committed no-ops are not changes.** A `request_information` whose plan is "don't
  send" marks the fact `remote_exhausted` and re-decides the task only the first time. A
  repeat (e.g. the learned gate saying no while a hedged local search still runs, so the
  candidate stays offered) changes nothing and triggers no immediate re-decision: the
  task waits for its pending work, or falls to the liveness backoff. (The models simulator
  found the spin this prevents: tens of thousands of decisions per second in learned mode
  under `peer-down`.)
- This scheduling is live-only (not logged), like `defer` timers today. Replay therefore
  stays deterministic, and recovery re-decides all open tasks. When the inference budget
  is exhausted, nothing is scheduled.
- **Score validation.** A score vector must name every candidate once, in order, with
  finite scores and softmax values (both in the adapter client and in the decision
  policy); anything else is a failed decision (backoff), never a choice.

### Model ingestion and backend faults (`agent.rs`, `node.rs`)

- **Non-blocking.** Committed events are queued per agent and sent to the node's
  cross-agent ingest batcher as one in-flight batch per agent, so they reach the backend
  in offset order. The agent loop never waits for the backend: ingestion results, and the
  snapshot and scoring of decisions, arrive as task completions. A decision is started
  only once ingestion has caught up, i.e. every committed event is confirmed in the
  backend state. Periodic checkpoints also wait for this, because the backend checkpoint
  must be at the runtime state's offset.
- **Never drop events.** One model `ingest` call is bounded by `ingest_timeout`
  (`NodeConfig`, default 60 s; node TOML `ingest_timeout_ms`). A failed or timed-out batch
  goes back to the front of the queue. It is re-sent with the same offsets after a backoff
  of `50 ms · 2^n`, capped at 2 s (`ingest_failures`, trace `ingest_failed`). Only events
  the backend confirmed are traced as `ingest` records.
- **Resynchronisation.** When the backend answers with an offset gap it reports its next
  offset `expected`:
  - If `expected` is ahead of what was sent (e.g. an ingest that timed out after the
    backend applied it), the backend already holds those events, and they are dropped
    locally.
  - If `expected` is behind, the backend lost events it had acknowledged. They are
    re-rendered from the durable event log (`events.log`) and sent again.
  Each resync counts in `model_state_resyncs` and is traced as `model_state_resync`
  (`dropped_applied` / `reingested_from_log`). A repeated resync without a successful
  ingest in between backs off.
- **Unhealthy.** If the model state cannot be brought back in step with the log, the
  agent's model state becomes unhealthy (`model_state_unhealthy`, trace
  `model_state_unhealthy`) and the agent stops deciding and ingesting. This happens when
  there is no durable log, the backend is ahead of the log, or the backend has no state
  for the agent.
- **Lost backend.** `ModelError::ConnectionLost` is fatal. It is what the adapter client
  returns once the adapter closed or broke its connection. The node records the first
  reason (`backend_connection_lost`), and no agent decides or ingests after that.
- **Fail fast.** The driver (and therefore `eval`, the demos and `demo controller`) ends
  the run with an error as soon as a node reports `backend_connection_lost` or
  `model_state_unhealthy`. In eval that error lands in the record's `error` field; the run
  does not continue to its timeout.
- **Adapter client.** Complete request frames go through a writer task, so a cancelled
  call never leaves a partial frame on the stream. The per-call timeout covers enqueueing
  and waiting for the response. Every score and comm response must carry the revisions
  read at connect: a projection or communication policy reloaded on the adapter
  afterwards makes scoring fail rather than mislabel. `AGENT_EXISTS` (the agent is owned
  by another live runtime connection) maps to a backend error.

### Decision packet and action catalog (scorer contract)

Action kinds (`swarm_model::catalog`): `wait`, `defer`, `search_local{fact,topic}`,
`request_information{fact,topic}`, `fetch_evidence{fact,topic}`,
`share_finding{fact,topic}`, `cancel_redundant{fact,topic}`, `complete`, and the
coordination kinds `assign_fact`, `reassign_fact`, `assign_subtask`, `ask_status`,
`aggregate` (coordinator actors only; args in "Roles and hierarchy"). Each candidate
carries a natural-language `description` (what CLM's encoder embeds). Packet facts:
`task.origin` (`root|delegated|lookup|correction`), `task.ready` (`true|false`),
`agent.holdings` (comma list), `memory` (read summary), and `fact.<key>` = one of `known`,
`fetching`, `known_unfetched`, `searching_local`, `waiting_remote`, `not_found_local`,
`unavailable`, `missing`. `evidence` holds exact fetched text with its provenance label.
Payload items a task was sent with add `fact.<key> = known` (+ their text in `evidence`).
Coordinated tasks add `agent.actor = coordinator`, `team` (comma list
`<agent>:<available|unavailable>:load<N>`, ≤ 24 members) and per fact with sources
`assign.<key>` (comma list `<agent> <state>[ <age>ms][ status: <note>]`, states `sent`,
`acked`, `answered`, `not_found`, `unresolved`, `cancelled`, `failed`); worker packets are
unchanged.
`search_local`/`request_information` candidates of facts with placeholders carry the arg
`needs` (comma list of fact keys).
Full decision records are exported as traces (docs/TRACE_FORMAT.md).

### Sensorium (`sensorium.rs`, `agent.rs`; opt-in)

A bounded `self.*` block of structured self-state in every decision packet (design:
MODEL_NOTES §16). Node config `sensorium = true` (TOML), `RunConfig`/`ClusterConfig`
`sensorium`, eval condition suffix `+sensorium`. **Off by default: packets are exactly
the base packet.** No model calls.

| key | value |
|---|---|
| `self.task_age_ms` | agent clock now − the task's first event |
| `self.since_progress_ms` | now − the task's last material event (`Task::material` changed) |
| `self.noop_streak` | `N (defer d, wait w, invalid i)`: committed choices since the last material event that changed nothing |
| `self.redecisions` | `liveness L, backoff B`: liveness re-decisions since progress, backoff exponent |
| `self.requests` | `P pending: <agent> <sent\|acked> <age>ms [status '<note>']; …; settled answered a, not_found n, unresolved u, …` (≤ 4 listed) |
| `self.failures` | `last 30s: timeout t, rejected r, invalid i, unresolved u` |
| `self.budget` | `inference <left\|unlimited>[, growth agents A, children C]` |
| `self.children` | `<id>:<available\|unavailable\|retired>:load<N>,…` (only with children, ≤ 8) |
| `self.success` | `last 20: k/n tasks completed; all K/N` |
| `self.kinds` | top kinds: `<kind> <chosen> (invalid i, tasks ok o/c)` (≥ 1 committed choice) |
| `self.novelty` | `1 − max keyword Jaccard` of the question against past task questions, `(vs n past tasks)` |

- **History-backed vitals** (`AgentState::vitals`, checkpoint format 6): folded from
  every applied event with the event's logged clock (live and replay alike), so they are
  a pure function of the log prefix and survive restarts: per-task clocks and no-op
  streaks, the failure ring, closed-task outcomes, per-kind stats, past question keywords.
- **Live-only inputs** (agent clock at decision time, backoff streak, liveness
  re-decisions, budgets, children's health/load) are captured when the decision is
  scheduled, logged in the `Committed` record (`context.sensed`) and traced
  (`decision.sensorium`). The block re-renders exactly as
  `sensorium::facts(replay(log[..sensed.offset]).vitals, task, sensed)` (test
  `sensorium_and_cases_replay_from_the_log`).
- `AgentEvent::Committed` gained `context: Option<Box<DecisionContext>>` (`None` when
  both parts are off). This is the durable log, not a wire type, so the protocol version is
  unchanged. Event logs written by earlier builds do not decode; recover those with the
  build that wrote them.
- ≤ 1 KiB (each value ≤ 200 B), appended after the base facts and within the backend's
  `max_packet_bytes` (`policy::decision::augment`); a fact that does not fit is left out.
- The deterministic-test rule table ignores `self.*` keys (it reads `fact.*`,
  `task.ready`, `agent.holdings` only): rescoring with the block stripped gives identical
  scores.

### Case memory (`cases.rs`; opt-in)

Problem–solution–outcome cases from past episodes, retrieved into the packet as evidence
(design: MODEL_NOTES §16).

- **Store** = directory: `manifest.json` (`format`, `split`, `privacy`, `derived_from`,
  `note`), `cases.jsonl` and `usage.jsonl`, both append-only (no line is ever
  rewritten). Case: `{format, id, problem {actor, question, facts (fact.* → state), team,
  offered kinds, topics}, solution {kind, args}, outcome {task_success, episode_success,
  decisions, noops, timeouts, episode_elapsed_ms}, provenance {run, episode, condition,
  agent, task, policy_sha, split, label_class, source}, reflection}`. Usage rows:
  `{"kind": "retrieval", case, run, split, agent, task, offset, digest}` (appended by the
  runtime at commit) and `{"kind": "outcome", case, run, split, agent, task, success}`
  (appended by the archivist).
- **Archivist** (`swarm cases build --run DIR... --store S --split train [--policy-sha X]
  [--teacher-labels F...]`, offline, after episodes): reads each run's `outcome.json`
  (episode success, traces) or else `traces/**/…trace.jsonl`. Per agent task,
  consecutive committed decisions in the same situation (fact states + offered kinds)
  make one case (≤ 8 per task). The solution is the first executed non-no-op choice, else
  the no-op. The outcome is the task's `task_completed` status plus episode success. It
  adds a deterministic reflection ("deferred 3x, chose assign_fact, request timed out 1x,
  task completed"). It also appends one usage `outcome` row per case retrieved by a
  committed decision. Teacher labels (teach aggregate rows) become cases
  (`label_class` = label source) only for simulator points of the store's split.
  Idempotent: case ids hash (run, trace, agent, task, group), and existing ids or outcome
  keys are skipped. Episodes or trace paths naming noble/selflearn are refused.
- **Retrieval** (`--case-memory PATH`, eval condition suffix `+cases`, node TOML
  `[case_memory] path, run_split, run`): the store is opened once per run (a snapshot).
  Only a `train` manifest is accepted, and non-train cases are skipped. The query is the
  packet's `fact.*` states, question, actor, offered kinds and topics. Candidates are the
  cases whose solution kind is offered and that have some index or field relevance.
  Score = renormalised Springdrift fusion without the semantic signal: (0.25·index BM25
  (normalised to the best) + 0.10·fields (Jaccard of key=state pairs and of the state
  multiset) + 0.05·recency (store order) + 0.10·domain (actor, offered-kind Jaccard, shared
  topic) + 0.10·utility) / 0.60. Utility = (successes + 1)/(retrievals + 2), counted from
  `train` usage rows only. The top K ≤ 4 (ties by id) become evidence snippets `case:<id>`
  = `case <id>: in a similar situation, <kind>(fact=…) -> task solved, episode solved
  (<reflection>) (utility u over n)` (≤ 240 B each), after the sensorium and within
  `max_packet_bytes`.
- **Replay:** the store digest (blake3 of `cases.jsonl` + the train usage rows) and the
  placed hits (ids, scores) are logged in `Committed.context.cases` and traced
  (`decision.cases`). With the store at that digest, `store.render(id)` reproduces the
  packet's case evidence. Test-split usage rows change neither the digest nor utility.
- **Housekeeping** (`swarm cases housekeep --store S --out S2 [--min-retrievals 8
  --min-utility 0.2]`) writes a new store (`derived_from` = source digest): exact
  duplicates (same problem and solution) are merged to the first, and cases whose train
  utility is below the threshold after ≥ n retrievals are pruned. The source is never
  touched.
- `swarm cases stats --store S`: counts by solution kind, label class, split, retrievals
  by split, the digest.
- **Semantic signal (absent):** planned via the adapter's Qwen3 embeddings of the problem
  text (weight 0.40), cached by store digest (MODEL_NOTES §16).
- **Source-bound memory boundary:** the legacy case store above remains opt-in
  and is **not** an authorization source; its manifest, trace events, teacher
  labels and case digest cannot mint a source-memory grant. Source-bound memory
  is a separate, opt-in path (below) whose authority is an independent local
  service process reached only over a Unix-domain socket. Nothing from that
  service is compiled or linked into this `MIT OR Apache-2.0` workspace; the
  client in `crates/swarm-core/src/source_memory.rs` is specified solely by the
  wire contract below. A source-memory reader and the case store are mutually
  exclusive in one decision (`InvalidRequest`: "source-bound memory cannot be
  mixed with ungranted case stores").

### Source-bound memory wire protocol (`source_memory.rs`; opt-in)

This is the complete, standalone contract between the `swarm` client and a
source-bound memory service. Any service implementing it (an independent
implementation is welcome) is interchangeable; the client depends on nothing
else.

**Transport and framing.**

- One Unix-domain stream socket (path supplied by the operator, e.g.
  `--service DIR/case-memory.sock`). One request per connection: connect, write
  one request frame, read one response frame, close.
- Frame = 4-byte **big-endian** unsigned length `N`, then `N` bytes of UTF-8
  JSON (one object). Requests and responses are each limited to
  `MAX_FRAME = 8 MiB`; the client refuses to send a larger request and rejects a
  response with `N = 0` or `N > 8 MiB` before allocating.
- Client socket read and write timeouts are **5 s** each; a timeout, short read,
  connect failure or non-JSON body is an error. There are no retries.
- Each request carries `"op"`. Every response is a JSON object with boolean
  `"ok"`; any response without `"ok": true` is a rejection (the client does not
  interpret error payloads). The service is expected to authenticate the peer
  (e.g. by Unix peer credentials) in addition to the per-op checks below.

**Identifiers.**

| Name | Format |
|---|---|
| `owner_key` | 32-byte creator (issuer) secret, sent as 64 lowercase hex chars. The CLI reads it from `issuer.key` in the socket's directory. |
| digest (`epoch`, `capability`, `receipt`) | exactly 64 ASCII hex chars (256-bit) |
| registered UID | `train-` + 64 hex chars, minted by the service, never by the caller |
| task / principal | opaque strings (swarm task id, agent id) |

**Operations** (all except `query` require `owner_key`; each owner op returns at
least `{"ok": true, "epoch": <digest>}`, a new immutable epoch):

| `op` | Request fields | Response fields (besides `ok`, `epoch`) | Service obligations |
|---|---|---|---|
| `register_generator` | `owner_key`, `artifact_path` (UTF-8 path of the pinned generator executable), `source_path` (UTF-8 path of the reviewed generator source), `seed_first`, `seed_last` (u64, inclusive schedule) | — | Record a one-time immutable synthetic-TRAIN generator manifest (observed source hash, pinned executable hash, seed schedule). An exact repeat does not widen it. |
| `register_plan` | `owner_key`, `scenario_json` (canonical scenario), `task_prefix` (may be `""`) | `uid` (registered UID) | Re-run the pinned generator within the schedule, compare the entire canonical scenario byte-for-byte, and only then mint a `train-` UID **before** execution. Caller-asserted split/privacy/rights grant nothing. |
| `append_run` | `owner_key`, `uid`, `trace` (full observed root trace), `summary_json` (run summary) | — | Complete an already-registered plan from observed outcomes only (never from a store or a caller label). |
| `supersede` | `owner_key`, `prior: {uid, task}`, `replacement: {uid, task}` | — | Accept only a later observed completed answer to the same question/agent; withdraw the prior source from all future queries; historical receipts stay immutable. |
| `authorize_target` | `owner_key`, `source_uid`, `target_uid`, `links: [{source_task, target_task}, …]` (non-empty) | `capabilities: [{principal, target_uid, target_task, source_uid, source_task, capability}, …]` | Check task ownership, registration order, scenario/question disjointness and actual source completion; issue one grant per link. |
| `query` | `principal`, `target_uid`, `target_task`, `source_uid`, `source_task`, `epoch`, `capability` | `source_uid`, `receipt` (digest), `episode: {task, agent, answer, correct}` | Recheck current grants, withdrawals, revocations and expiry; on success record an immutable read receipt and reveal exactly one prior source episode. |

**Client-side validation** (any failure is an error; nothing is retried or
substituted):

- `epoch` must be a digest on every success; `register_plan`'s `uid` must be a
  registered UID; `append_run` and `authorize_target` refuse non-registered
  UIDs, and `authorize_target` requires `source_uid != target_uid` and at least
  one link.
- `capabilities` is decoded strictly (unknown fields rejected). Its length must
  equal the number of links; each grant must have a digest `capability`, the
  requested `source_uid`/`target_uid`, `source_task != target_task`, match one
  requested link, and be unique per `(principal, target_task)`.
- `query` is sent only for a `(principal, target_task)` the client holds a grant
  for. The response must echo the client's `epoch` and the grant's
  `source_uid`, carry a digest `receipt`, and `episode` (strict decoding) must
  have `task == source_task`, `agent == principal`, `task != target_task`, and
  a non-empty `answer` of at most 4096 bytes.
- Grants issued separately for different target tasks of the same socket and
  target UID may be combined under the newest epoch; duplicates are rejected.

**Runtime use.** Only root tasks query (`policy/decision.rs`), on a blocking
worker. Any failure surfaces as `ModelError::Backend("source-bound memory
unavailable for assigned target task")`: non-root tasks lack a grant;
withdrawn, superseded, revoked, expired or cross-task reads fail closed, with no
fallback to the legacy store. A successful read appends one evidence snippet
with reference
`source:<epoch>:<source-uid>:<source-task>:target:<target-uid>:<target-task>:receipt:<receipt>`
and text `Earlier independent TRAIN answer=<a>; observed correctness=<b>;
source task=<t>` (capped at 240 B); if the packet then exceeds
`max_packet_bytes` the decision fails with `LimitExceeded`. `Debug` output of a
reader shows the socket, target UID, epoch and grant count only, never
capabilities.

**Synthetic disjoint source smoke (research, not release).** With a service
listening on a new private repository directory, run `swarm cases source-run
--service PRIVATE_REPOSITORY/case-memory.sock --generator-source
PATH_TO_REVIEWED_RWKV_SWARM_CORE_SCENARIO_RS --out NEW_PRIVATE_OUTPUT
--correction-seed 8`. The running CLI executable is the pinned generator
artifact. The default seed schedule `0..=1,000,000` may be narrowed with
`--seed-first/--seed-last` (seeds 7–10 must be included for this example);
`--source-seed` (7), `--target-seed` (9) and `--later-seed` (10) pick the
generations, and `--correction-seed` is used only when a real later
same-question outcome differs. Sequence: complete source seed 7 (Osprey);
register target seed 9 (Plover) and link each assigned source task to a later
target task; run memory-off and memory-on target controls on the same target
UID, appending neither outcome until both finish; a separate completed seed-8
Osprey run supersedes the old source; a later seed-10 Heron target reads the
corrected seed-8 source for a0 and the seed-9 source for a1. Four demonstration
seeds, correct booleans or a successful read demonstrate **no** memory benefit,
independent model gain, external or private source rights, a source-bound full
shell gate, or a reproducible source-to-binary build.

## Task environments (`environment.rs`, `agent.rs`, `policy/decision.rs`; opt-in)

The swarm decides; the environment acts. A node configured with a
`CommandEnvironment` gains one more candidate action, `run_command`, and nothing else
changes: scoring, ranking, arbitration, packets and probes are the ones every other
action uses.

Shape of one step:

1. A root task is assigned and the runtime asks the environment for candidates
   (`propose`, one request in flight per task, root tasks only — a peer-serving
   `lookup`/`delegated`/`correction` subtask never asks, because the environment
   belongs to the workload task).
2. The reply is committed as `AgentEvent::Proposed` and offers one `run_command`
   candidate per proposal, the exact `{proposal id, command}` in `args`; `complete` is
   withheld while proposals live or while the environment has not answered for this
   step (`Task::awaiting_environment`).
3. If `run_command` wins, the runtime validates the pair against the task's **live**
   proposals (the environment's text unchanged, the id still offered) and executes it as
   `ToolCall::RunCommand { task, command, proposal, step }`. The runtime never invents a
   command and never edits one.
4. `ToolOutput::CommandRan` records the observation (stdout, stderr, exit code,
   timeout/truncation flags; bounded by `Limits::max_observations` and the task's
   `max_command_output_bytes` per stream), emits `command_ran`, and asks the
   environment again for the following step. An empty proposal list means the
   environment considers the task over; the task can then complete as usual.

The **slice invariant** (adopted 2026-10-28 from the design Infinity describes, docs/RESULTS.md
§ "Slice invariant") is what makes the step bounded:

1. **At most one environment request in flight per task**, and **no overlap**: the next
   request starts only after the previous reply (or its deadline) committed. Tasks differ
   freely — the bound is per task, not per node.
2. **No wait on anything of unbounded duration.** One proposal reply is bounded by
   `Node::environment_timeout` (default 30 s; `RunConfig`/`LaunchSpec`/`ClusterConfig`
   `environment_timeout`). A silent or hung environment settles the step as
   `AgentEvent::Proposed { proposals: [], error }` — counted as a proposal failure,
   committed, replay-exact — and the task goes on to its own answer. The socket transport's
   `environment_timeout_ms` is noticed first when it is shorter; the runtime's bound is the
   contract for *every* implementation.
3. Therefore an agent waiting on the container holds no compute, and its whole state is its
   committed journal: the reply can arrive on any later tick, or after a restart.

Semantics:

- **The step number is a committed counter**, `Task::commands_run` (incremented with
  every recorded observation, including one settled as interrupted by a restart), not the
  length of the bounded observation window. Otherwise, once `max_observations` filled, a
  rerun of the same command would look like a replay of the last step, would be served
  from the ledger, and would never reach the container again — exactly what an agent does
  after it applies a fix and reruns the tests.
- **At most once, step-scoped.** The idempotency ledger keys a command by
  `(task, command, proposal, step)`, so the same text later is a *new* command
  (the environment may legitimately want it re-run) while the same step replayed is
  served from the ledger. Recovery never re-runs a command: a `RunCommand` interrupted
  by a restart is recorded as an interrupted observation, and the environment keeps its
  own `(task, step)` record for the window where the runtime died after sending `run`
  but before its reply (`EnvironmentServer.served` in the Harbor bridge, `replayed: true`).
- **Completion never races a proposal.** `awaiting_environment` is committed state
  (set when the runtime asks, cleared when the reply commits, set again when a command
  starts and when its observation lands), so replay rebuilds it exactly and no
  decision can finish a root task while the environment might still offer a step.
  Because a live proposal withholds completion, the runtime also **bounds how long it may go
  unselected**: after `max_proposal_idle` decisions without choosing `run_command` (default 3,
  `--max-proposal-idle`) the offers are dropped, the counter `Task::proposal_idle` commits the
  count, and the task may complete. Without that bound a head that prefers `defer`/`wait` — the
  measured behaviour of the real hybrid head — runs forever (measured: 568 decisions, 600 s
  timeout); with it the same episodes finish (docs/RESULTS.md).
- **Bounded.** `max_command_bytes` (2048) per command, `max_proposals` (8) per step,
  `max_command_output_bytes` (4096) per stream kept by the runtime, reply size bound on
  the wire (`DEFAULT_MAX_REPLY_BYTES`, 256 KiB), per-op environment deadline
  (`--environment-timeout-ms`). A refused, oversized, malformed or silent reply commits
  `Proposed { error }` with no candidates and counts `CommandsProposalFailures`; the
  episode goes on without the environment.
- **Admission of each proposal** (`apply_proposed`): a proposal becomes a candidate only if
  its id has the documented format `[A-Za-z0-9._:-]{1,64}`, its id is new in the reply, its
  text is non-empty and within `max_command_bytes`, it is a command or a statement but not
  both, and the run can execute it (an environment for a command, the shared database for a
  statement). Others are dropped silently, and the first `max_proposals` admissible ones are
  kept in the order given (`tests/proposal_admission.rs`).
- **Commands are not cancellable** the way fetches are: once handed to the environment
  the runtime records its result rather than aborting it, so a command's effect on the
  task is never hidden from the ledger.
- **A postponement is only offered when a later evaluation could differ.** Two conditions, both
  measured with the real head: a live proposal withdraws `defer`/`wait` for *every* role (a
  delegating coordinator includes, since a proposal is the information a deferral would wait for),
  and with nothing pending — no search, no request, no fetch, no environment reply, no proposals —
  a task offers neither, because the only remaining step is to act. Without them the real head
  deferred 531 of 540 decisions and never ran a command, then (after the first fix) deferred 282
  times as a coordinator and 239 times as an idle worker (docs/RESULTS.md). The ablation
  (`DecisionPolicy::defer_while_proposal_live`) restores the old behaviour.
- **Who executes.** A coordinating agent that delegates has no shard of its own and is offered
  no container command (`DecisionPolicy::commands_for_coordinators`, default off): its step is
  to assign, monitor and aggregate, while its workers run the workload. A coordinator that does
  hold a shard keeps the commands. Measured on the Terminal-Bench decomposition: the rule
  removes the coordinator's duplicated commands (19 → 0 in chess-best-move, 237 → 199 overall)
  with the same score (docs/RESULTS.md, "Collaboration in the benchmark arms").
- **Proposer neutrality.** The environment (not the runtime, not the scorer) decides
  what may be proposed, so what a run *measures* is proposal *selection*. Scripted or
  solution-derived proposers are plumbing smokes and are labelled as such
  (docs/RESULTS.md); no capability claim comes from them.

Metrics: `decided.run_command`, `commands_proposed`, `commands_proposal_failures`,
`commands_ran`, `commands_failed` (the executor), `commands_replayed` (stale step).
Trace events: `command_proposed`, `command_ran` (docs/TRACE_FORMAT.md).

Three instruction-derived signals the bridge can add to a propose, each opt-in per arm and declared
from the task instruction, never from a verifier test (docs/RESULTS.md, 2026-10-31):

| module | signal | shape |
|---|---|---|
| `deliverable.py` | `teacher_deliverable_checks`: `path|regex|message` | the artifact is inspected on every propose; an unmet named component becomes an observation |
| `probes.py` | `teacher_probes`: `name|command` | an executable acceptance test runs after every propose; a failure becomes an observation carrying its own output |
| `candidates.py` | `teacher_candidates` + `teacher_candidate_accept` | the harness runs each candidate proposal in a *branch* of the environment and keeps the first the acceptance test accepts. Needs a `TrialIsolation` contract: with none wired, nothing runs against live state and the step proceeds with the first proposal (issue #47 — running a candidate live made every step execute its command twice) |

What each measured, so the next arm starts from facts rather than from optimism: component
observation closed a compliance gap once in three (`large-scale-text-editing`'s exit line), a
per-step diff probe was negative and once cost the episode its verifier budget, and candidate search
held `query-optimize`'s score at 4.33 while spending 99 k teacher tokens instead of 565 k. A check
regex is an instrument: declare it from the artifact's own form, or three quarters of the signal is
false noise (both mistakes are recorded in docs/RESULTS.md).

Wire: one JSON object per line over a Unix domain socket, one connection per op. A
`propose` request carries the task id, question, current observations and `max`; the
reply is `{"proposals": [...]}`. A `run` request carries task, `step` and the exact
command; the reply is `{"stdout", "stderr", "exit_code", "timed_out", "truncated"}`.
`crates/swarm-core/tests/environment.rs` tests the whole path with `ScriptedEnvironment`
and the control (no environment: no candidates, unchanged answers); the Harbor bridge
that serves it in a real task container is `tools/harbor/src/rwkv_clm_harbor/terminal.py`
(docs/HARBOR_TERMINAL.md).

## Shared database (`shared_db.rs`; opt-in)

The swarm's durable state is per agent (`agents/<id>/events.log`) and per shard
(documents). Neither is a place one agent can leave something for another to *find*. A node
configured with a `SharedDb` (`swarm demo local --shared-db PATH`, `NodeFileConfig.shared_db`,
`RunConfig`/`LaunchSpec`/`ClusterConfig` `shared_db`) gains exactly one more thing: **one
SQLite file every agent of the run reads and writes**. The file is the *node's*: every agent
hosted by that node sees the same one, and a run whose nodes share a filesystem (a controller
over one host, or a demo) has one file for the whole swarm.

Two ways to reach it, both real:

1. **Through the runtime, as a proposal.** A proposing environment may answer with
   `{"proposals": [{"id": "n1", "sql": "INSERT …"}]}` instead of a shell command (at most
   one of `command` and `sql` per proposal). The runtime offers it as the same
   `run_command` action kind — no new trained kind — with the statement's text as the
   candidate's `command` argument, validates the pair against the task's live proposals
   like any command, and then **executes it itself** as
   `ToolCall::RunSql { task, agent, statement, proposal, step }`. The result becomes
   `ToolOutput::SqlRan { columns, rows, rows_returned, rows_changed, truncated,
   elapsed_us }` and then the task's observation (`$ sql: …` in `Observation::describe`),
   so the environment's next `propose` request carries the rows and can plan over them.
   A statement the whitelist refuses is `ToolOutput::SqlRejected`: the step is consumed
   and the agent sees why, exactly like a command that refused to start.
2. **Through the file, as a shell command.** The same path is handed to the task
   environment, so a sandboxed agent that can run `sqlite3` reads and writes the same
   rows. WAL plus a 5 s busy timeout means the runtime's connection and a `sqlite3`
   writer coexist instead of failing each other.

Guards and bounds (all of them deliberate):

- **One statement per proposal**, from a keyword whitelist
  (`SELECT/WITH/INSERT/REPLACE/UPDATE/DELETE/CREATE/DROP/ALTER/BEGIN/COMMIT/ROLLBACK/EXPLAIN/ANALYZE`),
  and `ATTACH`, `DETACH`, `PRAGMA`, `LOAD_EXTENSION`, `VACUUM INTO` are refused: a
  statement cannot reach outside the shared file or change the file's behaviour for
  every agent. A rejected statement never reaches SQLite and is not logged.
- **One writer connection** behind one mutex, calls off the async thread: agents'
  statements serialize, and one statement outliving `DEFAULT_DB_TIMEOUT` (10 s) reports
  a timeout rather than retrying (SQLite cannot cancel mid-statement).
- **Bounded results**: `max_db_rows` (128) and `max_db_bytes` (8 KiB) per statement,
  `max_db_statement_bytes` (4 KiB) per statement; `rows_returned` still reports the real
  count, so a truncated read is visible rather than silently short.
- **Attribution in the file**: every executed statement appends to `swarm_log` (agent,
  task, step, statement, rows, elapsed, at_ms). With many agents writing, the file says
  who wrote what without consulting the runtime's trace.
- **Seeded schema**: `notes (agent, task, key, value, step, at_ms)` with the agent as
  part of the key, plus that log. Agents may add their own tables.
- **Ownership on the runtime's path**: a statement the runtime executes for an agent may
  insert, change or delete only that agent's `notes` rows, so it cannot forge another
  agent's note or `claim:` row. It cannot drop or alter `notes` or `swarm_log`, cannot
  write `swarm_log`, and cannot touch the TEMP schema. A refusal is `SqlRejected` with the
  reason, changes nothing and is not logged.
  - Mechanism: TEMP triggers that compare each row's `agent` with the executing agent
    (`swarm_agent()`), plus an authorizer active only for agent statements. Both live on the
    runtime's own connection.
  - A shell `sqlite3` writer in the same file is therefore **not** subject to the guard.
  - Tests: `shared_db.rs`, `an_agent_writes_only_its_own_notes_rows` and
    `the_runtime_tables_and_the_guard_are_out_of_an_agents_reach`.

Replay: the *record* of a statement (its bounded result and the fact it ran) is journaled
like a command's, and a recorded step is never executed twice — a `RunSql` interrupted by
a restart is settled as an interrupted observation, never re-run (an insert applied twice
would be a real defect). The database's *contents* are external state, so they are outside
replay-exactness: two runs with identical traces can differ only if an outside writer (a
shell `sqlite3`) touched the file. That is the same contract as the task environment.

**Not wired yet:** a Harbor task container has its own filesystem, so a container agent
cannot see a host-side file. The terminal bridge therefore does not hand the DB into the
container; a bind mount (or a DB created *inside* the container with the runtime's `sql`
ops proxied through the environment) is the next step for that path. Until then the shared
DB is a facility of runs whose environment lives on the same filesystem (the local
harness, and a `SocketEnvironment` daemon on the node's host).

**What the head can condition on** (`--packet-notes`, node config `packet_notes`; off by
default). A step's observation (`$ sql: …`) is where *the environment* reads rows; the RWKV
head's read input is the decision packet, and without this flag no row ever reached it. With
the flag on, every decision packet of the node carries up to `max_packet_notes` (8) rows the
database gave **any agent of this node**, as facts `note.<agent>/<task>.<key>` = value: rows
the runtime read back from committed `SqlRan` results in the seeded `notes` shape
(`agent, task, key, value`). A write reaches the digest when its statement asks for the row
back (`INSERT … RETURNING agent, task, key, value`) — the digest carries what the runtime
*read*, never a live query, so a packet is still rebuilt exactly on replay. Newest win,
deduplicated by (agent, task, key), oldest evicted; measured cost in docs/RESULTS.md
(+8 % trace bytes, same decisions and correctness on the scripted arm).

**Claim liveness by retraction** (the syndicated-actor model, with the journal this runtime already
keeps). A claim is *retracted* the moment its claimant stops being an agent of the node: when an
agent is removed (retirement, crash cleanup, `clone_self`'s parent ending), every
`claim:<fact>` row it asserted is dropped from the digest (`Node::retract_claims_of`), so peers stop
withholding the fetch at once instead of waiting out `--claim-ttl-ms`. The digest is a live
derivative of committed events, so the retraction happens at the same point on replay. The TTL
remains as the backstop for a *lost* retraction (a peer on another node, where this node never saw
the retirement); liveness is per node, which is also where a claim row is known.

**Claims rule** (`--claims` with `--packet-notes`, default off). While a peer's row
`claim:<fact>` = `<agent>:<at_ms>` is in the packet digest and younger than `--claim-ttl-ms`
(default 30 s), the policy offers neither `fetch_evidence` nor `request_information` for that
fact: the claim announces the work. `ClaimsRule` lives in `policy::decision`, is plain-data
(serde) so a deploy spec can carry it, and reads only journaled packet rows plus the agent's
clock — replay reproduces the candidate set exactly. Tests:
`crates/swarm-core/tests/shared_db.rs::a_fresh_claim_withdraws_a_peers_fetch_and_request`.

In a **Harbor task container** the file is not shared: the bridge copies a consistent snapshot
into `/tmp/swarm-shared.sqlite` before each container command and copies the container's
version back after, but only when the host did not change in the same window (host
authoritative; a double change is reported in the step's stderr, never merged). Every
push/pull is recorded in `shared_db_syncs` in the trial receipt.

Metrics: `sql_statements`, `sql_ok`, `sql_rejected`, `sql_failed`, `sql_truncated`,
`sql_rows`, `packet_notes` (rows placed); a refused candidate never becomes a decided action (the runtime does not offer
what it cannot execute: `apply_proposed` drops a `sql` proposal when the node has no
database, and a shell proposal when it has no environment).
Trace events: `sql_ran` (statement, rows returned/changed, truncated, elapsed).
Tests: `crates/swarm-core/tests/shared_db.rs` (two agents leave notes for each other through
the runtime; a node without a database never runs a statement) and the module's unit tests
(the whitelist, bounded results, 24 concurrent writers, a shell writer in the same file).

## CLI and configuration

| command | what |
|---|---|
| `swarm demo local --agents N [--backend ...] [--events-jsonl F] [--metrics-json F] [--timeout-ms T]` | all agents in one process (irpc local) |
| `swarm keygen --out F` | secret key (hex, created 0600, refuses to overwrite) + public endpoint id in `F` with extension `.id`; prints the id |
| `swarm node --config n.toml [--backend ... --adapter-socket ...]` | one node (see `NodeFileConfig` in `deploy.rs`: `name`, `secret_key_file`, `listen`, `agents`, `data_dir`, `trace_jsonl`, `durability`, `checkpoint_every`, `backend`, `adapter_socket`, `adapter_timeout_s`, `comm_policy`, `request_timeout_ms`, `budget` (the node's inference scheduling threshold), `transport`, `controllers` / `controller_id_files`, `[scenario]`, `[[peers]]` with `id` or `id_file`, `addrs`, `agents`, `bench_sink`, `[limits]`, `[inbox]`, and the evaluation-only `interventions` / `intervention_seed` (docs/EVALUATION.md); paths relative to the file) |
| `swarm demo two-process [--no-kill] [--nodes K] [--addr1 A --addr2 B] [--prepare-only] [--scenario S] [--budget N] [--intervention X ...] [--intervention-seed N]` | writes keys/configs to `target/two-process/run-*`, spawns n1 {a0,a2} and n2 {a1,a3}, drives the 4-agent scenario over Iroh, SIGKILLs n2 while a1 works on the delegated subtask, restarts it, recovers, completes, and prints recovery/duplicate counts. `--scenario` takes a builtin or a scenario JSON file (copied into the run directory; needs `--no-kill`). `--nodes K` spreads the agents over K node processes (agent i on node `n<i mod K + 1>`; two nodes give the index-parity split of `swarm eval --transport loopback`); the interruption and `--addr1/--addr2` need two. `--budget` sets every node's inference scheduling threshold; `--intervention` writes evaluation-only faults into every node config |
| `swarm demo controller --config ctl.toml` | drives already-running nodes (e.g. on different hosts) |
| `swarm bench [--json F] [--iterations N] [--messages N] [--inbox-capacity 8,32,128] [--consumer-delay-us U]` | separated sub-benches: postcard serialization per body kind and artifact chunk size; `Deliver` round trip local vs Iroh loopback; backpressure (inbox capacity sweep; throughput, overloaded/retries, queue wait); artifact fetch (4 KiB / 64 KiB / 1 MiB, local vs loopback); ingestion grid (1/4/16 agents × 1/16/64 events per call); decision latency |
| `swarm bench network --config n1.toml --target n2` | delivery RTT from this host to a running remote node's `bench@n2` mailbox |
| `swarm eval [--suite ...] [--generate N --seed S] [--hier-generate N --hier-workers W --hier-depth D --hier-fanout F --hier-replicas R] [--condition C]... [--transport local\|loopback] [--comm-policy deterministic\|learned]` | evaluation harness; resumable JSONL + JSON/markdown summaries (docs/EVALUATION.md) |
| `swarm scenario generate [--hierarchical --hier-workers W --hier-depth D --hier-fanout F --hier-replicas R] [--dependent] [--seed S]` | prints a generated scenario (cooperative, or the hierarchical workload) |
| `swarm cases build\|stats\|housekeep` | case memory: archivist, statistics, derived housekeeping store ("Case memory") |

`demo local`, `node`, `demo two-process` and `eval` accept `--backend
deterministic-test|reference|hybrid --adapter-socket PATH [--adapter-timeout-s N]` and
`--comm-policy deterministic|learned`. `demo local` and `node` (config keys
`environment_socket`, `environment_timeout_ms`) also accept `--environment-socket PATH
[--environment-timeout-ms N]`: the task environment ("Task environments").

Multi-host: `swarm demo two-process --prepare-only --addr1 <ip1:port> --addr2 <ip2:port>`
writes configs labelled `real-network`; copy the directory to both hosts, run `swarm node
--config n1.toml` / `n2.toml` there, then `swarm demo controller --config ctl.toml` or
`swarm bench network --config n1.toml --target n2` (with n1's node stopped, since the bench
reuses its identity).
Checked-in, key-free templates for the same setup (peers named by `.id` files) and a fixed
evaluation suite live in `configs/` (configs/README.md).

Controller (`driver::drive`, used by every demo, `eval` and `demo controller`): scenario
triggers come from `Subscribe` streams, completion/quiescence from `Status` polls. Control
events are numbered per node incarnation (random id per process; `NodeStatus.incarnation`,
`control_events` = next sequence number) and kept in a bounded log (65 536 events), so
the controller (1) handles queued events before anything else (`biased` select), (2)
declares the run finished only after 3 quiet ticks in which every node's status shows it
done + quiescent **and** the controller has processed every control event the node emitted
before that status, and (3) re-subscribes with `resume {incarnation, next}`: the node
replays what the controller has not received (after a restart, every event of the new
incarnation), so a broken stream or a slow link never drops a trigger. Status polls run
concurrently per tick. The checklist's `evidence_fetch` / `correction_applied` also count
the nodes' `evidence_fetched` / `corrections_applied` counters (summed over nodes).

## Versions

| crate | version | why |
|---|---|---|
| irpc | =1.0.0 | unified `irpc` with built-in Iroh transport (`irpc::iroh::IrohLazyRemoteConnection`); `#[rpc_requests]`, local + postcard remote paths (features `rpc, iroh, stream, derive`) |
| iroh | =1.5.0 | OnixResearch fleet standard (`iroh = "=1.5.0"`), matching `irpc 1.0.0` |
| postcard | 1.2.0 | irpc's wire encoding; also used for size checks and the durable log |
| tokio | 1.54.1+ (locked 1.55.1) | async runtime aligned with OnixResearch fleet |
| rusqlite | 0.40.2 | shared SQLite database (`bundled, functions, hooks`) |
| blake3 | 1.8.9 | content addressing and deterministic message IDs |
| serde_json | 1.0.157 | configs, scenarios, metrics, and exported traces |

Versions were aligned with the OnixResearch fleet (`kiln-adapter-iroh` uses `iroh = "=1.5.0"`
+ unified `irpc = "=1.0.0"`, dropping separate `irpc-iroh`). Toolchain: rustc/cargo 1.97.1
(edition 2024, `rust-version = "1.97.1"`). `Cargo.lock` is committed.

## Measurement labels

Every metrics report carries `transport` (`local-process | loopback-network |
real-network`) and `backend` (reported kind). Histograms: `serialize_us`, `transport_us`
(send → delivery status), `queue_wait_us` (inbox admission → pickup), `ingest_us`,
`decision_us`, `fetch_us` (p50/p95/p99/max); counters include stale decisions/results,
duplicates, duplicate work, coalesced, overloaded/retries, transport errors, tools
cached/aborted, side effects applied/suppressed, and per-task/per-kind messages and bytes.
`swarm bench` reports the same separation with explicit labels; its `ingest`/`decision`
numbers with the deterministic-test backend measure runtime overhead only.
Measured numbers, with their labels and inputs: docs/RESULTS.md.
