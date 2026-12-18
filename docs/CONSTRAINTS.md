# Task constraints: enforced in code or carried only in the stream

Issue #13 asks which task constraints this runtime enforces in code and which reach an agent only as
text in its RWKV stream, where only the model's choice keeps them. This is the inventory. Each
constraint is in one of four classes:

- **CE**: enforced at commit. The resolver or `execute` refuses the action
  (`Resolution::Invalid(reason)` → `Decision.rejected`, `invalid_actions`, and for coordination
  actions `coordination_invalid`), or admission refuses a message (`Rejected` plus a failed
  `protocol_check` event).
- **CF**: enforced by never offering the action. The candidate builder leaves it out.
- **SO**: stream-only. Only the model keeps it.
- **E**: enforced by the task environment, outside the runtime.

Why picking a CE or CF action cannot get around it:
1. A scorer can only pick an offered candidate. `DecisionPolicy` checks the chosen index
   (`tests/runtime.rs::misbehaving_scorers_neither_deadlock_nor_spin`).
2. A decision commits only if its task did not change while the model was deciding
   (`tests/runtime.rs::decisions_on_outdated_snapshots_are_discarded_and_redone`). An action
   offered against old state is discarded, never executed.
3. The commit-time checks then re-check what can change without the task changing, such as a
   peer going down or a budget running out.

Some execute-level re-checks are behind guards 1 and 2 and cannot be reached through any public
path: a `run_command` whose proposal no longer matches, and fetch, share, complete or cancel
against changed state. They are defense in depth. Their behavior is pinned through the guards
in front of them.

## Commands and task environments

| constraint | class | enforced by | pinned by |
|---|---|---|---|
| Run only a command the environment proposed for this step, text unchanged | CF, CE | candidates only from `task.proposals`; `RUN_COMMAND` in `Agent::execute` requires `task.proposal(id, text)` | `tests/environment.rs` (happy path and no-environment control); guards 1-2 above |
| Proposal admission: id format `[A-Za-z0-9._:-]{1,64}`, id new in the reply, text non-empty and ≤ `max_command_bytes`, not both command and SQL, executable here, at most `max_proposals` in order | CE | `Agent::apply_proposed`; `Proposal::valid_id` | `tests/proposal_admission.rs`; `tests/shared_db.rs::a_node_without_a_shared_database_never_runs_a_statement` |
| Command output ≤ `max_command_output_bytes`, marked truncated | CE | the `CommandRan` bound in `Agent::apply_tool_done` | `tests/proposal_admission.rs::a_long_command_output_reaches_the_task_cut_to_the_limit_and_marked_truncated` |
| One proposal request in flight per task; only root tasks ask | CE | the propose effect in `Agent` | `tests/environment.rs::at_most_one_proposal_is_in_flight_per_task` |
| Environment deadline and reply size | CE | `SocketEnvironment` | `environment.rs` unit tests; `tests/environment.rs::a_silent_environment_settles_the_step_instead_of_holding_the_task` |
| A delegating coordinator runs no command | CF | `DecisionPolicy::commands_for_coordinators` | `tests/shared_db.rs::a_delegating_coordinator_offers_no_container_command` |
| Unchosen proposals expire after `max_proposal_idle` decisions | CE | `Agent::on_decision` | `tests/shared_db.rs::a_proposal_no_one_selects_is_dropped_so_the_task_can_finish` |
| At most `max_observations` remembered | CE | `Task::record_observation` | `tests/environment.rs::a_rerun_past_the_observation_window_is_a_new_step_not_a_ledger_replay` |
| Harbor gatekeeper: denied commands, system-root writes, other tasks' artifacts, oversized teacher commands | E (opt-in `Capabilities`) | `tools/harbor/.../terminal.py` `Capabilities.refuse`, `own_artifacts` | `tools/harbor/tests/test_terminal.py` |
| Constraints written in the task text (allowed commands, keystroke caps, "use system python") | **SO** | none. They enter as the `task.assigned` event, `packet.question` and the proposer request | measured: the selected head ignores a written rule. It reaches the agent's state, but no decision changes, in the stream or pinned into the read (docs/RESULTS.md, "Rules carried in the stream") |

## Shared database (opt-in)

| constraint | class | enforced by | pinned by |
|---|---|---|---|
| One statement from a keyword whitelist; no ATTACH, DETACH, PRAGMA, LOAD_EXTENSION, VACUUM INTO | CE | `shared_db::classify` | `shared_db.rs` unit tests |
| `notes` rows belong to their writer (no forged notes or `claim:` rows); `notes` and `swarm_log` cannot be dropped or altered; `swarm_log` is the runtime's; the TEMP schema is off limits | CE on the runtime's path; SO for a shell `sqlite3` writer | the guard in `SharedDb` (TEMP triggers and an authorizer) | `shared_db.rs::an_agent_writes_only_its_own_notes_rows`, `::the_runtime_tables_and_the_guard_are_out_of_an_agents_reach` |
| Bounded results (rows, cell and total bytes) | CE | `SharedDb::execute` | `shared_db.rs::a_query_result_is_bounded_and_says_how_many_rows_it_had` |
| Statement ≤ `max_db_statement_bytes` (4 KiB); 10 s deadline | CE | `SharedDb::execute` | none. The 2 KiB proposal limit applies first, so the 4 KiB bound is not reachable through proposals |
| Don't fetch or ask for a fact a peer freshly claimed | CF (with `--claims`) | `ClaimsRule` in `DecisionPolicy` | `tests/shared_db.rs` claims tests |

## Delegation, coordination and messages

| constraint | class | enforced by | pinned by |
|---|---|---|---|
| Delegation depth: root 2, minus one per hop | CF, CE; also at admission | candidate builders; `coordination::check_state` ("no delegation depth left"); `check_actor_protocol` refuses a received `Delegate` that claims the root budget | `coordination.rs::each_illegal_coordination_action_is_refused_at_commit`; `tests/runtime.rs::a_delegate_claiming_the_root_depth_is_refused_at_admission` |
| Which actor may start which request; correlation rules | CE | `protocol::check_actor_protocol` (send and receive) | `tests/runtime.rs::actor_protocol_rejects_untyped_requests_and_receipts_at_admission` |
| Coordination legality: fact exists, not blocked, needs held, not already asked, assign vs reassign, each subtask fact listed once, `ask_status` only for a pending unasked request, `aggregate` only when verified and idle, only root and delegated tasks | CE | `coordination::check_state` | `coordination.rs::invalid_assignments_are_rejected_with_a_reason`, `::each_illegal_coordination_action_is_refused_at_commit`, `::dependent_fact_is_assigned_only_with_its_evidence` |
| Assignment route: bound, a direct report, available, not self, a coordinator for subtasks, can take the topic by the named `via` | CE | `coordination::check_route` | `coordination.rs::invalid_assignments_are_rejected_with_a_reason`; `tests/hierarchy.rs::assignment_to_a_worker_that_went_down_is_rejected_at_commit` |
| Deterministic `request_information` goes only to a non-coordinator that holds or answers for the topic; at most `max_sources` | CE | `communication::plan_request`, `score_recipient` | integration only (no unit test) |
| Learned communication: the recipient covers the topic and the kind fits the peer | **SO** | `resolve_learned` checks only self, already asked, availability and worker role | none. Routing is the learned heads' job; a code check would override them, which is a separate decision |
| Communication disabled | CE | `CommMode::Disabled` paths | `tests/eval.rs::disabled_communication_blocks_hierarchical_assignments_and_all_peer_traffic` |
| Payload: only held exact evidence, ≤ 4 items, ≤ 1024 B each, text equals the referenced span | CE | `communication::validate_payload`; `limits` on send and receive | `communication.rs::payload_rule_attaches_only_held_needs_within_limits`; `tests/runtime.rs::holder_resolves_placeholders_only_from_attached_exact_evidence` |
| Envelope limits; latent payloads only with an accepted revision | CE | `Limits::check_envelope` | `tests/envelope.rs` (bounds) and `tests/latent.rs` (latent rules); swept 2026-11-10, 18/18 mutants killed (`runs/mutation/limits-20261110`) |
| Sender admitted and bound; not expired; recipient not retired | CE | `Node::deliver` | `tests/growth.rs::a_retired_recipient_is_rejected_and_the_fact_reassigned` |
| Replies only from the asked peer, of a legal kind | CE | receipt checks in `Agent` | `tests/runtime.rs::wrong_reply_type_does_not_finish_a_lookup` |

## Local work and growth

| constraint | class | enforced by | pinned by |
|---|---|---|---|
| Local search only once same-task needs are held; no re-search unless newly resolvable | CF, CE | `Task::local_search_allowed` | `tests/eval.rs::dependent_facts_need_the_payload_item` (integration) |
| A root task with live proposals cannot complete; a coordinator must aggregate | CF | `DecisionPolicy` | `tests/shared_db.rs::a_live_proposal_withdraws_defer_and_wait` |
| Spawn and clone budgets (inference, agents, memory, children, generation, cooldown) | CE | `growth::check_spawn` | `growth.rs::spawn_budgets_refuse_at_their_limits` |
| Child, clone, specialize and retire rules (the next child id, a known actor, topics within the task's or the caller's, depth left, only a worker with a shard clones, specialize within the team's topics and changed, retire only a live, idle child with nothing pending) | CE | `Agent::resolve_growth` | `agent.rs::growth_resolution_tests` (each refusal with its reason and the `growth_refused.other` count, beside its legal counterpart) |

## Information in the packet and the stream (not gates)

- **Status facts** (`task.ready`, `fact.*`, `agent.*`, `note.*`): SO, and the default `hybrid` read
  drops them; only `hybrid+facts` reads them. Most of what they describe is enforced above.
- **The `memory` fact**: informational, and excluded from every read.
- **Scenario `role` text and a delegated subtask's scope** (`Delegate.question`): SO, with no
  general predicate.
- **The scenario and packet schema**: checked when a scenario loads or a request arrives
  (`Scenario::validate`, `parse_packet`).

## Contradiction instrument (issue #53, step 1)

Not a constraint: an instrument, and the measurement any refusal arm has to be gated on. When a
text arrives for a fact whose evidence is already held, the runtime compares the numbers each
side names (`swarm_core::contradiction::agreement`): `differs` only when both sides name at
least one number and share none. It then counts `contradictions_detected` and
`contradictions_dropped` and writes one `contradiction` trace record with both sides'
provenance (docs/TRACE_FORMAT.md). The reply is still applied or dropped exactly as before,
and no decision reads the record: nothing is refused, corrected or re-ranked.

| shape | reaches the comparison |
|---|---|
| A second source's first `Finding` or search hit for a fact whose held evidence carries text (a fetched reference or a local search hit) | yes: `detected` = `dropped` = 1, the held evidence is untouched, the reply is dropped as `duplicate_work` |
| A repeated `Finding` on the same request | no: already `stale_result` before evidence handling |
| Evidence a peer supplied, before it is fetched | no: peer evidence carries a reference, not text. This is M2's shape (a coordinator holding the value only in its own shard), so the counter does not cover the case that motivated the issue |
| Text with no number on either side, or with a partial overlap | no: `not_comparable` |

Validated on the issue's receipts before shipping: the rule catches the M2 planted
contradiction (408 vs 812 km), and its single flag on the M1 findings is the legitimate
trim-burn revision (464 vs 428 km), which is why a flag alone is not a refusal.

Two limits are deliberate. `detected` and `dropped` move together until a `Correction` path
accepts a revision; and the local-search-hit call site is unpinned because the runtime already
refuses a re-search of a held fact (`Task::local_search_allowed`), so no public path reaches
it (the same treatment as the execute-level re-checks above).

No wire change: the counters ride the existing `counters` map in `MetricsReport`, and the
record is a trace event, not an `AgentEvent` (the ALPN stays v4).

### Limits the instrument cannot close (issue #53, closing decision 2026-11-11)

The refusal arm this instrument would gate is **not adopted** (option (c)): the M2 shape never
reaches the comparison, so a refusal would be justified by a counter that cannot see the case that
motivated it. Three limits are now recorded rather than fixed:

- **N = 1 (M3).** With no held evidence there is nothing to contradict. A first source that is wrong
  is not detectable by any comparison; only a second, independent source can make it so.
- **Units and signs.** The comparison matches numeric tokens, so a reply that changes only the unit
  (`km` -> `mi`) or the sign (`-12` -> `12` when both sides name `12`) is `not_comparable` or
  `agree`. Normalising units would need a parser per fact domain, which the runtime does not have.
- **Reachability.** The M2 coordinator holds the value only in its own shard and fetches by
  reference, so its evidence path never carries text to compare. Routing to the shard owner and a
  contradiction rule are therefore complements, not substitutes: routing removes the missing-fact
  case, and the rule can only act on text that arrives.

A refusal arm may be reopened only with a shape that delivers text for the same fact (for example a
`Correction` that carries both the value and its source span); until then the counter is an
instrument, not a guard.
