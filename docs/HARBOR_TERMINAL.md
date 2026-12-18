# Harbor terminal trials (`rwkv_clm_harbor.terminal_agent`)

One Rust swarm decides which shell command the task container runs next. The runtime
side is documented in [ARCHITECTURE.md](ARCHITECTURE.md), "Task environments"; this
page is the Harbor bridge: what it does, what each receipt proves, and what it does not.

## Shape of a trial

1. `TerminalSwarmAgent` writes a scenario into the agent's log directory: one root task,
   one fact, one source document. The question is the task's `instruction.md`; the fact's
   query is the leading words of its first usable sentence; that sentence is the shard
   document, so the swarm's answer is grounded in the task materials and `expected`
   holds the same words.
2. It starts `rwkv_clm_harbor.terminal.EnvironmentServer` on a Unix socket: `propose`
   asks the proposer for candidate commands, `run` executes one in the container
   (`BaseEnvironment.exec`) and answers with stdout/stderr/exit code/timeout/truncation.
   A `(task, step)` already served is replayed from its record, never executed twice.
3. It runs `swarm demo local --scenario … --environment-socket …` on the host. The
   deterministic rules table (or a real adapter) ranks the proposed `run_command`
   candidate against `wait`/`defer`/`search_local`/…; the runtime validates the exact
   `(proposal id, command)` pair and executes it; the observation feeds the next step.
   An empty proposal list means the environment considers the task over, and the swarm
   completes.
4. Harbor's own verifier then judges the container, exactly as for any other agent.

## Options (`--ak key=value`)

| key | default | what |
|---|---|---|
| `swarm_binary` | required | the release `swarm` binary; its sha256 is in the receipt |
| `backend` | `deterministic-test` | `reference`/`hybrid` need `adapter_socket` |
| `adapter_socket` | none | real model adapter |
| `proposer` | `solution` | `solution` (the task's own script), `teacher` (a frontier model over the instruction and served observations), `student` (the revision-bound local byte actor), `retrieval` (static admitted commands), `scripted` (frozen runbook replay) or `none` (no proposals) |
| `student_checkpoint` / `student_revision` | none | required for `proposer=student`: checkpoint path and exact manifest revision SHA-256; binds parameter bytes, decoder, source and data lineage |
| `student_python` | none | required for `proposer=student`: model interpreter with PyTorch; the lightweight Harbor frontend talks to a persistent CPU worker in a private network namespace |
| `scripted_runbook` | none | required for `proposer=scripted`: JSON `{task: [[command, ...], ...]}`, step *n* offered at the *n*-th proposal request. Fail-closed: a malformed or empty runbook is refused, never silently replayed as nothing |
| `teacher_model` | `openai-codex/gpt-6-sol` | subscription OAuth only, through `rwkv_clm_adapter.teach.omp_bridge` |
| `teacher_max_steps` | 30 | the proposer's own cap on one-command steps |
| `teacher_candidates` | off | harness-side candidate search: try up to N proposals for one step and keep the first the instruction's own acceptance test accepts. **Unavailable in this build** (issue #47): a candidate can only be run in a branch of the environment, no isolation contract is wired, and running it live made every step execute its command twice. `terminal_agent` refuses the option rather than measure a confounded arm; the trial path is kept in `candidates.py` for the contract |
| `teacher_offer` | 3 | how many of the teacher's commands, best first, the swarm may choose among per step; `1` offers only the teacher's first choice (not `teacher_candidates`, the harness-side candidate search) |
| `commit_by` | off | budget forcing for the deliverable (issue #26): once this fraction of a part's step budget is used while a declared `commit_paths` deliverable is unwritten (content checksum against the episode's start), the step offers only the teacher's first command and re-asks once if it does not name the deliverable. Teacher-only; without `commit_paths` it does nothing. Each forced step is in the receipt (`teacher.commit_forced`: `reasked`, `complied`) |
| `commit_paths` | none | the deliverables the instruction declares, e.g. `/app/move.txt`; read only by `commit_by` |
| `solution_script` | required for `proposer=solution` | host path, e.g. the cached task's `solution/solve.sh` |
| `shared_db` | none | host path of the run's shared SQLite database: the swarm gets `--shared-db`, and the bridge copies a consistent snapshot into the container at `/tmp/swarm-shared.sqlite` before each command, copying the container's version back afterwards unless the host changed in the same window (then the step's stderr says so; nothing is merged) |
| `data_dir` | none | durable node state for the trial (agent logs, checkpoints); required to seed a later trial from this one |
| `seed_state` | none | `a0=<data_dir>`: start that agent from a saved agent's recurrent state — its memory, not its tasks (docs/RESULTS.md, "Seeded agents") |
| `growth` | off | runtime-driven topology growth inside the trial (`swarm demo local --growth`, budgets below); a clone's state is shared with its parent when the backend can (`fork_state`) |
| `growth_max_agents` / `growth_max_children` | 8 / 2 | the growth budgets |
| `teacher_sql` | off | the teacher may answer a step with one SQL statement (`{"sql": …}`) as well as with commands; needs `shared_db`. Statements the runtime refuses (ATTACH, PRAGMA, a second statement) are reported back as the step's observation |
| `capabilities` | off | gatekeeper for what the proposer may do in the container. A spec may override the defaults: `deny_roots=/a:/b,allow=/c,deny=cmd:cmd`. By default system areas (`/etc`, `/usr` except `/usr/local`, `/bin`, `/sbin`, `/lib*`, `/boot`, `/proc`, `/sys`, `/dev`, keys) and sandbox-reconfiguring commands (`mount`, `modprobe`, `chroot`, …) are refused; everything a task builds is allowed. A refusal reaches the agent as a failed observation and is recorded in `capability_refusals` |
| `budget` | 256 | decision budget |
| `episode_timeout_ms` | 600000 | swarm episode deadline |
| `command_timeout_sec` | 300 | deadline of one container command |
| `actionable_margin` | binary default | defer-margin rule |

## Trainable student command author

`proposer=student` generates one command autoregressively from the permitted instruction, observations and
peer history. It cannot execute commands or fall back to a teacher. The decoder caps context at 4096 UTF-8
bytes and generation at 256 tokens/two seconds; empty, malformed, oversized and timed-out outputs are
explicit refusals. Normal tasks have a 30-step ceiling and self-check tasks six. The corresponding options
must retain those revision-bound values. Cross-episode `memory` and executable candidate trials are refused
for this teacher-free profile; changing recurrent context alone is not a learned checkpoint update.

Command receipts retain author, checkpoint/decoder revision, data lineage, offline assistance and live
teacher-call counts. The model interpreter is explicit; the Harbor environment remains the only production
command executor. The bounded pilot command is:

```sh
python/.venv/bin/python tools/harbor/scripts/student_command_actor_pilot_20261112.py \
  --config tools/harbor/configs/student_command_actor_20261112.json \
  --out runs/harbor/<new-output-directory> --bwrap <bubblewrap-executable>
```

Run inside the model environment; output directories must be new. This CPU pilot uses owned synthetic
demonstrations, a fixed pass-through scorer and independent sandboxed file-effect verification, not the
Rust selector. The measured pilot emitted valid commands on 16/16 tasks after training but solved 0/16:
**NO-GO**, with successful persistent parameter/reload proof and no default change. See
[RESULTS](RESULTS.md#trainable-harbor-command-actor-valid-commands-no-complete-task-gain-issue-57-2026-11-12).

The repository ratchet uses the model interpreter with Harbor's pinned dependency site when both
environments are installed. This executes the student checkpoint and network-isolated worker tests;
the lightweight Harbor environment alone has no PyTorch and skips those two model-dependent cases.

## Capability note: SQL as an action

With `teacher_sql` the teacher can plan in SQL as well as in the shell: leave a finding in
`notes` for later steps, or query what earlier steps recorded, without spending a container
command. The statements are the runtime's to execute (docs/ARCHITECTURE.md, "Shared
database"), so what the swarm still does is *choose* the step; the teacher supplies the
candidates. That is the same honesty rule as `proposer=teacher` for commands, and the same
corpus (question, observations, statement) is what a proposal head would later be trained on.

## Receipts

`agent/terminal_receipt.json` (in the trial's log directory) holds: the binary digest,
the scenario digest, the settings above, the child-process execution record, every
environment op (`propose`/`run` with the request fields), every command answer actually
served, and the runtime's `summary.json`. `agent/trace.jsonl` has the runtime's own
events (`command_proposed`, `command_ran`, decisions with packets and scores).
`verifier/reward.txt` is Harbor's independent reward.

A reward of 1 with `proposer=solution` proves: the protocol, the runtime's validation, the
container execution, the observation loop, and the completion handshake work on that
task — the swarm *chose* to run a command whose text an external proposer supplied. It
does **not** prove the swarm can invent a fix: the proposer is the task's own solution.

## Measured arms

`docs/RESULTS.md`, "Benchmark trials": with `proposer=teacher` on six Terminal-Bench
tasks and six SWE-bench Verified instances the chain scored 4/6 and 1/6, against gold 6/6
and `proposer=none` 0/6 on the same tasks. Receipts in `runs/harbor/terminal_20261027/`;
the job configs are the ones described there.

## Comparing arms

Plan, then compare, with `rwkv_clm_harbor.stats` (docs/RESULTS.md, "Harbor comparison statistics"):

```sh
cd tools/harbor
PYTHONPATH=src .venv/bin/python -m rwkv_clm_harbor.stats plan --baseline 0.67 --delta 0.17   # before any arm runs
PYTHONPATH=src .venv/bin/python -m rwkv_clm_harbor.stats compare --a-jobs <A jobs> --b-jobs <B jobs> \
    --planned-pairs <plan's number> --k 1 3 --out receipt.json
```

`--a-jobs`/`--b-jobs` read the binary `verifier/reward.txt` of every trial. Subtest fractions go in as a JSON
table (`{"a": {task: [..]}, "b": {..}}`).
- The interval is an exact sign-flip interval over per-task differences, so fewer than six tasks can never
  exclude zero.
- A comparison with fewer paired trials than its plan, with no plan, or with too few tasks is labelled
  `unresolved`, never a gain or a loss.
- Lost verifiers (`not measured`) are folded in and dropped by `python/scripts/score_subtests.py
  --rerun-suffix x --paired`.

## A trap that costs a whole arm: `--environment-timeout-ms` reached only the socket

Run `20261028c` (teacher, `agents=3`, 20 steps, the six tasks, `n_concurrent_trials=3`) scored
**3/6** with chess-best-move at 3 commands in 38 decisions, and its trace carried four
`command_proposed { error: "no reply within 30s" }`: `swarm demo local` handed
`--environment-timeout-ms` to the socket transport but never to `RunConfig.environment_timeout`,
so the node kept its 30 s default. Three agents of three trials behind one teacher proposer
(2.5 s per call) exceed 30 s often enough to drop steps, and a dropped step lets the task complete
early. The knob now has one meaning on both sides (docs/ARCHITECTURE.md, "Task environments");
the same arm re-run (`20261028d`) scored **4/6** with **zero** step timeouts and comparable
command counts (chess 77 commands against 59/70 in the recorded arms).

Both runs are in `runs/harbor/terminal_20261028c/` (`tb-swarm3-h20c`, `tb-swarm3-h20d`).

## Shared artifacts (`--ak own_artifacts=1`)

Parts of one swarm write into one container, so a part can silently replace what another part
produced. With the flag on, the bridge refuses a truncating write (`> f`, `tee f`, `sed -i …`,
`cp/mv/install …`) to a path another part already wrote and tells the agent to append or merge;
appends, `/dev/*`, `2>&1` and shell syntax are never refused, and every refusal is in the
receipt (`refusals`). Off by default. First cut refused a legitimate command because `2>&1`
parsed as a path; the path shape is now strict, and the tightened guard produced zero refusals
in `tb-own2` (docs/RESULTS.md).

## A dependent part (`--ak dependent=1`)

The stock decomposition gives each worker one sentence of the instruction, and those parts are
independent. `dependent=1` adds a verifier worker whose question is "run the same check the other
part ran and report its result", grounded in a second document of its own shard so the fact is
findable. Its step cannot be answered without the bridge's peer history. Measured with the teacher:
0 repeats of a peer's command by default, **4–5 exact repeats** (all `env-2 → env-verify`) once the
prompt says "if your step verifies work another part did, rerun that part's exact command"
(docs/RESULTS.md).

## What an agent knows about its peers in the container

One container, several agents: the bridge keeps a bounded log of every command it served
(task, step, agent, command, exit code, 400-byte output excerpts) and hands each propose request
the entries of the *other* tasks (`peers`), which the teacher prompt renders as "already run —
do not repeat; if one printed what you need, use it". `peer_deliveries` in the receipt records
how many peer commands each request carried. Measured: 56/61 requests delivered peers in a
six-task arm, and zero commands actually consumed a peer's output — the parts of the
decomposition are independent, so there is nothing to consume (docs/RESULTS.md).

## Measured: SQL and growth inside real trials (`tb-sql-growth2`, 2026-10-28)

Two tasks (`regex-log`, `log-summary-date-ranges`), teacher, `agents=3`, ≤20 steps, with
`shared_db`, `teacher_sql` and `growth` on: **2/2**, 3 m 56 s. What the receipts show:

- `log-summary-date-ranges` ran **one SQL statement** (`SELECT agent, task, key, value FROM notes
  WHERE …`, agent `w2`, 0 rows) — the teacher chose SQL for that step, the runtime executed it, and
  the file's `swarm_log` records it. `regex-log` ran none.
- The bridge kept the container copy current: **32 and 64 push/pull pairs** (`shared_db_syncs`) for
  37 and 68 environment ops.
- `growth` was on but the rules table never chose `spawn`/`clone` (`agents_spawned`,
  `agents_cloned`, `forks_shared` all 0): with three agents each holding one root task there is no
  overload, which is what the growth candidates key on. The sharing path itself is exercised by
  `crates/swarm-core/tests/growth.rs` and priced on the adapter
  (`runs/local_20261027/shared-db-e2e/state-sharing`), not yet by a trial.

So: the database is now used by a trial end to end; forking is reachable from a trial and correct
in tests, but forcing a clone in a trial needs a workload with more than one open task per agent
(or a lower `overload_open_tasks`).

## What a capability claim would need

A proposer that derives candidates from the task state (the container's own files, test
output, editor diffs) and never reads `solution/`; the same receipts; and trials on tasks
whose gold solution this host itself can pass (the census in RESULTS.md states which of
these Harbor tasks its gold solution cannot solve here, so those cannot be evidence).

## The whole swarm in the container (`--ak agents=N`)

One agent per container measures the runtime with spectators. The workload is instead
decomposed into **one part per agent**: `agents=N` builds a coordinator (`c0`, actor
`coordinator`, responsibilities `part-1..N`) over `N` workers, each worker owning a shard
whose single document is the task's `instruction.md`. Every agent then holds a root task,
so every agent asks the task environment for its own commands; the coordinator's task
requires the parts as facts, which belong to the workers' topics and which it cannot serve
from a shard of its own, so its completion depends on the workers' answers.

Two traps in the decomposition:

1. **A part must be one whole sentence/line** of the instruction. The shard search is a
   conjunctive term match *within one sentence* (split on `.`, `!`, `?`, newline), so a
   part that spans sentences, or that is truncated mid-word, has terms that never
   co-occur in one span and its fact is never found (`split_instruction`).
2. **The proposal budget is per trial, and the teacher's step counter is per task.** With
   `teacher_max_steps: s` and four tasks a trial can spend `4s` teacher calls; keep the
   product equal to the solo arm's when comparing arms, and watch the provider's 7-day
   window.

**Ownership (`--ak ownership=shared|coordinator`).** `shared` (default) lets every agent act;
`coordinator` tells the workers their part is investigation and that the coordinator commits.
This is prompt-level only — the environment cannot refuse a write — and it was measured
**0/2** on the two tasks that fail most (docs/RESULTS.md § "What the failing trials actually
did"): the writes stopped and the score did not move. The traces do show why the question is
real: under `shared`, three agents of one trial wrote `/app/move.txt` with three different
moves and the verifier graded the last writer.

**Reading a trial's commands.** `python -m rwkv_clm_harbor.traces <job dir> [--markdown]`
classifies every command as inspect or mutate and reports first/last mutation step per trial;
use it instead of impressions about "explores forever".

Measured arms on the same 6 + 6 tasks are in `docs/RESULTS.md` ("the whole swarm
performing the task"): at an equal proposal budget the swarm is +1 Terminal-Bench task
and 0 SWE-bench tasks against a solo agent, and the pass sets on SWE are identical.
