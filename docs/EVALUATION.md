# Evaluation harness (`swarm eval`)

Runs a scenario suite under several conditions and writes one JSON line per
(episode, condition). Source: `crates/swarm-core/src/eval.rs`, CLI in `swarm-cli`.

```
swarm eval --generate 50 --seed 3 \
  --condition multi-comm --condition multi-no-comm --condition single-agent \
  --condition drop:finding,evidence_response:0.5 --condition delay:all:50 \
  --condition shuffle:all:100 --condition peer-down:a1:0..800 \
  [--suite dir-or-files...] [--transport local|loopback] \
  [--backend deterministic-test|reference|hybrid --adapter-socket PATH] \
  [--comm-policy deterministic|learned] [--budget N] [--timeout-ms T] \
  [--request-timeout-ms MS] [--out target/eval/results.jsonl] [--summary-json F] \
  [--summary-md F] [--write-suite DIR] [--traces-dir DIR] \
  [--hier-generate N --hier-workers W --hier-depth D --hier-fanout F --hier-replicas R] \
  [--small-team-generate N --small-team T --small-team-pool P] \
  [--growth-max-agents A --growth-max-children C --growth-max-generation G \
   --growth-cooldown-ms MS --growth-overload O]
```

- **Suite**: scenario JSON files/directories (`--suite`) and/or `--generate N` randomized
  episodes (`scenario::random_episode`): team size 2–4, random placement of the orbit /
  fuel / schedule documents over the non-coordinator agents, a random slow decoy fuel
  holder, random search latencies, in about one of three episodes a changed question
  (`update_task`), and in about half a **dependency chain** (queries with `{fact}`
  placeholders: the holders answer only if the request carries the needed payload item;
  docs/SCENARIO_FORMAT.md). `--write-suite DIR` stores the generated scenarios.
  `--hier-generate N` adds N hierarchical episodes (`scenario::random_hierarchical`,
  shape from the `--hier-*` flags, defaults W=8, D=2, F=2, R=2; the codename dependency
  in about half; docs/SCENARIO_FORMAT.md, "Hierarchical generator"). The swarm size is
  the flags' W (workers) plus C = 1 + F + … + F^(D-1) coordinators.
- **Resumable only under the same run identity**: before the first JSONL record, `swarm eval`
  writes `<out>.identity.json` (schema version 1). The sidecar freezes the ordered scenario
  names and hashes, ordered conditions, effective policy/transport/budget/timeouts/seed/growth,
  trace directory, case-store configuration and content digest, executable SHA-256, and the
  backend's stable model/scorer provenance. Adapter provenance includes its Python source
  digest, model/head/bundle and optional liveness/Djev score modifiers; socket URL, model load
  time and cache counters are not identities. On resume the sidecar must match **before**
  appending or skipping any record. A legacy JSONL without a sidecar, malformed sidecar,
  changed request timeout, executable, model or scoring configuration requires a fresh
  `--out`; do not attach an identity to old outcomes retroactively. Within an identical run,
  existing (scenario hash, condition) records are skipped, a torn last line is re-run, and
  summaries are recomputed.
- **Traces**: `--traces-dir DIR` exports each run's full runtime trace (docs/TRACE_FORMAT.md:
  `decision` records with packet, candidates, scores, chosen, outcome — coordinator
  decisions included — and `ingest` records) as
  `DIR/<episode>-<hash>/<condition>/<node>-trace.jsonl`, with the condition's scenario
  variant as `scenario.json` in the same directory (`name` = the suite episode). The
  record's `traces` lists the files. A re-run of a pair whose directory exists (an earlier
  run that left no record) keeps the old one as `<dir>.superseded.<n>` and records where in
  `superseded_traces`; nothing is deleted (data/README.md). Skipped (already recorded) pairs
  keep theirs.
- **Transport**: `local` (one node, irpc local channels) or `loopback` (two in-process
  nodes over Iroh on 127.0.0.1; agents split by index parity). Real-network runs use
  `swarm node` + `swarm demo controller` instead.
- **Backends**: `deterministic-test` is fast; adapter backends are created per episode
  from the same settings (slow: keep suites small and raise `--timeout-ms`). Labels come
  from the backend's reported kind.

### Harbor source-grounded investigation

`tools/harbor` is a separate, locked Python project using **Harbor 0.24.0**. It runs
one complete Rust swarm per external Harbor agent; it does not replace the simulator,
Rust regressions, or the model adapter. Keep its virtualenv separate from `python/`:
Harbor's dependencies conflict with the adapter's deliberately restricted environment.

The first task, `eval/harbor/fetch-retirement`, asks for an evidence-grounded lifecycle
audit using frozen excerpts from this repository. Its public scenario has three logical
agents, two distinct source holders, five facts, no expected answer values, and no driver
events. The actual `SearchShard`/`PublishReport` runtime produces the answer. This is a
narrow document-retrieval task, **not** general code editing or Terminal-Bench support.
The second, `eval/harbor/report-publication` (2026-10-22), has the same shape with fresh
sources: one line of `crates/swarm-core/src/tools.rs` and six sentences of ARCHITECTURE.md's
"Report publication" section. The root asks for that line and four of the sentences; the other
two are distractors. Every query matches exactly one sentence across both shards. With
`deterministic-test`, the solo and communicating arms answer it exactly, and the
no-communication arm cannot. The third and fourth (2026-10-23) widen the shape.
`eval/harbor/message-delivery` has a lead and **three** holders (four agents): the eight
sentences of ARCHITECTURE.md's "Reconnect" bullet, five delivery comments of
`crates/swarm-core/src/node.rs` and four rows of TRACE_FORMAT.md's event table; the root asks
for six of them, two per holder. `eval/harbor/crash-recovery` keeps a lead and two holders:
five comment lines of `persist.rs` and `inbox.rs`, and six sentences of ARCHITECTURE.md's
"Persistence and recovery"; the root asks for five. In both, every query matches exactly one
sentence across all shards, and with `deterministic-test` the solo, communicating and
node-per-agent arms answer exactly while the no-communication arm cannot.
Each task ships its own verifier image; `task.toml` pins the
source files, line ranges and excerpt digests. Launcher job directories are named
`<task>-<arm>`.

**Benchmark tasks with a shell (2026-10-26).** The same Harbor project also runs the
swarm against real Terminal-Bench and SWE-bench tasks, where the **task environment**
executes commands the environment proposes and the swarm selects
(`docs/ARCHITECTURE.md`, "Task environments"). Custom Harbor agents are selected by
module path, so no launcher change is involved:

```sh
mantle shell -c tools/harbor/.venv/bin/harbor run -d terminal-bench-sample@2.0 -i regex-log \
  --agent rwkv_clm_harbor.terminal_agent:TerminalSwarmAgent \
  --ak swarm_binary=target/release/swarm --ak proposer=solution \
  --ak solution_script=~/.cache/harbor/tasks/<hash>/regex-log/solution/solve.sh \
  -n 1 -l 1 -o runs/harbor/jobs --job-name tb-env-solution
```

A `--ak proposer=solution` run hands the runtime the task's own solution script as its
single candidate command: it proves the wiring end to end (proposal → validated
selection → container execution → observation → completion → the task's independent
verifier) and measures **no** capability of its own. docs/HARBOR_TERMINAL.md lists the
options and what each receipt proves.

Docker must be available noninteractively, including any registry credential helper.
Use the build-environment exports from [ENVIRONMENT.md](ENVIRONMENT.md), then:

```sh
mantle shell -c uv sync --locked --project tools/harbor
mantle shell -c cargo build --release --locked -j 4 -p swarm-cli

# Real Rust runtime, no model weights: infrastructure and negative-control smoke.
mantle shell -c tools/harbor/.venv/bin/python -m rwkv_clm_harbor \
  --task eval/harbor/fetch-retirement --swarm-binary target/release/swarm \
  --backend deterministic-test --budget 256 --timeout-ms 5000 \
  --request-timeout-ms 2000 --out runs/harbor/fetch-retirement-cpu

# With an already running real adapter and an explicitly authorized GPU window.
# Capture its info response as adapter_info.json; do not substitute a stand-in.
mantle shell -c tools/harbor/.venv/bin/python -m rwkv_clm_harbor \
  --task eval/harbor/fetch-retirement --swarm-binary target/release/swarm \
  --backend hybrid --adapter-socket "$SOCKET" --adapter-info adapter_info.json \
  --comm-policy deterministic --budget 256 --timeout-ms 120000 \
  --request-timeout-ms 60000 --out runs/harbor/fetch-retirement-real
```

Each output directory must be **new**. The launcher runs six serial Harbor jobs,
one trial each, with no retries or implicit resume:

| Arm | Documents and communication | Decision backend |
|---|---|---|
| `single-agent` | Standard Rust `single_agent` merge; communication disabled | Requested backend |
| `multi-no-comm` | Original shards; communication disabled | Same requested backend |
| `multi-comm` | Original shards; chosen communication policy | Same requested backend |
| `multi-comm-nodes` | `multi-comm` with one `swarm node` process per agent, over Iroh on 127.0.0.1 | Same requested backend |
| `rules` | Original shards; deterministic communication | `deterministic-test`, no ML |
| `rules-nodes` | `rules` with one `swarm node` process per agent | `deterministic-test`, no ML |

The `-nodes` arms run `swarm demo two-process --nodes <team size> --no-kill`: scenario agent i
gets node `n<i+1>`, so every message between agents crosses Iroh, and every node connects to
the same adapter. The other arms run `swarm demo local`, all agents in one process.

All arms receive the same public scenario bytes, runtime timeout and shared node
inference scheduling threshold. The threshold counts **backend decision calls plus
ingested events across all logical agents** of a node, not a separate allowance per agent.
In the `-nodes` arms each node has the threshold, so a team of K agents may use up to K
times it; reports retain each run's usage and whether a node exhausted it.
Already in-flight work can overshoot it; reports retain actual usage. It is not a
token, FLOP, or equal-GPU-compute budget. With `--backend deterministic-test`, every
arm is explicitly labelled no-ML. Hybrid/reference runs require the real socket and
refuse a runtime backend label different from the requested backend. Learned
communication is opt-in and still requires compatible trained communication heads;
there is no fallback to rules.

`--arms` runs a comma-separated subset in the same order, for repeated trials that do not
need every control each time; `report.json` lists only the selected arms (`settings.arms`),
and the adapter socket is required only if a selected arm uses the model backend.

**Trust boundary.** The trusted external agent runs the Rust executable on the host
because the existing model adapter uses a host Unix socket; in the `-nodes` arms its node
processes run there too. It downloads only the
public `/workspace/scenario.json`; the task supplies no host command or verifier
input. Docker isolates the task and the **separate verifier**, not the Rust swarm
or GPU process. Both containers have no runtime network access. The agent uploads
only `{task_id, answer}`, with the actual root answer verbatim (or null). Hidden
verification files are baked into a different image and grade the artifact against
every exact source statement the task asks for. Missing, changed, extra or contradictory claims
fail; runtime `correct`/`success` flags are not evidence of success.

`<out>/report.json` (schema `rwkv-clm-harbor-report-v2`) retains Harbor's independent verifier rewards, each full
`RunSummary`, actual backend/transport labels, process exit/deadline receipts,
runtime/whole-trial wall times, backend calls/time, ingested events, messages/bytes,
binary and scenario hashes, and the path and hash of every runtime trace (`traces`: one per
node in the `-nodes` arms, whose run directory with node configs and logs stays in the trial's
`agent/nodes/`). `--adapter-info` attaches the captured JSON and
its hash as host-only provenance; it does not affect scoring. Preserve the adapter's
bundle, revision and optional fusion status alongside the run. One task and one
trial per arm establish integration, not a cooperation-quality or speedup estimate.

Exit **2** means at least one independently rejected task, including the intentional
no-communication negative control; every arm's trial and reward are retained. Exit
**1** is an infrastructure failure, not a bad-answer score. Interruptions cancel
and reap the active Rust child and its node processes (one process group); SIGTERM
returns 143 with an interrupted report.
Focused checks, in addition to the normal repository gate:

```sh
mantle shell -c tools/harbor/.venv/bin/python -m unittest discover -s tools/harbor/tests
mantle shell -c python/.venv/bin/python -m pytest -q python/tests/test_harbor_verifiers.py
```

### Native TRAIN action-selection diagnostic

`runs/coord/action-selection-train-20261018` holds a source-bound driver
(`source/train-diagnostic-v6.py`, pinned by `plan-v5.json`) that runs three fresh
TRAIN fixtures through the actual Rust runtime in four arms on one adapter:
local search, a peer-only fact, and a mixed local/peer task. `prepare` freezes the
fixtures, independent checker and every source/bundle/model pin before any outcome;
`cpu` runs deterministic-test controls against the same bytes; `preflight` verifies
the GPU host without loading a model; `selftest` exercises the adapter state-cleanup
path on deterministic-test; `model` runs the trials with exact score capture and
drops each agent's retained state between trials; `analyze-diagnostic.py` binds every
native decision to its score-time vectors. The plan lineage records each pre-model
harness correction and refuses a changed helper. A GPU run needs an explicit,
authorized pause of a user-owned service, a memory watchdog and a recorded restore;
see [RESULTS](RESULTS.md#native-train-action-selection-diagnostic-2026-10-1819).
These exposed TRAIN runs are not sealed evaluation and are not training data.

### Hybrid action audit

`python/scripts/action_audit.py --root <dir> --out <new.json>` reads retained runtime
traces (a directory's `local-trace.jsonl` wins over a sibling `trace.jsonl`) and counts
every hybrid `decision` record. Fixed definitions: an *idle-acquisition* decision offers
at least one of `search_local`, `request_information`, `fetch_evidence` and has no task
fact in `searching_local`/`waiting_remote`; an *idle stall* chooses `defer`/`wait`; a
*premature completion* chooses `complete` while `task.ready` is not `true`. Only
committed, non-rejected decisions enter those metrics, while the base decision count
keeps stale and rejected records visible. A *ready stall* additionally counts a
committed, non-rejected decision that chooses `wait`/`defer` while `task.ready` is true
and `complete` is offered. The audit imports no adapter code, so serving
provenance and pinned adapter digests are unchanged, and it refuses to overwrite an
output. The sealed and Harbor measurements are in
[RESULTS](RESULTS.md#native-train-action-selection-diagnostic-2026-10-1819); they are
exposed traces, diagnostic only, never training, selection or held-out evidence.

### Fixed communication-fault recovery benchmark

`bash autoresearch.sh` builds the locked release CLI and runs 360 evaluations with
24 parallel processes, two Tokio workers per process, the explicit `deterministic-test`
backend and deterministic communication policy. Inputs are the 12 flat `suite-v2`
episodes and six `suite-hier-v1/w4-d2` episodes, on local and Iroh loopback transports.
Drop conditions use seeds 1/2; delay, reorder and partition conditions use seed 1.
Request timeout is fixed at 5000 ms. The matrix has 300 fault runs, 36 fault-free
controls and 24 communication-disabled controls; suite-size changes are refused.

The primary output is `METRIC fault_penalized_ms=<value>`: mean completion time for
the 300 fault runs, charging every unsuccessful run its scenario's **whole episode
timeout**, irrespective of when it stopped. Giving up early cannot improve this
metric. Secondary `METRIC` lines include success rates, clean/fault traffic, request
timeouts, duplicate work and invalid actions. Inputs and seeds are fixed; shared-host
timing still varies, so small apparent gains require repetition.

A nonzero exit rejects build/evaluation errors, missing records, a fault count other
than 300, any failed fault-free control, any communication-disabled message or fully
solved communication-disabled episode, fault success below 97%, clean messages/task
above 10.4 (before rounding), or nonzero duplicate work/invalid actions. A successful
exit requires every gate. Records, job identities and episode timeouts are written to
`target/autoresearch/{records.jsonl,jobs.txt,timeouts.json}`; each invocation replaces
that generated output directory. This is a runtime/protocol benchmark, not evidence
of model quality or real-model speed.

### The same matrix across processes and hosts

`autoresearch.sh` runs every job in one process. To run its jobs over separate node
processes or hosts, prepare each job with
`swarm demo two-process --prepare-only --no-kill --scenario <file> --intervention <condition>
--intervention-seed <seed> --timeout-ms <scenario timeout> --request-timeout-ms 5000`
(`--comm-policy disabled` for `multi-no-comm`; `--addr1/--addr2` for hosts). Start
`swarm node` on each node's host, then drive the job with `swarm demo controller`. Agents
are placed as in eval's loopback cluster and the faults meet the same messages, so a job
pairs with its `swarm eval` run. Traces of every node give the **message ledger**: each
`message_sent` is matched by message id with its `message_received`, the `intervention`
drop and any `delivery_failed`. A bad receipt is a message received that was never sent,
received twice, received with a different sender, recipient, task or kind, or received
after the fault dropped it. The 2026-10-23 run and its driver are in RESULTS
([Agent-to-agent channel](RESULTS.md#agent-to-agent-channel-2026-10-23)).

### Opt-in source-isolated GPU throughput evaluation

`python/scripts/shard_runtime_eval.py` is for **new prospective TRAIN sources**, not
the frozen v3–v7 runs or their cohorts. The director must select never-seen TRAIN
sources before either baseline or sharded GPU run: source path/name alone does
**not** enforce freshness, and old v7 source files must never be used as a
throughput benchmark. It delegates each whole source (all seven
ordered conditions) to exactly one Spark, using the existing `swarm eval --suite`
and `run_runtime_eval.sh`: one adapter/model process and one serial Rust evaluation
per host. `multi-comm` precedes `single-agent` within each source, so the latter
inherits that source's *actual* multi-comm inference budget. No Rust evaluator,
model scoring, communication, timeout, growth or source scenario is changed.

Prepare an explicit list of N fresh source files (N ≥ number of hosts, two or
three hosts) under `configs/eval/` in desired original order. The index must
contain exactly **7N** source-condition cells. Stage the **same native ARM
executable** and seven selected bundle files
under a prospective, separate `runs/gpu-shards-assets/<new-name>/` path in the
coordinator and each isolated, approved host workspace; `remote.sh sync` excludes
`runs/`, `models/`, the Python venv and binary target directory, so it will **not**
deploy these. In particular, do not sync with `remote.sh run`/`job start`
against the existing checkout or a frozen source snapshot: these commands run
rsync `--delete` outside exclusions. Use a separately prepared prospective
workspace on each host, never the immutable v3–v7 roots.
Weights and complete compatible Python/CUDA/Mantle environment also must already
exist on every host. `prepare` hashes the binary, selected bundle tree, Python
adapter source/environment locks, **this shard launcher**, runtime launcher,
ingest-prewarm helper, memory watchdog, shared second TRAIN source and model
manifest, and fixes the model file SHA-256 entries
for all three models. `commands`, `run-shard` and local `merge` refuse a
changed shard launcher against that unchanged plan. Actual host preflight
checks every required model file against its SHA-256, plus a **model-free**
import/version check with the existing Python venv (Python 3.12,
torch 2.14.0+cu130, Triton 3.8.0, flash-linear-attention 0.5.2 and this
adapter source), *before* model load. The binary must be executable on each
target host, not just equal in SHA.
The isolated host layout also requires matching Ubuntu ARM Python 3.12
development headers at both
`<isolated-parent>/sysroot/usr/include/python3.12/Python.h` **and**
`<isolated-parent>/sysroot/usr/include/aarch64-linux-gnu/python3.12/pyconfig.h`,
where the checkout is `<isolated-parent>/workspace`. The launcher requires
both and prepends **both** `sysroot/usr/include/python3.12` and
`sysroot/usr/include` (in that order) to `C_INCLUDE_PATH` for its model-free
FLA import preflight and child evaluator. In an actual a0a0 guarded tiny CUDA
Triton compile, `pyconfig.h:9` included
`<aarch64-linux-gnu/python3.12/pyconfig.h>` and failed because the already
staged private architecture header was **not in the compiler include search
path**; creating a torch CUDA tensor did succeed, but no model/evaluation
ran. The matching pinned Ubuntu ARM development-header archive was already
extracted on both hosts; no new header download or extraction was required.
The observed tiny Triton compile raised an error rather than falling back to
CPU; package imports alone cannot establish that the GPU compilation path
works. The launcher refuses either missing header or a missing-`Python.h`
import diagnostic. Supply the staged private `uv` on `PATH`; absence fails
preflight rather than installing packages. Preserve any already-created
source-only plan unchanged: after staging a revised launcher, prepare a
**new** plan filename such as `plan-header-v2.json` and leave the first
plan unused.

On the aarch64 CUDA hosts the locked `nvidia-cusparselt-cu13==0.8.1` wheel
has a `manylinux2014_aarch64` filename but an incompatible internal
`manylinux2014_sbsa` tag. With uv 0.12.11, `uv sync --check` repeatedly
reinstalls that same ≈210 MB wheel, even though the pinned torch/Triton/FLA
imports pass. Do not mutate `uv.lock` or silently repair the wheel.
`run-shard` sets **only its child process** `UV_NO_SYNC=1` after SHA and
model-free venv checks, preventing the existing `run_runtime_eval.sh`'s
`uv run --extra cuda` calls from triggering a resync. This is not an
unverified CPU fallback or permission to skip preflight.

```sh
python/.venv/bin/python -B python/scripts/shard_runtime_eval.py prepare \
  --run new-train-probe --plan runs/gpu-shards/new-train-probe/plan.json \
  --binary runs/gpu-shards-assets/new-train-probe/swarm \
  --bundle runs/gpu-shards-assets/new-train-probe/bundle \
  --source configs/eval/new-train-1.json --source configs/eval/new-train-2.json \
  --source configs/eval/new-train-3.json --source configs/eval/new-train-4.json \
  --source configs/eval/new-train-5.json --source configs/eval/new-train-6.json \
  --shard gb10-node-2:0,2,4 --shard gb10-node-1:1,3,5
```

The six-source example above yields 42 cells; a prospective two-source/two-host
paired probe is also accepted and yields 14 cells. `--shard
HOST:zero-based-source-indices` requires nonempty, disjoint, complete coverage
and increasing original source order within each host; two or three distinct Sparks
are permitted. `prepare` and `commands` are source-only and never connect to a
host. Once prospective workspaces have been installed and independently pinned:

```sh
python/.venv/bin/python -B python/scripts/shard_runtime_eval.py commands \
  --plan runs/gpu-shards/new-train-probe/plan.json \
  --workspace gb10-node-2=/workspace/isolated-a0a0/workspace \
  --workspace gb10-node-1=/workspace/isolated-6d1b/workspace
```

This prints one explicit working-directory and `run-shard` command per host;
it does **not** execute them.
Check exact commands/host paths at the point of risk and run them via approved
pinned SSH or a reviewed, detached host job only after a *separate director
GPU safety GO*. Each remote `run-shard --gpu-go` rechecks hostname, no GPU compute
applications, ≥40 GiB MemAvailable, no adapter hold, and all pins before starting
the model. A 20 GiB MemAvailable watchdog protects execution; nonzero exits and
preflight failures retain `run.json`, `terminal_error.json`, logs and incomplete
outputs instead of silently resuming or erasing anything. No services are stopped.
The prospective v4 shard launcher opts into `PREWARM_INGEST=1` and pins
`PREWARM_SOURCE` to the **same second TRAIN source** on every host regardless of
the local shard's first suite entry. For the four-source 2026-10-04 cohort this
is `configs/eval/gpu-util-train-20261004/train-830045621002.json`
(SHA-256 `b7ab058bd12f0cc1e27761f09637f563bbd501b6c60cc2923a431ad4eb1071c2`).
After adapter info but before Rust evaluation, `prewarm_ingest.py` makes a
fresh agent ingest exactly that scenario's initially assigned
`task.assigned` text at offset 0, requires committed offset 1 within 180 s,
acknowledges `drop_state` and checks the adapter has no retained agent or
snapshot. A second distinct agent must do the same in under 60 s and be
dropped; any failure aborts before Rust. Only the intentionally shared
process-local/on-disk kernel cache remains warm: no scoring, case-store
access, snapshot or Rust evaluator flag changes. Preserve `prewarm.json`,
`prewarm.stdout` and `prewarm.stderr` beside the untouched Rust trace files.
Task selection follows scenario order and the runtime's `assign_at_start`
default of true; explicitly false tasks are skipped. Changing the helper
changes its pinned digest: keep existing plans and outputs immutable and
create a new prospective plan rather than re-pinning an old experiment.
`PREWARM_INGEST` is **off by default** for every other launcher caller.
The runtime launcher uses a fresh mode-0700 `/tmp/rwkv-clm-adapter.*` directory
for its short Unix adapter socket, checks the 107-byte Linux path limit before
model startup, and removes only that socket and empty directory after stopping
the adapter. The long prospective `OUT` still retains all output/log files;
the socket is **not** placed under `OUT`, and a preexisting `OUT/adapter.sock`
is not removed.

After approved jobs end, inspect their terminal status and fetch each **entire**
raw directory with the existing `scripts/remote.sh fetch` using its **absolute**
remote path (`<isolated-workspace>/runs/gpu-shards/new-train-probe/<host>/`)
and a separate local destination
(`runs/gpu-shards/new-train-probe/fetched/<host>/`). `fetch` does not sync the
remote checkout; do not replace it with `remote.sh run`.
Then run:

```sh
python/.venv/bin/python -B python/scripts/shard_runtime_eval.py merge \
  --plan runs/gpu-shards/new-train-probe/plan.json \
  --shards runs/gpu-shards/new-train-probe/fetched \
  --index runs/gpu-shards/new-train-probe/index.json
```

`merge` fails closed on missing/extra/reordered cells, incorrect source identity,
binary/model/adapter/bundle identity, any evaluator error, missing trace/scenario
file or different solo budget. In particular, the **Rust identity sidecar's**
hybrid backend bundle SHA must equal the plan's selected `bundle.json` pin
(not merely match another host), with hybrid adapter/backend kind, disabled
optional djev/liveness, memory weights and CLM action-head SHA matching
the two selected model-file pins, and a traces root matching that shard's
recorded remote output. Its deterministic `index.json` points to the
retained per-host JSONL lines and trace hashes; it is **not** a combined Rust
`eval.jsonl.identity.json`. Never concatenate separate Rust result files under
one identity. Preserve each host's raw JSONL, identity sidecar, adapter info,
outcome, traces, job status/log and any terminal error. Compare a separately
preregistered one-host sequential run and the paired sharded run on **the same
fresh sources** before making a measured throughput claim. A newly pinned
launcher requires a **new** plan/commands filename: preserve the original
plan, unused `plan-header-v2.json`, and completed or failed v3 outputs
unchanged; create distinct `plan-cold-prewarm-v4.json` and matching commands
only after both hosts have the new shard launcher, runtime launcher and helper.
A baseline already detached under the prior private v2 script failed before
any evaluator row because its socket at
`$OUT/adapter.sock` exceeded Linux's Unix-socket path limit; preserve all
original failed raw output without editing or resuming it. A separate baseline
uses a **new** `OUT` only after its own GPU GO. The baseline uses
the existing `run_runtime_eval.sh` on one separately approved GPU host with
the same `SWARM_BIN`, `BUNDLE`, `BACKEND=hybrid`, `COMM=deterministic`,
`CONDITIONS='static-hierarchy hierarchical multi-comm multi-no-comm
drop:all:1 flat single-agent'`, `TIMEOUT_MS=180000`,
`REQUEST_TIMEOUT_MS=90000`, `EXTRA_EVAL_ARGS='--seed 1'`, and `SUITE`
listing all N pinned sources in order; use a **fresh** `OUT` and traces root,
not a sharded or historical output. After the **same** locked source/model
SHA checks and model-free venv import/version preflight, scope
`UV_NO_SYNC=1` to this baseline launcher process too, so both arms use the
same installed environment without uv's repeated cuSPARSELt reinstall.
For the v4 **new** baseline, also set `PREWARM_INGEST=1` and the same pinned
absolute `PREWARM_SOURCE` used by both shards (the cohort's second TRAIN
source), regardless of baseline `SUITE` order. The default-off launcher
without this opt-in is not the matched v4 baseline.
Also scope `C_INCLUDE_PATH=<isolated-parent>/sysroot/usr/include/python3.12:<isolated-parent>/sysroot/usr/include`
to the baseline preflight and launcher (preserving any existing include path),
with both `Python.h` and the ARM `pyconfig.h` present and private `uv` on `PATH`.
Run it with `memguard` and the same preflight/weight pins, under a separate
GPU GO. Record adapter startup,
sequential evaluation wall and sharded critical path independently. Neither
the old v7 result nor its 180-second intentional waits is a GPU speedup
benchmark.

The director's isolated 6d1b GO#4 probe measured the exact pinned
`task.assigned` cold adapter ingest at **68,313.794 ms** with 2,055 newly
written Triton cache files, versus **31.903 ms** for a second distinct-agent
warm ingest with no new files. GO#3's first c0 ingest hit Rust's unchanged
60-second limit and later applied/resynced around 68 seconds; that shard's
strict merge failed. The probe supports cold compilation as the cause in this
host/environment, but it is not a rerun of that failed shard and provides no
throughput or new outcome claim. Retain all failed GO#3 raw data and older
plans unmodified; any further GPU run requires its own separate director GO.

**Observed prospective TRAIN result (GO#5–#7; not a validated matched-outcome
speedup).** GO#5's fresh-cache 6d1b single-cell probe recorded a 68,262.298 ms
cold ingest followed by a 30.46 ms distinct-agent warm ingest, with zero ingest
failures or state resyncs. GO#6's new a0a0 **same-prewarm** one-host baseline
completed 28/28 cells in 1,476,030.035 ms whole-run monotonic time: nine
successes, six intentional episode timeouts, eight intentional drop-condition
request timeouts and zero protocol errors. The old v3 baseline lacked the
matched prewarm, remains untouched and is **not** the comparator.

GO#7 ran the two disjoint 14-cell shards concurrently on a0a0 and 6d1b,
with simultaneous GPU processes observed. Strict merge covered all 28 cells
without a protocol error; the coordinator's dispatch-to-both-complete
monotonic interval was 929,595.015 ms. The shards recorded eight successes,
the same six intentional episode timeouts and eight drop request timeouts,
and zero protocol errors. The ratio of the recorded whole-run intervals is
**1.588× nominal**, not a validated speedup: every one of 28 cell counter
dictionaries diverged, and `cooperative-3/multi-comm` regressed from two
correct tasks and success in the baseline to one and failure in the shard.
The compared whole-run boundaries also differ (baseline starts at the
memguard child after source checks; sharded timing includes concurrent SSH
dispatch and remote guards). **Do not** replace a parity-critical evaluation
with this sharding route or conceal the outcome regression. Source-disjoint
sharding may collect prospective TRAIN data only when per-cell stochastic
non-parity is explicitly acceptable and both raw outcome sets are retained.
Read-only `cooperative-3/multi-comm` diagnosis: the as-run scenario SHA-256
matches (`5d991d966061c8673700f5260584a81cab046412175027ce44a3b547c219bb4d`),
both CLI seeds are 1, and the evaluator has no suite-ordinal seed effect
(`crates/swarm-core/src/eval.rs:862-995`). The first identical logged
packet/candidates (trace line 8) already scores one candidate differently
(baseline 2.1291497, shard 2.0979295). The first structural ordering fork
follows: baseline discards its epoch-0 offset-5 fuel search as stale after
`tool_finished`; the shard commits that search before the tool finishes.
Baseline subsequently requests missing fuel/krypton, while the shard chooses
`complete` without requesting it and answers with missing fuel, explaining
the two-to-one correct-task regression. Packet/hash/pins match, but RWKV state
digest and `score_view` were not logged: neither a GPU numeric cause nor state
contamination is established. No safe semantics-preserving source-only parity
fix was identified; retain the no-rerun boundary. Raw traces (relative to the
private archive root below): baseline
`gpu-util-train-20261004-v4-baseline/raw-a0a0/runs/gpu-shards/gpu-util-train-20261004-v4/baseline-a0a0/traces/cooperative-3-1298f42adcfb1403/multi-comm/local-trace.jsonl`;
shard
`gpu-util-train-20261004-v4-go7/shards/gb10-node-1/traces/cooperative-3-1298f42adcfb1403/multi-comm/local-trace.jsonl`.
The paired evaluator-only interval and ratio are **omitted**: 6d1b's
`EVAL_STARTED` SSH receipt was buffered, so it does not provide a reliable
cross-host evaluator-start timestamp.

Immutable evidence under
`/workspace/rwkv-clm-data/linux-host-b/runs/coord/gpu-util-train-coordinator-20261004-v4/runs/gpu-shards/`
(relative path → SHA-256):

- `gpu-util-train-20261004-v4-smoke/MANIFEST.json` → `c772766cd46e54371fc033a2906f7a943e1a320b73c40527aef41a2e7ac174b4`
- `gpu-util-train-20261004-v4-baseline/MANIFEST.json` → `a74dc5e75b5094052fbdb30c5dc44c856b05bce9c1fe3d26d71525162ba98825`
- `gpu-util-train-20261004-v4-go7/MANIFEST-AUDITED.json` → `ee6feea641295a1bb016dbb89be24bfd1bf84993899d05bde7c673667402dccb`
- `gpu-util-train-20261004-v4-go7/parity-versus-go6.json` → `5015ac996916011e70824392964bbecb54a5aadcc5376652b322a11d5899763b`
- `gpu-util-train-20261004-v4-go7/merged-index.json` → `026eebcd2ea367f1c05dcd8461c01682c981112ce1fcb9121881c615d3b11197`
- `gpu-util-train-20261004-v4-go7/TIMING_REVIEW.json` → `f8efb7f97dc0d1fcf7f5d25c4b424b71d7f570d067c1d4e38578d55a708a5c36`

The older a0a0/6d1b source-only staging snapshot is superseded: every new v4
isolated host workspace still needs independent binary, bundle, model, helper
and environment pin verification before a separate GPU GO. E442's unrelated
dgemma vLLM must not be displaced or assumed co-locatable.

### One-time paired final test

`python/scripts/sealed_runtime_eval.py` freezes **both** executable digests and the selected
bundle before making new scenarios, four per sealed group: dependent/independent w4/w8
coordinator trees, n3/n4 cooperative teams, w16 trees at depths 2 and 3, and t2 small teams
with pools of 4 and 6 (`swarm scenario generate --small-team`). `prepare` refuses a generated
scenario whose name does not encode its sealed shape, and seeds/names present in
`configs/eval` or the required `--avoid-pool` train/val/test JSONL; use a fresh run directory
and provide every pool used by the selected checkpoint. It writes `plan.json`, suite files,
their digests, and the excluded-pool digest
without executing an episode, and it retains a copy of each excluded pool under `pools/`
so the digest stays checkable after the source file is extended.

```sh
# Set BASE, CAND, BUNDLE and POOL to frozen absolute paths first; R must not exist.
R=runs/coord/new-final-test
python3 python/scripts/sealed_runtime_eval.py prepare --root "$R" \
  --baseline "$BASE" --candidate "$CAND" --generator "$CAND" \
  --bundle "$BUNDLE" --avoid-pool "$POOL" --source-revision "$(git rev-parse HEAD)" \
  --groups loss --default-sidecar
python3 python/scripts/sealed_runtime_eval.py run --root "$R"
python3 python/scripts/sealed_runtime_eval.py report --root "$R"
```

`run` executes baseline and candidate on exactly the same suite/condition/repetition keys.
Five groups are defined: `hierarchy` (hierarchical and flat controls), `cooperative`
(multi-comm and single-agent controls) and `loss` (cooperative team shapes under
`multi-comm` as a no-fault control, then `drop:finding,evidence_response:0.5`,
`drop:all:0.2`, `drop:delegate,evidence_request:0.5` and `peer-down:a1:0..800` — the
fault labels `autoresearch.sh` gates on), `hierarchy-w16` (hierarchical and flat on 11–25-agent
trees) and `growth` (`dynamic-hierarchy` only, at the default growth budgets: the static
small team cannot reach its pool's facts, so a static control would only spend timeouts).
Each group seals four fresh scenarios and runs
three repetitions of every condition. `--groups` seals a comma-separated subset instead of
all five, and repeated `--condition` seals a subset of the single selected group's
conditions (labels carry commas, so one label per flag). Arm order alternates by group
position so load order cannot favour one arm, and `load_plan` keeps accepting plans that
name fewer groups or conditions than the group now defines.
`prepare --sidecar-calibration` pins a runtime calibration to the candidate arm, and
`prepare --default-sidecar` seals the shipped default
(candidate loads it, baseline runs with `LIVENESS_CALIBRATION=off`); a plain seal has no
sidecar in either arm. Adding `--baseline-sidecar-calibration` to `--sidecar-calibration`
makes a replacement seal (`runtime-sidecar-replacement`): the baseline arm serves that
second calibration, both files are retained and pinned, and `report` and the auditor
refuse any baseline adapter that records a different one. Each seal runs one hybrid adapter at a time under the 12 GiB
host-memory watchdog, with a 35 GiB adapter budget and no Djev score-time reads. Before each
adapter load it waits until ≥ 35 GiB of GPU memory is free. That probe and every runner use
one torch extra, pinned from `pipeline_lib.sh`'s `default_uv_extra` (`UV_EXTRA`, else `cuda`
on NVIDIA and `rocm` on AMD KFD hosts); a host with only `cpu` is refused. It verifies the
frozen binary, bundle, suite and excluded-pool digests before and after execution; it prints
no episode metric before both arms finish. `report` refuses missing, duplicate or unpaired
rows and can write `report.json` only once. Raw runs, scored traces and identities remain
under `results/{baseline,candidate}/{group}/rep-N/`; they are **test-only**, never
checkpoint-selection or training inputs. The baseline may predate identity sidecars, but its
binary digest and fresh per-repetition outputs are sealed by `plan.json`.
Each group also freezes one warm-up scenario: the group's largest dependent shape, seeded after
every measured scenario and kept under `warmup/`. Every adapter load runs it under all the group's
conditions before its first measured episode (see "Adapter warm-up" below). Its records go to
`results/{arm}/{group}/warmup/`, which `report` and the auditor never read. `run` refuses a plan
without warm-ups.

`run_runtime_eval.sh` accepts `SWARM_BIN` for a prebuilt runtime and `EVAL_REPEATS=K` to run
K separate result/trace directories under one adapter load (`rep-0` through `rep-(K-1)`).
Without those variables it retains the previous single-run paths. A failed `swarm eval`
now returns nonzero instead of silently writing `eval exit N` and reporting success.
`ENCODER_DTYPE` (`bf16` default, else `fp16`/`fp32`) reaches the adapter's `--encoder-dtype`, so a
host's encoder dtype can be measured without patching the harness (on gfx1151 fp16 buys nothing
against bf16; docs/ENVIRONMENT.md "This host as a real-model host").
`ACCEPT_V2_TEXT_ARTIFACTS=1` reaches the adapter's `--accept-v2-text-artifacts` and is the only way
to serve a `BUNDLE`, `POLICY` or `PROJECTION` recorded before issue #10's text escaping (every artifact
trained before it, including the shipped bundle). `sealed_runtime_eval.py run` strips the variable, so
a sealed test of such a bundle fails at adapter load instead of silently mixing v2 and v3 text
(MODEL_ADAPTER.md §3.3).

### Adapter warm-up

A freshly loaded adapter compiles its GPU kernels (Triton, for the RWKV memory) on first use. In an
empty Triton cache this takes several minutes. The first episode's root ingest then exceeds the
runtime's fixed 60 s ingest timeout twice, and the episode times out with almost no decisions. On
2026-10-22 this was found in the first measured episode of every seal and comparison run in a fresh
workspace
([cold-start stall](RESULTS.md#headroom-probe-growth-16-worker-trees-and-harbor-under-the-shipped-default-2026-10-22)).

`run_runtime_eval.sh` with `WARMUP_SUITE` (scenario files that are never measured) therefore runs
one `swarm eval` over it under every condition before the measured runs:

- the same backend, communication policy, request timeout and `EXTRA_EVAL_ARGS` as the measured
  runs, but an episode limit of `WARMUP_TIMEOUT_MS` (600,000 ms by default), so a warm-up episode
  outlasts the compilation;
- records under `$OUT/warmup/`; a rerun moves the earlier warm-up aside and warms its new adapter
  again;
- then an `info` call, saved as `warmup/adapter_info_after.json`. The adapter runs every op on one
  model thread in arrival order, so `info` returns only after any work the warm-up left queued;
- a failed warm-up `swarm eval` stops the run before any measured episode.

`kernel_cache.json` counts the files in the Triton cache (`TRITON_CACHE_DIR`, else
`~/.triton/cache`) when the adapter is ready, after the warm-up (`null` without one) and at the end.
Files added after the warm-up were compiled during measured episodes. The sealed harness passes
each group's frozen warm-up. `head_calibration.sh` warms each served arm on the pool's first train
scenario. Other callers opt in by setting `WARMUP_SUITE`; a policy that never finishes its warm-up
episode pays the full warm-up limit per condition.

### Pinned autotuning for replicas

A warm cache holds compiled kernels, not the autotuner's choices. Every process benchmarks the
candidate configs of fla's autotuned kernels when it first meets a shape, and keeps the fastest.
Two processes can pick different winners, and the winner changes the numbers. On the k = 2 latent
map's dev eval, a second set of winners changed 27 of 672 choices against the kept eval (latent
accuracy 0.812 against 0.833; docs/RESULTS.md, "pinned autotuning"). Replicas therefore used to
agree only when they ran one after the other on a quiet GPU.

`python -m rwkv_clm_adapter.triton_pin` pins the winners through Triton's own disk cache of
autotune timings (`TRITON_CACHE_AUTOTUNING`, Triton 3.8):
1. Run the eval once with `TRITON_CACHE_AUTOTUNING=1` and `TRITON_CACHE_DIR` set to a new
   directory.
2. `triton_pin freeze CACHE_DIR SNAPSHOT_DIR` copies that cache into a snapshot with a sha256
   manifest.
3. Run each replica as `triton_pin run --snapshot SNAPSHOT_DIR --receipt R.json -- CMD...`. Each
   gets a private copy of the snapshot, so replicas may run at the same time.

The receipt lists what the replica added. A new `*.autotune.json` is a benchmark the snapshot
lacked (a miss), and fails the run with exit 4. Other new files are compiles. A snapshot is part of
the instrument: compare arms only under one snapshot.

### Cooperative DAgger paired gates (`coop_dagger_20261001`)

The v4/v5 lineage stopped before its lock. The later v6 stop preceded all
per-UID outcome rows; v7 stopped after one first-visited TEST JSON row was
decoded, with only episode/hash/condition/backend/condition-specific Rust
`comm_policy` identity fields inspected. V8 plan SHA-256
`66804ec0f24ebc3ad7fb933ec4c3ba4035833d9ac7f911201710960ce29ef68b`
and source attestation SHA-256
`df3d1fa7d760d2149781df6225838fbd9ddaf2c2fd47eea167b01c282962d7ce`
preserve the paired protocol below.
Its first certification returned `needs_controls:test/flat/0064-0088`,
**not** eligibility or GO. That shard completed with two Rust exits zero
and 24 aggregate cases; 400 files / 5,036,793 bytes were independently
verified on e442, linux-host-b and both Spark replicas (tree SHA-256
`08ec1382293de1c86899c8d37bd478901a6a776c9459096f7142bd9edf9a8275`).
The post-shard certification requested `test/hier/0016-0032` next. Storage
does not pass a gate. That exact second shard finalized with two zero-exit
Rust runs and 16 aggregate cases; its 336 files / 20,222,072 bytes have
tree SHA-256 `31dd56f055009eaaeb81470b1daf89fc8b494bd2995410feccbc02ac1bd0740c`
on e442, linux-host-b and both Spark replicas. The sole post-hier v8 `certify`
exited 3, `INVALID STOP`; a bounded read-only source/attestation/selection
diagnostic returned `invalid`, `first_absent=test/hier`, without exposing
per-UID outcomes. The retained terminal marker
`cohort/v8/INVALID-20261002T203124Z/summary.json` is 2,253 bytes, mode 0444,
SHA-256 `2922be5197538127c0a5e825a1ea0b7994018262aa4df8df7128294464bcac07`
and matches on all four hosts. **This is cohort INVALID, not a model TEST
outcome or a paired-gate NO-GO.** No four v8 manifests, v8 lock, learner
FIT, model CHECK/VAL/TEST gate report or promotion exists. Method and lineage are in
[TRAINING.md](TRAINING.md#cooperative-team-dagger-coop_dagger_20261001-historical-v4v5-protocol).
The following gates are historical protocol reference only; terminal v8
INVALID does not authorize FIT or heldout.

The separate `coop_hier_train_cal_20261002` CPU diagnostic was TRAIN-only,
not a paired learner gate. Its frozen plan/runner SHA-256s are
`486d87f23d4f7f8135eb81c968481c2a47e6d398860263e32cf145ba7150a1ca`
and `1ac33aa8b599b2a65f8966dd27c24bb84ed21c5ba4b39a22c78da22ad5892864`.
Both generation and four fixed-suite Rust invocations exited zero, but
generation outcomes were quarantined. The complete aggregate has Q3 failures
24/24 in each shape, Q4 failures 13/24 hw4 and 23/24 hw8, and joint eligibility
0/24 each. Both shapes cross the preregistered static-or-Q4 systemic triage
threshold (13/24, 23/24): **STOP for source-only audit and separate
preregistration**, not a demonstrated cause of old TEST quality or any model
gate result. No full cohort, lock, GPU, learner, VAL or model TEST is authorized.
Four-host opaque retention is documented in
[data/README.md](../data/README.md#frozen-train-only-hierarchy-calibration-retention).

The separately preregistered **prospective TRAIN-only Q4 budget
calibration** used new sources and the original locked binary, not a v8
retry: v1 was unused after pre-outcome NO-GO; v2 had 32 fixed-suite
controls, with no paired budget-induced contrast. A different local
source fix and matched-flag regression smoke do not revise the frozen
controls. See [method and source boundary](TRAINING.md#separate-prospective-train-only-q4-budget-calibration),
[counts and proof](RESULTS.md#separate-prospective-train-only-q4-budget-calibration-and-local-source-repair)
and [retention](../data/README.md#separate-synthetic-train-only-q4-budget-calibration-retention).
These TRAIN diagnostics grant no cohort, learner, VAL, TEST or model GO.

The separate [prospective TRAIN-only static-vs-dynamic growth diagnostic](TRAINING.md#separate-prospective-train-only-static-vs-dynamic-growth-diagnostic)
used the pinned local x86 executable, four source-matched gap/adequate
topology pairs, and independent v2 plan review; its v1 was unused after
a pre-outcome runner defect. Both fixed CPU eval calls exited zero and
32/32 records/source/sidecar/traces reconciled. The
[aggregate result](RESULTS.md#separate-prospective-train-only-static-vs-dynamic-growth-diagnostic)
is nevertheless **terminal STOP**: adequate `drop:all:1` had 48 pending
request no-activity timeouts across four incorrect completions. These are
distinct from episode `timed_out`, and the precommitted any-request-timeout
veto cannot be relaxed after seeing them. Adequate `single-agent` was
**uncapped** (no `multi-comm` predecessor), so this does not certify the
historical inherited-budget Q4 control. No new growth default or model,
cohort, learner, VAL or TEST GO follows.

The [verified four-host retention record](../data/README.md#independent-synthetic-train-only-staticdynamic-growth-retention)
indexes the unchanged unused v1 and complete v2 archive (including a
53-file Rust source snapshot and
[retained analysis](../../../rwkv-clm-data/linux-host-b/runs/coord/growth_static_dynamic_train_20261003_v2/analysis.json));
the x86 executable was referenced and rehashed on all four hosts,
not recopied or run on ARM64. Archival completeness does not lift STOP.

The separate [v3–v7 TRAIN growth lineage](TRAINING.md#separate-prospective-train-only-static-vs-dynamic-growth-diagnostic)
did not rerun or repair v2: v3/v4/v6 were pre-outcome NO-GO; v5's
72-record evaluation exited zero but its frozen analyzer was terminal
STOP on a wrong `row.transport` identity expectation. Independently
reviewed [v7](../runs/coord/growth_static_dynamic_train_20261003_v7/plan.json)
used eight new, actually fact-dependent roots (only 3/8 with an *extra*
codename prerequisite). Both fixed CPU evals exited zero; 72 records and
144 traces reconciled independently. The pinned
[analysis](../runs/coord/growth_static_dynamic_train_20261003_v7/outcome/analysis.json)
reports `failures: []` and **DIAGNOSTIC-ONLY**: gap static 0/8 versus
dynamic 8/8 with eight correlated spawns, while adequate static/dynamic/
multi-comm each solved 8/8. The [costs and negative controls](RESULTS.md#separate-prospective-train-only-static-vs-dynamic-growth-diagnostic)
include 96 expected drop-request no-activity timeouts, distinct from
episode timeouts and from v2's immutable veto. V3–v6 originals and source
snapshots and the full v7 evaluation have
[verified four-host retention](../data/README.md#separate-v3v7-train-only-growth-archives).
The [retained v7 plan](../../../rwkv-clm-data/linux-host-b/runs/coord/growth_static_dynamic_train_20261003_v7/plan.json),
[analysis](../../../rwkv-clm-data/linux-host-b/runs/coord/growth_static_dynamic_train_20261003_v7/outcome/analysis.json)
and [Rust source snapshot](../../../rwkv-clm-data/linux-host-b/runs/coord/growth_static_dynamic_train_20261003_v7/source_snapshot/)
are included in its 242-file archive (registry-order tree SHA-256
`f1d4d3f87399913564029fa18b09268b5ad9813018798b0ef61f3c301bc79089`).
Retention does not grant a learned-model growth default or historical
Q3/Q4, cohort, learner, VAL or TEST GO.

The separate selected-bundle [cooperative TRAIN v3](TRAINING.md#separate-frozen-selected-bundle-cooperative-train-v3-engineering-stop)
used a native aarch64 model adapter and six fresh fixed TRAIN sources,
but its frozen analyzer is **ENGINEERING STOP / no inference**: runner
exit zero, analyzer exit one, exact outcome-inventory rejection of
TorchInductor and uv-lock artifacts before any per-UID or protocol
assessment. Line and directory counts are not model performance. The
[four-host complete raw retention](../data/README.md#frozen-selected-bundle-train-only-v3-raw-stop-retention)
includes these unexpected artifacts and all provenance; it does not
repair or rescore v3. V1/v2 remain source-only NO-GO and the later v4
is a distinct STOP, not a v3 result. No cooperation, cohort, learner,
VAL, TEST or deployment GO follows.

The separate [cooperative TRAIN v4](TRAINING.md#separate-frozen-selected-bundle-cooperative-train-v4-engineering-stop)
also has **ENGINEERING STOP / no inference**, but for a different
pre-per-UID gate: Rust's CLI `--timeout-ms 180000` replaced source
20,000/30,000 ms values before scenario hashing, so the sole frozen
analyzer rejected suite identity/hash/order. One runner exit zero and
one analyzer exit one do not validate the 42 record lines or 84 trace
files. Its [complete four-host private raw retention](../data/README.md#separate-frozen-selected-bundle-train-only-v4-raw-stop-retention)
preserves the distinct original root **and** dedicated runtime TMPDIR,
including uv lock and TorchInductor cache, with canonical full inventory
SHA-256
`810686bfacef6dfc009b0c6f7e3ac43cccc423f87bad12ddb0a03970ab926a5b`.
No rerun, rescore, v3 repair, cooperation claim or VAL/TEST GO follows.

The distinct [cooperative TRAIN v5](TRAINING.md#separate-frozen-selected-bundle-cooperative-train-v5-engineering-stop)
also has **ENGINEERING STOP / no inference**, for a third
pre-scoring failure: fresh Rust `EpisodeRecord` rows omit optional
skip-on-`None` `superseded_traces`, while the sole frozen analyzer
directly indexed `r["superseded_traces"]` at row semantics and raised
`KeyError`. Its sole runner exited zero and the sole analyzer exited
one; the true 94-byte
[analysis](../../../rwkv-clm-data/gb10-node-2/runs/coord/learned_bundle_coop_train_20261003_v5/outcome/analysis.json)
is STOP, not a score. The [four-host full raw retention](../data/README.md#separate-frozen-selected-bundle-train-only-v5-raw-stop-retention)
includes both the untouched original root and whole separate runtime
TMPDIR, plus launcher/source/bundle/binary provenance; canonical
physical inventory SHA-256 is
`ce859aafec14abae9e45bbd0b82631ea199be6cfc4ff7d1bafb379b360d03554`.
No retry, repair, rescore, model-quality/cooperation claim or
VAL/TEST/deployment GO follows. V1/v2 NO-GO and v3/v4 STOPs remain
independent.

The separate [cooperative TRAIN v6](TRAINING.md#separate-frozen-selected-bundle-cooperative-train-v6-engineering-stop)
is also **ENGINEERING STOP / no inference**. Its sole runner exit zero
and sole frozen analyzer exit one do not authorize scoring: the
`protocol_integrity` gate reported
`rejected protocol checks=1, delivery_failed=0` before scoring.
Read-only structural review identified four
invalid `protocol_check` events in seed 405 cooperative-independent
static/hierarchical/multi-comm/flat, each the same authenticated
a1-to-a0 `Progress` on an existing correlation after the first
`Finding` marked its source `Answered` while the delegated task
remained open; a document update triggered re-search. This was not
wrong-peer/task delivery and is not a model-quality result. The true
[138-byte STOP analysis](../../../rwkv-clm-data/gb10-node-2/runs/coord/learned_bundle_coop_train_20261003_v6/outcome/analysis.json)
and [complete four-host raw retention](../data/README.md#separate-frozen-selected-bundle-train-only-v6-raw-stop-retention)
preserve the original root, entire separate runtime TMPDIR and
launcher/source/bundle/binary provenance. Canonical full physical
inventory SHA-256 is
`bda43199e1a274284731f7bb14a2144c4f0909b34a499ac600adb10fd0cd8d24`.
No root/benefit scoring, retry, rescore, cooperation claim or
VAL/TEST/deployment GO follows. V1/v2 NO-GO and v3/v4/v5 STOPs
remain independent.

`python -m rwkv_clm_adapter.train.coop.launch check|val|test` runs the paired Rust
evaluations, then `rwkv_clm_adapter.train.coop.cli check|val|test` reads only their episode
records and trace-file identities (never packets, features or labels) and writes `gate.json`
once.

- **Pairing.** `original` (the pinned `runs/coord/r2/best/bundle`, unmodified) and each
  candidate (CHECK: `E_HC`, `E_ALL`, `ES_HC`, `ES_ALL`; VAL and TEST: the selected arm only)
  run the same UIDs, suite files, conditions and repetition keys with the locked binary, the
  locked adapter code and identical flags: `--backend hybrid --transport local`,
  `--comm-policy deterministic --timeout-ms 120000 --request-timeout-ms 60000`,
  `--traces-dir`, no `--budget`, the pinned growth budgets on growth runs (32 agents, 4
  children, generation 2, 500 ms cooldown, overload 3), and no score-time Djev or liveness.
  One adapter process per arm serves its three repetitions (`rep-0` to `rep-2`), one
  `swarm eval` per family and repetition.
- **Conditions.** Flat: `multi-comm`, `multi-no-comm`, `single-agent`. Hier: `multi-comm`
  (the scenario's own coordinator tree), `single-agent`. Growth: `multi-comm`,
  `dynamic-hierarchy`, `single-agent`. `multi-comm` runs first, so `single-agent` gets that
  arm's own multi-comm budget (see "Compute budget for `single-agent`").
- **Outcome.** Per (UID, condition, arm): success in at least 2 of the 3 repetitions. A
  repetition succeeds only if its record exists with `success`, no error, timeout or budget
  exhaustion (`budget_used < budget` when capped) and every task correct; a success must list
  its traces. Before counting, each run's `eval.jsonl.identity.json` must match the frozen
  suite order, binary, conditions, flags, growth limits and served bundle, every trace its
  SHA-256, and coverage must be exact: no missing, duplicate or out-of-cohort record.
- **Counting**, per UID on majorities: gain = original fails and candidate succeeds, loss =
  the reverse, net = gains − losses.
- **CHECK** (the 88 TRAIN-check UIDs: flat 64, hier 16, growth 8, with at least 4 comm-free
  and 32 comm-required flat UIDs). An arm passes only if T1 its flat multi-comm net is ≥ 4
  (fewer than 4 original flat failures make T1 unattainable: NO-GO); T2 on comm-required flat
  UIDs its multi-comm successes strictly exceed its multi-no-comm successes; and T3–T6 find no
  loss in hier multi-comm, growth dynamic-hierarchy, single-agent over all 88 UIDs, or
  comm-free flat multi-comm. The passing arm with the largest flat net is selected, ties going
  to HC before ALL, then E before ES; if none passes, the verdict is NO-GO.
- **VAL, then TEST** (88 UIDs each, at least 4 comm-free flat): the selected arm only, once
  each. V1 flat multi-comm net ≥ 4 with at most one loss and an exact one-sided sign test
  p ≤ 0.05 over the discordant UIDs (at least 5 gains with no loss, or 7 with one); V2 no hier
  loss and, if the original fails any hier UID, at least one gain; V3–V5 no loss, as in
  T4–T6. TEST applies V1–V5 to its own UIDs.
- **Order and vetoes.** Before any held-out scenario is opened, `val` requires a CHECK `GO`
  report bound to the same plan, lock and cohort whose `eval-manifest.json` still matches, and
  `test` also a VAL `GO` for the same arm. Arms are never ranked on VAL or TEST. A NO-GO keeps
  every artifact, leaves later splits unopened and the original bundle deployed; promotion is
  decided outside the plan. After an adapter crash, OOM or memguard stop, the whole affected
  invocation group (both arms, all repetitions) may be rerun once, identically and not chosen
  by outcome; persistent errors count as failures.
- **Layout.** `<stage>/{start.json,eval-manifest.json,gate.json,complete.json}` and
  `<stage>/<arm>/rep-<r>/<family>/{eval.jsonl,eval.jsonl.identity.json,traces/}`. CHECK, VAL
  and TEST records are never labels or training inputs.

## Conditions

| label | what changes |
|---|---|
| `multi-comm` | the scenario as is, normal communication |
| `multi-no-payload` | `multi-comm`, but requests never carry payload items (ablation: dependent facts come back `unresolved`) |
| `multi-all-payload` | `multi-comm`, but requests carry every item the task holds (ablation: payload byte cost without selection) |
| `multi-no-comm` | Current local `CommMode::Disabled` offers no peer-directed candidates (including coordinator assignments, subtasks and status requests), blocks stale peer actions and agent sends, and does not re-enqueue unconfirmed peer messages on recovery. Local search, evidence fetch, completion and aggregation remain available (`policy/decision.rs`, `agent.rs`). A fresh local evaluation recorded zero peer sends and receives. |
| `single-agent` | `scenario::single_agent`: one agent `a0` owns every document (one merged shard whose search latency is the **mean** of the original shards') and every task; triggers are retargeted (`evidence_fetched` becomes `fact_known`) |
| `drop:<kinds>:<p>` | matching outbound messages are sent and then lost with probability p; the sender sees `Accepted`, which is not delivery. `drop:all:1` therefore differs from disabled communication: sends and drops are counted, with no peer receipts. |
| `delay:<kinds>:<ms>` | matching messages are held ms before delivery (per-recipient FIFO) |
| `shuffle:<kinds>[:<window_ms>]` | after a matching message, the recipient's link collects for window_ms (default 50) and delivers the matching ones in a seeded random order |
| `peer-down:<agent>:<from>..<to>` | during [from, to) ms after the node's first controller event subscription (the episode driver subscribes when every node is ready, right before it assigns tasks; a restarted node starts a new clock) the agent's sends and sends to it fail like transport errors (retried later) and it is advertised as unavailable |
| `hierarchical` | the scenario's coordinator tree as generated (same run as `multi-comm`; labelled for hierarchy comparisons) |
| `flat` | `scenario::flat`: every agent reports directly to its tree's root coordinator; sub-coordinators that own nothing are removed (the root assigns each fact to a worker itself) |
| `no-coordinator` | `scenario::no_coordinator`: `flat`, then every agent is a worker — the root task is served by the communication policy's `request_information` (no coordination actions); the pre-coordinator runtime on the same content |
| `static-hierarchy` | the scenario as generated, growth disabled (the topology stays as configured) |
| `dynamic-hierarchy` | the scenario as generated, growth enabled with the `--growth-*` budgets (spawn / clone / specialize / retire; docs/ARCHITECTURE.md, "Dynamic growth") |
| `<condition>+sensorium` | the condition with the sensorium `self.*` packet block (docs/ARCHITECTURE.md, "Sensorium") |
| `<condition>+cases` | the condition with case retrieval from `--case-memory PATH` (a train-split store; "Case memory"); usage rows are appended as `--case-run-split` (default `test`, never counted for utility) with run label `--case-run` (default: the results file's directory) + `/<episode>/<condition>` |
| `<condition>+sensorium+cases` | both |

**Dropped requests and liveness.** `drop:all:1` also drops status requests,
status replies and cancels; synthetic `Accepted` is not a correlated peer
envelope and does not refresh a pending request's no-activity timer. The
coordinator may ask for status after half the request timeout; silence
causes `RequestTimedOut`, marks the source failed and permits bounded retry
(`node.rs`, `agent.rs`, `intervene.rs`, `task.rs`). Once requests are
exhausted, an incorrect partial/NotFound root can complete normally
without hitting the *episode* timeout (`policy/decision.rs`, `driver.rs`,
`eval.rs`). Request and episode timeouts must be reported separately.
Future ablation-specific liveness gates require a **new prospective plan**,
not retroactive reclassification of a stopped diagnostic.

**Version-bound interpretation.** The separate [TRAIN-only hierarchy Q3
microcase](TRAINING.md#separate-train-only-hierarchy-q3-microcase-original-locked-binary)
proved that the **old locked e442 binary**
`174e583f89eb8ed629cd95d0bd531f30cd58acecd5a6b5193b7647962cfc5525`
still sent seven peer messages under `multi-no-comm` on one fixture. The repaired
local binary SHA-256
`945277bcbb97e92541b15794b955ea49fe14b8853e2dc321bef07621a4e61320`
sent zero in its fresh separate smoke on that fixture. Evaluation result
identities include the executable's binary hash: the local change cannot
re-score or reinterpret the frozen pilot under the old binary.

`<kinds>` is a comma list of body kinds (`finding`, `evidence_response`, `delegate`,
`evidence_request`, `result`, `correction`, `cancel`, `ack`, `progress`, `observation`) or
`all`; several ablations can be joined with `+`. Ablations are applied by the sending
node's outbound worker (same code for local and network paths), selected by a pure
function of (seed, message id) and counted (`intervention_dropped|delayed|reordered|peer_down`,
plus `intervention` trace events). They are evaluation instruments, not runtime features.
A deployed node (`swarm node`) takes the same ablations from its config (`interventions`,
`intervention_seed`), so multi-process and multi-host runs can inject the same faults
(configs/README.md). Because `peer-down` windows count from each node's first controller
event subscription, not from the node's start or its first status poll, they line up with
the episode on every transport.

### Compute budget for `single-agent`

Budget = backend decision calls (one per scoring call, stale or committed) + ingested
events. The single-agent run of an episode is capped at the budget the `multi-comm` run of
the same episode actually used (so `multi-comm` runs first), or at `--budget N` when given.
When a node reaches its budget its agents stop deciding; the episode then ends when the
nodes are quiescent and is scored as is (`budget_exhausted: true`). Without either source
the single-agent run is uncapped (`budget: null`).

## Per-episode record (JSONL)

`episode`, `episode_hash`, `condition`, `transport`, `backend`, `comm_policy`, `payload`
(`policy` | `none` | `all`), `dependent` (some query needs another fact's evidence),
`interventions`, `agents`, `coordinators`, `workers`, `depth` (coordinator layers of the
condition's scenario variant), `tasks`, `tasks_correct`, `success` (every task's final answer
contains all its `expected` substrings, after changed questions; no timeout), `timed_out`,
`elapsed_ms` (time to completion + quiescence), `decision_us` / `transport_us` /
`queue_wait_us` (`{n, p50, p95, p99}`), `messages`, `bytes`, `messages_per_task`,
`bytes_per_task`, `backend_calls`, `backend_time_us` (decision + ingest time: inference
cost), `events_ingested`, `budget`, `budget_used`, `budget_exhausted`, `peak_rss_kb`
(VmHWM of the eval process during the episode, reset before each episode via
`/proc/self/clear_refs`; in-process nodes share it), `stale_decisions`, `stale_results`,
`duplicate_work`, `invalid_actions`, `request_timeouts`, `coordinator_decisions`
(committed decisions of coordinator actors), `coordination_invalid` (coordination actions
rejected at commit), `reassignments`, `decisions_by_kind` (committed decisions per action
kind, from the `decided.<kind>` counters; these count **decisions**, not sends - `decided.share_finding` excludes the Findings
`Agent::complete` sends at completion time, so a run can share findings with that counter at 0, and the trace's `message_sent` records are
the authority for sends), `cancelled_work` (cancels sent + tools aborted +
tasks cancelled + facts dropped by changed questions), `growth` (growth enabled),
`peak_agents` (most agents registered at once, summed over nodes), `agents_spawned`,
`agents_cloned`, `agents_retired`, `agents_specialized`, `growth_refused` (refused
spawns/clones by reason), `intervention_*`, `counters` (all
runtime counters, including `liveness_redecisions`: re-decisions scheduled because a task
was left with no pending work and no scheduled decision), `payload_items_sent`,
`payload_bytes_sent` (item text bytes; the full
cost is in `bytes`), `requests_unresolved` (replies saying the request's placeholders could
not be resolved), `ingest_failures` (failed model ingests, retried with the same offsets),
`model_state_resyncs` (backend state resynchronised after an offset gap), `traces` (trace
files of the run with `--traces-dir`, else empty), `superseded_traces` (only when an earlier
run's trace directory of the pair was moved aside), `sensorium` / `cases` (the
condition's opt-in packet parts), `error` (also
set when the run was ended early because the backend connection was lost or an agent's
model state became unhealthy).

## Summaries

`<out>.summary.json`: one object per condition (episodes, errors, success rate, mean
time, success rate over dependent / independent episodes (`null` if none), mean over
episodes of the per-episode decision/transport/queue p50/p95/p99, mean messages/bytes per task, mean payload
items/bytes per episode, mean backend calls/time, max peak RSS, summed
stale/duplicate/invalid/cancelled/unresolved/intervention counts, summed request
timeouts / rejected coordination actions / reassignments, mean coordinator decisions,
mean committed decisions per kind, `task_rate` = correct root tasks / root tasks over all
episodes, and `defer_share` = committed `defer` decisions / committed decisions over the
error-free episodes). `<out>.summary.md`:
the same as a table, headed by the transport/backend/policy
labels (and a note when the deterministic-test backend was used), ending with the
"tasks solved" and "defer share" columns.

With the deterministic-test backend and `--generate 12 --seed 1` (local): `multi-comm`
100% (dependent/independent 100%/100%, 1.2 payload items / 62 B per episode),
`multi-no-payload` 50% (0%/100%, 28 unresolved replies), `multi-all-payload` 100% (1.7
items / 89 B: the extra items are useless bytes), `multi-no-comm` 0%, `single-agent`
100%. These numbers reflect the rule table, not a model.

## Sensorium and case-memory ablations

Conditions `<base>`, `<base>+sensorium`, `<base>+cases`, `<base>+sensorium+cases`
(docs/ARCHITECTURE.md, "Sensorium" and "Case memory"; design MODEL_NOTES §16). What
matters: **episodes and root tasks solved** (`success_rate`, `task_rate`) and the
**defer share** (`defer_share`; the real-model failure mode is 92–99 % `defer`).

### Deterministic-test backend (CPU, linux-host-b, 2026-09-28)

Rule table, no ML: this proves the plumbing, not an effect. Train store
`runs/memory/det/cases_train` came from 20 generated train episodes (seed 9101: 8
hierarchical, 8 cooperative, 4 small-team growth; 897 cases), digest `2436d3bc…`.
Every suite × all four conditions: 100 % episodes, 100 % tasks, 0 % defer.

| suite | base | episodes/condition | mean backend calls (base / +s / +c / +s+c) |
|---|---|---|---|
| suite-v2 | multi-comm | 12 | 30 / 30 / 30 / 30 |
| suite-hier-v1 w4-d2 | hierarchical | 6 | 51 / 50 / 51 / 52 |
| suite-hier-v1 w16-d2 | hierarchical | 6 | 158 / 158 / 160 / 160 |
| suite-hier-v1 w16-d3 | hierarchical | 6 | 221 / 220 / 222 / 224 |
| suite-growth-v1 | dynamic-hierarchy | 4 | 126 / 127 / 134 / 137 |

In the w4-d2 traces, every `+sensorium` decision carries `sensorium` and ≥ 9 `self.*`
facts, and every `+cases` decision carries 4 hits. The largest packet was 2 394 B with
both parts on (1 038 B base), under the adapter's 6 KiB `max_packet_bytes`. The evals
appended 23 716 `retrieval` rows as split `test`; the store digest did not change.

### GPU result (gb10-node-3, 2026-09-28)

`python/scripts/flywheel_round.sh` round 2, `stage_remote_ablation`: 56 real-model
runs (14 scenarios × four conditions), `hybrid`, deterministic communication,
120 s timeout, **fusion off**, two adapters sharing one GB10 with resident djev.
Every condition used the *selected* round-1 bundle
`runs/coord/smoke/best/bundle`: the round-2 checkpoint guard chose `init`.
The `+cases` store was `runs/cases/train` (623 train cases; digest
`6d316cd5…`); eval usage had split `test`.
Summaries and traces: `runs/teach/r2/ablation/{hier_w4d2,growth_v1,suite_v2}/`.
All 56 runs reported zero errors.

| suite (scenarios) | base (episodes; tasks; defer) | +sensorium | +cases | +both |
|---|---|---|---|---|
| hierarchical w4-d2 (6) | 0/6; 0/6; 93% | 0/6; 0/6; 93% | 0/6; 0/6; 0% | 0/6; 0/6; 0% |
| dynamic growth (4) | 0/4; 0/4; 73% | 0/4; 0/4; 71% | 0/4; 0/4; 0% | 0/4; 0/4; 0% |
| suite-v2 multi-comm (4) | 1/4; 7/8; 65% | 0/4; 6/8; 73% | 0/4; 0/8; 9% | 0/4; 0/8; 9% |

The apparent defer reduction with cases is **failure**, not progress: e.g. the
hierarchical case run on episode `2026006078` retrieves four cases, then `c0`
commits `complete` as its first decision, with no messages and an incorrect root
task. That run has no rejected action; the most similar stored case recommends
`search_local`, not `complete`. Across the suite, cases finish in 0.28–0.44 s
per episode, versus 63–120 s for base. This is observed negative transfer from
adding case evidence, not evidence of successful coordination.

The gate for enabling a packet augmentation is ≥10-point defer reduction
**without any loss of tasks solved** across the paired scenarios. Neither
augmentation qualifies: sensorium gives no meaningful defer reduction and loses
one suite-v2 task; cases lose all seven suite-v2 base tasks. Both remain off for
collection and serving. A new policy trained on augmented packets would require
its own held-out, outcome-guarded evaluation before enabling either; merely
labelling these prematurely completed `+cases` traces is not a remedy.

## Frozen v7 selected-bundle TRAIN-only diagnostic gate

The separate [v7 plan](../runs/coord/learned_bundle_coop_train_20261003_v7/plan.json)
(SHA-256 `119eacc56c6de5d09024f481746d60a37e63921e7c6f22734c0cbee3c6bc4f35`)
fixed six new prospective TRAIN sources and seven ordered arms per
source: `static-hierarchy`, `hierarchical`, `multi-comm`,
`multi-no-comm`, `drop:all:1`, `flat`, `single-agent`. The Rust CLI
applied the frozen 180,000-ms episode timeout **before** scenario
identity/condition transformation; solo inherited the same-source
multi-comm budget, not a new or unlimited one. Static/hierarchical/
multi-comm have the same effective hierarchy topology with growth
off; never count their parity as independent effects. Selected
LoRA/action/coordination training does **not** make rule communication
a learned comm head, and absent `--djev-url` leaves bundle fusion
unapplied.

The sole runner and frozen analyzer both exited zero. Independent
read-only verification of the original
[analysis](../../../rwkv-clm-data/gb10-node-2/runs/coord/learned_bundle_coop_train_20261003_v7/outcome/analysis.json)
(SHA-256 `3fba6d241266b0bbd27b31d0e86eb17a75298dc193c1246491bb851d26528efd`)
matched 42 ordered rows to 42 progress markers, source/condition
scenario hashes, 42 trace files and 42 scenario files. Across 7,804
trace events, all 864 protocol checks were valid, none were
`delivery_failed`, and there were zero rejected/model/ingest-resync
or non-drop request-timeout errors. Of 450 sends, 414 were received
and 36 deliberately dropped; all 12 drop request-timeout ingests
were linked to the dropped request IDs. No-comm had zero traffic
and request timeouts. Solo's six inherited budgets were
330/362/66/56/74/54, none exhausted. Both Rust's weak
whole-answer predicate and the stronger expected-per-rendered-field
criterion were checked, with **zero whole-answer false-positive
roots**. Source-authorized local reopen was witnessed for 505's
corrected shared orbit document and 504's solo-owned orbit update;
unrelated reopen was not inferred. The retained
`launch-v7/analysis.error` (`SystemExit: 0`) is a sidecar wrapper
catching its own successful `sys.exit`, **not** a failed analyzer.

The valid `TRAIN-ONLY-DIAGNOSTIC` is a
[within-TRAIN negative for learned cooperative advantage](RESULTS.md#separate-frozen-v7-selected-bundle-six-case-train-only-diagnostic-no-go),
**not** an engineering STOP and not a heldout, VAL, TEST, cohort,
population, learned-communication/fusion or deployment GO. No older
STOP was repaired, rerun or rescored; the complete
[four-host archive](../data/README.md#separate-frozen-selected-bundle-train-only-v7-diagnostic-retention)
preserves the original results and method-bound provenance.

## Running the authoritative gate on a busy host

`python/scripts/ratchet.py check` runs the whole pytest suite, and four optpilot trial tests use
sandboxed workers with CPU/time limits (`test_a_trial_cannot_reach_heldout_data_secrets_network_or_other_runs`,
`test_the_trusted_evaluator_scores_only_the_committed_bytes`,
`test_rejected_trials_leave_every_committed_state_byte_exact`,
`test_an_interrupted_run_restarts_to_the_same_bytes`). On a loaded workstation they time out
(`status: timeout` -> `rejected`, or the run finishing before it could be interrupted) and the
gate reports a regression the commit did not cause: measured 2026-10-28, two runs regressed at
load average 17-24 while the same four tests passed alone in 68 s. Before treating such a report
as a defect, run the four alone (`cd python && .venv/bin/python -m pytest -q tests/test_optpilot.py
-k "rejected_trials_leave_every_committed_state or interrupted_run_restarts or
cannot_reach_heldout_data or trusted_evaluator_scores_only"`), and run the gate when load is low:
the same commit then reports `RESULT: OK`.
