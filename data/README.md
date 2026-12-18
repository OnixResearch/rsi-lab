# Training data: registry and retention policy

We keep every piece of training-relevant data so the swarm can improve itself: runtime traces, simulator
episodes, teacher labels, prepared sets, models and eval outputs. This directory holds the **index** of
that data (`registry.jsonl`) and this policy. **No data content goes into git.** The data itself stays
under `runs/` on the hosts and in the replica.

## Rules

1. **Never delete outputs.** Nothing in the repo deletes a run output, cache, label, model or trace.
   A writer that would replace one moves the old copy aside as `<path>.superseded.<n>` (next free `n`):
   - `swarm eval --traces-dir`: an earlier run's pair dir. The eval record's `superseded_traces` says
     where it went.
   - `bundle.save_bundle`: a previous bundle.
   - the trainers' `best`: `train/trainer.py`, selflearn `best/bundle`.
   - Stage D `policy/<which>`.
   - a DAgger round's `train/` from another fingerprint.
   - the demo's `trace.jsonl` and `metrics.json`.
   - `outcome.json`.

   Removing any output, superseded copy or replica needs **explicit approval from the user** in the
   conversation. That applies to agents, scripts and cleanup jobs alike. Temporary `*.tmp` staging dirs
   and adapter sockets are not outputs.
2. **Label caches are irreplaceable.** Every teacher call spends subscription quota:
   - teacher `cache.sqlite` / `calls.jsonl` (`runs/teach/*`);
   - djev read caches (`djev_reads.sqlite`, `djev_calls.jsonl`);
   - oracle labels and converted teacher episodes.

   Register each one and replicate it as soon as its job ends.
3. **Real-model runs always capture outcomes.**
   - `run_runtime_eval.sh` exports traces by default (`TRACES_DIR` defaults to `$OUT/traces` unless the
     backend is `deterministic-test`; `TRACES_DIR=none` turns it off). `collect_traces.sh` always does.
   - `run_runtime_eval.sh` and `run_runtime_demo.sh` write `$OUT/outcome.json` (see below), so every run
     directory is outcome-labelled training data.
4. **Privacy classes.** Every entry has one:
   - `synthetic`: simulator or runtime data generated here.
   - `public:<license>`: e.g. the pinned MiMo snapshot, `public:apache-2.0(XiaomiMiMo)`.
   - `teacher-labelled:<models>`: labels from omp teachers or djev, and everything trained on them.
   - **`private:noble`**: the noble corpus, and everything trained on or encoded from it (selflearn, the
     action cache). It is never sent to a teacher or any external API, and never published.
   - **`private:omp-metadata`**: retained subscription preflight/account metadata. Keep the containing
     evidence unit private even when its task data are synthetic; record teacher provenance separately.
     Account identifiers are not included in teacher prompts or published with the registry.
5. **Two locations at least.**
   - Primary copy: gb10-node-3 `~/git/rwkv-clm/runs`.
   - Replica: gb10-node-2 `~/rwkv-clm-data/<id>`, pushed from e442 over ConnectX (`dspark-worker`).
   - linux-host-b's fetched copies count as a third location.
   - Artifacts that exist only on linux-host-b or bonsai are copied to e442 `~/rwkv-clm-data/<id>` first.
   - Copies use `rsync -a --mkpath` under `nice`/`ionice`, **never `--delete`**, and are then
     digest-verified.
6. No paid storage, no publishing, no sudo or system configuration.

## Harbor source investigation (2026-10-18)

`runs/harbor/fetch-retirement-20261018` is an `eval`/`synthetic` retention unit for
the first real-Rust Harbor integration. It retains both complete four-arm reports,
actual answers, independent verifier rewards, traces, action cache, adapter
provenance, resource/cancellation receipts, the failed first preflight and pinned
source/diagnostic archives. `outcome.json` uses Harbor rewards, never the public
scenario's empty-expected-map runtime self-score. Replica paths and verified tree
digests are recorded in `registry.jsonl`.

CPU scores are **1/0/1/1**; real hybrid scores are **0/0/0/1** (solo/no-comm/comm/rules).
These exposed, one-task integration diagnostics are not sealed evaluation, teacher
labels, a cooperation-quality estimate or a speedup. Optional Djev fusion was not
applied; solo also recovered an ingestion timeout. Selected model/bundle artifacts
remain unchanged. See [RESULTS](../docs/RESULTS.md#harbor-investigation-harness-2026-10-18).

`runs/harbor/fetch-retirement-attribution-20261018` separately retains CPU-only
retrospective score/input attribution and the prewarm default-assignment repair.
Its observations bind to the original manifest without modifying that unit or
relabelling its failed trials. It includes the original helper failure, fixed
socket-CLI receipts and source snapshots; it is not new model evaluation or
training data. Both units' replica digests are indexed independently.

## Native TRAIN action-selection diagnostic (2026-10-18/19)

`runs/coord/action-selection-train-20261018` is an `eval`/`synthetic` retention unit for
the native action-selection diagnosis. It retains the frozen plan lineage (`plan.json`,
`plan-v2`…`plan-v5`, including every pre-model harness correction and its
supersession receipt), the three fresh TRAIN fixtures and the independent expected-answer
checker, the CPU controls, the real-model attempts (`model/` holds the one trial observed
before the state-isolation fix; `model-v3/` holds the complete 12-trial set), every
per-decision score sidecar, the state-boundary receipts, and the GPU custody/service
lifecycle receipts. Real-model results are 1/9 hybrid and 3/3 rules on exposed TRAIN
episodes, one repetition; they are not sealed evaluation, a cooperation-quality estimate,
a speedup or training data. A simulator/runtime parity receipt (`sim-parity.json`) compares
the `rwkv-clm-sim/15` deterministic-test mirror with the rules-arm traces. The selected
bundle and Djev configuration are unchanged. See
[RESULTS](../docs/RESULTS.md#native-train-action-selection-diagnostic-2026-10-1819).

`runs/coord/action-audit-20261020` is an `eval`/`synthetic` retention unit for the
read-only audit of already-retained hybrid traces. It holds the audit script, the
per-trace/per-condition JSON for the 96 sealed traces and the three Harbor traces, and a
scope record with the exact plan/report/bundle/binary identities, metric definitions and
caveats. Results are behavioral (idle-acquisition stalls 526/1609 sealed and 70/75
Harbor; 21/24 sealed single-agent traces complete prematurely); they are diagnostic
only, not training, selection or promotion data. The metric is tracked as
`python/scripts/action_audit.py` (tested in `python/tests/test_action_audit.py`); its
output matches this unit's totals, groups and per-trace inputs exactly.

## Acquisition calibration (2026-10-20)

`runs/coord/acquisition_calibration_20261020` is an `eval`/`synthetic` unit for the
bundle-pinned acquisition calibration: plan lineage, the fresh `/15` Stage D pool
identity, 236 train points and 104 val points, the selected report, attempt histories
and custody receipts. `runs/stage_d/acq_cal_20261020` holds the regenerated pool whose
manifest binds `rwkv-clm-sim/15` (the 2026-09 pool's `/5` manifest is refused by current
code); its action embeddings live in `runs/cache/embeddings.sqlite` and are regenerable.
The A/B evidence (plans v6/v7, the wiring-defect run, the corrected off/on arms and
their audits) is retained in `runs/coord/action-selection-train-20261018`. The sidecar
is opt-in and remains disabled by default; these exposed TRAIN-pool runs are not sealed
quality or training data. See
[RESULTS](../docs/RESULTS.md#bundle-pinned-acquisition-calibration-2026-10-20).

`runs/coord/progress_calibration_20261020` is the follow-up one-rule progress
calibration unit: plan, 249 train / 104 val points, the selected report, logs and
custody. Its A/B (`plan-v8` harness refusal and `plan-v9` corrected off/on arms with
audits) lives in `runs/coord/action-selection-train-20261018`. The sidecar remains
opt-in; the `on` arm solves 7/9 hybrid cases, with only the no-communication remote
cases failing. See
[RESULTS](../docs/RESULTS.md#one-rule-progress-calibration-2026-10-20).

The diagnostic unit also holds the fresh-seed paired validation: six new all-TRAIN
cases, a frozen decision rule, the CPU controls, both arms' receipts and traces, the
tracked audit of both arms, and `sealed/report.json` (PASS: 7 gains / 0 losses,
timeouts 6→2, idle stalls 378→0, one margin-boundary residual). The sidecar was opt-in at that point.

`runs/coord/progress_calibration_v2_20261020` is the refit after the unconditional
premature-completion repair (pool validation unchanged), and `sealed2/` in the
diagnostic unit holds the second fresh-seed validation (PASS: 8 gains / 0 losses,
timeouts 6→2, premature completions 6→0) with its frozen rule and report. The sidecar was opt-in at that point; it is the
runtime default now.

`runs/coord/harbor_shape_refit_20261024` is the harbor-shape refit of the shipped
default: the frozen plan (`PREDECLARED.json` `5b7b3d54…`, one pre-run amendment recorded in
it), the refit pool `439635f3…` and the held-out pool `652a904c…` (both sim/15, the latter in
`runs/stage_d/harbor_shape_holdout`), one embedding store over three pools, the 401 MB
collection (`c8da3b32…`) with its `episodes.jsonl`/`points.jsonl` manifests, the fit
(`fbcf2b2e…`, margin 6.0), both held-out comparisons and the scored gate
`simulation-gate.json` (`a1f968f2…`). `runs/coord/sealed_harbor_shape_v4_20261024` is the
replacement seal against v3 (plan `d358dda3…`, 108 pairs, 0 gains / 0 losses, audit MATCH,
`seal-gate.json` `4908ebde…`); it is 6.8 MB so the auditor can rerun it from the raw
episodes. The sealed bytes shipped as
`python/src/rwkv_clm_adapter/defaults/progress-calibration-v4.json`; `LIVENESS_CALIBRATION=off`
is still the clean baseline. See
[RESULTS](../docs/RESULTS.md#harbor-shape-refit-of-the-shipped-default-2026-10-24).

`runs/coord/sealed_liveness_20261021` is the one-shot sealed test: eight unseen
scenarios, 48 matched pairs, one runtime binary, and the candidate arm differing only
by the pinned calibration. `report.json` is the unsealed result (19 gains, 0 losses);
`plan.json`, `sidecar/`, `suite/`, per-rep `adapter_info.json` and the custody log are
retained so the test can be audited but never reused for selection.
`audit.json` is the output of `python/scripts/sealed_report_audit.py`, which
independently recomputes the report from the raw episodes and the plan pins
(MATCH: 48 pairs, 19 gains, 0 losses).
That calibration (`progress-calibration-v2.json`) shipped as the runtime default for the bundle
it pins until `runs/coord/sealed_progress_v3_20261021` replaced it with
`python/src/rwkv_clm_adapter/defaults/progress-calibration-v3.json` (the resolvable rule; plan,
refit, held-out comparison and gate in `runs/coord/progress_calibration_v3_20261021`);
`LIVENESS_CALIBRATION=off` is the clean-baseline sentinel.
`runs/coord/sealed_liveness_default_20261021` is the production-path seal: the
candidate loads the shipped default with no flag, the baseline runs `off`, and the
result is 13 gains / 0 losses with an independent audit MATCH.
`runs/dagger/sidecar_cpu_smoke_20261021` is the one-round CPU path proof of the sidecar in DAgger
(held-out point accuracy 0.000→0.167; success saturated). `runs/dagger/sidecar_gpu_1round_20261021`
is the real sim/15 round: the predeclared gate is NO-GO (single-agent success 1.000→0.994, held-out
points 0.571→0.633), so the selected bundle is unchanged; the full Stage C and result units are on
linux-host-a and gb10-node-3.

`runs/coord/adapter_profile_20261021` is the adapter per-decision profile and serial-vs-batch
measurement (52–53 ms warm score dominated by the RWKV read; 8-way batch 6,318 ms vs 424 ms serial).

`runs/optpilot/pilot_v1_20261022` is the optimizer-proposal pilot (issue #3). It holds:

- `protocol.json`, the frozen protocol, pinned by sha256;
- `data/`, the four hash-pinned synthetic partitions;
- `ckpt/<digest>/`, every committed checkpoint (safetensors + JSON, read-only);
- `trials/<key>/`, every trial's output, rejected ones included;
- `attempts.jsonl`, the append-only hash-chained attempt records;
- `report.json`, the outcome: the decision is stop.

`python/scripts/optpilot.py verify --run <dir>` re-checks all of it.

`runs/coord/headroom_probe_20261022` is the headroom probe of the shipped default. It holds:

- `decision-rule.json`, frozen before any episode, and the `scripts/` it pins by sha256;
- `seal/`, the sealed growth and hierarchy-w16 groups: plan, suite, both arms' raw episodes,
  traces and adapter info, `report.json`, and `audit.json` (MATCH, 36 pairs);
- `rules-reference/`, the CPU deterministic-test runs on the same suite;
- `harbor-cpu/`, `harbor-default/` and `harbor-off/`, the Harbor launcher reports and job
  directories, adapter info before and after, and prewarm receipts;
- `custody/`, the service state, GPU preflight and lifecycle log;
- `probe-gate.json`, the scored rule: NO-ADOPTION, with Harbor headroom.

Its episodes and traces are test-only, never training or selection input. See
[RESULTS](../docs/RESULTS.md#headroom-probe-growth-16-worker-trees-and-harbor-under-the-shipped-default-2026-10-22).

`runs/coord/warmup_smoke_20261022` is the adapter warm-up smoke: `smoke-rule.json` and the
`scripts/` it pins; `warm/` and `cold/`, the runner with and without a warm-up from empty kernel
caches (each with `kernel_cache.json`); `seal/`, a 12-pair smoke seal with its warm-ups, report
and audit; `custody/`; and `smoke-result.json` (FIXED). Test-only. See
[RESULTS](../docs/RESULTS.md#adapter-warm-up-removes-the-cold-start-stall-2026-10-22).

`runs/harbor/report-publication-20261022` holds the second Harbor task's runs:
`harbor-rule.json` and the `scripts/` it pins; `cpu/`, the deterministic-test control;
`default/` and `off/`, each with adapter info before and after, its warm-up records,
`kernel_cache.txt` and two launcher trials (Harbor job directories, verifier rewards, traces);
`custody/`; and `harbor-gate.json` (UNSTABLE). Test-only. See
[RESULTS](../docs/RESULTS.md#second-harbor-task-report-publication-2026-10-22).

`runs/harbor/trials-20261022` holds the repeated Harbor trials: `trials-rule.json` and the
`scripts/` it pins; `cpu/`, both tasks' deterministic-test controls; `blocks/d1`, `o1`, `o2`
and `d2`, each with its mode, adapter info before and after, warm-up records,
`kernel_cache.txt` and eight launcher runs (`<task>-<k>/`, with Harbor job directories, verifier
rewards and traces); `custody/`; and `trials-gate.json` (default cooperative arm RARE, solo
HELPS). Test-only. See
[RESULTS](../docs/RESULTS.md#harbor-trials-solo-reliable-cooperative-rare-2026-10-22).

`runs/comms/matrix-20261023` is the comms-only matrix (deterministic-test, no ML): `rule.json`
and the `bin/swarm`, `driver.sh`, `n2.sh`, `score.py` and `jobs.txt` it pins; `run-all.sh`;
`inproc/local` and `inproc/loopback`, the `swarm eval` records and traces of 180 jobs each;
`mp/<job>` and `xh/<job>`, each job's keys, configs, both nodes' logs, data dirs and traces,
and the controller's `metrics.json`; `bench/` and `kill/`, the network benches and the
crash-and-restart runs; Tailscale path snapshots; `score.json` (the frozen verdicts) and
`explore.json` (exploratory readings). The keys are throwaway identities of these runs. See
[RESULTS](../docs/RESULTS.md#agent-to-agent-channel-2026-10-23).

`runs/comms/realmodel-transport-20261023` is the paired real-model transport check: `rule.json`
and the `scripts/` it pins; `smoke-loopback/`, the one-episode mechanics smoke before freezing;
`A1`, `B1`, `B2` and `A2`, each adapter lifetime's adapter info, warm-up records,
`kernel_cache.json` and two repetitions (`rep-<i>/eval.jsonl`, `outcome.json`, traces);
`custody/`, the service state, GPU preflight and lifecycle log; and `score.json` (no
difference, 0 of 88 pairs discordant; validity not met: A1 compiled kernels after its
warm-up). Test-only. See [RESULTS](../docs/RESULTS.md#real-models-in-process-against-iroh-loopback).

`runs/harbor/nodes-20261023` holds the multi-node Harbor trials: `rule.json` and the `scripts/` it
pins; `smoke/`, the pre-freeze mechanics smoke (the node-per-agent arm once on crash-recovery and
once on message-delivery, not scored); `cpu/`, the deterministic-test controls of all four tasks
and six arms; `blocks/b1` and `b2`, each with adapter info before and after, its warm-up records
(including node-per-agent warm-up runs with their node directories), `kernel_cache.txt` and, per
task and trial, the arm order and two launcher runs (`<task>-<k>-a`: single-agent and the first
cooperative arm; `-b`: the second), whose Harbor job directories hold the verifier rewards, every
node's configs, logs and traces; `custody/`; and `gate.json`, the scored rule. The node keys are
throwaway identities of these runs. Test-only. See
[RESULTS](../docs/RESULTS.md#harbor-with-one-node-per-agent-2026-10-23).

## Registry

`python/scripts/registry.py` (stdlib only) runs from the repo root on linux-host-b and reaches the other hosts
itself: remote hosts through `scripts/remote.sh`, gb10-node-2 through e442's `dspark-worker` alias.

```sh
P=python/.venv/bin/python
$P python/scripts/registry.py scan --host gb10-node-3 --write   # (re)index a host's runs/ (units + nested)
$P python/scripts/registry.py register --host gb10-node-3 --path runs/teach/collect_r2/hier \
    --kind raw --privacy synthetic --producer "<commit> job <name>" [--labels ..] [--splits ..] [--regen ..]
$P python/scripts/registry.py replicate                  # e442 -> a0a0 (routes: bonsai->linux-host-b, linux-host-b->e442, a0a0->e442)
$P python/scripts/registry.py verify                     # recompute every copy's digest (exit 1 if any is not ok)
$P python/scripts/registry.py status                     # totals; unreplicated / missing / mismatch / stale / unavailable
$P python/scripts/registry.py outcome runs/<run> [--head <bundle or projection dir>]   # write outcome.json
```

**Units.**
- The unit of the index is a child of `runs/<top>/`, or `runs/<top>` itself when it has fewer than two
  subdirs. Loose files under `runs/` are units too.
- Inside a unit, model dirs (`bundle`, `best`, `policy_best`, `policy/<which>`, DSRs `template.json`) and
  label caches are also indexed as **nested** entries (`part_of`). They are verified on their own, copied
  with their unit, and not added to the byte totals twice.
- Explicitly registered paths (`register`, e.g. teach's round-2 sets or `runs/cases/<split>`) take precedence:
  `scan` splits any unit that contains one into its children, so units and registered paths stay disjoint.
- Replicas live under `~/rwkv-clm-data/<origin host>/<origin path>` (units of one host never nest).

**Entries.** One JSON object per line, keyed by `id`, the repo-relative path. A copy whose content
differs from the registered one is a different artifact and gets its own id, `<path>@<host>`.

| field | meaning |
|---|---|
| `kind` | `raw` (traces, sim episodes, snapshots, generations), `labels`, `derived` (caches, prepared sets; `regen` says how to rebuild), `models`, `eval` |
| `privacy` | see rule 4 |
| `bytes`, `files`, `tree_sha256` | sha256 over the `relpath\0sha256(file)` lines in `registry.py` walk order: each directory's files, sorted by name, come before its subdirectories, which are walked depth-first in name order. This is not a global sort of the paths, so a plan's globally sorted digest of the same tree can differ (see [Cooperative DAgger](#cooperative-dagger-coop_dagger_20261001-retention-and-privacy)); sockets and locks are skipped |
| `origin` | where it was produced. The content there may grow; its latest digest is canonical, and older copies become `stale` until `replicate` refreshes them |
| `locations` | `{host, path, bytes, files, tree_sha256, status: ok\|mismatch\|missing\|stale\|unavailable, verified_at}` |
| `created`, `producer`, `revisions`, `labels`, `splits`, `regen`, `notes`, `part_of`, `rel` | provenance |

Offline hosts are recorded with `register --unavailable`. linux-host-a's `runs/` was thought gone (docs/RESULTS.md)
until 2026-10-16, when it was found there and copied to linux-host-b and gb10-node-3 (see [linux-host-a `runs/`](#linux-host-a-runs)).

## `outcome.json`

Written to the run dir root, next to `eval.jsonl` and `traces/`:

```
{format: "rwkv-clm-run-outcome/1", run_dir, created,
 episodes: [{episode, episode_hash, condition, success, tasks, tasks_correct, timed_out, elapsed_ms, error,
             traces, backend, comm_policy}],
 totals: {records, success, tasks, tasks_correct, timed_out, errors},
 adapter: {runtime_revisions, bundle},          # from adapter_info.json
 head: {path, tree_sha256, bytes} | null,       # the bundle / projection / policy that scored the run
 launch: {nonce, sha256} | null}                # the run's launch.json (repro.py launch), when it has one
```

## Generations, reproduction manifests and guides (issues #21, #23)

A registry entry is a **mutable alias**: `verify` makes a changed origin digest canonical. A **generation**
freezes one content digest of an alias, for a selected checkpoint or a finished run. Generations live in
`data/generations.jsonl`, which is append-only and never rewritten by `scan` or `verify`.

```sh
$P python/scripts/registry.py freeze --id <registered id> [--incomplete] [--parent <generation>...] [--notes ..]
$P python/scripts/registry.py generations [--id <id>]
$P python/scripts/registry.py resolve <generation, 12+ hex digits>
$P python/scripts/repro.py export runs/<run> --suite <the scenario files it ran> --out M.json \
    --tolerance METRIC=N... --tolerance-reason TEXT [--tolerance-kind rerun|bit-exact] \
    [--bundle <dir>] [--parent <generation>...] [--changes <reasons.json>]
$P python/scripts/repro.py resolve M.json --search <dirs>... [--results <copy of the run>] [--out-dir <OUT>]
$P python/scripts/repro.py guide M.json --out REPRODUCE.md
$P python/scripts/repro.py audit M.json <run dir>
```

**Freezing.**
- `freeze` hashes the origin live. It refuses when the origin's bytes are not the ones the alias names
  (run `verify` first).
- It refuses an artifact with no completion marker at its top level (`bundle.json`, `projection.safetensors`,
  `round.json`, `outcome.json`, `prepared.json`) unless `--incomplete` labels it so.
- A generation record holds the digest, the alias id, `complete`, `kind`, `privacy`, `parents`, and the copies
  that held those bytes when it was frozen.
- Lineage is copied verbatim from the artifact's own record, never inferred from directory names:
  - for a bundle, `bundle.json`'s component hashes, data manifests and DAgger provenance;
  - for a DAgger round, its fingerprint, projections and components.

**Resolving.**
- `resolve` hashes every known copy live: the frozen copies, the alias's locations, and any entry with the same
  digest. Only copies whose digest is the generation's count.
- A copy that now holds other bytes is refused, naming the generation those bytes are if one is frozen. So are
  a missing copy and a copy on an unreachable host.
- If none verifies, it exits 1. The alias's current bytes never stand in for an older generation.

**Launch records.** `run_runtime_eval.sh` writes `launch.json` into each run dir before the measured eval
(`repro.py launch`). It holds:
- a nonce, the start time, the host and its accelerator class;
- the launch environment: the Python interpreter and version, `uv`, and the devenv, nix-shell and venv
  markers;
- the source commit, with the digest and file list of any uncommitted diff;
- the `Cargo.lock` and `python/uv.lock` digests, and the launcher's own digest;
- every launcher knob set in the environment, with the launcher's literal defaults.

The knobs are every variable the launcher reads with `${NAME:-...}` or `${NAME:?...}`. `registry.py outcome`
binds `outcome.json` to the launch by its nonce and sha256. A resumed run gets a new launch; the earlier
record is kept as `launch.json.superseded.<n>`.

**Reproduction manifests** bind a runtime-eval run by content, using what the run itself recorded:
- the `swarm` binary sha256 and the adapter source sha256 (`service._adapter_source_sha256`: every `*.py` of
  the package);
- `bundle.json`'s sha256 with its components, and the liveness calibration's sha256;
- each scenario file's sha256 (every episode of `eval.jsonl` must be bound);
- the full `eval.jsonl.identity.json` (policy, latent, growth, ingest window) without its traces path;
- the digests of the result files and of `traces/`;
- any frozen parent generations (`--parent`, e.g. the DAgger round a bundle came from);
- the launch record, when the run has one;
- the expected metrics per condition and per episode, recomputed from `eval.jsonl`;
- an explicit tolerance: per-condition bounds on `success`, `tasks_correct`, `timed_out` or `errors`. Its
  kind is `rerun`, or `bit-exact`, where every bound is 0 and every episode must match. It needs a reason;
  a manifest without one is refused;
- the change record;
- search hints from the run's own records: the `swarm` path from `swarm.sha256`, the run dir and the
  checkout above it, and the bundle and scenario dirs;
- the digests of the tooling export copies into `tooling/` beside the manifest: `repro.py`, `registry.py`,
  `run_runtime_eval.sh`, `pipeline_lib.sh` and `admission.py`.

**The change record** lists every setting override and source patch of the launch, each with a one-line reason
from `--changes` (`{"reasons": {"KNOB" or "source": "why"}, "workarounds": [{"what", "why"}]}`). Export
refuses a change without a reason.
- A setting override is a knob set at launch outside the experiment's design that differs from the launcher
  default.
- The design knobs are `BACKEND`, `COMM`, `OUT`, `SUITE`, `CONDITIONS`, `BUNDLE`, `POLICY`, `PROJECTION`,
  `EVAL_REPEATS`, `WARMUP_SUITE` and the `REPRO*` knobs.
- A source patch is an uncommitted diff, or a source that is not a git checkout.

`exported_from` records the checkout that wrote the manifest; it is provenance only.

`resolve` finds each input by digest under `--search`, in any layout and under any names. It follows
symlinked directories (checkouts link `runs/` and models elsewhere), visiting each real directory once.
- A bundle counts only when every component file matches `bundle.json`.
- Each parent generation needs a copy that `resolve` verifies; one retrained in place fails it.
- `--results` checks a copy of the run's outputs.
- Anything missing or tampered fails the resolve.
- On success it prints a draft `run_runtime_eval.sh` command, cd'ing to the checkout whose adapter source
  matched and repeating the original's setting overrides. Nothing is run, promoted or selected.
- The draft sets `ACCEPT_V2_TEXT_ARTIFACTS=1` when the run's identity records that it served a v2-template
  artifact: the projection revision ends `|text:v2-artifact-on-v3`.
- It lists in `needs_reasons` the setting overrides its draft creates. A reproducible rerun's `REPRO_CHANGES`
  needs a reason for each.

**Guides.** `guide` writes `REPRODUCE.md` from the manifest alone, and names the manifest's sha256. A guide's
directory (`REPRODUCE.md`, `manifest.json`, `tooling/`) is self-contained: its commands run
`python3 tooling/repro.py`, which needs only Python 3.10. The guide has:
- the tooling, with its source commit and digests;
- the environment pin: source, host class, locks, runtime, bundle components, calibration and memory model;
- what the launcher needs from its environment;
- the inputs, with the `resolve` step and the search hints;
- the original launch command and the conditions, seed and timeouts;
- for a run without a launch record, the steps that make a rerun auditable:
  - copy `tooling/` into the matching checkout's `python/scripts/`, outside the adapter package, so its
    digest holds;
  - take the accelerator admission with that copy when the checkout predates #20;
  - record both steps as workarounds;
- the expected results with the tolerance and its reason;
- the change record;
- the `audit` step.

**Audits.** `audit` first checks the run's own receipt. It fails a run with:
- no `launch.json`, `outcome.json`, `eval.jsonl` or identity;
- an `outcome.json` not bound to this launch (copied from another run);
- totals or per-episode outcomes that do not recompute from its `eval.jsonl` (edited by hand);
- traces outside the launch's run dir (an `eval.jsonl` from another run), or traces missing.

Then it checks the run against the manifest:
- **The run the manifest names** (the same launch nonce): every result file and the traces must be the bytes
  the manifest binds.
- **Any other run, a reproduction:** it needs the same `swarm`, adapter source, bundle, calibration,
  scenarios and conditions, and every metric within the tolerance.

The verdict lists every check it made in `performed`. `receipt` and `checks` hold the problems, empty when
it passes.

**Pilots (docs/RESULTS.md, "Reproduction from a guide").** In each, a fresh operator reran
`runs/latent_swarm_d1/off/rep-0` from its guide alone.
- **Pilot 1:** not reproduced. The tooling was unreachable from the host.
- **Pilot 2:** reproduced within tolerance, with the audit passing, in 9 minutes.

Each pilot's gaps are folded back into this template.

**Reproducible runs.** `REPRODUCIBLE=1` makes `run_runtime_eval.sh` write `manifest.json` and `REPRODUCE.md`
after each measured run. Before anything starts, `repro.py precheck` refuses a missing reason. It fails the
run when the launch record, `outcome.json`, the manifest or the guide cannot be written; without it, a missing
`outcome.json` only logs a warning. It needs these knobs:
- `REPRO_TOLERANCE` (e.g. `success=2`) and `REPRO_TOLERANCE_REASON`;
- `REPRO_TOLERANCE_KIND` (`rerun` by default);
- `REPRO_CHANGES`, the `--changes` file, which a setting override or patch requires.

Manifests, guides and generation records carry digests, privacy labels and diagnostic paths, never
artifact bytes.

**Real check (2026-11-07).** `runs/latent_swarm_d1/off/rep-0`, made on linux-host-a:
- **linux-host-b:** resolving the manifest found the bundle, the calibration, the 24 scenario files and the results.
  It failed closed on the runtime: this checkout's `swarm` (5fd7cf69) and adapter source are not what ran
  (ff760d88, 4b297294).
- **linux-host-a:** it resolved. The bundle came from `~/rwkv-clm-harbor-20261018/selected/bundle`, another layout,
  with every component verified. The binary and the adapter source came from `~/rwkv-clm-swarm`.

**Freezing fleet artifacts.** The ratchet holds registry `unreplicated` at 0. Freeze an alias that has copies
on two hosts: a new single-host explicit entry would count as unreplicated. The selected bundle is today
indexed only inside the `runs/coord/r2` unit; ratchet's `bundle` baseline already pins its digest.

## Cooperative DAgger (`coop_dagger_20261001`): retention and privacy

Method and status: docs/TRAINING.md, "Cooperative team DAgger". The rules above hold; this plan adds:

- **Copies.** Direct SSH with named `rsync -a --mkpath` file lists, never `--delete`, then SHA-256
  verification of every file on the receiving host. Never use `scripts/remote.sh sync|run|job start` or
  `registry.py` on these Spark paths: `registry.py` reaches remote hosts through `remote.sh run`, which
  syncs with `--delete`. Registry entries are made on linux-host-b from digests taken over direct SSH;
  the raw and control-archive rows below were appended to `registry.jsonl`, not by `registry.py`.
- **Registry row** `runs/coord/coop_dagger_20261001/cohort/raw` (`raw`, `synthetic`, explicit; verified
  2026-10-01 UTC). It covers all of `cohort/raw`, 2,626 files, 810 dirs and 73,831,809 bytes, with
  status `ok` at three locations: the origin on the isolated gb10-node-3 stage and the replicas on
  gb10-node-2 and gb10-node-1. The replicas sit at `~/rwkv-clm-data/gb10-node-3/<id>`, the plan's layout,
  not under the origin path. The separately registered controls are not part of this raw row.
  Each host recomputed every file hash and the four digests below, and all match. All four hash `relpath\0sha256(file)`
  lines relative to `cohort/raw`, but in two different line orders, so they are not interchangeable:
  - `348c2ac1831d2996fc458efd6ee9d417e25c3cc715435d04097eaef600ab1b54`, the row's `tree_sha256`:
    all 2,626 files in `registry.py` walk order (see [Registry](#registry));
  - `5df2f3ae73600b7d58d29362bf9834ea2cadfd6b4746d857d32aff6a77075153`: the same 2,626 files,
    globally sorted, the plan format;
  - `3e19c5a7…` (1,420 scenarios and indexes) and `480e2087…` (1,206 `.gen` files): the two parts,
    globally sorted (next bullet).
- **Locations (2026-09-30).**
  - Raw v4 cohort, made on the isolated gb10-node-3 stage
    `~/git/rwkv-clm-coop-dagger-v4-e442/runs/coord/coop_dagger_20261001/cohort/raw/`, as two trees
    with separate digests (globally sorted `relpath\0sha256` lines relative to `cohort/raw`). The
    1,408 scenarios and 12 indexes are 1,420 files, tree `3e19c5a7…`, pinned by plan-v5. The nine Rust
    generation trees `{train,val,test}/{hw4,hw8,grow}.gen/` are 1,206 files, 795 dirs and 66,403,253
    bytes, tree `480e208721c1c112e34712314285f070840651871fb1aa028ccda01d4ba87356`, outside the
    plan-v5 pin. They hold only the suites, traces, eval records and logs of the `deterministic-test`
    generation runs: no learner output and no old held-out data. gb10-node-2 and gb10-node-1 each hold
    an independent, matching replica of both trees under
    `~/rwkv-clm-data/gb10-node-3/runs/coord/coop_dagger_20261001/cohort/raw/`. Each host recomputed
    both digests and every file hash itself, and all equal the source; copying the `.gen` trees left
    the `3e19c5a7…` tree unchanged on all three hosts.
  - Plans v1–v5 and `fit-budget-v5.json`: linux-host-b, both replica directories and the a0a0 GPU root
    `~/coop-v5/rwkv-clm` (the e442 stage has v1–v4). `lock-v4.json` and the locked binary: the e442
    stage and the a0a0 roots `~/coop-v4/rwkv-clm` and `~/coop-v5/rwkv-clm`.
- **Registry row** `runs/coord/coop_dagger_20261001/cohort/controls` (`eval`, `synthetic`,
  explicit; verified 2026-10-02 UTC). All 38 fixed control shards exited zero and the follower
  logged `ARCHIVE_DONE chain=FAILED`: 12,896 files / 397,270,855 bytes, no partials.
  gb10-node-3's isolated stage holds the source
  `~/git/rwkv-clm-coop-dagger-v4-e442/runs/coord/coop_dagger_20261001/cohort/controls/`;
  gb10-node-2 and gb10-node-1 hold replicas under
  `~/rwkv-clm-data/gb10-node-3/runs/coord/coop_dagger_20261001/cohort/controls/`.
  The follower (`tmp/retain_coop_v4_follower_20261001T022607/` on e442) copied committed
  shards with named `rsync -a --ignore-existing` lists, never `--delete`, and recorded hashed
  confirmations in `archived.jsonl`. All three hosts independently verified every file and
  the same registry-order tree SHA-256
  `f8831a0ac0c7ff0e25f1778b675b6220474105bbfe6706dd32f97b5f09192ffc`;
  each registry location has storage status `ok`. **Complete, replicated storage is not
  cohort certification:** the one v4 `certify` call exited 1 at the frozen scenario-mirror
  check before selection, leaving no certified `train-fit`, `train-check`, `val` or `test`
  manifest. This is not a quality `INVALID` or a learned `NO-GO`. The a0a0 GPU stage
  remains blocked from v5 L1/FIT/CHECK/VAL/TEST; none of those stage outputs was
  replicated, archived or certified.
- **Nothing is dropped.** Stages only create new files and directories; failed runs, partial stages,
  logs and score-feature sidecars stay. FIT data and model artifacts (traces, sidecars, FIT trace
  manifests, candidate bundles) are replicated only by named, non-deleting rsync with SHA-256
  verification to at least two Sparks.
- **Privacy.** Rule-only outputs are `synthetic`: scenario JSON and indexes, cohort manifests, and
  `deterministic-test` control and expert FIT runs with their traces. All model-derived outputs,
  including score-feature sidecars, trained residuals and candidate bundles, inherit the source bundle's
  restrictions and are never synthetic by default. The historical v5 proposal used a
  minimal GPU-root `data/registry.jsonl`; the current frozen v8 lineage instead binds
  **two separate, exact original LF-terminated registry-row sidecars**: the one historical
  controls-archive row and eight model-source rows, with their complete byte hashes, IDs,
  privacy classes and immutable mode 0444. They are not a full registry copy.
  `train/coop/cli.py` maps `runs/coord/r2` and the nine data paths in the selected
  `bundle.json` training config to their longest pinned source-row prefix. Unknown ancestry
  fails closed rather than becoming synthetic; model-derived output inherits
  `teacher-labelled:openai-codex/gpt-6-sol+omp-teachers+djev` and the pinned per-source
  privacy mapping. The v8 source/archive attestation SHA-256 is
  `df3d1fa7d760d2149781df6225838fbd9ddaf2c2fd47eea167b01c282962d7ce`, binding
  the original controls tree
  `f8831a0ac0c7ff0e25f1778b675b6220474105bbfe6706dd32f97b5f09192ffc`
  and raw scenario/index tree
  `3e19c5a745e2c7be9ce68bc1ccc7ea70e56f31cfec99c38dd72907f9c8920c1e`.
  Its first `certify` requested `test/flat/0064-0088`. That exact new shard
  finalized with two Rust exits zero and 24 aggregate cases. All 400 regular
  files / 5,036,793 bytes (including traces) have registry-order tree SHA-256
  `08ec1382293de1c86899c8d37bd478901a6a776c9459096f7142bd9edf9a8275`,
  independently checked on the isolated e442 origin and linux-host-b, a0a0 and
  6d1b copies. Nine new exact shard/attestation/sidecar IDs were appended to
  `data/registry.jsonl` (post-append SHA-256
  `2eb113b1aaa66e37cf560e37279165dc955faf9912e1a99c617b649d8113fa5c`);
  the original historical controls row was not changed. One post-shard
  `certify` requested `test/hier/0016-0032` next. That exact new hier shard
  finalized with two zero-exit Rust runs and 16 aggregate cases; 336 regular
  files / 20,222,072 bytes have registry-order tree SHA-256
  `31dd56f055009eaaeb81470b1daf89fc8b494bd2995410feccbc02ac1bd0740c`.
  E442, linux-host-b, a0a0 and 6d1b independently verified full file sets and
  hashes; its separate storage row advanced the registry SHA-256 to
  `a88a5ed40c06fe011d63adae4e6283665fb18c039e8923c873acfe82077295cd`.
  The one post-hier v8 `certify` exited 3 (`INVALID STOP`); one bounded
  source/attestation/selection diagnostic returned `status=invalid`,
  `first_absent=test/hier` without disclosing per-UID outcomes. The exact
  terminal mode-0444 `cohort/v8/INVALID-20261002T203124Z/summary.json`
  (2,253 bytes, SHA-256
  `2922be5197538127c0a5e825a1ea0b7994018262aa4df8df7128294464bcac07`)
  was separately copied and SHA/mode/size-verified on those same four hosts.
  Its one new `synthetic`/`eval` registry row SHA-256 is
  `7f0707e6daee0e5bb7bedd6033cbc7342fec974b3b3572cfd2a4cd3e8919fb4b`;
  post-append registry SHA-256 is
  `fc5eecdf257aebbbe0d2911d8e17411b9d2856a5f36d915ccf1e98f0c4c7b622`.
  The historical original controls row remains unchanged. Retain both new
  shards and the marker: verified storage is **not** eligibility or GO.
  No four v8 manifests, lock, learner FIT or model heldout result exists.

## Frozen TRAIN-only hierarchy calibration retention

The separate `coop_hier_train_cal_20261002` plan and runner are immutable
mode-0444 source artifacts (SHA-256
`486d87f23d4f7f8135eb81c968481c2a47e6d398860263e32cf145ba7150a1ca`
and `1ac33aa8b599b2a65f8966dd27c24bb84ed21c5ba4b39a22c78da22ad5892864`).
Their two explicit `derived`/`synthetic` storage IDs live under
`runs/coord/coop_hier_train_cal_20261002/frozen-source-486d87f2-1ac33aa8/`;
the original paths are the isolated e442 plan and runner, while their
versioned backups are under `~/rwkv-clm-data/gb10-node-3/<id>` on linux-host-b,
a0a0 and 6d1b. The original linux-host-b source files also remain in place.

After the one launcher ended at 2026-10-03 02:32:58 UTC with exit 0 and
its PID and matching producer process were absent, complete `pilot/`
and `pilot-launch/` were copied from the isolated e442 root using named
`rsync -a --mkpath --ignore-existing` and pinned SSH, without `--delete`,
overwrite or service action. Four independent full SHA-256 inventories
matched every regular file's path, content, mode and size, with no symlink
ancestors, symlink entries or partial files. The explicit `eval`/`synthetic`
pilot registry row (`runs/coord/coop_hier_train_cal_20261002/pilot`) covers
1,147 files / 69,868,749 bytes, registry-order tree SHA-256
`2307f9084ce4dedce70dc12f5bb4b31333a28b83bb755660a21a5a8a7cc952a8`;
its row SHA-256 is
`7e8d3e31c80c1966e328503037b5cd16dfda0f67cbb10886fe435df34641b85c`.
The separate `derived`/`synthetic` launcher row
(`runs/coord/coop_hier_train_cal_20261002/pilot-launch`) covers 6 files /
1,342 bytes, tree SHA-256
`050a7406cfd725957c028966735a4b4f3db2606bc4b68e57db74bb01ee6fd414`,
row SHA-256
`d17b5d8ab9ebfc55d06ff43044629482e6bd16c03d3e915c72fec71f45256d90`.
Both rows record `ok` on e442, linux-host-b, a0a0 and 6d1b. The previous
registry SHA-256
`0af3fc469a6292afcbde2301a7195a3fc1b7a022922717f6a8cc5bd820950640`
is the exact preserved prefix; post-append SHA-256 is
`c18a8207c0bbb7e1e74bca12c757596cb1702418ab12947ec8e43a60310297c5`.

The fresh TRAIN-only scenarios, fixed-suite outcomes and traces remain
private inside `pilot/`; no per-UID or old held-out outcome was inspected
for this closeout. Generation outcomes are quarantined. The aggregate-only
diagnostic reports Q3 failures 24/24 per shape, Q4 failures 13/24 hw4 and
23/24 hw8, full joint eligibility 0/24 each, and
`systemic-rule-mismatch-pattern: STOP for source-only audit`. This is a
source-audit veto, not proof of the old TEST cause or permission to generate
a full cohort, lock a model, run GPU/learner/VAL/model TEST stages, or relax
the frozen eligibility rules. See [TRAINING.md](../docs/TRAINING.md#frozen-train-only-hierarchy-calibration-coop_hier_train_cal_20261002)
and [RESULTS.md](../docs/RESULTS.md#separate-train-only-hierarchy-calibration-systemic-triage-veto).

## Separate synthetic TRAIN-only Q3 microcase retention

The isolated e442 roots `runs/coord/coop_hier_q3_microcase_20261002/`
(v1) and `runs/coord/coop_hier_q3_microcase_20261002_v2/` (v2), under
`~/git/rwkv-clm-coop-dagger-v4-e442/`, are distinct. V1 contains exactly
three frozen pre-outcome source files (`fixture.json`, `prereg.json`,
`run_once.py`); it was **UNUSED and never ran**. V2 is the approved replacement
executed **exactly once** as a synthetic TRAIN-only CPU microcase, not a
model TEST/VAL run. Its plan, fixture and runner SHA-256 values are respectively
`7c51205ea4e0d835a26679044653f680afce729a7891b1a4fee5d515a2e8fd69`,
`88ee99dbc85f84336fe62e26d9598460e4b67e587e50975ce6000faca2c1c207`
and `94335f90993b53e843fffdec5eb082368f7ff9b8ce39bbd0075299bf02b9395d`.
Its `outcome/exit_status` is 0; the recorded launcher PID and matching
producer process are absent. The aggregate `analysis.json` SHA-256 is
`ecbd4e25a843baf63ca7f20ec714c00ddac4c3cdb5cdfe5aaaf481c7cd726b8e`.
Independent review reconciled all new records/traces: multi-comm and
multi-no-comm each scored 1/1 correct with 7/7 peer receipts; drop:all:1
scored 0/1, with all six peer sends dropped, no receives, and no
errors/timeouts. This diagnostic is not eligibility or GO.

After confirming the producer had stopped, both **complete** original roots
were copied without overwrite or deletion using pinned-SSH
`rsync -a --mkpath --ignore-existing`. Their originals remain on e442.
Replicas are under `~/rwkv-clm-data/gb10-node-3/<id>` on linux-host-b,
gb10-node-2 and gb10-node-1 (the latter two reached through the pinned
e442 proxy). Four independent inventories recomputed every regular file's
relative path, SHA-256, size and mode; no symlink ancestor/entry, partial
file or non-regular entry was accepted:

| Explicit synthetic ID | Files | Bytes | Globally sorted `relpath\0sha256(file)\n` SHA-256 | Registry-order tree SHA-256 | Path/hash/size/mode SHA-256 |
|---|---:|---:|---|---|---|
| `runs/coord/coop_hier_q3_microcase_20261002` (derived; UNUSED) | 3 | 11,385 | `8f908c181cec90dd707e0a11f2a87a6413425c9af08f8d560e594ddb5c718a50` | `8f908c181cec90dd707e0a11f2a87a6413425c9af08f8d560e594ddb5c718a50` | `247ec44f3e0e60cd1b7b5f59e4c5673e4eeb3fc3aa074e36c74323ace099d3d1` |
| `runs/coord/coop_hier_q3_microcase_20261002_v2` (eval; TRAIN-only) | 20 | 111,132 | `c4ff3f362d8ccfa23097577093c74ab2c8d62a68b954be147c5f82af492c1f46` | `168a2d1f523d77c6a2992131d7b8f9b0e8d68861f490a4ed5755ee895c7ca91a` | `0ad10b6e58b5b7357668b8c45d6e5c47c6e1eeebfe65f5d206c07259c475fa5e` |

V2 includes the full outcome tree (scenario copies, Rust JSONL, identity,
summary, traces, stdout/stderr/exit status), aggregate, launch records and
frozen fixture/plan/runner. No frozen pilot or old TEST/VAL per-UID data was
read or copied. The two appended registry rows have SHA-256
`f4dfd4e2395f01d3d6cffb554fe6a43bdacbaef5605532a1e93ffc4c2917ed55`
and `889cc9c7a8d6832dc55ff8aae043c0d4f0fc5ac141cc9934e2eb0bb0e41a67fd`
(each including its terminating newline). Historical registry prefix SHA-256
`c18a8207c0bbb7e1e74bca12c757596cb1702418ab12947ec8e43a60310297c5`
is unchanged; post-append SHA-256 is
`96611c322075e3dc017c29c4e16b3fe62045407432d513f975998091e908120e`.

## Separate synthetic TRAIN-only Q4 budget calibration retention

The isolated e442 `runs/coord/coop_hier_q4_budget_cal_20261003/` (v1)
is **UNUSED pre-outcome source**, with only mode-0444 `prereg.json` and
`run_once.py`; its frozen plan SHA-256 is
`9671fcf4b07d63fb3f67fc7d755bced64de7c528516e7c63c07368839ffe277f`.
The distinct `coop_hier_q4_budget_cal_20261003_v2/` is the separately
approved replacement, executed **once** as a prospective synthetic
TRAIN-only CPU diagnostic. Its mode-0444 plan, runner and aggregate report
SHA-256 values are respectively
`d728a065ddeb15d4e086ca0600b59c4474d9c4a0be522a3fc8cacbb5c7d173d9`,
`01f1f672803e005841a227c7bcac3dd96189a5df91e3f20653a66f2d38b3b9ba`
and `cd4aa87e0f59b3c661db1ed11a1bbddbf5dea5db6576247ebabbc7a0521bc55a`.
The launcher exited zero on 2026-10-03 at 04:43:46.958752 UTC;
all ten Rust invocations exited zero. The full v2 root retains argv,
launcher source and metadata, report writer and report, scenario source
JSONs, 32 counted fixed-suite control records and their traces, and the
**quarantined** four generation outcome rows and traces as opaque bytes.
Generation data was not opened, scored or used as controls. Among the fresh
fixed-suite controls, hw4 multi-comm, flat, capped solo and uncapped solo
were each 4/4 full success; hw8 multi-comm and flat were 4/4, capped
solo and uncapped solo each 2/4, with zero paired budget contrasts and no
errors/timeouts. This does **not** attribute the earlier pilot's Q4 cause.

After confirming the original producer was absent, both complete roots
were copied by pinned SSH and `rsync -a --mkpath --ignore-existing` without
overwrite or deletion. E442 originals remain; linux-host-b, gb10-node-2 and
gb10-node-1 each hold `~/rwkv-clm-data/gb10-node-3/<id>`. The four hosts
independently hashed every regular file and checked relative paths, bytes,
modes and directory modes, rejecting symlinks, partials and unexpected
files:

| Explicit synthetic ID | Files | Bytes | Globally sorted `relpath\0sha256(file)\n` SHA-256 | Registry-order tree SHA-256 | Path/hash/size/mode SHA-256 |
|---|---:|---:|---|---|---|
| `runs/coord/coop_hier_q4_budget_cal_20261003` (derived; UNUSED) | 2 | 22,515 | `2119d544972df77064e3d8bb94acbe51445d9839c64785a2a4ecfcaab048c078` | `2119d544972df77064e3d8bb94acbe51445d9839c64785a2a4ecfcaab048c078` | `c65cf97a2a2eb3a196e3d1257269973b2005025ec03dd136b7943b9481ac396b` |
| `runs/coord/coop_hier_q4_budget_cal_20261003_v2` (eval; TRAIN-only) | 170 | 4,008,440 | `9f86c193f2540f90a18bbeb4a73e5fe7aa499a4180be36f2e3d689f0ce5fb85b` | `f196cc36bc1930d682bd94e1f06326ca416ce492174bf06ed39c834333d6fd51` | `19bbfbc3615441873e39ebac2c35b57d4c9a5adb2c9cc01fa18e776e704747ab` |

The v2 82-directory relative-path/mode manifest SHA-256 is
`a548f4ecfbf57b660bd5d27f0e0ce95273f719e7a39847b7f9b7f68782b4d956`;
v1 has no child directories. The two LF-terminated registry rows have
SHA-256 `0613944cf7ea4b17cda33e5eb5ed2d54a8957fdded70a8f57fc99bfb5e998969`
and `63678b759be9476468b15bb64ce4ea3ccf9fc61538cb09d7369863235bd7a498`.
The original registry prefix SHA-256
`96611c322075e3dc017c29c4e16b3fe62045407432d513f975998091e908120e`
is unchanged; post-append registry SHA-256 is
`4fbf223a0ff67eeb8be57d6b6498cedeed32595f73f6a99bd6097329f900f94d`.

These are storage/retention rows, **not** frozen cohort eligibility,
heldout evidence, model evaluation, model training, or permission to
change the original controls.

## Local post-fix Q4 dependent-search regression retention

The independent linux-host-b archive
`~/rwkv-clm-data/linux-host-b/runs/coord/coop_hier_q4_dep_fix_local_20261003/`
preserves the **final single-scan** deterministic-test smoke on a fresh NEW
TRAIN-only Q4 hw8 i0 source, not a preregistered Q4 gate, frozen cohort
certification, heldout/model score, or attribution of earlier failures.
Its source SHA-256 is
`1550909bbd40d3d45a78eb9b0b67a349fccd2fd1aa0c04599972cbba5ff6e2d6`;
the archived x86_64 executable SHA-256 is
`5b0e0e95e4a58d92d4e21b6c8ea62dff5430aba349f9aeccfacb8946da145356`.
The archive contains that source, final `matched-q4-source-single-scan-smoke.jsonl`
and its `.jsonl.identity.json`, `.jsonl.summary.json`, `.jsonl.summary.md`,
the matching complete `matched-q4-source-single-scan-traces/`, executable,
five changed Rust source/test files and five Cargo manifests including the
lockfile. Its `manifest.json` (SHA-256
`f584417e0400b50fdba3fea577a6fbc8e0a091e655ea993a37996d450076624e`)
records individual file hashes, sizes, modes, the smoke command and provenance.
The three recorded conditions (`multi-comm`, `flat`, `single-agent`) each
completed one task correctly without errors or timeouts; solo inherited
budget 283 and used 39. The executable is retained on aarch64 Sparks as
an archive, not claimed to execute there.

The exclusive root also exists at that same path on gb10-node-3, gb10-node-2
and gb10-node-1. Pinned-SSH, non-overwriting rootless `rsync -a
--ignore-existing` copies used no `--delete` or service/GPU action.
Each of the four hosts independently verified the complete 23-file,
390,957,204-byte tree, every path/SHA-256/size/mode and all 15 directory
paths/modes, rejecting symlinks and partial entries. Registry-order tree
SHA-256 is `4e0662cb3ac49e3ead6423b7810f9ebbf386650ae98ab9ecdb74d01e8cde0154`;
path/hash/size/mode SHA-256 is
`bf13d89e50f23f48a4aaf50ac8f286b2215687ae65f3971dcfc9873a32738c79`.
One explicit synthetic `eval` registry row with origin linux-host-b and all four
locations `ok` has LF-terminated row SHA-256
`ad4b01e4d7a8ad993cdcbeedb678a27ecdf5f0a19cbce6a7c6d9a9c9c0ddc633`.
The registry retained exact prefix SHA-256
`4fbf223a0ff67eeb8be57d6b6498cedeed32595f73f6a99bd6097329f900f94d`;
post-append SHA-256 is
`9d72d3b64efc5417e870aafbe4659bfe386c537a798da0471a6c3d7a58e4760a`.
Older Q4/Q3/pilot roots and TEST/VAL data were not touched; interim
`matched-q4-source-smoke` and `solo-eval` remain local scratch, not archived
as final evidence. Generator outcomes were not read.

## Independent synthetic TRAIN-only static/dynamic growth retention

`runs/coord/growth_static_dynamic_train_20261003_v1/` is the **UNUSED**
pre-outcome NO-GO source root: its three original files (22,404 bytes)
remain untouched, with no generation or eval. Separately approved
`runs/coord/growth_static_dynamic_train_20261003_v2/` is the completed
TRAIN-only deterministic-test diagnostic. Its 95 original files
(4,314,178 bytes) include the frozen plan, four base/four gap/four
adequate source scenarios, preparation/runner, all 32 records, complete
gap and adequate traces, exit sidecars, logs, summaries and aggregate
analysis. The plan SHA-256 is
`aba0e40fb2046ad3ab90fe3973532d6b966082e93cd36d84d5d1b455918ed371`;
analysis SHA-256 is
`a741423b7fc9d2b0ed5e847f18d81a8b7835f49ad66d83a0acf878cec56fdbfb`.
Only the **archive** v2 root additionally contains the 53-file
`source_snapshot/` (`crates/`, `Cargo.toml`, `Cargo.lock`: 1,250,709
bytes, globally sorted `relpath\0sha256\n` SHA-256
`8e290eb5fb48b65e2ed722489ee25ae7751a676ddf1ae09d0b8581f3ef7d790b`)
and mode-0444 `retention_provenance.json` (1,309 bytes, SHA-256
`fce593763e26264154fbd1f35d50373612c1aaedc6786392c8a1d93f1858ec96`).
Neither original study root was changed.

Both full exclusive mode-0700, user-owned archive roots live at
`~/rwkv-clm-data/linux-host-b/runs/coord/<same-id>/` **on each of linux-host-b,
gb10-node-3, gb10-node-2 and gb10-node-1**. Pinned-SSH rootless
`rsync -a --ignore-existing` transferred each root without deleting or
overwriting. Four independent inventories rehashed **every** regular
file and compared every relative path, hash, size and mode, plus all
directory relative paths/modes, rejecting symlinks, nonregulars,
partials and symlink ancestors:

| Explicit synthetic archive ID | Files | Bytes | Directories, including root | Globally sorted file tree SHA-256 | Registry-order tree SHA-256 | File path/hash/size/mode manifest SHA-256 | Directory path/mode manifest SHA-256 |
|---|---:|---:|---:|---|---|---|---|
| `runs/coord/growth_static_dynamic_train_20261003_v1` (`derived`, UNUSED) | 3 | 22,404 | 1 | `0ddf98dd9d2e164ac94c3a9e0a6d461b5195c7913676bf780ad5aa6dfb41e736` | `0ddf98dd9d2e164ac94c3a9e0a6d461b5195c7913676bf780ad5aa6dfb41e736` | `7b8242884ac6722716806e7f18519c9f96396335747e011385956f75c1ec7541` | `a23dddbf61b8617acccfffacb402b151964c4f76cde1af4eb3e7f83e2df9e1f2` |
| `runs/coord/growth_static_dynamic_train_20261003_v2` (`eval`, TRAIN-only STOP) | 149 | 5,566,196 | 62 | `b5ebc4eda014cc757a542478c5dc596603c645a6626629faf83ddedc100773a7` | `573221f24f312f254f0087d166d8ec8924ede9b72fc681c688e920d7cdd4ccc5` | `97209c9211d73124e57a37f695ae1cc0681f63bde7702c2c0d2f009948ab8f28` | `faf848b91f9fb7970dc72d4e1319d724c07b176f5321a268158e2a6c2bb52437` |

The existing x86_64 executable, **not recopied** into v2, was
independently rehashed as a regular 390,016,768-byte mode-0755 file
on **each** of linux-host-b/e442/a0a0/6d1b at
`~/rwkv-clm-data/linux-host-b/runs/coord/coop_hier_q4_dep_fix_local_20261003/bin/swarm`:
SHA-256 `5b0e0e95e4a58d92d4e21b6c8ea62dff5430aba349f9aeccfacb8946da145356`.
The source snapshot SHA above matches the frozen source-tree pin; the
provenance sidecar binds this executable reference, source, plan and
analysis. The ARM64 Spark archives do not imply binary execution there.

The two distinct LF-terminated append-only registry rows have SHA-256
`562ee9d31b1a0e14e6c96cf9335bcde00a06fd7dc09b1673050804c44838ef45`
and `4c4ca6f02ce6fc3f4d78c74aeaca6f469f4d071bf8d8ec418441f94c14bb2447`;
the original registry prefix SHA-256
`9d72d3b64efc5417e870aafbe4659bfe386c537a798da0471a6c3d7a58e4760a`
remains unchanged, and the post-append SHA-256 is
`640585301015c035706a4acb591060ad60c35cf28370481f9e5c8052aed37f13`.
Both rows record all four archive locations `ok`.

V2 is descriptive only: gap static 0/4 versus dynamic 4/4, adequate
static/dynamic 4/4 each, adequate Q3 no-comm 0/4 with zero peer traffic,
drop 0/4 with 144 sends all dropped and **48 request timeouts**, and
flat/uncapped solo 4/4 each. The prospectively specified
any-request-timeout veto is **TERMINAL STOP**, not clean Q3, model/cohort
GO or deployment evidence. There was no new eval, rerun, GPU use,
old TEST/VAL/pilot per-UID inspection, or learner artifact copied in
this archival workstream. Older frozen/pilot/learner roots remain
distinct and untouched.

### Separate v3–v7 TRAIN-only growth archives

The original `runs/coord/growth_static_dynamic_train_20261003_v3/` and
`_v4/` are immutable **source-only PRE-OUTCOME NO-GO** roots: neither has
an eval or outcome. V4's original `__pycache__/` is retained as source
provenance, not counted as an outcome. V3 generated eight fresh sources;
v4 and v5 copied all 24 scenario JSON files byte-for-byte. V4's
pre-outcome audit found bytecode import identity and deterministic
progress/solo analyzer defects. V5 was evaluated, but its frozen
`outcome/analysis.json` (SHA-256
`84b0e2572e328bdba32bbada38ac6fcc4d6f98b02490e38b6c585762aabef31c`)
is **terminal STOP**, not PASS: the analyzer expected `local` rather
than Rust's `local-process` transport identity. Both v5 eval processes
exited zero and later independent reconciliation checked all 72
records and 144 trace files; neither changes that frozen STOP verdict.

V6's new eight fresh sources are separately preserved with its
immutable **source-only PRE-OUTCOME NO-GO** root, with no eval or
outcome. Its plan confused the optional generator `--dependent`
codename flag (3/8) with semantic task dependence (8/8). V7 copied
all 24 v6 scenario files byte-for-byte and was evaluated separately:
its original analysis SHA-256 is
`807d549823321148e0e325cf8fcaf6547dd0577ea336f2cc26b9970a3fb18f02`,
status **DIAGNOSTIC-ONLY** with no failed preregistered gates. The
independent reconciliation found all 72 records, 144 trace files,
sidecars, source identities and outcomes consistent; both invocations
exited zero. Descriptively, gap static was 0/8 (72 messages, 234
backend calls) and dynamic 8/8 (287 messages, 624 calls), with eight
correlated child spawns. Adequate static/dynamic/multi-comm/flat/
inherited-solo were each 8/8; no-comm/drop were each 0/8. All 288
drop-condition sends were dropped, with 96 eligible evidence requests
and 96 request timeouts, zero receipts and clean Partial; non-drop
conditions had no request timeouts. All eight task graphs were
semantically dependent. This is not learned-model performance,
historical cohort certification, VAL/TEST, or deployment GO.

Each **complete original** root was copied without changing its bytes
into a separate exclusive mode-0700 archive under
`~/rwkv-clm-data/linux-host-b/runs/coord/<same-id>/` on linux-host-b, gb10-node-3,
gb10-node-2 and gb10-node-1. Only the archives add a mode-0444
`retention_provenance.json` and the pinned 53-file `source_snapshot/`
(`crates/`, `Cargo.toml`, `Cargo.lock`; 1,250,709 bytes, globally sorted
tree SHA-256 `8e290eb5fb48b65e2ed722489ee25ae7751a676ddf1ae09d0b8581f3ef7d790b`).
All four hosts independently rehashed every regular file, checked
relative path/SHA-256/size/mode and directory path/mode, and rejected
symlinks, nonregulars and partial copies. The archive roots were
exclusively reserved and transferred by pinned SSH and
`rsync -a --ignore-existing`, never `--delete`. The existing separate
390,016,768-byte mode-0755 x86_64 `swarm` archive was rehashed on
each host at the path above: SHA-256
`5b0e0e95e4a58d92d4e21b6c8ea62dff5430aba349f9aeccfacb8946da145356`.
This is a reference, not an ARM64 execution claim.

| Separate synthetic archive ID | Status / registry kind | Original files | Archive files | Archive bytes | Directories including root | Globally sorted `relpath\0sha256\n` tree | Registry-order tree |
|---|---|---:|---:|---:|---:|---|---|
| `runs/coord/growth_static_dynamic_train_20261003_v3` | source-only NO-GO / `derived` | 29 | 83 | 1,453,523 | 17 | `b930d41e2781187a82787c95333b964179a427b98afc24026f492a2cd8fe0b74` | `afe3db125900a9aced554f5f84a3f42576c48be64a35d4d6e5578816395b5a32` |
| `runs/coord/growth_static_dynamic_train_20261003_v4` | source-only NO-GO / `derived` | 32 | 86 | 1,507,578 | 18 | `accb82ae9b2d18880f727d44baf74f00103a9892224e50a9cbfd035e3c0a4b93` | `87e058cac8fdd719b8de86d75ee7462ebd02e54cc5335551d9c8defc6b4dd7ae` |
| `runs/coord/growth_static_dynamic_train_20261003_v5` | terminal STOP / `eval` | 188 | 242 | 11,322,864 | 110 | `72bddd214854cc1db255413a5e93847a5dbf4598dcd4300bd4ed80200987e55c` | `9589bc51823deaacff02e3b16ed639082574ef075df76cea66d736d5c3a09c51` |
| `runs/coord/growth_static_dynamic_train_20261003_v6` | source-only NO-GO / `derived` | 29 | 83 | 1,461,419 | 17 | `3bbe80bfe920eb879d52e42142af65ac0b5512cf87617fe6d6164dbda0c9d611` | `dc74617da7ca4559a48b14e8d7e64aba3e0d6d8b376dd3f9c3453213c5c285f9` |
| `runs/coord/growth_static_dynamic_train_20261003_v7` | diagnostic-only / `eval` | 188 | 242 | 11,716,443 | 110 | `7be6f910bcb855a724062eb8a9de8034f143784a192d056a034f0b15c4062e44` | `f1d4d3f87399913564029fa18b09268b5ad9813018798b0ef61f3c301bc79089` |

The original plan SHA-256 values for v3/v4/v5/v6/v7 are, respectively,
`bca01ddfe655eee23ab7819556adb9e45fe93842fbf4de537a07134fbdf84574`,
`9a1a8d424df66cc8499aeb6e2c51d71d9c07c82e178d98842d0a44411ee5d3a4`,
`2f19fe669b68a2db6ce85b763ddd0f3584ad8a5b29d9819ea8d7089bcbfa48a5`,
`07c66e9fdba09bac52500537e5a1424e3a80bb6cabb25ef21619a67f8fb460e2`
and `8367942a38b752ba52bca393f0f6f6d936661b853495720e1be5d9b2c8fbb1c8`.
The five separate LF-terminated `synthetic` registry rows are append-only:
the prior 425,519-byte prefix SHA-256 remains
`640585301015c035706a4acb591060ad60c35cf28370481f9e5c8052aed37f13`;
the post-append registry SHA-256 is
`62f260d7c732f241af73f3248d8e0c9fba7417f9b5819bf44b55119b33de8f1b`.
All five rows record all four archive locations `ok`, with distinct
status and provenance. Neither v1/v2 nor any older pilot, heldout,
learner or DeepSeek/GPU artifact was changed or copied here.

## Frozen selected-bundle TRAIN-only v3 raw STOP retention

`runs/coord/learned_bundle_coop_train_20261003_v1/` and `_v2/` remain
source-only **NO-GO** plans, without evaluation. The separate v3 frozen
[plan](../runs/coord/learned_bundle_coop_train_20261003_v3/plan.json)
has SHA-256
`cc4ea73ce27984aa5faa0189369bce965e0991fb6310ad8f1daa8d59452e2730`.
Its sole a0a0 runner exited zero; its sole postterminal analyzer exited
one. The unchanged
[analysis](../../../rwkv-clm-data/gb10-node-2/runs/coord/learned_bundle_coop_train_20261003_v3/outcome/analysis.json)
(SHA-256 `aef160a9ab05e420e7f86af8f7b0fa5bc917fca29a39b66e90eecadc2fd510c9`)
and independent review classify v3 **ENGINEERING STOP, no inference**.
Frozen `TMPDIR=outcome` produced `torchinductor_brittonr/` and
`uv-2b4a8fcc42bce292.lock`; the analyzer's exact inventory gate rejected
them before per-UID row/trace evaluation. The 42 `eval.jsonl` lines and
trace-directory counts are presence checks only, **not** verified scores
or a cooperation result. Nothing was removed, selected, rerun or
re-analyzed. The separately frozen v4 also stopped and is not a v3
retry or a basis for v3 inference.

The original private a0a0 v3 root at
`/workspace/rwkv-clm-data/linux-host-b/runs/coord/learned-check-20261003/workspace/runs/coord/learned_bundle_coop_train_20261003_v3`
is byte-for-byte unchanged: 1,608 regular files, 262 subdirectories,
64,819,388 file bytes. Its plan, six sources, three scripts, outcome
including the two unexpected artifacts, full traces, adapter log/info,
warmup, SQLite actions, summary and identity were copied without
selection. Archive-only provenance adds the complete `launch-v3/`
launcher/sidecar source, PID/log/exit files (launcher SHA-256
`3088af3f120411c8e120c178d8d8c1a65751d6c8a1cccd0d2c169fd2f4ea6113`,
sidecar SHA-256
`1c66b3bdf8d862ed05809cddd5b351f0cb77ec7ffeb1d7e400637614ae1b8331`);
the pinned 174-entry
`source-sha256-v3.tsv` (SHA-256
`0f5f0d3c1c1f37e4d026c1dd8cc48044cd0bf5598e073141196a786063f54c35`)
and its 174-file Rust/adapter/lock/bundle source snapshot; the native
aarch64 executable (SHA-256
`9df454e3fc7afe60fb6822981e264248a8452de5300b9f74e13a8ed5a0cf691f`);
and the seven selected r2 bundle files. Archive-only
`provenance.json` records the exact seven model-weight relative paths,
SHA-256 values and three pinned revisions; all seven weight sources
were rehashed on a0a0, but **none of their 19,511,968,861 bytes were
copied**. Bundle fusion was skipped at inference (no `--djev-url`).
The artifact's privacy is
`teacher-labelled:openai-codex/gpt-6-sol+djev`, not synthetic.

Every host has the complete owner-controlled, mode-0700 archive root at
`~/rwkv-clm-data/gb10-node-2/runs/coord/learned_bundle_coop_train_20261003_v3/`:
**gb10-node-2, gb10-node-3, gb10-node-1 and linux-host-b**. Each independently
rehash-verified all **1,801 regular files / 331,458,525 file bytes and
300 subdirectories** (301 including root), checking relative paths,
content SHA-256, sizes, modes and directory paths/modes, rejecting
symlinks, nonregular files and transfer partials. Their identical
canonical sorted JSON inventory SHA-256 is
`04a0d21ef7153ac0c5eb8dd2084f9aede6f51da53024ef258d73ce75ec7a01ec`;
the inventory tuples are `[type, relative_path, size, numeric_mode,
file_sha256_or_empty]`. It **includes** the four `.lock` files
(three snapshot locks and the zero-byte unexpected outcome lock) and
the entire TorchInductor cache. The separate documented `registry.py`
walk-order projection skips those four locks: **1,797 files /
331,277,663 bytes**, SHA-256
`83f00acb8fb968afa87c300e1020ec36925e300074f421237a352fd62f956b5f`.
The append-only `eval` registry row records both digest rules, the
four verified locations and STOP; its `tree_sha256` is the standard
projection, **not** the full physical archive digest. Transfer-only
partial bytes and transport streams remain outside the archives; no
model weights, old outcomes, heldout, VAL or TEST data were copied.
The prior 440,760-byte registry prefix retains SHA-256
`62f260d7c732f241af73f3248d8e0c9fba7417f9b5819bf44b55119b33de8f1b`;
after the one v3 row the registry SHA-256 is
`b28e4d48d42e7b89f0533f6f764d3ee6d3d9ab23f59dbbeff26486b98a5c76c7`.

## Separate frozen selected-bundle TRAIN-only v4 raw STOP retention

The distinct frozen v4 [plan](../runs/coord/learned_bundle_coop_train_20261003_v4/plan.json)
has SHA-256
`446e8cf8f4c754b22d4a36c8a8433d474c78f3dd7c678676b0ec7c0c140c6a4a`.
Its sole gb10-node-2 runner exited zero at 17:37:17 EDT and its sole
postterminal analyzer exited one at 17:37:25 EDT. The original
[analysis](../../../rwkv-clm-data/gb10-node-2/runs/coord/learned_bundle_coop_train_20261003_v4/outcome/analysis.json)
(SHA-256 `29982e5bc4d21832cff14cfcbc6e49fdc2bde1d0b4f9c4b7ea27590f9217e598`)
states `ENGINEERING STOP`, `no_inference=true` and
`suite identity/hash/order mismatch`. Independently, the Rust CLI
`--timeout-ms 180000` replaced the source scenarios' 20,000/30,000 ms
timeouts before hashing; the frozen analyzer compared against the source
identities. Its exact gate stopped before any per-UID scoring. The 42
`eval.jsonl` lines and 84 trace files are **presence-only**, not validated
cooperation outcomes. No analyzer repair, v4 rerun, retry, selection or
post-hoc scoring occurred; v3 remains an independent STOP.

The original private a0a0 source root at
`/workspace/rwkv-clm-data/linux-host-b/runs/coord/learned-check-20261003/workspace/runs/coord/learned_bundle_coop_train_20261003_v4`
was left untouched: 106 regular files, 51 subdirectories and 5,176,389
file bytes. The **separate** original mode-0700
`/workspace/.cache/rwkv-coop-20261003-v4-tmp` was also left untouched:
1,503 regular files, 211 subdirectories and 59,541,363 file bytes,
including its uv lock and complete TorchInductor cache. Both whole
trees were copied into the archive, the latter under
`archive-only/runtime_tmp/`. Archive-only additions preserve all ten
`launch-v4/` launcher, methods tar, PID, log and exit files; the pinned
174-entry `source-sha256-v3.tsv` (SHA-256
`0f5f0d3c1c1f37e4d026c1dd8cc48044cd0bf5598e073141196a786063f54c35`)
and 174-file source snapshot; the native aarch64 binary (SHA-256
`9df454e3fc7afe60fb6822981e264248a8452de5300b9f74e13a8ed5a0cf691f`);
and the seven selected r2 bundle files. Archive-only
`provenance.json` pins SHA-256 values and revisions for seven model-weight
sources (19,511,968,861 bytes): all were rehashed on a0a0, **none
copied**. Bundle fusion was skipped without `--djev-url`. Privacy is
`teacher-labelled:openai-codex/gpt-6-sol+djev`, not synthetic.

Each owner-controlled mode-0700 archive at
`~/rwkv-clm-data/gb10-node-2/runs/coord/learned_bundle_coop_train_20261003_v4/`
is complete on **gb10-node-2, gb10-node-3, gb10-node-1 and linux-host-b**.
Four independent full-file and directory path/content/size/mode
inventories agree: **1,803 regular files / 331,500,636 file bytes /
301 subdirectories** (302 including root), canonical sorted JSON
inventory SHA-256
`810686bfacef6dfc009b0c6f7e3ac43cccc423f87bad12ddb0a03970ab926a5b`.
No symlinks, nonregular files or transfer partials occur inside the
archive; transport chunks and compressed streams are outside it. The
full inventory includes all four `.lock` files and the entire dedicated
runtime cache. The separate standard `registry.py` projection omits
only those four locks: **1,799 files / 331,319,774 bytes**, SHA-256
`3f9c608e5b44d6fa4b9a9a7fd7d73fb40ed13c2ca348e9e13b43190b774ab683`.
The unique append-only `eval` STOP row records both digest rules and
four locations; its `tree_sha256` is the registry projection, **not**
the physical inventory. The preceding 443,943-byte registry prefix
remains SHA-256
`b28e4d48d42e7b89f0533f6f764d3ee6d3d9ab23f59dbbeff26486b98a5c76c7`;
after the single v4 row the registry SHA-256 is
`f14c562b8908ccae84d91af4291d03da6ebb9f8dcabfc3e84a6e31c6fee6e5b7`.
No old outcomes, heldout, VAL, TEST or model weights were copied and
neither STOP constitutes a cooperation or deployment claim.

## Separate frozen selected-bundle TRAIN-only v5 raw STOP retention

The distinct frozen v5 [plan](../runs/coord/learned_bundle_coop_train_20261003_v5/plan.json)
has SHA-256
`f5cf577c4dd054993314bf2af8f19b7308e368c7389cfd047adf91604f30c1d8`.
Its sole gb10-node-2 runner exited zero at 18:57:48 EDT; the sole
postterminal frozen analyzer exited one at 18:57:57 EDT. The **true**
original [94-byte analysis](../../../rwkv-clm-data/gb10-node-2/runs/coord/learned_bundle_coop_train_20261003_v5/outcome/analysis.json)
(SHA-256 `2c0cfb311e17d986f8ce2e2003898b6c33804f37eeb253fed5b942c5c7d7a141`)
states `ENGINEERING STOP`, `no_inference=true` and
`reason="'superseded_traces'"`. Independent source-bound review found
that Rust `EpisodeRecord::superseded_traces` is optional and omitted
when `None` in clean fresh rows, but the frozen analyzer indexed
`r["superseded_traces"]` during row semantics and raised `KeyError`
**before scoring**. Neither the record/trace presence nor runner exit
zero is a valid cooperation result. No analyzer repair, retry, rerun,
rescore or model-quality inference occurred. V1/v2 remain source-only
NO-GO; v3 and v4 remain separate immutable engineering STOPs.

The untouched original a0a0 v5 source root is
`/workspace/rwkv-clm-data/linux-host-b/runs/coord/learned-check-20261003/workspace/runs/coord/learned_bundle_coop_train_20261003_v5`:
106 regular files, 51 subdirectories and 5,375,508 file bytes,
including the true analysis file and full outcome. The untouched
**separate** mode-0700
`/workspace/.cache/rwkv-coop-20261003-v5-tmp` has 1,503 regular
files, 211 subdirectories and 59,541,368 file bytes, including
provenance, uv lock and complete TorchInductor cache. Both whole trees
were retained; the latter appears under `archive-only/runtime_tmp/`.
Archive-only additions preserve all ten `launch-v5/` launcher,
sidecar, methods tar, PID, log and exit files (160,522 bytes); the
pinned 174-entry `source-sha256-v3.tsv` (SHA-256
`0f5f0d3c1c1f37e4d026c1dd8cc48044cd0bf5598e073141196a786063f54c35`)
and its 174-file Rust/adapter source snapshot; the native aarch64
executable (SHA-256
`9df454e3fc7afe60fb6822981e264248a8452de5300b9f74e13a8ed5a0cf691f`);
and the seven selected r2 bundle files. Archive-only
`provenance.json` records the exact seven model-weight paths, SHA-256
values and three pinned revisions: all **19,511,968,861 source bytes
were rehashed, none copied**. Bundle fusion was skipped without
`--djev-url`. Privacy is
`teacher-labelled:openai-codex/gpt-6-sol+djev`, not synthetic.

On **gb10-node-2, gb10-node-3, gb10-node-1 and linux-host-b**, the complete
owner-controlled archive root is mode 0700 at
`~/rwkv-clm-data/gb10-node-2/runs/coord/learned_bundle_coop_train_20261003_v5/`.
Four independent all-file and directory relative-path/content/size/mode
inventories agree: **1,803 regular files / 331,709,772 file bytes /
301 subdirectories** (302 including root), canonical sorted JSON
inventory SHA-256
`ce859aafec14abae9e45bbd0b82631ea199be6cfc4ff7d1bafb379b360d03554`.
No symlinks, nonregular files or transfer partials occur inside any
archive; compressed transport streams/chunks remain outside. The full
inventory includes the four `.lock` files and entire dedicated runtime
cache. The separate standard `registry.py` projection excludes only
those four locks: **1,799 files / 331,528,910 bytes**, SHA-256
`30580d9f92b18d899a62b0bb7515686ca296c59fcb6255002f3631f65ea6fbb9`.
The unique append-only `eval` STOP row uses this projection for
`tree_sha256` and separately records the full physical inventory and
all four verified locations. The preceding 447,336-byte registry
prefix retains SHA-256
`f14c562b8908ccae84d91af4291d03da6ebb9f8dcabfc3e84a6e31c6fee6e5b7`;
after the single v5 row its SHA-256 is
`29b8df44efccad0d9fee3b3c89a72f9d296b9ddc7ede6946bbba1cf584a8611a`.
No old outcomes, heldout, VAL, TEST or seven model-weight files were
copied; archival completeness is not a cooperation or deployment GO.

## Separate frozen selected-bundle TRAIN-only v6 raw STOP retention

The distinct frozen v6 [plan](../runs/coord/learned_bundle_coop_train_20261003_v6/plan.json)
has SHA-256
`49ad2a3f723158ada536adbfa236b000b5864a63fa546f046c94d7c770185e84`.
Its sole gb10-node-2 runner exited zero at 20:16:33 EDT and its sole
frozen postterminal analyzer exited one at 20:16:42 EDT. The true
[138-byte analysis](../../../rwkv-clm-data/gb10-node-2/runs/coord/learned_bundle_coop_train_20261003_v6/outcome/analysis.json)
(SHA-256 `10f57792547f4a3146e8dc5fb83e4799a7e65c44307b1e1dd9285f9f64e28f65`)
states `ENGINEERING STOP`, `no_inference=true`, reason
`ENGINEERING STOP: rejected protocol checks=1, delivery_failed=0`.
The frozen `protocol_integrity` gate stopped **before scoring**.
Independent source-bound, structural-only review found four invalid
`protocol_check` events in seed 405 across cooperative-independent
static, hierarchical, multi-comm and flat: each was the same
authenticated a1-to-a0 `Progress` on an existing correlation after
the first `Finding` marked its source `Answered` while the delegated
task remained open; a document update triggered re-search. There
were **zero** delivery failures. This was not a wrong-peer/task event
and provides no model-quality or cooperation inference. No root or
benefit scoring, repair, rerun or reanalysis followed. V1/v2 remain
source-only NO-GO and v3/v4/v5 independent immutable STOPs.

The untouched original a0a0 v6 root at
`/workspace/rwkv-clm-data/linux-host-b/runs/coord/learned-check-20261003/workspace/runs/coord/learned_bundle_coop_train_20261003_v6`
contains 106 regular files, 51 subdirectories and 5,569,738 file bytes,
including the true analysis and whole original outcome. The untouched
**separate**, exclusive owner-mode-0700
`/workspace/.cache/rwkv-coop-20261003-v6-tmp` contains 1,503
regular files, 211 subdirectories and 59,541,367 file bytes, including
its plan provenance, uv lock and complete TorchInductor cache. Both
whole trees were retained, the latter under `archive-only/runtime_tmp/`.
Archive-only additions preserve all **11** `launch-v6/` launcher,
sidecar, methods tar, PID, log, stdout and exit files (173,054 bytes);
the pinned 174-entry `source-sha256-v3.tsv` (SHA-256
`0f5f0d3c1c1f37e4d026c1dd8cc48044cd0bf5598e073141196a786063f54c35`)
and all 174 Rust/adapter source-snapshot files; the native aarch64
binary (SHA-256
`9df454e3fc7afe60fb6822981e264248a8452de5300b9f74e13a8ed5a0cf691f`);
and seven selected r2 bundle files. Archive-only
`provenance.json` pins the exact seven model-weight paths, SHA-256
values and three revisions: all **19,511,968,861 source bytes were
rehashed, none copied**. Bundle fusion was skipped without
`--djev-url`. Privacy is
`teacher-labelled:openai-codex/gpt-6-sol+djev`, not synthetic.

On **gb10-node-2, gb10-node-3, gb10-node-1 and linux-host-b**, the complete
owner-private archive root is mode 0700 at
`~/rwkv-clm-data/gb10-node-2/runs/coord/learned_bundle_coop_train_20261003_v6/`.
Four independent all-file and directory relative-path/content/size/mode
inventories agree: **1,804 regular files / 331,916,599 file bytes /
301 subdirectories** (302 including root), canonical sorted JSON
inventory SHA-256
`bda43199e1a274284731f7bb14a2144c4f0909b34a499ac600adb10fd0cd8d24`.
There are no symlinks, nonregular files or transfer partials inside
any archive; full/compact streams and chunked transport stay outside.
The full inventory includes all four `.lock` files and the entire
dedicated runtime cache. The separate standard `registry.py` projection
omits only those four locks: **1,800 files / 331,735,737 bytes**,
SHA-256
`ac7add762f0bc37a31fab04dd14bb167b70196835503b41c6da326f15fa97a7a`.
The unique append-only `eval` STOP row uses this projection for
`tree_sha256` and separately records the physical full inventory and
four verified locations. The preceding 451,216-byte registry prefix
retains SHA-256
`29b8df44efccad0d9fee3b3c89a72f9d296b9ddc7ede6946bbba1cf584a8611a`;
after the one v6 row the SHA-256 is
`830f184c3994c8b45752a1a68d6f8f79c19ac06dbbd7c585d1c11106d0937ba5`.
No old outcomes, heldout, VAL, TEST or seven model-weight files were
copied; archival completeness is not a cooperation or deployment GO.

## Separate frozen selected-bundle TRAIN-only v7 diagnostic retention

The distinct [v7 plan](../runs/coord/learned_bundle_coop_train_20261003_v7/plan.json)
(SHA-256 `119eacc56c6de5d09024f481746d60a37e63921e7c6f22734c0cbee3c6bc4f35`)
used six new prospective TRAIN sources. Its sole gb10-node-2 runner and
sole frozen postterminal analyzer **both exited zero**. The true
[274,284-byte analysis](../../../rwkv-clm-data/gb10-node-2/runs/coord/learned_bundle_coop_train_20261003_v7/outcome/analysis.json)
(SHA-256 `3fba6d241266b0bbd27b31d0e86eb17a75298dc193c1246491bb851d26528efd`)
is `TRAIN-ONLY-DIAGNOSTIC`: a valid, clean **negative** for a learned
cooperative advantage, **not** an engineering STOP. The preserved
`launch-v7/analysis.error` contains `SystemExit: 0` because the sidecar
catches its own successful `sys.exit`; it does not indicate analyzer
failure. Independent source/result/trace review checked all 42 ordered
rows and progress markers, 42 unique traces plus 42 scenarios, 7,804
events, 864 valid protocol checks and zero invalid checks or delivery
failures. Static-hierarchy, hierarchical and multi-comm are the same
effective hierarchy topology and each succeed on both hierarchy sources;
flat also succeeds on both. Communicating multi-comm fails remote `t1`
in all four cooperative sources. This is only a six-case within-TRAIN
NO-GO, not a heldout, population or deployment claim; see
[results](../docs/RESULTS.md#separate-frozen-v7-selected-bundle-six-case-train-only-diagnostic-no-go).

The original, untouched isolated a0a0 source root at
`/workspace/rwkv-clm-data/linux-host-b/runs/coord/learned-check-20261003/v7-build-workspace/runs/coord/learned_bundle_coop_train_20261003_v7`
contains 106 regular files, 51 subdirectories and 5,710,520 file
bytes, including the complete original outcome. The separate exclusive
`/workspace/.cache/rwkv-coop-20261003-v7-tmp` contributes all
1,503 files, 211 subdirectories and 59,872,395 bytes under
`archive-only/runtime_tmp/`; all 19 `launch-v7/` files (35,525 bytes)
and the mode-0600 provisioning JSON (SHA-256
`5f50774d5eb15c5b62d88a626abb05c56d35358b827ee89a649efd51b5b5a4b3`)
are retained. Archive-only additions preserve the isolated 167-input
build manifest (SHA-256
`28363497e4dd34453c013e0761e14d89d0e10d2d44b7ee919a4295f5e8446592`),
the complete 174-entry source manifest (SHA-256
`feed94c3c2ec972dca73b5828b5c8510b06dbff3e1c1f714fab6eddc745db737`)
and all 174 source-snapshot files, native ARM binary (SHA-256
`553ed9d4383d2312fdac2dd618842c0e6dcdd902a2895bff1bf713ee82c78a4b`)
and seven selected bundle files. Those seven manifest rows and both
bundle copies came **read-only from the pinned OLD external selected
bundle**, not an absent relative bundle under the new workspace.

The new isolated venv was **not copied**: its 20,960 regular files
(5,496,990,868 bytes), 2,049 subdirectories and four symlinks have
complete path/size/mode/content-SHA or symlink-target records in
`archive-only/venv-manifest.json` (file SHA-256
`b30a2bc9599c5a259b1ab3f84b564b335b8969219706e8b199285f908ee2e003`;
canonical entry-tree SHA-256
`1bd3fad069c490f2a937dc5f09afffc4be110ab26929916a608fd2dbe69bcb53`).
Fourteen selected environment metadata files **were** copied, including
`python/uv.lock` (SHA-256
`b210f2683f28b4d048c30637073a5c404963fc2c626359740c838c5651259735`),
editable import path/direct URL, venv configuration and `.pth` files;
the [archive-only provenance](../../../rwkv-clm-data/gb10-node-2/runs/coord/learned_bundle_coop_train_20261003_v7/archive-only/provenance.json)
also pins the actual interpreter symlink/Nix target SHA. The new
workspace's `models/hf` is a direct absolute symlink to the mutable
`/workspace/git/rwkv-clm/models/hf`. All seven model leaves
(**19,511,968,861 bytes**) matched their frozen SHA-256 and owner/stat
records **before and after** archival; their bytes were **not copied**.
Privacy is `teacher-labelled:openai-codex/gpt-6-sol+djev`, not synthetic.

On **gb10-node-2, gb10-node-3, gb10-node-1 and linux-host-b**, the complete
owner-private root is mode 0700 at
`~/rwkv-clm-data/gb10-node-2/runs/coord/learned_bundle_coop_train_20261003_v7/`.
Four **independent complete** relative-path/content/size/mode inventories
agree on **1,828 regular files / 335,877,222 file bytes / 308
subdirectories** (309 including root), canonical sorted-JSON inventory
SHA-256
`e114f2fd201f314f06db3be489747b328773f77e657f73e30b4f84834eff92c4`.
There are no archive symlinks, nonregular files or transfer partials;
full/compact streams and chunks are outside the archive. The physical
inventory includes all five `.lock` files, including the copied uv
lock. Standard `registry.py` projection excludes those five locks only:
**1,823 files / 335,623,989 bytes**, SHA-256
`3d35cd5e6415da8756ab181a504581e6cd9473651876ec11f30afeae0d541cbe`.
The unique append-only `eval` diagnostic row uses the standard
projection and separately records the full inventory and four verified
locations. The v3–v6 registry prefix remains exactly 455,352 bytes,
SHA-256
`830f184c3994c8b45752a1a68d6f8f79c19ac06dbbd7c585d1c11106d0937ba5`;
after the sole v7 row the registry SHA-256 is
`cb2b66af17b02582de49adc323990255f854b4b82d840c79cd2f8f8e8d9cbd96`.
No older outcome, heldout, VAL, TEST, complete 5.5-GB venv or model
weight was copied into this new archive. V3–v6 remain separate immutable
engineering STOPs; neither archival completeness nor this diagnostic
unblocks cooperation, learned communication, fusion or deployment.

## October RSI route and CUDA run retention

Until 2026-10-15, each of the five October RSI run roots had only one
complete verified copy:

- `runs/coord/rsi_route_20261005/`: CPU-only helper-route fit,
  [check NO-GO](../docs/RESULTS.md#separate-cpu-only-helper-route-train-fit-check-no-go-2026-10-05).
- `rsi_route_20261006/`: rsi6,
  [parity NO-GO](../docs/RESULTS.md#independent-next-train-fit-first-score-parity-no-go-2026-10-06).
- `rsi_route_20261007/`: rsi7,
  [Fresh64 NO_GO](../docs/RESULTS.md#bonsai-rsi7-v8r2-same-frozen-fresh64-terminal-paired-quality-no_go-2026-10-08).
- `rsi_cuda_20261006/`: rsi8,
  [invalidated](../docs/RESULTS.md#separate-spark-cuda-train-invalidated-by-its-own-check-text-embargo-rsi8-tag-run-2026-10-06).
- `rsi_cuda_20261009/`: rsi9,
  [CHECK and matched heldout](../docs/RESULTS.md#separate-spark-cuda-one-time-train-check-and-fresh-matched-heldout-rsi9-tag-2026-10-0607).

Under rules 1 and 5, the linux-host-b roots went to gb10-node-3 first. e442
then pushed every root over ConnectX (`dspark-worker`) to gb10-node-2.
All copies ran on 2026-10-16 between 00:56 and 00:58 UTC. Replicas sit
at `~/rwkv-clm-data/<origin host>/<origin path>`. Every copy used
`nice`/`ionice` `rsync -a --mkpath`, never `--delete`, into new paths,
and no original was changed.

Each location rehashed every file itself. At every location, the
`registry.py` `tree_sha256`, the sorted per-file SHA-256 manifest, the
file modes and the directory inventory agree. `verified_at` is
2026-10-16T00:58:09Z on linux-host-b, 00:58:12Z on e442 and 00:58:19Z on
a0a0. A read-only recheck at about 01:20 UTC found every location
unchanged.

In the table below, the origin is that host's checkout, at the id
without `@linux-host-b`. Replica paths are relative to `~/rwkv-clm-data/`.

| id | origin | replicas | registry files / bytes | physical files / bytes | `tree_sha256` |
|---|---|---|---|---|---|
| `runs/coord/rsi_cuda_20261009` | gb10-node-3 | gb10-node-2 `gb10-node-3/runs/coord/rsi_cuda_20261009` | 1,553 / 5,046,189,204 | 1,558 / 5,046,189,204 | `ea1943d99b30ba222fb3af859157809583005bb82bbbf16763ca6cbe9a0ea6a8` |
| `runs/coord/rsi_cuda_20261006` | gb10-node-3 | gb10-node-2 `gb10-node-3/runs/coord/rsi_cuda_20261006` | 24 / 111,742,152 | 25 / 111,742,152 | `8d568cadc7e201aae39ed510aeb3f5d037e9c9cca4cfcd68be31b40bdb13f87b` |
| `runs/coord/rsi_route_20261005` | linux-host-b | gb10-node-3, gb10-node-2 `linux-host-b/runs/coord/rsi_route_20261005` | 10 / 213,924 | 10 / 213,924 | `11e5b3ff73c094e9279ce877645f6c99ae22167fef38848b5675c67431a34b93` |
| `runs/coord/rsi_route_20261006` | linux-host-b | gb10-node-3, gb10-node-2 `linux-host-b/runs/coord/rsi_route_20261006` | 37 / 41,056,929 | 40 / 41,161,337 | `d3002a987351a3b641866e22a708a3ef18282e258170e9c8ab898f63d65f83a7` |
| `runs/coord/rsi_route_20261007` | linux-host-b | gb10-node-3, gb10-node-2 `linux-host-b/runs/coord/rsi_route_20261007` | 211 / 146,316,161 | 227 / 146,658,335 | `d3b24f5293dcccf6bb9ab9026151bb23f0e1b8e4570cd76ca760ea0481d17f7a` |
| `runs/coord/rsi_cuda_20261006@linux-host-b` | linux-host-b | gb10-node-3, gb10-node-2 `linux-host-b/runs/coord/rsi_cuda_20261006` | 6 / 31,976 | 6 / 31,976 | `ae3cb5b30552567ebc1c0c15d22c0603374af10035c6eadc0310370dbe7a4f7d` |
| `runs/coord/rsi_cuda_20261009@linux-host-b` | linux-host-b | gb10-node-3, gb10-node-2 `linux-host-b/runs/coord/rsi_cuda_20261009` | 30 / 280,193 | 31 / 306,472 | `c84e1b50be3f36fdd8e4e32353a41fdb9d186965da026b416a9e5175e744bd55` |

Registry counts and `tree_sha256` use the standard `registry.py`
projection, which skips zero-byte `.lock` files and `__pycache__`. The
physical counts include them. Each row's `full_inventory` records the
physical tree with its manifest and inventory SHA-256. The a0a0 replica
also rehashed the four key rsi9 files to their documented SHA-256s:
`fit_route_cuda_v4/weights.safetensors` (`3f3c1830…`),
`fit_route_cuda_v4/fit-freeze.json` (`41c1d7d4…`),
`check_route_cuda_v1/train-check.json` (`a801d900…`) and
`heldout_route_cuda_v1/matched-heldout.json` (`bca17032…`). The full
values are in the row's `revisions`.

linux-host-b holds only partial working copies of the two e442 CUDA roots: 6
and 31 files. In each, every file but one is byte-identical to e442's,
and that one exists only on linux-host-b:

- `rsi_cuda_20261006/fit_cuda.py`: 6,760 bytes, SHA-256
  `e3f1fb08b498dfbb476cb37d341b86584118d87dc6e9bdbf1ac83a3dd72d72a0`,
  in neither e442 root.
- `rsi_cuda_20261009/__pycache__/check_gate_cuda_v1.cpython-312.pyc`.

As with `runs/coord/smoke@linux-host-b`, each partial is its own
`<id>@linux-host-b` artifact, replicated whole. It is not a replica of the
e442 entry.

The seven explicit `raw` rows were appended in `registry.py`'s
sorted-key line format. Their privacy is
`teacher-labelled:omp-teachers+djev`, which `registry.py` assigns under
`runs/coord/`, as for `rsi_round3` and `rsi_round4`. The five complete
roots also pin key file SHA-256s in `revisions`. The preceding
460,827-byte registry prefix remains SHA-256
`cb2b66af17b02582de49adc323990255f854b4b82d840c79cd2f8f8e8d9cbd96`;
after the seven rows the registry SHA-256 is
`e7c85691c60262bee04e4578e1490a20456b3cbac87063cfcb8059abf19a6ed3`.

**Bonsai was not checked.** It was offline from about 2026-10-12 to 2026-10-16.
The rsi6 and rsi7 GPU stages ran there, and `bonsai_receipts_v3/`,
`bonsai_receipts_v4/` and `bonsai_receipts/` hold receipts fetched from
it. Bonsai's own copies of those runs were unverified and not registered.
Two artifacts referenced by `rsi_route_20261007/heldout-v8-r2-result.json`
are in none of these trees:

- the rsi7 FIT-only weights, SHA-256
  `11ab4b77a493c6261c4656aa321115fe64af3cc24433bea6dedfbc750231e5a0`;
- the fixed candidate bundle, SHA-256
  `831b6a5218c8383f78afe75f5eb004580fa976baab43742a6874ef32433b8ccf`.

Neither had a **verified copy** until Bonsai came back. Both are now
registered and replicated; see
[Bonsai rsi6 and rsi7 run dirs](#bonsai-rsi6-and-rsi7-run-dirs).

## October 16 recovery: Bonsai, linux-host-a and two e442 replica gaps

On 2026-10-16 Bonsai and linux-host-a were reachable again. Four gaps in
rule 5 were closed, and the rest of linux-host-a's `runs/` was copied too.
Every copy below used `nice`/`ionice` `rsync -a --mkpath`, never
`--delete`. The originals on Bonsai and linux-host-a were only read.

Remote digests came from `registry.py _digest`, piped over plain ssh the
way `on_host` reaches `VIA` hosts. `scripts/remote.sh` was not used: its
sync mirrors linux-host-b's checkout with `--delete`, which would overwrite
the dirty checkouts on those hosts. The rows were written with
`registry.py`'s own `upsert`, with `verified_at` set to each digest run.

In `registry.py`'s sorted-key line format, the 45 changed rows were
rewritten in place and the 97 new rows appended. The other 316 lines are
byte-identical. The registry SHA-256 went from
`e7c85691c60262bee04e4578e1490a20456b3cbac87063cfcb8059abf19a6ed3` to
`1ad480829d0ee15abfd69c0ea63debff98dece9317d970dc83bdef1f664230f6`.
After the recovery, `status` listed no unreplicated, missing, mismatched,
stale or unavailable copy (458 entries). Before, it listed 10
unreplicated, 1 mismatch and 6 unavailable.

### Bonsai rsi6 and rsi7 run dirs

Bonsai's checkout holds its own `runs/coord/rsi_route_20261006/` and
`rsi_route_20261007/`, the ROCm GPU side of the two lineages linux-host-b
registered above. Each differs from linux-host-b's root. Like
`runs/coord/rsi_cuda_20261009@linux-host-b`, each is its own `<id>@bonsai`
artifact, replicated whole, and not a replica of the linux-host-b entry.

linux-host-b pulled both over the `bonsai -> linux-host-b` route, `fit_route/` and
the candidate bundle first, then pushed them to gb10-node-3. Both copies
sit at `~/rwkv-clm-data/bonsai/<origin path>`.

| id | registry files / bytes | physical files | files / bytes on no linux-host-b path | `tree_sha256` |
|---|---|---|---|---|
| `runs/coord/rsi_route_20261007@bonsai` | 1,295 / 3,817,036,004 | 1,308 | 1,055 / 3,426,359,834 | `89afd37f75f12190b8f665d30866f767a0b592d48e5e9b33f9b7ac5c99b21997` |
| `runs/coord/rsi_route_20261006@bonsai` | 159 / 230,200,394 | 159 | 14 / 71,262,503 | `4fd7217bcefc077a3ffa186e385dfa6010884457ffee9273420a711be09f8a3e` |

The fourth column comes from a size-filtered SHA-256 comparison with
every file under linux-host-b's `runs/` and `~/rwkv-clm-data`. At Bonsai,
linux-host-b and e442, the projection digest, the sorted per-file manifest,
the file modes and the directory inventory agree; each row's
`full_inventory` records them. The rsi7 projection skips 13 zero-byte
`.lock` files.

Bonsai hard-links seven file pairs (97,633 bytes) between rsi7's
`.capture-incoming/` and its root. `rsync -a` does not keep hard links,
so both replicas hold them as separate files, with the same content.

The two artifacts that `heldout-v8-r2-result.json` references are now
nested `models` entries of the rsi7 unit, each with three verified
copies:

- `runs/coord/rsi_route_20261007/fit_route/weights.safetensors@bonsai`:
  the FIT-only weights, SHA-256 `11ab4b77…`. The candidate's
  `context_residual.safetensors` has the same bytes.
- `runs/coord/rsi_route_20261007/heldout_v8_r2_candidate@bonsai`: the
  fixed candidate bundle, 8 files / 115,488,709 bytes, tree
  `9e075753b516ec385e72fe0cd314df593d3f4d790cf483059fa0972086380328`.
  `bundle.json` has SHA-256 `831b6a52…`. The other six files are
  byte-identical to `runs/coord/r2`'s best bundle.

rsi6's staged `.capture-incoming/runs/coord/r2/best` is nested too,
under `scan`'s rule for `best` dirs.

The rest of Bonsai's `runs/` holds nothing new:

- Its `runs/coord/r2` holds only `best/bundle`, identical to e442's
  (tree `b83e684b…`).
- `rsi_round3` and `rsi_round4` each hold one
  `fresh_val/pool.manifest.json`, identical to e442's.
- The nine Bonsai locations registered on 2026-09-28 rehash unchanged:
  `bonsai-setup`, `cache`, the four `jobs/` dirs, `stage_c`, `stage_d`
  and `suites`.

After these copies linux-host-b had about 267 GB free. After the linux-host-a
copies below it had about 260 GB.

### gb10-node-3 `runs/cache` replica

Since 2026-09-28 the registry had flagged a0a0's copy of `runs/cache`
as `mismatch`. The replica never changed; its tree is still
`09b222921f11372a63819a24a83dc7f34aeff7a702bda18efb92fc2a7245c264`.
The origin did change, from 6 files / 879,902,512 bytes to 4 files /
986,173,440 bytes:

- `actions.sqlite` grew on 2026-09-29 and `embeddings.sqlite` on
  2026-09-30.
- The `actions.sqlite-wal` and `-shm` that the replica copied are gone.
- `features.sqlite` and `teacher_states.sqlite` are byte-identical on
  both sides.

A read-only row comparison showed the origin is a lossless superset of
the replica. Each database was opened as
`file:<path>?mode=ro&immutable=1`, and the replica's WAL was applied in
a scratch copy. The schemas match, and every replica row is in the
origin with identical content:

| table | replica rows | origin rows |
|---|---|---|
| `actions.action_vectors` | 18,200 (18,128 without its WAL) | 20,778 |
| `actions.namespaces` | 9 | 11 |
| `embeddings.emb` | 13,252 | 19,143 |
| `features.feats` | 27,058 | 27,058 |
| `teacher_states.feats` | 26,630 | 26,630 |

The superseded files were then put aside on a0a0, in
`~/rwkv-clm-data/gb10-node-3/runs/cache.replica-20261016/`:

- `actions.sqlite` and `embeddings.sqlite` were copied there.
- `actions.sqlite-wal` and `-shm` were moved there. The origin has no
  WAL, and a stale WAL beside the new `actions.sqlite` would be replayed
  into it.

That dir holds 4 files / 307,576,456 bytes, tree
`a28bee97b061c90cee00f591aeedee9fba4da5ab8622884b3a35c8c1eb49226b`,
with every file's SHA-256 unchanged. Together with the replica's
unchanged `features.sqlite` and `teacher_states.sqlite`, it reproduces
the old tree `09b22292…`. It has no row of its own; the `runs/cache`
row's `notes` record it.

e442 then pushed `runs/cache` over ConnectX. Both locations now hash to
`4e5c3e9e6b9b83069d1c5d3df67dd08389cd9874c14ea5c640674a0e78a66204`.

### Round-2 teacher sets on gb10-node-2

`runs/teach/r2`, `runs/teach/collect_r2` and `runs/jobs/teach-r2-collect`
had grown on e442 since their 2026-09-28 registration, and had no
registered replica. a0a0 already held unregistered copies of the first
two. Every file in them was byte-identical to e442's, and none was
a0a0-only. e442's push over ConnectX added only the missing files and
overwrote nothing.

| id | registered 2026-09-28 (files / bytes) | now, e442 and a0a0 | added on a0a0 | `tree_sha256` |
|---|---|---|---|---|
| `runs/teach/r2` | 2 / 2,254 | 430 / 131,928,519 | 18 files | `1e79107f5acce62754efd8d6549de26a361f6b699167a386ac79531be8d625bf` |
| `runs/teach/collect_r2` | 169 / 20,376,237 | 409 / 48,769,144 | 100 files | `17ccaefb26db43a81c5e34c0f195b7b77c170c856f8ab9713e0ef6314d9cf987` |
| `runs/jobs/teach-r2-collect` | 4 / 3,247 | 4 / 3,559 | first copy | `eec8f18a2a9e3fd90dcdc5b4fd9ab8ef0c09a174284130ecfe913c9aa905cabb` |

Neither teach tree holds a `cache.sqlite`, `calls.jsonl` or other
label-cache file, so neither has nested entries.

### linux-host-a `runs/`

linux-host-a's `runs/` is not gone: all six paths registered `unavailable`
on 2026-09-28 are there. linux-host-a is a read-only host and was only read.
linux-host-b pulled the six dirs (3,287,437,782 bytes) to
`~/rwkv-clm-data/linux-host-a/<path>` and later pushed them on to gb10-node-3
(see below). At all three locations the projection digest, the per-file
manifest, the modes and the directory inventory agree.

| id | files / bytes | files / bytes on no linux-host-b or e442 path | `tree_sha256` |
|---|---|---|---|
| `runs/cache@linux-host-a` | 5 / 357,707,776 | 3 / 357,675,008 | `ff2d4fa52dd7137a7785e78515437b03b2902d59efeed3072d5731bbd38e81aa` |
| `runs/final@linux-host-a` | 13 / 96,027 | 8 / 96,027 | `8e9e2749661ec2f552f53d06534dd68899357447ee6e51620bfe4b33e29c8bf7` |
| `runs/real-network@linux-host-a` | 459 / 63,959,077 | 0 | `979b5e84e16fa18a4bffb27400107fef40281994a062b3f3609e726f0a032aeb` |
| `runs/stage_c/smoke@linux-host-a` | 38 / 1,168,913,033 | 28 / 1,168,873,043 | `363b35cd15b772b7b3bb08d5b5400b7ea962a4a58ea8ce092f084b89c1310afe` |
| `runs/stage_c/smoke_v5@linux-host-a` | 37 / 1,167,450,166 | 29 / 1,151,383,139 | `898cb48ed85424e1b82fbaaa1aacc20ac7ea339124b79ec9e7ffa56bcce4febb` |
| `runs/stage_d/smoke@linux-host-a` | 47 / 529,311,703 | 43 / 527,111,909 | `c21cc1335292729e69c3e7bb44de1685fe5664f7fe2ee35740e5b68fc1916f97` |

The third column comes from a size-filtered SHA-256 search of linux-host-b's
and e442's `runs/` and `~/rwkv-clm-data`. Some of what docs/RESULTS.md
calls lost is here:

- `stage_c/smoke_v5/train/hybrid/best/projection.safetensors` is the
  linux-host-a Stage C v5 projection, SHA-256 `946f57da…`.
- `runs/final` holds the interrupted final runtime evals on binary
  `9d5436b4…`, with 19 and 18 episode records in `rt_hybrid_learned`
  and `rt_hybrid_rules`.

`runs/real-network` adds nothing: every file matches a file in linux-host-b's
registered `runs/real-network` units. The four Stage C `best` dirs and
the four Stage D `policy/<which>` dirs are nested `models` entries. The
six rows are now `explicit`, as `register` marks a registered path.
`scan --host linux-host-a` therefore skips `runs/cache`, `stage_c/smoke`,
`stage_c/smoke_v5` and `stage_d/smoke`. It would still index the
children of `runs/final` and `runs/real-network` as units of their own:
`units()` splits a unit that contains a registered path, but not a unit
inside one.

linux-host-a's `runs/` also held 20 dirs with no linux-host-a location in the
registry: 2,014,206,443 bytes in 1,717 files. linux-host-b pulled them as well,
to the same layout, and they were registered as the 95 units that
`scan --host linux-host-a` would index:

| units | bytes | content | registry |
|---|---|---|---|
| 26 | 16,138,038 | byte-identical to a registered entry: the seven `parity*` dirs, the seven `stage_b/` units, the eight `suites/random_s11*` units, `measure/20260926T201949Z` and `T203813Z`, `stage_c/demo_hybrid` and `demo_reference` | the entry keeps its id and origin and gains the linux-host-a copy plus the copies at `~/rwkv-clm-data/linux-host-a/<path>` |
| 10 | 1,087,359,552 | differs from the registered entry at that path: `stage_d/cpu_smoke`, `prelim`, `verify` and `verify5`, `measure/20260926T223436Z` (a subset of linux-host-b's), five `jobs/` dirs | new `<path>@linux-host-a` |
| 59 | 910,708,853 | no entry at that path: `stage_c/toy`, `stage_c/plumb_reference`, `pytest`, 56 `jobs/` dirs | new `<path>`, origin linux-host-a |

Of these files, 219 / 1,928,689,257 bytes exist on no linux-host-b or e442
path. Most are in `stage_c/toy` (910,205,342 bytes), `stage_d/verify5`
(505,428,547) and `stage_d/verify` (505,386,575). The 15 `best` and
`policy/<which>` dirs inside `stage_c/toy` and
`stage_d/{cpu_smoke,verify,verify5}` are nested `models` entries. The
registry digests of all 110 paths and the full inventories of the 20
dirs agree at linux-host-a, linux-host-b and e442.

From 17:39:57 to 17:42:45Z, linux-host-b then pushed all of
`~/rwkv-clm-data/linux-host-a/` (5,301,644,225 bytes) to gb10-node-3 at the
same path. e442 was running a GPU job, so the push ran at low priority
on both ends: `nice`/`ionice` and `--bwlimit=60m`. All 98
linux-host-a-origin rows now have three verified copies: linux-host-a, linux-host-b
and e442. They are the six above, the 69 new units and 23 nested
entries. The 26 identical units also list their copies under
`~/rwkv-clm-data/linux-host-a/` on linux-host-b and e442.

## October 16 sealed checks, loss smokes and rsi9 episode gate

Seven rows record the runtime checks of 2026-10-16. All of their jobs had
finished, so nothing writes to these trees any more. Origins outside the
hosts' `~/git/rwkv-clm` checkouts keep their workspace path, as the
`coop_dagger_20261001` rows do:
`~/rwkv-clm-eval-20261016/src/21ed87d/runs/coord/<name>` (the eval
workspace on both Sparks) and `~/rwkv-clm-eval-20261016/bin`.

| id | kind | use | origin | files / bytes | `tree_sha256` |
|---|---|---|---|---|---|
| `runs/coord/sealed-m1-20261016` | eval | test-only | gb10-node-3 workspace | 345 / 13,154,336 | `0b0e02ef6bf0c0640b76614c2d38a1565129fb61849c4319c751a408a064ad58` |
| `runs/coord/sealed-guard-20261016` | eval | test-only | gb10-node-2 workspace | 345 / 12,752,094 | `526b75d523f3e04191622080eb80ea916253797df3b4d10864a88be460cf5385` |
| `runs/coord/sealed-loss-20261016` | eval | test-only | gb10-node-3 workspace | 345 / 12,813,239 | `32f8f1969e1cce5c2ca4346e03bf170480113d5f81496ab38da5aa29ecd043a5` |
| `runs/coord/sealed-binaries-20261016` | derived | test-only | gb10-node-3 `~/rwkv-clm-eval-20261016/bin` | 5 / 146,394,984 | `a7d9f5ac24f93d9301b3ed20719449f3367ab7f7ceffd2177a57b720e75dde0e` |
| `runs/coord/loss-smoke-20261016` | eval | test-only | gb10-node-2 workspace | 106 / 4,204,210 | `c4930ff51406258c277d24d9d06d128a968fb5769f4a77941e70ee0413dc9fcb` |
| `runs/coord/loss-smoke-b-20261016` | eval | test-only | gb10-node-2 workspace | 167 / 8,018,216 | `0abdb678258cea33b28d29ab228988c6f3c08ccdf8a19fc2a8920220762836f8` |
| `runs/coord/rsi9_episode_20261016` | raw | heldout gate | gb10-node-3 checkout | 47 / 256,397,805 | `f61bb91d61621e92b28d05b09456e62fddfca15499cbaa2e7a3f72eb9f74fb15` |

- **Sealed checks.** `sealed-m1`, `sealed-guard` and `sealed-loss` are
  one-time final paired tests. They are marked like
  `sealed-final-20260930`: `labels` test-only, `splits` test, privacy
  synthetic. Never train on them or use them to select anything. Each
  compares two of the four binaries in `sealed-binaries-20261016`:
  542012a vs 916c4e4 (m1), 916c4e4 vs 776f91f (guard) and 776f91f vs
  21ed87d (loss). All three ran the selected `runs/coord/r2/best/bundle`;
  the workspace copy of it is byte-identical to e442's (tree
  `b83e684b…`). Each row pins its `plan.json` and both binary SHA-256s
  in `revisions`.
- **Loss smokes.** `loss-smoke-20261016` and `loss-smoke-b-20261016` are
  diagnostic real-model message-loss runs of 776f91f and 21ed87d. They
  ran named `configs/eval` episodes, listed in each row's `notes`, and
  kept their traces. Those episodes are test-only: docs/TRAINING.md
  makes suite-v2 and suite-hier-v1 test only, since the runtime eval
  suite never trains. So both rows are marked like the sealed ones
  (`labels` test-only, `splits` test), and no TRAIN or teach collection
  may pick them up. Their traces are opened only for runtime-protocol
  diagnosis: never train on them or use them to select anything. They
  are not sealed. `loss-smoke-b` keeps its aborted first attempt as
  `776f91f/flat/swarm.sha256.superseded.1`.
- **rsi9 episode gate.** `rsi9_episode_20261016` is the rsi9
  whole-episode Fresh64 gate (G1). It ended NO_GO and promoted nothing.
  It holds the exposed fresh pool and both outcome files, so it is a
  heldout gate: never train on it or use it to select anything. The
  projection skips one zero-byte `.lock`.

Every row has three verified copies, on gb10-node-3, gb10-node-2 and
linux-host-b. linux-host-b held all seven trees before they were registered, each
byte-identical to its origin. The binaries already had identical copies
in both Sparks' `~/rwkv-clm-eval-20261016/bin`. e442 made the other
copies over ConnectX on 2026-10-16:

- `rsi9_episode_20261016`: pushed to a0a0 at 18:55:58Z.
- `sealed-m1` and `sealed-loss`: pushed to a0a0 at 18:58:18-19Z.
- `sealed-guard` and both loss smokes: pulled to e442 at 18:58:19-20Z.

These copies sit at `~/rwkv-clm-data/<origin host>/<id>`. The
cross-Spark copies also keep `registry.py replicate` away from these
rows. For an origin outside a checkout, its `replica_path` would build
a path with a literal `~`: `~/rwkv-clm-data/<host>/~/rwkv-clm-eval-…`.
At every location the projection digest, the sorted per-file manifest,
the file modes and the directory inventory agree; each row's
`full_inventory` records them.

The seven rows were appended in `registry.py`'s sorted-key line format.
The preceding 693,372-byte registry prefix remains SHA-256
`1ad480829d0ee15abfd69c0ea63debff98dece9317d970dc83bdef1f664230f6`.
After the seven rows the registry SHA-256 is
`ddce2f713af86e7caba3f47c28282469cb8fa74dff0eca1e0aa32ac1d62c0cc1`
(465 entries). `status` lists no unreplicated, missing, mismatched,
stale or unavailable copy.

### Seeds consumed on 2026-10-16

Future pools must exclude these:

- **Sealed seeds** 2026101601-608 (m1), 2026101611-618 (guard) and
  2026101621-628 (loss). In each seal, the first four seeds are
  hierarchy scenarios, whose names carry the seed. The last four are
  cooperative scenarios. Their names (`cooperative-3`,
  `cooperative-3-dependent`, `cooperative-4`,
  `cooperative-4-dependent`) repeat across all three seals, so exclude
  them by seed, not by name.
- **rsi9 Fresh64 pool seed** 2026101651: UIDs
  `rsi9-cuda-episode-000` to `063`, episode seeds
  `pool_seed(2026101651, "test", i)`. None of these 64 derived seeds
  falls in a sealed range, including 2026093001-008.

## Teacher-free Harbor student pilot (2026-11-12)

`runs/harbor/student-command-actor-20261112` retains both attempts, the frozen protocol,
owned synthetic training examples, both actor checkpoints, generated commands, independent
file-effect verification and the compact result. The completed comparison is **NO-GO**:
valid proposals improved from 0/16 to 16/16, but strict success remained 0/16. Final task
outcomes must not be used to tune this actor or select a replacement.

The registry binds 80 files / 340,779 bytes to tree SHA-256
`ba064af34d16cb4d22f018ea01e3099ca60d79ee59ec875680b22e24bd8e5213`.
Independently hashed copies are on linux-host-b at the path above and linux-host-0 at
`~/rwkv-clm-data/linux-host-b/runs/harbor/student-command-actor-20261112`.
Replication used additive `rsync -a --mkpath`; remote hashing ran the registry's exact
stdlib digest routine over SSH, without the destructive checkout-sync helper.

## Recursive-curriculum and deployment-path evidence (2026-11-12)

- `runs/recursive-curriculum/20261112-01`: frozen 792-row curriculum attempt, **INVALID/resource**
  before any child. No final evaluation occurred. Its 285 files / 55,920,391 bytes have tree SHA-256
  `d4e4c2161137c12eb13b23d4ec7efec80a689bac3f77bf8043d070480f866561`.
- `runs/verification/issue43-cpu-smoke-20261112`: synthetic CPU three-arm actual-Rust/adapter path,
  failed-attempt diagnostics and corrected identity/fallback acceptance smoke. Not eligible real-model
  validation. Its 508 files / 11,877,292 bytes have tree SHA-256
  `3564d673be033370cfbb615ee743dcf6be82114c7acd55121e3ba5a8dc8608b4`.

Both units have independently digest-verified linux-host-b originals and additive linux-host-0 copies under
`~/rwkv-clm-data/linux-host-b/` with the same relative path. The original frozen attempt is not rewritten
when a new resource protocol is admitted. CHECK/selection exposure remains distinct from final data;
none of these artifacts grants permission to train on held-out rows or change the selected bundle.

The separate startup-only calibration `runs/recursive-curriculum/startup-calibration-20261112`
evaluated no episodes. Its seven files / 2,591,522 bytes, including the exact profiler source and raw
profile, have tree SHA-256 `44595d2423fc122307ff7cb0a3e1a7ba8a9955c034808ddcae708d04586ee309`
at independently verified linux-host-b/linux-host-0 locations under the same additive replica layout.

The prepared #43 VAL32 unit
`runs/issue43/preparation/val32-eaa943cb-0ff7-4605-add5-8d301d5e9612` is input-only, not evaluated:
eight files / 236,423 bytes, tree `6192bfe3dc314d4dbc60881f8d597a9d8193747b11bc08bd35bca626326ad351`.
The full source-bound gate receipt `runs/verification/rsi-integration-20261112/gate-96d2a82.json`
is 1,451 bytes, tree `eac018baf633a56f0ec6c580625886ba4af21e8a094667e2b28773b452ca4edb`.
Both now have independently verified linux-host-b/linux-host-0 copies. No held-out trace was used to diagnose or
revise the learning experiment.

## Continuation verifier failure and correction (2026-11-13)

The failed #56 attempt is retained without rewriting its source, protocol or outcome files. All
following units have independently verified linux-host-b/linux-host-0 copies under the additive replica layout:

- `runs/issue56/20261112-01/attempt-02`: 541 files / 10,398,981,287 bytes, tree
  `231c5178250b80c5b4d2b0ba688fa93479ba571079f82fc266ef72994cad8439`. Includes all 15 completed
  validation-phase commands, the failed comparison and startup failures. No TEST command ran.
- `runs/issue56/20261112-01/cache` and `runs/issue56/20261112-01/pool`: the exact embeddings and
  exposed pool; neither is substituted for fresh cohorts in the authorized rerun.
- `runs/issue56/retention-20261113-01`: additive control/source/supervisor archive and custody map,
  tree `57b6fa420c3fe2672a326cd84f0ea1d4e00eb360730e822f69ba12e35dd4664f`.

The raw root remains on both hosts. Its three absolute directory symlinks are live on linux-host-b and
dangling on linux-host-0, which makes the registry's directory walker enumerate them differently. The
portable control archive preserves those link targets without dereferencing them; the three large
data subtrees are registered separately. No output, replica or prior registered generation was deleted.

The separately registered `runs/verification/rsi-integration-20261112/issue56-noop-audit-smoke.json`
records old-verifier rejection, corrected-verifier acceptance and all six TRAIN-collection audits.
It is not a rerun of the failed comparison and contains no validation/TEST outcome analysis.
`curriculum02-prelaunch-replica.json` in the same directory binds the two matching prelaunch curriculum
capsules (204 files / 55,095,034 bytes); this is input custody, not a learning result.

The corrected #56 preparation at `runs/issue56/20261113-01` is sealed portably as
`runs/issue56/prelaunch-20261113-01/capsule.tar`: 50,585,600 bytes, registered unit tree
`7fb50c56646a9d9e0990cfeb6393ba7f12d0bf2611ff8fa4ad715f815b41be67`. Independent linux-host-b/linux-host-0
digests match. It retains source, fresh cohorts, launcher versions, authorization, input admission,
preflight and failure-writer evidence before any new model execution. The capsule is immutable even
when the working experiment directory later grows.

The independently replicated `runs/verification/rsi-integration-20261112/gate-1190fc9.json` binds the
full successful source gate to the verifier fix; tree
`baa6aa6f5602eb12681b7664db60fa6ad88d07d07db2389766c97364e85e4990`.

## Fresh Spark continuation and fusion preparation (2026-11-13)

The following immutable evidence units have independently matching registry digests on **linux-host-b**
and **gb10-node-1**, the latter under `/workspace/rsi-evidence-20261113/linux-host-b/`. The attempted
linux-host-0 copy timed out before transfer; it is not counted as custody. Original native execution and
prelaunch files also remain on their respective Spark hosts. No output or earlier replica was deleted.

| Unit under `runs/` | Files | Bytes | Registry tree SHA-256 |
|---|---:|---:|---|
| `verification/rsi-integration-20261112/gate-43698c3.json` | 1 | 1,451 | `458e060742364ab97b2b38e9ad9177cbb6024bed2d2663d90a0e1892c9923dd9` |
| `verification/rsi-integration-20261112/issue56-raw-source-smoke.json` | 1 | 2,578 | `bef44e60541f9befc028552d62878f81b4f0f619e59f490a94fbe254a764a1ae` |
| `issue56/retained-native-failure-20261113` | 66 | 15,007,728 | `78a1358b2d2a4d735017b525363037caf3f36fa6705c3b0f280c34de79711df1` |
| `issue56/20261113-spark-prelaunch-04` | 2 | 1,812,920,320 | `9c17593d4b9a2c696efe208a7945f587bd5039c1b7960930c57b21c8adcef988` |
| `issue43/20261113-spark-prelaunch` | 3 | 735,246,354 | `1e74805e6e2f7c911a0f557b48fdc06846cc5071d16cedd9341ad6b8fd8638ca` |
| `issue56/20261113-spark-04` | 14 | 1,813,888,274 | `14430df424a9229656b5dac40a2edbb4530e54b2169ca108b4bb2353e2ecc2e5` |

The exposed native #56 failure is **INVALID/instrument**, not reusable TRAIN or fresh evaluation data.
The fresh preparation uses normalized-disjoint nonce 281506104 and the unchanged original deadline;
its copied prepared metadata relocates only the raw-source path, preserving tensors and manifest identity.
The native environment is separately bound to the already replicated Spark-02 basis capsule; all
24,205 environment file hashes match the prior native environment exactly.

The #43 capsules retain the real 110-view oracle-TRAIN fit, unchanged base tensors, pinned private
DiffusionGemma endpoint and unexposed VAL32 runtime plan. The legacy training views retain `actor=null`;
they are not evidence of actual runtime-view performance. The first actual-runtime attempt refused
the checkpoint identity before any warmup/VAL episode; its terminal evidence is retained separately.

The completed `runs/issue43/20261113-calibration-01` (23 files / 232,183,826 bytes, tree
`a0605f008cbb9f89bd5d18d2ca3e3c19d9863f7d0aafd62d60433621391796b7`) and the failed
`runs/issue43/20261113-runtime-attempt-01` (60 files / 231,152,166 bytes, tree
`2e11c236f448ee4ce39dfbb90b5623cb1ab9a801d64b0a0d2aed5d1fb789eda2`) have the same independently
verified linux-host-b/gb10-node-1 custody. Calibration includes the raw successful Djev requests/responses,
hybrid scores, fitted coefficients and exact candidate; runtime evidence includes the applied-fusion
adapter identity and the pre-episode client refusal. Neither is a completed deployment-quality result.

## Completed recursive curriculum and runtime recovery custody (2026-11-13)

Each unit below has independently matching **linux-host-b / gb10-node-1** copies; the replica root is
`/workspace/rsi-evidence-20261113/linux-host-b/`. The complete curriculum contains all frozen inputs,
source, worker commands, changed policies, selection decisions and the one final diagnostic. It is
**NO-GO**, zero accepted generations; it must not be reused as fresh evaluation data.

| Unit under `runs/` | Files | Bytes | Registry tree SHA-256 |
|---|---:|---:|---|
| `recursive-curriculum/20261112-02` | 646 | 817,081,599 | `bbbee5ed7a26a62ff565dc6eab28fe1c7cafe52d5c0b309cca98905e2ea011e9` |
| `verification/recursive-curriculum-20261113-closeout` | 4 | 66,889 | `5a166fbba688454667f95ace371e750f67f6a385a7f7f1ba706ca0e66d8131d7` |
| `issue43/20261113-runtime-recovery-prelaunch` | 2 | 367,392,025 | `02b386ad52f89db3f7240ee377d329faedb160eb92258fac2fb4eb28b94f6f1c` |
| `issue43/20261113-runtime-recovery-freeze` | 2 | 41,106 | `a5af6071fa4bedebb1cf0d652484c484fe38b6310c4ac82d27b30fe493080b0f` |
| `verification/rsi-integration-20261112/gate-0196183.json` | 1 | 1,450 | `8201ba88fc12240ead38444733908285c0418f379b5e67c8002e27495f0bc298` |
| `verification/issue43-real-client-20261113` | 10 | 52,894 | `2c5cd4aaeba1a1865c3f887c021b3556d39921c98ba5dce5ecb8ab160f334d72` |

Closeout `assessment-v2.json` corrects the first assessment's sum-of-training-means unit error; both
assessments and attestors remain retained. The raw campaign is untouched. Generation-one rejection
means no inherited-asset ablation was reached, not that such an ablation passed.

The recovery source gate is 398 Rust / 1,763 Python / 218 Harbor with the selected bundle unchanged.
The #43 recovery preserves candidate/cohort/quality settings, charges the failed startup, reduces
each arm to 2,255 s and enforces the original start plus 7,200 s as an absolute deadline. Its capsule
also matches the original gb10-node-3 copy; none of this preparation is a deployment-quality verdict.

## Completed exact-controller validation custody (2026-11-13)

The actual-model three-arm pilot completed all 192 VAL episodes and retained the incumbent. Its
`runs/issue43/20261113-runtime-complete` unit has **1,608 files / 13,389,612 bytes**, tree
`19b636413b601456bc35e30ca87e6eb7d89a6c9f883194392f307041fa243021`, independently matched on
linux-host-b and gb10-node-1. It contains every raw outcome, identity sidecar, trace, Djev log, gate and
owned-container cleanup receipt. The original gb10-node-3 outputs are also retained.

`runs/verification/issue43-completed-20261113` has **2 files / 22,739 bytes**, tree
`85df273614f05880b6184581c5adfe03cedf19f1ce396a50745128582338b92a`, with the same independent
replicas. Its read-only attestor reconciles all 192 raw records/trace metrics, the identities, source
and native binary, and exactly replays the frozen gate. It makes no TEST or promotion claim.
These exposed validation scenarios are retained evidence, not fresh evaluation inputs.

The real-gate CLI refusal is separately retained as
`runs/verification/issue43-real-promotion-refusal-20261113.json`: 2,195 bytes, registry tree
`9638075b123a2d519c9eb7a7e6a3ca2e0a6d05c9ef395dffe902937d21fdc7a6`, independently matched on
linux-host-b/gb10-node-1. It records exit 1 before any scratch destination was created; production was never targeted.

## Continuation snapshot-refusal custody (2026-11-13)

Native-02 completed its VAL commands but failed the strict label/snapshot comparison. No TEST ran.
The complete seed artifacts below are independently byte-matched on **gb10-node-2 and gb10-node-1**;
registry IDs share `runs/issue56/20261113-native-02-complete/`.

| Unit | Bytes | Registry tree SHA-256 |
|---|---:|---|
| `seed-56001` | 3,322,149,950 | `acfaa24a9d513bedec7d91f1168878c449437e0db2ac63b47d893a434bec6676` |
| `seed-56002` | 3,362,196,382 | `1bfff12f63e43558b7dd488e2858f1caa573408fcc4309ea88a241f84c849126` |
| `seed-56003` | 3,539,374,800 | `1f24a7f28cb233bb139e06014e3dbcdc45c3b57eee7bf072513f4fbb98baff7a` |

The same two hosts independently match `inputs`, `source-input-metadata`, `source.tar` and
`source.bundle`; their full identities are in the registry. No old checkpoint, failed output or
replica was deleted. The local bulk fetch was stopped for disk headroom at a partial subset;
`runs/issue56/20261113-native-02-terminal` (4,904,605,346 bytes) is retained and copied to gb10-node-1,
tree `7e3534c796e85c8c3684d8f930e106a13f5ac825c7e04380f0a9369c1906320c`. It is **not** a full replica.

The separate metadata unit has 41,172,369 bytes, tree
`53555b47c4490d709d35b352a81b8caba1cf7d02b95252b6437d3da6fd6ad7cc`. The TRAIN-only diagnosis/smoke
unit `runs/verification/issue56-snapshot-20261113` has 2,944,638 bytes, tree
`b05ff5084e6e7c962c8d027c396edd9e425f6a76b89a0926f9711481a6cf1f2a`. Both have independently matched
linux-host-b/gb10-node-1 copies. Exposed pool 281506104 is retained evidence, not a new evaluation input.

## Hash-pinned native-03 preparation custody (2026-11-13)

The fresh source-`d9d759c` preparation uses nonce 281506105 and keeps the original 03:17:52 UTC
deadline. The two immutable capsules below are independently matched on gb10-node-2 and gb10-node-1;
their registry prefix is `runs/issue56/20261113-native-03-capsules/`.

| File | Bytes | File SHA-256 | Registry tree SHA-256 |
|---|---:|---|---|
| `issue56-native-03-preparation.tar` | 1,139,466,240 | `87b6aca1c55ca1de0cae34344772f849abc4e07be6eb4ea319e9dc10915074e1` | `4b15e5bca90a0f9fac83a08dacd8e5ffc0cc1c406ef506f9cd59bb7498984673` |
| `issue56-native-03-final.tar` | 1,147,432,960 | `8cb677bce0dd6a90f78383b23d7b9e0dbf9d7ba26fbf8fca7d19e0c43d7b742f` | `9c52b17216979dd8e64a77c214f61816e40ce548643ad5ecd78ea9a62b9727ee` |

Restore `source/python/.venv` from the separately retained inherited capsule
`runs/issue56/20261113-spark-prelaunch-02/capsule.tar.gz` (file `7b4f6250…`, full registry tree
`c0fefc193db27506d9b014029d50aa99abddaff032b3d118f7272cd3c79c10f5`, 3,563,715,930 bytes), then
verify environment manifest `a716f946…`; the fresh capsules intentionally exclude this duplicate
environment. Fresh prelaunch metadata `runs/issue56/20261113-spark-05` is 4,939,038 bytes, tree
`663bb2086705ec531874f9bf292d23b38245ac5ed31bc99a77ad0b22f7027943`, matched linux-host-b/gb10-node-1.
The separately registered clean source gate and native launch receipt are not quality verdicts.

## Completed continuation comparison custody (2026-11-14)

Native-03 completed at 00:58:36 UTC with a valid validation **NO-GO**; the frozen rule did not admit
TEST. Metadata and read-only reconciliation have independently matched linux-host-b/gb10-node-1 copies.

| Unit | Bytes | Registry tree SHA-256 |
|---|---:|---|
| `runs/issue56/20261113-native-03-terminal-metadata` | 40,153,959 | `05e10b22e3bb7c787b2012230c5482b545fdf8b008b502e06da7c8cd4f54f447` |
| `runs/verification/issue56-completed-20261114` | 57,181 | `b33524d3018cc106e3cfddc7ae365abd69bafe02544dd6307e6f85f456951aa0` |
| `runs/verification/issue56-postrun-resources-20261114.json` | 775 | `2a542f4968129488f3fa41fde2dacb29d2fbe589bdf9246b2e7729d9eb74c1b6` |

Reconciliation covers 720 primary-comparison episode records, raw manifests, paired deltas and the
frozen NO-GO decision, plus all 240 matched TRAIN points and verified native learner replays. It
does not train or evaluate a model. The resource check records successful unit termination, an
empty GPU process list and the still-exited offered incumbent. Exposed nonce 281506105 is retained
evidence, not reusable as fresh evaluation data. Earlier failed-attempt receipts/capsules remain
separately registered; no replica or rejected checkpoint was deleted.

Complete native-03 raw checkpoints/seed artifacts also have independent **gb10-node-2/gb10-node-1**
matches (registry prefix `runs/issue56/20261113-native-03-complete/`):

| Unit | Files | Bytes | Registry tree SHA-256 |
|---|---:|---:|---|
| `seed-56001` | 163 | 3,372,640,565 | `e7b12a875eef16f8ab28ca3d34cbf5099580d8b12f424bbb51dfc7ceafd16a26` |
| `seed-56002` | 166 | 3,550,011,119 | `f62f4c99f6894c5b4862b009ed339a4af3b06b979a2c137a20f89d20ce3eeac4` |
| `seed-56003` | 160 | 3,361,613,012 | `d973f623bb93b5843194988d25b61b7491edc4aec3db773a24a8bb5e9450b9aa` |

Their `inputs`, `source-input-metadata`, `source.tar` and `source.bundle` units are independently
matched and registered on the same hosts. The local metadata copy is not presented as a substitute
for these complete checkpoint replicas.

## Independent continuation replication preparation (2026-11-14)

The user authorized eight independent cohort/seed pairs under one six-hour idle-Spark window.
Registry prefix `runs/issue56/replication-20261114-01-capsules/` records independently matching
**gb10-node-2/gb10-node-1** copies. These are frozen inputs and operator evidence, not outcome claims.

| Capsule | Bytes | File SHA-256 | Registry tree SHA-256 |
|---|---:|---|---|
| `preparation` | 632,422,400 | `7fd45833ec0df5b5b3c82cb5439137ea287602239863d6be3ccc208d3b3f7b38` | `dc46b3f1bf2b5c766e2c957f442453ba5dc50a2e645f6d6c8d9953f947bef5c3` |
| `operator` | 30,720 | `587d6929bb2bbedc2d7c624ba534d2bfcb8f3941e53d9fbb3b0cf428a5bb20ad` | `a13517f8b8a67900af5358f558c8e06e66a3338960fad8d789db38cd5466b72a` |
| `measurement` | 672,901,120 | `dd7b3d36e135bf8c96b7f8d2958571ae36531b46e35fbe13be22f83d1a441d69` | `2063016c0e290ec72a32cd96e3e65819bce52bb4f8470d59b8986e6b0f123795` |

Source `4c601bd` passed 398 Rust / 1,772 Python / 218 Harbor tests. The preparation manifest binds
the exact parent, raw-reference and prepared data, eight fresh pools, source and runtime identity.
The measurement capsule additionally retains all eight embedding receipts, final private action
cache and original shared start clock; its preregistration SHA-256 is
`7f6ab1322812173bd7c385939a693e5e4ac172446e7e4174289ad12e29c6c00f`.
The runtime/model bytes are reused read-only from the retained native-03 environment; CPU admission
rehashes 26 model files and 24,233 total runtime files. No new package installation or model weight
replacement occurred. Capsules omit duplicate virtualenv/JIT caches, not the experiment inputs.

### Completed eight-pair replication custody

The experiment completed with a **valid negative result**: all eight multi-agent children regressed,
and the separate solo retention rule failed. Full raw evidence and reviewable metadata are distinct:

| Registry unit | Bytes | Verified hosts | Registry tree SHA-256 |
|---|---:|---|---|
| `runs/issue56/replication-20261114-01-complete` | 21,412,372,480 | gb10-node-2, gb10-node-1 | `a89f6dfaa3d911d63bca778677617f2d6fe6ded92b5ad09b51f042c521e15ca5` |
| `runs/issue56/replication-20261114-01-terminal-metadata` | 136,265,431 | linux-host-b, gb10-node-1 | `ed9f34bf675002adb8e3c7584904a2e7a705286122e548e32c001a7937fdfc59` |

The complete archive retains every candidate checkpoint, warm recurrent-state artifact, pool,
input cache, source and receipt. Its file SHA-256 is
`ec7239b148ea5991b936f4f5714171d65bf13fbb5819dc2833a0de89c850ad6f`; duplicate inherited virtualenv
and generated JIT caches are excluded. The 653-file metadata unit retains reports, episode rows,
TRAIN audits, checkpoint metadata, journal/operator/source/runtime receipts and both read-only
auditor versions. It is not presented as a full checkpoint replica.

Independent reconciliation covers **3,840 episode records** including parent repeats and verifies
all eight checkpoints completed 600 updates. `RUNTIME_FINAL.json` rehashes all 24,233 runtime files
and 256 frozen source/input files after execution, with no differing digest. The first auditor's
zero-live-timestamp refusal is preserved; v2 uses the retained systemd manager journal and completed
operator wait receipts after successful transient-unit collection. No outcome or rule was rewritten.
Nonces 281506201–281506208 are now exposed evidence, never fresh evaluation inputs. No failed
attempt, rejected child or prior replica was deleted.

## Astra weight-program screening custody (2026-11-14)

The first Astra-only direct-weight program screen is complete. Original and amended frozen
plans, 48 TRAIN probes, the raw subscription request/response, all three proposed programs
and checkpoints, paired TRAIN/VAL outcomes, resource receipts, source archive/patch and the
independent audit are retained without promoting a checkpoint. No TEST was generated or run.

| Registry unit | Bytes | Files | Independently verified hosts | Registry tree SHA-256 |
|---|---:|---:|---|---|
| `runs/astra-weight-program/20261114-01` | 163,080,571 | 70 | linux-host-b, gb10-node-2 | `0c3745c210cb5e4786f461025a06f7d43acf8b7ec4c98ebe4616f80ae6157df7` |
| `runs/astra-weight-program/20261114-01-cache` | 68,268,032 | 1 | linux-host-b, gb10-node-2 | `a338b166b15c69598ed3b26d1c65f23171adf6dc31d16612a0080f62bae986b5` |

The experiment is `teacher-labelled:openai-codex/gpt-6-astra`. The inherited action cache
keeps the conservative `private:noble` classification; its contents were not sent wholesale
to a teacher. The experiment prompt contains only generated TRAIN diagnostics.
Primary remote paths are `/workspace/rsi-spark-20261114/astra-weight-program-01/run`
and that directory's sibling `cache/actions.sqlite`; exact copy paths are indexed in
`registry.jsonl`. All source/model workers are stopped, the GPU is empty and the incumbent
serving-service fingerprint is unchanged. Nonce 281514701 is exposed, not fresh evaluation
data. This small positive screen is not an established cooperation baseline or RSI claim.

## Frozen Astra checkpoint replication custody (2026-11-14)

Eight independent cohorts completed, with 768 actual real-model episode records. The primary
rule is `not_established` because the observed multi-agent gain missed the frozen magnitude
target; observed solo retention passed. No teacher call, weight edit, TEST run or promotion
occurred. The original pilot remains independently retained and unchanged.

| Registry unit | Bytes | Files | Independently verified hosts | Registry tree SHA-256 |
|---|---:|---:|---|---|
| `runs/astra-weight-program/replication-20261114-01` | 88,465,311 | 136 | linux-host-b, gb10-node-2 | `37e5711586f91c27c52be57ed5d7fb8343c533a8edd74ae3629b9ab35935d801` |
| `runs/astra-weight-program/replication-20261114-01-cache` | 84,369,408 | 1 | linux-host-b, gb10-node-2 | `51501779ca184f2ae7a64ab726a1262631dc84f03499c6ea25a4954ce66e1350` |

The full evidence unit retains both checkpoint inputs, all eight pools, original per-episode
reports, binding receipts, the source archive, frozen protocol, operator and resource custody,
committed-source gate receipt and independent audit. The terminal cache file SHA-256 is
`8ad8096052a4c5f2573507d7aca87bc6893b671a042659682267ae2f3cf1196a`, independently checked against
the controller's `CACHE_AFTER.json`. It retains the conservative `private:noble` classification;
the experiment is `teacher-labelled:openai-codex/gpt-6-astra` by checkpoint ancestry, with zero
new teacher calls.

Remote primary paths are `/workspace/rsi-spark-20261114/astra-weight-replication-01/run`
and its sibling `cache/actions.sqlite`. The GPU was empty at completion and no serving-service
state changed. Nonces 281514801–281514808 are exposed; do not reuse them as fresh confirmation.

## Second Astra weight-programming round custody (2026-11-14)

The second round completed and its candidate was rejected. Development retains one
successful Astra OAuth response, all three programs/checkpoints, 91 TRAIN diagnostic
points, 96 episode records and the independently verified TRAIN selection. Validation
retains eight new cohorts, 768 episode records and the frozen comparison of experimental
parent `4fd67bd6…` with second edit `305b0742…`: multi 44/192 → 47/192 with uncertain gain;
solo 54/192 → 52/192 with four paired losses. No production promotion or TEST execution.

| Registry unit | Bytes | Files | Independently verified hosts | Registry tree SHA-256 |
|---|---:|---:|---|---|
| `runs/astra-weight-program/20261114-02` | 489,738,742 | 94 | linux-host-b, gb10-node-2 | `f3a253e85704cdd1cb287152147f298c5e8d1c66b1c759f1b815fbd2fe70a8de` |
| `runs/astra-weight-program/20261114-02-cache` | 85,221,376 | 1 | linux-host-b, gb10-node-2 | `dd7001ea1af1eb82a8f7c3b1a20938522b75552dec129950fb405cb1dc1f83c9` |
| `runs/astra-weight-program/replication-20261114-02` | 86,627,302 | 138 | linux-host-b, gb10-node-2 | `0509021f53422019665f20f412bf3e21ecf937dc503def360f812dd42ef74a5e` |
| `runs/astra-weight-program/replication-20261114-02-cache` | 99,454,976 | 1 | linux-host-b, gb10-node-2 | `71dcacc678fb0840477df13c443cb3523f7c41ae3a17cd551420c6252843ae10` |

The remote roots are `/workspace/rsi-spark-20261114/astra-weight-program-02/run`
and `/workspace/rsi-spark-20261114/astra-weight-replication-02/run`, each with its
separate sibling `cache/actions.sqlite`. The development cache file SHA-256 is
`3dce88cb03c06e42a8a1fecc935dcd3b83045068a9cf550d9cc0e7b657fb7b41`;
the validation cache is
`140e5cda5c39febdfd20fc08359b02746a3e6cab5ae213be801cbc11c8e1ae26`,
also checked against the controller's terminal cache receipt.

The evidence units are `teacher-labelled:openai-codex/gpt-6-astra`; inherited caches
remain `private:noble` and were not sent wholesale to a teacher. Full source archives,
original failed controller/CLI admission records, unchanged-prompt correction, failed
and corrected TRAIN auditor, source gate, checkpoint bindings and all terminal resource
receipts are retained. The GPU was empty at completion and no serving service changed.
Nonce 281514901 and validation nonces 281515001–281515008 are exposed evidence, not fresh
future confirmation. Both prior experimental and production checkpoints remain unchanged.

## Third Astra weight-programming round custody (2026-11-14)

The solo-anchored round passed its unchanged experimental advancement rule. Development
retains one Astra response, all three programs/checkpoints, 109 TRAIN probes (thirteen solo
points in two required preservation groups), 96 episode records and the independently
verified selection. Validation retains all eight fresh cohorts and 768 episode records:
multi 38/192 → 54/192, seventeen gains and one loss; solo 40/192 → 50/192, ten gains and
zero losses. The selected child is `d9adc16f…`; no production promotion or TEST execution.

| Registry unit | Bytes | Files | Independently verified hosts | Registry tree SHA-256 |
|---|---:|---:|---|---|
| `runs/astra-weight-program/20261114-03` | 168,160,540 | 102 | linux-host-b, gb10-node-2 | `8f6a83b9a5c412a69c43e4bd878de4ad069917dc9395a921d83800d0c7c0c963` |
| `runs/astra-weight-program/20261114-03-cache` | 100,343,808 | 1 | linux-host-b, gb10-node-2 | `78151ae61300207a6c8cfd1ddc7dda394010e32be5873c7fa204471a6e54c4c5` |
| `runs/astra-weight-program/replication-20261114-03` | 86,898,701 | 139 | linux-host-b, gb10-node-2 | `3e0d98334629c71934bdb24a5856049309fb4ad5a82546db90ec4c7fa2be3648` |
| `runs/astra-weight-program/replication-20261114-03-cache` | 114,307,072 | 1 | linux-host-b, gb10-node-2 | `e6e2a2dafa4b7671f0a7c4d835202bec20a46d5f3a5ab3f9acc09aebf35d4875` |

Remote roots are `/workspace/rsi-spark-20261114/astra-weight-program-03/run`
and `/workspace/rsi-spark-20261114/astra-weight-replication-03/run`, each with a
separate sibling `cache/actions.sqlite`. Terminal cache file SHA-256 identities are
`3bd53df4b9e5dc75a45421d9f0af52547f020c82e0b4dc5142dd979dca0acd11` (development) and
`b0537e7d6b907e36380496de92263d89027d04e3c80ec60ba72cadf0323a2752` (validation).
The latter matches both `CACHE_AFTER.json` and the independent terminal query.

Evidence units are `teacher-labelled:openai-codex/gpt-6-astra`; inherited caches remain
`private:noble` and were not sent wholesale to the teacher. Retained source archives contain
the bound Python source, scripts and protocols plus the weight-program regression tests.
Raw requests/responses, frozen plans, checkpoint inputs, all proposed edits, per-episode
outcomes, independent audits and terminal resource receipts are retained. The first
interrupted source-gate logs and the completed 398/1802/218 gate are both preserved.

All model workers stopped, terminal GPU inspection was empty and no serving-service
fingerprint changed. Nonce 281515101 and validation nonces 281515201–281515208 are exposed;
do not reuse them as fresh confirmation. No rejected proposal, failed gate or prior replica
was removed, and the selected production bundle remains unchanged.

## Fourth Astra weight-edit round custody (2026-11-15)

Continued weight editing from accepted experimental parent `d9adc16f…`. Development
retains one Astra response, all three programs/checkpoints, 108 TRAIN probes (twelve solo
points in two required groups), 96 episode records and independent selection/tensor audits.
The selected 1.2% edit is `f738bc3e…`. Eight fresh validation cohorts yielded multi
65/192 → 75/192 (fifteen gains, five losses) and solo 46/192 → 60/192 (fourteen gains,
zero losses). The positive effect missed the unchanged sixteen-net-gain advancement floor;
the accepted parent remains unchanged. No production promotion or TEST execution.

| Registry unit | Bytes | Files | Independently verified hosts | Registry tree SHA-256 |
|---|---:|---:|---|---|
| `runs/astra-weight-program/20261115-04` | 167,824,241 | 93 | linux-host-b, gb10-node-2 | `74581dfebe770c769a031ae64f3b689a3f608831433cb434e3061e8760adcc8b` |
| `runs/astra-weight-program/20261115-04-cache` | 115,159,040 | 1 | linux-host-b, gb10-node-2 | `3efb2a0922fd94e67ee7f2345e5eeeb418209590d91a97dae5e657a28d9b2d11` |
| `runs/astra-weight-program/replication-20261115-04` | 86,736,451 | 139 | linux-host-b, gb10-node-2 | `b707d88984295bd697a7c952921f5cb525522db0066b8292b3d779b815189a4a` |
| `runs/astra-weight-program/replication-20261115-04-cache` | 128,036,864 | 1 | linux-host-b, gb10-node-2 | `e53b2cc3fb0d3546b5d620428c9b93b20174525a37a14404f3e270b4a188aa23` |

Remote roots are `/workspace/rsi-spark-20261115/astra-weight-program-04/run`
and `/workspace/rsi-spark-20261115/astra-weight-replication-04/run`, each with a
separate sibling `cache/actions.sqlite`. Terminal cache file SHA-256 identities are
`9ac456b6eea8db03a52953d2cdfd334a1d25d7bd7ba136b8c5752f1068d29557` (development) and
`617007236af53ed6ceb83012eeeee52cdc13ddbee81fb7e72566dc4f82b8c054` (validation).
The latter matches the controller's terminal cache receipt and independent terminal query.

Evidence units are `teacher-labelled:openai-codex/gpt-6-astra`; inherited caches remain
`private:noble` and were not sent wholesale to the teacher. Bound source archives,
full prompt/response, all candidate weights, frozen plans, original per-episode outcomes,
independent audits, completed source-gate logs and terminal resource receipts are retained.
All workers stopped, the GPU was empty and no serving-service fingerprint changed.
Nonces 281515301 and 281515401–281515408 are exposed and must not be reused as fresh inputs.
No candidate, output or earlier replica was deleted.

## Fifth Astra weight-edit round custody (2026-11-15)

First measured round under the prospective no-magnitude-floor policy, from accepted
experimental parent `d9adc16f…`. Development retains one Astra response, all three programs
and checkpoints, 113 TRAIN probes (seventeen solo points across three preservation groups),
96 episode records and the independent tensor/selection audit. The selected 1.2% edit is
`ee870e30…`. Fresh validation improved multi-agent success from 64/192 to 80/192, but lost
five parent-successful solo cases despite aggregate solo success rising from 61/192 to
69/192. Primary `replicated`, retention `regressed`, overall `not_established`: retain the
accepted parent; no production promotion or TEST execution.

| Registry unit | Bytes | Files | Independently verified hosts | Registry tree SHA-256 |
|---|---:|---:|---|---|
| `runs/astra-weight-program/20261115-05` | 168,521,136 | 94 | linux-host-b, gb10-node-2 | `4d91a8e31a8a33f91dc6179693c0fad0c329ae0291831ad3881a1f26986b3878` |
| `runs/astra-weight-program/20261115-05-cache` | 128,876,544 | 1 | linux-host-b, gb10-node-2 | `e706be4091d0d1068996b359b4c115cdb427a17bc184a3b92958bf6cb7ff0c82` |
| `runs/astra-weight-program/replication-20261115-05` | 86,701,449 | 140 | linux-host-b, gb10-node-2 | `727766a06a28ba56b0f6c5cda6d2622076cc7bdc64ae429d20e86f021a4229c1` |
| `runs/astra-weight-program/replication-20261115-05-cache` | 142,077,952 | 1 | linux-host-b, gb10-node-2 | `02b0ffa096fdfcf08e26437e6c6bb9bd4b71123d75e0d2996cfef160ffa79691` |

Remote roots are `/workspace/rsi-spark-20261115/astra-weight-program-05/run`
and `/workspace/rsi-spark-20261115/astra-weight-replication-05/run`, each with a
separate sibling `cache/actions.sqlite`. Terminal cache file SHA-256 identities are
`5e50bed4ef33aef7176201b1387f9db5ed4f6e8f4b24e0e97242b306a89f50a2` (development) and
`56bf37f863cb82ae6babee8f34575119646e04649dfa3707b9773bedb13e5438` (validation).
The latter matches `CACHE_AFTER.json` and the independent terminal query.

Evidence units are `teacher-labelled:openai-codex/gpt-6-astra`; inherited caches remain
`private:noble` and were not sent wholesale to the teacher. All prompts/responses, source
archives, frozen plans, raw outcomes, independent audits, cumulative resource receipts
and completed source-gate evidence are retained. The pre-banner setup SSH failure is
retained separately; recovery occurred before any model worker, and no model was retried.
All workers stopped, the GPU was empty and serving-service custody stayed unchanged.
Nonces 281515501 and 281515601–281515608 are exposed; the next TRAIN admission must exclude
all 63 prior pools. No candidate, output or earlier replica was deleted.

## Same-recipient Astra feedback comparison custody (2026-11-15)

Retain the invalid first attempt and its cache: shared embedding completed, but the
second pool lacked its embedding receipt, so setup failed before any donor rollout or
teacher call. Its 110.996373 model-worker seconds and exposed TRAIN pool are bound into
the separately preregistered corrected attempt, not erased or reused as fresh data.

The corrected attempt retains two Astra OAuth responses, all six programs and edited
checkpoints, common recipient-solo anchors, donor-manipulation and neutral teacher-path
bindings, both TRAIN selections, 192 TRAIN and 1,152 fresh VAL episode records.
Child feedback produced multi success 71/192 versus frozen feedback's 81/192, against
recipient 54/192. Both edits fail zero-solo-loss retention (two and six losses).
No checkpoint advancement, production promotion or TEST execution.

| Registry unit | Bytes | Files | Independently verified hosts | Registry tree SHA-256 |
|---|---:|---:|---|---|
| `runs/astra-feedback/20261115-01` | 117,992,318 | 45 | linux-host-b, gb10-node-2 | `7820e5efaf1309879b17df696bc1279930cb799c678d87a451bbedb98935ccb0` |
| `runs/astra-feedback/20261115-01-cache` | 142,856,192 | 1 | linux-host-b, gb10-node-2 | `b6029dc71e343770b00765af6d3e33b8afc3bb7fec9d46226dd378f38204dfee` |
| `runs/astra-feedback/20261115-02` | 396,140,725 | 128 | linux-host-b, gb10-node-2 | `d2f600c5503cb4b6114d2b7bd7ea6f0ce0d461cab10d87b718ed5ea8edc57883` |
| `runs/astra-feedback/20261115-02-cache` | 143,556,608 | 1 | linux-host-b, gb10-node-2 | `7b2482d5ce13ae4579d762522fe40c2ac38d6d504dde742856413e8cc50850fc` |
| `runs/astra-feedback/validation-20261115-02` | 127,364,044 | 169 | linux-host-b, gb10-node-2 | `981a9949b53a904a381efc4f5046c778b7692092b4211c19f7f9cb73a99896d0` |
| `runs/astra-feedback/validation-20261115-02-cache` | 155,488,256 | 1 | linux-host-b, gb10-node-2 | `971d25df141a8b0d90858eec4c93e76e60c485ad82853fc27bce1b6a051e81df` |

Remote roots are `/workspace/rsi-spark-20261115/astra-feedback-01/run`,
`/workspace/rsi-spark-20261115/astra-feedback-02/run` and
`/workspace/rsi-spark-20261115/astra-feedback-validation-02/run`, each with a separate
sibling `cache/actions.sqlite`. Final validation cache file SHA-256:
`6533ec60f76d49e7d222bdd1bc893d6a8e3ba0d8ad75f297cb1b8f0d06c85a4a`.
That identity agrees with `CACHE_AFTER.json`, the terminal query and the independent copy.

The corrected development unit is **`private:omp-metadata`**, because the subscription
preflight retains account identifiers. Its `labels` field preserves Astra provenance.
Account metadata is not in teacher prompts or committed payloads. Other experiment units
are `teacher-labelled:openai-codex/gpt-6-astra`; inherited caches remain `private:noble`
and were not sent wholesale to a teacher. Only generated TRAIN diagnostics were proposed.

Raw source archives, failures, all candidates, per-policy timings, independent audits,
full 398/1,835/218 source-gate logs and terminal custody are retained in both copies.
Total charged worker time is 3,086.160350 seconds of 5,400, including the failed attempt.
The registry has 660 entries with no reported missing, stale, mismatched, unavailable or
unreplicated units. Workers are stopped and serving custody is unchanged. TRAIN nonces
281516001 and 281516002 and VAL nonces 281516201–281516208 are exposed: exclude **73**
prior pools next time. Nothing was deleted or promoted.

## Complete-trajectory retention custody (2026-11-15)

Development protocol/source `1ff3f4a`; selected validation freeze `3817fc0`.
The 24 fresh TRAIN scenarios exclude all 73 earlier pools. Development keeps all
three programs, complete successful-trajectory anchors, all 192 native episode
records, the single teacher call, independent audits, worker receipts and both
source-gate attempts. The first source gate required one Rust retry; the second
passed 398/1,867/218 with zero retries. Both remain evidence, not just the green run.

| Immutable unit | Tree SHA-256 | Files | Bytes |
|---|---|---:|---:|
| `runs/astra-retention/20261115-01` | `d3de7eeddbf66c35e5b9fe3b6a9bbdda6e1d6f86faf6326c74c9086aa3aaa49f` | 113 | 519031266 |
| `runs/astra-retention/20261115-01-cache` | `7932ebd63e3599bf5f41c38e379675126bc423a0169b34c8cb7c6bc52af21081` | 1 | 156794880 |
| `runs/astra-retention/validation-20261115-01` | `ffc09037b187ae73edfd248dd9a75584280e47bae9fabdc32ee15194da1df308` | 136 | 410398952 |
| `runs/astra-retention/validation-20261115-01-cache` | `c8ca598a7164fa706add91668659f1d3ecf1e44dddd011e0a25e71af5c447155` | 1 | 168034304 |

Both development units have independently digest-verified linux-host-b and Spark copies.
The remote run is `/workspace/rsi-spark-20261115/astra-retention-01/run`;
the sibling `cache/actions.sqlite` has file SHA-256
`48417e627bb6e31f879f2cf4831c29e9d222f57de8885f55fb542cb885123f79`.
Validation receives a separate private cache copy; the completed development
cache is immutable.

The development run is **`private:omp-metadata`**: its separate engineering-review
preflight contains account metadata. `labels` preserves Astra provenance.
The inherited cache remains `private:noble` and was not sent wholesale to a teacher.
Only generated TRAIN diagnostics informed the experimental proposal.

Both validation units also have independently digest-verified linux-host-b and Spark
copies. Their remote root is
`/workspace/rsi-spark-20261115/astra-retention-validation-01/run`;
the sibling cache's file SHA-256 is
`10048cec0d30e2276de2cd8913ae01f107de281ed10a2840021a46839d2a5f7a`.
The validation run is `teacher-labelled:openai-codex/gpt-6-astra`; its cache
remains `private:noble`. The independent audit checks all 768 raw VAL episode
records and rejects the edit: uncertain multi gain, only two improving cohorts,
and one paired solo loss despite unchanged solo totals.

The registry now contains 664 units. Combined model-worker accounting is
2,391.111068 seconds of 5,400. All workers are terminal, the GPU has no remaining
compute process, and serving custody is unchanged. TRAIN nonce 281517001 and VAL
nonces 281517201–281517208 are exposed: exclude **82** prior pools next time.
No artifact was deleted and no checkpoint was promoted.

## Matched-proposer premeasurement custody (2026-11-15)

Before fresh matched-proposer data, retain both independent Astra engineering
reviews and the historical-TRAIN/native-rules/authority preflight separately.
The reviews are engineering calls, not any of the six experimental proposal calls.
Both adverse reviews remain available; neither is relabelled as an independent
approval of the final corrections. Sources and actual smoke stdout/stderr are bound
in the preflight observations.

| Immutable unit | Tree SHA-256 | Files | Bytes |
|---|---|---:|---:|
| `runs/astra-proposer/review-20261115-01` | `f89be121531811e599452c0eab5f545c7a3c94c4c1a569039edab82421e694c4` | 3 | 65859 |
| `runs/astra-proposer/review-20261115-02` | `98193941e7fdbd74ffa82f95b0e3d50d5b408fe77fec2eccff5df9fedb97b710` | 3 | 89957 |
| `runs/astra-proposer/preflight-20261115-01` | `a5728a519a0955b86b2c8f7b3b555cff3c168acb9269634887e1430dd160bd63` | 1 | 9186 |

Each has independently digest-verified linux-host-b and gb10-node-3 copies, with replicas
under `/workspace/rwkv-clm-data/runs/astra-proposer/`. These units are conservatively
`private:omp-metadata`; raw credentials/account metadata and prompts are not added
to git. The registry now contains 667 units. No fresh TRAIN/VAL result is claimed
by these premeasurement units.

### TRAIN selection publication boundary

All six TRAIN blocks and thirty-six candidate evaluations completed without
retries. The twelve selections are published in
`python/configs/astra_proposer_round1_selected.json` before fresh VAL generation.
The development unit includes all rejected and selected checkpoints, raw proposals,
native roots, source archive, clean source gate, resource receipts, and the independent
2,016-record/tensor/806-anchor audit with its source and raw execution output.

| Immutable unit | Tree SHA-256 | Files | Bytes |
|---|---|---:|---:|
| `runs/astra-proposer/20261115-01` | `d63ed202828ca76e41b02546bdf5167d98a3677e40f1d39420910e13bf73f87d` | 440 | 1814945925 |
| `runs/astra-proposer/20261115-01-cache` | `78c619d8eb1e0a4fa251e8be831fa8124ebe06c4559aab12bd2add58e034dadd` | 1 | 176922624 |

Development has independently digest-verified linux-host-b and gb10-node-2 copies, the latter
at `/workspace/rsi-spark-20261115/astra-proposer-01/run`. Its privacy classification
is `private:omp-metadata`. The immutable post-TRAIN action cache has independently
verified linux-host-b and gb10-node-3 copies, the latter under
`/workspace/rwkv-clm-data/runs/astra-proposer/`; it remains `private:noble`.
Validation receives a new isolated cache copy, never the registered original.
The registry contains 669 units. This is completed TRAIN custody, not validation
completion or a method-level verdict. No raw run data or credentials enter git.

## Matched-proposer terminal custody (2026-11-15)

The six-block comparison is complete, with frozen verdict **`not_established`**.
All 48 validation cohorts and 9,216 native episode records are present. Source
`ab80bbb` and pre-VAL selection publication `a0ae592` remain the execution anchors.
The independent validation audit was prepared before outcome inspection and checks
root-task rosters, scenario exclusions, paired counts, source/checkpoint identities,
policy order, both statistical gates and cumulative resource accounting.

| Immutable unit | Tree SHA-256 | Files | Bytes |
|---|---|---:|---:|
| `runs/astra-proposer/validation-20261115-01` | `9737d671e908084dcf45b2b44193daf6ca4b3a8ffa281c0cf8957d04a36931af` | 830 | 748199201 |
| `runs/astra-proposer/validation-20261115-01-cache` | `e6f02ff702c0506ee6783c4cefaddbe2360e2a8f67872c3579ad773907190285` | 1 | 241004544 |
| `runs/astra-proposer/custody-20261115-01` | `4cb53f22192aa12f1c7efdb36f31034c505024bfd32933abc0e83aa949413c47` | 1 | 1819 |

The validation payload has independently digest-verified linux-host-b and gb10-node-2
copies; the remote root is
`/workspace/rsi-spark-20261115/astra-proposer-validation-01/run`.
The cache and external receipt have independently verified linux-host-b and gb10-node-3
copies under `/workspace/rwkv-clm-data/runs/astra-proposer/`.
The action cache remains `private:noble`; the evidence and receipt units are
conservatively `private:omp-metadata`.

`custody-20261115-01/FINAL.json` is the external completion authority. The finalizer
recomputed the result and TRAIN selections and independently hashed both complete
payloads on distinct hosts. Its outcome binding is
`ca494500f9e5e008858b068654ff39e6dd91fa62e1f1bc054fd63f4f81f1a761`.
The payload's computation-only custody field is intentionally not rewritten after
hashing. Both registered development units remain unchanged.

The registry now contains **672 units**, with zero unreplicated, missing, mismatched,
stale or unavailable entries. All eight units added during this study, including
both adverse engineering reviews, have two verified copies. The engineering script
sources were retained inside the validation payload before their disposable cache
copies were removed. No run binary, prompt or credential was force-added to git.

There are now **136 exposed pools**: 82 historical, six new TRAIN and 48 new VAL.
Future exclusion construction must include the development `EXCLUSIONS.json`, all
six development block plans, and all nested validation block/cohort identities;
the new validation plan is not the older flat `cohorts` layout. No checkpoint
was adopted and no production or serving-service state was changed.

## Protected-weight diagnosis and cached-probe custody (2026-11-15)

Four new immutable units have independently matching file counts, byte counts and
tree digests on linux-host-b and gb10-node-3. The remote copies are under
`/workspace/rwkv-clm-data/` with the same `runs/…` suffixes. All four retain
the conservative `private:omp-metadata` classification and are registered as
evaluation evidence. No raw run data, patch tensors or review transcript entered git.

| Immutable unit | Tree SHA-256 | Files | Bytes |
|---|---|---:|---:|
| `runs/astra-diagnosis/20261115-01` | `4f96c17ed9cda9afabc9c58b72c341356d59702a067f12d7caf480e09f4e6ba8` | 10 | 960439 |
| `runs/astra-protected-fit/20261115-01` | `967653f15db3f9b0f872a064b9e2a0d2e78ae7eccd292200e2d8b1de93210176` | 118 | 227203766 |
| `runs/astra-protected-fit/custody-20261115-01` | `046c59a70c4d812ace528a5f72a9ab8bad23268f9f5b5af3cf40d4831d69da9b` | 1 | 1912 |
| `runs/astra-protected-fit/audit-20261115-01` | `047b825821a4b6636adc1106b8590d607fe01ebcc18541986643f9e5ad7631fb` | 19 | 230636 |

The diagnosis is source-bound to `7ad27fd`; the executed protected-space probe and
its original protocol are bound to `b0dca48`. All six original TRAIN blocks and
all 36 programs were used, with no new trajectory or teacher call. The 72 new
safetensors files are explicitly **output-affine patches bound to the unchanged
parent**, not full runnable checkpoints or selected models.

`custody-20261115-01/FINAL.json` binds the two original measurement payloads and
their summary hashes after independent two-host hashing. Its SHA-256 is
`e258c3546715b2952b3e06e2a47a281befc87e220fd42a292a4eae56e77a064a`.
It does not attest to later review findings or fresh task performance.

The separately registered audit unit retains the complete independent review and
its correction, the explicitly posthoc side-effect plan/script/result, review
disposition, raw full source-gate logs/report, and the fresh-only protocol amendment
receipt. Its NumPy readback reconciles 780 instruction/arm checks and 14,508
anchor/arm checks directly against serialized tensors. The original cached-screen
criterion and verdict remain unchanged; no fresh cohort has been generated.

The registry contains **676 units**, with all four new units holding two verified
copies. The historical exclusion population remains **136 pools**; the new committed
identity-only manifest binds their 5,778 normalized scenario identities. Historical
validation access was limited to manifest identities for exclusion construction.
No accepted parent, production bundle or serving service was changed.

## Failed protected-fit attempt custody (2026-11-16)

Attempt `matched-proposer-confirmation-1` terminated at `propose-4`: Opus refused the request
under a provider Terms of Service policy. The complete development root is retained, including
seven fresh TRAIN pools, parent captures, protected anchors, four verified Opus proposal batches,
the refused request and every phase/resource receipt.

| Immutable unit | Tree SHA-256 | Files | Bytes |
|---|---|---:|---:|
| `runs/astra-protected-fit/fresh-20261115-01` | `b9f092964ddf7c203b73b9f15daf5871f564baf3fb4d3af38cabd66472e47aa4` | 216 | 524492029 |
| `runs/astra-protected-fit/fresh-custody-20261115-01` | `3787b2c7e80e7141738e810b69bdc87ce9a2bdc1e6f666e1a733dcf5c1b1a466` | 1 | 2889 |

The development root has independently matching linux-host-b and gb10-node-2 copies, the latter at
`/workspace/rsi-spark-20261115/protected-fit-01/run`. The external terminal-failure receipt
has linux-host-b and gb10-node-3 copies. Both units are `private:omp-metadata`. The registry now contains
**678 units**. The seven new TRAIN pools raise the exposed population to **143 pools**; future
exclusions must add them to `python/configs/astra_protected_fit_exclusions.json`'s identities.
No validation scenario, candidate checkpoint or adoption exists for this attempt.
