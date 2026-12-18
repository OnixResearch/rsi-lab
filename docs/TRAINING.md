# Stage C training: hybrid projection (RWKV state → CLM action space)

The Stage C simulator datasets below are **synthetic**; the separately
documented real-data MiMo decisions and teacher-labelled coordination
runs are not. MiMo decisions are labelled from dataset metadata, carry
`source` = `mimo` and category `mimo/<domain>`, and a mixed prepared set
reports `"synthetic": false` with decisions per source. Scores are
softmaxes relative to the candidate set, not calibrated success
probabilities. Design rationale: MODEL_NOTES.md §5.3 and §10. Adapter
side: MODEL_ADAPTER.md.

## Pipeline

```
sim (python/src/rwkv_clm_adapter/sim)      seeded episodes that mirror runtime semantics
  └─ generate ─► episodes.jsonl + .manifest.json   streams (exact ingest events), decision points,
                                                    candidates + injected hard negatives,
                                                    counterfactual outcome labels
prepare ─► prepared/<variant>/prepared.safetensors + prepared.json
  ├─ leakage check (refuses to continue unless clean)
  ├─ provenance check (refuses a decision set that mixes sources unless
  │  `--allow-mixed-provenance <reason>` names the mix; the reason goes in the manifest)
  ├─ reference CLM on every decision point, two templates:
  │     reference_old = structured_v2 packet + runtime_v1 candidate text
  │     reference_new = prose_v3 packet + prose_v1 candidate text   (also the teacher)
  ├─ CLM action vectors for the hybrid candidate template (ActionCache, SQLite)
  └─ frozen RWKV-7 G1j-1.5B (fla) read features for each hybrid variant:
        hybrid       = question + retrieved evidence read on a copied state (default)
        hybrid+facts = + packet status facts (ablation)
train ─► runs/.../train/<variant>/{step_*,best}/projection.{safetensors,json} + trainer_state.pt
evaluate ─► eval_test.json: per-category decision accuracy/error, invalid-choice rate, regret,
            calibration caveat; hybrid vs hybrid+facts vs reference_old/new vs trivial baselines
bench ─► per-decision latency (reference Qwen3 packet encode vs hybrid RWKV read + projection)
lora-smoke ─► backbone-adaptation smoke step (LoRA on the last N RWKV blocks)
```

## Splits and leakage

Splits are by a hash of `episode_id` (train 80 / val 10 / test 10), never by neighbouring
events. Real-data episodes carry their own split, hashed from their problem group (below).
Task ids are episode-qualified. `train/data.py::leakage_report` requires zero cross-split
overlap of episode ids, task ids, problem groups (a simulator episode is its own group) and
identical (stream, question) pairs. It also requires that no candidate text or argument
contains label words (`correct`, `best`, `gold`, `recommended`, …). `prepare` aborts if the
report is not clean. Tests: `tests/test_training.py`, `tests/test_sim.py`,
`tests/test_real_mimo.py`.

## Caches and invalidation

| cache | key | invalidated by |
|---|---|---|
| action vectors (`runs/cache/actions.sqlite`) | sha256(action-space revision ‖ candidate template ‖ complete candidate definition) | encoder/head revision or sha, pooling, max_tokens, candidate template |
| RWKV features (`runs/cache/features.sqlite`) | sha256(memory revision, variant, rendered stream prefix, read suffix) | RWKV weights sha, tokenizer, dtype, fla/rwkv impl version, templates, feature version, a LoRA-adapted backbone |
| teacher/reference state vectors (`runs/cache/teacher_states.sqlite`) | sha256(action-cache namespace, packet template, rendered packet text sha) | as for action vectors, plus packet template |

A stale entry is never matched. Revisions are part of every key; they are not checked
after lookup. Tested in `tests/test_training.py::test_feature_cache_hits_and_invalidates_on_memory_revision_change`
and `tests/test_cache_projection.py`.

The text template ids (`event_template_v3`, `read_template_v3` since issue #10's escaping) are part of
the memory revision, so an RWKV feature cached under v2 is a miss under v3, and a prepared Stage C set,
projection or Stage D checkpoint recorded under v2 is refused (the refusal names the templates). There is no
training-side acceptance flag: continuing from such an artifact means re-preparing and retraining
under v3. Only the adapter server can serve one as it is (`--accept-v2-text-artifacts`,
MODEL_ADAPTER.md §3.3).

Stage C teacher-state preparation (`train/teacher.py::reference_outputs`) encodes
uncached decision packets in their original order, in default batches of 32.
The miss list is formed before encoding, so duplicate uncached packets in that
list are also encoded in their original positions. Cached vectors and candidate
scores follow the original decision and candidate order; action candidates
remain per-decision cache lookups. The rejected length-bucketing experiment is
recorded below.

### Two-host Stage C cache handoff (GO11 parity FAIL)

`prepare --phase qwen` encodes the original-order reference packets and
hybrid candidate actions, filling `teacher_states.sqlite` and `actions.sqlite`
without loading RWKV or writing prepared arrays. `prepare --phase rwkv` fills
only `features.sqlite`; `--phase all` then consumes both caches and writes the
prepared arrays. The hosts must share verified TRAIN data **and** its manifest,
model revisions, templates and flags, but not writable cache directories.
These were bounded historical runs, **not continuing GPU authorization**.
gb10-node-3's unrelated dgemma vLLM service was untouched; e442 was prohibited
as a GPU host for this option (passive SSH byte relay only). Older e442 run
plans elsewhere in this document do not authorize its use here.

GO10 a0a0 Qwen/PQ failed before GPU work at NumPy import because
`libstdc++.so.6` was unavailable outside the Nix runtime. GO10R a0a0 PQ
failed pre-model because its old checkout CLI exposed only `--phase {all,rwkv}`,
not `qwen`. The separate gb10-node-1 RWKV-only `--phase rwkv` PR stages each
populated 9,884 features in 542 s (GO10) and 538.7 s (GO10R); their archives
were preserved. B used the existing venv, FLA 0.5.2 and pinned model in its
read-only private GO3 workspace, staging only TRAIN data, manifest and private
launchers. GO11 **did not repeat B**: it transferred a closed, verified GO10R
SQLite snapshot (`66ad40a0fe8ea11fa89f4c458c53fec3322118ebd4e01a08e7135406f92d91b2`,
9,884 rows) into a0a0's private cache.

The **verified historical GO11 launcher**, rather than a fresh-run command, is
`/workspace/rwkv-clm-data/linux-host-b/runs/coord/gpu-go11-qwen-handoff-20261004/launch.sh`
with its adjacent `runtime.env`. A/PQ ran `prepare --phase qwen`, then A/PW
ran `prepare --phase all` against that transferred cache; both used
`--device cuda --memory fla`, pinned RWKV/Qwen/CLM model paths and the same
TRAIN data/manifest. The launcher SHA-checks its private source overlay
(`cli.py` `1d2ab7e422881d6145e4eb2c6669c5577ebb11ec91095f07dd913b8ade33bec2`,
`teacher.py` `877169c1353b4a28f8d4500b925b90adeaa4f55724ff2233d79f1906155c1834`,
`fla_rwkv7.py` `f3ef6e6d5d20b44f42be353312cbfa8955bc9fc33bbaf43cd1cc467dc7e0bcef`),
locks, input and model files, and checks CPU preflight before memguard/GPU.
The existing a0a0 venv runs with `PYTHONPATH` pointing to that private source;
`runtime.env` verifies read-only Nix library directories and private driver
symlinks, then sets `LD_LIBRARY_PATH` and `TRITON_LIBCUDA_PATH`. All tmp,
Hugging Face, uv, Triton, TorchInductor, CUDA and extension caches are private.
No `devenv shell` or uv sync runs: the former's shared
`.devenv/state/nvidia-driver-libs` hook violates private-only execution.
Archived CPU smoke imported the private module without initializing CUDA and
exercised tiny `--phase qwen` on eight decisions (seven teacher keys per
template and twelve action keys per namespace). Earlier scoped local CPU
`python/tests/test_clm_reference.py` verification passed three tests, including
the tiny Qwen/RWKV cache handoff and byte-identical warm/cold prepared arrays;
no tests were rerun for this documentation update.

GO11 A/PQ cold took **1039.88 s**, and A/PW warm full took **109.98 s**.
Warm teacher misses were zero for both templates, RWKV feature misses zero,
and the Qwen/action and transferred feature cache payloads stayed unchanged.
Against GO9 A1, decision/candidate key order, teacher state and logits were
bit-exact, with zero top-1/full-rank flips; maximum probability difference
was `1.79e-7`. **GO11 nevertheless FAILS strict cross-run equivalence**:
versus GO8A, zero of 9,884 RWKV feature rows were byte-exact, maximum
absolute difference was `5.5` and minimum per-decision cosine was
`0.999686916`; prepared tensor hashes differed. The cause remains unknown
(GO8A and GO8C already diverged despite matching original source).
GO11 measured **no simultaneous two-host overlap**; the 6d1b stage was
historical, so neither concurrent speedup nor valid end-to-end training
acceleration follows. No selected-model or training-data promotion.

Evidence: mode-600 local
`/workspace/rwkv-clm-data/linux-host-b/runs/coord/gpu-go11-qwen-handoff-20261004/full-raw.tar.gz`
has 166 checksum/integrity-checked members and matches the remote seal, SHA-256
`2f37bbd076b228ae90681283865780b3007c99b79293f913ecb2cf686a8213d5`.
Its `parity.json`, `postflight.json` and `GO11.FAIL` record the failed
numerical gate, no compute apps after the runs, and no further-run authority.

For any future separately approved handoff, close the jobs and use SQLite's
backup API rather than copying a live file without its WAL; verify the
completed snapshot SHA-256 and keep host caches independently writable. The
Qwen-only result checks data/manifest SHA-256 and both state/action namespaces;
the RWKV-only result checks feature-key coverage. CPU tiny-model tests compare
all prepared arrays byte-for-byte with a cold full run. Cross-host FLA
features are **not** equivalent merely because their keys match (also see
GO#8C below); compare protected feature bytes and prepared tensors before
using any artifact.

## Model and loss

- Projection: `clm.heads.make_head(hidden=2C, width=1536, depth=3, proj=512, gelu,
  layernorm)`, L2-normalised output, learnable `logit_scale` clamped at 100 as upstream.
- Score: `s_i = exp(logit_scale)·cos(P(f), A_i)`, where A_i is the frozen CLM action head
  output of the candidate text.
- Loss: `CE(target ‖ softmax(s))` + `λ_kl·KL(teacher ‖ student)` +
  `λ_align·(1 − cos(P(f), z_teacher_state))`. `target` is the outcome-derived soft
  distribution over valid candidates. Invalid and padded candidates get target 0; pads
  are masked.
- Checkpoint: `projection.safetensors` + `projection.json` (memory revision, action-space
  revision, read variant, candidate template, data manifest sha256, prepared sha256,
  config, projection sha256) + `trainer_state.pt` (optimizer, scheduler, data-order
  generator, epoch cursor, step, torch RNG). Resume is exact:
  `tests/test_training.py::test_resume_is_exact` checks that N steps equal k steps +
  resume + N−k steps bit-for-bit.
- The adapter only loads a projection whose memory revision, action-space revision,
  read variant and candidate template all match the running server
  (`--hybrid-variant`, `--candidate-template`).

## Optimizer-proposal pilot (issue #3)

`python/src/rwkv_clm_adapter/optpilot/` tests whether OPAL-style optimizer proposals
(observation → proposal → measured trial) help the Stage C projection under a fixed total
budget. It starts with replayed proposals on a tiny CPU fixture. It is not an optimizer
replacement, and nothing it produces is promoted.

**Protocol** (`python/configs/optpilot/protocol-v1.json`, frozen before any trial; a run pins
its sha256 and refuses another):

- Data: fixed synthetic decisions (16-d features, 64 actions, up to 4 candidates, gold =
  the candidate a hidden linear map prefers under Gumbel label noise 0.5; the noise-free
  argmax agrees with gold on 66.5% of dev). Four immutable partitions, each its own
  hash-pinned file: train 2400 (the only rows a trial can read), dev 534 (baseline tuning,
  schedule search, choice among proposals), selection 533 (the preregistered decision), final
  533 (reported, decides nothing).
- Model and objective: the trainer's projection (width 32, depth 3) and `projection_loss`
  (cross-entropy, no KL or alignment term), batch 64, CPU only. Architecture, objective,
  data, candidate masks and evaluation code are fixed; only the optimizer program varies.
- Seeds: search seed 100; three paired evaluation seeds 0, 1, 2 (same initialisation and
  data order for every arm).
- Arms: **AdamW**, tuned on dev over learning rates {1e-3, 3e-3, 1e-2} with the trainer's
  warmup-cosine schedule; **schedule search**, the tuned rate under {warmup-cosine,
  constant, linear, step}; **proposals**, at most 8 replayed programs
  (`proposals-v1.jsonl`), 2 trials each (no-crash validation, then a dev measurement), 1
  retry for sandbox start failures only. The chosen proposal is the one with the highest
  dev accuracy among those that passed validation.
- Budgets: **equal-update** gives each arm's final run exactly 300 updates (search updates
  are reported separately). **Equal-wall-clock** gives each arm 120 s per evaluation seed.
  That covers its whole search (proposals, trials, evaluations, checkpoint I/O; the schedule
  arm also pays for the learning-rate tuning it starts from) plus final training in 100-update
  segments under a 3000-update schedule horizon. A segment starts only if the previous one
  still fits.
- Accounting per arm: total wall and CPU seconds (measured by the harness), training-only
  seconds (worker-reported), checkpoint I/O, evaluation time, proposal count and latency,
  agent tokens and cost (0 for replay), retries, failed trials by cause, updates.
- Decision: recommend a separately approved larger experiment only if, on the selection
  partition, the chosen proposal beats the better of AdamW and the schedule search on
  every evaluation seed under both budgets; otherwise stop. All seed outcomes, 95%
  t-intervals and paired differences are reported for selection and final.

**Learning-rate ownership.** An optimizer program owns its whole update rule, its schedule
included, as a function of the run's step and schedule horizon (the AdamW baseline too:
`programs/adamw.py` reproduces `Trainer`'s AdamW + LambdaLR bit for bit). No torch scheduler
exists in a trial, so a program and a scheduler can never both control the rate.

**Rollback state** (`state.py`): parameters, logit scale, the program's optimizer state, the
epoch permutation, cursor, epoch and step, the data-order generator, the global CPU RNG,
counters, history and selection state. Stored as safetensors + JSON with a manifest and
never unpickled, so a checkpoint a candidate wrote cannot run code in the harness, the
evaluator or the next trial. A checkpoint is written atomically and made read-only. RNG
inventory: training draws only from the data-order generator; the global RNG seeds the
initialisation and is checkpointed; NumPy and Python `random` are unused; CUDA and grad
scalers are refused (CPU only) until inventoried.

**Trials** (`worker.py`, `harness.py`): a trial runs N updates of a program from a
committed parent checkpoint. The trusted harness then re-validates the child: manifest,
architecture, finiteness, step, program and hyperparameters, and a batch order recomputed
from the parent. Only an accepted child is committed under its digest. A rejected trial
(program error, non-finite state, hard crash, timeout, CPU limit, invalid child) leaves every
committed state byte-identical, and its output stays on disk. A trial is refused before it
runs if its parent is incomplete or a complete child could not be retained (size cap, free
space); it never falls back to a code-only revert. Every decision is an append-only,
hash-chained record (`attempts.jsonl`) binding the parent, the program's sha256, the data,
tool and source revisions, the seed, the budget and the limits. A restarted run skips every
recorded step and re-runs an interrupted trial from its parent, keeping the partial output
aside.

**Isolation** (`sandbox.py`; bubblewrap is part of the devenv shell, and without it trials
are refused):

- Filesystem: a fresh root with `/nix/store`, the Python environment and the source tree
  read-only, plus the parent checkpoint, the program file and the train partition read-only
  and one writable output directory. Held-out partitions, the evaluator's records, the
  attempt log, other runs and the home directory do not exist inside.
- Process: new user, PID, IPC, UTS, cgroup and network namespaces (no network), no
  capabilities, `no_new_privs`, killed with its parent.
- Secrets: an empty environment apart from library paths and thread settings.
- Resources: CPU seconds, address space, file size and open files, capped by the trusted boot
  code before the program loads, plus a wall-clock kill.

A program shares its worker process, so it can fake its own result file or do extra
internal work. The harness trusts only the re-validated child, and the wall and CPU time it
measures itself.

**Evaluation** (`evaluator.py`): a fresh sandboxed process with only the committed checkpoint
and the scored partitions mounted. It loads parameter bytes from safetensors and scores them
with the trusted objective, and no candidate code is present. Its output binds the metrics
to the checkpoint digest, the parameter bytes and each partition's sha256.

**Tests** (`tests/test_optpilot.py`) cover these properties:

- Bit-exact equivalence of the AdamW program with the trainer.
- Byte-exact continuation after rejection at the first and a later update, a non-finite
  update, a hard crash and a timeout.
- Restart after the harness is killed mid-trial.
- Every escape attempt failing: held-out data, home, an environment secret, host loopback and
  external network, the attempt log, the evaluator source, the parent checkpoint, another
  run, the program file, 16 GiB of memory, and a shell.
- A CPU-limit kill.
- Refusal when a checkpoint cannot be retained.
- Rewritten history detection.
- Evaluator negative controls: logits flipped only while being scored (a temporary
  weight swap or rescale) score exactly like the honest twin in the fresh evaluator, while an
  in-process score changes; an altered checkpoint is refused.

Run: `python scripts/optpilot.py run --protocol configs/optpilot/protocol-v1.json --out
<run dir>` (from `python/`, inside `devenv shell`). `optpilot.py verify --run <run dir>`
re-checks the hash chain, every retained checkpoint, the pinned protocol and partitions, and
the report.

**Result (2026-10-22): stop.** The chosen proposal (AdaBelief) did not beat the tuned
baselines on every seed under both budgets. Three failing proposals were rejected with their
parents untouched (docs/RESULTS.md, "Optimizer-proposal pilot").

## Attention-to-recurrent conversion (issue #8): the CPU fixture

`python/src/rwkv_clm_adapter/train/convert/toy.py` is the first acceptance criterion of issue #8 and
runs anywhere CI runs: CPU, seeded, no downloads, no fla kernel. The recipe has two stages (per-layer
regression, then whole-model top-k KD with LoRA) and the fixture checks the failure modes that are
cheap here and expensive on a Spark:

| what | why it matters |
|---|---|
| one `(input, output)` pair per attention layer, hooks removed afterwards | a hook that captures the wrong tensor or leaks into later forwards poisons every later stage |
| the stated loss, `NMSE + 0.1 * (1 - cos)` | pinned by value: an exact match is 0; a sign flip on a unit vector is 4.2 |
| `choose_init` over `warm`, `donor`, `mapped` on **two** averaged calibration batches | the recipe picks a per-layer winner by measured loss; a fixture that cannot order candidates cannot verify that |
| `train_layer` reduces the loss and is byte-identical across two seeded runs | determinism is the criterion, not convergence quality |
| LoRA round-trip through `memory/lora.py` | a fresh adapter is the base model (gap 0.0) and merged equals unmerged within float32 reassociation (measured 2.4e-4, tolerance 5e-3) |

The fixture's 12 tests live in `python/tests/test_convert_toy.py`, beside Stage A's own contracts
(loss decomposition, disjoint held-out windows, curriculum parsing). Deliberately not here: real GDN or RWKV-7 modules,
teacher capture at 27B scale, Stage B KD, and any pinned download - those are the GPU stages of the
issue, gated behind this fixture passing.

### Stage A on a GPU host (`train/convert/stage_a.py`)

> **Erratum (2026-11-04):** the "NMSE" figures in the next two paragraphs are the training objective
> `NMSE + 0.1·(1 − cos)` measured on the one window the student was fitted on, not NMSE on a held-out
> batch. `stage_a.py` now reports `train_*`, `heldout_near_*` and `heldout_far_*` NMSE and cos
> separately; docs/RESULTS.md § "Erratum: the Stage A 'NMSE' was the objective, on the training
> window" has the correction and the held-out re-measurement.

Measured on linux-host-b's gfx1151, 2026-11-01: `Qwen/Qwen3.5-2B`, six full-attention layers, 300 steps per
layer at lr 2e-4, sequence 1024 - **88.8 s, 0.0228 GPU-hours, peak 4.19 GB**, final NMSE 0.040-0.051
and cos 0.976-0.981 (`runs/convert/stage-a-1024.json`, docs/RESULTS.md § "Stage A of the conversion
recipe"). Every layer chose the `warm` init over `donor` and `mapped`.

With a curriculum (`--stages 1024:300,4096:900`) it reproduces the recipe's 1024 -> 4096 schedule:
that staged run reached NMSE 0.027-0.043 on the recipe corpus in 0.3667 GPU-hours, against 0.047-0.085
for the same 1200 steps at 4096 alone. But the sharper A/B is `--stages 1024:1200`: the same 1200 steps
spent entirely at 1024 reach **0.0064-0.0092** in 0.0889 GPU-hours. The lever inside Stage A is steps at
a short sequence - and a short-sequence fit says nothing about long-range behaviour, which is the
reason the recipe still stages to 4096.

Run it from the bridged transformers-5 venv, inside the repo's library environment:

    source ~/.cache/rwkv-clm-tmp/env/gate_env.sh   # LD_LIBRARY_PATH for the ROCm wheels
    cd python && HF_HOME=/dev/shm/hf PYTHONPATH=src .venv-hf5/bin/python -m \
        rwkv_clm_adapter.train.convert.stage_a --layers 6 --steps 300 --seq 1024 \
        --out ../runs/convert/stage-a-1024.json

`gate_env.sh` is devenv.nix's `env.LD_LIBRARY_PATH`, copied out of the newest `.devenv/shell-*.sh`
(`grep -o "LD_LIBRARY_PATH=[^ ;]*"`), so torch imports without a `devenv shell` evaluation. Keep it
outside `/tmp`: on linux-host-b `/tmp` and `/dev/shm` are cleared, which also deletes the teacher snapshot
(re-fetch with `snapshot_download(revision=15852e8c...)`) and the sampled corpus (re-sample; its
sha256 is in docs/RESULTS.md).

The teacher snapshot lived in `/dev/shm/hf` for this run because `/home` was close to its ZFS slop
(docs/ENVIRONMENT.md); 4.55 GB of RAM, not disk. `accelerate` in `.venv-hf5` must be installed with
`--no-deps`, otherwise uv resolves a CUDA torch and replaces the repo's ROCm build.

### Stage B and the converted model's checks (`train/convert/stage_b.py`, `needle.py`)

Stage B ports the recipe's whole-model top-k KD with LoRA (`kd.py`, `cache.py` at Longbook27-v2
`46319430`, Apache-2.0; the module header lists the file hashes and every stated difference). The steps:
1. Stage A `--stream --save-students DIR` writes each converted layer's trained GDN block.
2. `stage_b` caches the teacher's top-32 log-probabilities for the recipe's length plan.
3. It assembles the all-GDN student: the teacher's weights, plus Stage A's blocks, loaded strictly.
4. It trains 600 steps: converted layers fully in fp32, LoRA r32 / α64 on the native GDN layers.
5. It reports held-out KL and the student/teacher perplexity ratio on ≥ 1M tokens of held-out documents, then
   merges the adapters and saves a standalone checkpoint.

```
cd python && PYTHONPATH=src .venv-hf5/bin/python -m rwkv_clm_adapter.train.convert.stage_b --model <teacher> \
    --model-revision <rev> --students <dir> --corpus-dir <wikimedia parquet dir> --work <dir> --out <ckpt> \
    --receipt <json>
```

Each step resumes from its files under `--work`. An all-GDN model's default cached forward raises in
transformers 5.20, because `get_seq_length` needs an attention layer. Stage B therefore runs `use_cache=False`,
and the `gdn` memory backend passes explicit positions.

Checks on the converted checkpoint:
- `scripts/check_gdn_service_contract.py`: `tests/memory_contract.py` through the adapter's `Service` at each
  `recur` storage.
- `python -m rwkv_clm_adapter.train.convert.needle --backend {gdn,fla,hf}`: the recipe's needle-in-a-haystack
  test at 4K-128K. It covers the converted model (`gdn`), the attention teacher (`hf`) and RWKV-7 G1j (`fla`, in
  the repo venv). Prefill is chunked through the backends' own `ingest`.

Tests: `tests/test_convert_stage_b.py`, `tests/test_needle.py`, and in the bridged venv
`tests/stage_b_contract.py`.

## Backbone adaptation (when frozen features are not enough)

`memory/lora.py` (`LoraMemory`) wraps the r/k/v/o projections of the last N RWKV blocks
(`MemoryBackend.lora_modules`) in LoRA (rank r, B = 0 at init, so a fresh adapter is the base
model). Truncated BPTT (`features_grad`): the stream prefix runs without grad, and the last
`tail_tokens` stream tokens plus the read suffix run with grad through fla's chunk kernels.
`lm_nll` is the next-token loss on text windows (a no-grad context, then the window with grad).
An adapted backbone is a different memory revision: `revision["lora"]` carries the adapter
sha256 and changes after every optimiser step (`bump()`), so frozen-model caches and projections
never match it. `lora-smoke` is the minimal joint LoRA + projection check (`lora.safetensors` +
`lora.json`); the self-learning hybrid below trains the same adapter.

## Data: the episode simulator

`python/src/rwkv_clm_adapter/sim/`: its package docstring is the authoritative description.
It mirrors the runtime's decision-relevant semantics from `crates/swarm-core`:

- ingest texts, including Rust `{:?}` formatting;
- blake3 message ids, content hashes and evidence labels, bit-exact;
- candidates, packets, `execute` validity, material/stale rules and scheduling timers;
- replies, corrections, cancellation, `update_task` and exact postcard envelope sizes.

Current generator: **`rwkv-clm-sim/15`**. It includes delegated-completion Findings,
root fetch-before-complete candidates and worker communication recovery (authenticated
receipts, measured Ack/reply timers, bounded status probing, split retry budgets,
correction acknowledgements/retries, evidence reuse and queued-send withdrawal).
`/7` adds working-reply fallback from quick-repeat ACK cadence to measured work cadence
and bounded patience from the first receipt (expiry is the later of last receipt + T
and first receipt + 3T/2). Unanswered probes do not extend that bound; idle-peer probing
retains its earlier cadence.
`/8` adds normal lossy replay of a completed lookup's current verified response before
its done status, only for the original request owner. Answered/cancelled-source evidence
retransmissions are stale before timer refresh. Useful late evidence retires pending
same-fact/same-peer retries, not independent holders; outgoing worker requests still
cover one fact each.
`/9` leaves possibly delivered work running when its Ack is missing. Receipt-loss
backoff is an absolute per-peer bound, doubled once per loss round, capped at a fifth
of the request timeout and reset only by authenticated receipts. It is combined with
fresh RTT estimates by `max`, not multiplication; ordinary/quick status probes retain
their existing cadence. Completion, cancellation, removed facts, policy-selected
redundant cancellation and a successfully sent alternate-peer assignment retire
Unacked work. Same-peer retries preserve useful earlier attempts, and kept facts or
independently acknowledged work remain unaffected. The base RTT timing is unchanged.
`/10` supersedes a still-queued admission Ack with its valid ready Finding,
EvidenceResponse or Result, matched by recipient, subtask and request. Validation
precedes withdrawal. Required correction Acks, unrelated or handed-over Acks,
Progress and uncorrelated/refused replies retain their existing behavior; ready
replies remain ordinary lossy messages. No retry budget or model recovery choice changes.
`/11` retires a completed lookup/delegation's correction subscription on authenticated
cancellation. Recipient, original request and original task scope the shared watch,
pending correction receipts/queued sends and open correction re-checks. Other subscribers
and completed parent results stay unchanged; handed-over frames cannot be recalled.
`/12` retains correction retry receipt lineage: an authenticated Ack for an earlier
identical attempt settles the current retry, not another revision. Identical received
corrections share only an unconfirmed Ack with matching sender, task, original request
and full body; delivery ends the association, allowing a fresh Ack after loss. Light
snapshots preserve this state without claiming crash/replay or Rust checkpoint parity.
`/13` owns each artifact-fetch job by agent/task/fact and a distinct completion id.
Cancellation, authenticated correction or fact removal retires obsolete jobs before
they can ingest evidence, consume budget or delay quiescence. Same-hash replacement
spans, dropped/re-added facts and ABA replacements cannot consume an old result. Kept
facts and other tasks retain their live fetches; normal success/failure handling is
unchanged. Light snapshots retain ownership and the job sequence, not artifact-RPC
retry or durable crash/replay behavior.
`/14` retires simulated outbound delay, retry-backoff and admission-link waits at
the waiting envelope's expiry plus one millisecond, so admission remains valid
throughout the expiry millisecond. Expired frames cannot hold their recipient's
queue. Deadline-less waits, ordinary drop precedence, shuffle collection windows
and independently failing frames remain unchanged. This models the simulated wait
boundary, not real transport RPC admission/overload or crash/replay.
`/15` retires a withdrawn frame's marker when its obsolete outgoing callback is
discarded. After the old queue drains, a non-overlapping reissue of the same id is
admitted normally; original withdrawn frames and unrelated active waits remain
protected. Light snapshots preserve this behavior, not overlapping recovery reissues
or durable crash/replay.
After loss the learned policy still chooses retry/defer/complete. Typed-coordinator
actions and Iroh/Hello timing remain outside this worker simulator.

Generate new data and rebuild Stage D pools in **fresh directories**. Current pool,
warm/eval and DAgger rollout fingerprints bind the simulator version, even if scenario
rows/text hashes happen to match an old pool. Exact text embeddings may still be reused
under their existing content/revision checks. Historical raw datasets and source-bound
manifests remain readable as their original versions; do not relabel them `/15` or
overwrite the recorded `/5` through `/14` datasets, traces, scripts, results or selected model bundles.

It runs seeded episode families: delayed_fact, correction, changed_question,
absent_correct, invalid_candidates, no_comm and dependent, plus `harbor_shape`, which mirrors the
Harbor tasks instead of generalising `cooperative`: a lead with **no shard**, one root task of
5-6 facts, and 2-3 separate source holders owning 1-2 topics with 2-3 facts each, so nothing is
answerable from the assignee's own shard (`python/tests/test_sim.py` pins the shape). Adding a
family is additive: the other families draw identically, so the generator version is not bumped
and old pools stay reproducible. Optionally it also runs the runtime's own
`swarm eval --generate` suites (`runtime_random`).

Labels come from counterfactual branching. At each sampled decision point the world
snapshot is restored, each candidate is forced, and the fixed rules.py policy continues
until quiescence or the horizon. Then:

- success means the root task answer contains every expected value; sub-agents are judged
  by task-level success;
- cost counts steps, messages, exact bytes, compute and time;
- return = success − weighted costs;
- gold = argmax return over valid candidates;
- target = softmax(return/τ) over valid candidates.

The continuation policy is a data tool, not the label.

Parity against real runtime traces is measured by `sim.parity.compare`. MODEL_NOTES.md §8
reports historical simulator evidence, not a new `/10` trace comparison. Obsolete `/5`
fixture comparisons were retired without rewriting those immutable fixtures; current
behavior has isolated regression coverage. Known differences are listed in the sim
docstring.

## Real data: MiMo-V2.6-RL-oss (task routing)

[XiaomiMiMo/MiMo-V2.6-RL-oss](https://huggingface.co/datasets/XiaomiMiMo/MiMo-V2.6-RL-oss) is
pinned at revision `639865fd3374018d6cb29b9fb82dd531406fcf5f`. It is Apache-2.0 and not gated.
It holds agentic RL environments, not rollouts: one user prompt per task and an empty
`reward_model.ground_truth` in all 7,780 rows. Verification needs the task's amd64 container
(tests, sanitizer checks), a rubric or LLM judge, or visual grading. The facts and the design
choice are in MODEL_NOTES.md §10.

With no responses or rewards, the one decision the data labels exactly is **routing**: which
peer should take the task. `real/mimo.py` builds one decision per task:

- **Stream.** The router's stream is `task.assigned` with the exact prompt.
- **Packet.** The question is the same exact prompt, plus `task.origin=root` and empty
  `agent.holdings`. The reference CLM (packet) and the hybrid (stream + read) therefore see the
  same text.
- **Candidates.** There are k = 5, all the runtime's own `request_information` candidate (sim
  `fact_cand`, key `task_result`), differing only in the peer topic. Topics are the README task
  families (`software engineering`, `vulnerability reproduction`, `web development`,
  `symbolic music composition`), `terminal command-line tasks` for general/terminal_bench, and
  the 16 business-domain slugs of the general_agent environment ids. Half of the negatives come
  from the gold's group (engineering / business / creative), the rest from all other domains,
  and the order is shuffled per episode.
- **Labels.** Gold is the task's domain (`label_source` = `metadata:domain`): success and
  return are 1 for gold and 0 otherwise, target is one-hot and costs are `null`. This is a
  metadata label, not an outcome, and gives no calibration claim.
- **Problem groups and splits.** Exact duplicate prompts (after lower-casing and whitespace
  collapse) are dropped to one. Near duplicates (MinHash, 64 permutations over character
  8-shingles, 16 LSH bands within a config, estimated Jaccard ≥ 0.8) and the tasks of one general
  scenario (`s3k_<n>`: shared workspace and systems) share a group. The split is
  `split_of("mimo:" + group, 10, 30)`: train 60 / val 10 / test 30, so every domain has held-out
  problems.
- **Token budget.** A prompt whose reference packet exceeds the CLM budget (2048 Qwen3-8B tokens,
  counted like the encoder, for both reference templates) is excluded, never truncated. The
  hybrid's RWKV reads the same text.
- **Manifests.** `fetch_mimo.py` writes `runs/data/mimo/<revision>/`: JSONL rows unchanged, plus
  `snapshot.json` with the LFS sha256 of each parquet file checked against the Hub, the JSONL
  sha256, row counts and license. `convert-mimo` refuses a snapshot whose JSONL does not match.
  The episode manifest records the snapshot, the config, the topics and per-domain stats. `mix`
  concatenates episode files and keeps every source's manifest. The feature, teacher and action
  caches are content-keyed, so the simulator part of a mix reuses them.
- **Endpoint.** Every Hub request the fetcher makes goes to one endpoint: the revision metadata,
  the five parquet files and the README. The endpoint is `--endpoint`, else `HF_ENDPOINT`, else
  `https://huggingface.co`.
  - A mirror gets the same admission checks: revision, license, gated or private, and every file's
    sha256. A miss or a mismatch there fails, and nothing falls back to another endpoint.
  - `snapshot.json` records `endpoint` as where the bytes came from, apart from the repository,
    revision and hashes that say what they are. An endpoint carrying credentials is refused;
    private or authenticated datasets are a separate design.
  - To fetch from a LAN Hub mirror (OnixResearch/hugginghub PR #1), seed it with revision
    `639865fd…` of `XiaomiMiMo/MiMo-V2.6-RL-oss`: its revision metadata with LFS sha256s, the
    five parquet files and `README.md`.
  - Plain `http://` adds neither authentication nor TLS, so use it only on a trusted link.
  - `scripts/fetch-models.sh` downloads models through `hf download`, whose endpoint handling is
    not tested here, and clones its GitHub sources separately.

Full conversion at the pinned revision:
- 7,780 rows; 307 exact duplicates dropped (all cyber).
- 40 prompts over budget (code 22, webdev 18).
- 7,433 decisions in 6,919 groups. 492 groups hold more than one problem, including 1,019
  near-duplicate pairs (music 417 templated prompts, cyber 602).
- Decisions per domain: code 2,676, webdev 2,075, music 1,000, general 925 (16 business
  domains), cyber 693, terminal 64.

`mimo_route_smoke.json` samples up to 150 per domain, 320 for general (round-robin over the 16
business domains) and all 64 terminal tasks: 984 decisions, 301 of them test.
- The conversion is deterministic: data_sha256 `4e3bc2cd…eede` on linux-host-b (x86_64, pinned
  tokenizer copy) and on gb10-node-3 (aarch64, `models/hf/Qwen/Qwen3-8B`).
- Mixed with Stage C v5 (`runs/stage_c/mimo_route_smoke/episodes.jsonl` on gb10-node-3, manifest
  `29cf8772…`), the set has 7,080 decisions: sim 6,096 (test 564, the v5 test split) and mimo 984
  (test 301). Leakage is clean.

```sh
# pinned snapshot (CPU; 21 MB of parquet -> runs/data/mimo/<revision>/), own locked env (pyarrow)
uv run --locked --script python/scripts/fetch_mimo.py --out runs/data/mimo
# the same, from a mirror seeded with that revision (or set HF_ENDPOINT)
uv run --locked --script python/scripts/fetch_mimo.py --out runs/data/mimo --endpoint http://hub.lan:8080
# routing episodes (CPU; token budget with the pinned Qwen3-8B tokenizer)
cd python && uv run --extra cpu python -m rwkv_clm_adapter.train.cli convert-mimo \
  --snapshot ../runs/data/mimo/639865fd3374018d6cb29b9fb82dd531406fcf5f --config configs/mimo_route_smoke.json \
  --tokenizer ../models/hf/Qwen/Qwen3-8B --out ../runs/data/mimo_route/smoke/episodes.jsonl
# synthetic + real, then the unchanged Stage C pipeline (evaluate reports mimo/<domain> per category)
uv run --extra cpu python -m rwkv_clm_adapter.train.cli mix \
  --inputs ../runs/stage_c/smoke_v5/episodes.jsonl ../runs/data/mimo_route/smoke/episodes.jsonl \
  --out ../runs/stage_c/mimo_route_smoke/episodes.jsonl
```

CPU path proof (deterministic-test memory and action space, not a model result):
`gen_cpu_smoke.json` + `mimo_route_cpu_smoke.json` (word counter, 512-token budget) → mix →
prepare → train → evaluate ran in 20 s on linux-host-b. That is 233 decisions (141 sim + 92 mimo),
leakage clean, and `eval_test.json` reports `"synthetic": false` and per-category `mimo/*`.

**Sim-only vs mixed from one prepared set.** `train --train-sources sim` (TrainConfig
`train_sources`) trains, and selects its checkpoint on val, using only the rows whose category
source matches. The source is the `<source>/` prefix of the category; simulator categories have
none. With `SIM_ONLY=1`, `stage_c_pipeline.sh` adds `train/hybrid_sim_only`, the zero-shot
transfer baseline, next to the mixed runs. `evaluate --runs label=run_dir` takes the variant from
the run's projection.

### Phase 2: music response candidates (generated, labelled by our checker)

- **Prompts.** The 504 short zh music prompts (`music_gen.json` `select`).
- **Generation.** `real/generate.py` sends N = 4 samples per prompt to an OpenAI-compatible
  endpoint: non-thinking via `chat_template_kwargs`, T = 1, a per-request seed from
  (prompt, sample).
  - The output is append-only JSONL, one line per finished request; a re-run skips the pairs
    already done, so the job resumes where it stopped.
  - `--probe-seconds S` stops starting requests after S seconds and projects the remaining wall
    time from the measured output tokens/s.
- **Labels.** `label-music` applies `real/abc.py`. This is **our** rule checker
  (`rwkv-clm-abc-rules/1`), not the official MiMo verifier, which the dataset does not ship. It
  checks five rules: the first `K:` has the asked tonic and major/minor; the first `Q:` has the
  asked BPM; the first `M:` has the asked meter (`C` = 4/4); the number of `V:` voices (none = 1)
  is the asked count; every voice's written bar count is within ±10% of the asked bars.
- **Decision points.** `convert-music` makes one decision per prompt. The packet and stream are
  the routing set's (exact prompt). The candidates are the responses themselves, kind
  `response`, whose text is the exact response; this is not a runtime action kind, and both
  candidate templates use the description.
  - Success = the checker's pass; target = uniform over the passing candidates; gold = the first
    pass.
  - A candidate is excluded, never truncated, if its text is over the 2048-token CLM action
    budget, contains a label word, or is empty or errored.
  - A prompt is kept only if at least one kept candidate passes and one fails; all-pass and
    all-fail prompts are dropped and counted.
  - The split uses the routing set's problem groups, so a prompt and its near duplicates share a
    split in both sets.

**Status.**
- The generation probe ran (RESULTS.md, MiMo section, "Phase 2 (music responses): generation
  probe"): 66 responses in 600 s plus the drain, at 90–110 tokens/s and 1,236 tokens per
  response.
- The full N = 4 × 504 run projects to 6–7.5 h of the shared DeepSeek service and has not been
  run. No music training or evaluation has been run.
- The probe output stays in `runs/data/music_gen/responses.jsonl`, and every option below
  resumes from it.

Options. [INFERENCE] Estimates use about 110 tokens/s at concurrency 16, 1,236 tokens per
response, and the probe's 5/16 mixed-prompt rate:
- **(a) Time-boxed N = 4.** Run the resumable generation with `--probe-seconds 7200`. Prompts go
  in sorted order, so the result is the first ~170 prompts (~680 requests): about 2.1 h and
  about 50 decisions.
- **(b) N = 2 over all 504 prompts.** Use a copy of `music_gen.json` with `"n": 2` and the same
  `n` in `music_response.json`: about 3.1 h. Pairs give fewer mixed prompts than quadruples.
- **(c) N = 4 over all 504 prompts in several windows.** Rerun the same command; it skips what
  is done: about 6 h in total and about 150 decisions.

```sh
# generation (CPU client on gb10-node-3, DeepSeek serving :8888); detached, resumable, append-only.
# Concurrency 16 at most (the service is shared); stop if errors climb (the log prints ok/errors).
REMOTE_HOST=gb10-node-3 scripts/remote.sh job start music-gen -- bash -c 'source python/scripts/pipeline_lib.sh && \
  cd python && MEMGUARD_MIN_AVAIL_GB=8 memguard uv run --extra cuda --frozen python -m rwkv_clm_adapter.real.generate \
  --config configs/music_gen.json --snapshot ../runs/data/mimo/639865fd3374018d6cb29b9fb82dd531406fcf5f \
  --out ../runs/data/music_gen/responses.jsonl --summary ../runs/data/music_gen/run.json'
# (probe: add --probe-seconds 600 and --summary ../runs/data/music_gen/probe.json; option (a): --probe-seconds 7200)

# labels + decisions (CPU)
cd python && uv run --extra cuda python -m rwkv_clm_adapter.train.cli label-music \
  --snapshot ../runs/data/mimo/639865fd3374018d6cb29b9fb82dd531406fcf5f --responses ../runs/data/music_gen/responses.jsonl \
  --config configs/music_response.json --out ../runs/data/music_gen/labels.jsonl
uv run --extra cuda python -m rwkv_clm_adapter.train.cli convert-music \
  --snapshot ../runs/data/mimo/639865fd3374018d6cb29b9fb82dd531406fcf5f --responses ../runs/data/music_gen/responses.jsonl \
  --config configs/music_response.json --tokenizer ../models/hf/Qwen/Qwen3-8B --out ../runs/data/music_response/episodes.jsonl
uv run --extra cuda python -m rwkv_clm_adapter.train.cli mix --inputs ../runs/stage_c/smoke_v5/episodes.jsonl \
  ../runs/data/music_response/episodes.jsonl --out ../runs/stage_c/music_response/episodes.jsonl

# window 2 (GPU; DeepSeek unloaded first): Stage C with the sim-only baseline next to the mixed runs.
REMOTE_HOST=gb10-node-3 scripts/remote.sh job start stage-c-music -- bash -c 'MEMGUARD_MIN_AVAIL_GB=12 SKIP_LORA=1 SIM_ONLY=1 \
  DATA=runs/stage_c/music_response/episodes.jsonl OUT=runs/stage_c/music_response \
  CONFIG=python/configs/train_smoke.json BENCH_N=100 bash python/scripts/stage_c_pipeline.sh'
```

Window-2 estimate. [INFERENCE] It is scaled from the routing runs on A (Qwen3 phase peak
43.0 GiB, RWKV features 1,103 s for 6,449 decisions). For about 150 decisions with up to 4
candidates of about 1.2k tokens each:
- Qwen3 action encodes, about 0.7M tokens: 10–15 min including load, peak about 40–45 GiB
  reserved.
- RWKV features: about 1 min.
- Three training runs: about 1 min.
- Bench: about 3 min.
- Total about 20 min.

## Noble corpus (self-supervised)

The user's Noble repository (`../noble`) is a text corpus for the self-learning hybrid (design:
MODEL_NOTES.md §12; trainer: "Self-learning hybrid" below). Two scripts produce it, following the
MiMo pattern:
- **`python/scripts/snapshot_noble.py`** (stdlib only, own lock) reads only the git objects of one
  pinned commit (`rev-parse`, `log`, `ls-tree`, `cat-file --batch`, all with
  `--no-optional-locks`). It never reads the working tree or writes into the repository.
  - It records the sha, subject and date, gives every tree entry exactly one filter rule, and
    exports the included blobs byte for byte.
  - Output: `runs/data/noble/<sha>/files/` and `snapshot.json` (per file: path, blob, bytes,
    sha256, category, included, rule).
- **`convert-noble`** (`real/noble.py`) turns the snapshot into Stage C episodes with the same
  schema as the simulator and MiMo, plus LM shards and candidate pools.

Pinned revision: `096b3d820b66a94f78e46ac3a2dd5c5660bfe6e2` (2026-09-26). The tree has 973 files
and 1.40 GB; 754 files and 6.62 MB are included.

**Filter (first matching rule wins).**
1. Path exclusions: the historical handoff snapshot and its zip, archives and binaries (gz, xz, zip,
   tar, `.part-*`, olean, …), lockfiles (`Cargo.lock`, `flake.lock`, `lake-manifest.json`,
   `*.lock`, `*toolchain-lock*`), generated receipts (every `verification/**/*.json`,
   `*extraction-lock*`, `source-inventory.*`), generated exports (`policy/*.json`, `specs/*.json`,
   `specs/verification/*.json`, `.cairn/*.json`) and `*.log`.
2. The include allowlist by path; anything else is `unselected`.
3. Content exclusions of selected files: NUL bytes or invalid UTF-8, the
   `<!-- Generated compatibility view` marker, an Aeneas/Charon header in the first 6 lines of a
   Lean file, more than 256 KiB (0 files; `--allow PATH=REASON` keeps a file and records the
   reason), and zlib ratio < 0.05 (machine-repeated stress inputs).

| rule | kind | files | bytes |
|---|---|---:|---:|
| `binary_archive` | exclude | 20 | 1005125247 |
| `build_log` | exclude | 4 | 128357 |
| `cairn_change` | include | 58 | 327648 |
| `cairn_doc` | include | 2 | 8223 |
| `cairn_spec` | include | 12 | 686721 |
| `conformance` | include | 13 | 267803 |
| `generated_export` | exclude | 14 | 371954 |
| `generated_lean` | exclude | 13 | 4990902 |
| `generated_receipt` | exclude | 61 | 379488135 |
| `generated_view` | exclude | 12 | 404719 |
| `handoff_snapshot` | exclude | 36 | 657587 |
| `js` | include | 45 | 1010534 |
| `lean` | include | 99 | 1007029 |
| `lockfile` | exclude | 17 | 204651 |
| `nickel` | include | 11 | 67705 |
| `nix` | include | 32 | 185257 |
| `noble_source` | include | 44 | 6059 |
| `not_regular_blob` | exclude | 1 | 20 |
| `readme_review` | include | 5 | 95949 |
| `repetitive` | exclude | 2 | 112776 |
| `rust` | include | 376 | 2436712 |
| `shell` | include | 8 | 89459 |
| `specs_doc` | include | 7 | 96966 |
| `unselected:(none)` | exclude | 13 | 346 |
| `unselected:.json` | exclude | 2 | 14384 |
| `unselected:.patch` | exclude | 1 | 527 |
| `unselected:.toml` | exclude | 22 | 9058 |
| `unselected:.yaml` | exclude | 1 | 280 |
| `verification_doc` | include | 22 | 255954 |
| `wat` | include | 14 | 75541 |
| `wit` | include | 6 | 3282 |

**Corpus per category** (train/val/test, after exact dedup; tokens = Qwen3-8B, RWKV = RWKV-7
World tokenizer of the stream events):

| category | files | bytes | Qwen3 tokens | RWKV tokens | eligible chunks |
|---|---|---|---|---|---|
| all | 570/77/88 | 5296185/643464/660005 | 1308019/155384/163958 | 1485849/177623/186453 | 4299/490/517 |
| conformance | 11/0/2 | 211278/0/56525 | 64105/0/15859 | 66710/0/16940 | 234/0/53 |
| docs | 30/2/4 | 376256/40143/40693 | 90888/9780/10449 | 100096/10722/11586 | 313/30/35 |
| js | 30/5/10 | 806777/98058/105699 | 203860/23699/27607 | 243163/28050/32607 | 715/81/96 |
| lean | 82/4/6 | 776124/145542/65739 | 205259/38792/17101 | 224598/43843/18756 | 718/152/55 |
| nickel | 8/1/2 | 56390/2945/8370 | 19518/1351/2303 | 19973/1298/2833 | 73/4/7 |
| nix | 24/4/4 | 146454/18199/20604 | 37645/4586/5241 | 42278/5172/5996 | 98/12/15 |
| noble | 32/7/2 | 4194/1089/157 | 1608/421/80 | 1765/454/76 | 1/0/0 |
| rust | 302/37/37 | 1948444/243015/245253 | 451505/56007/57111 | 530842/65224/67075 | 1284/159/168 |
| shell | 6/1/1 | 71107/10936/7416 | 20978/3196/2132 | 23931/3534/2386 | 76/11/6 |
| spec | 30/13/18 | 835919/76722/100783 | 189902/15346/22884 | 207870/16865/24738 | 713/36/72 |
| wat | 10/2/2 | 60938/5837/8766 | 22052/1933/3191 | 23830/2150/3460 | 74/5/10 |
| wit | 5/1/0 | 2304/978/0 | 699/273/0 | 793/311/0 | 0/0/0 |

**Processing** (`real/noble.py`):
- **Dedup and groups.** 19 exact duplicates (same sha256) are dropped to one: 9 identical
  `.cairn/archive/*/metadata.json` stubs, 4 `proofs/m3/NobleM2` files identical to m2, and 6 mc2
  contract fixtures identical to mc1. 735 files remain in 646
  groups; 39 groups hold more than one file, linked by 94 union edges:
  - 35 MinHash pairs (128 permutations, character 8-shingles, all pairs, Jaccard ≥ 0.5): the
    m2/m3 copies of `NobleM2`, mc1/mc2 contract fixtures, m2/m3 coverage gates;
  - 4 shared chunks of ≥ 64 tokens;
  - 55 shared lines of ≥ 120 normalised characters.

  The largest group (21 files) is the canonical `.cairn/specs` plus the archived spec deltas that
  copy their requirement text. Next come the verification gate scripts of m5–m8 (10), the contract
  fixtures (7) and the `noble-wasm` admission modules (7).
- **Split.** Per category (the group's majority by tokens), groups are ordered by
  `sha256(seed:group)` and assigned by cumulative-token midpoint: test < 10 %, val < 20 %, else
  train. A group never crosses splits, and a big group always lands in train.
- **Chunks.** Whole lines are packed greedily into chunks of ≤ 256 Qwen3 tokens; 70 lines over 256
  tokens are cut at whitespace. The chunks of a file concatenate to the file byte for byte.
  - 7,107 chunks: 5,715 interior, 474 with a leakage label word, 5,306 *eligible*.
  - Eligible = interior (neither the first nor the last chunk of a file), ≥ 16 tokens, no label
    word. Only eligible chunks are candidates.
- **Windows.** Consecutive chunk ranges of ≤ `window_tokens` Qwen3 tokens (8,192; `cpu_smoke`
  4,096). A window is one LM shard row (the TBPTT unit) and one episode's stream: one
  `noble.chunk` event per chunk, with the exact text.

**Decisions** (`source="noble"`, `provenance="self-supervised"`, `revision=<sha>`,
`label_source="self-supervised"`). K = 8 candidates of kind `response` (the text is an exact
chunk); the gold position is shuffled by a seeded rng.
- `next_chunk`: stream = the window prefix, gold = the true next chunk.
- `recall`: gold = a chunk at least 2,048 budget tokens before the decision point, so outside the
  reference packet. Up to `golds_per_point` = 3 golds per point.
- Distractor tiers (one per decision, preferred tier from a hash, falling back when infeasible):
  - `hard`: same file or near-duplicate group, other positions;
  - `medium`: same category, other groups;
  - `easy`: another category, with category weights fitted so that each category is as frequent
    among easy distractors as among golds.

  All distractors come from the decision's split and from the gold's population:
  - `next_chunk`: eligible chunks;
  - `recall`: eligible chunks followed by ≥ 2,048 tokens in their window (`recall_ok`). Recall
    distractors never occur in the stream, and same-file hard recall distractors lie after the
    context.

  Texts are pairwise distinct and never equal to the gold.
- **Packet.** The question names the file. The evidence is the newest context chunks that fit
  2,048 tokens for both reference templates; chunks are never cut, and the older ones are what
  the reference loses.
- **Per-decision `meta`.** `task`, `tier`, `candidate_chunks`, `candidate_tiers`,
  `candidate_seen`, `gold_chunk`, `context` (stream chunks and Qwen3/RWKV tokens),
  `reference_truncation` (packet tokens per template, evidence and dropped chunks, the first
  evidence chunk), `recall_distance_tokens`, and `baseline_scores.lexical_bm25`.
- The decision category is `noble/<task>/<tier>`, so `evaluate` reports task × tier and the
  train-source mask (`--train-sources noble|sim`) works unchanged.

**Outputs** (`runs/data/noble/<sha>/<config name>/`):
- `episodes.jsonl` (+ manifest);
- `lm/{train,val,test}.jsonl`: file_id, path, group, category, window, chunk range and ids, exact
  text, token counts;
- `pools/{train,val,test}.jsonl`: chunk_id, exact text, file, group, category, index, interior,
  eligible, recall_ok, token counts;
- `noble_manifest.json`: every count, near-dup evidence in the episode manifest, token estimates
  and shortcut probes.

Each JSONL file has its own `write_manifest`.

**Decision counts** (next_chunk / recall; hard / medium / easy):

| config | train | val | test |
|---|---|---|---|
| `noble_smoke` (4,600) | 1,500 (383/640/477) / 1,500 (293/713/494) | 400 (88/165/147) / 400 (111/85/204) | 400 (102/155/143) / 400 (84/176/140) |
| `noble_full` (11,116) | 4,272 (1,053/1,799/1,420) / 4,946 (995/2,323/1,628) | 487 (109/207/171) / 492 (129/112/251) | 516 (135/201/180) / 403 (85/177/141) |
| `noble_cpu_smoke` (400) | 120 / 120 | 40 / 40 | 40 / 40 |

- **Points.** `smoke` and `full` take every point of every window (`per_window` null).
  - Recall has up to 3 golds per point. Smoke caps each split and task with a seeded uniform
    subsample.
  - Before the cap there are: next_chunk 4,272 / 487 / 516 (train/val/test), recall 4,946 /
    492 / 403.
  - 13 recall points had no feasible tier and were dropped.
- **Test is small in files.** Test recall comes from only 17 files, and `recall/hard` from 2.
  Every test report should add the per-file-clustered means (`shortcut_probes_test[*].by_file`)
  and the file count next to the raw rate.
- **Recall distance.** 2,051–7,625 Qwen3 tokens in smoke (median 2,908).
- **Reference truncation (smoke).**
  - `next_chunk`: 5.1 evidence chunks on average, context truncated in 41 % of decisions, mean
    packet 1,335 tokens.
  - `recall`: 7.4 evidence chunks, 12.7 older chunks dropped, always truncated, mean packet 1,896
    tokens (max 2,048).

**Shortcut probes on the smoke test split.** Accuracy at K = 8: chance 0.125, SE 0.0165 per
task. Raw rate, and the per-file-clustered mean in parentheses:

| probe | next_chunk | recall | next_chunk hard / medium / easy | recall hard / medium / easy |
|---|---|---|---|---|
| length bucket (learned on train) | 0.123 (0.135) | 0.101 (0.161) | 0.112 / 0.139 / 0.114 | 0.052 / 0.123 / 0.102 |
| first token (learned on train) | 0.153 (0.144) | 0.107 (0.121) | 0.149 / 0.200 / 0.104 | 0.046 / 0.066 / 0.196 |
| longest candidate | 0.120 (0.105) | 0.122 (0.126) | 0.144 / 0.159 / 0.059 | 0.052 / 0.098 / 0.195 |
| **BM25 vs last context chunk** (baseline) | **0.740** (0.829) | **0.615** (0.741) | 0.186 / 0.910 / 0.951 | 0.202 / 0.619 / 0.857 |

- **Length and first token** are near chance per task.
- **The cells that deviate are clustered.**
  - `recall/easy` longest (0.195): the per-file mean is 0.099. Two conformance JSON files supply
    44 of its 140 decisions, with per-file rates of 0.67 and 0.50; the other 10 files are at
    0.00–0.01.
  - `next_chunk/medium` first token (0.200): the per-file mean is 0.166 over 61 files. In train,
    the first-token classes (indentation depth × alpha/symbol) of golds and distractors agree
    within 0.01.
  - With 17 recall files, test deviations of this size are expected.
- **Mitigations built in.** Two stronger shortcuts were found and removed while the converter was
  built:
  - Easy distractors are length matched to ±4 tokens; unmatched sets gave "longest" 0.21 on
    `recall/easy`.
  - Recall distractors are drawn from the recall-gold population.
- **BM25 is the baseline to beat.** It solves the medium and easy tiers (topical overlap with the
  file being read) and is near chance on `hard`, the informative tier.

**Token estimates for the GPU window** (`noble_manifest.json` `estimates`):

| | smoke | full |
|---|---:|---:|
| unique candidate chunks to embed with Qwen3 (action side) | 5,145 chunks = 1.24M tokens | 5,306 chunks = 1.28M tokens |
| reference packets, per reference template (Qwen3 state encodes; `prepare` only) | 7.43M | 18.1M |
| RWKV stream, each decision from scratch | 17.6M | 43.7M |
| RWKV stream, each episode window once (snapshot per decision) | 1.43M | 1.61M |
| RWKV read suffix (packet evidence) | 7.67M | 18.7M |
| LM shards (RWKV tokens, train / val / test) | 1.49M / 0.18M / 0.19M | same |

The action side needs one Qwen3 pass over the whole candidate pool. The RWKV stream cost depends
on whether the trainer snapshots each window once (1.4–1.6M) or re-streams every decision
(17.6–43.7M).

```sh
# pinned snapshot (CPU, seconds): read-only git plumbing on ../noble
uv run --locked --script python/scripts/snapshot_noble.py --repo ../noble \
  --rev 096b3d820b66a94f78e46ac3a2dd5c5660bfe6e2 --out runs/data/noble
# decisions, LM shards, pools (CPU; Qwen3-8B tokenizer; about 2 min per config on linux-host-b)
cd python && uv run --frozen --extra cpu python -m rwkv_clm_adapter.train.cli convert-noble \
  --snapshot ../runs/data/noble/096b3d820b66a94f78e46ac3a2dd5c5660bfe6e2 --config configs/noble_smoke.json \
  --tokenizer ../runs/data/tokenizers/Qwen3-8B@b968826d9c46dd6066d109eabc6255188de91218 \
  --out ../runs/data/noble/096b3d820b66a94f78e46ac3a2dd5c5660bfe6e2/noble_smoke/episodes.jsonl
# with the simulator in one Stage C set (evaluate reports noble/<task>/<tier> per category)
uv run --frozen --extra cpu python -m rwkv_clm_adapter.train.cli mix --inputs ../runs/stage_c/smoke_v5/episodes.jsonl \
  ../runs/data/noble/096b3d820b66a94f78e46ac3a2dd5c5660bfe6e2/noble_smoke/episodes.jsonl \
  --out ../runs/stage_c/noble_smoke/episodes.jsonl
```

**CPU path proof** (path proof only, not a model result: deterministic-test memory and
deterministic-test action space, run on linux-host-b):
- **Pipeline.** `gen_cpu_smoke.json` plus `noble_cpu_smoke.json` (word-counter budget of 512,
  window 4,096, recall distance 512 words) → `mix` → `prepare` → `train` → `evaluate`. The train
  step ran three times from one prepared set: all sources, `--train-sources sim` and
  `--train-sources noble`.
- **Data.** 541 decisions (sim 141, noble 400), leakage clean.
- **Output.** `runs/stage_c/noble_cpu_smoke/eval_test.json` reports `"synthetic": false`,
  `decisions_by_source` {noble 400, sim 141}, 98 test decisions, and per-category
  `noble/<task>/<tier>` rows next to the simulator categories.
- **Wall time.** About 80 s once the simulator episodes exist; the deterministic memory ingests
  the long noble streams in `prepare`.

## Commands (linux-host-a; long runs as detached jobs)

```sh
# generate + prepare + train (hybrid, hybrid+facts) + bench + evaluate + LoRA smoke
scripts/remote.sh job start stage-c-smoke -- bash -c 'devenv shell -- bash -c "cd python && \
  uv run --extra rocm python -m rwkv_clm_adapter.train.cli generate --config configs/gen_smoke_runtime.json \
    --out ../runs/stage_c/smoke/episodes.jsonl && cd .. && \
  DATA=runs/stage_c/smoke/episodes.jsonl OUT=runs/stage_c/smoke CONFIG=python/configs/train_smoke.json \
    BENCH_N=100 bash python/scripts/stage_c_pipeline.sh"'
scripts/remote.sh job status stage-c-smoke; scripts/remote.sh job log stage-c-smoke -n 50
scripts/remote.sh fetch runs/stage_c/smoke/eval_test.json runs/stage_c/smoke/
scripts/remote.sh fetch runs/stage_c/smoke/bench.json runs/stage_c/smoke/

# run the Rust runtime demo against the real adapter (reference, then the trained hybrid)
scripts/remote.sh job start stage-c-demos -- bash -c 'devenv shell -- bash -c "\
  BACKEND=reference OUT=runs/stage_c/demo_reference TIMEOUT_MS=600000 bash python/scripts/run_runtime_demo.sh; \
  BACKEND=hybrid PROJECTION=runs/stage_c/smoke/train/hybrid/best OUT=runs/stage_c/demo_hybrid \
    TIMEOUT_MS=600000 bash python/scripts/run_runtime_demo.sh"'
scripts/remote.sh fetch runs/stage_c/demo_reference/ runs/stage_c/demo_reference/
scripts/remote.sh fetch runs/stage_c/demo_hybrid/ runs/stage_c/demo_hybrid/
```

Smoke wall time on linux-host-a with cold caches:
- `generate`: about 1 s.
- `prepare`: about 45 min. Teacher Qwen3 states for 2 templates take about 30 min, and the
  RWKV features take about 14 min.
- `train`: about 8 s per variant.
- `bench`: about 3 min.
- `evaluate`: under 1 min.
- `lora-smoke`: about 6 min.

The run writes these files under `runs/stage_c/smoke/`:
- `episodes.jsonl` and its manifest;
- `prepared/<variant>/`;
- `train/<variant>/{best,latest,log.jsonl}`;
- `bench.json`;
- `eval_test.json`;
- `lora_smoke/`.

`eval_test.json` reports these metrics per method and per category:
- `acc`: exact gold match.
- `opt_rate`: the choice reaches the best valid return.
- `success_rate`: the chosen counterfactual branch succeeds.
- `invalid_rate`, `regret`, `ece_top_is_gold` and `mean_max_prob`.

The baselines are `first`, `majority_kind`, `uniform_random` and `rules_table` (the
runtime's deterministic rules). Results are in MODEL_NOTES.md §8.

Do not run large `cargo build`s on linux-host-a while `prepare` is running. Qwen3-8B plus RWKV
plus the build exceeded host RAM once, and the job was killed without a traceback.
Re-running the same command resumes from the caches.

- The larger config is `configs/gen_large.json` (6000 episodes). It uses the same pipeline
  with `CONFIG=python/configs/train_large.json` and `OUT=runs/stage_c/large`.
- Training resumes from `<out>/train/<variant>/latest` automatically, so re-running the
  same command continues a run.
- `prepare` skips work that is already cached (features, teacher states, action vectors).
- Data lives under `runs/` because `scripts/remote.sh sync` deletes remote files that do
  not exist locally, and `runs/` is excluded from sync.

# Stage D: cooperative fine-tuning of the communication heads

Everything here is simulator/synthetic. Scores are `candidate_relative_softmax` (raw head
scores plus a softmax over each head's own candidates), not calibrated probabilities. The
interfaces are defined in code:
- **Simulator stepping API:** `python/src/rwkv_clm_adapter/sim/world.py`:
  - `World(scenario, policy="external", comm=..., payload=..., interventions=...)`;
  - `run_until_pending`, `resolve`, `rules_comm`, `outcome`, `privileged`, `comm_supervision`;
  - the `sim/__init__.py` docstring, `sim/scenarios.py` `sample_episode`, and `sim/texts.py`
    `enumerate_texts`.
- **Communication-head API:** `python/src/rwkv_clm_adapter/comm_policy.py`:
  `save_comm_policy` / `load_comm_policy` and `CommPolicy.texts` / `score` / `revision`. The
  adapter loads it (`service.py` `op_load_comm_policy`, `op_score_communication`).
- **Checkpoint layout:** "Checkpoints (adapter contract)" below.

Training code: `python/src/rwkv_clm_adapter/train/stage_d/`.

## Design

**Actor inputs** are exactly two things, and nothing privileged:
- `f`: the hybrid RWKV read feature of the decision snapshot (4096-d `feat_v1`), the same
  `hybrid_read_text(variant, packet)` read as `score_hybrid`;
- CLM action-space vectors (512-d; frozen Qwen3-8B last-token embedding + CLM-v0.1-8B action
  head, through `ActionCache.encode_texts`) of texts rendered from the `CommRequest`:
  - about: fact, topic, query;
  - self descriptor: `agent.holdings` and `task.origin` from the packet;
  - the fixed descriptions of the offered message types;
  - one descriptor per recipient: role, responsibilities, holdings, availability, and load
    in buckets 0 / 1 / 2 / 3 / 4–6 / 7+;
  - one per payload item: the fact and its exact text.

The renderers are deterministic and contain no label words. Their revision (template id plus
a hash of a probe rendering) is part of the checkpoint. CLM heads never see RWKV features.

**Model** (`comm_policy.ActorModel`, one weights copy):

- trunk + action head = the Stage C projection MLP (`clm.heads.make_head`, initialised from
  the Stage C checkpoint): `h` = input of its output layer, `z = normalize(out(h))`, hybrid
  action scores `min(exp(logit_scale), 100)·cos(z, A_i)`;
- context `c = GELU(LN(W_h h + W_a v_about + W_s v_self))`;
- send gate: 2 logits `W_g c`;
- message type: `<Q_t c, K_t v_type>/√d` over the offered types;
- recipient: bilinear `<Q_r c, K_r v_peer>/√d + w_r·v_peer`;
- payload pointer: `<Q_p c, K_p v_item>/√d + w_p·v_item + b_p`, raw ≥ 0 attaches.

The runtime applies its fixed rules to the raw scores unchanged (decision.rs `learned_comm`):
- send iff gate[0] ≥ gate[1];
- type = argmax, ties to the lower index;
- recipients within 0.25 raw of the best, at most max(max_sources, 1);
- payload items with raw ≥ 0.

**Stochastic policy for RL.** All parameters are shared across agents.
- Actions: softmax of the hybrid scores.
- Comm, factorised:
  - gate ~ softmax;
  - if send: type ~ softmax, primary recipient ~ softmax;
  - hedged recipients: the others within 0.25 of the primary's score, the runtime's rule
    anchored at the sample;
  - each payload item ~ Bernoulli(σ(raw)).
- The joint log-prob is `log p_gate + send·(log p_type + log p_primary + Σ log p_item)`.
- The simulator receives surrogate raw scores whose runtime rules reproduce the sample exactly
  (tested).
- Evaluation and the adapter use argmax, i.e. the heads' raw scores as served.

## Pipeline and GPU footprint

Each step is a separate process that exits when done, and each resumes exactly:

| step | loads | output |
|---|---|---|
| `stage-d-pool` | nothing (CPU) | `pool/pool.jsonl` + `pool.manifest.json` (seeded train / val / test episodes from `sim.scenarios.sample_episode`, held-out `random_episode` family in test, `single_agent` transforms, generator version) and `pool/texts.json` (every text the policy can need) |
| `stage-d-embed` | Qwen3-8B + CLM head | the texts in `runs/cache/actions.sqlite` (raw-text namespace), `pool/embed.json` |
| `stage-d-warm` | RWKV only | `<out>/warm/data/chunk_*.pt`, `<out>/warm/policy/{best,latest}` |
| `stage-d-rl` | RWKV only | `<out>/rl/policy/{best,latest}` |
| `stage-d-eval` | RWKV only | `<out>/eval.json` (+ `eval.json.parts/` per condition) |

- **Qwen3 stays out of training.** warm / rl / eval wrap the embed step's action-space
  revision in `CachedActionSpace`, which has no encoder. A text missing from the cache is a
  hard `CacheMiss` error that names the text; there is no fallback.
- **Text enumeration.** `pool_texts` renders texts from the scenarios with the policy's own
  renderers:
  - candidate texts of `prose_v1`, which depend only on kind + fact + topic;
  - about texts per fact spec, including `update_task` facts;
  - self texts: holdings × every origin;
  - peer texts: role / responsibilities / holdings × availability × load bucket;
  - payload items: every exact evidence text `sim.texts.enumerate_evidence` lists.
  The rollout tests read vectors through the cached-only space, so any gap fails them.
- **OOM.** An out-of-memory error exits with code 75. `stage_d_pipeline.sh` retries that step
  (and exit 137, the host OOM killer) at most `RETRIES`=5 times, `BACKOFF`=60 s apart; the step
  resumes from its checkpoints.
- **VRAM.** Each GPU step records its allocator peak (`gpu_peak.json`, maximum over runs). On
  the next start it allocates and frees exactly that block, so the caching allocator already
  holds what the step needs (`--no-reserve-vram` disables this). Nothing is reserved without
  a measurement.
- **Resume.**
  - embed: only missing texts, in a fixed order (token length, text) and fixed chunks, each
    committed atomically. A pool whose `embed.json` matches is skipped without loading Qwen3.
  - warm collection: fixed episode chunks with a data fingerprint.
  - warm training: model, optimiser, scheduler, data order and cursor, replay order, torch RNG
    and step.
  - rl: model, both optimisers, critic, replay order, iteration and rollout-seed cursor.
    Sampling and minibatch seeds are derived from (seed, iteration).
  - eval: finished conditions are reused when their fingerprint matches.

## Losses and rewards

**Warm start** (`warm.py`):
- data: train-pool episodes, each comm pending recorded with its decision's feature;
  - rules-policy episodes: actions by rules.py, comm by `World.rules_comm`;
  - Stage C projection argmax episodes, also with rules comm;
  - val-pool episodes (rules policy) for validation.
- loss = `λ_ground·L(grounded) + λ_bc·L(BC) + λ_replay·CE_StageC`, where
  `L = gate CE + type soft-CE + recipient soft-CE + payload BCE`.
- grounded targets (`World.comm_supervision`): send iff useful; recipients that truly hold the
  fact or are responsible and can relay it; valid types; payload items whose fact fills a query
  placeholder.
- BC targets: the rules policy's comm choice, weighted 1 only in rules episodes whose roots all
  succeeded.
- replay: CE on the Stage C prepared decision examples (features, action vectors, soft
  targets), through the same trunk and action head.
- validation: grounded gate / type / recipient / payload accuracy, agreement with the rules
  choice, and Stage C val accuracy. `best` maximises the mean of the comm accuracies and the
  replay accuracy.

**Outcome RL** (`rl.py`):
- reward per episode = `mean root success − c_msg·messages − c_byte·bytes − c_compute·decisions
  − c_delay·time_ms` (config `reward`); every sampled step (decision or comm) of the episode
  gets it (terminal reward, γ = 1).
- PPO-clip over shuffled minibatches, with an entropy bonus (joint factorised entropy for comm),
  grad-norm clipping and Stage C replay (`λ_replay`) in every minibatch. `clip: null,
  ppo_epochs: 1, minibatches: 1` is REINFORCE with a baseline.
- rollouts: train-pool episodes, cycled with a cursor; pass n uses World seed
  `pass_seed(seed, n)`. They cover team sizes 2–4, varied roles, sampled drop / delay /
  shuffle / peer-down interventions, request-timeout variation and comm-useless (`no_comm`)
  episodes.
- `best` = the highest val-pool reward of the argmax policy; iteration 0 (the warm start) is
  a candidate.

**Critic isolation.**
- The baseline is either a centralised critic `V(hash(World.privileged()) ⊕ kind)`, trained
  with MSE on its own optimiser, or the iteration's mean reward.
- The critic inputs are computed only for jobs that request them. They are stored in
  `Step.priv` and used only by the critic and the advantage.
- `test_critic_inputs_never_reach_the_actor` perturbs `privileged()`, `comm_supervision()` and
  `outcome()` and requires every actor output and choice to stay bit-identical. It fails if a
  privileged value leaks into a feature (checked by mutation).

## Checkpoints (adapter contract)

`<out>/policy/{best,latest}/`:
- `projection.{json,safetensors}`: a regular `load_projection` checkpoint of the fine-tuned
  trunk + action head, so `score_hybrid` uses it;
- `comm.safetensors`: the comm heads;
- `comm.json`: format `rwkv-clm-comm-policy/1`, the memory and action-space revisions,
  `read_variant`, `candidate_template`, the text-template revision, the paired
  `projection_sha256`, `comm_sha256`, the training record and the data manifests;
- `trainer_state.pt` (resume only).

`load_comm_policy` refuses a missing or untrained checkpoint (`NO_TRAINED_COMM_POLICY`). It
refuses any revision difference with `REVISION_MISMATCH`: memory, action space, variant,
candidate template, text templates, a projection other than the paired one, tampered weights,
or another format version. So an artifact trained on the 0.1B CPU fallback never pairs with
the 1.5B model.

## In-sim evaluation

The test-pool episodes are held-out seeds plus the held-out runtime `random_episode` family.
Every condition runs the same episodes with argmax actions:
- `learned:trained` (RL best), `learned:warm` (warm-start only), `learned:random_init` (Stage C
  projection + random comm heads);
- `rules_comm` (trained actions, `comm="rules"`), `no_comm` (`comm="disabled"`), `no_payload` /
  `all_payload`;
- `single_agent`: `single_agent(scenario)` with `budget` = the `budget_used` of the trained
  run of the same episode;
- `intervention:{remove,delay,shuffle}`: `drop:delegate,evidence_request:1.0`,
  `delay:…:2000`, `shuffle:…:500`.

For each intervention, the report gives:
- the listener KL: for every agent that received a learned message in the unintervened run,
  KL(unintervened ‖ intervened) of its mean action-kind distribution (ε-smoothed);
- the paired reward change with its standard error;
- `listener_behaviour_changed` (KL > 0.01) and `reward_changed` (|Δ| > 2·SE).

Per condition, the report gives success, reward, messages (and request messages), bytes,
decisions, time, compute, comm pendings, send rate, and per-category numbers. On comm-useless
episodes it also gives request messages per episode, the fraction of episodes with any request
message, and the send rate. The JSON carries explicit labels: `synthetic`, `score_kind`,
`backend`, and the memory / action-space revisions.

## Commands

```sh
# GPU (linux-host-a): pool -> embed -> warm -> rl -> eval, OOM-retried; resumes when re-run
scripts/remote.sh job start stage-d-smoke -- bash -c 'devenv shell -- bash -c "\
  STAGE_C=runs/stage_c/smoke_v5 OUT=runs/stage_d/smoke CONFIG=python/configs/stage_d_smoke.json \
  bash python/scripts/stage_d_pipeline.sh"'
scripts/remote.sh job status stage-d-smoke; scripts/remote.sh job log stage-d-smoke -n 50
scripts/remote.sh fetch runs/stage_d/smoke/eval.json runs/stage_d/smoke/

# single steps (inside python/, `uv run --extra rocm python -m rwkv_clm_adapter.train.cli ...`)
stage-d-pool  --config configs/stage_d_smoke.json --out ../runs/stage_d/smoke/pool
stage-d-embed --pool ../runs/stage_d/smoke/pool --device cuda --memory fla --reference clm \
  --encoder-path ../models/hf/Qwen/Qwen3-8B --head-path ../models/hf/Contrastive-LM/CLM-v0.1-8B/CLM_v0.1-8B.pt \
  --cache-dir ../runs/cache
stage-d-warm  --config configs/stage_d_smoke.json --pool ../runs/stage_d/smoke/pool \
  --prepared ../runs/stage_c/smoke_v5/prepared/hybrid --projection ../runs/stage_c/smoke_v5/train/hybrid/best \
  --out ../runs/stage_d/smoke/warm --device cuda --memory fla --rwkv-path ../models/hf/fla-hub/RWKV7-G1j-1.5B-20260831 \
  --cache-dir ../runs/cache
stage-d-rl    --config configs/stage_d_smoke.json --pool ../runs/stage_d/smoke/pool \
  --prepared ../runs/stage_c/smoke_v5/prepared/hybrid --init ../runs/stage_d/smoke/warm/policy/best \
  --out ../runs/stage_d/smoke/rl --device cuda --memory fla --rwkv-path ../models/hf/fla-hub/RWKV7-G1j-1.5B-20260831 \
  --cache-dir ../runs/cache
stage-d-eval  --config configs/stage_d_smoke.json --pool ../runs/stage_d/smoke/pool \
  --policy trained=../runs/stage_d/smoke/rl/policy/best --policy warm=../runs/stage_d/smoke/warm/policy/best \
  --projection ../runs/stage_c/smoke_v5/train/hybrid/best --out ../runs/stage_d/smoke/eval.json \
  --device cuda --memory fla --rwkv-path ../models/hf/fla-hub/RWKV7-G1j-1.5B-20260831 --cache-dir ../runs/cache

# serve the result (inside python/): the adapter loads the Stage D dir instead of --projection
uv run --extra rocm python -m rwkv_clm_adapter.server --socket ../runs/stage_d/adapter.sock --device cuda \
  --memory fla --rwkv-path ../models/hf/fla-hub/RWKV7-G1j-1.5B-20260831 --rwkv-id fla-hub/RWKV7-G1j-1.5B-20260831 \
  --rwkv-revision 1045beb21e5be5cad784a9f47531850586e74015 --rwkv-dtype bf16 \
  --reference clm --encoder-path ../models/hf/Qwen/Qwen3-8B --encoder-revision b968826d9c46dd6066d109eabc6255188de91218 \
  --head-path ../models/hf/Contrastive-LM/CLM-v0.1-8B/CLM_v0.1-8B.pt --head-revision e939398d4556fcd9400c76fa8c5a513202f42b0a \
  --packet-template prose_v3 --candidate-template prose_v1 --hybrid-variant hybrid \
  --cache-db ../runs/cache/actions.sqlite --reserve-vram-gb 20 --comm-policy ../runs/stage_d/smoke/rl/policy/best

# through the Rust runtime: `swarm eval` on 4 suite-v2 scenarios x 5 conditions
# (CONDITIONS defaults to multi-comm multi-no-comm single-agent multi-no-payload
# drop:finding,evidence_response:0.5). The adapter starts with --reserve-vram-gb 20 (RESERVE_VRAM_GB) and
# retries its model load on OOM. Results go to $OUT/{eval.jsonl,summary.md,summary.json}.
# Run these ONE AT A TIME (docs/ENVIRONMENT.md, known blockers 6-7): each holds a full adapter.
S="configs/eval/suite-v2/random-2026006078-n2.json configs/eval/suite-v2/random-2026006082-n2-dependent.json \
   configs/eval/suite-v2/random-2026006084-n3.json configs/eval/suite-v2/random-2026006087-n3-dependent.json"
P=runs/stage_d/smoke/rl/policy/best
scripts/remote.sh job start rt-hybrid-learned -- bash -c "devenv shell -- bash -c \"BACKEND=hybrid COMM=learned \
  POLICY=$P OUT=runs/stage_d/rt_hybrid_learned TIMEOUT_MS=180000 SUITE='$S' bash python/scripts/run_runtime_eval.sh\""
scripts/remote.sh job start rt-hybrid-rules -- bash -c "devenv shell -- bash -c \"BACKEND=hybrid COMM=deterministic \
  POLICY=$P OUT=runs/stage_d/rt_hybrid_rules TIMEOUT_MS=180000 SUITE='$S' bash python/scripts/run_runtime_eval.sh\""
scripts/remote.sh job start rt-reference -- bash -c "devenv shell -- bash -c \"BACKEND=reference COMM=deterministic \
  OUT=runs/stage_d/rt_reference TIMEOUT_MS=180000 SUITE='$S' bash python/scripts/run_runtime_eval.sh\""
# runtime demo with the Stage D checkpoint (COMM=deterministic|learned)
BACKEND=hybrid POLICY=$P COMM=deterministic OUT=runs/liveness/demo_hybrid bash python/scripts/run_runtime_demo.sh

# CPU fallback, clearly labelled (0.1B RWKV-7 via rwkv-pip + deterministic-test action space,
# after a tiny Stage C for that memory revision); GPUs hidden from torch
CPU_SMOKE=1 OUT=runs/stage_d/cpu_smoke bash python/scripts/stage_d_pipeline.sh
```

Tests (CPU, deterministic-test memory / action space as fakes; `tests/test_stage_d.py`):
- checkpoint round trip and every refusal;
- text templates: no label words, load buckets;
- cached-only vectors: misses name the text;
- the supervised loss decreases on a toy batch;
- `Service.handle('score_communication')` on a loaded policy;
- online features: deltas only, reads on copies;
- exact resume of warm and RL;
- the rollout engine on the simulator: behaviour log-probs equal the PPO re-evaluation, and
  surrogate raw scores reproduce the sampled choice;
- critic isolation.

## Configs, wall time and verification

**Prerequisite.** The trunk init and replay data for a new run must come from a Stage C
run generated with the current simulator (`rwkv-clm-sim/15`), with a fresh pool/output
directory. `runs/stage_c/smoke_v5` is historical `/5` evidence, not a current-version
replacement. The pre-liveness
projection loops on `defer` in the live simulator: its argmax success was 0–17% on the
verification episodes. A pool refuses to load under another simulator version.

**GPU verification** (linux-host-a, `python/configs/stage_d_verify.json`, 16 train / 4 val / 6 test
episodes, final code, GPU otherwise idle, 2026-09-26). The whole pipeline took 2 min 20 s:
pool, embed, warm start, one PPO iteration and every eval condition, with real fla RWKV-7
1.5B features and CLM vectors.

| measurement | value |
|---|---|
| embed | 1303 texts in 38 s (34 texts/s, 950 tok/s), plus ~10 s Qwen3 load |
| RL rollouts, 16 worlds, every pending featurised | 23 pendings/s, 0.8 episodes/s (~29 pendings per episode) |
| RL rollout time split | RWKV ingest 48%, RWKV read 50% (~1.9k tok/s); simulator, actor, vectors and critic inputs under 2% together |
| warm-start collection | 36–40 pendings/s (rules episodes are featurised only at comm pendings) |
| PPO update (462 steps, 2 epochs × 2 minibatches, with critic) | 0.5 s |
| peak VRAM (reserved) | warm 4.1 GiB, rl 6.2 GiB, eval 4.0 GiB; embed step: Qwen3 + head |

Throughput is bound by RWKV tokens (fla varlen on gfx1151 at ~1–2k tok/s), not by batch
size: 16 to 64 streams per call gave similar tokens/s. Features match the Stage C prepared
features (cosine ≥ 0.99986 on 48 test decisions). Raw-text candidate vectors match the Stage C
candidate-namespace vectors (cosine ≥ 0.99984 over 228).

**Smoke** (`stage_d_smoke.json`):
- pool: 256 train, 32 val, 64 test, plus 16 held-out `random_episode`s; 7.8k texts.
- warm: 256 rules + 128 projection episodes, 300 steps.
- rl: 16 iterations × 32 episodes, validated every 4 iterations on 32 episodes.
- eval: 80 episodes × 11 conditions.
- Estimated at the measured rates: embed ≈ 5 min, warm ≈ 5 min, rl ≈ 14 min, eval ≈ 15 min,
  plus model loads, so ≈ 45 min. Allow up to 1 h with the llama.cpp service's VRAM cycles and
  OOM retries.
- Measured (linux-host-a, job `stage-d-smoke`, 2026-09-26 18:52:59–19:25:30 EDT, no OOM retry
  needed): 32.5 min in total.
  - pool 2 s (368 episodes, 7,832 texts);
  - embed 3 min 14 s;
  - warm 2 min 41 s;
  - rl 13 min 11 s;
  - eval 13 min 23 s.
  - Peak reserved VRAM: warm 12.6 GiB, rl 12.5 GiB, eval 15.0 GiB. From 19:14 the eval step shared the GPU with
    the runtime-eval adapter. The llama.cpp service cycled throughout.
  - Results: docs/RESULTS.md, "Stage D cooperative".

**Large** (`stage_d_large.json`):
- pool: 2048 / 128 / 256 plus 64 held-out; 24.5k texts.
- warm: 2048 + 1024 episodes, 4000 steps.
- rl: 120 iterations × 64 episodes.
- eval: 320 episodes × 11 conditions.
- Estimated: embed ≈ 13 min, warm ≈ 35 min, rl ≈ 3.3 h, eval ≈ 1 h, so ≈ 5–6 h. Every step
  resumes, so it can run in pieces.

The CPU fallback (`stage_d_cpu_smoke.json`, `gen_cpu_smoke.json`, `train_cpu_smoke.json`) is
tiny and only proves the path. Its artifacts carry the 0.1B memory revision and the
deterministic-test action space, and the adapter labels them `deterministic-test`.
Measured on linux-host-a's CPU with GPUs hidden: 5 min 41 s end to end. That covers the tiny
Stage C (0.1B rwkv-pip features for 141 decisions in 43 s), then pool, embed, warm, 2 PPO
iterations and all 11 eval conditions on 6 episodes. The resulting `comm.json` records
`rwkv-pip==0.8.32`, `rwkv7-g1d-0.1b` (weights sha256 `e10d7b19…`) and a
`deterministic-test` action space.

# DAgger: on-policy data aggregation for the action policy

Everything here is simulator/synthetic. Design note: MODEL_NOTES.md §9. Code:
`python/src/rwkv_clm_adapter/train/dagger/` (package docstrings are authoritative).

**Why.** Stage C decision points come from trajectories the rules policy drives
(`sim/generate.py`: `World(policy="rules")` plus 3% random exploration), labelled with the
rules continuing after each candidate. The projection never sees the states its own mistakes
lead to. On sim/5 it reaches acc 0.691 / opt 0.729 per decision, but in closed loop (Stage D
in-sim eval, same action head) multi-agent success is 0.319–0.363. DAgger labels the states
the learner visits and retrains on the union. The closed-loop eval below tests whether that
closes the gap; it is not assumed.

## Pipeline

| step | loads | output |
|---|---|---|
| `stage-d-pool` / `stage-d-embed` (only if the pool is missing) | Qwen3 + CLM head (embed) | the Stage D pool and its cached texts |
| `dagger-eval --max-round 0` | RWKV only | `<out>/eval_round0.json`: rules and round 0 (the Stage C projection) |
| `dagger-rounds` | RWKV only | `<out>/round_NN/{data/chunk_*.pt, episodes.jsonl(+manifest), prepared/, aggregate/, leakage.json, train/, round.json}` |
| `dagger-eval` | RWKV only | `<out>/eval.json`: rules, round 0 and every round; parts in `<out>/eval.parts/` |

Round r ≥ 1 (round 0 is the Stage C data and projection):

1. **Rollouts.** `collect.episodes_per_round` **train-pool** episodes run in the Stage D
   rollout engine (`train/stage_d/rollout.py`, lockstep worlds, online RWKV features: delta
   ingest, reads on copied states). Round r takes pool entries (r−1)·E … r·E−1 cyclically.
   Pass n over an entry uses World seed `pass_seed(entry seed, n)`, as Stage D RL does.
2. **Policy.** The mixture of DAgger: at each decision the rules choice with probability
   β_r = `beta_p`^r, else the argmax of round r−1's projection (`Controller("mix", beta)`).
   Its coin comes from a per-episode RNG seeded by (sample seed, job key). With the default
   `beta_p` = 0.5, β = 0.5, 0.25, 0.125, … (Ross et al. 2011 use β₁ = 1 and decay; our β₁ = 1
   round is the Stage C data). `beta_p: 0` gives pure learner rollouts. Communication follows
   the rules (World `comm="rules"`) by default; `collect.comm: "learned"` uses a Stage D
   checkpoint's comm heads (argmax) instead and needs `--comm-policy`.
3. **Points.** At every decision pending (at most `branch_cap` per episode),
   `World.branch_point()` pickles the world exactly as a rules world holds it at commit time.
   Stage C's own selection (`sim.generate._select`, wait/defer-only decisions down-weighted)
   picks `max_points_per_episode` of them.
4. **Labels.** Stage C's counterfactual `label_point`. Each candidate is forced on the
   snapshot, then the **rules policy continues** (the expert, as for the Stage C data). The
   result is success, cost, return, gold and a soft target, with the same τ, cost weights and
   horizon as the Stage C generator; a mismatch is refused.
   - Hard negatives (`hard_negative_prob`) come from the episode's own facts only, so every
     candidate text is among the pool texts `stage-d-embed` cached. Stage C's sibling-fact
     near misses are not enumerated there.
   - `collect.continuation: "learner"` (off by default) lets the round's policy (argmax)
     play each branch through the rollout engine instead. The branches are featurised from
     full snapshots, which is slower. That label is the policy's own value, not the expert's
     (MODEL_NOTES.md §9).
5. **Aggregation.** Stage C prepared data + rounds 1..r. Every DAgger row is split `train`,
   from train-pool episodes only. The trainer's validation set stays the Stage C val split.
   `leakage.json` extends the Stage C report to every round:
   - zero cross-split overlap of episode ids, task ids and (stream, question) pairs, and no
     label words;
   - every DAgger episode comes from a train-pool entry, and training and held-out uids are
     disjoint.
   A dirty report aborts the round. DAgger rows have no teacher outputs (Qwen3 is never
   loaded), so DAgger configs refuse `lambda_kl` / `lambda_align` > 0; the Stage C smoke and
   large configs use 0 too.
6. **Retraining.** The Stage C `Trainer` on the aggregate, warm-started from round r−1's
   projection (weights and logit scale; fresh optimiser, schedule and data order).
   - Exact resume from `round_NN/train/latest`.
   - Every checkpoint's `training.dagger` records the round, β, the continuation, the init
     projection sha256 and the component manifests.
   - The round's policy is the final step (`select: "final"`, default) or the best Stage C
     val accuracy (`select: "best"`). Stage C val holds rules-visited states, which is the
     distribution DAgger moves away from.
7. `round.json` marks the round done (fingerprint of config, policy, pool and revisions). A
   rerun skips done rounds and reuses collected chunks whose fingerprint matches.

## Closed-loop evaluation

Rows: `rules` (rules.py actions; context, not a model), `round_0` (the Stage C projection)
and `round_1..R`. All rows run the same held-out test-pool episodes with the same World
seeds and interventions, and every model row acts by argmax. Conditions:
- `multi`: the pool scenario with its team, knobs and interventions, with rules
  communication;
- `single_agent`: `single_agent(scenario)` with communication disabled, no interventions and
  **no budget**. Stage D's single-agent row used a matched budget, so the two are not the
  same condition;
- `multi_learned_comm` (with `eval.learned_comm` and `--comm-policy`): the Stage D comm heads
  on each row's projection. The heads were trained on the Stage D trunk, so on a
  DAgger-retrained trunk they run off-distribution.

Closed-loop metrics:
- success (mean root success) and all-roots success;
- committed decisions and backend calls per episode;
- time (ms), messages;
- invalid choices per decision and per episode;
- stale decisions and liveness re-decisions per episode;
- timeouts and event-cap cuts;
- per category.

Per-decision metrics (acc / opt / succ / inv / regret, `train/evaluate.py`):
- `stage_c_test`: the Stage C test split;
- `heldout`: labelled points on the rules trajectories of the test episodes (runtime
  candidates, rules continuation), the same points for every row;
- `own`: labelled points on the row's own `multi` trajectory.

The report carries the labels `synthetic`, backend, memory and action-space revisions, and the
config note. Its leakage report also covers the held-out points, which must come from
test-pool entries.

## Commands

```sh
# GPU: round-0 eval -> rounds 1..3 -> eval, OOM-retried, under the host-memory guard; resumes when re-run.
# Needs runs/stage_c/smoke_v5 (Stage C v5); builds + embeds runs/stage_d/smoke/pool if it is missing.
# dagger_smoke.json has eval.learned_comm off (rules communication only, no Stage D RL needed). With it on,
# add COMM_POLICY=runs/stage_d/smoke/rl/policy/best for the multi_learned_comm condition.
# On bonsai: REMOTE_HOST=bonsai (see "GPU host memory" below for the whole hypothesis-test path).
scripts/remote.sh job start dagger-smoke -- bash -c 'devenv shell -- bash -c "\
  STAGE_C=runs/stage_c/smoke_v5 POOL=runs/stage_d/smoke/pool OUT=runs/dagger/smoke \
  CONFIG=python/configs/dagger_smoke.json bash python/scripts/dagger_pipeline.sh"'
scripts/remote.sh job status dagger-smoke; scripts/remote.sh job log dagger-smoke -n 50
scripts/remote.sh fetch runs/dagger/smoke/eval_round0.json runs/dagger/smoke/
scripts/remote.sh fetch runs/dagger/smoke/eval.json runs/dagger/smoke/

# the same steps one by one (inside python/)
uv run --extra rocm python -m rwkv_clm_adapter.train.cli dagger-eval --config configs/dagger_smoke.json \
  --pool ../runs/stage_d/smoke/pool --prepared ../runs/stage_c/smoke_v5/prepared/hybrid \
  --projection ../runs/stage_c/smoke_v5/train/hybrid/best --out ../runs/dagger/smoke \
  --max-round 0 --report eval_round0.json \
  --device cuda --memory fla --rwkv-path ../models/hf/fla-hub/RWKV7-G1j-1.5B-20260831 --cache-dir ../runs/cache
uv run --extra rocm python -m rwkv_clm_adapter.train.cli dagger-rounds --config configs/dagger_smoke.json \
  --pool ../runs/stage_d/smoke/pool --prepared ../runs/stage_c/smoke_v5/prepared/hybrid \
  --projection ../runs/stage_c/smoke_v5/train/hybrid/best --out ../runs/dagger/smoke \
  --device cuda --memory fla --rwkv-path ../models/hf/fla-hub/RWKV7-G1j-1.5B-20260831 --cache-dir ../runs/cache
uv run --extra rocm python -m rwkv_clm_adapter.train.cli dagger-eval --config configs/dagger_smoke.json \
  --pool ../runs/stage_d/smoke/pool --prepared ../runs/stage_c/smoke_v5/prepared/hybrid \
  --projection ../runs/stage_c/smoke_v5/train/hybrid/best --out ../runs/dagger/smoke \
  --device cuda --memory fla --rwkv-path ../models/hf/fla-hub/RWKV7-G1j-1.5B-20260831 --cache-dir ../runs/cache

# large (needs a Stage C large run and the Stage D large pool; the pipeline builds + embeds the pool from
# POOL_CONFIG if it is missing, which loads Qwen3 once)
scripts/remote.sh job start dagger-large -- bash -c 'devenv shell -- bash -c "\
  STAGE_C=runs/stage_c/large POOL=runs/stage_d/large/pool POOL_CONFIG=python/configs/stage_d_large.json \
  OUT=runs/dagger/large CONFIG=python/configs/dagger_large.json COMM_POLICY=runs/stage_d/large/rl/policy/best \
  bash python/scripts/dagger_pipeline.sh"'

# CPU fallback, clearly labelled (0.1B RWKV-7 via rwkv-pip + deterministic-test action space): a tiny Stage C
# and the stage_d_cpu_smoke.json pool are built under $OUT first; path proof only
TMPDIR=$HOME/.cache/rwkv-clm-tmp CPU_SMOKE=1 UV_EXTRA=cpu OUT=runs/dagger/cpu_smoke \
  nice -n 10 bash python/scripts/dagger_pipeline.sh
```

Configs:
- `dagger_cpu_smoke.json`: 2 rounds × 4 episodes, 40 training steps per round, eval on 4 test
  episodes. The 0.1B memory revision and the `deterministic-test` action space are recorded
  in every projection, so `load_projection` / the adapter refuse to pair these artifacts with
  the 1.5B model.
- `dagger_smoke.json`: Stage D smoke pool (256 train, 80 test), 3 rounds × 128 episodes, 8
  points each, 600 steps per round at lr 5e-4, eval on all 80 test episodes. The width and
  depth match `train_smoke.json`. Rules communication only (`eval.learned_comm` off).
  - Estimate at linux-host-a's Stage D rates (23 pendings/s, ~29 pendings per episode): rollouts
    ≈ 3 min per round, labelling ≈ 5 CPU-s per round (sim/5 generation labels 6,096 points in
    28 CPU-s), training < 1 min; eval ≈ 11 min; total ≈ 25–35 min on linux-host-a [INFERENCE].
    bonsai: see "GPU host memory".
- `dagger_large.json`: Stage D large pool, 5 rounds × 512 episodes, 4000 steps per round,
  eval on all 320 test episodes; ≈ 3–4 h [INFERENCE].

Tests (CPU, deterministic-test memory / action space as fakes; `tests/test_dagger.py`):
- learner-visited states match the rules trajectory up to the learner's first disagreement,
  then leave it;
- labels at learner-visited states equal counterfactual branches from the same state reached
  by a native rules World whose hook replays the learner's choices;
- the learner-continuation path with rules.py as the learner reproduces the rules labels;
- parallel labelling equals sequential labelling;
- leakage stays clean across rounds and catches a test-pool episode labelled into a round;
- a round interrupted mid-training resumes to the same projection, reusing its collected
  chunks;
- the closed-loop eval is deterministic, and the round-0 report's rows are reused.

# GPU host memory (APU: bonsai) and the DAgger hypothesis test

linux-host-a is offline; the next GPU host is **bonsai**. Facts, probed read-only on 2026-09-27
(GPU numbers from the setup probe):
- GPD Pocket 4, Ryzen AI 9 HX 370 (24 threads), Radeon 890M gfx1150 (16 CU); bf16 matmul
  7.8 TFLOP/s, about 24% of linux-host-a. torch 2.14.0+rocm7.2; fla/Triton RWKV-7 kernels work (first
  call per shape JIT-compiles in 10–36 s).
- 46 GiB RAM, zram swap 40.6 GiB, kernel 6.18.37, systemd 260 user manager with the cpu, memory
  and pids controllers delegated, `Linger=no`.
- The torch GPU pool is **23.33 GiB of GTT carved out of system RAM**. GPU memory is host memory.

Budget per step: GPU pool ≤ 21 GiB, host RAM headroom ≥ 8 GiB. Weights (bf16): Qwen3-8B
16.40 GB = 15.3 GiB, CLM head 0.07 GiB, RWKV-7 G1j-1.5B 3.06 GB = 2.85 GiB.

**Loading costs no second host copy.** With transformers 4.57.6, `from_pretrained` returns tensors
backed by the safetensors memory map: a 777 MiB Qwen3-architecture checkpoint in 3 shards loaded
with anonymous RSS +1 MiB (measured on linux-host-b). `.to(device)` then moves one parameter at a time.
While GTT fills, the file pages sit in the page cache, which is reclaimable and counted in
MemAvailable. [INFERENCE for the device copy: check the lowest MemAvailable of the first bonsai
load, logged by the guard.]

## Memory profile per step

| step | models resident at once | GPU pool peak (est.) | host anon RAM (est.) | on bonsai |
|---|---|---|---|---|
| Stage C `prepare`, before | Qwen3 + head + RWKV (RWKV loaded while the encoder was still referenced) | 18.3 GiB weights + Qwen3 encode (batch 32) + RWKV feature batches (64 streams) ≈ 20–23 GiB | 3–4 GiB | **over budget → split** |
| Stage C `prepare`, now | phase 1: Qwen3 + head (teacher outputs, candidate action vectors); released; phase 2: RWKV (read features) | phase 1 ≈ 15.4 + ≤ 1 GiB; phase 2 ≈ 2.9 + 1–4 GiB | 3–4 GiB (decisions, teacher arrays, features: 0.1 GiB per 6,096 × 4,096 fp32 array) | fits |
| Stage C `bench`, before → now | both → reference timings with Qwen3, released, then hybrid timings with RWKV + cached vectors (`CachedActionSpace`; `prepare` cached every candidate, a miss is an error) | ≈ 18.5 → ≤ 16.5 GiB | < 3 GiB | fits |
| Stage C `train` / `evaluate` | projection only | < 1 GiB | < 2 GiB | fits |
| `lora-smoke` (skipped with `SKIP_LORA=1`) | split the same way | – | – | – |
| `stage-d-pool` | none (CPU) | 0 | < 1 GiB | fits |
| `stage-d-embed` | Qwen3 + head only | ≈ 15.4 + ≤ 1 GiB | ≈ 3 GiB | fits |
| `dagger-rounds` / `dagger-eval` | RWKV + cached vectors only | 2.9 GiB + rollout activations. On linux-host-a, Stage D verify runs (16 worlds) peaked at 4.0–6.2 GiB reserved; smoke runs at 12.5–15.0 GiB reserved, which is the caching allocator growing into a free 64 GiB pool rather than need [INFERENCE] | 3–4 GiB + 8 spawned label workers (no torch; about 30 MiB each plus snapshots) | fits |
| adapter (`run_runtime_demo.sh`, `run_runtime_eval.sh`) | Qwen3 + head + RWKV, by design: reference scoring encodes packets, and any uncached candidate text needs the encoder | 18.3 GiB weights; the scripts reserve 20 GiB in total | ≈ 3 GiB + the swarm runtime | fits, one adapter at a time. Not in the hypothesis path and not split: that would need a hybrid-only adapter mode with a cached-only action space |

Each model phase logs `[memory] phase with …: peak X GiB reserved, Y GiB allocated`.
`tests/test_training.py::test_prepare_and_bench_release_the_encoder_before_loading_rwkv` records
whether any action space built by `load_space` is still alive when `load_memory` runs. It caught a
real leak: the loop variables `c` (prepare) and `cache` (bench) kept the last `ActionCache`, and
with it the encoder, alive.

## Host-memory guard

`memguard` (`python/scripts/pipeline_lib.sh`) wraps every step of `stage_c_pipeline.sh`,
`stage_d_pipeline.sh` and `dagger_pipeline.sh`. The step runs in its own process group.
- **Watchdog (default on).** It polls MemAvailable every `MEMGUARD_POLL_S`=2 s.
  - Below `MEMGUARD_MIN_AVAIL_GB`=4 it sends SIGTERM to the step's process group, then SIGKILL
    after `MEMGUARD_GRACE_S`=20 s.
  - The step then exits 76, which is not retried: the step itself needs more than the host has.
  - At the end of each step it logs the lowest MemAvailable it saw (`== memguard: lowest
    MemAvailable during the step X GiB`).
  - SIGTERM, SIGINT and SIGHUP to the pipeline (for example `remote.sh job kill`) are forwarded to
    the step.
- **Scope (`MEMGUARD_SCOPE=1`).** The step also runs in `systemd-run --user --scope` with
  `MemoryMax=${MEMGUARD_MAX_GB}G` (default 32) and `MemorySwapMax=${MEMGUARD_SWAP_MAX_GB}G`
  (default 4), so the kernel kills only the step at the limit.
  - It is refused without linger: without it, the user manager and every scope stop when the last
    login session ends, which would kill a detached job.
  - bonsai has `Linger=no`, so it runs with the watchdog only unless `loginctl enable-linger` is
    run there.
- **GTT and memcg.** GTT backing pages are allocated by the kernel's TTM pool for the amdgpu
  driver, not as the process's anonymous or page-cache memory.
  - **Measured on bonsai (kernel 6.18.37, 2026-09-27): GTT is NOT charged to the memcg.**
    `python/scripts/gpu_memcg_probe.sh 2` allocated and filled 2 GiB on the Radeon 890M inside a
    user scope: the scope's `memory.current` changed by 0.000 GiB, MemAvailable dropped by
    1.908 GiB.
  - So `MEMGUARD_SCOPE`'s MemoryMax bounds only the step's host-side memory (Python heap,
    arrays, page cache), never its GPU allocations. The MemAvailable watchdog is the layer that
    covers GPU memory, and it stays on by default.
- **Verified on linux-host-b.**
  - The exit status passes through.
  - A trip returns 76 and kills the whole process group, grandchildren included.
  - `run_step` does not retry 76.
  - A SIGTERM to the pipeline reaches the step.
  - The scope sets `memory.max` (1 GiB for `MEMGUARD_MAX_GB=1`).

**VRAM reservations.**
- Stage D and DAgger steps reserve their recorded peak (`gpu_peak.json`, as before). Every
  reservation is now also capped at what the allocator holds plus the device's free memory minus
  `RWKV_CLM_VRAM_MARGIN_GB` (default 2); `stage_d/gpu.py::capped_reservation`.
  - bonsai's `runs/` starts empty, so the first run of each step reserves nothing and records its
    peak; later runs reserve that measured peak, capped.
- The adapter's `--reserve-vram-gb` (`RESERVE_VRAM_GB`, default 20 in the run scripts) is capped
  the same way. On bonsai 20 GiB fits: 18.3 GiB of weights plus 1.7 GiB of activations, under a cap
  of ≈ 21.3 GiB.
- Stage C steps reserve nothing.

## The hypothesis-test path

It is the minimal path to the deciding table: rounds 0 to 3, closed loop against per decision.
Rules communication only, so no Stage D warm start or RL is needed
(`dagger_smoke.json`: `eval.learned_comm` false). One model process at a time: each job waits
for the previous one, and inside a job every step loads at most one of Qwen3 and RWKV.

```sh
export REMOTE_HOST=bonsai
# 0. runs/ is never synced: copy the runtime suite Stage C v5 replays (200 scenario files, 1.2 MB)
scripts/remote.sh run 'mkdir -p runs/suites'
rsync -a runs/suites/random_s11_v2/ bonsai:git/rwkv-clm/runs/suites/random_s11_v2/
# does GTT count toward a memcg? (2 GiB GPU allocation inside a user scope)
scripts/remote.sh run 'devenv shell -- bash python/scripts/gpu_memcg_probe.sh 2'

# 1. Stage C v5: generate (CPU; must reproduce data_sha256 e8c4ad5eb1352272861c0d54e0040417574a071fd92b9b0cb297ff041fb891d1) and
#    prepare (Qwen3 phase, then RWKV phase) -> train -> bench -> evaluate, no LoRA smoke
scripts/remote.sh job start stage-c-v5 -- bash -c 'devenv shell -- bash -c "cd python && \
  uv run --extra rocm python -m rwkv_clm_adapter.train.cli generate --config configs/gen_smoke_runtime.json \
    --out ../runs/stage_c/smoke_v5/episodes.jsonl && cd .. && \
  jq -r .data_sha256 runs/stage_c/smoke_v5/episodes.jsonl.manifest.json && \
  SKIP_LORA=1 DATA=runs/stage_c/smoke_v5/episodes.jsonl OUT=runs/stage_c/smoke_v5 \
    CONFIG=python/configs/train_smoke.json BENCH_N=100 bash python/scripts/stage_c_pipeline.sh"'
scripts/remote.sh job log stage-c-v5 -n 30
scripts/remote.sh run 'free -g; grep -E "MemAvailable|SwapFree" /proc/meminfo'   # during the first Qwen3 load
scripts/remote.sh fetch runs/stage_c/smoke_v5/eval_test.json runs/stage_c/bonsai_v5/
scripts/remote.sh fetch runs/stage_c/smoke_v5/bench.json runs/stage_c/bonsai_v5/

# 2. DAgger: Stage D smoke pool + embed (Qwen3 only) -> round-0 eval -> rounds 1..3 -> eval (RWKV only)
scripts/remote.sh job start dagger-smoke -- bash -c 'devenv shell -- bash -c "\
  STAGE_C=runs/stage_c/smoke_v5 POOL=runs/stage_d/smoke/pool OUT=runs/dagger/smoke \
  CONFIG=python/configs/dagger_smoke.json bash python/scripts/dagger_pipeline.sh"'
scripts/remote.sh job log dagger-smoke -n 30
scripts/remote.sh fetch runs/dagger/smoke/eval_round0.json runs/dagger/bonsai_smoke/
scripts/remote.sh fetch runs/dagger/smoke/eval.json runs/dagger/bonsai_smoke/
```

The same generate command on linux-host-b reproduced linux-host-a's sim/5 data exactly (`data_sha256`
`e8c4ad5e…`, manifest `b368b914…`, 6,096 decisions; 1.8 s wall, 28 CPU-s with 16 workers).

**Wall-time estimate.** It scales linux-host-a's measured times by the 4–5× compute gap [INFERENCE:
not run]. DAgger pendings are estimated from Stage D's closed-loop decisions per episode (22–26
multi-agent); single-agent runs without a budget are taken as 20–30, near the timeout.

| step | linux-host-a (measured, or derived at 23 pendings/s) | bonsai estimate |
|---|---|---|
| generate | < 2 s | < 1 min |
| `prepare`, cold caches | 45 min (teacher states 30, RWKV features 14) | 3.0–3.75 h |
| `train` × 2 variants | ≈ 16 s | 1–2 min |
| `bench` (100 decisions) | ≈ 3 min | 12–15 min |
| `evaluate` | < 1 min | ≈ 2 min |
| pool + `stage-d-embed` (7.8k texts) | 3 min 16 s | 13–16 min |
| round-0 eval (80 held-out rules episodes + round_0 × {multi, single_agent}) | ≈ 5.9k pendings, ≈ 4 min | 17–21 min |
| rounds 1–3 (128 episodes each, ≈ 3.3k pendings + ≈ 5 CPU-s of labelling + 600 steps) | ≈ 3 min per round | 10–13 min per round, 30–40 min |
| final eval (rounds 1–3 × 2 conditions × 80 episodes) | ≈ 12.3k pendings, ≈ 9 min | 36–45 min |
| **total** | | **≈ 5–6.5 h**, plus model loads and the first-call fla JIT |

128 episodes per round stays: the rounds are well under a fifth of the total, so no bonsai-sized
config is needed. Two thirds of `prepare` is the Qwen3 teacher states for the zero-shot reference
rows. The action policy and DAgger do not use them (λ_kl = λ_align = 0), but the Stage C sanity
table against linux-host-a does, so the path keeps them.

# Self-learning hybrid: joint RWKV + projection + action head on a text corpus

Design note: MODEL_NOTES.md §11. Code: `train/selflearn/`, `memory/lora.py`, `action_embed.py`,
`bundle.py`. The corpus is the user's Noble repository (`real/noble.py`, `convert-noble`: pinned
snapshot, self-supervised decisions, LM shards, candidate pools); any converter output with the same
layout works.

## What is trained, what is frozen

| part | state | where |
|---|---|---|
| RWKV-7 base weights | frozen | `memory/fla_rwkv7.py` |
| LoRA on r/k/v/o of the last N blocks | trained | `memory/lora.py` (`LoraMemory`) |
| projection P (trunk + output layer + logit scale) | trained, initialised from an existing hybrid | `comm_policy.ActorModel` |
| comm heads | frozen and not saved unless `with_comm` | `comm_policy.CommHeads` |
| Qwen3-8B encoder | frozen; its last-token embeddings are cached once (`selflearn-embed`) | `action_embed.EmbeddingStore` |
| CLM action head | trained, initialised from the released CLM-v0.1-8B action head | `action_space.make_action_head` |
| CLM state head | not used | – |

Candidate vectors = normalise(action_head(cached embedding)); hybrid score =
min(exp(logit scale), 100) · cos(P(RWKV read feature), candidate vector), exactly as the adapter
serves it.

## Losses (one joint step)

    loss = lambda_decision · CE(corpus decisions) + lambda_replay · CE(replay decisions)
         + lambda_lm · mean next-token NLL (corpus LM windows)

- **Corpus decisions** (`self-supervised`): `next_chunk` (stream a file prefix, pick the true next
  chunk among K = 8) and `recall` (after the document, pick the chunk that appeared ≥ 2048 Qwen3
  tokens earlier, outside the reference CLM's packet window). Labels come from the data itself
  (`labels.label_source = "self-supervised"`; any other source is refused).
- **Self-mined distractors** (`self:round_<k>`): after round k the round's own bundle scores the
  train candidate pool for every train decision (up to `mine.decisions_limit`); its top-scored wrong
  chunks (never the gold text) become distractors for a `mined_share` of round k+1's corpus rows.
  Eval candidate sets are the converter's and stay fixed.
- **Replay** (`replay:<name>`): train splits of Stage C sim, the DAgger rounds and MiMo routing,
  so P and the head keep the swarm actions. `round.json` records the replay share;
  `selflearn_smoke_noreplay.json` is the ablation.
- **LM loss**: continued pretraining on the corpus LM shard; it reaches only the LoRA adapters.

Every row carries its provenance; `round.json` counts the rows per provenance.

## Revisions and caches

`LoraMemory.revision` = base revision + `lora` (adapter sha256); the joint action-space revision =
encoder fields + `head_id: self-learned`, head sha256, `base_action_space`. Both change after every
optimiser step. Feature stores, projections and action caches key on them, so nothing computed
with an older adapter or head is reused (test: `test_updates_change_revisions_and_invalidate_caches`).
Pre-head embeddings are keyed on the encoder only (`ActionSpace.embedding_revision`), so one store
serves every head.

## Rounds, checkpoints, evaluation

`selflearn-train` evaluates the initial policy (`init_eval.json`: frozen RWKV + the initial
projection + the released head), then runs `train.rounds` rounds. Each round writes:
- `round_NN/bundle/`, which the adapter can serve;
- `trainer_state.pt`;
- `round.json` (losses, provenance counts, replay share, update norms);
- `mined.json` (distractors for round NN+1);
- `eval.json`.

**The run ships `best/bundle`, not the last round.** `best.json` records the choice.
- The candidates are the init policy (`init/bundle`: released head, zero LoRA, init P) and every
  evaluated round.
- The choice uses validation data only (`select` in the config), never the test rows:
  - noble val accuracy;
  - Stage C and MiMo val accuracy;
  - closed-loop success on `select.closed_loop_episodes` val-pool episodes (needs `--pool`).
- composite = the weighted mean of those metrics (`w_*`).
- Stage C and MiMo val drops greater than `max_drop_*` make a candidate ineligible.
  Closed-loop validation retains per-scenario UID success for every condition: a decline
  greater than `max_drop_closed_loop` vetoes only when an exact one-sided paired sign test
  on losses versus gains also reaches `condition_guard_alpha` (0.05 by default,
  with Bonferroni correction across conditions). The aggregate closed-loop drop has the
  same paired requirement at alpha 0.05. A single discordant episode is not decisive; meaningful,
  consistent harm cannot win on corpus accuracy. Missing/mismatched UID evidence fails
  closed, and `best.json` records each condition's counts, p-value and guard decision.
- Ties keep the earlier candidate.
- Tests: `test_selection_never_ships_a_round_that_breaks_the_swarm_guards`,
  `test_run_ships_the_best_validated_checkpoint`.

Resume is exact at round boundaries (test: `test_resume_across_rounds_is_exact`).

`eval.json` reports:
- corpus test acc and MRR, overall, per task and per task/tier, also file-clustered (`*_file_macro`:
  each source file weighs the same; test recall comes from few files);
- RWKV bits-per-byte on the corpus test shard (fixed windows);
- regression rows: Stage C sim test acc/opt, MiMo routing test acc, and optionally closed-loop
  success on the held-out Stage D pool (`eval.closed_loop`, `--pool`; the pool texts must be
  embedded);
- diagnostics: LoRA update norm, per-group distance from init, and action-space drift (cosine of
  current vs released-head vectors over a fixed probe).

`init_eval.json` also carries the static rows on the same corpus test decisions:
- zero-shot reference CLM (`reference_old`, `reference_new`; packets ≤ 2048 tokens, computed in the
  encoder phase);
- the converter's lexical BM25 baseline;
- uniform (acc 1/K, MRR H_K / K).

## Serving

Bundles are format `rwkv-clm-joint-bundle/2`: a component list with lora, the default action head, optional coordination heads keyed by candidate kind, the projection or comm policy, and an optional djev fusion. A fusion is validated but not applied yet, and it refuses to load without a training record. /1 bundles still load. See MODEL_NOTES §11.
`--bundle DIR` (op `load_bundle`) on a fresh adapter (no agents, no projection) checks everything
before touching the backends, then wraps the memory in the bundle's LoRA and swaps the action head.
The checks: format; the adapter's base memory and action-space revisions; the variant and template;
the file sha256s; the adapter and head weights against their sha256; the projection / comm policy
against the adapted revisions. Any mismatch is REVISION_MISMATCH and leaves the adapter unchanged
(test: `test_adapter_serves_the_bundle_and_refuses_mismatches`). `run_runtime_eval.sh` /
`run_runtime_demo.sh` take `BUNDLE=`.

## Commands

```sh
# GPU, one model process at a time (encoder phase, then RWKV phase), memguard, OOM-retried, resumable
CORPUS=runs/data/noble/096b3d820b66a94f78e46ac3a2dd5c5660bfe6e2/noble_smoke INIT_PROJECTION=runs/stage_c/mimo_route_full/train/hybrid/best \
  OUT=runs/selflearn/smoke CONFIG=python/configs/selflearn_smoke.json POOL=runs/stage_d/smoke/pool \
  MEMGUARD_MIN_AVAIL_GB=12 bash python/scripts/selflearn_pipeline.sh
# no-replay ablation: CONFIG=python/configs/selflearn_smoke_noreplay.json OUT=runs/selflearn/smoke_noreplay
# large (documented, resumable): CONFIG=python/configs/selflearn_large.json
# serve the final bundle through the Rust runtime (4 suite-v2 scenarios x 5 conditions)
BACKEND=hybrid COMM=deterministic BUNDLE=runs/selflearn/smoke/best/bundle OUT=runs/selflearn/rt_hybrid_rules \
  TIMEOUT_MS=180000 SUITE="configs/eval/suite-v2/random-2026006078-n2.json configs/eval/suite-v2/random-2026006082-n2-dependent.json configs/eval/suite-v2/random-2026006084-n3.json configs/eval/suite-v2/random-2026006087-n3-dependent.json" \
  bash python/scripts/run_runtime_eval.sh
# CPU path proof (deterministic-trainable memory + deterministic-test action space; not a model result)
CPU_SMOKE=1 UV_EXTRA=cpu CORPUS=runs/data/noble/096b3d820b66a94f78e46ac3a2dd5c5660bfe6e2/noble_cpu_smoke OUT=runs/selflearn/cpu_smoke \
  bash python/scripts/selflearn_pipeline.sh
```

## GPU smoke window (gb10-node-3, one window ≤ 3 h)

Corpus: `noble_smoke`, data_sha256 `b35ef013…`. It holds 4,600 decisions:
- train 1,500 next_chunk + 1,500 recall;
- val 400 + 400;
- test 400 + 400.

Per decision it has on average ≈ 3.8 k RWKV stream tokens and ≈ 1.7 k read-evidence tokens.

The phases run in order, one model process at a time, under memguard at 12 GiB, after DeepSeek is
unloaded. Estimates are [INFERENCE], scaled from the Stage C / MiMo / DAgger runs on A. The embed and
train logs print progress, so the first minutes show whether they hold.

| phase | work (`selflearn_smoke.json`) | wall | peak GPU |
|---|---|---|---|
| encoder (Qwen3-8B + CLM head) | pre-head embeddings of 5,145 corpus chunks (1.24 M tokens) + train pool, replay / regression candidates, Stage D pool texts; zero-shot reference CLM on all 800 test decisions × 2 templates (≈ 2.6 M packet tokens, shortest first) | 15–35 min | ≈ 40–45 GiB reserved (as the MiMo full prepare) |
| RWKV: init eval | 800 corpus test decisions (shared stream prefixes), 64 LM windows, Stage C test (564), MiMo test (2,227), closed loop 80 held-out episodes × 2 conditions | 8–12 min | 20–30 GiB |
| RWKV: 3 rounds | 100 steps × (8 corpus + 8 replay decisions with TBPTT over ≈ 1.8 k grad tokens each + 4 LM windows), ≈ 5–8 s/step; mining 1,000 train decisions against the train pool; eval as above (closed loop after the last round only) | 3 × 18–25 min | 25–35 GiB |
| Rust runtime | `run_runtime_eval.sh` with `BUNDLE=runs/selflearn/smoke/round_02/bundle`, 4 suite-v2 scenarios × 5 conditions, 180 s timeout | ≈ 60 min | ≈ 20 GiB reserved |

Measured on 2026-09-27: with Qwen3 encode batch 32 the reference step took the host from 117 to
about 30 GiB MemAvailable (≈ 85 GiB), and memguard stopped it at 11.8 GiB. The pipeline now
encodes reference packets at batch 4 (`ENCODE_BATCH`). Each phase can also get an explicit budget:
`EMBED_BUDGET_GB` / `TRAIN_BUDGET_GB` (and `GPU_BUDGET_GB` for the adapter) cap the torch allocator at
min(budget, free device memory, MemAvailable) − margin. djev (~28 GiB) needs 45 GiB for the encoder
phase and 35 GiB for the RWKV phase. Each phase logs its torch peak (`[gpu] phase peak`), and the
round evals record it under `gpu`.

Measured on 2026-09-28 (RESULTS § Self-learning hybrid): with read suffixes of up to 2.3 k tokens, one
pass over 16 decisions (14.8 k grad-path tokens) needed more than 37 GiB. `train.grad_tokens` (4096 in
the smoke and large configs) splits each step into token-budgeted micro-batches with gradient
accumulation. The loss is unchanged; the peak was 20.5 GiB allocated and 10.8–13.5 s/step, next to djev
and swarm's collection adapter. If the allocator cap at the start of the phase comes in below about 21
GiB, set `grad_tokens` to 2048 ([INFERENCE] about half the activation memory; not measured). The whole
run (embed, 3 rounds, evals; one OOM retry per phase) took 1 h 46 min, 00:27–02:13.

Total ≈ 2.4–3.0 h. If round 0 runs slower than about 8 s/step, `MAX_ROUNDS=1` per call keeps each
window short; the run resumes at the next round.

# Teacher labels (coordination)

Design note: MODEL_NOTES.md §13. Code: `teach/` (points, render, omp, label, aggregate, convert, cli),
`djev.py`. Frontier models label the coordination decisions the runtime actually meets, and djev
(DiffusionGemma structured reads) gives a fast third opinion that is also a fusion feature. The labels
are for a coordination-specialised CLM head and the hybrid + djev fusion; their training lives with
the rest of Stage C / DAgger.

## Decision points (`teach-extract`)

- **Runtime traces** (`--runtime`: trace files or dirs, `*trace*.jsonl`): every `decision` record with
  its exact packet, candidates, scores, chosen index, outcome, `communication` when present, and
  `actor` / `rejected` when the runtime writes them. With it goes the agent's exact `ingest` stream
  below `snapshot.offset` in `snapshot.epoch` (replays deduplicated by offset), so the RWKV features
  can be rebuilt. `swarm eval` records (`eval.jsonl`) carry metrics only, not traces, so the named
  real-model eval runs (`runs/dagger/rt_hybrid_rules_r3`, `runs/spark_*/rt_*`) contribute no points.
  The real-model runtime points come from the demo traces (`runs/spark_b/demo_*`,
  `runs/stage_c/demo_*`, `runs/liveness/demo_reference`).
- **Simulator episodes** (`--episodes`: Stage C `generate` output, DAgger round files): every decision
  with its counterfactual oracle labels. They are for **calibrating the teachers** against the oracle,
  not for training (their streams already sit in Stage C). Only `source` sim episodes are read, so
  noble / MiMo / music text never reaches a teacher.
- **Tags:** `coord` (coordinator kinds `assign_fact`, `reassign_fact`, `assign_subtask`, `ask_status`,
  `aggregate` offered, or a coordinator actor), `comm` (`request_information` offered),
  `comm-chosen`, `liveness` (the acting policy chose, or the oracle's gold is, `defer` / `wait`). The
  primary kind used in every table is coord > comm (request chosen) > liveness > comm (offered) > other.
- **Comm options** of a `request_information` point: from `communication.request` of a learned-comm
  record (`source: trace`), else derived (`source: derived`). Derived options are the message types
  `delegate` / `evidence_request`, the scenario's peers minus self and minus peers already asked for
  the fact, and the task's exact evidence as payload items.
- **Pending requests** are derived from the stream: a `request_information` decision followed by
  `delivery … Accepted` opens one, and a message from the recipient on `<task>/<msg>` or a
  `request.timeout` closes it.
- Identical agent views (the rendered text) share a `view_hash`. A `defer` loop that re-decides the
  same state is labelled once and converted once per point.

## Teachers (`teach-label`)

The teachers run through omp on the user's **subscriptions**, never API keys:

    omp -p --mode json --model <anthropic/claude-opus-5-5 | openai-codex/gpt-6-sol> --thinking off \
        --no-tools --no-session --no-extensions --no-skills --no-rules --no-lsp --no-title \
        --cwd <scratch> --system-prompt <SYSTEM_PROMPT> <batch prompt>

- **Guard (`teach/omp.py`).**
  - Model ids must be fully qualified with provider `anthropic` or `openai-codex`
    (`opencode-zen/…` and `openrouter/…` bill per token and are refused).
  - The child environment loses every `*API_KEY*`, `*_TOKEN`, `ANTHROPIC_*` and `OPENAI_*` variable,
    and `--api-key` is never passed.
  - Pre-flight reads the omp auth store (`~/.omp/agent/agent.db`, read-only; the id, provider, type
    and disabled columns only). It requires an active OAuth credential for the provider and refuses
    if an active API-key credential for that provider exists.
  - Every call's `message_end` must name the same provider and model, and a `credentialId` whose row
    is an OAuth credential of that provider.
- **Budget.**
  - GPT-6-sol labels every selected view. Opus adjudicates at most `max_frac` (10%) of them: first
    Sol's disagreements with djev, then Sol's labels under confidence 0.7, then a hash-ordered
    calibration sample over both sources.
  - At most 2 concurrent calls per model and 12 views per call.
  - Quota gate from `omp usage --json` before calls: Anthropic pauses above 50% of its 5-hour or 85%
    of its 7-day window (one account shared with every worker session). Codex pauses only when every
    account is above 90% of its 7-day window.
  - A 429 / usage-limit / quota message stops the run (exit 3). The report names the reason.
- **Prompt (`teach/render.py`, `PROMPT_REVISION`).** The agent's view, rendered faithfully:
  - role and descriptor, task question, status facts and exact evidence with provenance labels;
  - peer descriptors, pending requests and the last 8 ingest events (exact text);
  - the indexed candidates with their description and args, in scoring order;
  - for a comm point, the offered message types, recipients and payload items.

  Expected answers, other agents' documents, oracle labels and runtime scores are never rendered.
  The answer is strict JSON: index, confidence, a reason of at most two sentences, and for comm
  points send / type / recipients / payload chosen from the offered options. A malformed item is
  asked again (up to `max_attempts`) and then marked `failed`. The plan is required when the teacher
  chooses the request candidate. When it chooses something else it may omit the plan
  (`comm_missing`): in the calibration run, 11 views failed three times on exactly that.
  `--retry-failed` asks failed views again, and `--tag NAME` keeps a second selection and report
  (`selection.NAME.json`, `report.NAME.json`) on the same cache.
- **Cache and log.** `<out>/cache.sqlite` has one row per (view hash, model, prompt revision), so a
  re-run skips `ok` and `failed` rows and a transport error stays retryable. `<out>/calls.jsonl`
  logs every call: credential id and type, items, wall / provider / TTFT latency, token usage, stop
  reason and error.
- **djev** (`djev.py`, when `djev.url` is set and `/health` answers): one `choice` read per view on
  the same rendered text. Option names are candidate indices, and the full candidate text goes in
  `criteria` (the server writes single-token letters `A`..`Z` into the answer template and checks
  them). More than 26 candidates are chunked: chunk winners go to a final read. The read gives
  candidate-relative probabilities, and its revision (served model, djev commit, canvas, template
  revision) is part of the cache key.

## Aggregation and label policy

`<out>/report.json` (`teach/aggregate.py`) reports:
- GPT/Opus agreement on the choice and on the comm plan;
- teachers, djev, the rules policy and the policy label against the simulator oracle (accuracy =
  gold, opt = best valid return, invalid rate, regret);
- djev against each teacher;
- the runtime's own choice against the teachers, by the runtime's chosen kind;
- all of it per primary kind and per source.

| label kind | rule | converted (`labels.weight`) |
|---|---|---|
| `teacher:agree` | both teachers chose the same index | yes, hard (1.0) |
| `teacher:single-djev:<name>` | one teacher only, djev's argmax agrees | yes, hard (1.0) |
| `teacher:single:<name>` | one teacher only, no djev agreement | yes, flagged and down-weighted (`--single-weight`, 0.5) |
| `teacher:majority` | teachers disagree, djev sides with one | flagged; only with `--include majority` (0.5) |
| `teacher:contested` | teachers disagree otherwise | **dropped** |

Contested points are dropped rather than kept soft. A soft 50/50 target between two frontier
teachers would train the head to hedge exactly at the liveness points we want it to resolve, and
Opus adjudication plus djev resolve most disagreements anyway. A comm plan is kept only when every
labelling teacher gave the same plan (send, type, recipient set, payload set).

## Conversion (`teach-convert`)

Teacher labels become Stage C / Stage D episode records with `source = "teacher"`:
- `category` is `teacher/<source>-<kind>` (so `trainer.category_source` is `teacher` and
  `--train-sources` includes or excludes it);
- labels are one-hot `target` / `return` / `success` on the policy label, with `gold`, `valid` (all
  offered candidates at runtime), `cost: null`, `label_source`, `flagged`, `weight`, `comm`, and each teacher's
  choice, confidence and reason; djev's probabilities go in `labels.djev`;
- one episode per (run, epoch), with each agent's exact stream; every point's stream must be a prefix
  of it.

Splits hash the scenario group (`teacher:<group>`). Scenarios of the runtime eval suite
(`--eval-suite configs/eval/suite-v2`) are forced into `test`. Simulator points keep the split of
their original episode, so a mix with Stage C stays leak-free. `leakage_report` must be clean, and no
eval scenario may reach train/val, or nothing is written. Only runtime points convert by default
(`--sources runtime`).

## Commands

```sh
# inside python/ (CPU; `devenv shell`, TMPDIR=$HOME/.cache/rwkv-clm-tmp)
uv run --frozen python -m rwkv_clm_adapter.train.cli generate --config configs/teach_sim_pilot.json \
  --out ../runs/teach/sim/episodes.jsonl
uv run --frozen python -m rwkv_clm_adapter.train.cli teach-extract --root .. \
  --runtime ../runs/spark_b ../runs/stage_c/demo_hybrid ../runs/stage_c/demo_reference ../runs/liveness/demo_reference \
  --episodes ../runs/teach/sim ../runs/dagger/cpu_smoke_final/round_01 ../runs/dagger/cpu_smoke_final/round_02 \
  --out ../runs/teach/points.jsonl
# pilot: 60 runtime + 60 simulator views; --dry-run prints the first prompt; --djev-url http://<host>:8011
uv run --frozen python -m rwkv_clm_adapter.train.cli teach-label --points ../runs/teach/points.jsonl \
  --config configs/teach_pilot.json --out ../runs/teach/pilot [--stages djev bulk adjudicate]
uv run --frozen python -m rwkv_clm_adapter.train.cli teach-convert --points ../runs/teach/points.jsonl \
  --config configs/teach_pilot.json --out ../runs/teach/pilot --episodes-out ../runs/teach/pilot/episodes.jsonl \
  --eval-suite ../configs/eval/suite-v2 ../configs/eval/suite-hier-v1
```

Tests: `tests/test_teach.py`, `tests/test_djev.py`.

## Collection plan: traced real-model runtime runs (gb10-node-3; run 2026-09-28, rt_learned not collected)

The pilot's runtime points come from one builtin scenario, which is 65 distinct views. More
views need real-model runtime runs that keep their traces. `swarm eval --traces-dir DIR` writes
`DIR/<episode>-<hash>/<condition>/<node>-trace.jsonl`, and `run_runtime_eval.sh` passes it as
`TRACES_DIR` (default `$OUT/traces` for every backend but `deterministic-test`, with `outcome.json` next
to it; retention and the registry: data/README.md). `teach-extract` takes the episode name from that directory, or from a `scenario.json`
next to the trace (the condition's scenario variant, which gives the peer descriptors). Swarm builds
one resumable runner for this set (memguard 12 GiB, manifest with backend revisions and projection sha),
and dagger runs it on gb10-node-3 after its current GPU job, one adapter at a time in the order rt_hier →
rt_r3 → rt_learned (docs/ENVIRONMENT.md, known blockers 6–7).

**Scenarios.** Seeds are disjoint from suite-v2 and from the Stage C runtime suites (episode seed =
`seed · 1000003 + i`).

| set | how | episode seeds / names | split |
|---|---|---|---|
| suite-v2 (12) | `configs/eval/suite-v2` | 2026006078–2026006089 | **test only** (`--eval-suite`): the runtime eval suite never trains |
| flat generated (24) | `swarm eval --generate 24 --seed 31 --write-suite runs/teach/collect/suite_s31` (deterministic-test backend, CPU, seconds; this only writes the files) | 31000093–31000116 (Stage C runtime suites: 11000033–11000432) | hash of the scenario name: about 80/10/10, so val/test views come from scenarios never trained on |
| hierarchical train (12) | `--hier-generate 8 --seed 37` (w8-d2) and `--hier-generate 4 --seed 37 --hier-workers 4` (w4-d2), `--write-suite runs/teach/collect/suite_h37_*` | `hier-37000111…-w{8,4}-d2-f2-r2[-dependent]` | as flat |
| suite-hier-v1 w4-d2 + w8-d2 (12) | `configs/eval/suite-hier-v1` | `hier-2026006…-w{4,8}-d2-…` | **test only** (`--eval-suite`): the blind hierarchical eval set |

**Policies and conditions.** Each run gets `TRACES_DIR=$OUT/traces TIMEOUT_MS=180000`, with the
default `REQUEST_TIMEOUT_MS=60000`.

| run | backend / heads | scenarios × conditions | wall (≤ 180 s per episode, + adapter load) |
|---|---|---|---|
| `teach-rt-r3` | hybrid + rules comm, DAgger round-3 head (`PROJECTION=runs/dagger/smoke/round_03/train/step_0000600`), the best runtime head | flat 24 × `multi-comm`, `drop:finding,evidence_response:0.5`; suite-v2 12 × `multi-comm` | 60 episodes ≈ 3.0 h |
| `teach-rt-learned` | hybrid + learned comm (`POLICY=runs/stage_d/smoke/rl/policy/best`, `COMM=learned`): `communication.request` records give exact comm options | flat 24 × `multi-comm` | 24 episodes ≈ 1.2 h |
| `teach-rt-hier` (runs first) | as `teach-rt-r3` | h37 w8-d2 8 × `hierarchical`, `flat`; h37 w4-d2 4 × `hierarchical`, `peer-down:w0:0..90000` (yields `reassign_fact` / `ask_status` views); suite-hier-v1 w4-d2 + w8-d2 12 × `hierarchical`, `flat`, plus `peer-down:w0:0..90000` on w4 | 54 episodes ≈ 2.7 h |

**Expected yield [INFERENCE].** Estimated from the pilot traces:
- A 600 s real-model demo gave 22–39 distinct views, and a timed-out 180 s eval episode makes about
  110 decisions (rt_hybrid_rules_r3), so an episode should give roughly 10–15 distinct views.
- One adapter process runs about 20 episodes an hour, which is about 200–300 distinct views an
  hour.
- The three runs (≈ 7 h) should give roughly 1,500–2,000 distinct views. About 400 of them are
  suite-v2 / suite-hier-v1 test views. w16 is skipped: an episode would time out before the first
  assignment round finishes (swarm).
- GPT-6-sol labels 300 views in about 25 calls (≈ 8 min at 2 concurrent, ≈ 0.2 M tokens), so
  labelling is not the bottleneck.

**Commands** (from the development machine; `S31` / `V2` are the scenario file lists):

```sh
# CPU: write the generated suites (deterministic-test backend; only --write-suite matters)
scripts/remote.sh run 'devenv shell -- bash -c "cargo build --release -q -p swarm-cli && \
  target/release/swarm eval --generate 24 --seed 31 --write-suite runs/teach/collect/suite_s31 \
    --condition multi-comm --out runs/teach/collect/suite_s31.det.jsonl"'
# GPU, one at a time
scripts/remote.sh job start teach-rt-r3 -- bash -c 'devenv shell -- bash -c "BACKEND=hybrid COMM=deterministic \
  PROJECTION=runs/dagger/smoke/round_03/train/step_0000600 OUT=runs/teach/collect/rt_r3 TRACES_DIR=runs/teach/collect/rt_r3/traces \
  TIMEOUT_MS=180000 SUITE=\"$S31\" CONDITIONS=\"multi-comm drop:finding,evidence_response:0.5\" bash python/scripts/run_runtime_eval.sh && \
  BACKEND=hybrid COMM=deterministic PROJECTION=runs/dagger/smoke/round_03/train/step_0000600 OUT=runs/teach/collect/rt_r3_v2 \
  TRACES_DIR=runs/teach/collect/rt_r3_v2/traces TIMEOUT_MS=180000 SUITE=\"$V2\" CONDITIONS=multi-comm bash python/scripts/run_runtime_eval.sh"'
scripts/remote.sh job start teach-rt-learned -- bash -c 'devenv shell -- bash -c "BACKEND=hybrid COMM=learned \
  POLICY=runs/stage_d/smoke/rl/policy/best OUT=runs/teach/collect/rt_learned TRACES_DIR=runs/teach/collect/rt_learned/traces \
  TIMEOUT_MS=180000 SUITE=\"$S31\" CONDITIONS=multi-comm bash python/scripts/run_runtime_eval.sh"'
scripts/remote.sh fetch runs/teach/collect/ runs/teach/collect/
# CPU, linux-host-b: extract (suite-v2 forced to test at convert), label, convert
teach-extract --root .. --runtime ../runs/teach/collect --out ../runs/teach/collect/points.jsonl
teach-label   --points ../runs/teach/collect/points.jsonl --config configs/teach_pilot.json --out ../runs/teach/bulk \
              [--djev-url http://<host>:8011]      # after raising selection.per_source.runtime to the view count
teach-convert --points ../runs/teach/collect/points.jsonl --config configs/teach_pilot.json --out ../runs/teach/bulk \
              --episodes-out ../runs/teach/bulk/episodes.jsonl --eval-suite ../configs/eval/suite-v2 ../configs/eval/suite-hier-v1
```

Label policy for training: `agree` and `single-djev` are hard labels (`labels.weight` 1). Plain
`single` is flagged and down-weighted (`--single-weight`, default 0.5; the trainer multiplies the
decision's loss by `labels.weight`). `contested` is dropped. Opus stays at ≤ 10% of views, behind the
quota gate.

## Bulk run (2026-09-28): what was run

- **Per group**, as each is fetched: `teach-extract` over `runs/teach/collect/<group>`, then
  `teach-label --config configs/teach_bulk.json --out ../runs/teach/bulk --tag <group> --stages djev
  bulk adjudicate`.
  - The run dir holds one cache for all groups, so a view already labelled in another group is not
    asked again (hier_test_pd was entirely inside hier_test).
  - `teach_bulk.json`: Sol concurrency 3 (Codex has 3 accounts), batches of 10 (coordinator views
    reach 8 KB), Opus concurrency 1.
- **Opus order:** Sol's disagreements with djev, then Sol's `complete` where the runtime chose `defer`
  (its costliest calibration error), then low confidence, then a calibration sample by source and kind.
- **Conversion:** one `teach-convert` over the pilot runtime points plus every group, into
  `runs/teach/bulk/episodes.jsonl`. Train/val decisions whose exact (stream, question) also occurs in
  test are dropped; the held-out split wins.
- **Coord data:** `teach-coord-data --eval-suite ...` into `runs/teach/coord_v2/data.jsonl`. Its runtime
  rows are the Sol+Opus-agreed views; eval-suite views are test only.

## Case memory in the flywheel (archivist)

The archivist (`swarm cases build`, docs/ARCHITECTURE.md "Case memory") runs after each
round's **collect** stage, on CPU. It never calls a model and never deletes anything.

- **Input:** the round's train-split collection runs (their `outcome.json`, written by
  `registry.py outcome`, else their `traces/`). Optionally, teach aggregate rows
  (`{point, label}`) for simulator points of the same split.
- **Output:** new cases are appended to `runs/cases/train/cases.jsonl`. For every case a
  committed decision retrieved in those runs, one `outcome` usage row is appended, so
  utility = (successes + 1)/(retrievals + 2) moves from round to round.
- **Test/eval groups** (`hier_test*`, suite-v2 / `r3_v2`, every `configs/eval` suite)
  are never archived into the train store. Eval runs with `+cases` retrieve from it and
  log their retrievals as `test` rows, which change neither utility nor the digest.
- **Housekeeping** (`swarm cases housekeep`) writes `runs/cases/train-hk<N>`; a later
  round may retrieve from that derived store. The original is kept.
- **Where it sits:** collect → **archive** → extract/label/convert (teach, unchanged) →
  train the head. The next round collects with `+sensorium` / `+cases` only after the GPU
  ablation shows they help (EVALUATION "Sensorium and case-memory ablations"). A head
  trained on views that carry `self.*` facts or `case:` evidence must also be served with
  them. The round-2 GPU ablation rejected both additions: `+cases` induced immediate
  incorrect completion, while `+sensorium` did not clear the outcome guard. Keep
  both off for collection and serving.
- Built on 2026-09-28 from round-1 collection (`hier_train`, `hier_train_pd`, `r3_s31`):
  623 cases (5 540 committed decisions, 72 traces; solutions: search_local 160, defer 127,
  complete 118, request_information 98, wait 96, fetch_evidence 21, cancel_redundant 3),
  162 with the task completed. Round 2 is unchanged.

```bash
# CPU, after a round's collect stage (repo root); round 3 onwards
for g in <train groups of the round>; do python/.venv/bin/python python/scripts/registry.py outcome runs/teach/collect_r$ROUND/$g; done
target/release/swarm cases build --store runs/cases/train --split train \
  $(for g in <train groups>; do echo --run runs/teach/collect_r$ROUND/$g; done)
target/release/swarm cases stats --store runs/cases/train
```

# Self-improving djev program (DSRs)

Design note: MODEL_NOTES.md §14. Code: `tools/coord-opt/` (Rust, [DSRs](https://github.com/krypticmouse/DSRs)
`dspy-rs` pinned at git `72b247e2bddc7337f923461fb27b4127c7d104f3`),
`python/src/rwkv_clm_adapter/djev.py` (templates), `teach/coord_data.py`, `teach/omp_bridge.py`.

The djev coordination read is a one-predictor DSRs program, `Predict<Coordinate>` (situation → action
letter, `A` = candidate 0). DSRs optimizers tune its instruction and demos offline, and the result is
exported as a **djev template**: question text + demos in format `rwkv-clm-djev-template` v1. The
template's sha256 is the djev template revision (`djev-tpl-<sha[:16]>`) that a fusion component pins.
The Rust runtime and the Python adapter are unchanged.

**Separate Cargo project.** `tools/coord-opt` has its own `[workspace]` and `Cargo.lock`.
- Added to the swarm workspace, it changes no dependency *version* of `swarm-model` / `swarm-core` /
  `swarm-cli`: `cargo tree -p swarm-cli` is identical and the lockfile only adds packages.
- It does change *features* in workspace builds: `serde_json` gains `preserve_order` / `indexmap`
  (measured with `cargo tree --workspace -e features -i serde_json`), which would change map ordering
  in the swarm crates. So it stays outside the workspace.

**The two LM clients.** DSRs' `LMClient` is a closed enum of providers, and a local
OpenAI-compatible base URL is its way to plug in another model. `coord-opt` therefore serves two
chat endpoints on a loopback port in the same process (`src/shim.rs`):
- **djev.** Reads the DSRs ChatAdapter prompt (instruction, demo turns, situation) and sends exactly
  the request `djev.py` builds (`djev::decision_request`). Option names are candidate indices, the
  criteria are the candidate lines of the rendered situation, and the demos go into djev's
  top-level `instructions` as `Example i:` blocks. It answers the argmax as a letter.
  - A single-candidate view is answered without a read, as in Python.
  - Byte identity is tested on shared golden fixtures (`python/tests/fixtures/djev_golden`): the
    Python builder, the Rust builder, and the Rust path through DSRs (zero-shot and
    instruction + demos).
- **omp.** Forwards system + prompt to `python -m rwkv_clm_adapter.teach.omp_bridge` (JSON in /
  JSON out), so the subscription guard of `teach/omp.py` is the only implementation.
  - A refusal answers 403 and a usage limit (or the quota gate) 429.
  - Either one also fails every later djev read, so the optimizer aborts at its next rollout. GEPA
    itself only logs a failed reflection call and falls back to concatenating feedback.
  - Nothing is exported after a stop.

**What the optimizers do at this DSRs revision** (read from `src/optimizer/*.rs`):
- **COPRO** never calls its `prompt_model`. Its candidates are the base instruction plus templated
  "Optimization hint" suffixes, each scored on the train columns.
- **MIPROv2** has no proposal LM either. It bootstraps demos from successful traces (up to
  `max_bootstrapped_demos`) and tries templated instruction variants ("Optimization candidate i" +
  prompting tips) on minibatches.
- **GEPA** is the only one that uses a reflection LM: gpt-6-sol through the bridge (Opus only when
  asked for and within its gate). It keeps a Pareto set over the validation columns.

**Data** (`teach-coord-data`):
- simulator views with the counterfactual oracle (score = the chosen candidate's return equals the
  best valid return; GEPA feedback names both candidates and Sol's reason);
- runtime views only where Sol and Opus agree. djev-backed single labels are excluded, because they
  would train djev towards itself.
- Splits hash the episode / scenario group: 50/20/30, train/val/test.

**Bound.** At most 300 metric calls per optimizer (`--max-metric-calls`; more needs
`--allow-over-bound`, and a report first). Train/val metric calls go through DSRs' engine budget,
and the held-out test evaluation runs outside it.

**Export rule.** `optimize` first scores the zero-shot program on val. It writes `template.json` only
when the optimized program's val score (opt) is higher. Otherwise the file is
`template.not_exported.json`. The choice never looks at test. Reports carry binomial standard errors
(`se_acc`, `se_opt`).

**Context.** djev serves MAX_MODEL_LEN 4096 with a 256-token canvas, so a prompt may use 3,840
tokens. A rendered view takes 700 prompt tokens on average and 1,190 at most, and every demo adds a
whole rendered view. The optimizers are therefore limited to 2 demos, and demos are never truncated.

```sh
# CPU (linux-host-b): dataset, build, tests
uv run --frozen python -m rwkv_clm_adapter.train.cli teach-coord-data --points ../runs/teach/points.jsonl \
  --config configs/teach_calibration.json --out ../runs/teach/pilot --data-out ../runs/teach/coord/data.jsonl
cd tools/coord-opt && RUSTC_WRAPPER= CARGO_TARGET_DIR=$HOME/.cache/rwkv-clm-tmp/coord-opt-target cargo test
# djev reads on gb10-node-3 (read-only HTTP); the proposal LM via the omp bridge (run inside devenv: uv)
coord-opt eval --data ../../runs/teach/coord/data.jsonl --split test --out ../../runs/teach/coord/zeroshot/test.json
coord-opt --calls-log ../../runs/teach/coord/calls.jsonl optimize --data ../../runs/teach/coord/data.jsonl \
  --optimizer gepa --iterations 6 --minibatch 16 --out-dir ../../runs/teach/coord/gepa
# the bounded runs of RESULTS: --optimizer copro --breadth 3 --depth 1 (COPRO raises when a round does not fit the
# budget, so it gets max_metric_calls / breadth train rows); --optimizer mipro --num-candidates 3 --num-trials 3
# --minibatch 16 --max-demos 2 (MIPROv2 likewise gets max_metric_calls - |val| - trials x minibatch train rows)
coord-opt export --state ../../runs/teach/coord/gepa/state.json --out template.json
# apply the template to the teacher views in Python (exactly the same request)
uv run --frozen python -m rwkv_clm_adapter.train.cli teach-label ... --stages djev --djev-template template.json
```

Tests: `tools/coord-opt/tests/coord.rs` (golden bytes, enum → choice through DSRs, save / load /
export, bridge refusal aborts GEPA, 429 stops), `tests/test_djev.py` (golden bytes, exported template
applied exactly, sha check), `tests/test_teach.py` (bridge outcome mapping).

# Coordination specialisation (teacher labels + coordination head + djev fusion)

Design note: MODEL_NOTES.md §15. Code: `train/coord/` (config, data, fusion, trainer, cli),
`fusion.py` (served formula and djev reads), `registry.py` (per-agent event stream),
`selflearn/model.py` (coordination-head routing, cached features),
`python/scripts/coord_pipeline.sh`, `python/configs/coord_smoke.json`.

**What trains.**
- **P** starts from the DAgger round-3 projection (`--init-projection`, the best runtime head).
- **The coordination head** is a copy of the released CLM head. It scores the kinds in
  `heads.coord_kinds` (the `COORDINATION_KINDS` plus `request_information`); the default head stays
  frozen.
- **LoRA is off in this first run.** The RWKV is frozen, so each row's read features are computed
  once and cached; the bundle carries a zero adapter.

**Data.** Paths are in `data` in the config.
- **Teacher episodes** from `teach-convert`: runtime points from the pilot and from the traced
  collection (`rt_r3` flat, `rt_hier` coordinator/worker).
- **Simulator calibration views** (`sim_points`: teach's `points.jsonl`): rows with the oracle
  target (label class `oracle`), in their episode's own split, as Stage C's, so the mix with the
  replay stays leak-free.
  - Each decision's loss is multiplied by `labels.weight`.
  - Splits are by scenario group, and suite-v2 and suite-hier-v1 are test-only; both come from
    teach-convert.
- **Replay** of DAgger rounds 1–3 and Stage C, `replay_batch` rows per step with weight
  `lambda_replay`.
- **Failure-focused correction** (`data.focus_sim_points`, `train.focus_batch`): additional
  counterfactual-oracle views from *train-pool learner continuations* occupy
  `focus_batch` dedicated teacher-batch slots; the remaining draws use the general
  teacher rows, which also include the focused views.
  The loader rejects non-train, non-simulator, unlabelled and held-out-overlapping views.
  The existing replay batch and closed-loop/replay selection guards still apply. The
  GPT-6-sol labels on these views are diagnostic: training uses their simulator-outcome
  oracle targets, not the model's choices.
- **`coord_data`**: teach-coord-data's export, which supplies the oracle (gold, valid, returns)
  for simulator views, joined on the view hash.

**Selection** uses val only (`select`); the init policy (DAgger round 3) is always a candidate.
- composite = weighted mean of: teacher val accuracy, each replay source's val accuracy and
  closed-loop success on `closed_loop_episodes` val-pool episodes.
- Replay/teacher max-drop guards remain unchanged. Closed-loop val is paired by UID
  against init separately in each condition; a decline greater than
  `max_drop_closed_loop` vetoes only with a one-sided exact loss-versus-gain sign test
  at `condition_guard_alpha / number_of_conditions`. Aggregate closed-loop harm uses
  the same paired UID evidence at `condition_guard_alpha`; one noisy episode alone
  cannot veto a checkpoint. Missing UID/condition evidence makes a candidate
  ineligible. `selection.json` records all candidates and per-condition diagnostics;
  final test outcomes do not enter this choice.

**Fusion.** Fitted after selection on the train rows that carry djev's zero-shot read
(`labels.djev.probs`), by weighted cross-entropy with a small L2 pull to identity.
- Per candidate kind k: `fused_i = a_k·s_i + b_k·log(p_i + 1e-6) + c_k`, where `s_i` is the
  hybrid logit before temperature. Other kinds keep `s_i`.
- A kind with fewer than `fusion.min_rows` train decisions keeps a=1, b=0, c=0, and djev is never
  called for it.
- The fit reports train and val CE and accuracy, before and after (`best/fusion_fit.json`).
- The component is bundled only when all five djev revision keys are pinned (`--djev-*`); the
  question template is djev's default, the one teach's zero-shot reads used.

**Serving.** `run_runtime_eval.sh` with `BUNDLE=<out>/best/bundle`, plus `DJEV_URL` and the
deployed `DJEV_COMMIT` / `DJEV_CHECKPOINT_SHA256` / `DJEV_CANVAS_TEMPLATE` to apply the fusion.
- `DJEV_CHECKPOINT_SHA256` is the legacy name for the immutable checkpoint pin: a full 40-hex HF
  revision (as in the selected bundle below) or a 64-hex content SHA-256. Runtime identity validation
  accepts those two forms, not abbreviated revisions, branches or mutable model names. A revision pin
  is not itself a file-content hash; the deployment receipt must independently verify mounted files.
- The adapter applies a fusion only when its configured djev revision equals the pinned one
  (`info.bundle`: `applied` and `reason`).
- It calls djev only for decisions with a candidate of a kind with b ≠ 0, and only when the request
  carries the runtime's `view` (agent, task, actor, self and peers descriptors).
- The view is rendered exactly as teach renders it (`render_view`, last 8 events of the agent's
  ingested stream, pending requests derived from it, no comm options). One known difference: the
  runtime sends peers sorted by agent id, while teach uses scenario order.
- Every response carries `component_scores` (hybrid, and djev when read), `fusion {applied,
  status, kinds, ms, reason}` and `djev_ms`. The served `score` is the fused score only with
  status `ok`.
- A timeout (`--djev-timeout-s`, default 10 s), an error, a missing view or stream (restored
  snapshot) or a revision mismatch serves the plain hybrid score, labelled.
- `$OUT/djev.jsonl` logs every decision.

**Test tables** (`eval.json`, test split only):
- Policies: `r3` (round-3 P, released head), `teacher` (trained, no djev), `djev_zero_shot`,
  `djev_template:<rev>` (`coord-djev-read` reads with the best DSRs template) and `fused`
  (the fused score where djev read the view, the teacher-trained score otherwise, as served).
- Each policy is reported:
  - by label class (agree, single-djev, single, majority), view source and point kind;
  - with `coverage`;
  - on the common subset of views djev read;
  - against the oracle on simulator views (gold accuracy, opt rate, valid rate);
  - with its decision-kind mix.
- Also: the replay test accuracy for r3 vs trained, and the closed loop on the test pool for r3 and
  the shipped checkpoint.

```sh
# GPU (gb10-node-3, djev resident; one model process of ours next to the collection adapter)
OUT=runs/coord/smoke CONFIG=python/configs/coord_smoke.json POOL=runs/stage_d/smoke/pool \
  DJEV_URL=http://127.0.0.1:8011 POINTS=runs/teach/collect/points.jsonl TEMPLATE=runs/teach/coord/<opt>/template.json \
  DJEV_MODEL_ID=dgemma DJEV_COMMIT=9a67e54845388020a223c87c42b2dc5133f39e0e \
  DJEV_CHECKPOINT_SHA256=ec4ff3df205028f4e81c954c2227f9312b3ec2ea \
  DJEV_CANVAS_TEMPLATE='256:[[1,2,256],[3,6,128],[7,16,64]]' \
  EMBED_BUDGET_GB=45 TRAIN_BUDGET_GB=35 MEMGUARD_MIN_AVAIL_GB=12 bash python/scripts/coord_pipeline.sh
```

The pins above are the deployment of every zero-shot read teach made (teach, 2026-09-28):
nvidia/diffusiongemma-26B-A4B-it-NVFP4 at HF revision ec4ff3df… (the "checkpoint" pin is that
revision, not a file sha256), djev server 9a67e548…, canvas 256 with that schedule, samples auto,
seed 42. The 02:11 recreate changed only MAX_MODEL_LEN and KV_CACHE_GB.

The round-2 correction uses `python/scripts/coord_diagnose.py` to reconstruct its rejected
step-100 checkpoint without changing the original run, then
`python/scripts/coord_collect_failures.py` to sample train-pool continuations from that
checkpoint. The collector retains first same-state action changes and early completions,
labels their counterfactual outcomes, and discards all-failed branches or a gold `complete`
while `task.ready=false`. Both scripts accept the original config, init bundle, source run,
Stage-D pool, model/cache paths and a distinct output directory. The correction config is
`python/configs/coord_r2_correction.json`; its separately selected Sol labelling config is
`python/configs/teach_r2_correction.json` (`teach-label --stages bulk`, no adjudication).
`python/scripts/eval_coord_fresh.sh` evaluates an eligible bundle on four fixed plus four
fresh scenarios per flat, hierarchy and growth family. Results and guard decision are in
[RESULTS.md](RESULTS.md#round-2-failure-focused-correction-2026-09-28).

The follow-up search/liveness calibration **does not update bundle weights**.
`coord_liveness_probe.py` scores the unchanged initial bundle on the prior train
oracle views. `coord_collect_liveness.py` then rolls out that initial policy on
160 train-pool and 32 disjoint val-pool scenarios under each of multi and
single-agent conditions. It counterfactually labels at most two of the first
`defer`/`wait` decisions per episode offering a missing-fact `search_local`;
all-failed branches and premature gold completions are discarded. Only train
episodes and extracted train points are written to `episodes.jsonl` and
`points.jsonl`; held-out oracle summaries stay in `collection.json` and never
enter the fit. `coord_liveness_fit.py` selects a scalar margin on those train
episodes, anchored to Stage C replay-train accuracy, then checks teacher,
Stage C replay and two-condition closed-loop validation against the initial
policy. The fit and selection are in `runs/coord/liveness_fit/calibration.json`.

When `LIVENESS_CALIBRATION` points to that report, `run_runtime_eval.sh` passes
`--liveness-calibration` alongside the **same** `--bundle`. The adapter refuses
an unselected report, a report that does not pin the head actually serving
scores, or an applied djev fusion (the fit evaluated only plain hybrid scores).
The pin is the served head: `init_bundle_sha256` for a bundle and
`init_projection_sha256` for a `--projection` or `--comm-policy` head, so a
calibration fitted for another head can never be applied. The shipped default
remains bundle-only (`apply_default_liveness`) — `progress-calibration-v4.json` since
2026-10-24, `favor_resolvable_progress` at margin 6.0, refitted on a pool that contains the
`harbor_shape` family ([RESULTS](RESULTS.md#harbor-shape-refit-of-the-shipped-default-2026-10-24))
— and loading a calibration fixes
the scored head until the adapter restarts. It adjusts just one
`search_local` logit, and only if the original winner was `wait`/`defer`,
`task.ready=false`, the search fact is missing, and the logit gap fits the
train-selected margin. All unrelated candidate logits and all other
decisions retain the initial policy's scores. The report SHA-256 is included
in the hybrid head's runtime revision; omitting the sidecar serves the
unchanged initial policy. Neither a projection nor a communication policy
can be hot-swapped while the sidecar is loaded. The real-model comparison
uses the original `runs/coord/smoke/best/bundle`, sets
`LIVENESS_CALIBRATION=runs/coord/liveness_fit/calibration.json` and
`OUT_ROOT=runs/coord/eval_liveness` for `eval_coord_fresh.sh`, and compares
to `runs/coord/eval_fresh/baseline`. `coord_liveness_compare.py` audits
every served candidate logit against its raw hybrid component and writes
`runs/coord/eval_liveness/comparison.json`. Its outcome and the scope
limit of this intervention are in
[RESULTS.md](RESULTS.md#initial-policy-searchliveness-calibration-2026-09-28).

**Acquisition calibration (2026-10-20).** `coord_collect_liveness.py --acquisition`
selects wait/defer/premature-complete states with any actionable acquisition
(`search_local` for a missing fact, `request_information` for a missing or
locally-not-found fact, `fetch_evidence` for `known_unfetched`), labels them
counterfactually as before, and `coord_liveness_fit.py --acquisition` fits
`favor_available_acquisition` on train-only rows with the replay anchor and the usual
paired condition guards, plus a hard veto: any per-condition closed-loop loss versus
init sets `best=init`. Stage D pools are **simulator-version-bound**: a pool whose
manifest says `rwkv-clm-sim/5` is refused by current code. Rebuild it first in a fresh
directory (`stage-d-pool --config python/configs/stage_d_smoke.json --out <new>`) and
run `stage-d-embed --pool <new>`; identical scenario bytes still need a manifest that
binds the current version. The selected report is opt-in: serve it with
`--liveness-calibration <report>` alongside the **same** `--bundle`; the adapter
refuses an unselected report or a bundle mismatch and applies the report's named
function. The 2026-10-20 fit selected margin 3.0, the grid ceiling, and changed every
selected train row; treat the paired closed-loop validation, not the margin, as the
eligibility evidence, and expect a larger grid or per-kind margins to be needed before
calling the adjustment calibrated rather than blunt.

`--progress` fits the single rule that covers both families: acquisition while
`task.ready` is false, completion while it is true. Its margin grid extends to 6 because
ready-state completion gaps reached 4.7 in the diagnostic trace. The rest of the path is
unchanged: train-only counterfactual labels, the replay anchor, paired condition guards
and the hard per-condition veto. A progress report is served exactly like an acquisition
report (`--liveness-calibration`); the adapter applies the function named in the report.

`--progress --resolvable` fits `favor_resolvable_progress` instead. It is the same rule,
except that a `request_information` whose `needs` facts the task does not yet know is not an
acquisition (`liveness.unresolved_request`). Such a request goes out without evidence for its
placeholders. Unless the peer holds that evidence itself, the peer answers `Unresolved`, and
the attempt counts against the two allowed per peer and fact. The rules table scores such a
request below `wait` for the same reason. The fit reuses a `--progress` collection: the
resolvable rule acts on a subset of its states and leaves the others unchanged.
`favor_liveness_progress` is unchanged, so the shipped default and every pinned report keep
their meaning. The adapter serves either function by the name in the report.
`python/scripts/head_liveness_compare.py` pairs two or more selected reports for one head in
closed loop. Each report must first reproduce its own fit's validation results per scenario.
Then all reports run the same held-out episodes from the test split (`--skip 32` leaves out the
episodes a served check uses). `--held-out-pool` takes them from another pool, such as a fresh
seed, while validation still replays on the report's own pool; the script refuses any held-out
scenario that also appears in that pool's train or validation split. It reports paired gains and
losses with an exact sign test, and counts how often an unresolved request was chosen,
separating promotions by the adjustment from choices made by the head itself. A DAgger
`sidecar` may also name `favor_resolvable_progress`.

**Head-fitted progress calibration (2026-10-21).** `python/scripts/head_calibration.sh` runs
that recipe for one projection head `HEAD` and checks it through the runtime. The steps are:
build the pool if missing and embed it; build the source run if missing; run `--progress`
collection and a `--progress --resolvable` fit with `--init-projection "$HEAD"`; then, only if
the fit selects
`calibrated`, serve the first `SERVED_N` (32) pool test scenarios as three arms. The arms are
the head alone, the head with its fitted report, and `BUNDLE` with the shipped default. Each
arm's adapter first runs the pool's first train scenario as an unmeasured warm-up
([EVALUATION.md](EVALUATION.md#adapter-warm-up)). Two
paired reports follow: `served/report-head.json` (fitted vs unhelped) and
`served/report-bundle.json` (fitted vs the shipped default, with the parity rule). A fit
that keeps `init` writes `served/SKIPPED.txt` and stops. The source run (`embed/` plus
`features.pt`) depends on the memory revision and read variant, not on the head, so one
source run serves every head. Its embed check compares data content, not paths, so a source
run made in one checkout is valid from another checkout with the same data. Every step
imports the checkout's own package through `PYTHONPATH`: an environment's editable install
would otherwise import whichever tree created it. `source.json` records the adapter source
digest and the script digests that ran. Results:
[RESULTS.md](RESULTS.md#the-head-calibration-recipe-transfers-to-a-second-head-2026-10-21).
The fit uses `favor_resolvable_progress` by default because it beat `favor_liveness_progress`
under a frozen gate
([RESULTS.md](RESULTS.md#a-progress-rule-that-holds-unresolved-requests-2026-10-21)).
`RESOLVABLE=0` fits `favor_liveness_progress`, which the head campaigns before that comparison
used.

Tests: `tests/test_coord.py`:
- only P and the coordination head train;
- routing by kind;
- a source run serves another checkout until its data changes;
- focused train-only oracle rows never enter held-out splits and occupy the requested batch slots;
- the replay guard keeps round 3;
- no fusion is bundled without a djev revision;
- the fit's formula is the served one;
- the served scores equal the trained policy's.

`tests/test_fusion_serve.py` covers the served fusion, fallbacks and refusals, the registry stream,
the log, and the pinned calibration's selective served score change.
`tests/test_liveness.py` checks the margin boundary and the invariance of unrelated logits, and
that the resolvable rule holds a request until the facts it needs are known;
`tests/test_service_liveness.py` checks the same through the served score path.

# DGX Spark (GB10, CUDA): environment and run plan

The research moved to three NVIDIA DGX Sparks. A = `gb10-node-3` runs the DAgger path, and B =
`gb10-node-2` runs the real-model runtime evaluations; `gb10-node-1` stays idle. Host facts and
access are in docs/ENVIRONMENT.md.

In short: DGX OS / Ubuntu 24.04, aarch64, NVIDIA GB10 (compute capability 12.1), driver
580.173.02 (CUDA 13.0), 121.7 GiB of unified memory, and devenv 2.2.2 as a user install. The
local `~/git/nixos-dgx-spark` repo (a NixOS module with driver 595.91.07, CUDA 13.2 and Nix torch
2.12 / vLLM 1.0) is not what the Sparks run.

## Python environment

- `uv sync --extra cuda` installs `torch==2.14.0+cu130` from the PyTorch cu130 index, together
  with `triton==3.8.0` and `flash-linear-attention==0.5.2` from PyPI.
- cu130 matches the Sparks' driver (CUDA 13.0), so CUDA minor-version compatibility is never
  relied on.
- The cu130 aarch64 wheel, parsed from `libtorch_cuda.so`'s fatbins, carries SASS for sm_80, 90,
  100, 103, 110 and 120 (plus 1 sm_121 kernel) and no PTX. GB10 runs the sm_120 cubins: same major
  version, higher minor. `torch.cuda.get_arch_list()` on A reports sm_80…sm_120.
- Triton's `ptxas-blackwell` (CUDA 13.3) runs as-is on Ubuntu. On a NixOS host without nix-ld,
  devenv would wrap Triton's bundled tools with the Nix loader instead (see devenv.nix).
- The `cpu` / `rocm` / `cuda` extras are mutually exclusive (uv conflicts), and the lock covers
  linux x86_64 and aarch64.
- `--extra rocm` on aarch64 falls back to the CPU wheel rather than an unpinned PyPI torch.
- Adding the extra left every x86_64 package version in the lock unchanged.

**Driver libraries: design choice.** The Nix python's loader never searches
/usr/lib/aarch64-linux-gnu. devenv's aarch64 `enterShell` therefore symlinks only the NVIDIA
driver libraries (`libcuda*`, `libnvidia-*`) into `.devenv/state/nvidia-driver-libs`. It appends
that directory to `LD_LIBRARY_PATH` and sets `TRITON_LIBCUDA_PATH` to it. Adding all of
/usr/lib/aarch64-linux-gnu would load Ubuntu's glibc and libstdc++ into the Nix process.
x86_64 shells are unchanged: no TRITON_* variables and nothing added to the path.

**Scripts** pick the torch build with `default_uv_extra` (pipeline_lib.sh): `UV_EXTRA` if set,
else `cuda` when /dev/nvidiactl exists, `rocm` when /dev/kfd exists, else `cpu`. This applies to
the Stage C / D / DAgger pipelines, the runtime demo and eval scripts, and run_stage_b.sh.

## Measured on A (2026-09-27)

`python/scripts/gpu_probe.py`:

| | value |
|---|---|
| torch / CUDA / Triton | 2.14.0+cu130 / 13.0 / 3.8.0 |
| device | NVIDIA GB10, cc 12.1, `is_integrated` true, 121.69 GiB total |
| bf16 matmul 8192³ | 100.1 TFLOP/s; rel. error vs CPU fp32 1.7e-3 |
| fp32 matmul | 18.8 TFLOP/s; rel. error 4.1e-7 |
| fla RWKV-7, chunk vs fused-recurrent (B=2, T=300, H=32, K=64, bf16) | output cos 0.999995 (max abs 0.031), final state cos 0.9999994 (max abs 0.0029) |
| first call (Triton JIT) | chunk 31 s, fused-recurrent 9 s |

`python/scripts/gpu_memcg_probe.sh 2`, filling 2 GiB with cudaMalloc:
- **MemAvailable dropped by 2.063 GiB**, so the memguard watchdog sees GPU memory on GB10.
- The user scope's memcg changed by only 0.004 GiB, so `MEMGUARD_SCOPE`'s MemoryMax does not
  bound GPU memory. This is the same as bonsai's GTT.
- The driver's free memory (`cudaMemGetInfo`) was 70.9 GiB while MemAvailable was 116.7 GiB. The
  driver does not count the reclaimable page cache as free. `capped_reservation` takes the minimum
  of the two, so on GB10 the driver's figure is what caps reservations.

**Full real-weights pytest on A** (job `pytest-real`, 2026-09-27 15:42–15:48 EDT): **145 passed,
0 skipped** in 194 s. This covers the fla 1.5B and rwkv-pip parity tests, the CLM reference with
Qwen3-8B plus the released head, the runtime parity traces in runs/parity_v5b, and the Stage C, D
and DAgger suites. The first run, at 15:33, failed one test:
- The service contract asserted bit-identical reads after restoring a checkpoint while the
  original and the restored agent were packed into ONE varlen ingest.
- Measured on A with a throwaway script:
  - the restored state digest equals the original's;
  - two separate single-sequence ingests give identical features (max |diff| 0.0);
  - the same two sequences packed together at different offsets differ by up to 2.0, i.e. 2 bf16
    ulps on features of magnitude up to 161.
- So fla on CUDA is not batch-invariant, where the ROCm build was. The test
  (`tests/memory_contract.py`) now asserts digest equality after the restore and continues each agent
  in its own ingest call.

`scripts/diag_fla_cache.py` on A reproduces the fla 0.5.2 varlen bug seen on gfx1151. In packs that
mix 1-token and longer sequences, the 1-token sequences' token-shift caches are wrong: cosine
-0.93 / -0.92 / NaN / 0.00 against a single-sequence run. All-1-token and all-≥2-token packs are
correct, with cosine 1.000. The length-class split in `FlaRwkv7Memory.ingest` / `hidden_batch` is
therefore needed on CUDA too, and stays.

**Batch position and the reported numbers.** Features computed at different packed offsets
differ by a few bf16 ulps on GB10. A previously checked fixed-order pair matched,
but the independent same-source GO#8C control below did not: fixed packing alone
does not establish cross-run determinism. Cross-host and cross-batching agreement
is measured, not assumed (step 3 below).

## GO#8A/B/C Stage C ingest-copy controls (gb10-node-2, 2026-10-04)

The protected TRAIN-only sample has 4,942 decisions. On the otherwise idle
gb10-node-2, A used frozen original `FlaRwkv7Memory.ingest`, B used the
clone-saving change, and C repeated the original on a warm host. All used the
same corpus, model, torch and runner with fresh feature stores:

| run | feature preparation | first 194 decisions |
|---|---:|---:|
| A, original | 430.475 s | 38.9 s |
| B, clone-saving | 139.487 s | 5.1 s |
| C, original-warm | 421.838 s | 36.7 s |

A/B matched all 11 fixed-pack state hashes and all 9,884 feature-cache blobs.
Yet A/C, despite identical original source and inputs, differed on 11/11 state
hashes and 7,637/9,884 feature blobs (cosine 0.9999476, max absolute
difference 5.5, no nonfinite values). **C failed the required independent
parity control.** Compiler/JIT cache paths were not isolated and the divergence
has no established cause. Neither the 430.475→139.487 s ratio nor the
139.487→421.838 s contrast supports a full-TRAIN speedup claim or attribution
to the removed clone.

The paired warm batch-64 full ingest took 605.644 ms (A) and 593.369 ms (B),
about 2% less in B: provisional same-host microbenchmark evidence only.
Avoiding one 12.1875 MiB device-state clone per nonempty agent is about
780 MiB of copy traffic at batch 64, not a measured wall-time or peak-memory
gain. The opt-in real-GPU regression passed once. Historical training and
selected weights were not replaced. Sealed raw bundles:

- `/workspace/rwkv-clm-data/linux-host-b/runs/coord/gpu-go8a-baseline-20261004`
- `/workspace/rwkv-clm-data/linux-host-b/runs/coord/gpu-go8b-candidate-20261004`
- `/workspace/rwkv-clm-data/linux-host-b/runs/coord/gpu-go8c-original-warm-20261004`

## GO#9 Stage C Qwen teacher bucketing rejected (gb10-node-2, 2026-10-04)

A protected one-model A1/B/A2 comparison on the same 4,942 TRAIN decisions
measured 928.049/625.345/928.231 s for original teacher packet order,
stable length buckets, then original again. B was 32.617% faster, but **failed
the predeclared numerical gate**. A1/A2 teacher state vectors, candidate logits
and probabilities were byte-identical. B changed reference choices and scores:

| packet template | top-1 flips | full-rank flips | max state difference | max logit difference | max probability difference |
|---|---:|---:|---:|---:|---:|
| structured_v2 | 13 | 38 | 0.007143 | 0.338 | 0.059 |
| prose_v3 | 6 | 16 | 0.005411 | 0.346 | 0.064 |

The batch-shape change caused unacceptable teacher-output drift despite the
wall-time reduction; the candidate was not promoted. The original
`train/teacher.py::reference_outputs` order and cache behavior remain in use,
and historical training and selected weights were not replaced. All three
fresh state/action stores and full raw evidence are retained in
`/workspace/rwkv-clm-data/linux-host-b/runs/coord/gpu-go9-teacher-bucketing-20261004/`;
`go9-a0a0-full-raw.tar.gz` SHA-256
`e9b497773abf4f527f1f68baf695a6b987861adcc2e8cda6e69fce51938f89c9`.
Global action-cache prefill was not tested or approved.

## Run plan

Every GPU step runs detached (`scripts/remote.sh job start`) under memguard, one model process at
a time per Spark. Use `MEMGUARD_MIN_AVAIL_GB=12`: about 10% of the host's memory, and above the
4 GiB default because one Qwen3-8B phase allocates about 16 GiB at a time. Wall times are
estimates [INFERENCE] from linux-host-a's measurements (gfx1151, ~32 TFLOP/s bf16), scaled by GB10's
3× matmul throughput. The RWKV read path is bound by latency and memory bandwidth (273 vs
256 GB/s), not FLOPs, so those steps are assumed to run at 1–1.5× linux-host-a's speed.

**A (gb10-node-3): DAgger path**

```sh
export REMOTE_HOST=gb10-node-3
# 0. inputs that live under runs/ (never synced): the runtime suite Stage C replays, the parity traces
# (plain ssh/rsync to gb10-node-3 needs the host key alias remote.sh uses)
E="ssh -o HostKeyAlias=192.0.2.12 -o BatchMode=yes"
$E gb10-node-3 'mkdir -p git/rwkv-clm/runs/suites git/rwkv-clm/runs/cross_host'
rsync -a -e "$E" runs/suites/random_s11_v2/ gb10-node-3:git/rwkv-clm/runs/suites/random_s11_v2/
rsync -a -e "$E" runs/parity_v5b/ gb10-node-3:git/rwkv-clm/runs/parity_v5b/
# 1. full real-weights pytest (after the model sha256 checks pass)
scripts/remote.sh job start pytest-real -- bash -c 'cd python && M=$PWD/../models/hf && \
  RWKV_CLM_TEST_FLA_MODEL=$M/fla-hub/RWKV7-G1j-1.5B-20260831 \
  RWKV_CLM_TEST_FLA_PTH=$M/BlinkDL/rwkv7-g1/rwkv7-g1j-1.5b-20260831-ctx16384.pth \
  RWKV_CLM_TEST_RWKV_PTH=$M/BlinkDL/rwkv7-g1/rwkv7-g1d-0.1b-20260129-ctx8192.pth \
  RWKV_CLM_TEST_CLM_HEAD=$M/Contrastive-LM/CLM-v0.1-8B/CLM_v0.1-8B.pt RWKV_CLM_TEST_QWEN=$M/Qwen/Qwen3-8B \
  uv run --extra cuda --frozen pytest -q -rs && \
  uv run --extra cuda --frozen python scripts/diag_fla_cache.py $M/fla-hub/RWKV7-G1j-1.5B-20260831'
# 2. Stage C v5 (about 45-60 min): generate (must reproduce data_sha256
#    e8c4ad5eb1352272861c0d54e0040417574a071fd92b9b0cb297ff041fb891d1), full prepare
#    (Qwen3 phase, then RWKV phase), train, bench, evaluate; no LoRA smoke
scripts/remote.sh job start stage-c-v5 -- bash -c 'cd python && \
  uv run --extra cuda --frozen python -m rwkv_clm_adapter.train.cli generate --config configs/gen_smoke_runtime.json \
    --out ../runs/stage_c/smoke_v5/episodes.jsonl && cd .. && \
  jq -r .data_sha256 runs/stage_c/smoke_v5/episodes.jsonl.manifest.json && \
  MEMGUARD_MIN_AVAIL_GB=12 SKIP_LORA=1 DATA=runs/stage_c/smoke_v5/episodes.jsonl OUT=runs/stage_c/smoke_v5 \
    CONFIG=python/configs/train_smoke.json BENCH_N=100 bash python/scripts/stage_c_pipeline.sh'
# 3. cross-host feature check against bonsai (read-only copy of bonsai's cache into a separate file)
mkdir -p runs/cross_host
rsync -a bonsai:git/rwkv-clm/runs/cache/features.sqlite runs/cross_host/bonsai-features.sqlite
rsync -a -e "$E" runs/cross_host/ gb10-node-3:git/rwkv-clm/runs/cross_host/
scripts/remote.sh run 'devenv shell -- bash -c "cd python && uv run --extra cuda --frozen python \
  scripts/compare_feature_caches.py ../runs/cache/features.sqlite ../runs/cross_host/bonsai-features.sqlite"'
# 4. Stage D smoke (about 25-35 min): pool + embed + warm + PPO + eval; its policy is what B needs
scripts/remote.sh job start stage-d-smoke -- bash -c 'MEMGUARD_MIN_AVAIL_GB=12 STAGE_C=runs/stage_c/smoke_v5 \
  OUT=runs/stage_d/smoke CONFIG=python/configs/stage_d_smoke.json bash python/scripts/stage_d_pipeline.sh'
# 5. DAgger (about 30-45 min): reuses the embedded pool; round-0 eval -> rounds 1..3 -> eval
scripts/remote.sh job start dagger-smoke -- bash -c 'MEMGUARD_MIN_AVAIL_GB=12 STAGE_C=runs/stage_c/smoke_v5 \
  POOL=runs/stage_d/smoke/pool OUT=runs/dagger/smoke CONFIG=python/configs/dagger_smoke.json \
  bash python/scripts/dagger_pipeline.sh'
scripts/remote.sh fetch runs/stage_c/smoke_v5/eval_test.json runs/stage_c/spark_v5/
scripts/remote.sh fetch runs/stage_d/smoke/eval.json runs/stage_d/spark_smoke/
scripts/remote.sh fetch runs/dagger/smoke/eval.json runs/dagger/spark_smoke/
```

Step 3's `features.sqlite` on A holds both variants for the same decisions as bonsai's 12,192 rows,
under identical keys: the memory revision names the weights, dtype, fla version and templates, not
the device.

**B (gb10-node-2): runtime evaluations and the aarch64 Rust build**

- The Rust build and tests are status's (aarch64).
- The reference runtime eval needs no trained artifact, so it can start as soon as B's models
  are verified, in parallel with A's steps 2–4.
- The hybrid runs need A's Stage C projection and Stage D policy.

```sh
export REMOTE_HOST=gb10-node-2
S="configs/eval/suite-v2/random-2026006078-n2.json configs/eval/suite-v2/random-2026006082-n2-dependent.json \
   configs/eval/suite-v2/random-2026006084-n3.json configs/eval/suite-v2/random-2026006087-n3-dependent.json"
# a. reference, 4 scenarios x 5 conditions (<= 1 h: 20 episodes x 180 s timeout at most)
scripts/remote.sh job start rt-reference -- bash -c "source python/scripts/pipeline_lib.sh && MEMGUARD_MIN_AVAIL_GB=12 \
  memguard env BACKEND=reference COMM=deterministic OUT=runs/stage_d/rt_reference TIMEOUT_MS=180000 SUITE='$S' \
  bash python/scripts/run_runtime_eval.sh"
# b. after A's step 4: copy the trained artifacts A -> B over the ConnectX link (tens of MB), run on A
#    (A's ~/.ssh/config alias dspark-worker = 10.44.0.2 with ~/.ssh/dspark-cluster), then hybrid + rules / + learned
REMOTE_HOST=gb10-node-3 scripts/remote.sh run 'ssh dspark-worker mkdir -p git/rwkv-clm/runs/stage_c/smoke_v5 \
  git/rwkv-clm/runs/stage_d/smoke/rl && \
  rsync -a runs/stage_c/smoke_v5/train dspark-worker:git/rwkv-clm/runs/stage_c/smoke_v5/ && \
  rsync -a runs/stage_d/smoke/rl/policy dspark-worker:git/rwkv-clm/runs/stage_d/smoke/rl/'
P=runs/stage_d/smoke/rl/policy/best
scripts/remote.sh job start rt-hybrid-rules -- bash -c "source python/scripts/pipeline_lib.sh && MEMGUARD_MIN_AVAIL_GB=12 \
  memguard env BACKEND=hybrid COMM=deterministic POLICY=$P OUT=runs/stage_d/rt_hybrid_rules TIMEOUT_MS=180000 \
  SUITE='$S' bash python/scripts/run_runtime_eval.sh"
scripts/remote.sh job start rt-hybrid-learned -- bash -c "source python/scripts/pipeline_lib.sh && MEMGUARD_MIN_AVAIL_GB=12 \
  memguard env BACKEND=hybrid COMM=learned POLICY=$P OUT=runs/stage_d/rt_hybrid_learned TIMEOUT_MS=180000 \
  SUITE='$S' bash python/scripts/run_runtime_eval.sh"
# c. the 3 demos (<= 10 min each)
scripts/remote.sh job start rt-demos -- bash -c "source python/scripts/pipeline_lib.sh && MEMGUARD_MIN_AVAIL_GB=12 && \
  memguard env BACKEND=reference OUT=runs/liveness/demo_reference bash python/scripts/run_runtime_demo.sh && \
  memguard env BACKEND=hybrid POLICY=$P COMM=deterministic OUT=runs/liveness/demo_hybrid_rules bash python/scripts/run_runtime_demo.sh && \
  memguard env BACKEND=hybrid POLICY=$P COMM=learned OUT=runs/liveness/demo_hybrid_learned bash python/scripts/run_runtime_demo.sh"
```

**Moving data between the Sparks.**
- Models: each Spark downloads its own copy from Hugging Face (74–92 MB/s, about 5 min for the
  22 GB set), verified by `scripts/fetch-models.sh`'s sha256 manifest. Nothing large moves between
  hosts.
- Trained artifacts: A → B is tens of MB (Stage C `train/`, the Stage D `rl/policy/`), copied by rsync on
  A over the ConnectX link: A's ssh alias `dspark-worker` (10.44.0.2, key ~/.ssh/dspark-cluster; A's
  default key is refused), RTT 0.4–0.7 ms.
- Caches (`runs/cache/*.sqlite`) are never copied into another host's cache. The adapter on B
  computes its own action vectors with its own Qwen3.

## Selected-learner RSI continuation: immutable, batched train probe

This is an evidence/rejection workflow, **not** permission to retrain or
replace `runs/coord/r2/best/bundle`. The completed example and its exact
hashes/gates are in [RESULTS.md](RESULTS.md#selected-learner-paired-train-continuation-and-fixed-pairwise-fit).

1. Pin the first 64 `train` entries of
   `runs/stage_d/smoke/pool/pool.jsonl` (SHA-256
   `a0afae6523400cfe42340c9f4f045bdf2f29f71497c4fcf56fed64735eb2bc1a`)
   and the original selected bundle JSON (SHA-256
   `5c2461cffcfbdc302b41606f441ba3aa03d5efb11b328215a97b15e47ed25731`).
   Preserve `runs/coord/rsi_next/on_policy_train/` from
   `runs/coord/rsi_next/on_policy_train.py`, including every original action,
   outcome, branch point and manifest. **Before** forcing any branch outcome,
   freeze `on_policy_train/fitcheck_split.json`: SHA-sort the 64 train UIDs,
   48 fit and 16 UID-disjoint train-check, with disjoint held-out seeds.
   Freeze the one-candidate hyperparameters and guards in
   `runs/coord/rsi_next/pairwise_plan.json`. Neither sealed data nor `test`
   pool rows/traces enter this ranking.
2. `learner_continuation.py` recaptures **full external World snapshots**,
   checking all 64 original trajectories. `capture_rwkv_states.py` separately
   archives the corresponding *incremental* OnlineFeatures/RWKV recurrent
   states and offsets: retokenizing full World streams from cold start does
   not reproduce the original actor. `paired_topology.py` restores both in
   the original `batch_worlds=16` trajectory, first checking native actions
   and complete outcomes, then each offered share/complete/defer arm.
   Check `learner_continuation/topology_plan.json`, `topology_parts/` and
   `branches.json`; keep background-changed UIDs because FLA packing can
   affect non-target episodes. Do not call these isolated single-world
   effects or count two branch steps of one episode as independent UIDs.
3. `analyze_paired.py` summarizes **train-only** arms. Only if fit UIDs
   contain a native-incorrect→alternative-correct root branch, use
   `capture_actor_features.py` to recapture exact candidate-order actor
   inputs, then `pairwise_fit.py` to run the frozen P-only 40-step fit.
   It uses train teacher/replay/focus rows, freezes the coordination head,
   RWKV and logit scale, and checks points from the 16 UID-disjoint
   train-check UIDs against **actual learner** labels. In the retained run,
   only 8 points from 4 of those UIDs had matched arms; just 4 points from
   2 UIDs had discriminative root-correct alternatives and contributed
   rank labels. The defer-only veto is vacuous when those labels contain
   none; never borrow the earlier rules-continuation exception. Do **not**
   call `CoordTrainer.run()` for this fit: its normal loop repeatedly
   validates and obtains test scores.
4. Only after `pairwise_candidate/train_check.json` passes, run
   `pairwise_validate.py` once on paired val's same 32 UIDs in both
   conditions. The predeclared multi gain ≥2, single no-net-loss,
   per-condition/replay/coordination guards, unrelated-rank drift and
   offline–simulator–served score parity all have to pass. A rejected
   checkpoint stays in `pairwise_candidate/checkpoints/`; do not package
   it, run Rust runtime on it, change the original bundle/fusion or use
   intermediate checkpoints/old test traces to select another candidate.

Before any GPU process on the shared gb10-node-3, check host MemAvailable
and CUDA free memory (at least 45 GiB and 35 GiB respectively), keep the
resident djev service running, do not start/stop/restart DeepSeek or any
other user service, and run only one model process
under `MEMGUARD_MIN_AVAIL_GB=12 GPU_BUDGET_GB=35`. For example, only
when the frozen sources are present and **no final paired report exists**:

```sh
E='ssh -o IdentitiesOnly=yes -i ~/.ssh/framework -o BatchMode=yes -o StrictHostKeyChecking=yes -o HostKeyAlias=192.0.2.12'
$E user@gb10-node-3 'free -g; cd ~/git/rwkv-clm &&
  NIX_CONFIG="min-free = 0" "$HOME/.local/bin/devenv" shell -- python/.venv/bin/python -c \
  "import torch; free,total=torch.cuda.mem_get_info(); print(free//(1<<30),total//(1<<30))"'
$E user@gb10-node-3 'set -euo pipefail; cd ~/git/rwkv-clm;
  test ! -e runs/coord/rsi_next/learner_continuation/branches.json;
  export NIX_CONFIG="min-free = 0" TMPDIR="$HOME/.cache/rwkv-clm-tmp" \
    MEMGUARD_MIN_AVAIL_GB=12 GPU_BUDGET_GB=35;
  source python/scripts/pipeline_lib.sh;
  memguard "$HOME/.local/bin/devenv" shell -- python/.venv/bin/python \
    runs/coord/rsi_next/paired_topology.py'
```

Use direct SSH and **selective**, checksum-verified `rsync -a --mkpath`
without `--delete` for source/artifact retention: gb10-node-3 primary,
`dspark-worker:rwkv-clm-data/gb10-node-3/...` replica, then linux-host-b fetch.
Do **not** use `scripts/remote.sh sync`, `run` or `job start` here: syncing
can delete the remote source tree. Existing evidence is immutable; scripts
refuse overwrites. Resume only missing paired-arm parts when no final
`branches.json` exists, rather than unconditionally rerunning the 36
native branches, fit or one-shot val.

### RSI round 3: independent actor packing and fresh held-out pool

The measured continuation is [RESULTS.md](RESULTS.md#independent-topology-rsi-round-3-fresh-validation-no-go-2026-09-30).
Do not overwrite or reinterpret either earlier RSI round. Under
`runs/coord/rsi_round3/`, `prepare.py` hashes the original pool and bundle,
parses only its first 256 TRAIN rows, selects the **192 unprobed** UIDs,
freezes the 144/48 SHA-sorted fit/check partition and one P-only step-40
checkpoint **before forced outcomes**. It generates a separate 64-UID VAL
pool from independent seed/config, explicitly rekeys the generator's reused
`val-i` labels to `rsi3-val-i`, updates and validates the pool manifest, and
checks seed/scenario-hash collisions by reconstructing fingerprints from
the previous pool *manifest/generator*, not previous held-out episode rows.
The 64 full scenarios and exact source hashes are frozen before fitting.

`source.py` logs every original action/outcome on those TRAIN UIDs;
`capture.py` reproduces every trajectory and archives both full open
World pendings and exact incremental OnlineFeatures/RWKV states/offsets.
`topology.py --diagnostic` fixes SHA-ranked eligible TRAIN UIDs in its
own immutable topology plan before counterfactual outcomes. Only after
its matched-native diagnostic passes does `--complete` compare every
offered share/complete/defer continuation from the same snapshot in an
independently repacked batch-16 cohort **and** a solo episode. A point is
usable only when both native actions/root outcomes match the original
and every forced action's root outcome matches across both topologies,
without an event cap. Preserve mismatches and all per-arm parts as
evidence. An unchanged World snapshot by itself is **not** an exact
RWKV actor restart, and one episode's two points are not two UIDs.

`fit.py` uses only stable discriminative fit labels, original teacher and
replay TRAIN rows, frozen RWKV/coordination head/logit scale and
P-only optimization. It takes no Stage D VAL score to select or stop
training. After the UID-disjoint TRAIN check passes, `embed_fresh.py`
adds only missing texts to the revisioned embedding cache; `fresh_eval.py`
performs **one** original-versus-fixed-checkpoint paired evaluation on
the newly generated 64 UIDs, both multi and matched single-agent.
The unchanged historical minimum mean multi improvement `2/32` becomes
the same **rate** `4/64` on this larger pool, alongside at least four
paired multi UID gains, zero multi and single UID losses, the fixed
Stage C/coordination/replay ranking guards and score-path parity
`≤0.0001`. All are vetoes, not hyperparameter search. The round-3
candidate passed TRAIN check and improved fresh multi, but **failed
single-agent non-regression**: mean root-correct fraction fell
0.609375→0.6015625 despite one UID gain and one loss, violating the
predeclared zero-loss guard. No bundle promotion or candidate Rust run
was permitted. Retain the original selected bundle/fusion. Treat
`rsi3-val-*` as selection-only from now on: neither train on its
per-episode outcomes nor reuse them to select another checkpoint.

For these GPU steps preflight gb10-node-3 at **MemAvailable ≥45 GiB and CUDA
free ≥35 GiB**, one own model process, `MEMGUARD_MIN_AVAIL_GB=12`,
`GPU_BUDGET_GB=35`, and a fresh output namespace. Leave resident djev
running; **do not start, stop or restart DeepSeek or any other user's
service**. Copy only named round-3 sources/results with direct SSH/rsync
without `--delete`; `scripts/remote.sh sync|run|job start` is unsafe for
the user's remote source tree.

To resume an interrupted linux-host-b warm-state copy, use
`runs/coord/rsi_round3_copy_state/resume.py` with its retained partial
file (or an already verified final archive after a later interruption).
It checks the frozen Spark archive SHA-256 and the exact
equal-length SHA-256 of both prefixes **before** any append, streams
only the remaining bytes into that file without truncation or a short
transfer deadline, and atomically installs it only after its full
size/SHA-256 match. It then selectively checksum-syncs the other
round-3 files (never `--delete`) and checks the entire 657-file tree.
RUNNING/COMPLETED/FAILED markers live in the sibling copy-state directory,
outside the registered tree. Register linux-host-b only after a complete
matching tree; a partial archive is not a verified replica.

### RSI round 4: protect original single-agent behavior, then stop at TRAIN veto

The [measured round-four result](RESULTS.md#rsi-round-4-frozen-single-agent-train-diagnostic-no-go-2026-09-30)
is **NO-GO before fit**. `runs/coord/rsi_round4/plan.py` froze the
original selected bundle/fusion, original Stage D source pool, global
192-fit/64-check UID split and one P-only 40-step recipe before any new
branch outcomes. The split preserves round 3's SHA partition for
`train-64..255` and SHA-splits `train-0..63` 48/16. The fresh 64-UID
`rsi4-val-*` scenarios/texts were generated from a new seed and category
weights, checked for seed/scenario collision against old generator and
manifest **metadata only**, and sealed without evaluating an episode.
Do not open the round-3 VAL per-UID outcomes, old Stage D VAL/TEST
episodes, or sealed-final episodes for this experiment.

`embed.py --phase train` encoded only missing original TRAIN
single-agent texts under the pinned action encoder/head.
`single_source.py` ran the original selected argmax learner on
`single_agent(scenario)`, with no interventions and communication
disabled, across all 256 original TRAIN UIDs. It retained one
originally successful and one failed-root learner decision per UID
where available rather than inferring a global kind bias.
`single_capture.py` reproduced every source outcome, action and
score, archiving the full open-pending World plus exact incremental
RWKV states/offsets for all 512 selected points.

`single_topology.py --diagnostic` froze SHA-ranked distinct-UID
batch-16 cohorts, exact offered action **indices** (including
duplicate kinds), and the first 16 fit UIDs **before** forced
continuations. A point was required to preserve the original World/
RWKV state and native action, score and root under independently
repacked batch-16 and solo resumes; each forced action's root had
to agree between topologies without event capping. The fixed ≥8/16
stable-UID floor failed **0/16**: native score drift exceeded the
predeclared `1e-3` tolerance in 31/32 paired native continuations,
and four native roots differed. These are real vetoes even though
all original action indices matched. Retain all native/forced branch
parts; **do not** loosen the frozen native score requirement after
seeing outcomes, run `--complete`, fit P, encode fresh VAL texts,
evaluate fresh VAL or test a rejected candidate in Rust.

The independent new VAL pool is **unconsumed**; it is not evidence for
selection and must not be treated as a measured gain or loss.
The original selected `runs/coord/r2/best/bundle` and pinned fusion
remain untouched. The full warm-state archive is verified on
gb10-node-3, gb10-node-2 and gb10-node-1; on each replica it lives under
`~/rwkv-clm-data/gb10-node-3/runs/coord/rsi_round4/`. linux-host-b keeps the
other 152 files, not the multi-GiB archive, and must not be counted as
a full replica. Direct selective SSH/rsync only; never invoke
`scripts/remote.sh sync|run|job start`, unload djev, or start/stop any
user's DeepSeek service.

### CPU-only helper-route residual: frozen TRAIN check rejected

The separate linux-host-b CPU run is
[recorded in RESULTS.md](RESULTS.md#separate-cpu-only-helper-route-train-fit-check-no-go-2026-10-05).
Its executable source and private artifacts live in
`runs/coord/rsi_route_20261005/` (directory mode 0700, files mode 0600).
The historical one-shot command was:

```sh
NIX_CONFIG='min-free = 0' TMPDIR="$HOME/.cache/rwkv-clm-tmp" \
  devenv shell -- python/.venv/bin/python runs/coord/rsi_route_20261005/fit.py
```

Do **not** rerun it in that directory: it refuses existing
`weights.safetensors`, `predictions.jsonl`, `train-check.json` and
`provenance.json`. `plan-v2.json` binds the source SHA, original bundle
and projection hashes, RSI3 original TRAIN pool, stable labels and
two-topology batch-16 actor captures. The SHA-salted 108/36 FIT/CHECK
split excludes the old 48 TRAIN-check UIDs and all previously consumed
heldout outcomes. Only `helper` residual parameters are fit; original
logit scale, projection, RWKV, head and bundle remain frozen. Every
discriminative root label is rechecked against both full branch-outcome
records (`outcome.roots`) and event-cap status, and candidate-order
features reproduce original logits before fitting. The first
`plan.json` invocation failed before model update on intentional
batch-16 filler overlap; v2 corrected only source selection, not the
split or gate.

The predeclared check required at least four distinct labelled CHECK
UIDs, two distinct UID gains, two point gains, zero root regressions,
original-logit error ≤`1e-4` and exact no-route/solo behavior. It
obtained four labelled UIDs and two repaired points **from one UID**
only. An additional report-guard cross-framework float exactness
mistake is explained in `solo-diagnostic.json`; the frozen NO-GO
remains immutable. The separately constructed
`eligible-train-cohort.json` inventories all 31 previously eligible
RSI3 TRAIN UIDs (50 points) from real original source episodes, with
complete arm hashes and historical TRAIN-fit/check usage tags.
This is not a new blind split or authorization to retrain/rerank the
rejected weights.

A fresh prospective validation requires a new lineage, new eligible
independent TRAIN labels/check rather than redrawing this exposed
check, and a newly generated and **predeclared** UID/seed-disjoint VAL
pool; neither RSI3's consumed `rsi3-val-*` nor RSI4's previously frozen
pool is silently substituted. Lock one checkpoint after TRAIN check,
then one paired original-versus-helper multi and matched solo pass,
including offline/served score parity and no-net-loss solo veto.
No such validation command is currently runnable: the independent lineage
below has FIT-only Qwen embeddings and 16 selected first-pending actor scores,
but failed its strict same-pending served/offline parity gate **before any
FIT branch roots, candidate weights, CHECK or new VAL pool**. linux-host-a is
offline. On reachable non-Spark Bonsai all five pinned Qwen3-8B shards and
seven selected-bundle files were SHA-256 verified; the real Qwen canary kept
at least 15.215 GiB MemAvailable under the ≥12-GiB external guard. The
earlier three-shard transfer is complete, not in progress. Validation and
FIT root capture remain vetoed until a separately frozen legitimate source
and TRAIN check; do not weaken or replay this scored parity gate.

### Independent next TRAIN source: FIT first-score parity veto (2026-10-06)

The **separate** `runs/coord/rsi_route_20261006/` source generator produced
256 new synthetic TRAIN episodes from seed `2026100601`, with the new
`rsi6-train-` UID namespace and a SHA-ranked, predeclared 192 FIT / 64 CHECK
UID split. See [RESULTS.md](RESULTS.md#independent-next-train-source-only-2026-10-06)
for the observed CPU execution and hashes. It reconstructed earlier Stage D
and RSI3/RSI4 pool recipes **from configs/manifests, not historical outcomes**,
and found zero seed or scenario-hash collisions. It enumerated 5,136 candidate
and context texts; the later Bonsai run encoded the **4,159 FIT-only** distinct
texts with Qwen, without opening CHECK scores or outcomes.
The separate pre-capture `train-plan.json` (SHA-256
`3cf81eba07d79b3ef8f03ed45af80c999ab89cd64c812cfdf3a39b106b1feb0e`)
binds that source and original bundle, fixes FIT-only optimization and a
one-time CHECK gate, and forbids collecting CHECK branches until candidate
weights are frozen. No training has been run under it.

The separate FIT-only [`fit_branches.py`](../runs/coord/rsi_route_20261006/fit_branches.py)
is pinned before model capture by [`fit-capture-plan.json`](../runs/coord/rsi_route_20261006/fit-capture-plan.json)
(SHA-256 `26600ae9340133f60c6590d0a529036350043e6e314a867c5b09ed61069d6659`;
source SHA-256 `65f1ed88ab61a0ce060ea5ee16ebaec9db28badf913c6f360a876ec0d6568ec8`).
Its CPU `inspect` opened 16 distinct FIT initial pendings across a 12-cohort
layout, round-tripped one open World by pickle, and enumerated its exact five
offered indices without resolving any pending. The first inspected pending was
**not** an eligible delegated-worker branch point. The GPU `capture`/`branch`
paths require the completed Qwen canary and a passing same-pending
`Service.op_score_hybrid` parity receipt before opening any FIT root outcome;
they have **not run**. There are no FIT branch labels or candidate weights,
and no CHECK actor scores/outcomes have been taken.

On Bonsai, the detached `capture-chain-v3` verified all five pinned Qwen
shards, then **failed before model load** because `fuser` was absent from the
devenv path; its old host probe had incorrectly treated command failure as an
idle GPU. Its failed marker and canary log remain preserved. The isolated
[`capture_chain_bonsai_v4.sh`](../runs/coord/rsi_route_20261006/capture_chain_bonsai_v4.sh)
(SHA-256 `b4baae19c8f3bb67399c2d6e383836668d900d107cd3e706f5468967d4e02324`)
pins native psmisc `fuser` (SHA-256
`d7bb626073957bd5f6908e94d6288382049f91de5a283b7280c275daa3fae8fa`)
and a fail-closed [probe wrapper](../runs/coord/rsi_route_20261006/tools-v4/fuser)
(SHA-256 `a494941017ec90b90d2d99e93b14f7e7a3766735db0b2e960efbf841754a30d3`)
inside devenv; unexpected native errors become explicit nonempty unsafe
results, including to unchanged Python canary/actor sources. V4 reverified
all five shard and seven selected-bundle file SHAs, and its real Qwen-only
canary receipt (SHA-256
`c9b8c6642ccd16f24f87f560b328ff5273599944b97561ee60a05683b2bfe201`)
measured minimum MemAvailable **15.215 GiB** under the external 12 GiB
memguard and peak GPU reserved **14.340 GiB** under its 18 GiB allocator
ceiling. The no-outcome preflight passed for 16 distinct FIT pendings.
V4 then encoded **4,159 FIT-only texts** without truncation (embed receipt
SHA-256 `0e561bb24087d4d0ac4413c711cc5b7cf76adc03581d701b27c29ba92443d15a`,
lowest step MemAvailable 17.0 GiB) and wrote 16 original batch16 first
pending scores (SHA-256
`0f5e2a41474a7b7e88b19fc090146e4d8a4b00947199eb2b2d71f7251a9824ae`).
The real same-pending `Service.op_score_hybrid` report (SHA-256
`98059e9476c3fbab3cbca34b69702a9b4c3dbb32ff6b49906f1e4737b669b8d3`)
matched all **16/16 original indices** and its maximum candidate-vector
error was `2.98e-8`, but RWKV feature errors were **1.0–4.0** and score
errors **0.0119–0.0554**, far above the frozen `1e-4` ceilings.
`capture-chain-v4.status` is terminal **NO_GO at parity (exit 79)**, not
parity GO. No original FIT trajectory, forced-root branch, CHECK capture,
FIT checkpoint or validation was launched. The scored source and plans
must not be changed or this parity report replayed to select a winner.

The original strict-all-point CPU FIT **v1**
[`fit_route.py`](../runs/coord/rsi_route_20261006/fit_route.py)
remains byte-for-byte preserved and pinned by
[`fit-route-plan.json`](../runs/coord/rsi_route_20261006/fit-route-plan.json)
(plan SHA-256 `3fc31753ab5b232da95709b3bcfe7f7707bd6c164bff7c9090abeb48737ad510`;
source SHA-256 `968e3b3c0afe722b24272774196b5cf7984100ce5a8df9c5c5c2f9182a510be5`).
It rejects FIT if even one branch point is unstable or capped. The independent
**v2** [`fit_route_v2.py`](../runs/coord/rsi_route_20261006/fit_route_v2.py)
is pinned by [`fit-route-plan-v2.json`](../runs/coord/rsi_route_20261006/fit-route-plan-v2.json)
(source SHA-256 `c900e5b148390bfbf2232b62d0bed374df576439eb0fe685eb43122d695c7bf4`;
plan SHA-256 `fa0c0193aab03552bc5cd1057a6114ced4a4e25ae74520f38c6761429193d3cb`).
It audits **every** exact-index batch16/solo native/forced root pair and
reason-codes every unstable/capped point, excluding those points from its
helper-only rank-8 optimizer and one-time CHECK. Exclusion is determined only
by native drift, forced-topology disagreement or event caps, **not** candidate
winner/gain; the frozen v1 optimizer, projection/logit scale and minimum
discriminative UID gates remain bound. CHECK data cannot be opened before a
source-bound v2 FIT weights SHA and freeze receipt. An **in-memory synthetic**
CPU smoke moved the selected argmax from duplicate-kind index 0 to index 1,
verified same-Torch no-route logits bit-exact, and exercised paired-stable
retention versus capped/topology-disagreeing reason-coded attrition.
The actual v2 FIT fails closed at missing `fit-branch-plan.json`/FIT labels,
and CHECK fails closed at missing `fit_route_v2/fit-freeze.json`; neither
command wrote a training artifact. These smokes are **not** an actor fit,
CHECK evaluation or prospective validation result.

This is **FIT first-score capture with parity NO-GO**, not original source
trajectory/branch capture or training GO: the new 16 FIT selected score-time
RWKV features and Qwen candidate vectors exist, but there are no independently
stable complete batch-16/solo forced-branch root labels, no fitted route
residual and no CHECK evaluation. The selected bundle remains untouched; historical
RSI3 TRAIN/VAL/TEST labels, GO8/GO11 feature caches and v8 invalid labels
must not be substituted. A separate prospective run must establish safe
model-host capacity and pinned assets in a **new separately frozen lineage**,
prove same-pending score parity before any FIT branch roots, freeze and enforce
its branch/fit gate before exposing CHECK outcomes, then fit against FIT
alone. Do not promote or evaluate heldout without a legitimate TRAIN-CHECK GO.

### Independent serial-source TRAIN: parity GO, original FIT source frozen (rsi7 tag; run 2026-10-06)

The prior packed v4 scored source and parity failure remain immutable. The
separate [`rsi_route_20261007`](../runs/coord/rsi_route_20261007/) generator
produced 256 synthetic episodes from seed `2026100701` and UID prefix
`rsi7-train-`, with a SHA-ranked **192 FIT / 64 CHECK** split and zero
prior seed or scenario-hash collisions. Its source pool SHA-256 is
`aa638f6592b91b7505cc670083a9cc6f20480e05ee24558826ec22b4495826fe`;
source and TRAIN plan SHA-256s are
`07eb855741152db753bdf88a1428b704b4c5e58a11f4cdc9493b089dc62a3d51`
and `06f04cac824b310db673dc40f0941e4d296a2c7c713d29bed843d30206af0e2e`.
The independently pinned singleton actor calls FLA ingest/read and the
selected action/communication head one agent at a time, but retains the
actual batch16 World scheduling, warm incremental states and exact offered
candidate indices. These are **new serial-source decisions**, not the
earlier packed decisions with their gate changed. The score plan
[`score-capture-plan.json`](../runs/coord/rsi_route_20261007/score-capture-plan.json)
(SHA-256 `c0464c724a3a4de1af9097fef520ad3eebe930b41e6b1d075562ee2227f13cc2`)
pins both actor sources, 26 exact runtime modules and the original
selected bundle before scoring.

On pinned AC-powered Bonsai, with native fail-closed `fuser`, otherwise
idle GPU and an external ≥12 GiB MemAvailable guard, the FIT-only Qwen
prehead store encoded **4,221** source candidate/communication texts
(receipt SHA-256
`f6c2bf9628d33f67ecdbddcc0fd91310898fd076f3a6cc2dbbbb2c971283d496`).
The actual 16-pending `Service.op_score_hybrid` comparison against those
new singleton actor scores returned **16/16** matching original indices,
maximum feature error `0`, candidate-vector error `2.9802322387695312e-8`
and logit error `2.6226043701171875e-6`, all within the predeclared
`1e-4` ceilings. The parity receipt SHA-256 is
`03c1054bbea62308022541d611f555ec4a570b09640c162af2dfeb1c85cead1a`
and first-chain marker SHA-256 is
`7c8aca151c5d4118717a88b5237167da7bcbec725364eb3b0dfc57395dadfed3`.
These are numeric comparisons: the parity script re-reads served
features/vectors after scoring, not literal capture of the same forward
tensors.

The subsequent v1 original FIT capture failed **before World continuation
or any source/root archive**: its `SerialRolloutEngine` passed `timer=None`
and `RolloutEngine.run()` raised on `self.timer("wall")`. The old v1 source
and failed marker (SHA-256
`d4ba8435b4d87fe377ff8e36f5091ae30256667fe1e11129ff5e0a074ee1f755`)
remain unchanged. A separately versioned
[`fit_branches_v2.py`](../runs/coord/rsi_route_20261007/fit_branches_v2.py)
passes `Timer()` explicitly and binds the old failure, old source,
same FIT parity and unchanged score plan in
[`fit-capture-plan-v2.json`](../runs/coord/rsi_route_20261007/fit-capture-plan-v2.json)
(SHA-256 `eade1bb758bf384ad7328d2a91202d2f109bd7f044fea21d522260da96ec46f5`).
The actual no-model `SerialRolloutEngine.run([])` pre-World smoke passed;
the guarded v2 original **FIT batch00** finished all 16 episodes and
recorded nine eligible source points in its immutable archive (SHA-256
`8d20797ac5105e2935ed27a045057c1e1e975029d48e6a46a4e5d3b86ebc1dda`),
with a lowest observed step MemAvailable of 28.0 GiB. There were no
forced-root or CHECK artifacts at that terminal boundary. The separate
v2 [`fit_route_v2.py`](../runs/coord/rsi_route_20261007/fit_route_v2.py)
and [`fit-route-plan-v2.json`](../runs/coord/rsi_route_20261007/fit-route-plan-v2.json)
pin the v2 capture source and v2 plan before any **forced paired-branch**
labels. They retain the original bundle and helper-only rank-8 FIT
optimizer/gates, and do not read CHECK in FIT. Remaining original FIT
cohorts were subsequently archived **without** forced roots under the
guarded v2 chain: all 12 original archives, 83 eligible FIT points and
six distinct-UID batch16 cohorts are bound by
[`fit-branch-plan.json`](../runs/coord/rsi_route_20261007/fit-branch-plan.json)
(SHA-256 `9a702e9748465073a89565fc06aff2246ebb75b753d9b138bb88706e02a85e19`).
The source-chain terminal marker SHA-256 is
`cc4474704e30603c7029e9b420cba5ae0468c08848499b1b9dcc1035fa3ecf86`.
The separate [`fit_branches_v4.py`](../runs/coord/rsi_route_20261007/fit_branches_v4.py)
and [`fit-branch-protocol-v4.json`](../runs/coord/rsi_route_20261007/fit-branch-protocol-v4.json)
(SHA-256 `1cb17050da492b92b7fabcdb8657bdcd1e1903bd8558a80578e334ab0c635521`
and `b64d09e7713841215de6b9b40d37978dbfaf751dbfdacce2bcf4b67060179341`)
require every native batch16 member and solo target to match **that member's
own original saved** chosen index, declared-root correctness and event cap.
Each native mismatch writes a terminal NO_GO receipt before any forced arm;
an original or native event cap also vetoes an incomplete declared root.
Otherwise all 166 native arm receipts must be SHA-bound in one global GO
before any of the 332 planned exact-index forced batch16/solo arms. Every
forced batch16 arm retains all 16 rows, comparing the 15 non-target
members' own declared roots/caps and choices with the original source
**and** matched native. A forced root loss
from either baseline, cap or chosen-index drift vetoes FIT globally, not
merely the target's training label. This checks each source-declared root,
**not** all roots in an episode or whole-episode no-loss.
Bonsai observed all **166** native receipts, native-fidelity SHA-256 prefix
`059e95f1`, zero source-native drifts,
`FIT_V4_NATIVE_ALL_DECLARED_ROOTS_GO`, and
`freeze-all-native-before-forced` exit zero. The forced-root terminal then
reported `status=COMPLETE phase=FIT_V4_DECLARED_ROOT_LABELS_FROZEN attempt=1 exit=0`.
All 83 points are stable, with exactly 20 distinct discriminative FIT UIDs.
The labels SHA-256 is
`710944f225c11a4e500430bdf39029685db865369c0324895f1f1114f7179d56`;
the spillover-audit SHA-256 is
`11005b2a348a8c9f3588fca937c1d544450324a033a68de0d751eb4c797282a8`,
with zero non-target root regressions, new caps or own-actor drifts. This
is root-label GO, not by itself trained-helper or CHECK GO.
The separate [`fit_route_v4.py`](../runs/coord/rsi_route_20261007/fit_route_v4.py)
and [`fit-route-plan-v4.json`](../runs/coord/rsi_route_20261007/fit-route-plan-v4.json)
(SHA-256 `a81f2582b1aff85b739f40ad2752bce1b2d02ba4ff609edcb02d01b12aab0f64`
and `f27e3e1be211c30a21847bd028f5ab42d2d2d4c5b50eb501e7d69cfecf02f7e9`)
pin the same rank-8 FIT-only optimizer and reject training absent native
GO, forced no-spillover GO, 20 discriminative FIT UIDs and the complete
source/branch SHA census. These v4 sources/plans were staged on Bonsai
before native or forced v4 roots; v3 pre-arm versions remain historical.
The separately staged, **unrun**
[`fit_train_after_roots_bonsai_v5.sh`](../runs/coord/rsi_route_20261007/fit_train_after_roots_bonsai_v5.sh)
(SHA-256 `36758c749861c1d1a23a023b6830814c2672a4d4938da00ebe5e0c0e4cf37846`)
would have waited on the root runner's exact lock, but the earlier original
root-lock waiter had already launched the substantive v4 trainer once.
The FIT log SHA-256 is
`5e1bd45fbbcefbe3f8d62398b6714b67e323df32452dbbb80469b39607c86d29`;
FIT-only weights SHA-256
`11ab4b77a493c6261c4656aa321115fe64af3cc24433bea6dedfbc750231e5a0`
and freeze SHA-256
`6dfe5b05c5c4516952af12a1c651d00c075ce6b23732fdd17627c51c06094432`
were written. Nevertheless the **actual v4 wrapper terminal is FAILED**, not
COMPLETE: [`fit-train-v4.status`](../runs/coord/rsi_route_20261007/bonsai_receipts/fit-train-v4.status)
(SHA-256 `001249879642bf4554dd2fa88e4dccea3dc09ad8bf04a1aa8385d185ecf4a3f2`)
contains these exact lines:

```text
status=FIT_V4_NATIVE_AND_FORCED_SOURCE_GO roots_marker_sha256=61aee25820afacd7e5f19c0fba11d35815f92c25e056c68f20745f2517b44a52 native_sha256=059e95f133666b0587a9056ea3716b28a986ff2b69837722025c0b2a75ca0fd8 audit_sha256=11005b2a348a8c9f3588fca937c1d544450324a033a68de0d751eb4c797282a8 fit_plan_sha256=f27e3e1be211c30a21847bd028f5ab42d2d2d4c5b50eb501e7d69cfecf02f7e9
phase=fit-source-bound-native-and-forced exit=0 log_sha256=5e1bd45fbbcefbe3f8d62398b6714b67e323df32452dbbb80469b39607c86d29
status=FAILED phase=fit-source-bound-native-and-forced exit=0
```

The wrapper did not record its post-freeze validator; its exact historical
exit trigger was not logged. We did not modify v4 files, rerun the optimizer
or silently treat the frozen files as v4 wrapper GO.

The separate, versioned
[`fit_train_attest_bonsai_v5.py`](../runs/coord/rsi_route_20261007/fit_train_attest_bonsai_v5.py)
(SHA-256 `58dfbd71ae2525f5f0142f20f290912127567703d244b6df93f049ea903de047`)
re-executed the source-bound FIT validator under the same pinned private
adapter and external ≥12-GiB memory guard. It read, rather than trained on
or changed, the 12 original archives, all 498 full-cohort/solo exact-index
arms, zero-drift native and no-spillover audits, 83 stable FIT labels and
the frozen weights/attrition; it pinned original v4 FAILED marker/log,
source/plan/root/labels/weights/freeze SHA-256s and held both free FIT
process locks throughout. Its independent
[`fit-train-attestation-v5.json`](../runs/coord/rsi_route_20261007/bonsai_receipts/fit-train-attestation-v5.json)
(SHA-256 `2562804dd5f0b4c3fe17ed6061ee17b9edd317a3e253fc1dd04f8ad9d8dd0c95`)
reports `FIT_V5_READ_ONLY_SOURCE_BOUND_ATTESTATION_GO`,
`EMBARGOED_NO_CHECK_ARCHIVES_OPENED`, 20 distinct discriminative FIT UIDs,
zero excluded, and `optimizer_rerun: false`. CHECK gate release requires
**both** the immutable v4 FAILED marker and this independent v5 GO, free
FIT locks, and a clean CHECK namespace before plan authoring. The
independent reviewer admitted strict gate source SHA-256
`c08d7bc2d6d6655a5119bb0aa066dc7b863c4608f576ab270d1fb886c728a024`
after a guarded real 498-arm positive and 13 forged/namespace negatives.
The explicit Bonsai `release(before_check=True)` then stamped
[`check-plan-v4.json`](../runs/coord/rsi_route_20261007/check-plan-v4.json)
(SHA-256 `ea106e023b4f46f11f5575c76610420900a2a99e79e77713064bb7defbf04ae3`),
binding both v4 FAILED and v5 GO before any CHECK actor/root capture. The
guarded one-time CHECK original→native→forced→evaluate runner was launched;
neither plan creation nor a launched CHECK proves a CHECK result, heldout
GO, or promotion.

**Bonsai CHECK is UNKNOWN, not NO_GO (2026-10-06).** The last reported
successful runner phase was `native-p0010` with `exit=0`; its observation
time was not retained. No terminal CHECK marker, frozen
`check-branch-plan-v5.json`, exact target/arm census, or CHECK result was
retrieved. At 12:57:48 UTC, Bonsai's tailnet node was Offline with
`LastSeen=12:50:00.1Z`; direct SSH timed out. A bounded Tailscale ping
also had no reply. The documented LAN fallback, 192.168.1.36 through
workstation-host with the pinned `bonsai` host key, first timed out at the
SSH banner and then returned `No route to host` by 13:04:33 UTC;
desktop ping received 0/2 replies despite a briefly reachable ARP entry,
and `bonsai.local` did not resolve within six seconds. We did not touch
the one-shot runner, infer its remote state, open heldout, or change the
original selected bundle. The immutable FIT weights SHA-256
`11ab4b77a493c6261c4656aa321115fe64af3cc24433bea6dedfbc750231e5a0`,
historical v4 **FAILED** wrapper and separate v5 read-only attestation
**GO** remain distinct. Network/physical access must return before reading
the CHECK marker, process lock, branch-plan and receipts; any continuation
still requires the genuine terminal CHECK result and free Bonsai GPU.
At 14:46:16 UTC the tailnet still reported Bonsai Offline, with
`LastSeen=14:00:24.1Z` rather than the earlier 12:50 timestamp; pinned
LAN SSH still returned `No route to host`. No CHECK state was inferred
from that transient contact.

After reconnection on 2026-10-07, the original
[`check-train-v5.status`](../runs/coord/rsi_route_20261007/bonsai_receipts/check-train-v5.status)
(SHA-256 `a00759049d297c8e1578d2066a31d14b2bffd94c2fcdeb27e2270935190457f3`)
was read, not rewritten: terminal `FAILED phase=native-p0017 attempt=1
exit=141`, following `native-p0016 exit=0`. Frozen
[`check-branch-plan-v5.json`](../runs/coord/rsi_route_20261007/bonsai_receipts/check-branch-plan-v5.json)
SHA-256 `3875077b1ed766e1088350623112a43d35797861b86adb3f98c6dfb70ccfdcec`
declares 39 targets with exact offered indices `[0,1,2]` each, 78
native batch16/solo arms and 156 forced alternative arms. Seventeen
successful native phases produced exactly 34 receipts hash-matched to
their SHA-bound phase-log metadata; no p0017 log/arm or CHECK
native-finalize, forced-audit, result or heldout artifacts exist. Two
client SSH sessions closed at 2026-10-06 13:22:24 UTC, while p0016
continued to write its arm/log until 13:26:42 and the FAILED marker
was last modified at 13:27:12. A prephase SSH/SIGPIPE interruption is
supported [INFERENCE]; this is **not** a measured CHECK NO_GO or GO.
The old failed marker/log stay immutable. The separately versioned
attempt02 plan uses FIT-first CPU-only SHA validation of the original
34 arms, with original all-native/forced gates unchanged and no new
cohort, labels, optimizer, or threshold selection. Its proposed
`nohup setsid` launcher was proved with a detached CPU-only delayed
canary after SSH disconnect; no Bonsai GPU continuation may launch
before independent exact-byte method GO. The untouched selected
bundle and conditional heldout remain sealed.
Versioned v6 plan SHA-256
`89b8bb5f73e69a3b713a87753ec9724696dca2321307b3448f7a7d59b81e7e6a`
was rejected for stale runner/bootstrap pins; v7 plan SHA-256
`bba7ecbf4ac83a92915c4bdb714928f8829fa4e1bea700e70aebffce8986d281`
received independent **NO_GO** because its global shell noclobber broke
the original memguard low-water monitor. Neither started a GPU job or
received a method GO receipt. The separate v8 candidate leaves shared
`python/scripts/pipeline_lib.sh` unchanged (SHA-256
`1fdb91c543603b60076080db2b48ddf2811b741f16fb75203ff0d06531a78fcc`),
verifies it before sourcing, scopes noclobber to exclusive artifact
creation, and calls memguard directly for process-group signal forwarding.
Before immutable plan authoring, CPU-only FIT-first metadata proved the
34-arm SHA checkpoint; an in-memory wrong native arm SHA was rejected.
The unchanged watchdog logged its low-water mark and killed a CPU child
at a forced high threshold with exit 76. None of this opens an arm
outcome, decides CHECK, or unseals heldout.
The immutable [v8 CPU-only plan](../runs/coord/rsi_route_20261007/check-resume-plan-v8.json)
SHA-256 `a3c6cbaccf9edbaf5f2d1722185d3886208d2387ab899362021e20a18b3d2a5e`
pins unchanged helper SHA-256 above, source
`cb33af434385288426276490a5aa8ba727b644a0b0ce0888c72eed33fdd64507`,
runner `4018ad2b207028f3c6f1d4101e6086f3841c179854a8bf32bb503107550a6b38`,
launcher `3e111d1ef86eaf646e329ed69031103c0c9fba02fe35b0f4a8ef5264edfa3519`,
original failed marker, branch plan and 34 native receipt SHAs.
The single CPU author exited zero; independent exact-byte method GO
was subsequently recorded in the reviewer-authored
[v8 method receipt](../runs/coord/rsi_route_20261007/check-resume-method-audit-v8.json)
(SHA-256 `7cfebfa93539fcda45992f77010808a23f1553caf00ed71bc6703df5dbf33f00`).
The independent reviewer confirmed both shell files executable
`0755` without byte changes, repeated CPU-only positive and targeted
native-SHA negative, proved actual direct-runner invalid-argument
startup inside a detached delayed CPU canary, and passed source
`reviewed()` under memguard. This is **method GO, not CHECK GO**:
the user subsequently approved the exact same v8 recovery only.
The one detached launcher passed point-of-risk source SHA, AC, idle
GPU, free original lock and memory guards, repeated CPU preflight of
34 saved native arms, and started actor PID `1925802` with next
native ordinal 17. No terminal CHECK result or heldout result exists.
Its first `validate-only attempt=2 exit=0` phase log SHA-256
`afca66f4fedf23be628f3ac6a411aa34aa7c2617f12ca009c60d12a1d8eb5186`
matched the source-bound v8 marker; the first new native p0017 is
monitored separately, not inferred from this retained-arm check. The
actual `native-p0017 attempt=2 exit=0` phase log SHA-256
`7657d0258498d1a7c8b34c6dfc6cf183d16c6ca4833f84d907633bcd44455be7`
matches the marker, and its original target
`["rsi7-train-109",1]` generated batch16 and solo native receipts
SHA-256 `566d37b94b054058f9b54030173cea85887acd1795245617a0b66b23d086354e`
and `ecf1355f10f07633de093131c3cc3e3d6160d11f692ef6845e6019943919d42a`,
respectively. Neither a global native-fidelity nor a final CHECK
verdict follows from this first successful new phase.
The later original `native-gate attempt=2 exit=0` phase log SHA-256
`aa666a65607fd1790b06c91dc1f3d9ac137910616ac17995d0fcaa79bb711966`
matched the v8 marker. Its immutable native-fidelity receipt SHA-256
`8aa4aacc4b3bfcdcb0dd3a7e8f9a881da8984f3d1b35ffb8df13143c102997c8`
reports `CHECK_V5_NATIVE_ALL_DECLARED_ROOTS_GO`, **78/78**
batch16/solo native arms and zero source drift after all 22 new
p0017–p0038 phases; this is only the pre-forcing global source
gate, not a final CHECK verdict. Host AC remained online and
MemAvailable was 36,240,088 KiB at that gate.
After all 39 forced-index phases, original finalize and one-time
evaluation exited zero, independent source audit confirmed 66 exact
attempt02 phase hashes, native/forced source gates and the terminal
`COMPLETE` marker SHA-256
`d9a4b40388e5ef0ab17dbe9e422bed8b068eca1ff72ec09b107fbc1ec346c950`.
Original spillover audit SHA-256
`330327e212b103522cad6af8452839b56067f774bcb7880b290a830c6bc18b27`
has zero non-target root/cap/actor regressions across 234 arms. The
one-time TRAIN CHECK report SHA-256
`f1d3bb48fbcc0f18d6bfbb822ec4c73700dc0059d024612061aee5d27b639170`
reports research **CHECK GO** (39 stable/0 excluded points, 8
discriminative UIDs, 5 gain UIDs/8 gain points, zero root regressions,
original-logit maximum error `1.017749309539795e-05`, bit-exact
no-route). This does not overwrite the original TRAIN CHECK v5 FAILED
marker or admit the original heldout-v1 gate. At this v8 CHECK GO
boundary, no heldout payload had yet been opened; a separate versioned
gate and independent audit binding the immutable failure and v8
success, plus exact approval, were required for heldout execution.
The later approved v5 attempt, which opened Fresh64 data and failed on
its actor-view contract, is recorded below.

CHECK's 2,044 texts include 845 absent from the FIT store: a separate
CHECK-only embedding is required after a valid FIT weights/freeze pair,
not a fallback to the FIT cache. The frozen shared `score_cache.source()`
first parsed all 256 FIT+CHECK scenario entries and their combined
`train_source/texts.json` inventory through `Pool.load()`/`Pool.texts()`;
`split_texts("fit")` then filtered by FIT UID before Qwen encoding, original
actor scoring, branches and FIT training. Thus CHECK scenario/text metadata
**was opened**, contrary to shorthand in the immutable v4 branch protocol
and source docstring. The exact frozen `train-plan.json` embargo prohibits
CHECK **actor capture, root capture and outcomes** until FIT-only weights
and fit-freeze SHA-256s exist, not shared source metadata. The SHA-bound
[`fit-source-text-audit-v1.json`](../runs/coord/rsi_route_20261007/fit-source-text-audit-v1.json)
records this distinction without changing any scored source or branch
receipt. No CHECK actor/root evaluation, heldout, Spark or promotion follows
from FIT parity GO or this original cohort.

### Conditional Bonsai Fresh64 heldout: v4 import and v5 actor-view stop (rsi7; 2026-10-08)

The rsi7 v8 CHECK marker SHA-256
`d9a4b40388e5ef0ab17dbe9e422bed8b068eca1ff72ec09b107fbc1ec346c950`
and CHECK GO report SHA-256
`f1d3bb48fbcc0f18d6bfbb822ec4c73700dc0059d024612061aee5d27b639170`
remain separate from the conditional fresh heldout. Seed `2026100702`,
count 64, UID prefix `rsi7-heldout-`, selected bundle SHA-256
`5c2461cffcfbdc302b41606f441ba3aa03d5efb11b328215a97b15e47ed25731`
and gates never changed. The r4 v2 launch failed before a marker
(`heldout-v2-console.log` SHA-256
`3d247b6bb44af4887f4159b81592c636e9e79f64cf33db1964395b067f7d6872`);
r5 v3 was rejected on CPU before launch (release plan SHA-256
`1c5157567bf681bf0f07d1be9cfe1adce5e1517e3d27a7d4825b50540ff478b7`);
r6 v4 received CPU-only release gate proof (SHA-256
`703c1ed4d6a38b90ca59b532382f324ab92284d9105f6e9da4d088cb34d74a92`)
and independent technical method GO (SHA-256
`7175c33e188aec74fd8e31ab62f0e9233c828efd9077875192ac502e1faf6bd2`).
The v4 CPU proof did **not** import the complete heldout actor under the
pinned private Bonsai runtime.

The separately approved v4 runner then wrote a source-bound marker;
[`heldout-v4.status`](../runs/coord/rsi_route_20261007/heldout-v4.status)
SHA-256 `bb10e85c4c26667c69b3345b42c613aae49411d023b22ff65241e10340027e78`
ended `FAILED phase=freeze exit=1`.
[`heldout-v4-freeze.log`](../runs/coord/rsi_route_20261007/heldout-v4-freeze.log)
SHA-256 `cd5e5e1512ec0e409a095ae9d903535f6464ffed3f9258906621caaa43cfc7e2`
traces to `heldout_v4.py:37`: `rwkv_clm_adapter.train.coop.bundles`
cannot load because the pinned private adapter has no `train/coop/`.
Host modules cannot be borrowed across the source boundary. The actor
failed at import, before `freeze()`, so it wrote **no pool, plan,
embeddings, candidate, original/fixed evaluation or heldout result**.
The v4 console SHA-256 is
`2465f382006b64f37002f7d6870632c74726a0489784520a7bc2607080613871`.
Keep the failed artifacts and all prior plans immutable. Any new
version needs a pinned-private actor import closure proved CPU-only before
release, independent technical GO and a **new exact approval** before
GPU; v4 approval does not authorize a retry. No result is promoted.

The separate v5 r7 correction uses a versioned run-local candidate
derivation module (the original seven-file copy/provenance/verification
contract, backed by the pinned private adapter), **not** a host-package
fallback or a mutation of the private runtime. The pinned private DAgger
evaluation module already exists and is retained. The v5 actor imports
only after FIT release; its freeze, embed and evaluate paths each
authorize the exact reviewed method and director-approved plan before
heldout data. Before any v5 status marker, the launcher/runner must
authorize under CPU memguard, actually import the entire actor and helper
under the pinned private adapter, and reject any adapter module resolved
outside that tree. The Bonsai CPU probe confirmed the absent old `coop`
module and the corrected actor-import closure (59 private adapter
modules, no Fresh64 namespace). The one-time r7 source-only plan
[`heldout-v5-release-plan-r7.json`](../runs/coord/rsi_route_20261007/heldout-v5-release-plan-r7.json)
SHA-256 `4218e22e4ebc9bc1c3033a40c1aa20f83aa35d2d42da32bffb7ead332b09c0f4`
was authored **after** that CPU proof, pins the failed v4 marker/log/console
and all 234 CHECK arms, and leaves seed, count, UID prefix, selected
bundle and gates unchanged. The byte-identical local/Bonsai
[`heldout-v5-cpu-proof-r7.json`](../runs/coord/rsi_route_20261007/heldout-v5-cpu-proof-r7.json)
SHA-256 `03c44eb8a639aad49a2350d38325c6c10e8edf26b803c299f905a903a57097f5`
also records exact-plan CPU preflight plus full actor reimport, and
expected rejection of an **in-memory** wrong failed-v4 status SHA,
without touching historical files. The independent reviewer separately
repeated the complete pinned-private actor/helper import on Bonsai
(59 private adapter modules, no new heldout namespace) and authored
[`heldout-v5-method-audit.json`](../runs/coord/rsi_route_20261007/heldout-v5-method-audit.json)
SHA-256 `3a2908d095c56210767b135e6e303da2283d0831836e9054e6d7d1dab9b3c2a1`.
The receipt equals the release gate's exact `method_fields`, binding r7
source/plan/helper and the failed v4 status/log/console. At this point
it was **independent technical method GO only**, not Main approval or
heldout evidence.

Following separate exact v5/r7 approval, the one Bonsai runner wrote
[`heldout-v5.status`](../runs/coord/rsi_route_20261007/heldout-v5.status)
SHA-256 `5d7365117fb0d8593762af95bdd29ddbad0e99f6863aa4a5c9a4e78e394360a5`.
Its premarker CPU actor import succeeded. The source-bound freeze phase
exited zero ([`heldout-v5-freeze.log`](../runs/coord/rsi_route_20261007/heldout-v5-freeze.log)
SHA-256
`3a66c16545d2b2fa77ced8583e3ebb94a75f032af230746ba2955886cbd7d351`),
creating the immutable 64-UID
[`heldout-v5-plan.json`](../runs/coord/rsi_route_20261007/heldout-v5-plan.json)
SHA-256
`501babf75cfe4c747421900f6fa164568924a7f98599636e17be63deea34578e`
(frozen `heldout_v5_pool/pool.jsonl` SHA-256
`3e35445d32a9c02113419d66dba539e6ad6db0d5f9856dc50bb178d2d71f2a1b`);
the embedding phase also exited zero
([`heldout-v5-embed.log`](../runs/coord/rsi_route_20261007/heldout-v5-embed.log)
SHA-256
`ed6e441cf8c89c437791c6e58368bf3929999689ab1adf7e278640c5c0bdc02e`)
for 3,040 frozen texts (`embed.json` SHA-256
`164c062ea8100aa7d51a1796d30d3f42c027e7af1c51eb8baff6e92cd8a18f48`).
The evaluation phase exited **1**, with
[`heldout-v5-evaluate.log`](../runs/coord/rsi_route_20261007/heldout-v5-evaluate.log)
SHA-256 `45f3f27e0ecade53aaadc54adbeb73cec0f361eb4985a1dc49a6cb3161bf6faf`.
After 64 selected-original multi-agent episodes finished in memory,
`heldout_v5.py:528` stopped on `heldout never exercised real delegated
helper route`, before the original outcomes could be written or a solo
or candidate arm started.

The route tally is **invalid as delegated-event evidence**: pinned
`context_route` recognizes a delegated `worker`, but v5's `_route()`
passed raw World domain roles (`ground controller`, `launch scheduler`,
etc.) rather than the normalized Service actor role; its captured
parity view carries the same raw role. This is a technical actor-view
contract bug, **not** a cohort-quality decision. No helper parity,
candidate bundle, candidate rollout, paired VAL report, candidate GO/NO_GO
or promotion exists; the selected bundle SHA-256 remains
`5c2461cffcfbdc302b41606f441ba3aa03d5efb11b328215a97b15e47ed25731`.
Retain the v5 source/plan/pool/embed/status/phase receipts and all v4
failures exactly. Do not relax gates, resample or retry. A distinct v6
would need real World→Service actor normalization proof across actual
delegated-worker, root-worker, coordinator and solo decisions, with
pinned Service view acceptance; a new source-bound plan and CPU proof,
independent technical review and new exact Main approval before any
GPU; v5 does not authorize that work.

### Same-frozen Bonsai Fresh64 v6/r10 actor-view correction and premarker stop (rsi7; 2026-10-08)

The distinct v6 correction reuses the frozen v5 seed `2026100702`,
64 UIDs, pool, 3,040 embedded texts, read-only v5 SQLite and unchanged
selected bundle/gates; the original multi-agent arm was already opened
under failed v5, so this is **not a new independent heldout cohort**.
`heldout_v6.py` retains scenario actor kind separately from descriptive
World roles: missing actor means Service `worker` even for a domain
`coordinator`; delegated/lookup workers use `helper`, explicit coordinator
uses `coordinator`, and matched solo has no team residual. Both helper and
solo parity retain the full canonical Service view. A new writable v6
SQLite copy cannot share the sealed v5 inode.

The rejected r8/r9 plans are preserved (SHA-256
`87aa56fe99fb823d17782d1248cffd3ca42bd4858e1f60de1430789c0a3f1994`
and `5f0430ca53ad5e3a107ebb6da4effae2e274748339d413d75ea9e3c092e4f81b`);
r8 missed source-required cache isolation and r9 omitted the solo parity
view. The immutable
[`r10 plan`](../runs/coord/rsi_route_20261007/heldout-v6-release-plan-r10.json)
SHA-256 `1d469aad2ee94755428c6e8a4e73fb4489f1e7dcf174883a39919d9726772995`
binds the failed-v5/frozen-VAL receipts and 234 CHECK arms. Its
[`CPU proof`](../runs/coord/rsi_route_20261007/heldout-v6-cpu-proof-r10.json)
SHA-256 `4cd89100ff39c129a843663c914a2c4eb11b18a4ff48ecaadd4b7738a2213bc4`
used 59 pinned-private modules, six live synthetic World/packet/Service
route cases and a disposable copy-isolation smoke; the independent
[`method receipt`](../runs/coord/rsi_route_20261007/heldout-v6-method-audit.json)
SHA-256 `fc851650871ed4822ac1fd1ee7f6fc637cc389a2cf30efa2b602d6bcc9b5e6f0`
is **technical CPU method GO only**.

After separate exact Main approval and fresh host/source/lock checks, the
sole detached Bonsai r10 launcher returned PID `2245749`, which exited
**before the v6 status marker**. The 37-byte immutable
[`v6 console`](../runs/coord/rsi_route_20261007/heldout-v6-console.log)
SHA-256 `baaeadc6969b1d903a43207ecdd2a2356298af0b80d0a1928cb9f410396631d7`
has only `hello from devenv` and `git version 2.55.0`. The runner used
`exec 2<.heldout-v5.lock; flock -x -n 2`, overwriting STDERR with a
read-only lock descriptor. Independent CPU-only source-pinned
[`v6 premarker replay`](../runs/coord/rsi_route_20261007/heldout_v7_attribution/full-premark-cpu-audit.log)
(SHA-256 `7f1abae433d0259d447d2d48b846e2ebb42a1b520d9c4e8e0e479bbfc2060a12`)
completed the exact actor/helper import; a paired FD2-versus-FD10
[`exit canary`](../runs/coord/rsi_route_20261007/heldout_v7_attribution/harness.log)
(SHA-256 `d8e9b28aede2daf50f29d32a73a8d4ea63285427aa85c4b79089013f2936abed`)
reproduced exit 1 with old FD2 because the pinned `memguard` post-wait
summary cannot write STDERR, versus exit 0 with lock FD10 and both
summary and after-marker
([`new external log`](../runs/coord/rsi_route_20261007/heldout_v7_attribution/new.external.log),
SHA-256 `03e68b3eb4ff300c2867985e40613852a92063a84e65553ac776bb633beffae5`).
This establishes a reproducible shell abort; the lost original STDERR
traceback and any additional independent error remain unknowable. There is
no v6 evaluate log, original/candidate arm output, report, private cache,
or candidate bundle; all frozen v5 hashes/cache/no-sidecar checks still
match. Thus **no paired candidate GO/NO_GO exists** and nothing was
promoted. Preserve the v6 console and zero-byte lock without retry;
another version requires a distinct source-bound plan, CPU proof,
independent method review and new exact Main GPU approval.

### Rejected same-frozen Fresh64 v7/r1 source contract (rsi7; 2026-10-08)

The v7/r1 source removed v6's STDERR/lock collision and reused only the
already exposed frozen v5 seed, 64 UIDs, 3,040 texts, embedding cache and
gates. A failed **pre-plan** direct author invocation under `devenv` did
not prepend the pinned private adapter and never created a plan; its
[`harness-failure transcript`](../runs/coord/rsi_route_20261007/heldout_v7_author_preplan_harness_failure.log)
has SHA-256 `fe972daf5e30525a0c47556b47f80ba5061e57c6943417fca4ee59ff347ea536`.
One corrected CPU-only pinned-private `runpy` author created the immutable
[`v7/r1 release plan`](../runs/coord/rsi_route_20261007/heldout-v7-release-plan-r1.json)
(SHA-256 `3bd5e9cd7f6f341ba844d265bf7675042d4f9f5d92fd63293d481cbb4b00257d`);
it is **rejected**, not GPU-authorizing evidence.

Independent source review found the frozen r1 production `authorize()`
selects a nonexistent plan `check_terminal_sha256`: the r1 plan instead
contains the canonical `v8_terminal_sha256`. The post-plan GPU-masked
FD4/stdout/stderr shadow runner and launch preflight completed, but the
CPU proof itself exited 1 before writing a receipt because it then tried
to read nonexistent `release.V8_MARKER_SHA` (and its next line would
read nonexistent `release.RESULT_SHA`). The
[`rejected shadow transcript`](../runs/coord/rsi_route_20261007/heldout_v7_r1_postplan_shadow_rejected.log)
is preserved locally and on Bonsai, SHA-256
`93faeaf211197be33f10958a81462131f8c96b5a4fa866cdf142055d08a4565a`.
There is **no r1 CPU proof, method receipt, real console/lock/status,
heldout outcome, or quality verdict**. Preserve the r1 source, plan and
diagnostics unchanged. The newly authorized v7/r2 correction is
CPU-only after separate source review, pending real CPU proof and method
receipt; neither v6 nor r1 authorized another GPU run.

### Same-frozen v7/r2 CPU-only corrected plan, FD4 proof, method and production return (rsi7; 2026-10-08)

`heldout_release_v7_r2.py` directly maps canonical CHECK
`v8_terminal_sha256` into the return field `check_terminal_sha256`
required by sealed v5; it does **not** add a duplicate plan field.
Its CPU proof uses the validated return projection for terminal/result
and pins rejected r1 source, plan and failed shadow transcript by SHA.
The final GPU-masked pinned-private
[`source-ready CPU log`](../runs/coord/rsi_route_20261007/heldout_v7_r2_source_ready_canonical.log)
(SHA-256 `d9a0353322ee2dd46701fda201bd6ea333cca18013504f7ca6bcf39784d9aee5`)
passed six World/packet/Service cases with 59 private modules and no
r2 plan/method/proof or real console/lock. After independent source-only
review, exactly one pinned-private `runpy` CPU author created the
[`immutable r2 plan`](../runs/coord/rsi_route_20261007/heldout-v7-r2-release-plan-r2.json)
(SHA-256 `b019607de2948fac3aae78e272625bfbbdfa998620fd87062ad6e5e046ef9f8c`,
mode `0600`), preserving 234 CHECK arms, seed `2026100702`, same frozen
64 UIDs, Qwen prehead, selected original and failed v5/v6/r1 receipts.
The distinct r2 runner then passed the actual GPU-masked
FD4/stdout/stderr `cpu-probe` under an exclusively created and removed
scratch console: [`CPU receipt`](../runs/coord/rsi_route_20261007/heldout-v7-r2-cpu-proof-r2.json)
SHA-256 `75a7dbe5a60b20c35d5556923ca9d2246a2c06666ea3254fa163ae2888c9e627`,
[`shadow transcript`](../runs/coord/rsi_route_20261007/heldout_v7_r2_postplan_shadow_cpu.log)
SHA-256 `2f47a1d346f873f13c8f99f4e245525bae6c849ceb882b38330c79f2391e28a4`,
both mode `0600`. The proof exercised six real Service actor cases,
59 pinned-private modules, positive launchtime preflight and negative
wrong-plan/missing-console/world-readable gates. The real r2
console/lock/status/VAL/cache remained absent; rejected r1 bytes stayed
unchanged. An independent reviewer then authored once the exact
[`CPU-only method receipt`](../runs/coord/rsi_route_20261007/heldout-v7-r2-method-audit.json)
(SHA-256 `5674faad607ab311468236933be0af70ace79b539e2a7b6695adb6e5cda787b3`,
mode `0600`) bound to this plan, five source SHAs, proof and canonical
CHECK terminal/result. Its scope is `CPU_ONLY_NO_V7_VAL_NO_GPU`.
The first attempt to exercise production authorize was only a
*harness* failure: `devenv shell` consumed the heredoc given to
`python -`, so the mode-`0600`
[`preserved no-Python-output log`](../runs/coord/rsi_route_20261007/heldout_v7_r2_actual_authorize_cpu.log)
(SHA-256 `dc36be500f5c7bafa59e1c8b6a012ec4caff95eaec13aec9f821a5fb580bfe5a`)
does not establish a source failure or GO. Independently approved
`python -c` then invoked **actual production**
`authorize(pristine=True, launch_console=False)` under pinned-private
source, GPU masks and process-local plan/method/director *CPU test*
variables. The exclusive mode-`0600`
[`corrected CPU-only transcript`](../runs/coord/rsi_route_20261007/heldout_v7_r2_actual_authorize_cpu_retry.log)
(SHA-256 `1b28a406097ac190985f3be212f22c7ab3dc99dd99cada9123e18d2f5b27b9d2`)
contains one unique actual-return GO marker, matching the frozen v5
CHECK terminal `d9a4b40388e5ef0ab17dbe9e422bed8b068eca1ff72ec09b107fbc1ec346c950`,
result `f1d3bb48fbcc0f18d6bfbb822ec4c73700dc0059d024612061aee5d27b639170`
and selected original `5c2461cffcfbdc302b41606f441ba3aa03d5efb11b328215a97b15e47ed25731`,
plus 13 FIT evidence fields. Final Bonsai census pinned all five
r2 source SHAs, plan, method, proof, both authorize logs and unchanged
r1/v6/v5 evidence, while the real r2 console/lock/status/VAL/cache
remained absent. An independent reviewer separately verified the
actual 18-field return and fresh namespace census and confirmed
`V7_R2_CPU_TECHNICAL_METHOD_GO`; the process-local director test
variable is **not** Main's GPU approval. **This is CPU technical
readiness only.** Neither the r2 CPU method nor earlier v6 approval
authorizes a GPU launch, opens VAL or asserts heldout quality. Main
subsequently approved exactly one distinct r2 launcher attempt after
revoking the idle prior Ops executor. After a 60-second quiescence,
24 shared and six Bonsai-only frozen-file SHA checks, AC/37 GiB
available memory, idle KFD, seven free prior locks and no v5 SQLite
sidecars, a separate GPU-masked
[`prelaunch production CPU/actor/Service probe`](../runs/coord/rsi_route_20261007/heldout_v7_r2_prelaunch_cpu_authorize.log)
(SHA-256 `bfcad0911a4afb630e73980912f4117f92e5b024f5644c472da99ff833b40832`)
returned exact GO with 59 private modules, six real Service cases and
the pinned FD4 shadow receipt. The sole detached launch began runner
PID/SID `2290275` with PPID `1` at 11:21:09 UTC. Terminal status,
paired Fresh64 outcome and GO/NO_GO remained **unobserved** at the
initial launch inspection. An inotify creation event later confirmed
the exact source-bound in-run marker, but not an evaluation result.
The pidfd-confirmed terminal [status](../runs/coord/rsi_route_20261007/heldout-v7-r2.status)
is `FAILED phase=evaluate exit=1` (SHA-256
`2c2adc977557382bf8a23edd06c80159af9e5cd536303829180839e89315e6f7`).
The [evaluate log](../runs/coord/rsi_route_20261007/heldout-v7-r2-evaluate.log)
(SHA-256 `de2efeaac1307fcd4e53b29ae96b3f2c5e2bfef2f737a688a1e1833a34222de2`)
proves real selected-original multi and matched solo Fresh64 arms finished,
then the frozen-v5 prehead guard failed before any original-outcome JSON,
candidate, comparison or paired report. This is a **technical failure
after partial original VAL exposure**, not a negative helper quality
verdict. The v5 base embedding SQLite SHA remained
`60120adf1786740827281e97ead2ac5feb057e459ab3bcabd017808b471bee24`;
a 0B WAL and 32KiB SHM appeared in its directory. Exact SHA, owner,
inode and nanosecond metadata, plus offline owner-only copies, are pinned
by the mode-0600 [forensic snapshot](../runs/coord/rsi_route_20261007/heldout-v7-r2-forensic-snapshot.json)
(SHA-256 `95dee8dc760f9f123d0d074df1d58da52aabc7a7444ebed689ed3a6dd200bc52`).
Before any deletion, both original sidecars remained untouched pending
independent approval and explicit scoped Main cleanup authorization.
Both approvals were then granted **only for the exact 0B WAL and 32KiB
SHM**; a fresh sequential SHA/inode/owner/fuser/idle-KFD/zero-frame
check allowed just those sidecars to be unlinked. The
[restoration receipt](../runs/coord/rsi_route_20261007/heldout-v8-v5-cache-restoration.json)
(SHA-256 `3b3317fc82fbdc5a12d4bfa7416a331044a28610ad737baa0826c72d61b41379`)
pins the restored singleton base with identical bytes/inode/mtime;
spent r2 private cache and offline copies remained intact. The new
versioned v8 actor
switches the **frozen** SQLite lookup to `mode=ro&immutable=1` and
deterministically closes it; the genuine GPU-masked synthetic WAL copy
[proof](../runs/coord/rsi_route_20261007/heldout-v8-wal-cpu-proof.json)
(SHA-256 `83e8616fea83cc2a4c84966302863ae43078e48bb4d937d58159fc46135673e9`)
verified all 3,040 keys, failure cases, no source sidecars and private
writable-copy isolation. That CPU proof is **not** a v8 plan/method, full
production authorize, new GPU approval, paired Fresh64 verdict, or
promotion. No second r2 attempt, new data, new weights, tuning or Qwen
sampling occurred.
The separate mode-0600
[actual sealed-cache CPU transcript](../runs/coord/rsi_route_20261007/heldout_v8_real_cache_read_cpu.log)
(SHA-256 `a37eac7be08e87f0df28e56bea9c9c27394df0151ca7a6639d23051eb7d1761f`)
also traversed all 3,040 real frozen-v5 keys with the new immutable
reader, leaving base SHA/inode/mtime and sidecar-free directory unchanged.
The separately pinned
[source-ready CPU transcript](../runs/coord/rsi_route_20261007/heldout_v8_source_ready_cpu.log)
(SHA-256 `63efb147b7d0117b0e1d3e787386051d8006dadf8faa3a14b0af6b082a7599bf`)
rechecked FIT/CHECK and all failed-r2/cache-restoration/WAL receipts,
projected the canonical CHECK return onto v8, and exercised six real
World/Task/packet/Service actor-view cases with 59 pinned-private
modules and private-copy isolation. This was **before** any v8
plan/method, real console or GPU launch.
An exclusive GPU-masked source-bound
[v8 release plan](../runs/coord/rsi_route_20261007/heldout-v8-release-plan-r1.json)
(SHA-256 `29ba476e01ae6ed0a66ec1d819e9bdf5e7dd2e59720b55cf423fd259c091ecf8`;
[CPU author transcript](../runs/coord/rsi_route_20261007/heldout_v8_author_cpu.log)
SHA-256 `d953862c2dd322ff5296307a896eeb01afbf88a48d6397ba87c1429fded5bd2f`)
then pinned 234 CHECK branch files, the inherited FIT/frozen-v5
lineage, the failed r2 terminal and cache restoration, WAL proof,
Fresh64 seed `2026100702`/64 UIDs and exact v8 sources. Authorship is
**not** independent method GO or new v8 GPU authorization.
The GPU-masked
[postplan CPU proof](../runs/coord/rsi_route_20261007/heldout-v8-cpu-proof-r1.json)
(SHA-256 `fad0da8189612c7319db6526a77ba44195bce407ef2cfe9f99aa9ea0facccca8`;
[full runner transcript](../runs/coord/rsi_route_20261007/heldout_v8_postplan_cpu.log)
SHA-256 `01de0d47c2ade11ef3dc0d9b0a36f536e12abe9f9238c8cddee98d7eeb6acdea`)
then returned `HELDOUT_V8_PINNED_PRIVATE_STDIO_ACTOR_VIEW_CPU_GO`
against that exact plan. The **real runner's** premarker pinned-private
actor import and held r2/CHECK locks were exercised through an
exclusively opened owner-only **scratch FD4 console**; stdout and
stderr survived, as did the genuine launchtime source-bound gate.
Wrong plan, missing real console and insecure shadow console were
rejected. Six genuine Service actor cases, 59 private adapter modules
and frozen v5 cache singleton passed without opening a real v8 GPU
console, lock, status, VAL outcome or candidate. The lowest CPU
MemAvailable was 29.9 GiB; any separately approved GPU launch must
pass a **fresh** ≥30 GiB host guard. No paired verdict or GPU approval
follows from this CPU proof.
An independent method reviewer inspected the actual plan/proof/source,
restoration, synthetic WAL and true-base read receipts, and issued
technical `HELDOUT_V8_SOURCE_METHOD_GO`. The reviewer, **not the actor
implementer**, authored the canonical owner-only
[method receipt](../runs/coord/rsi_route_20261007/heldout-v8-method-audit.json)
(local+Bonsai SHA-256
`f2f33ecd1c03ea5c705af89f33f3257a93b19f692fa3225cb438428752c70a4a`,
35 fields). Before writing it, their GPU-masked pinned-private
production `authorize(pristine=True,launch_console=False)` rejected
the absent method after source preflight. This is **method approval,
not permission to launch GPU VAL**.
The actual production GPU-masked pinned-private
[`authorize(pristine=True, launch_console=False)` CPU transcript](../runs/coord/rsi_route_20261007/heldout_v8_production_authorize_cpu.log)
(owner-only local+Bonsai SHA-256
`471b003966d6b12d26183620b6d8e0b4a43ed84c68d7069f534045aa94a8e89e`)
returned `V8_PRODUCTION_AUTHORIZE_CPU_ONLY_GO` with only
**process-local test approval variables**. All five CHECK values and
13 FIT values exactly matched the frozen v8 plan: CHECK terminal
`d9a4b403…`, result `f1d3bb48…`, original bundle `5c2461cf…`, FIT
weights `11ab4b77…`; the v5 base inode `15894392`, SHA `60120adf…`,
mtime and singleton/no WAL/SHM state stayed unchanged. No real
console, lock, status, VAL outcome or GPU work was opened. Independent
production missing-method and wrong-method-SHA negatives failed
closed under GPU masks. Lowest CPU MemAvailable was 29.7 GiB, **not
fresh ≥30 GiB GPU host clearance** or a new Main approval.
A later read-only [preapproval Bonsai host guard](../runs/coord/rsi_route_20261007/heldout_v8_preapproval_host_guard_cpu.log)
(local+Bonsai owner-only SHA-256
`3da58a9ca9134d71d5dcc1feb69e106f533d2a18c22d58c6ace3924d86e36568`)
at 2026-10-08T13:13:25Z measured AC online and 37.16 GiB available,
pinned fuser rc1/empty on `/dev/kfd` and frozen base, eight old locks
free, pinned local+Bonsai source/receipt hashes unchanged and real v8
console/lock/status/results absent. Readiness is time-sensitive and
**does not approve a GPU launch**; the launcher must check it again
only after a new exact Main authorization.
The Main director later **explicitly approved exactly one detached
v8/r1 GPU/VAL launcher** for the above plan and reviewer method SHAs,
separate from the scoped sidecar cleanup and technical method GO.
Existing frozen v5 pool/cache/embed directories were byte-mirrored
locally only to compare exact receipts on both hosts. The
[approved two-host prelaunch guard](../runs/coord/rsi_route_20261007/heldout_v8_main_approved_prelaunch_guard_cpu.log)
(owner-only local+Bonsai SHA-256
`8b85d46fbe3dbc26019dcfc3643c6ffbbaa63b568c0af6fb2438a53d41b50b8a`)
at 2026-10-08T13:18:29Z verified 21 local+Bonsai regular,
non-symlink source/frozen/CHECK receipts plus original bundle, v5 base
singleton/inode/SHA, no real v8 or unused v7/r1 namespace, AC=1,
37.14 GiB available, eight free prior locks, pinned-fuser idle KFD
and base, and no DeepSeek process. Approval and read-only guard alone
are **not** proof of an executed launcher or paired verdict.
The [fresh main-approved masked production/actor/FD4 CPU replay](../runs/coord/rsi_route_20261007/heldout_v8_main_approved_fresh_production_cpu.log)
(mode-0600 local+Bonsai SHA-256
`a5e6634a71dd9c6d241f24108af5275e6fb370f0981144f053836949beaaf3ed`)
passed; an immediate [two-host 21-pin host guard](../runs/coord/rsi_route_20261007/heldout_v8_main_approved_immediate_prelaunch_guard_cpu.log)
(SHA-256 `b6d87b5f163aa974bfb4ac94ad82bc9fdd6310fd01da36dc419354f0d868e02f`)
rechecked AC=1/37.16 GiB/idle KFD/base/eight free locks and no real
v8 output. Exactly **one** then-authorized old v8/r1 launcher command
returned **exit 2 before FD4**, not a GPU evaluation:
`line 35: unexpected argument \`newline' to conditional binary
operator`. Its two literal-SHA equality RHSs were on unescaped new
lines inside Bash `[[ ]]`. Frozen old
[verbatim failure receipt](../runs/coord/rsi_route_20261007/heldout_v8_r1_pre_fd4_launcher_failure.log)
SHA-256 `ac6cc4bb3c328febedb0b971f6a8a8aa1481a713ff09a929bccae7c3bbc1bf6c`
and [postfailure no-output proof](../runs/coord/rsi_route_20261007/heldout-v8-r1-pre-fd4-no-output-proof.json)
SHA-256 `de842c941182c9fe9370c5de844f4c48fe499c479356327bbcd40e95e1083c63`
are owner-only local+Bonsai. The old v8/r1 original source, plan and
reviewer method remain untouched; v5 base singleton/SHA and idle KFD
persisted. **No paired GO/NO_GO, no second old launcher and no new
GPU authorization** follow. Only a distinct v8/r2 source-bound
grammar correction with independent CPU method review may be
considered separately.

### Distinct v8/r2 technical recovery: corrected runtime names, CPU proof and independent method (rsi7; 2026-10-08)

The v8/r2 runner now uses `heldout-v8-r2.status` rather than writing
the original r1 status. The new launcher and release gate exclude all
12 frozen r1 runtime names and all 12 new r2 console/lock/payload
names before opening FD4. All new phase, result, original/candidate
outcome and private-cache paths are r2-specific. No prior r1 source,
plan, method or failure receipt was rewritten or rerun.

The GPU-masked pinned-private
[r2 source-ready CPU run](../runs/coord/rsi_route_20261007/heldout_v8_r2_source_ready_cpu.log)
(owner-only local+Bonsai SHA-256
`0cd8f0ee7dbb091f7d3524303984f3fcd7cda358343f74fb3f4e735bc72667c0`)
parsed the entire actual launcher and exercised its real shared
production frozen-input predicate against an owner-only positive
disposable cache/status pair and two independent wrong-SHA negatives.
It imported the actual corrected actor under 59 pinned-private adapter
modules, projected CHECK and exercised six synthetic Service cases
without opening r1/r2 real outputs or using GPU. The independent
reviewer separately ran the actual launcher's corresponding positive
and wrong-base/wrong-status cases on a different disposable fixture.

The first author attempt encountered a private adapter import failure
**before** `open("x")` and is retained as the owner-only local+Bonsai
[diagnostic](../runs/coord/rsi_route_20261007/heldout_v8_r2_author_prewrite_private_import_failure.log)
SHA-256 `180b5ceac2f134971ca52ea370a668cb32a7331223968607e0317ba0db42eb63`.
The successful `devenv` child Python invocation explicitly pinned
the private adapter and exclusively authored the first
[v8/r2 source-bound release plan](../runs/coord/rsi_route_20261007/heldout-v8-r2-release-plan-r2.json)
SHA-256 `cbf1eeb54704f32a87f6535981d427204cb202e929459b889fc41f493565a2e0`
([owner-only CPU transcript](../runs/coord/rsi_route_20261007/heldout_v8_r2_author_cpu.log)
SHA-256 `ccee1ce0f9360342d04f4f795338f4ba831bfc3ecc76279094992b668db79133`).
All 86 shared experiment fields remain identical to r1, including
the same FIT/CHECK, Fresh64, frozen-v5 cache and fixed acceptance
gates; eight source/format/private-cache fields are versioned and six
failed-r1 fields pin immutable prelaunch provenance. This author run
did not execute GPU, VAL or paired quality scoring and provides no new
GPU approval.

The later GPU-masked pinned-private
[postplan CPU proof](../runs/coord/rsi_route_20261007/heldout-v8-r2-cpu-proof-r2.json)
(owner-only local+Bonsai SHA-256
`bf818df59b759999958211d9484889d0c08c54a5973b79dcc58cf654eea779db`;
[complete owner-only CPU transcript](../runs/coord/rsi_route_20261007/heldout_v8_r2_postplan_cpu.log)
SHA-256 `cd0afab0099dfdcf70816e244018ad839c56e008ddc054b99e585cc9fa2db43a`)
returned `HELDOUT_V8_R2_PINNED_PRIVATE_STDIO_ACTOR_VIEW_CPU_GO`.
It ran the actual corrected runner's pinned-private import/lock/FD4
stdout/stderr path with disposable owner-only console and lock, then
exercised the actual production launcher's shared frozen-input guard
in a separate disposable good-cache/status positive and both
wrong-SHA negative processes. It checked all 12 original r1 and
all 12 fresh r2 real namespaces remained absent and the unchanged
frozen-v5 SQLite base kept inode `15894392`, SHA-256
`60120adf1786740827281e97ead2ac5feb057e459ab3bcabd017808b471bee24`
and no WAL/SHM. Six genuine synthetic Service cases and 59 private
modules passed; this is **no GPU, no actual heldout outcome and no
paired-quality verdict**.
Before the reviewer created the canonical r2 method, actual
GPU-masked pinned-private
`authorize(pristine=True, launch_console=False)` with process-local
test plan/director/method SHA variables rechecked the source-bound
FIT/CHECK plan and failed specifically at the missing-method
`regular(METHOD)` guard, not during VAL. The owner-only local+Bonsai
[negative production transcript](../runs/coord/rsi_route_20261007/heldout_v8_r2_missing_method_authorize_negative_cpu.log)
has SHA-256 `c5a6f0b26a5fa4e926e602ad4f13ce7558deeb3c1eae7d794f7763270a2e6400`;
the test variables are **not director GPU authorization**.
After that negative, an independent reviewer rechecked the source
and exact plan/proof/r1 failure hashes, ran the actual pinned-private
`heldout_release_v8_r2.method_fields(plan, sha)`, and exclusively
authored the new
[r2 canonical method audit](../runs/coord/rsi_route_20261007/heldout-v8-r2-method-audit.json)
(owner-only local+Bonsai SHA-256
`abd4f6257dd6b161a1e758cb15a17fcbafe9dfdfcac32e0d9cd75e30a47b6416`,
44 fields). It binds the positive and both negative actual launcher
CPU shadow conditions, immutable r1 failure/no-output receipts,
source-bound FIT/CHECK and the frozen v5 singleton. Method acceptance
is **not** a GPU/VAL launch or paired-quality GO/NO_GO; the separate
fresh Main director approval remains required.
The actual GPU-masked pinned-private
[`authorize(pristine=True, launch_console=False)` CPU positive](../runs/coord/rsi_route_20261007/heldout_v8_r2_production_authorize_cpu.log)
(owner-only local+Bonsai SHA-256
`d591cf853f60ef245a8b01e9cab4a1be64ad52794b99d4a61cd6e9adb1e3be43`)
then admitted only the exact authored plan plus reviewer method
using **process-local test director variables**, returning all
five CHECK binding fields and 13 FIT fields. Its postreturn checks
found all 24 old-r1/new-r2 real namespaces absent and the frozen-v5
SQLite base singleton/no-WAL/no-SHM with unchanged SHA and inode
`15894392`; memguard minimum was 33.1 GiB available. These CPU
checks preserve the r1 no-output receipt and are **not** a new GPU
approval. Main subsequently granted a separate exact one-shot r2
launch; the completed paired result is recorded below.

### Same-frozen v8/r2 Fresh64 paired VAL: completed quality NO_GO (rsi7; 2026-10-08)

The single approved detached Bonsai runner PID/SID `2355059` used
reviewed plan `cbf1eeb54704f32a87f6535981d427204cb202e929459b889fc41f493565a2e0`
and method `abd4f6257dd6b161a1e758cb15a17fcbafe9dfdfcac32e0d9cd75e30a47b6416`.
Its [source-bound COMPLETE marker](../runs/coord/rsi_route_20261007/heldout-v8-r2.status)
SHA-256 is `b814dba64e2136e3f249d8868278af45268666b9a3dcafd6a6873f65df3528a8`.
The [paired report](../runs/coord/rsi_route_20261007/heldout-v8-r2-result.json)
SHA-256 `f60d3504b66de974864016a9585cf0b65452c27a954329e755b5332926bd419e`
returns **`go: false`** on the original frozen seed-2026100702
64-UID cohort. Delegated multi root mean moved
`0.3828125 → 0.4140625` (+`1/32`, short of the frozen `2/32`
minimum), with six paired root gains and four losses; matched solo
remained `0.5234375 → 0.5234375` with no gains or losses. Multi
loss UIDs are `rsi7-heldout-014`, `rsi7-heldout-023`,
`rsi7-heldout-024`, `rsi7-heldout-052`; the report's
other two NO_GO reasons are a regressed paired UID and an individual
paired root. There were zero event caps and root-set changes.
The fixed candidate residual remained the FIT weight SHA-256
`11ab4b77a493c6261c4656aa321115fe64af3cc24433bea6dedfbc750231e5a0`;
the original bundle and frozen-v5 base SHA-256
`5c2461cffcfbdc302b41606f441ba3aa03d5efb11b328215a97b15e47ed25731`
and `60120adf1786740827281e97ead2ac5feb057e459ab3bcabd017808b471bee24`
remain unchanged, with no v5 WAL/SHM. This is a delegated-root,
closed-loop episode gate for this exact fixed helper candidate, not
a general model-capability judgment. **Do not promote the candidate
or reinterpret the completed NO_GO as a technical retry request.**
No tuning, new weights, cohort resampling or Qwen re-embedding was
performed.

### Separate Spark CUDA source-text invalidation (rsi8 tag; run 2026-10-06)

The Spark e442 rsi8 [`train-plan.json`](../runs/coord/rsi_cuda_20261006/train-plan.json)
embargoes even **opening CHECK text** until a source-bound FIT weights/freeze
pair. The actual scorer parsed a combined 256-scenario/5,064-text inventory
before FIT freeze, so the retained
[`INVALID_CHECK_TEXT_EXPOSED.json`](../runs/coord/rsi_cuda_20261006/INVALID_CHECK_TEXT_EXPOSED.json)
(SHA-256 `9613fcb9f2f0d64604ded9af6c2d066b933491acbbbc3b43b835ddaa7f9ff733`)
invalidated that lineage at 2026-10-06 04:07:39 UTC. Its FIT-only Qwen
embedding SHA-256 was `be8a65e1a05d2e7654a85d7dc6694a40e00091b0a14dc8fc995953c35b78c54d`;
first-score capture ended with exit 143, before any valid parity, forced
labels, weights, CHECK or heldout. Nothing from rsi8 is reused as valid
training evidence. This separate plan does not retroactively change the
actual rsi7 CHECK actor/root/outcome embargo.

### Separate Spark CUDA source-bound FIT continuation (rsi9 tag; run 2026-10-06)

The new `rsi9-cuda-train-` source physically separates 192 FIT and 64 CHECK
scenario/text paths (source-plan SHA-256
`4dc8573c379147f93132af5ecd61df704dcdf2d251e57bd40df00d4eac9ae97d`);
it cannot inherit Bonsai ROCm labels. Its 16/16 same-CUDA
actor/Service parity (receipt SHA-256
`88dc1ee90e9995cb024dafb932af6ed81ace39bdd62df8eae44804a13812a967`)
is a source gate, not a gain. At 2026-10-06 07:49:18
UTC, Spark e442 finished all **104 targets / 208 native batch16+solo** roots
with zero drift: remote native receipt
`runs/coord/rsi_cuda_20261009/fit-native-fidelity-cuda-v2.json`
SHA-256 `dd42a35377504bf9f5ad6aebc16e347480109f409329812d42395a27aeee6b14`;
terminal `fit-native-chain-v3-attempt01.status` SHA-256
`98fd5c83d2f968a1e3d4a841fef7d1bf98a5efc97f8d6179cffdfe8dd92ed8ad`.
The separate forced terminal at 2026-10-06 10:25:38 UTC (SHA-256
`cd828994a7fc1e19110732a453be84ee918f1427695a80c8eb1c1009e8d8250e`)
accounts for all 624 receipts: 208 native and 416 forced arms for 104 targets.
The spillover audit SHA-256
`f738157e380282353fba3702b8935c6be558faa204613d2d2a5e7d6547990631`
reports zero non-target declared-root regressions, new event caps or own-actor
drifts; stable-labels SHA-256
`37c0447e5fb924076bc87b940eeb2c6915ce0895313a919c1b2c3052d3d9211c`
records 104 stable FIT points / 31 discriminative FIT UIDs. At
2026-10-06 10:27:43 UTC, the pinned rank-8 FIT optimizer froze
`fit_route_cuda_v4/weights.safetensors` SHA-256
`3f3c18307492104ed310b5f99d5358a1392116ff8236ea4abbc785136535ae55`
and `fit-freeze.json` SHA-256
`41c1d7d4d55674265fbce3d620dbf9aea6c3605f6b9628398e3c01905c3fa458`
(trainer log SHA-256
`276cdfcac50b0af582586dc898e95bf11b68c8adaf4ecb8000387ecb72460d8e`).
FIT-only predictions include 31 point gains, zero regressions, original-logit
maximum error `2.002716e-05` (gate `1e-4`) and solo no-route bit exact.
CHECK/heldout remained unopened at FIT freeze; these FIT outcomes do not
establish heldout generalization or authorize promotion.

### Separate Spark CUDA source-bound CHECK and fresh heldout (rsi9 tag; 2026-10-06–07)

This is the Spark rsi9 continuation, separate from Bonsai rsi7 CHECK
(subsequently research GO; the separate fresh heldout v4 failed before
any heldout payload) and the invalid rsi8 source. The CHECK runner first
reverified the frozen FIT weights/freeze, all 208 original native and 416
forced FIT roots,
non-target audit and original selected bundle, then opened only its
64 UID-disjoint CHECK scenarios/texts. The one-time CHECK score plan
SHA-256 was `f50a2b12ba7bef2dc28af3d673832c77cf36c522cea0b5ffbcf00ec97f55c37d`.
An interrupted native-point attempt01 stayed FAILED (marker SHA-256
`ad07069f0de49d3da3d20ad5cfa533cb2916c9304578c3d8974dfb1d5aba2648`);
attempt02 validated its retained arms under the same plan, completed native
before any forced root, then evaluated **once**. Terminal marker SHA-256
`43f824546b19316e7bb30df329c6566a418773a46ab79a4f893012e373704afc`
and e442 `runs/coord/rsi_cuda_20261009/check_route_cuda_v1/train-check.json`
SHA-256 `a801d900006b8b953f8d72b7879afede21f2c200883069106dfefb3830f75bd2`
bind 33 paired-stable points, 11 discriminative UIDs, eight gains across
four UIDs, zero regressions and exact no-route Torch behavior. See
[RESULTS.md](RESULTS.md#separate-spark-cuda-one-time-train-check-and-fresh-matched-heldout-rsi9-tag-2026-10-0607)
for counts and remaining receipts. This TRAIN gate alone neither changes
the selected bundle nor licenses using CHECK UIDs as heldout.

The heldout gate rechecked the FIT and terminal CHECK source/receipts
**before even opening heldout UID/text paths**. It then froze one fresh
64-episode pool (seed `2026100902`, UID prefix `rsi9-cuda-heldout-`,
1,836 texts) against previous seed/scenario identities, with a separate
Qwen prehead cache. Source-plan SHA-256
`ed9d58f0e003091b096eb3f6d362dc86af7f2a5c976624257de0fcb79c5b19a9`
remained immutable. The first launcher failed at import ordering
**before Qwen/model or any original/forced root** (marker SHA-256
`7f8cf92085ee03038689c217ed60bcc69d21aa0d0731e43d5c47d1b88459800d`).
An independently source-audited versioned bootstrap called the original
gate before the same-process adapter import; its recovery plan SHA-256
`7e2261938245436e8ce183ef37799a014778b33ac046ea5841be5c5164d8ffe0`
pins the original failure, source plan, CHECK report, unchanged v1 code,
bootstrap `d8ad860c0d03404920b76ed75bf457f65e1dbc1c4d07d13e4b232f6017a91c28`
and runner `bdcb50c3af4b01f7db87bd0b1c5227d9b0315837babf381ebbeb4f6388efb4f8`.
The guarded CPU preflight and the separate, authorized attempt02 reused
the **same 64 physical UIDs/seed/scenario/texts**, not a second draw.

Attempt02 wrote four original 16-world archives, froze every original and
fitted-helper argmax **before any replayed root**, then validated all 28
targets in both batch16 and solo topologies. All 56 native receipts and
global source-fidelity GO preceded any helper intervention; 15 changed
choices required 30 additional matched receipts. The 86-arm all-member
audit vetoed non-target declared-root regression, new cap or own-actor
drift; all three counts were zero. The source-bound final read-only
verifier passed, and the terminal marker SHA-256 is
`c7ee1fb88e64f66874a0c4c6b76b5116419364ce1fa1a06414ccd79914d98245`.
The matched report SHA-256 is
`bca17032787f287e34f478f852682dabf6f86a70133ee0762a0fff54ac18e49a`.
Matched roots, not episode success, are the measured scope. Heldout
outcomes were **never** training data, a reranking signal or a checkpoint
selector; no bundle promotion or candidate Rust serving run followed.

## Cooperative team DAgger (`coop_dagger_20261001`): historical v4/v5 protocol

A preregistered attempt to improve the selected bundle's team decisions with FIT-only DAgger
data and a small context residual, accepted only if the paired Rust-runtime gates of
[EVALUATION.md](EVALUATION.md#cooperative-dagger-paired-gates-coop_dagger_20261001) pass.
Scenarios and labels are synthetic; everything model-derived inherits the source bundle's
privacy ([data/README.md](../data/README.md#cooperative-dagger-coop_dagger_20261001-retention-and-privacy)).
**In the v4/v5 lineage, no hybrid learner FIT rollout or candidate was trained or evaluated
on TRAIN CHECK, VAL or TEST.** Deterministic-test generation and controls completed, but v4
certification stopped on a scenario-mirror integrity failure before eligibility was determined.
The later, separate v6/v7 failures and current v8 status are recorded below.
`runs/coord/r2/best/bundle` stays selected. Code:
`python/scripts/coop_dagger_pool.py` (v4 cohort runner), `python/scripts/coop_dagger_v5.py` (v5
lock, FIT trace manifest), `python/src/rwkv_clm_adapter/train/coop/` and
`python/src/rwkv_clm_adapter/context_residual.py`.

**Frozen files** in `runs/coord/coop_dagger_20261001/`, each created once at mode 0444; any
change needs a new version file:

- `plan-v4.json` `c21cb18a117ecec39c037dbcc5c962660b5a38bb62d6446e7db3a30a261fb6ef`: the
  protocol. Code bound to it opens `plan-v3.json`, `plan-v2.json` and `plan.json` only to check
  their hashes.
- `lock-v4.json` `2fa60825f9bfb480484d428490ec690809002c2535d8cf10b752acffe0c31009`: the v4 L1
  lock. It pins the aarch64 `swarm` binary built once on gb10-node-3
  (`174e583f89eb8ed629cd95d0bd531f30cd58acecd5a6b5193b7647962cfc5525`) and the v4 adapter code.
- `plan-v5.json` `1b8064820d0e8d019ae4762012f341d951e84093c8635463506f958b7afad928`: an
  overlay. Its `unchanged_protocol` keys (pins, cohorts, seed hygiene, UIDs and splits, quality
  certification, leak checks, arms, evaluation protocol, gates, retention) keep plan-v4's exact
  definitions; it adds only the v5 lock protocol, lineage bindings and prohibitions.
- `fit-budget-v5.json` `438cfea7a7de2d91307d76049f56127efd1fb07237e48865067de040229c4a9d`: the
  one FIT budget (below).
- `lock-v5.json`: **not written; blocked by missing certified v4 manifests**.

**Why v5.** v4's locked launcher read free GPU memory from `nvidia-smi --query-gpu=memory.free`,
which prints `[N/A]` on GB10, so on a Spark every locked `launch fit|check|val|test` fails its
preflight before writing anything. `train/coop/launch.py` now reads `torch.cuda.mem_get_info(0)`
and refuses an unavailable or inconsistent reading; the thresholds are unchanged. The repair
changes adapter code that lock-v4 digests, and v4 allows no code change after its lock, so v5
locks the adapter anew instead of touching any v4 file. Seeds, raw caps, targets, UIDs, the
FIT/CHECK partition, exclusion recipes, probes, arms, pairing, gates, source bundle and privacy
are inherited, and no learner, held-out or outcome data informed v5. It forbids a fake
`nvidia-smi`, any preflight bypass, reusing lock-v4 as the adapter lock, and any Rust, scoring
or serving change beyond lock enforcement and the repaired preflight.

**Cohorts (v4, CPU).** `coop_dagger_pool.py` binds only plan-v4 and lock-v4. Its one `generate`
run, on an isolated gb10-node-3 stage, wrote 1,408 raw scenarios and 12 index files:
flat/hw4/hw8/grow 768/96/96/96 for TRAIN and 128/16/16/16 each for VAL and TEST. Their tree
digest (sorted `relpath\0sha256` lines under `cohort/raw`) is
`3e19c5a745e2c7be9ce68bc1ccc7ea70e56f31cfec99c38dd72907f9c8920c1e`; plan-v5 pins it with every
index hash. Flat scenarios are sim/5 JSON that the locked binary validates; hierarchical (4 and
8 workers) and small-team growth scenarios come from the locked binary's generators. UIDs are
`cd1001v2-{split}-{flat|hw4|hw8|grow}-{i:04d}` and are never renumbered.

- **Eligibility** is fail-closed. The Rust `deterministic-test` controls run twice and must
  agree: Q1 the team condition (`multi-comm`; `dynamic-hierarchy` for growth) fully succeeds;
  Q3 every root that needs communication fails under `multi-no-comm` and `drop:all:1` (all hier
  and growth roots must need it, and comm-free flat roots must succeed under both); Q4
  `single-agent`, and `flat` for hier, succeed; QG `static-hierarchy` growth fails. Static
  checker probes: N0 an all-missing answer fails, S0 the oracle spans pass, W perturbed values
  and query-reachable stale or decoy spans fail, V valid alternative spans pass. The
  simulator's flat run is a reported diagnostic and never selects.
- **Leaks.** Five digests (scenario, content, semantic, answer, documents) are compared with
  enumerated exclusion sources rebuilt in memory from their recipes: the Stage D pools
  (`rsi3-val` and `rsi4-val` included), the exploratory and retired v1 seeds, the Rust random
  suites, the sealed recipes, and Rust suite definitions (digests only). Old held-out per-UID
  files (`runs/coord/sealed-final-20260930/`, `rsi_round3/fresh_val/`, `rsi_round4/fresh_val/`,
  the Stage D VAL/TEST rows, `runs/coord/eval_fresh/`) are never opened; `eval_fresh` is covered
  only by per-episode seed-range disjointness. Any match makes an entry ineligible; across
  splits TEST beats VAL beats TRAIN; within a split, a duplicate content, semantic or documents
  digest keeps the lowest index. No claim of semantic non-overlap goes beyond these sources.
- **Selection.** Each family is walked in recipe order (hw4 and hw8 interleaved) until its
  target is met: TRAIN 256 flat, 64 hier, 32 growth; VAL and TEST 64/16/8 each. Entries past
  the base raw range are examined only while a target is unmet; a split still short at its raw
  cap is INVALID (stop, keep everything, new plan version) and is never topped up.
- **FIT/CHECK.** Within each TRAIN family group, UIDs sorted by `sha256(uid)`: the first 3/4
  are FIT (flat 192, hier 48, growth 24), the rest CHECK (64, 16, 8). Only FIT may produce
  traces, labels, teacher calls, learner states or training batches; CHECK feeds only the gates
  and the arm choice.

**FIT collection** (`launch fit`, one Spark GPU, certified FIT UIDs only):

1. Expert: the locked binary with `--backend deterministic-test` (the rules table) on each
   family's FIT suite, with traces.
2. Learner: the same suites with `--backend hybrid`, served by one adapter on the original
   bundle with `--score-feature-log` (capture phase `learner`). Each captured decision must
   reproduce the pinned projection and its served scores, which must equal the f32 scores in
   the Rust trace (A/A parity).
3. Expert shadow: a fresh adapter on the original bundle serially replays every expert node's
   actor-visible decisions, stale snapshots included (phase `expert`). Serial ingest does not
   reproduce the learner's batched FLA topology, so these features are synthetic training
   inputs, not bit-identical expert-actor features.
4. `coop_dagger_v5.py fit-traces` writes `cohort/fit-traces/<name>.json`, bound to plan-v5,
   lock-v5 and the train-fit manifest; `train.coop.cli fit` then trains all four arms from it
   into `<FIT run>/candidates/`.

**Rows and labels.** A trace decision counts only with an exact sidecar match (phase, agent,
epoch, offset, stream, task, packet, candidates); an unmatched decision, a leftover sidecar
record or a non-FIT path aborts. Committed decisions with a team route become rows whose target
is uniform over the actor-visible rule TOP-SET (the maxima of `rules.rule_score` over the
offered candidates); an expert commit outside it aborts. Stale snapshots are not optimised, a
live proposal rejected at commit keeps its label, and a repeated (stream, question) view counts
once per UID and source.

**Model.** `context_residual.ResidualHead` corrects the normalised 512-d projection vector per
enabled route, `z' = normalize(z + B·A·z)` with rank 8, a seeded A and B = 0, so an untrained
residual reproduces the source scores. `context_route` gives `coordinator` for coordinator
actors and, for workers, `multi_root` on a root task and `helper` on a delegated, lookup or
correction task. A view without peers (solo) or with another task origin gets no route and
keeps the base score in every arm. The loss is cross-entropy between the TOP-SET target and the
softmax of `vectors · z' · scale`.

**Arms and budget** (`fit-budget-v5.json`). `E_HC` and `ES_HC` enable the coordinator and helper
routes; `E_ALL` and `ES_ALL` add `multi_root`. `E_*` sample expert rows only; `ES_*` alternate
expert and learner-visited rows within the same budget. Every arm: `fit.train_arm` as is,
AdamW, learning rate 2e-4 (the CLI default, not overridden), 512 steps × batch 32 = 16,384
sampled examples, seed 20261001, one attempt on the same FIT rows. No retraining, retuning,
second attempt or other budget follows any CHECK or VAL outcome; a failed prerequisite stops
the run instead.

**Candidates.** `train/coop/bundles.py` copies the seven pinned source files, so the six
payloads (`action_head.safetensors`, `coord_coord.safetensors`, `fusion.json`,
`lora.safetensors`, `policy/projection.{json,safetensors}`) stay byte-identical, then adds
`context_residual.safetensors` and exactly one `context_residual` component
(`rwkv-clm-context-residual/1`, dim 512, rank 8, file SHA-256) with source provenance to
`bundle.json`. Its `training` record binds the arm, the FIT UID list and its hash, plan-v5,
lock-v5, the train-fit and FIT-trace manifests, the source bundle and the inherited privacy
class. `bundle.read_bundle` refuses a second residual, a changed payload file or missing
provenance; an adapter started with `--coop-dagger-lock` serves only the pinned original or
such a FIT-trained candidate.

**Lock v5 (blocked for this failed lineage).** `coop_dagger_v5.py lock --director-approved`
runs on gb10-node-3 or gb10-node-2 only after all four v4 manifests
(`train-fit`, `train-check`, `val`, `test`) certify under v4
and are staged there with the raw cohort. It checks both plans, lock-v4, the unchanged v4
runner, the raw tree and indexes and the binary's bytes (no Rust rebuild), runs the real loader
on the original and a derived probe candidate (malformed variants must fail), and records the
manifest hashes and the adapter code digest (`python/src/rwkv_clm_adapter/**/*.py`,
`pyproject.toml`, `uv.lock`). Every stage and every locked adapter re-verify plans, lock,
cohort manifest and adapter digest before reading data; adapter code changed after the lock
needs another plan version.

**Running a stage (protocol reference only; not authorized for this failed lineage).**
`python -m rwkv_clm_adapter.train.coop.launch` starts only after those
checks, on an aarch64 Spark (e442, a0a0, 6d1b) with MemAvailable ≥ 45 GiB, CUDA free ≥ 35 GiB
and no `runs/adapter.hold` in its own root. It removes `DJEV_*`, `LIVENESS_CALIBRATION` and
`EXTRA_EVAL_ARGS` (no score-time Djev or liveness), sets `GPU_BUDGET_GB=35` and
`MEMGUARD_MIN_AVAIL_GB=12`, runs one adapter at a time, and its 12 GiB watchdog stops only its
own process groups; it never starts or stops djev, DeepSeek or any other service. Stages write
new directories inside the plan directory and `complete.json` only on success; a failed stage
keeps every file. Run it from the staged root with that root's `python/src` first on
`PYTHONPATH` (the shared venv's editable install points at `~/git/rwkv-clm`, and `guard.ROOT`
follows the imported package) and the interpreter's absolute path as `--python`:

```sh
D=runs/coord/coop_dagger_20261001; L="$P -m rwkv_clm_adapter.train.coop.launch --python $P"
$L fit --output $D/FIT/<fit> --fit-manifest-name <name> --steps 512 --batch-size 32 --seed 20261001
$L check --output $D/CHECK/<check> --bundles $D/FIT/<fit>/candidates
$L val --output $D/VAL/<val> --bundles $D/FIT/<fit>/candidates --check-report $D/CHECK/<check>/gate.json
$L test --output $D/TEST/<test> --bundles $D/FIT/<fit>/candidates \
  --check-report $D/CHECK/<check>/gate.json --val-report $D/VAL/<val>/gate.json
```

**Terminal status.** The one fixed chain of 38 base-range `deterministic-test`
control shards (flat 22, hier 8, growth 8 across TRAIN/VAL/TEST) finished
38/38 with zero process exits. The flat/hier/growth chunk widths were
24/16/8 entries, respectively; they were not shard counts. The follower recorded
`ARCHIVE_DONE chain=FAILED`, 12,896 archived files / 397,270,855 bytes, zero
partials, and combined tree SHA-256
`f8831a0ac0c7ff0e25f1778b675b6220474105bbfe6706dd32f97b5f09192ffc`
on both Spark replicas. The one v4 `certify` call exited 1 at
`cd1001v2-train-hw4-0000: the Python recipe mirror does not reproduce the
locked binary's scenario`. Rust `run_eval` stamps the pinned 120,000 ms
timeout before writing its suite, while direct `scenario generate
--hierarchical` leaves the 30,000 ms default; the frozen mirror digests
include that timeout. The mirror check runs before quality selection and
manifest creation. This is **neither** a cohort-quality `INVALID` nor a
learner `NO-GO`: no entry was certified, no eligible FIT/CHECK split exists,
and the four `train-fit`, `train-check`, `val`, `test` v4 manifests are missing.

Plan-v5 and its FIT budget remain frozen, but their required v4 certified
manifest SHA-256s do not exist. **Do not create lock-v5, launch FIT or advance
CHECK/VAL/TEST.** The private a0a0 v5 stage was prepared before this
failure, and the pinned raw scenario/index tree was copied there; neither is
a certified cohort. The earlier 50.7 GiB CUDA-free / 117 GiB MemAvailable
read-only preflight does not authorize a run. Retain the immutable v4/v5
plans, v4 lock, raw/control archive, failed marker and both replica hashes.
Do not patch/reinvoke the locked v4 certification or alter controls, seeds,
cohort selection or thresholds based on outcomes. A source-level correction
requires a **separate new preregistered plan/source/lock lineage** that
discloses this failed archive and preserves its provenance; the commands
above apply only to a lineage whose prerequisites are actually satisfied.

**Subsequent source-only lineages and current v8 status.** V6's sole
source correction accounted for Rust's 30,000-ms generated versus 120,000-ms
eval-written scenario timeout. Its frozen certifier and source/archive
attestation then stopped **before opening any per-UID control or eval outcome
row**: the flat raw index's `entry_seed` was
incorrectly equated with rendered `scenario.seed`, which runtime randomness
may change. The sole v7 source correction independently verifies the frozen
split/index `entry_seed` and regenerates the exact raw scenario bytes; its
one `certify` stopped **after decoding the entire first visited TEST eval JSON
row**, but only the identity fields `(episode, episode_hash, condition,
backend, comm_policy)` were inspected. A bounded diagnostic decoded that
same one distinct row, not additional outcomes. Rust records the
condition-specific `CommMode::label()` (`disabled (no communication)` for
`multi-no-comm`, `deterministic rules` for the other frozen conditions), not
the CLI's `--comm-policy deterministic` string. Neither v6 nor v7 certified
quality or created a reusable cohort; do not rerun either frozen certifier.
V8 corrects only that record-identity source mapping, preserving the v4
cohort/selection/gates and v5 budget without outcome-guided tuning.

Frozen `plan-v8.json` SHA-256
`66804ec0f24ebc3ad7fb933ec4c3ba4035833d9ac7f911201710960ce29ef68b`
and fresh v8 source/archive attestation SHA-256
`df3d1fa7d760d2149781df6225838fbd9ddaf2c2fd47eea167b01c282962d7ce` bind the
historical 38-shard base control archive
`f8831a0ac0c7ff0e25f1778b675b6220474105bbfe6706dd32f97b5f09192ffc`
and raw scenario/index tree
`3e19c5a745e2c7be9ce68bc1ccc7ea70e56f31cfec99c38dd72907f9c8920c1e`.
V8 uses two separate **original registry-row** sidecars (the one historical
controls row and the eight model-source rows), exact row bytes/IDs/privacy
and longest-ancestor source mapping, never a full registry transfer.
The first v8 `certify` honestly returned
`needs_controls:test/flat/0064-0088`: **not certified, not eligible and not GO**.
That exact new prospective `deterministic-test` CPU shard finalized on e442:
two Rust runs exited zero and its aggregate contains 24 cases. Its complete
400 regular files / 5,036,793 bytes, including traces, have registry-order
tree SHA-256
`08ec1382293de1c86899c8d37bd478901a6a776c9459096f7142bd9edf9a8275`,
independently verified at the e442 origin and on linux-host-b, a0a0 and 6d1b.
Nine new exact-shard/attestation/sidecar IDs were appended to the linux-host-b
registry (post-append SHA-256
`2eb113b1aaa66e37cf560e37279165dc955faf9912e1a99c617b649d8113fa5c`);
the original historical controls row stayed unchanged. The one subsequent
v8 `certify` returned `needs_controls:test/hier/0016-0032`, the **next
requested** fixed chunk, not a quality verdict. That exact hier shard then
finalized: two Rust exits zero, aggregate count 16, 336 regular files /
20,222,072 bytes, registry-order tree SHA-256
`31dd56f055009eaaeb81470b1daf89fc8b494bd2995410feccbc02ac1bd0740c`.
E442, linux-host-b, a0a0 and 6d1b independently matched both completed shards'
file sets and hashes; the hier storage row advanced registry SHA-256 to
`a88a5ed40c06fe011d63adae4e6283665fb18c039e8923c873acfe82077295cd`.

**Terminal v8 cohort INVALID.** The frozen one post-hier `certify` exited 3
with `INVALID STOP`. One bounded read-only source/attestation/selection
diagnostic returned `status=invalid`, `first_absent=test/hier`; no per-UID
outcomes were disclosed. This is the frozen first-eligible target/cap
decision, **not** a TEST model score or learned-policy NO-GO. The exclusive
mode-0444 `cohort/v8/INVALID-20261002T203124Z/summary.json` (2,253 bytes,
SHA-256 `2922be5197538127c0a5e825a1ea0b7994018262aa4df8df7128294464bcac07`)
and the two complete control shards remain retained. The marker was
independently SHA/mode/size-verified on e442, linux-host-b, a0a0 and 6d1b; its
single new registry row SHA-256 is
`7f0707e6daee0e5bb7bedd6033cbc7342fec974b3b3572cfd2a4cd3e8919fb4b`,
post-append registry SHA-256
`fc5eecdf257aebbbe0d2911d8e17411b9d2856a5f36d915ccf1e98f0c4c7b622`.
The historical original controls row is unchanged. **No four v8 manifests,
lock-v8, learner FIT, model CHECK/VAL/TEST or promotion exists.** Storage
verification alone did not establish eligibility or GO; do not retry,
retune, substitute seeds/flags or run the model stages in this lineage.

Only after four v8 manifests and an exclusive lock may the current v8 model
path use six separately pinned original FIT invocation JSONLs (expert and
learner across flat/hier/growth), exact 1,488 source/condition/repetition
keys, and the unchanged **one attempt per arm** of 512 steps × batch 32.
CHECK chooses among the four arms under the frozen paired gates; only a
passing CHECK permits VAL, only a passing VAL permits TEST, and any promotion
requires a separate decision after the final gate. These are protocol
conditions, not permissions after terminal INVALID. The v4/v5 commands above
are historical reference, not authorization for v8 FIT or heldout.

## Frozen TRAIN-only hierarchy calibration (`coop_hier_train_cal_20261002`)

After terminal v8 INVALID, a separate, preregistered **TRAIN-only diagnostic**
tested the original hierarchical generator/rules eligibility; it did not retry
v8 or select a cohort. The mode-0444 plan
`runs/coord/coop_hier_train_cal_20261002/pilot-prereg.json` has SHA-256
`486d87f23d4f7f8135eb81c968481c2a47e6d398860263e32cf145ba7150a1ca`;
the unchanged mode-0444 runner `python/scripts/coop_hier_train_cal.py` has
SHA-256 `1ac33aa8b599b2a65f8966dd27c24bb84ed21c5ba4b39a22c78da22ad5892864`.
Both have separate four-host verified, versioned storage records. The one
CPU-only gb10-node-3 pilot ended 2026-10-03 02:32:58 UTC with launcher exit 0.
Its two hierarchical shapes (4 and 8 workers, 24 TRAIN scenarios each) used
one generation invocation per shape and two separate fixed-suite control
invocations per shape; all six Rust exits were zero. Generation eval outcomes
are quarantined, never counted as control repetitions.

The structurally complete aggregate report records overlapping *failure*
counts by shape (each denominator 24): Q1 0/24 in both, Q3 **24/24 in both**,
Q4 **13/24 and 23/24**, and static N0/S0/W/V 0/24 in both. Determinism, duplicate
and sealed leak-collision counts are 0/24 in both; full joint eligibility is **0/24
for both shapes**. The static-or-Q4 count is 13/24 and 23/24, crossing the
predeclared ≥12/24 systemic triage threshold in both shapes. The frozen
report therefore says `systemic-rule-mismatch-pattern: STOP for source-only
audit`, not that any specific rule defect has been proved. No gate, seed,
cap, Q4 predicate or split may be revised retrospectively from these
outcomes. The completed source-only audit identifies a **plausible, not
proven, Q3 ablation mismatch**: `multi-no-comm` sets `CommMode::Disabled`
(`crates/swarm-core/src/eval.rs:916-926`), which suppresses generic
`request_information` planning (`policy/communication.rs:227-235,282-285`),
but hierarchical coordinator `assign_fact`/`assign_subtask` candidates,
resolution and dispatch do not check that mode
(`policy/decision.rs:243-332`; `agent.rs:1418-1520,3875-3895`, both under
`crates/swarm-core/src/`). These line references describe the old pinned
source, not today's repaired local tree. Separately, `drop:all:1` covers all
message kinds and drops matching outbound messages (`eval.rs:947-953`;
`intervene.rs:40-51,152-156`; `node.rs:1333-1350`, under
`crates/swarm-core/src/`), so the two arms must not be conflated. Q3's 24/24
aggregate unions reasons over both arms and both control repetitions
(`python/scripts/coop_hier_train_cal.py:402-438`); it establishes no per-arm
cause. Per-condition error records remain possible despite zero Rust process
exits (`crates/swarm-core/src/eval.rs:775-792,980-1008`), and Q4 separately
requires full success under `flat` and `single-agent`
(`python/scripts/coop_dagger_pool.py:1146-1185`). A separately preregistered,
hand-constructed **TRAIN-only CPU hierarchy microcase** was subsequently
completed (below); that one-fixture observation does not prove the frozen
pilot's per-arm cause or authorize rerunning it or changing its gates. The
reserved TRAIN/VAL/TEST seeds remain unpreviewed.
This small TRAIN pilot neither diagnoses the old
`test/hier` shortfall nor estimates held-out yield, and authorizes no
full cohort, lock, GPU, learner, VAL or model TEST work.

The complete private `pilot/` and `pilot-launch/` archives, including fresh
TRAIN scenarios and traces, were opaque-hashed without disclosing per-UID
outcomes and independently matched on e442, linux-host-b, a0a0 and 6d1b.
Counts, digests, location policy and registry rows are in
[data/README.md](../data/README.md#frozen-train-only-hierarchy-calibration-retention).

## Separate TRAIN-only hierarchy Q3 microcase (original locked binary)

The first hand-constructed source freeze, v1, was **UNUSED**: source review
found that two 60-second request timeouts could exhaust its 120-second
episode limit before a clean dropped-message failure. It was never run or
revised. The distinct [v2 preregistration](../runs/coord/coop_hier_q3_microcase_20261002_v2/prereg.json)
(SHA-256 `7c51205ea4e0d835a26679044653f680afce729a7891b1a4fee5d515a2e8fd69`)
fixed a 5-second request timeout and 30-second episode limit before outcomes.
Exactly one CPU invocation of the **original locked Rust binary** ran its
single new TRAIN-only c0 → c1 → w0 fixture under three conditions; no model
was scored. The verified e442 archive
[`analysis.json`](../../../rwkv-clm-data/gb10-node-3/runs/coord/coop_hier_q3_microcase_20261002_v2/analysis.json)
is at `~/rwkv-clm-data/gb10-node-3/runs/coord/coop_hier_q3_microcase_20261002_v2/analysis.json`.

The root completed with exact worker-shard evidence in `multi-comm` and
`multi-no-comm`: each was correct **1/1**, with seven sent and seven
trace-matched received peer messages. Thus the original binary's
`multi-no-comm` was not a network disconnect for this hierarchy.
`drop:all:1` produced an incorrect **0/1** root, with all six sent messages
matched to drops and zero received; all three records had null errors and no
episode timeouts. This isolated synthetic observation cannot attribute the
frozen pilot's aggregate 24/24 Q3 failures to either arm, revise Q3/Q4
predicates, unblock a cohort, or establish model performance. Both full
synthetic lineages have four-host retention documented in
[data/README.md](../data/README.md#separate-synthetic-train-only-q3-microcase-retention).

**Current local source cutover (not the locked e442 run).** The old binary
SHA-256 was
`174e583f89eb8ed629cd95d0bd531f30cd58acecd5a6b5193b7647962cfc5525`.
Current local [`policy/decision.rs`](../crates/swarm-core/src/policy/decision.rs)
omits peer-directed candidates while retaining local search and aggregation;
[`agent.rs`](../crates/swarm-core/src/agent.rs) guards stale commits, sends,
effects, backlog and recovery replay. The
[`eval.rs` regression](../crates/swarm-core/tests/eval.rs) asserts one
incorrect, `NotFound` root completion and zero peer send/receive events and
counters under disabled mode; the named test passed, the eval integration
suite passed **16/16**, and `cargo fmt --all --check` passed. A newly built
local binary SHA-256
`945277bcbb97e92541b15794b955ea49fe14b8853e2dc321bef07621a4e61320`
ran the same v2 fixture in a **fresh scratch output**, not the historical
namespace: `multi-comm` **1/1**, 7 sent/7 received; `multi-no-comm` **0/1**,
0 sent/0 received; `drop:all:1` **0/1**, 6 sent/6 dropped/0 received.
All three had null errors and no episode timeout. The local source SHA-256s
are `16f470c1837fb67fc087065fe3a8898dfd07ecef064e5511029e9a781079b800`
(`agent.rs`) and
`a34d63d1410062f3827734b685443a896643cc62ab7afd5b8883d0af5930a575`
(`policy/decision.rs`, formatting-only cutover from the smoke build).
Scratch results and traces remain at
`~/.cache/rwkv-clm-tmp/hier-no-comm-repair.8HSc7Q/`. Binary-hashed result
identities prevent using this new local executable to re-score the frozen
pilot. The frozen pilot Q4 aggregate/gate are unchanged; its per-UID cause
remains unknown. The separate fresh Q4 source fix below is not a pilot
attribution and grants no cohort, model, learner, VAL, held-out or other GO.

## Separate prospective TRAIN-only Q4 budget calibration

The first `coop_hier_q4_budget_cal_20261003` source freeze (v1) was
**UNUSED, pre-outcome NO-GO**: source review found a missing `mkdir` before
writing its output. It was not repaired or run. The distinct v2
preregistration SHA-256
`d728a065ddeb15d4e086ca0600b59c4474d9c4a0be522a3fc8cacbb5c7d173d9`
preceded all outcomes. The unchanged original locked e442 Rust binary
SHA-256
`174e583f89eb8ed629cd95d0bd531f30cd58acecd5a6b5193b7647962cfc5525`
then completed ten zero-exit CPU invocations on **new synthetic TRAIN-only
sources**. Four generation outcome records were quarantined, not counted;
32 fixed-suite control records were counted. The retained
[`report.json`](../../../rwkv-clm-data/gb10-node-3/runs/coord/coop_hier_q4_budget_cal_20261003_v2/report.json)
is at
`~/rwkv-clm-data/gb10-node-3/runs/coord/coop_hier_q4_budget_cal_20261003_v2/report.json`.
The original data and four-host retention are indexed in
[data/README.md](../data/README.md#separate-synthetic-train-only-q4-budget-calibration-retention).

Every hw4 condition (`multi-comm`, `flat`, capped `single-agent`, uncapped
`single-agent`) had **4/4 full success**. Hw8 `multi-comm` and `flat` each
had **4/4**, but capped and uncapped solo each had **2/4**. There were zero
paired capped-fail/uncapped-full budget contrasts and zero incomplete
error/timeout records. These controls do not identify a budget-induced
failure, revise the historical Q4 predicate or establish the cause of the
old pilot's 13/24 hw4 and 23/24 hw8 Q4 failures.

A separate read-only diagnosis of one **fresh hw8 i0** source and trace found
the root `Partial` with missing `power_signoff`: in the merged solo shard,
its task-owned dependent local search started before the exact
`thermal_lead` evidence arrived. The shard's first matching `ValueRule`
fallback could use a different lead, return no signoff hit, and leave that
fact `NotFound` even after the correct lead arrived. This explains that
fresh case, **not** the frozen pilot. Current local
[`Task::local_search_allowed`](../crates/swarm-core/src/task.rs) waits for
extractable exact evidence or payload context when a need names a fact in
the same task, but retains shard fallback for external needs; the guard
borrows text without allocation and scans each prerequisite once. The old
incidental search-attempt-count test was removed. Its replacement
[`runtime.rs` regression](../crates/swarm-core/tests/runtime.rs) uses two
leads sharing a `ValueRule` in one merged shard and checks the correct
dependent root signoff: it failed before and passed after the source fix.
`cargo fmt --all --check`, runtime **17/17**, and eval **16/16** passed.

The **current local x86 binary**, not the locked e442 executable, has
SHA-256
`5b0e0e95e4a58d92d4e21b6c8ea62dff5430aba349f9aeccfacb8946da145356`
(`task.rs` SHA-256
`43ed53472f6982a809481d6eecf027d0887416bf30206b66f0805bce9f3ab2e3`).
On the same archived **new TRAIN hw8 i0 scenario source** (SHA-256
`1550909bbd40d3d45a78eb9b0b67a349fccd2fd1aa0c04599972cbba5ff6e2d6`),
one fresh local deterministic-test `swarm eval` used seed `2026100702`,
120,000-ms episode and 60,000-ms request timeouts, and the ordered
`multi-comm`, `flat`, `single-agent` conditions. All three roots were
correct **1/1**, with null errors, no timeouts or budget exhaustion. Solo
inherited the same-run multi-comm budget **283** and used **39**; its
completed root held `Gus Tanaka gives the power signoff at 1078 hours.`
The new identity-bound scratch results/traces are under
`target/q4-dependent-search-local-20261003/matched-q4-source-single-scan-smoke.jsonl`
and `matched-q4-source-single-scan-traces/`. The separately retained
[archive manifest](../../../rwkv-clm-data/linux-host-b/runs/coord/coop_hier_q4_dep_fix_local_20261003/manifest.json)
and [four-host retention record](../data/README.md#local-post-fix-q4-dependent-search-regression-retention)
preserve the final local smoke (23 files; registry-order tree SHA-256
`4e0662cb3ac49e3ead6423b7810f9ebbf386650ae98ab9ecdb74d01e8cde0154`).
This is **not** the Q4 v2 preregistration archive or independent eligibility
evidence: no original binary/pilot rerun, cohort, learner, VAL, TEST, model
or other GO.

## Separate prospective TRAIN-only static-vs-dynamic growth diagnostic

The distinct `runs/coord/growth_static_dynamic_train_20261003_v1/` plan
(SHA-256 `8ff539f9e9453d1b23ad64985125d190b662d59aa9e9f988b1ffe93c46a64b78`)
was **unused, pre-outcome NO-GO**: independent source review found that its
runner indexed the root's optional `supervisor`, which Rust omits when `None`.
No v1 scenario generation or evaluation ran, and v1 was left unchanged. The
new v2 plan at `runs/coord/growth_static_dynamic_train_20261003_v2/plan.json`
(SHA-256 `aba0e40fb2046ad3ab90fe3973532d6b966082e93cd36d84d5d1b455918ed371`)
was independently reviewed before evaluation. Its source-only preparation
generated and validated four fixed bases and eight topology variants, pinned
all 12 JSON SHA-256s, and retained every seed. For each seed the adequate
scenario differs from its deliberately undersized gap counterpart only in
its name and the two pool-worker `supervisor` links; task facts, shards,
latencies, dependency and seed remain the same.

The pinned local x86 binary SHA-256
`5b0e0e95e4a58d92d4e21b6c8ea62dff5430aba349f9aeccfacb8946da145356`
ran `deterministic-test` on linux-host-b CPU, local transport: gap
`static-hierarchy`/`dynamic-hierarchy` and adequate versions of those two
plus separate `multi-no-comm`, `drop:all:1`, `flat`, and **uncapped**
`single-agent` controls. The two fixed eval invocations exited zero; the
independent aggregate-only [analysis](../runs/coord/growth_static_dynamic_train_20261003_v2/analysis.json)
(SHA-256 `a741423b7fc9d2b0ed5e847f18d81a8b7835f49ad66d83a0acf878cec56fdbfb`)
verified 32/32 condition records, source and identity sidecars, and traces.
The complete [retained v2 analysis](../../../rwkv-clm-data/linux-host-b/runs/coord/growth_static_dynamic_train_20261003_v2/analysis.json)
and [four-host retention proof](../data/README.md#independent-synthetic-train-only-staticdynamic-growth-retention)
preserve the unchanged v1 source root (3 files, 22,404 bytes; tree
SHA-256 `0ddf98dd9d2e164ac94c3a9e0a6d461b5195c7913676bf780ad5aa6dfb41e736`)
and full v2 archive (149 files, 5,566,196 bytes; registry-order tree
SHA-256 `573221f24f312f254f0087d166d8ec8924ede9b72fc681c688e920d7cdd4ccc5`).
V2 adds a 53-file Rust source snapshot and retention provenance;
file/path/hash/size/mode checks passed on linux-host-b and all three Spark
hosts. The separately referenced x86 binary was rehashed on all four
hosts, not recopied or run on ARM64. Two append-only registry rows have
post-append registry SHA-256
`640585301015c035706a4acb591060ad60c35cf28370481f9e5c8052aed37f13`.
The four seeds split 2/2 by the generator's *extra* codename-dependency flag,
but **all 32 evaluated records have actual cross-fact signoff dependencies**;
there is no nondependent stratum. No old pilot per-UID or heldout source was
used.

**Terminal v2 STOP.** Adequate `drop:all:1` failed correctness as intended,
but all four records had request no-activity timeouts (48 total), violating
the preregistered blanket any-request-timeout veto. This is not an episode
timeout or process error. The source-only explanation: the sending node
silently drops *all* peer bodies and reports synthetic `Accepted`, not a
recipient reply (`intervene.rs`, `node.rs`); `agent.rs` starts pending
request watches, offers `ask_status` after half the request timeout, and
marks a silent request failed when its watch expires. Status messages and
cancels are also dropped. Bounded attempts can exhaust, allowing a
quiescent, completed but incorrect root before the 30-second episode limit
(`task.rs`, `policy/decision.rs`, `driver.rs`, `eval.rs`). A future study
would have to separately preregister ablation-specific request-timeout
expectations; this observation **cannot** repair v2, change its seeds/caps,
or retroactively relax its STOP rule.

The paired static/dynamic contrast and adequate controls are reported
[descriptively](RESULTS.md#separate-prospective-train-only-static-vs-dynamic-growth-diagnostic).
They do not certify clean Q3, inherited-budget Q4 (solo was uncapped), a
growth default, learned-model improvement, cohort eligibility, learner,
VAL or TEST GO, or any cause of the unchanged historical 4/8-worker pilot.

**Separate v3–v7 lineage (v7 diagnostic only).** The frozen
[v3](../runs/coord/growth_static_dynamic_train_20261003_v3/plan.json) and
[v4](../runs/coord/growth_static_dynamic_train_20261003_v4/plan.json) plans
stopped **pre-outcome NO-GO** on analyzer gate and bytecode defects,
respectively; neither was evaluated. The
[v5 plan](../runs/coord/growth_static_dynamic_train_20261003_v5/plan.json)
ran its fixed 72-record CPU evaluation with both process exits zero, but its
frozen [analysis](../runs/coord/growth_static_dynamic_train_20261003_v5/outcome/analysis.json)
(SHA-256 `84b0e2572e328bdba32bbada38ac6fcc4d6f98b02490e38b6c585762aabef31c`)
ended **terminal STOP**, `no_inference: true`: the analyzer wrongly expected
`row.transport` in a record-identity check. Forensic descriptions of v5
are not a PASS and do not rewrite that outcome. The
[v6 plan](../runs/coord/growth_static_dynamic_train_20261003_v6/plan.json)
stopped **pre-outcome NO-GO** before evaluation because it treated absence
of the *optional extra codename prerequisite* as task independence. All
eight freshly preselected TRAIN roots actually require lead-to-signoff facts.
The v3–v6 original data and source snapshots are retained across four
hosts, as is the full v7 evaluation. The
[verified four-host retention record](../data/README.md#separate-v3v7-train-only-growth-archives)
distinguishes their immutable pre-outcome NO-GO, terminal STOP and
DIAGNOSTIC-ONLY statuses.

The independently reviewed frozen
[v7 plan](../runs/coord/growth_static_dynamic_train_20261003_v7/plan.json)
(SHA-256 `8367942a38b752ba52bca393f0f6f6d936661b853495720e1be5d9b2c8fbb1c8`)
copies and verifies v6's 24 sources byte-for-byte, without replacing or
regenerating a seed. The eight preselected seeds
`830045590301`–`830045590308` have semantic fact needs in **8/8** roots;
only **3/8** have the additional codename prerequisite. Each paired gap
and adequate source retains its task facts and seed; adequate restores the
two missing pool-worker `supervisor=c0` links and changes the name. The
same pinned local x86 Rust binary
`5b0e0e95e4a58d92d4e21b6c8ea62dff5430aba349f9aeccfacb8946da145356`
and Rust source-tree digest
`8e290eb5fb48b65e2ed722489ee25ae7751a676ddf1ae09d0b8581f3ef7d790b`
bound the source and evaluation. The one-shot gap 16-record and adequate
56-record CPU evals both exited zero. The pinned
[v7 analysis](../runs/coord/growth_static_dynamic_train_20261003_v7/outcome/analysis.json)
(SHA-256 `807d549823321148e0e325cf8fcaf6547dd0577ea336f2cc26b9970a3fb18f02`)
and completed independent audit reconcile 72 records and 144 trace files,
with `failures: []` and **DIAGNOSTIC-ONLY**, not historical certification.
Its preregistered drop-arm expectation accepts **eligible** request
no-activity timeouts in deliberately suppressed communication; it does not
retroactively relax v2's global veto. The paired result and exact costs
are in [RESULTS.md](RESULTS.md#separate-prospective-train-only-static-vs-dynamic-growth-diagnostic).
The unchanged original v7 root has 188 files / 10,459,569 bytes; the
[verified archive](../../../rwkv-clm-data/linux-host-b/runs/coord/growth_static_dynamic_train_20261003_v7/)
has 242 files / 11,716,443 bytes and 110 directories, including its
[frozen plan](../../../rwkv-clm-data/linux-host-b/runs/coord/growth_static_dynamic_train_20261003_v7/plan.json),
[analysis](../../../rwkv-clm-data/linux-host-b/runs/coord/growth_static_dynamic_train_20261003_v7/outcome/analysis.json)
and [53-file Rust source snapshot](../../../rwkv-clm-data/linux-host-b/runs/coord/growth_static_dynamic_train_20261003_v7/source_snapshot/).
Its registry-order tree SHA-256 is
`f1d4d3f87399913564029fa18b09268b5ad9813018798b0ef61f3c301bc79089`.
All four hosts verified paths, hashes, sizes and modes; the referenced
x86 binary was rehashed, not run on ARM64. Five distinct append-only
v3–v7 growth registry entries had brought the registry SHA-256 to
`62f260d7c732f241af73f3248d8e0c9fba7417f9b5819bf44b55119b33de8f1b`.
Archival completeness does not change the fixed-rule-table limitation,
learned-model growth default or historical Q3/Q4, cohort eligibility,
learner, VAL or TEST gates.

## Separate frozen selected-bundle cooperative TRAIN v3: engineering STOP

The single gb10-node-2 v3 execution used the unchanged
[frozen plan](../runs/coord/learned_bundle_coop_train_20261003_v3/plan.json)
(SHA-256 `cc4ea73ce27984aa5faa0189369bce965e0991fb6310ad8f1daa8d59452e2730`),
six fresh TRAIN sources, the selected trained r2 bundle and native aarch64
binary SHA-256
`9df454e3fc7afe60fb6822981e264248a8452de5300b9f74e13a8ed5a0cf691f`.
Communication remained the deterministic rule; bundle fusion was skipped
because no `--djev-url` was provided. V1/v2 plans remain source-only NO-GO.

The frozen v3 runner exited zero, but the sole postterminal analyzer exited
one and wrote **ENGINEERING STOP, no inference**. Frozen `TMPDIR=outcome`
created an unexpected TorchInductor directory and uv lock; the analyzer
rejected the exact outcome inventory before assessing per-UID rows or
traces. The 42 `eval.jsonl` lines are a presence count, not validated
cooperation results. There was no v3 retry, analyzer repair or post-hoc
re-score. The [complete four-host raw archive and teacher-labelled
registry record](../data/README.md#frozen-selected-bundle-train-only-v3-raw-stop-retention)
preserve all original evidence and pinned source, bundle, binary and
launcher provenance; seven model-weight files were rehashed but not
copied. The distinct later v4 is also an engineering STOP, not a repair
of v3 or a cooperation claim. Neither STOP changes the old pilot,
cohort/learner, VAL/TEST or deployment gates.

## Separate frozen selected-bundle cooperative TRAIN v4: engineering STOP

The distinct [v4 plan](../runs/coord/learned_bundle_coop_train_20261003_v4/plan.json)
(SHA-256 `446e8cf8f4c754b22d4a36c8a8433d474c78f3dd7c678676b0ec7c0c140c6a4a`)
used the selected trained r2 bundle, six fresh TRAIN sources and the pinned
native aarch64 binary, again without djev bundle fusion. The sole a0a0
runner exited zero at 17:37:17 EDT; its sole frozen postterminal analyzer
exited one at 17:37:25 EDT and recorded **ENGINEERING STOP / no inference**.
The Rust invocation's `--timeout-ms 180000` superseded scenario
20,000/30,000 ms values before scenario hashing. The analyzer compared
those identities to the frozen source originals and rejected suite
identity/hash/order before per-UID scoring. Counts of 42 evaluation
records and 84 trace files prove only their presence, not correctness
or cooperative effect. There was no repair, retry or reanalysis.

The [complete separate four-host v4 archive and unique STOP registry
record](../data/README.md#separate-frozen-selected-bundle-train-only-v4-raw-stop-retention)
retain the untouched original source root **and** the whole separate
mode-0700 runtime TMPDIR under `archive-only/runtime_tmp/`, including
TorchInductor cache and uv lock. They also retain every launcher sidecar,
174-file pinned source snapshot, native ARM binary and selected bundle.
Seven model-weight sources were rehashed and manifested, not copied.
V4 does not repair or revise v3's independent STOP, and neither run
changes any old pilot, learner/cohort, VAL/TEST or deployment gate.

## Separate frozen selected-bundle cooperative TRAIN v5: engineering STOP

The independently frozen [v5 plan](../runs/coord/learned_bundle_coop_train_20261003_v5/plan.json)
(SHA-256 `f5cf577c4dd054993314bf2af8f19b7308e368c7389cfd047adf91604f30c1d8`)
used six new TRAIN sources, the selected r2 learned bundle and the pinned
native aarch64 executable. The sole a0a0 runner exited zero at
18:57:48 EDT, but the sole postterminal analyzer exited one at
18:57:57 EDT. Its true 94-byte analysis is **ENGINEERING STOP /
no inference**. Rust `EpisodeRecord::superseded_traces` is omitted for
`None` in fresh trace rows; the frozen analyzer's row-semantics check
incorrectly required `r["superseded_traces"]` and raised `KeyError`
**before scoring**. No frozen analyzer repair, rerun, rescore or
cooperation/model-quality result follows from the runner's exit zero.

The [distinct four-host v5 complete raw archive and STOP registry
record](../data/README.md#separate-frozen-selected-bundle-train-only-v5-raw-stop-retention)
retain the original full source root, the entire separate dedicated
runtime TMPDIR with uv lock/cache/provenance, all ten launcher sidecar
files, a pinned 174-file Rust/adapter source snapshot, the ARM binary
and seven selected-bundle files. Seven model-weight sources were
source-rehashed and SHA/revision-manifested, **not copied**. V1/v2
remain source-only NO-GO, v3/v4 remain independent engineering STOPs,
and none changes the historical pilot, learner/cohort, VAL/TEST or
deployment gates.

## Separate frozen selected-bundle cooperative TRAIN v6: engineering STOP

The [independent v6 frozen plan](../runs/coord/learned_bundle_coop_train_20261003_v6/plan.json)
(SHA-256 `49ad2a3f723158ada536adbfa236b000b5864a63fa546f046c94d7c770185e84`)
used six new TRAIN sources, the selected r2 bundle and pinned native
aarch64 executable. Its sole gb10-node-2 runner exited zero at
20:16:33 EDT; the sole postterminal frozen analyzer exited one at
20:16:42 EDT. The true 138-byte analysis is **ENGINEERING STOP /
no inference**: `protocol_integrity` rejected protocol checks
(`delivery_failed=0`) before root or benefit scoring. Independent
source-bound structural review found four invalid `protocol_check`
events in seed 405 across cooperative-independent static,
hierarchical, multi-comm and flat. Each was the same authenticated
a1-to-a0 `Progress` on an existing correlation after the first
`Finding` marked its source `Answered` while the delegated task
remained open; a document update triggered re-search. It was not a
wrong-peer/task event or model-quality evidence. No rerun, analyzer
repair, reanalysis or cooperation claim follows.

The [distinct complete four-host v6 raw archive and STOP registry
record](../data/README.md#separate-frozen-selected-bundle-train-only-v6-raw-stop-retention)
retain the untouched full original source root, separate exclusive
runtime TMPDIR with plan provenance/lock/cache, all **11** launch-v6
files, pinned 174-file Rust/adapter source snapshot, native ARM binary
and seven selected-bundle files. Seven model-weight sources were
source-rehashed and SHA/revision-manifested, **not copied**. V1/v2
remain source-only NO-GO; v3/v4/v5 remain independent STOPs; none
changes the old pilot, learner/cohort, VAL/TEST or deployment gates.

## Separate frozen selected-bundle cooperative TRAIN v7: valid negative diagnostic

The [v7 frozen plan](../runs/coord/learned_bundle_coop_train_20261003_v7/plan.json)
(SHA-256 `119eacc56c6de5d09024f481746d60a37e63921e7c6f22734c0cbee3c6bc4f35`)
used the selected trained LoRA/action/coordination bundle and six
fresh prospective TRAIN sources, with deterministic **rule**
communication. There is no trained communication head; without
`--djev-url`, bundle fusion was loaded but **not applied**. Growth,
cases and liveness were off. This run used the distinct isolated
167-input build (manifest SHA-256
`28363497e4dd34453c013e0761e14d89d0e10d2d44b7ee919a4295f5e8446592`)
plus seven read-only files from the OLD pinned selected-bundle root
to make the 174-entry source snapshot (manifest SHA-256
`feed94c3c2ec972dca73b5828b5c8510b06dbff3e1c1f714fab6eddc745db737`).
The new aarch64 executable SHA-256 is
`553ed9d4383d2312fdac2dd618842c0e6dcdd902a2895bff1bf713ee82c78a4b`.
The isolated venv's 20,960 regular files, 2,049 directories, four
symlinks and 5,496,990,868 bytes were **SHA-manifested, not copied**;
uv lock, editable import/direct URL and interpreter/Nix-target evidence
were retained with 14 selected metadata files. Seven mutable
model-weight leaves through the absolute `models/hf` symlink were
rehashed both before and after copying (19,511,968,861 source bytes),
never copied.

The single a0a0 runner **and** single frozen postterminal analyzer
exited zero. The true analysis is `TRAIN-ONLY-DIAGNOSTIC`, a valid
within-TRAIN **NO-GO for a learned cooperative advantage**, not an
engineering STOP; `launch-v7/analysis.error` is the sidecar's
`SystemExit: 0` catch of its own successful termination. The
[full four-host raw archive and unique diagnostic registry row](../data/README.md#separate-frozen-selected-bundle-train-only-v7-diagnostic-retention)
retain unmodified source/outcome, whole private TMPDIR, all launch
files, pinned source and bundle, binary, environment and model-SHA
provenance. [Per-arm results](RESULTS.md#separate-frozen-v7-selected-bundle-six-case-train-only-diagnostic-no-go)
show hierarchy parity with flat and no corrected remote cooperative
root under multi-comm. This neither reruns v3–v6 STOPs nor establishes
learned communication/fusion, a static rule-only decision baseline,
heldout/general success or deployment eligibility.

## Latent map (issue #16 stage 2)

A trained construction for agent-to-agent latents (docs/MODEL_ADAPTER.md §3.5). The base model stays
frozen; only the map trains. Preregistration and outcome: [RESULTS](RESULTS.md#latent-messages-between-agents-issue-16).

- **Map.** `memory/latent.py::LearnedLatentMap`, `e = rescale(h W_a + h A B)`. `W_a` is the frozen
  `realign` ridge map. `A` is `[C, r]`, Gaussian with std `1/sqrt(C)`; `B` is `[r, C]` and starts at
  zero, so an untrained map is exactly `realign`. Rank `r = 64`: 262k parameters at C = 2048.
- **Data.** `python/scripts/latent_map_train.py train` draws episodes from the transfer probe's own
  generator (`latent_transfer_probe.episode`), with seed 2016 and 24 missions disjoint from the
  probe's dev and test missions. A sender reads one fact; the receiver holds its task and the
  sender's message without the value.
- **Step.** Compose each sender's `k` latent thoughts with the current map and no gradient, so the
  sender's recurrence is detached. Re-apply the map, with gradient, to the hiddens those thoughts came
  from. Run the frozen receiver with autograd (`FlaRwkv7Memory.hidden_grad_embeds`) over
  `[latent rows, read suffix, answer]`, from its state after the message text, and minimise the
  cross-entropy of the true answer sentence.
- **Output.** A directory with `latent_map.safetensors` (`A`, `B`) and `latent_map.json`: format,
  rank, `k`, the base realign revision, the weights' sha256, and the full training record (settings,
  per-step loss, trainer and probe sha256). It is served with
  `--latent-mode learned --latent-map DIR`. The weights' digest becomes part of the latent revision,
  so both ends of a latent must load the same map.
- **Evaluation.** `latent_map_train.py eval` scores the map with the probe's own arms and scoring,
  at the k it was fit at or at `--k` thoughts. `report` reads two independent evals and refuses
  unless they agree row for row.
- **Thoughts.** `--k` (default 16) is the number of thoughts the map is trained to spell the fact
  over, and a map serves best at that k. The selected construction was trained with `--k 2`
  (`--bundle runs/coord/r2/best/bundle`).
  - Final losses by k, one seed each: 1 0.174, 2 0.090, 4 0.085, 8 0.206, 16 0.179.
  - On the probe's test split the k = 2 map scores 0.792, against 0.677 at k = 4 and 0.490 at
    k = 16. Its compose costs 50 ms, against 149 ms and 738 ms.
  - One thought is too few: 0.594 on dev.
