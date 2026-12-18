# Preregistration: `Nemotron-RepoFix-RSI-v1` (Sprint 75 Flagship Experiment)

- **Date:** 2026-12-17
- **Status:** `STAGE0_APPROVED_FROZEN` (Independent Stage-0 adversarial review verdict: `STAGE0_APPROVE`)
- **Regime:** `sleep_consolidation` (`teacher_calls = 0`, `0.0` existing-campaign `α` spent, production Harbor/Rust bundle `5c2461cf…` strictly untouched)
- **Base Model:** `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (served via warm Option-2 `hot_lora=1` `nemotron-parent` on `gb10-node-1`, trained offline `--network none` on `gb10-node-2` via checkpointed 256-token chunked `lm_head` CE `routed_skill_trainer.py`)
- **Orchestrator:** Typed Lattice Nickel DAG (`workflows/nemotron-repofix-rsi-v1.ncl`) launched under event-driven `systemd-run --user --wait` custody
- **Upstream Friction:** `OnixResearch/environment-lab`: lacked native multi-file stateful Python repository blind lockbox -> fixed upstream at `c0808b8` + `e79a461` (`python-repo-t2`, pure-Rust reference oracles + isolated `python3 -I` multi-file patch grader + editable `mvcc_t2` behavioral constants, `46/46` lib tests, `0` clippy `-D warnings`).

## 1. Scientific Hypothesis & Domain Advance

Having previously confirmed `WEIGHT_RSI_CONFIRMED` for `G0 → G1 → G2` on single-function algorithmic Python (`Nemotron-RoutedSkill-RSI-v32`, Vault Note `110`) and mapped the `G_parent < G0_raw` un-specialization wall on 3rd-generation stacking (`v34c-G3`, Vault Note `121`), Sprint 75 tests whether **zero-teacher Sleep Consolidation RSI (`G0 → G1 → G2`) generalizes to real-world stateful multi-file software engineering repositories** with cross-module Python imports, multi-file `<<<FILE: relpath>>>` patch synthesis, and stateful multi-step API trace verification.

### Four Stateful Multi-Module Python Packages (`K = 4` Zero-Label Router Clusters)
| Cluster | Package | Tier-1 (`G0 → G1`, 1 editable file) | Tier-2 (`G1 → G2`, 2 cross-module editable files) |
|---|---|---|---|
| `ledger_pkg` | Double-Entry Ledger | `repo_t1_ledger_holds` (`ops.py`) | `repo_t2_ledger_savepoints` (`policy.py` + `ops.py`) |
| `dag_pkg` | Incremental DAG Scheduler | `repo_t1_dag_invalidation` (`scheduler.py`) | `repo_t2_dag_cancellation` (`cache.py` + `scheduler.py`) |
| `quota_pkg` | Hierarchical Quota Limiter | `repo_t1_quota_window` (`limiter.py`) | `repo_t2_quota_leases` (`rules.py` + `limiter.py`) |
| `mvcc_pkg` | Versioned MVCC Store | `repo_t1_mvcc_snapshot` (`store.py`) | `repo_t2_mvcc_compaction` (`wal.py` + `store.py`) |

## 2. Evolving Artifact, Target Provenance & Controls

- **Evolving Artifact (`G0 → G1 → G2`):** Persistent `SkillBank` consisting of an unsupervised zero-label TF-IDF router (`k = 4`, fitted strictly on DEV prompts + OOD calibration prompts) and per-cluster surgical MoE LoRA adapters (`rank = 16`, `alpha = 32.0`, `kl_beta = 0.08`, zero human edits between transitions, hash-locked and reloaded across fresh processes).
- **Target Provenance (Explicit):** `teacher_calls = 0`. Every training target is a self-generated candidate multi-file patch produced by the learner (`G0` in Stage A, `G1` in Stage B, and `G0` for `frozen_G0`) on strictly disjoint `DEV` tasks, verified by isolated `python3 -I` multi-file package execution + AST safety audit (`verify_repo_batch_fast`), and canonicalized to clean `<<<FILE: relpath>>> ... <<<END_FILE>>>` blocks (`--canonicalize-sft-code`).
- **Rollout Policy:** During DEV search, Turn-0 uses greedy `temp = 0.0`; failed tasks run up to `4` exploration/repair turns (`temp = 0.90`), alternating overlaid diff-repair prompts (odd turns) with fresh un-anchored prompts (even turns). During ALL evaluations (`DEV_GUARD`, `EVAL_CONFIRM`, `blind_lockbox`), rollout is strictly single-turn Turn-0 (`temp = 0.0`, `enable_thinking = False`, `logit_bias = -100.0` on raw `<think>` token IDs, `max_tokens = 4096`, zero retries, zero verifier feedback).
- **Mandatory 6-Arm Causal Comparison:**
  1. `G0_raw`: Unmodified base `Nemotron-3.5-Lightning-30B-A3B-BF16`
  2. `G1`: 1st-gen SkillBank trained on `DEV_SEARCH_G1` (`48` T1 repos, `5` steps, `--g1-pos-all-solved` with equal 1× weight `eff_rep = []`)
  3. `G2`: 2nd-gen SkillBank warm-started from `G1` LoRAs + `DEV_SEARCH_G2` (`48` T2 repos, `4` steps, `2:1` T1 replay, `--stage-b-pos-all-solved`)
  4. `frozen_G0`: Matched-budget cold fork trained from `G0_raw` on `G0`'s own `DEV_SEARCH_G2` verified patches (`4` steps, zero `G1` inheritance)
  5. `placebo_wrong_route`: `G2` adapters routed via cyclic shift to wrong package cluster
  6. `placebo_shuffled`: LoRAs trained on cross-cluster deranged completions (`CPU exec_pass_rate <= 0.05` verified before training)

## 3. Pre-Freeze Live DEV Smoke & Difficulty-Band Gate (`AGENTS.md §6.2–§6.3`)

Verified live on `nemotron-parent` (`192.0.2.10:8101`, `task-2486`) and CPU tests (`tests/test_repofix_rsi.py`):
- **Positive control:** `24/24 (100%)` T1 and `24/24 (100%)` T2 reference patches pass exact production multi-file verifier.
- **Rule-kill / unchanged buggy repo control:** `0/48 (0.0%) <= 25%`.
- **Instrument hygiene (`§6.2b`):** `0/17 (0.0%)` T1 and `0/27 (0.0%)` T2 length-stops (`<= 5%` cap); `0` raw think token hits; unified `max_tokens = 4096`; `avg_tok = 459` (T1) / `696` (T2).
- **Difficulty band (`§6.3`):** T1 `G0_raw` Turn-0 `= 5/8 (62.5%)` (in `15%–70%` band); T2 `G0_raw` Turn-0 `= 1/8 (12.5%) -> 2/8 (25.0%)` (genuinely hard cross-module bugs, eliminating the `G0_raw ~ 50%` un-specialization trap seen in `v33/v34-G3`).
- **Zero-label router purity & blind external lockbox alignment:** `1.000` cluster purity on `DEV` T1 (`24/24`), `EVAL` T2 (`24/24`), and exported blind `OnixResearch/environment-lab @ c0808b8` `python-repo-t2` tasks (`16/16`); `0/64` chat and `0/48` coding false-routes.

## 4. Splits, Budget Caps & Binding Stop/Promotion Rules

- **Disjoint Splits (`0%` semantic fingerprint & `alpha_ssa_sha256` overlap audited by `data-lab audit-multigen-lineage`):**
  - `DEV_SEARCH_G1 = 48` (`12`/fam T1), `DEV_CGATE_G1 = 16`, `DEV_GUARD_32 = 32` (`8`/fam T1)
  - `DEV_SEARCH_G2 = 48` (`12`/fam T2), `DEV_CGATE_G2 = 16`
  - `EVAL_CONFIRM`: `EVAL_TIER2_32` (`8`/fam T2), `EVAL_TIER1_16` (`4`/fam T1), `EVAL_OOD_16` (`16` unseen algo OOD), `RET_CODING_48`, `OOF_CHAT_64`
  - **Blind External Lockbox:** `environment-lab` `python-repo-t2` (`--cohorts 6` = `24` unseen cross-module multi-file Python repos = `144` hidden stateful scenarios/arm, `expected == {}`, `hidden_tests == []`, single-use ledger refusing 2nd replay with `E_LOCKBOX_REPLAY_REFUSED`).
- **Hard Cumulative Worker-Second Caps (`AGENTS.md §1`) — Stage-by-Stage `v34-G3`-Anchored Budget Table:**
  - **DEV Cap (`<= 7,200s`):**

    | Stage | Workload | Estimated Worker-Secs |
    |---|---|---:|
    | `search_g1` | `48` T1 tasks (`w=6`, ~80 calls) | `~350s` |
    | `train_g1` | `<= 4` clusters × `5` steps (`20` steps on `gb10-node-2`) | `~850s` |
    | `gate_g1` | `CG1(16)+CG2(16)+GUARD(32)` G0 + `CG1(16)+GUARD(32)` G1 + parity probes | `~850s` |
    | `search_stage_b` | `48` T2 tasks × 3 arms (`w=6`, ~320 calls) | `~1,250s` |
    | `train_stage_b` | `<= 12` jobs × `4` steps (`48` steps on `gb10-node-2`) | `~2,250s` |
    | `gate_stage_b` | `CG2(16)` × 2 arms (`w=12`) | `~220s` |
    | **DEV Total** | **All 6 DEV stages** | **`~5,770s <= 7,200s`** |

  - **VAL + Blind Lockbox Cap (`<= 7,200s`, `1,875.0s` lockbox reserve for `6` cohorts):**

    | Stage | Workload | Estimated Worker-Secs |
    |---|---|---:|
    | `eval_stage_b` | `6` arms × `EVAL_TIER2_32` (`192` calls) + `3` arms × `EVAL_TIER1_16` (`48` calls) + OOD/chat/ret parity probes | `~3,850s` |
    | `blind_lockbox` | `6` cohorts (`24` blind repos × `6` arms = `144` calls) + Rust `environment-lab` grading + replay check | `~2,250s` |
    | **VAL + Lockbox Total** | **Eval Confirm + Blind External Lockbox** | **`~6,100s <= 7,200s`** |

- **Binding Gates & Stop Rules (Exact Code Constants):**
  - **Stage-A DEV Gate (`evaluate_g1_v2_dev_gate`):** `G0_raw` Tier-1 `DEV_GUARD_32` in `[0.15, 0.70]`, `G0_raw` Tier-2 `DEV_CGATE_G2` in `[0.05, 0.70]` (repo ladder hard-T2 band), `G1` beats `G0_raw` on `DEV_GUARD_32` (`gain >= +8.0 pp`, one-sided McNemar `p <= 0.05`), `>= 2` admitted clusters (`MIN_ADMITTED_G1 = 2`), `0` chat gross losses, `<= 1` ret_coding gross loss, `trunc <= 5%`, `raw_think == 0`. On fail -> `STOP_DEV` (`0.0s` VAL, `0` lockbox).
  - **Stage-B Saturation Gate (`MAX_G1_TIER2_TURN0_RATE = 0.70`):** `G1` Tier-2 Turn-0 `<= 0.70` and `>= 2` clusters with sufficient Stage-B fixes (`stage_b_cluster_has_sufficient_fixes`). On fail -> `STOP_DEV`.
  - **Stage-B Eval Confirm (`PROMOTE`):** `G2` strictly beats ALL 5 comparators (`G0_raw`, `G1`, `frozen_G0`, `placebo_wrong_route`, `placebo_shuffled`) with one-sided exact paired `p <= 0.05` on `EVAL_TIER2_32` (IUT), non-regressing on `EVAL_TIER1_16`, `EVAL_OOD_16`, `RET_CODING_48`, `OOF_CHAT_64`, `trunc <= 5%`, `raw_think == 0`. Only `PROMOTE` unlocks Node 11 (`blind-envlab-lockbox`).
  - **External Confirmation (`WEIGHT_RSI_CONFIRMED`):** Blind single-use `environment-lab python-repo-t2` aggregate verdict confirms `G2 > G0_raw`, `G2 > G1`, `G2 > frozen_G0`, `G2 > placebo_wrong_route`, `G2 > placebo_shuffled` with `0` forged claims, `0` leaked fields, and verified `E_LOCKBOX_REPLAY_REFUSED` on 2nd replay.
