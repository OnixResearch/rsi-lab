# Preregistration: `Nemotron-RepoFix-RSI-v2` (Sprint 75 Flagship Experiment — `v1`-Calibrated)

- **Date:** 2026-12-17
- **Status:** `STAGE0_APPROVED_FROZEN` (Independent Stage-0 adversarial review verdict: `STAGE0_APPROVE`)
- **Regime:** `sleep_consolidation` (`teacher_calls = 0`, `0.0` existing-campaign `α` spent, production Harbor/Rust bundle `5c2461cf…` strictly untouched)
- **Base Model:** `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (warm Option-2 `hot_lora=1` `nemotron-parent` on `gb10-node-1`, offline `--network none` `routed_skill_trainer.py` on `gb10-node-2`)
- **Orchestrator:** Typed Lattice Nickel DAG (`workflows/nemotron-repofix-rsi-v2.ncl`) launched under event-driven `systemd-run --user --wait` custody
- **Upstream Friction:** `OnixResearch/environment-lab`: lacked native multi-file stateful Python repository blind lockbox & needed v2 cross-module parity sync -> fixed upstream at `c0808b8` + `e79a461` + `cdd5880` (`python-repo-t2`, pure-Rust reference oracles + isolated `python3 -I` multi-file patch grader, `46/46` lib tests, `0` clippy `-D warnings`).

## 1. Motivation from `Nemotron-RepoFix-RSI-v1` (Vault Note `122`)

In `Nemotron-RepoFix-RSI-v1` (archived in `docs/vault/122-nemotron-repofix-rsi-v1-stage-a-pass-and-stage-b-diagnosis.adoc` and live Mneme `--scope project:rsi-lab`), **Stage A (`G0 → G1`) PASSED `CONTINUE` on the first try** (`DEV_GUARD_32`: `18/32 [56.25%] → 24/32 [75.00%]`, **`+18.75 pp`, `7W:1L`, exact McNemar `p = 0.0352`**, `4/4` repo clusters admitted, `0.0%` truncations, `0` raw think hits, `0` chat/coding losses). However, Node 5 (`search-stage-b`) timed out at `3,600s` after Stage A had spent `4,304s` DEV.

`v2` fixes every measured `v1` DEV/VAL bottleneck with **zero changes to statistical rigor**:
1. **Prompt Compaction (`cases[:1]`):** Show 1 worked scenario trace in prompts (all 8 scenarios still verified), reducing prompt/training lengths by ~30% (`5.7k–9.3k` chars) and trimming `train_g1` / `train_stage_b` step time by ~30%.
2. **Parallel DEV Guard (`--guard-max-workers 6` in `gate_g1`):** Eliminates `1,050s` of serialized B=1 DEV guard wait while keeping `EVAL_CONFIRM` and `blind_lockbox` **100% bit-exact `B = 1`**.
3. **Repo Repair Engine Fixes (`sleep_scale_tasks.py`, `sleep_scale_stage.py`):** Restored `Public Scenario 0` + verified `helper_snippets` from Turn-0 self-solves (`teacher_calls = 0`) into `format_repair_prompt`, kept Turns 1 & 2 consecutive overlaid repairs, and tuned `repair_temp = 0.55`, `--repair-turns 2`.
4. **Surgical Cross-Module Tier-2 Calibration (Mirrored Upstream in `environment-lab @ cdd5880`):** Every T2 package (`ledger_pkg`, `dag_pkg`, `quota_pkg`, `mvcc_pkg`) strictly requires repairing BOTH editable files (`half0_ok = False`, `half1_ok = False`, `rule_kill = 0/16`, `positive = 16/16`).

## 2. Pre-Freeze Live DEV Smoke & Difficulty-Band Gate (`AGENTS.md §6.2–§6.3`)

Verified live on `nemotron-parent` (`192.0.2.10:8101`, `task-2901`) and CPU tests (`tests/test_repofix_rsi.py`):
- **Positive control & cross-module coupling:** `16/16 (100%)` positive pass, `0/16 (0.0%)` unchanged rule-kill, `0/4` single-file-only `half0` pass, `0/4` single-file-only `half1` pass.
- **Live Tier-2 DEV smoke (`16` tasks, `4`/fam, `w=12`, `repair_turns=2`, `repair_temp=0.55`):** `328.8s` (`9.13s/call`), **`trunc = 0/36 (0.0%)`**, **`raw_think_hits = 0`**, **`G0_raw` Turn-0 `= 4/16 (25.0%)` -> 3-turn self-discovery `= 10/16 (62.5%)`** (`dag 3/4`, `mvcc 0/4 -> 4/4`, `quota 1/4 -> 3/4`, `ledger 0/4`).
- **Node-0 corpus + `data-lab audit-multigen-lineage` (`base_seed = 2027121799`):** `Verdict: PASS`, `0` held-out leaks, `0` cross-gen overlaps, `0` within-gen `alpha_ssa_sha256` duplicates (`40/40` G1 unique, `40/40` G2 unique, `64/64` dev_guard unique), `purity = 1.000`, `r1_r2_agree = 1.0/1.0`, `align_cos = 0.9206`, `0.0` proxy/chat false-routes.

## 3. Splits, `v1`-Measured Budget Tables & Binding Gates

- **Disjoint Splits (`base_seed = 2027121799`, excludes all prior manifests):**
  - `DEV_SEARCH_G1 = 40` (`10`/fam T1), `DEV_CGATE_G1 = 16`, `DEV_GUARD_32 = 32` (`8`/fam T1)
  - `DEV_SEARCH_G2 = 40` (`10`/fam T2), `DEV_CGATE_G2 = 16`
  - `EVAL_CONFIRM`: `EVAL_TIER2_24` (`6`/fam T2), `EVAL_TIER1_16` (`4`/fam T1), `EVAL_OOD_16`, `RET_CODING_48`, `OOF_CHAT_64`
  - **Blind External Lockbox:** `environment-lab @ cdd5880` `python-repo-t2` (`--cohorts 4` = `16` unseen cross-module multi-file Python repos = `96` hidden stateful scenarios/arm, `expected == {}`, `hidden_tests == []`, single-use ledger refusing 2nd replay with `E_LOCKBOX_REPLAY_REFUSED`).
- **Hard Cumulative Worker-Second Caps (`AGENTS.md §1`) — Anchored to Exact Live `v1` & `task-2901` Measurements:**
  - **DEV Cap (`<= 7,200s`):**

    | Stage | Workload | Measured-Rate Estimate |
    |---|---|---:|
    | `search_g1` | `40` T1 tasks (`repair_turns=2`, `~65` calls × `6.0s`) | `~390s` |
    | `train_g1` | `4` clusters × `4` steps (`16` steps × `~50s` + `425s` load) | `~1,225s` |
    | `gate_g1` | `CG1(16)+CG2(16)+GUARD(32)` G0 + `CG1(16)+GUARD(32)` G1 at `w=6/12` + `8` probes | `~540s` |
    | `search_stage_b` | `40` T2 tasks × `2` arms (`~180` calls × `9.1s`) | `~1,640s` |
    | `train_stage_b` | `9–12` jobs × `3` steps (`27–36` steps × `~58s` + `425s` load) | `~1,990–2,510s` |
    | `gate_stage_b` | `CG2(16)` × `2` arms (`w=12`) | `~220s` |
    | **DEV Total** | **All 6 DEV stages** | **`~6,005–6,525s <= 7,200s`** |

  - **VAL + Blind Lockbox Cap (`<= 7,200s`, `1,250.0s` scaled reserve for `4` cohorts, live `B = 1` rate `24.0s`/T2, `16.0s`/T1):**

    | Stage | Workload | Measured-Rate Estimate |
    |---|---|---:|
    | `eval_stage_b` | `6` arms × `EVAL_TIER2_24` (with B=1 dedup for un-upgraded clusters: `~126–144` calls × `24s`) + `EVAL_TIER1_16` (`48` × `16s`) + OOD/chat/ret probes (`~220s`) | `~4,010–4,444s` |
    | `blind_lockbox` | `4` cohorts (`16` blind repos × `6` arms = `96` B=1 calls × `24s` + `30s` Rust grading + replay check) | `~2,334s` |
    | **VAL + Lockbox Total** | **Eval Confirm + Blind External Lockbox** | **`~6,344–6,778s <= 7,200s`** |

- **Binding Gates & Stop Rules (Exact Code Constants):**
  - **Stage-A DEV Gate (`evaluate_g1_v2_dev_gate`):** `G0_raw` T1 `DEV_GUARD_32` in `[0.15, 0.70]`, `G0_raw` T2 `DEV_CGATE_G2` in `[0.05, 0.70]`, `G1` beats `G0_raw` on `DEV_GUARD_32` (`gain >= +8.0 pp`, one-sided McNemar `p <= 0.05`), `>= 2` admitted clusters, `0` chat gross losses, `<= 1` ret_coding gross loss, `trunc <= 5%`, `raw_think == 0`.
  - **Stage-B Saturation Gate (`MAX_G1_TIER2_TURN0_RATE = 0.70`):** `G1` T2 Turn-0 `<= 0.70` and `>= 2` clusters with sufficient Stage-B fixes (`--stage-b-pos-all-solved`).
  - **Stage-B Eval Confirm (`PROMOTE`):** `G2` strictly beats ALL 5 comparators (`G0_raw`, `G1`, `frozen_G0`, `placebo_wrong_route`, `placebo_shuffled`) with one-sided exact paired `p <= 0.05` on `EVAL_TIER2_24` (IUT), non-regressing on `EVAL_TIER1_16`, `EVAL_OOD_16`, `RET_CODING_48`, `OOF_CHAT_64`, `trunc <= 5%`, `raw_think == 0`.
  - **External Confirmation (`WEIGHT_RSI_CONFIRMED`):** Blind single-use `environment-lab @ cdd5880` `python-repo-t2` aggregate verdict confirms `G2` vs all 5 comparators (`0` forged claims, `0` leaked fields, verified `E_LOCKBOX_REPLAY_REFUSED` on 2nd replay).
