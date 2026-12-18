# Stage-0 Preregistration: `Nemotron-RoutedSkill-RSI-v6` (Path A Difficulty-Ladder `K = 4` — 100% Same-Server `--enable-lora` Parity)

- **Status:** Frozen Pre-GPU Preregistration (Directly Fixing Cross-Server `--enable-lora` Drift Proved in `v5` `Vault Note 83`)
- **Date:** 2026-12-06
- **Regime:** `sleep_consolidation` (`--enable-experiment`, `teacher_calls = 0`, zero retrieved helpers at evaluation, `0.0` existing-campaign `α` spent, production bundle `5c2461cf…` untouched)
- **Base Model:** `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`

## 1. Exact Surgical Fixes Over `v5` (Zero Gate Loosening, Zero Cross-Server Drift)

`v5` (`Vault Note 83`) proved that `14`-step `G1` crushes `DEV_GUARD_32` at bit-exact same-server `B = 1` (**`15/32 → 21/32`, `7W:1L`, `+18.75 pp`, `p1 = 0.0352`**, `bitpack 8/8`, `parity 7/8`, `0W:0L` on all `16/16` unrouted prompts), while exposing a subtle vLLM serving bug: comparing `G0_raw` on non-LoRA `gb10-node-1:8101` against `G1` on `--enable-lora` `gb10-node-2:8102` injects Punica-kernel drift (`3/16` flips on untouched `base_model`).

`v6` eliminates that bug permanently and saves `~750s` of `DEV` budget:
1. **100% Same-Server `--enable-lora` Parity Everywhere:** Remove the separate `gb10-node-1` baseline stage entirely. Both `G0_raw` (`router = None`) and `G1` / `G2` / controls run on the **exact same `gb10-node-2:8102` `--enable-lora` vLLM container** for `CG1`, `CG2`, `DEV_GUARD_32` (`B = 1`), `EVAL_CONFIRM` (`B = 1`), `OOF_CHAT_64` (`B = 1`), `RET_CODING_48` (`B = 1`), and `blind_lockbox` (`B = 1`).
2. **`repair_turns = 3` on `search-g1` (`repair_temp = 0.85`):** Adds only `~14` extra calls (`~60s`) so `3–4` clusters reliably clear `>= 3` recoveries (giving `G1` positive transfer into `>= 3` Tier-2 families).
3. **Stage-B Step Budget (`8 / 12 / 8`):** `g2_c* = 8` steps (`lr = 2.8e-4`, warm-started from `g1_c{c}`), `placebo_c* = 8` steps (`lr = 2.8e-4`, warm-started from `g1_c{c}`, cross-cluster deranged CPU `exec_pass_rate <= 0.05`), `frozen_c* = 12` cold steps (`lr = 2.6e-4`, `+50%` more Stage-B steps than `g2`) — keeping worst-case 4-cluster `DEV` safely under `7,200s`.

## 2. Corpus, Gates & Budget

- **Fresh Zero-Overlap Seed:** `base_seed = 2026121800` excluding `100%` of `v1`, `v2`, `v3`, `v4`, AND `v5` `EVAL_CONFIRM` manifests (`448` prior eval fingerprints excluded), verified `0` leaks by Rust `data-lab audit-multigen-lineage`.
- **All Binding Gates Unchanged:** Same `g1-dev-gate` (`len(admitted_g1) >= 2`, `DEV_GUARD_32` `>= +6.0 pp` & `p1 <= 0.10`, `0` chat losses, `<= 1` coding loss, `trunc <= 5%`, `think == 0`, `distinct >= 90%`), `search-stage-b` (`g2_turn0_rate <= 0.70`, `>= 2` clusters with `>= 3` recoveries), pre-VAL `>= 2` strictly upgraded clusters (`g2_c{c} != g1_c{c}`), `EVAL_CONFIRM` 5-contrast Berger IUT (`p1 < 0.05`) on bit-exact `B = 1` `EVAL_TIER2_48` + `EVAL_TIER1_16` + `EVAL_OOD_16` + same-server `B = 1` retention, and conditional 48-task 6-arm blind external `environment-lab` `python-algo` lockbox at `B = 1`.
- **Budget Projection:**
  - `DEV`: `search_g1 (750s)` + `train_g1 (980s)` + `gate_g1 (1,710s)` + `search_stage_b (750s)` + `train_stage_b (1,410–1,736s)` + `gate_stage_b (900s)` = **`6,500–6,826s <= 7,200s`**.
  - `VAL` (100% Bit-Exact Same-Server `B = 1` incl. `G0`+`G2` Retention & 6-arm Blind Lockbox): **`6,076s <= 7,200s`**.
