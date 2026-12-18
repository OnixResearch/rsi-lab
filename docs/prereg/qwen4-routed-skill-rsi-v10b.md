# Preregistration — `Qwen4-RoutedSkill-RSI-v10b` (Sprint 70b: `v10` + Unified Qwen4 `repetition_penalty = 1.05`)

- **Wave ID:** `Qwen4-RoutedSkill-RSI-v10b`
- **Workflow DAG:** `workflows/qwen4-routed-skill-rsi-v10b.ncl` (16-node typed Lattice Nickel DAG)
- **Delta from `v10` (`f6d76ce1`, `STAGE0_APPROVE`):** `v10` cleanly aborted in DEV (`0.0s` VAL, `0` lockbox spend) at `gate_g1` with `VOID_HARNESS_DEFECT: same-server G0_raw DEV baseline pooled_trunc = 0.0556 (4/72) > 0.05` due to greedy 4096-token repetition loops on `Qwen/Qwen4-35B-A3B-FP8`. `v10b` adds a single unified decode parameter (`repetition_penalty = 1.05` in `tools/nemotron-rsi/sleep_scale_stage.py:_vllm_generate` for `model_arch == "qwen4_moe_fp8"`, unit-tested in `tests/test_qwen4_routed_skill.py`, applied identically across all stages and all 6 arms), fresh `base_seed = 2027031050`, and excludes `v10`'s `eval_confirm_manifest.jsonl` (`43` excluded prior EVAL manifests).
- **Live Pre-GPU DEV Verification (`n = 72` DEV baseline prompts):**
  - Cross-host bit-exactness (`gb10-node-1` vs `gb10-node-3`): `exact_token_id_match = True` (`len = 756`).
  - Pooled truncation cut in half: `4/72 (5.56%)` → **`2/72 (2.78% <= 5.0%)`**.
  - Difficulty bands squarely inside `[15%, 70%]`: `CG1 = 8/24 (33.3%)`, `CG2 = 5/16 (31.2%)`, `GUARD = 9/32 (28.1%)`.
- **All Other Terms Identical to `v10` (`docs/prereg/qwen4-routed-skill-rsi-v10.md`):** `--ladder t3_to_t4`, DEV-verified Arm-C Stage-B consolidation (`--g2-steps 18 --frozen-steps 18 --g2-lr 2.8e-4 --frozen-lr 2.8e-4 --kl-beta 0.025 --stage-b-pos-all-solved`), `EVAL_TIER4_32`, `6`-cohort (`24`-task / `384`-hidden-test) blind single-use `environment-lab python-algo-t4` lockbox (`ac82e7a`), `regime = "sleep_consolidation"`, `teacher_calls = 0`, `0.0` existing-campaign `α` spent, `DEV <= 7,200s`, `VAL + lockbox <= 7,200s`, production bundle `5c2461cf…` untouched.
- **Upstream Friction:** `none` (`OnixResearch/environment-lab @ ac82e7a`, `lattice @ e25965be`, `data-lab @ 2cb1f15`, `mneme @ 15eb7283` all clean on `main`).
