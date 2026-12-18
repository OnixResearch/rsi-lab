# Stage-0 Preregistration: `Nemotron-Latent-v2` (Co-Adapted Mamba-2 Receiver LoRA + Contrastive Self-Solved Alignment + Exact Per-Head Norm-Matched 23L SSM Telepathy)

- **Wave ID:** `Nemotron-Latent-v2` (Wave 3 of 3 sequential flagship waves)
- **Date:** 2026-12-05
- **Regime:** Default-off `regime = "latent_telepathy"` (`--enable-experiment`, `teacher_calls = 0`, `0.0` existing-campaign `α` spent, production Harbor/Rust bundle untouched; `<= 7,200s` DEV and `<= 7,200s` VAL GPU budget on `gb10-node-2`).
- **Base Model:** Pinned `G0*` (`NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`, SHA `67f21da80ce245a3e24967f54eef3fa10e67a63eba16ef19a2d0569f06103f50`).
- **Target Provenance:** Strictly DEV-only self-solved verified `noble-ssa/0` completions harvested from `G0*` itself on `DEV_LATENT_TRAIN (N = 96)` (`teacher_calls = 0`, `0%` overlap with `DEV_LATENT_GUARD (48)` / `EVAL_LATENT_96 (96)` / blind `environment-lab` lockbox; `data-lab` `0`-leakage verified).

---

## 1. Exact Remedies to All Three `Nemotron-Latent-v1` Findings (`docs/vault/71-*.adoc`)

1. **Co-Adapted Receiver LoRA (`MambaReceiverLoRA`, `r = 8`, `~0.6M` params) + Counterfactual-Margin Contrastive Training:**
   - Attach zero-initialized `r = 8` LoRA adapters strictly to the upper 11 Mamba-2 layers (`[28, 30, 32, 35, 37, 39, 41, 44, 46, 48, 50]`, `backbone.layers.{l}.mixer.out_proj`) co-trained jointly with the `shared_cross_layer_manifold` (`0.45M` params, `<= 256 B` STE int8 wire) on `DEV_LATENT_TRAIN` self-solved trajectories (`teacher_calls = 0`).
   - **Counterfactual-Margin Contrastive Loss:** Minimize `L_pos + 1.5 * relu(0.35 - (L_cf - L_pos)) + 1e-2 * ||W_recv||_F^2`, where `L_pos` is token NLL on self-solved `y*_i` under correct Scout packet `c_i` and `L_cf` is token NLL on the same `y*_i` under within-family wrong-task donor packet `c_{π(i)}`.
   - **Fair Control Invariance:** At evaluation time, `active_transfer`, `counterfactual_swap`, `p_theta_zero`, `scout_prefill_only`, and `placebo_norm_matched` ALL run with the **identical** co-adapted receiver LoRA weights enabled — so any generic `noble-ssa/0` LoRA skill gain appears equally in controls and cannot masquerade as latent communication!
2. **Exact Per-(Layer, Head) `S_own` Spherical Norm-Matched Injection (`E_SSM_NORM_MISMATCH = 0`):**
   - Rescale every `(layer, head)` slice of decoded Scout injection `inj` to match Patcher `S_own`'s exact per-head Frobenius norm (`rel_err < 1e-4`), blend `(1 - α) S_own + α inj_matched` (`α = 0.20`), and project back onto the per-head sphere of radius `||S_own||_F` so Rust `inference-lab --validate-ssm-state` (SSM-v2) passes `VALID` with `0` `E_SSM_NORM_MISMATCH`.
   - `blend_with_zeros` (`(1 - α) S_own`) remains unnormalized to explicitly isolate v1's norm-damping confound.
3. **Fixed `batch_size` Field in `batch_jitter_observations` + Tight Single-Config DEV Budget (`<= 4,500s <= 7,200s`):**
   - Emit explicit `"batch_size": 1` / `"batch_size": 4` on every batch-jitter observation so Rust `inference-lab --audit-batch-jitter` passes `VALID`.

---

## 2. Binding DEV Continuation Gate (`DEV_LATENT_GUARD`, `N = 48`)

`EVAL_LATENT_96 (N = 96)` and the single-use external `environment-lab` lockbox remain strictly sealed (`0.0s` spent) unless ALL five DEV clauses hold simultaneously on `DEV_LATENT_GUARD (48)`:
1. **Strict Semantic Control Beat:** `active_transfer - max(blend_with_zeros, counterfactual_swap, p_theta_zero, scout_prefill_only) >= +4` (`>= +8.3 pp` over EVERY control arm!).
2. **A/A Noise Floor:** `<= 1 / 48` discordant pairs (`<= 2%`).
3. **Rust `inference-lab` Clean:** Both `--audit-batch-jitter` (`VALID`) AND `--validate-ssm-state` (SSM-v2, `0` `E_SSM_NORM_MISMATCH`, `0` `conv_state` leak) pass `VALID` on every audited arm.
4. **Zero Chat/Skill Regression:** `OOF_36` under active co-adapted receiver LoRA + neutral injection incurs `0` gross losses (`gross_losses == 0`).
5. **Budget & Hygiene:** `DEV <= 7,200s`, `0` raw think IDs (`12`/`13`), `trunc <= 5%`.

- **Orchestration:** 11-node Lattice Nickel DAG (`workflows/nemotron-latent-v2.ncl`).
