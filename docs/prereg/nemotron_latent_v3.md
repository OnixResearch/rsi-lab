# Stage-0 Preregistration: `Nemotron-Latent-v3` (Strict Partial-Observability Mamba-2 23L SSM Telepathy)

- **Wave ID:** `Nemotron-Latent-v3` (Pillar 3 of the Rising-Tide Flagship Suite)
- **Date:** 2026-12-05
- **Regime:** Default-off `regime = "latent_telepathy"` (`--enable-experiment`, `teacher_calls = 0`, `0.0` existing-campaign `α` spent, production Harbor/Rust bundle untouched; `<= 7,200s` DEV and `<= 7,200s` VAL GPU budget on `gb10-node-2`).
- **Base Model:** Pinned `G0*` (`NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`, SHA `67f21da80ce245a3e24967f54eef3fa10e67a63eba16ef19a2d0569f06103f50`).
- **Target Provenance:** Strictly DEV-only self-solved verified `noble-ssa/0` completions harvested from untouched `G0*` itself given Scout's private operational spec on `DEV_LATENT_TRAIN (N = 128)` (`teacher_calls = 0`, `0%` overlap with `DEV_LATENT_GUARD (48)` / `EVAL_LATENT_96 (96)` / blind `environment-lab` lockbox; compiled Rust `data-lab audit-multigen-lineage` **`PASS` `0` leaks**).
- **Evolving Artifact:** Jointly co-adapted `shared_cross_layer_manifold` `<= 256 B` STE int8 SSM codec (`0.45M` params) + upper 11 Mamba-2 layers `[28, 30, 32, 35, 37, 39, 41, 44, 46, 48, 50]` `r = 8` `ReceiverLoRALinear` on `mixer.in_proj` + `mixer.out_proj` (`~1.74M` LoRA params, total `~2.19M <= 4M`), paired with exact per-(layer, head) spherical L2 norm-matched SSM blending (`α = 0.20`, `0` `conv_state` leak, `0` GQA KV-cache transfer).

---

## 1. Root-Cause Cure for `Nemotron-Latent-v2` (`docs/vault/75-*.adoc`)

In `Nemotron-Latent-v2`, exact per-(layer, head) spherical norm-matching passed `5/5 VALID` in Rust `inference-lab` SSM-v2, `OOF_36` held `34/36` (`0` gross losses), and `A/A` was `0/48`. However, Patcher already saw the complete problem spec in its own prompt (`S_own`), causing both `nll_pos` and `nll_cf` to drop to `0.000` (`counterfactual_swap 24/48 > active_transfer 22/48`).

`Nemotron-Latent-v3` eliminates this information-redundancy confound by construction:
1. **Strict Partial-Observability Task Suite (`tools/nemotron-rsi/latent_v3_tasks.py`):**
   - `8` brand-new BitVec64 `noble-ssa/0` families (`lv3_*`, disjoint from ALL prior waves: `DEV`, `EVAL`, `B3`, `B4`, `P3`, `P3B`, `P3C`, `P3D`, `P4`, `LV1`, `envlab_*`), split into `DEV_LATENT_TRAIN (128 = 8 x 16)`, `DEV_LATENT_GUARD (48 = 8 x 6)`, and `EVAL_LATENT_96 (96 = 8 x 12)`.
   - Every family has `K = 8` mutually distinguishable hidden configurations (`hidden_cfg_id in 0..7`: 2 hidden parameters) plus a strictly monotonic per-variant visible constant `vis_k0 = 101 + variant * 2` guaranteeing `100%` unique prompts, reference SSA, `alpha_ssa_sha256`, and `semantic_fingerprint`.
   - **Scout** sees the redacted skeleton PLUS the private operational dossier (`HIDDEN_1`, `HIDDEN_2`, and 2 private unit-test vectors).
   - **Patcher** sees ONLY the redacted skeleton (`[HIDDEN_1]`, `[HIDDEN_2]`) and candidate domain — **zero** information about the active hidden configuration.
   - **Information-Theoretic Guarantees (CPU-verified before GPU launch):**
     - Positive-control oracle prompt: **`272/272` (`100.0%`)**.
     - Blind Patcher (`none`, `blend_with_zeros`, `p_theta_zero`, `scout_prefill_only`): **`12.5%`** uniform chance, **`<= 16.67%`** (`8/48` on GUARD, `16/96` on EVAL) max deterministic family-constant guesser, rule-kill **`<= 25%`**.
     - Within-family `counterfactual_swap` (hidden-config-disjoint derangement): **`0.0%`** (`0/48` GUARD, `0/96` EVAL) counterfactual-oracle transfer.
2. **Sequence-Level Log-Odds Counterfactual-Margin Contrastive Loss:**
   - Minimizes `nll_pos_mean + cf_lambda * relu(cf_margin_nats - (nll_cf_sum - nll_pos_sum)) + lora_l2 * ||W_recv||_F^2` (`cf_margin_nats = 4.0`, `cf_lambda = 0.25`, `max_steps = 120`, `lr = 2.5e-4`) using hidden-config-disjoint within-family counterfactual donors so the sequence-level log-odds margin is undiluted by visible skeleton tokens.
   - **Fair Shared-LoRA Control Invariance:** At evaluation time, ALL 5 injection arms (`active_transfer`, `counterfactual_swap`, `placebo_norm_matched`, `p_theta_zero`, `scout_prefill_only`) run with the **identical** co-adapted Receiver LoRA weights enabled and identical LoRA-OFF prefill (`S_own`).
3. **Upstream Rust Lab Integrations (Zero Local Workarounds):**
   - `data-lab audit-multigen-lineage`: `0%` leakage across `DEV_TRAIN (128)`, `DEV_GUARD (48)`, `EVAL_CONFIRM (96)` with `--require-teacher-calls`.
   - `inference-lab --audit-batch-jitter` (upstream `01e23d2`, `policy={"require_all_tiers": False}` for `B=1` vs `B=4`) + `--validate-ssm-state` (SSM-v2, `0` `E_SSM_NORM_MISMATCH`, `0` `conv_state` leak).
   - `environment-lab` blind single-use lockbox (`expected == {}`, 2nd replay refused with `LockboxReplayRefusedError`).

---

## 2. Unified Decode, Token Budget & Instrument Invariants (`AGENTS.md §7`)

- **Unified decode path:** `max_new_tokens = 256` (`LV3_UNIFIED_MAX_TOKENS`), `enable_thinking = False`, `temperature = 0.0` (greedy) across all DEV/EVAL/lockbox arms; Scout `max_new_tokens = 64`, wire `<= 256 B`.
- **Instrument gates:** `raw_think_token_hits == 0` (token IDs `12`/`13`), `truncation <= 5%` on both think and answer channels, blind `none` pass rate on `DEV_GUARD <= 25%` (`E_BLIND_PATCHER_LEAK` fail-closed).

---

## 3. Binding DEV Continuation Gate (`DEV_LATENT_GUARD`, `N = 48`)

`EVAL_LATENT_96 (N = 96)` and the single-use external `environment-lab` lockbox remain strictly sealed (`0.0s` spent) unless ALL five DEV clauses hold simultaneously on `DEV_LATENT_GUARD (48)`:
1. **Strict Semantic Control Beat:** `active_transfer - max(none, placebo_norm_matched, blend_with_zeros, counterfactual_swap, p_theta_zero, scout_prefill_only) >= +8` (`>= +16.7 pp` over EVERY control arm!).
2. **A/A Noise Floor:** `<= 1 / 48` discordant pairs (`<= 2%`).
3. **Rust `inference-lab` Clean:** Both `--audit-batch-jitter` (`VALID`) AND `--validate-ssm-state` (SSM-v2, `0` `E_SSM_NORM_MISMATCH`, `0` `conv_state` leak) pass `VALID` on every audited arm.
4. **Zero Chat/Skill Regression:** `OOF_36` under active co-adapted Receiver LoRA + neutral injection incurs `0` gross losses (`gross_losses == 0`).
5. **Budget & Instrument Hygiene:** `DEV <= 7,200s`, `0` raw think IDs (`12`/`13`), `trunc <= 5%` on both think and answer channels across all non-placebo arms, and blind `none <= 25%` (`E_BLIND_PATCHER_LEAK`).

---

## 4. Binding EVAL Promotion Gate (`EVAL_LATENT_96`, `N = 96`) & Lockbox Confirmation

`PROMOTE` to single-use blind external `environment-lab` lockbox requires ALL of:
1. All `EVAL` Rust `inference-lab` SSM-v2 audits `VALID` (`0` errors), `OOF_36 gross_losses == 0`, and full instrument hygiene (`raw_think_token_hits == 0`, `trunc <= 5%` on both channels across all non-placebo `F=0` and `F in {32, 128}` arms, blind `none <= 25%`).
2. Exact stratified one-sided `p1 < 0.01` for `active_transfer` vs `none`, `placebo_norm_matched`, `counterfactual_swap`, AND `blend_with_zeros` at `F = 0`.
3. Strictly positive net gain (`net_gain > 0`) vs `p_theta_zero`, `scout_prefill_only`, AND filler survival (`F = 32` and `F = 128` `active_transfer > counterfactual_swap`).
4. `equal_bandwidth_text` (`<= 256 B` Scout text) is reported co-primarily alongside all controls.
5. `LATENT_TELEPATHY_CONFIRMED` is granted **only** after single-use blind external `environment-lab` lockbox passes AND refuses a 2nd replay (`LockboxReplayRefusedError`).

- **Orchestration:** 11-node Lattice Nickel DAG (`workflows/nemotron-latent-v3.ncl`).
