# Stage-0 Preregistration: Powered 3-Spark Parallel Zero-Gradient Closed-Form Weight-Space RSI (`v3`, `n = 48` Held-Out Tier-3 EVAL)

- **Date:** 2026-12-27
- **Backbone:** `Ash-Eriga/Inkling-2-Mini-Thinkingless` (`NVFP4/MXFP8`, Apache-2.0) replicated across **all 3 DGX Spark GB10 nodes** (`vllm/vllm-openai:qwen4 --language-model-only --reasoning-parser inkling`).
- **Parent Evidence (`v2.1`, Vault 201, Mneme `seq 538`):** On `n = 24` Tier-3 EVAL, zero-gradient `ws_r4_s0p35` (`optimizer_updates = 0`, `teacher_calls = 0`, `min_r_eff = 4.0`, `pairs_used = 9`) lifted accuracy `14/24 (58.3%) → 18/24 (75.0%)` (`+16.7pp`, `0` cutoffs), beat exact norm-matched orthogonal control `18/24` vs `13/24` (`+20.8pp`, `6W:1L`, `p = 0.0625`), and retained `8/8` in-sample + `8/8` strictly held-out unseen `anchor_gen2_tier2` (`0L`), holding at `HOLD` solely due to `n = 24` statistical power and `WS_CTRL_ORTH`'s `2/24` cutoffs at `max_tokens = 6144`.
- **Orchestration:** Canonical 19-node 3-Spark parallel Lattice Nickel DAG ([inkling2_weight_space_rsi_3spark.ncl](../../workflows/inkling2_weight_space_rsi_3spark.ncl)) using `Merge("all")` across Sparks 1/2/3, native `Condition` (`STOP_DEV_GOLDILOCKS` + `STOP_DEV`), upstream `Merge("settled")` (`OnixResearch/lattice@202b72c9`) → `restore-fleet-3spark`, offline `--network none` harvester, Phase-2 `CaEvalMemoCache`, and `--record-cassette`.

## 1. Prospective `v3` Design Parameters

1. **Zero-Overlap Powered Split (`base_seed = 2026122704`):**
   - `DEV`: `24` tasks (`4` per family × `6` Tier-3 Noble v3 Hard Systems-Kernel families).
   - **Held-Out `EVAL`: `48` tasks (`8` per family × `6` families — `2×` statistical power vs `v2.1`)!**
   - `0%` normalized-spec-body `SHA-256` overlap against `v1`, `v2`, `v2.1`, and ALL prior `data/evidence/**/*.jsonl`; live `72/72 (100%)` positive control & `0/72 (0%)` stub kill control enforced in Node 0.
2. **Single Unified Decode Cap (`AGENTS.md §6.2c`):** `max_tokens = 8192` across EVERY stage (DEV search, DEV screen, EVAL, in-sample `anchor_gen1_tier1`, strictly held-out `anchor_gen2_tier2`) — giving `+2,048` tokens of extra headroom so even `WS_CTRL_ORTH` stays `<= 5%` cutoffs.
3. **Zero-Gradient Closed-Form Solver & Causal Control:** `optimizer_updates = 0`, `teacher_calls = 0`, `0.0` existing-campaign `α` spent; pass-aligned `(layer_id, pass_idx)` harvesting (`L0,11,12,16,17`, `max_comp_tokens = 192`, `rank = 4`, `min_pairs >= 4`, `min_r_eff >= 4`, `scales = 0.15, 0.35, 0.75`, exact norm-matched orthogonal control `norm_ratio = 1.0`, `|cos_ec| < 1e-5`), offline `--network none` container.
4. **3-Spark Parallel Execution & Sprint-22+ Caps:**
   - DEV screen 3-way parallel (`workers = 16`): Spark 1 (`G0_raw` + `s0p15`), Spark 2 (`s0p35`), Spark 3 (`s0p75`).
   - Held-out `EVAL` (`n = 48`) + Retention 3-way parallel (`workers = 16`): Spark 1 (`G0_raw` + anchors, memoized), Spark 2 (`WS_G1` + anchors), Spark 3 (`WS_CTRL_ORTH`).
   - Caps: `<= 5,400s` cumulative DEV worker-seconds and `<= 5,400s` cumulative EVAL + retention worker-seconds (strictly within `AGENTS.md §1` Sprint-22+ `7,200s` ceiling; ~`30–40 min` wall-clock on 3 Sparks!).

## 2. Binding Promotion Gate (`WS_G1_PROMOTE` — Single-Gen `G0 → G1` Milestone)

Requires ALL of:
1. `max_trunc_rate <= 0.05` across `EVAL` (`n = 48`) AND both retention suites (`anchor_gen1_tier1` in-sample, `anchor_gen2_tier2` strictly held-out `0%` in `X_zero`).
2. `0` paired regressions on BOTH `anchor_gen1_tier1` (`8/8`) AND strictly held-out `anchor_gen2_tier2` (`8/8`).
3. `WS_G1 > G0_raw` on held-out `EVAL` (`n = 48`): `net > 0` AND exact one-sided paired `p_one_sided <= 0.05` AND error-free Lean-4 CA `rsi_paired_gate` `admit == true`.
4. `WS_G1 > WS_CTRL_ORTH` on held-out `EVAL` (`n = 48`): `net > 0` AND exact one-sided paired `p_one_sided <= 0.05` AND error-free Lean-4 CA `rsi_paired_gate` `admit == true`.
*(If `WS_G1_PROMOTE` clears, next wave tests causal stacked `G0 → G1 → G2` inheritance + blind single-use external `environment-lab` lockbox.)*

## 3. Upstream Friction Audit

`Upstream Friction: OnixResearch/lattice: MergePolicy::Settled fixed upstream in 202b72c9 & adopted in 00dcfc51; vllm/vllm-openai:qwen4 vision encoder fails GB10 flash_attn_varlen_func (--language-model-only bypass) & --lora-dtype requires bfloat16/float16; kiln: kiln-fleet CLI EACCES on iroh-secret.key (MCP kiln_claims works); OnixResearch/noble-lang: local commit 627fc295 unpushed awaiting explicit user permission`
