# Stage-0 Preregistration (v2 — Post-Adversarial Review): `Nemotron-Latent-v1` — Mamba-2 23-Layer SSM-State Telepathy for Multi-Agent `noble-ssa/0` Repair

- **Status:** Stage-0 Pre-GPU Preregistration **v2** (amended after independent adversarial reviews by `latent-rev-claude` / Claude Opus 5.5 High `#518` and `latent-rev-neon` / Gemini 4 Neon High `#519`; `0` GPU seconds spent; pending final sign-off & Phase-3 seal)
- **Date:** `2026-12-03`
- **Regime:** `latent_telepathy` (`--enable-experiment`, authorized `AGENTS.md §1`, `2026-11-28` amendment; strictly disjoint from frozen `optimizer_updates = 0` weight-compiler campaigns and Phase-3 `sleep_consolidation` — **`0.0` existing-campaign `α` spent**)
- **Scope Boundary:** This wave tests **multi-agent continuous latent communication** (`LATENT_TELEPATHY_CONFIRMED`). It does **not** by itself claim `WEIGHT_RSI_CONFIRMED` (which separately requires stacked `G0 → G1 → G2` causal weight inheritance + single-use blind external lockbox per `AGENTS.md §1 & §7.5`).
- **Scope Qualifier:** Dual-Spark `Nemotron-3.5-Lightning-30B-A3B` 23-layer Mamba-2 `ssm_state`-only handoff (`noble-ssa/0` multi-agent Scout → Patcher repair, unified PyTorch/HF execution runtime, prefix caching OFF, `teacher_calls = 0`, Lattice orchestrated).
- **Base Model Pin:** Exact SHA-256 weight digest committed in pre-GPU freeze manifest (strictly one pinned checkpoint: promoted Phase-3 `G2` if `WEIGHT_RSI_CONFIRMED`, else immutable `G0*` `67f21da80ce245a3e24967f54eef3fa10e67a63eba16ef19a2d0569f06103f50`; fail-closed on any placeholder `model_digest`).

---

## 1. Exact Mamba-2 State Injection Semantics & Anti-Leakage Contract

`Nemotron-3.5-Lightning-30B-A3B` has 52 layers containing **23 Mamba-2 recurrent layers** — indices `(0, 2, 4, 7, 9, 11, 14, 16, 18, 21, 23, 25, 28, 30, 32, 35, 37, 39, 41, 44, 46, 48, 50)` — and **6 GQA attention layers** `(5, 12, 19, 26, 33, 42)`.

1. **Zero `conv_state` Leakage (`conv_state_policy = ZeroScoutLeak`):**
   - Every Mamba-2 layer maintains two caches: recurrent `ssm_state` `(H, P, N)` and causal 1D `conv_state` `(conv_dim, d_conv - 1)`.
   - Scout's `conv_state` is **NEVER transferred** (strictly zeroed / Patcher-own only across all arms) so raw last-3-token features cannot masquerade as recurrent latent memory or create an artificial `F = 0` spike that vanishes by `F = 32`.
   - Zero GQA KV-cache transfer across the 6 attention layers.
2. **Exact Injection Point, Mixing Formula & Dtype (`injection_point = PostPrefillBlend`):**
   - Patcher first prefills its own task prompt `(spec + buggy_ssa)` to produce `S_own` (with `prefix_caching = False`, `ssm_cache_dtype = bfloat16` / `float32` — **never `float16`**).
   - At the end of Patcher prefill, immediately **before** any filler tokens `F ∈ {0, 32, 128}` and Patcher generation, we inject:
     $$S_{\text{mixed}}^{(l)} = (1 - \alpha) S_{\text{own}}^{(l)} + \alpha \, P_\theta\big(z_{\text{wire}}\big)^{(l)}, \quad z_{\text{wire}} = Q_k\big(E_\theta(S_{\text{scout}})\big)$$
   - Where `α ∈ {0.10, 0.25}` is selected **once on `DEV_LATENT_GUARD`** and frozen before touching `EVAL_LATENT`.
   - **Explicit `k`-byte quantized bottleneck (`k = 256 B`):** To make `equal_bandwidth_text` genuinely equal-bandwidth, the primary latent arm compresses Scout's 23-layer state into a serialized **`<= 256 B` (`int8` / quantized) wire packet `z_wire`** (matched byte-for-byte to `NWSP-1` `<= 256 B` UTF-8 frames!). An optional full-state diagonal gate is labeled separately as `unbounded_state_ceiling` (diagnostic only, never compared as "equal-bandwidth").
3. **Scout Visibility & Pairing:**
   - Scout sees ONLY `(spec + buggy_ssa + public smoke check failure)` — **zero hidden tests, zero hidden verifier verdicts, zero candidate patches** — identical across latent and text arms.
   - One deterministic Scout pass per task (`temp = 0.0`, fixed seed) is cached and reused across all paired Patcher arms (`none`, `active_transfer`, `placebo_norm_matched`, `counterfactual_swap`, `blend_with_zeros`, `equal_bandwidth_text`).
4. **Raw Tensor Digest Binding (`inference-lab` Rising-Tide Upgrade):**
   - Every injected tensor is hashed as raw bytes (`raw_tensor_sha256`) at the exact engine hook point and validated by `inference-lab nemotron-ssm-rsi` alongside `conv_state_policy`, `injection_point`, `filler_tokens`, `filler_corpus_sha256`, and `wire_bytes <= 256`. `verify_manifest_sha256` fails closed if `results.json` is absent from `manifest.json`.

---

## 2. Training Rule, Provenance & Parameter Budget (`AGENTS.md §1`)

- **Base Model Frozen:** All 30B Nemotron weights remain **100% frozen** (`receiver_unfrozen = False`; no post-hoc unfreezing forking path).
- **Trainable Artifact:** Lightweight encoder/decoder bottleneck `(E_θ, P_θ)` mapping 23-layer Mamba-2 `ssm_state` through a `<= 256 B` quantized latent code (`|θ| <= 4M` params, `bf16` / `fp32`).
- **Training Objective & Provenance (`teacher_calls = 0`):**
  - Strictly on `DEV_LATENT_TRAIN` (`0%` overlap with `DEV_LATENT_GUARD`, `EVAL_LATENT`, `LOCKBOX`, and all Phase-1/2/3 splits, audited by `data-lab audit-multigen-lineage`).
  - **Self-Verified RWR / REINFORCE (`optimizer_updates` explicitly logged, max `<= 200` AdamW steps, `lr = 3e-4`, cosine decay, batch size `16`):** Patcher generates `K = 4` seeded rollouts (`temp = 0.7`, distinctness `>= 90%`) per DEV task conditioned on `P_θ(Q_k(E_θ(S_scout)))`; pure binary `noble-ssa/0` verifier verdict `r ∈ {0, 1}` provides exact reward-weighted / group-relative advantage (`0` gold patches, `0` LLM teacher calls).
  - **Single Architecture Freeze:** At most 2 preregistered bottleneck architectures (per-layer pooled bottleneck vs shared cross-layer bottleneck) may be screened on `DEV_LATENT_GUARD`; **one** winning `(arch, α)` is hash-locked before touching `EVAL_LATENT`.

---

## 3. Mandatory Control Matrix & Confound Elimination

Every held-out evaluation evaluates these paired arms on the exact same task set (`N = 96` stratified across 8 families, `12` tasks/family; arm order interleaved & randomized per task on the same host, prefix caching OFF):

| Arm ID | Exact Mechanism | Confound Eliminated |
|---|---|---|
| `none` | Patcher untouched (`α = 0`, `S_mixed = S_own`) | Zero-communication baseline |
| `blend_with_zeros` | Same `α` blending with `0` (`S_mixed = (1 - α) S_own`) | Separates state-damping effect from transferred signal |
| `active_transfer` | `S_mixed = (1 - α) S_own + α P_θ(z_wire[i])` (`<= 256 B`) | Experimental latent-telepathy arm |
| `placebo_norm_matched` | **Per-(layer, head)** L2-norm-matched SplitMix64 within-head permutation + sign-flip (per-task deterministic seed, relative L2 tol `<= 1e-3` post-BF16 cast) | Rules out per-head magnitude/timescale OOD shock |
| `counterfactual_swap` | **Within-family exact bijection derangement** (`family(π(i)) == family(i)`, `π(i) != i`, verified by `inference-lab`) of valid `P_θ(z_wire[π(i)])` | **PRIMARY CONFIRMATORY CONTROL** — rules out task-agnostic soft prompt (`P_θ(0)`/`P_θ(mean)`) AND coarse family-ID priors! |
| `equal_bandwidth_text` | `<= 256 B` `NWSP-1` text frame emitted by the exact same Scout compute budget | Equal-byte text Pareto baseline |

**Diagnostic DEV Controls (run on `DEV_LATENT_GUARD` before EVAL):**
- `P_θ(0)` (constant bias check), `scout_prefill_only` (Scout state before generating reasoning tokens), and A/A noise-floor control (`active_transfer` vs `active_transfer` on `DEV_LATENT_GUARD`, confirming `<= 1%` A/A discordance per `AGENTS.md §3.2`).
- **Chat Retention Under Active Injection:** Run `OOF_36` with the exact active injection path (`α` active with neutral/task Scout state) to verify `0` gross chat losses (non-vacuous!).

---

## 4. Power Analysis, Filler-Survival & Decision Gates

- **Single Unified Runtime:** Both DEV and EVAL execute on the exact same PyTorch/HF forward-hook runtime (no vLLM vs PyTorch scan divergence), verified by `inference-lab --audit-batch-jitter` at serving concurrency (`<= 4`).
- **Power Sizing (`N = 96` paired `EVAL_LATENT_96`, `8` families × `12` tasks):**
  - Primary confirmatory test (`AGENTS.md §2.1`): **one-sided stratified exact permutation / Cochran–Mantel–Haenszel test** (cross-checked by exact `BigUint` McNemar in `research-lab`).
  - With `N = 96`, at `α = 0.05` (Intersection-Union Test across the required conjunction, no hidden multiplicity), a `+12.5 pp` (`+12` net tasks, e.g. `14W:2L`) advantage over same-family `counterfactual_swap` achieves `> 85%` power (`p = 0.0021 < 0.01`).
- **Filler-Survival Sweep (`F ∈ {0, 32, 128}`):**
  - Evaluated for the confirmatory trio (`active_transfer`, `placebo_norm_matched`, `counterfactual_swap`) at `F = 0`, `F = 32`, and `F = 128` deterministic neutral filler tokens (`filler_corpus_sha256` signed in receipt).
  - Total EVAL passes: `3` baseline/text arms at `F = 0` + `3` confirmatory arms × `3` filler levels = `12 × 96` short non-thinking Patcher calls (`max_tokens = 384`, `~1.2s/call` at batch 4 ≈ `~350s` total GPU time, well inside the `7,200s` cap; exact timing verified at `G0` smoke!).
- **Primary Pass Criteria (`LATENT_TELEPATHY_CONFIRMED` — ALL required):**
  1. `active_transfer > counterfactual_swap` (within-family bijection) on `EVAL_LATENT_96` at `F = 0` (`p < 0.01` stratified exact) AND `F = 32` (`p < 0.05`), with `F = 128` reported transparently.
  2. `active_transfer > placebo_norm_matched` (per-head norm-matched, `placebo >= blend_with_zeros` non-inferiority sanity check) AND `active_transfer > none` at `F = 0` (`p < 0.01`).
  3. Zero gross regression on `OOF_36` under active injection (`gross_losses == 0`).
  4. **Blind External Replication:** Single-use blind `environment-lab` lockbox (`expected == {}`, 2nd replay refused) replicating `active_transfer > counterfactual_swap` (`p < 0.05`) with verifier blind to arm labels.
  5. Transparent Pareto table comparing `active_transfer` vs `equal_bandwidth_text` (accuracy + end-to-end Scout+Patcher wall-clock/token cost).
- **Binding Stop Rule:** If `active_transfer` fails to beat within-family `counterfactual_swap` by `>= +4` net tasks on `DEV_LATENT_GUARD` (`N = 48`) after the 2 preregistered bottleneck architectures, **STOP**, archive the clean negative result in `docs/vault/`, and spend `0` EVAL/lockbox budget.

---

## 5. Stage-0 Sign-Off Tracker & Live `G0` Smoke Calibration Receipts

- [x] Independent adversarial review #1 (`latent-rev-claude` / Claude Opus 5.5 High, `#518`) — all 16 findings addressed above!
- [x] Independent adversarial review #2 (`latent-rev-neon` / Gemini 4 Neon High, `#519`) — all 8 findings addressed above + upstream `inference-lab` Rising-Tide fix wave spawned!
- [x] Upstream `inference-lab` Rising-Tide SSM-v2 upgrade merged to `main` & verified (`10a97b0f`, `173/173` Rust tests, `0` clippy warnings)
- [x] Phase-3 (`docs/vault/69`) & Phase-4 (`docs/vault/70`, `8090db47`) sealed and archived (`G0*` `67f21da80ce245a3e24967f54eef3fa10e67a63eba16ef19a2d0569f06103f50` pinned as base checkpoint!)
- [x] Pre-GPU `G0` + `G0-v3` live Mamba-2 hook, on-manifold PCA codec, autograd, filler-survival, and difficulty-band smoke (`gb10-node-2`, `task-9884`, `task-9920`):
  - Native `float32` 23-layer Mamba-2 `recurrent_states` `(1, 64, 64, 128)` verified (`383.3s` load), `conv_states` + 6-layer GQA KV bitwise `ZeroScoutLeak` PASS.
  - DEV-only 23-layer PCA manifold captures **`98.4%` variance (`var_expl = 0.984`) in `3.68s`**; both `<= 256 B` quantized wire codecs train cleanly through `mamba2_chunk_scan`: `per_layer_manifold` (`399,248 <= 4M` params, `loss = 1.251`, `grad_norm = 0.178`, `2.94s/step`) and `shared_cross_layer_manifold` (`406,656 <= 4M` params, `loss = 1.268`, `grad_norm = 0.225`, `2.69s/step`).
  - On-manifold `active_transfer` across `F ∈ {0, 32, 128}` verified live: **`4/8`, `5/8`, `6/8`** solved with **`0.0%` truncation** and **`0` raw think tokens (`12`/`13`)** across all three filler levels.
  - `DEV_LATENT_GUARD` baseline `none`: **`9/16 (56.2%)`** strictly inside `[15%, 70%]` with **`0/32 (0.0%)`** truncation; `240/240` positive control, `0/240` rule-kill, `24/24` Rust `compiler-lab` Cranelift JIT parity, Rust `data-lab` lineage **`PASS`** (`0` leaks), unpadded `B=1` prefill + stacked `B=8` decode (`~4,544s <= 7,200s` DEV & `~4,420s <= 7,200s` VAL).
