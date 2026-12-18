# Stage-0 Architecture Roadmap & Preregistration: Nemotron-3.5-Lightning (`30B-A3B-BF16`) `noble-ssa/0` Bootstrap → Cut-the-Cord Gate → Autonomous Forked-Clone Self-RSI

- **Program ID:** `nemotron35-noble-ssa-bootstrap-to-self-rsi-v1`
- **Target Model:** `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (`65.85 GB` BF16, `14` safetensors shards, `23` Mamba-2 + `23` 128-expert MoE + `6` Attention + MTP, `~3B` active parameters/token)
- **Target Synthesis Domain:** **`noble-ssa/0` (`BitVec 64` 12-op SSA IR)** — `i64.add`, `i64.sub`, `i64.mul`, `i64.and`, `i64.or`, `i64.xor`, `i64.shl`, `i64.lshr`, `i64.ashr`, `i64.neg`, `i64.not`, `i64.select` — with `0%` pretraining contamination, millisecond deterministic verification (`noble_ssa_verifier.py` + optional read-only `noble-stepper`, `noble_repo_writes = 0`), exact `E_SSA_*` diagnostics, and strict **public vs. hidden 128-vector BV64 spec-oracle separation**.
- **Active Compute Topology:** `gb10-node-1` (`192.0.2.10`, `100 GiB` free RAM, `2.1 TB` free NVMe — **Parent Host**, port `8101`) ↔ `gb10-node-2` (`192.0.2.11`, `85 GiB` free RAM, `1.8 TB` free NVMe — **Forked Clone Host**, port `8102`), plus `gb10-node-3` for parallel verification/eval shards (`AGENTS.md §5`)
- **Regimes (Strictly Separated per `AGENTS.md §1`):**
  - **Phase 1:** Default-off `--enable-experiment`, `regime = "nemotron_bootstrap"` (`teacher_calls > 0` explicitly logged — Neon swarm teaches `NWSP-1` typed-wire swarm coordination on `noble-ssa/0` & weight-space editing; **zero** self-improvement claim made in Phase 1).
  - **Phase 2 & Phase 3:** Default-off `--enable-experiment`, `regime = "nemotron_autonomous_fork_rsi"` (**`teacher_calls = 0`** strictly enforced — Neon permanently disconnected; autonomous `G0 → G1 → G2` forked-clone self-RSI on `noble-ssa/0`).
- **Existing-Campaign `α` Spent:** **`0.0`** across all frozen-compiler campaign ledgers; production bundle `runs/coord/r2/best/bundle` (`5c2461cf…`), `ratchet.json`, and `data/registry.jsonl` remain untouched; **`noble_repo_writes = 0`**.
- **Prior `Qwen3-8B` Line Status:** **`Qwen3-8B` Wave `W8` Rev 1 (`docs/prereg/sprint24_wave_w8_wiseft_rustcore8.md`) is PAUSED prior to GPU launch (`0.0s` GPU spent on W8; `0.0` existing-campaign `α` spent)** while the lab pivots its flagship weight-RSI line to `Nemotron-3.5-Lightning-30B-A3B-BF16` targeting `noble-ssa/0`.

---

## 1. Plain-English Executive Summary (`AGENTS.md §8`)

**Bottom Line:** We are upgrading our flagship self-improving AI line in **two decisive ways at once**: (1) moving from a dense `8B` model (`Qwen3-8B`) to a sparse `30B` hybrid Mixture-of-Experts model (`Nemotron-3.5-Lightning-30B-A3B-BF16`) so the AI can edit specific experts without breaking what it already knows, and (2) targeting **`noble-ssa/0` synthesis & verification** instead of Rust so there is **0% internet pretraining memorization**, millisecond deterministic verification, and strict hidden 64-bit bitvector (`BV64`) test separation. First, our stronger helper swarm (**Neon**) will explicitly train Nemotron how to talk cleanly in a 3-agent `noble-ssa/0` swarm and how to safely edit its own weights (**Phase 1**). Then we **cut the cord** and test Nemotron completely on its own across 4 strict pass/fail exams (**Phase 2**); only if it passes all 4 exams with **zero Neon help** does it enter **Phase 3**, where a Parent Nemotron on `gb10-node-1` edits and tests Forked Clones of itself on `gb10-node-2` across stacked generations (`G0 → G1 → G2`), culminating in an independent blind single-use external unseen-generator `noble-ssa/0` exam (`environment-lab` lockbox).

### "How Close Are We to Provable RSI?" Ladder

| Step | Proof Milestone | Status | Plain-English Meaning |
|---|---|---|---|
| 1 | **Hardware & Tooling Pipeline Valid** | 🔄 In Progress | Download 65.85 GB Nemotron, build `NWSP-1` wire protocol, `P_null` + WiSE-FT editor, readiness gate, and fork RSI loop. |
| 2 | **Phase 1 — Neon-Swarm Bootstrap** | ⬜ Up Next | Teach Nemotron typed-wire swarm teamwork (Track A) + safe weight-space editing (Track B). *(Not self-improvement yet.)* |
| 3 | **Phase 2 — "Cut the Cord" Readiness Gate** | ⬜ Up Next | Disconnect Neon (`teacher_calls = 0`). Nemotron must pass all 4 strict autonomous exams (`readiness_gate.py`). |
| 4 | **Phase 3 — Stacked Self-RSI (`G0 → G1 → G2`)** | ⬜ Up Next | Parent (`gb10-node-1`) edits Fork (`gb10-node-2`) across 2+ self-improved generations beating frozen `G0` at equal budget + placebo. |
| 5 | **Blind External Lockbox (`environment-lab`)** | ⬜ Up Next | Independent single-use exam (`expected == {}`, 2nd replay refused) confirms **`WEIGHT_RSI_CONFIRMED`**. |

---

## 2. Empirical Motivation: Why `Nemotron-3.5-Lightning-30B-A3B-BF16` Solves `Qwen3-8B`'s Dense-FFN Interference Bottleneck

Every architectural choice in this blueprint rests directly on audited empirical receipts from Sprints 16–23:

| Prior Lab Receipt | Audited Finding | Direct Design Consequence for Nemotron-3.5 |
|---|---|---|
| **Wave `Z16`** ([vault/57](../vault/57-sprint16-s6-spec-oracle-c6-external-lineage-and-z16-killswitch.adoc)) | **`SHELVE_LATENT_SHIP_TYPED_WIRE`**: Compact typed wire (`<= 64 B`) crushed continuous latent telepathy (`48/48` deterministic lowering vs `35/48` latent; `33/64` adapted live text vs `14/64` latent on non-degenerate 16-grid, `p2 = 3.11e-4`). | Standardize Nemotron multi-agent messaging on **compact typed wire (`NWSP-1`)**, never continuous latent bridges. |
| **Wave `U1-Typed`** ([vault/58](../vault/58-sprint17-u1-typed-swarm-w2-pnull-keep-and-c7-dev-futility.adoc)) | Strict `<= 64 B` typed-wire counterexample-directed repair swarm hit **`56/64 (87.5%)`** vs `14/64 (21.9%)` single-agent (**`p2 = 4.55e-13`**, `3.56×` tasks/GPU-s) and beat blind retry (`45/64`, `p2 = 7.39e-3`, `1.79×` tasks/GPU-s), with `0` oversized/malformed frames accepted. | Phase-1 Track A & Phase-3 discovery use a fail-closed **3-role `NWSP-1` Scout → Verifier/Critic → Patcher** loop with exact `E_WIRE_*` rejection firewall. |
| **Wave `W2`** ([vault/58](../vault/58-sprint17-u1-typed-swarm-w2-pnull-keep-and-c7-dev-futility.adoc)) | **`KEEP_PNULL` & `LORA_BEATS_ALGEBRAIC`**: `72`-anchor right-nullspace `P_null` LoRA achieved `64/64` with **`0` sealed-audit losses** vs **`16` losses** for equal-norm unprojected LoRA (`||ΔW||_F = 3.9409`, `p2 = 4.01e-5`), and beat algebraic edits by `+20/64` (`p2 = 1.91e-6`). | Every Nemotron weight edit MUST apply **Sequential-PCA right-nullspace projection `P_null`** (`W_new = W_base + s · P_null(ΔW)`) before BF16 merging. |
| **Wave `W7` Rev 6** ([vault/64](../vault/64-sprint23-w7-rustcore8-rev6-inconclusive-close.adoc)) | First `VALID` end-to-end BF16 consolidation (`auditor18 AUDIT_PASS`, `0/557` mismatches, `OOF_200 = 179/200` `0` gross losses). Raised compile rate **`+8.59 pp`** (`+18` compile→pass wins), yet suffered **`23` regressions (`21.3%` loss rate on `G0` passes)** -> `25W/23L`, `p1 = 0.4427` (`INCONCLUSIVE_UNDERPOWERED`). | Identified dense-FFN interference: updating dense `Qwen3-8B` FFN layers (`L24..=L35`) shifts weights shared by **100%** of tokens, trading compile fixes for logic regressions. |
| **Wave `W8` `DEV_GUARD_128` Trial** ([vault/65](../vault/65-sprint23-w8-dev-guard-128-mechanism-trial.adoc)) | **WiSE-FT `merge_scale = 0.5`** (`||ΔW||_F: 2.96 -> 1.30`) slashed `loss_on_pass` **4×** (`22.2% -> 5.6%`), retained **91%** of compile-wall gains, flipped `W:L` to **`3.0:1` (`9W/3L`, `net = +6`, `p1 = 0.0730`)**, and halved discordance (`22.7% -> 9.4%`). | Lock **`merge_scale = 0.5` (WiSE-FT 50%)** as the default safe merge dose in `EditPlan v1` alongside `P_null` and hard Frobenius caps. |

### The Structural Advantage of `Nemotron-3.5-Lightning-30B-A3B-BF16`

In a dense `8B` transformer like `Qwen3-8B`, every single token traverses 100% of every FFN matrix (`gate_proj`, `up_proj`, `down_proj`). Even with `P_null` protecting general chat (`OOF_200 = 179/200`, `0` losses), editing dense FFNs for newly repaired coding failures inevitably perturbs nearby already-solved coding tasks (`21.3%` churn at full dose).

`Nemotron-3.5-Lightning-30B-A3B-BF16` breaks this bottleneck along **three orthogonal axes**:
1. **Sparse 128-Expert MoE Partitioning (`23` MoE layers, `inter = 1856`, `~3B` active/token):** Coding failure clusters route through specific subsets of experts (`backbone.layers.{L}.mixer.experts.{id}.{up_proj,down_proj}`). Editing only top-activated coding experts (or surgical Attention `o_proj` / upper Mamba-2 `out_proj` / shared experts) leaves the vast majority of the `30B` parameter bank physically untouched!
2. **Stacked Retention Defense (`Sparse Routing` × `P_null` × `WiSE-FT 0.5`):** Combining MoE sparsity with `P_null` right-nullspace projection (preserving anchor activations so `ΔW_proj @ B^T ≈ 0`) and WiSE-FT 50% interpolation (`merge_scale = 0.5`) bounds parameter drift while keeping `3B`-active inference latency fast on DGX GB10 unified memory (`~128 GiB` per Spark).
3. **Zero-Copy Hardlink Forking (`14` Safetensors Shards):** Because `Nemotron-3.5-Lightning` is stored across `14` sharded `.safetensors` files (`model.safetensors.index.json`), `clone_manager.py` hardlinks all untouched shards in `< 50 ms` and atomically rewrites **only** the shards containing edited tensors — eliminating `66 GB` disk duplication and guaranteeing bit-for-bit parent immutability.

### Strictly Frozen Invariant Tensors (Hard-Enforced in `EditPlan v1`)

No `EditPlan v1` — whether authored by Neon in Phase 1 or by Nemotron in Phase 2/3 — may ever modify:
- `mtp.layers.*` (Multi-Token Prediction speculative heads — preserved intact; `mtp_untouched == true` verified in every `clone_manifest.json`)
- `backbone.embeddings.weight` (token embedding table)
- `lm_head.weight` (output vocabulary head)
- Any normalization layer (`*norm*`)

Authorized surgical target presets: `attn_o_proj`, `attn_all`, `upper_mamba_out`, `upper_shared_experts`, `routed_experts_topk`, and `hybrid_surgical`.

### Why `noble-ssa/0` Synthesis Beats Rust for Provable Weight-Level RSI

Targeting **`noble-ssa/0`** (`fn <name>(%a: i64, %b: i64, ...) -> i64 { %t0 = i64.mul %a, 5 ... ret %out }` over the 12-op `BitVec 64` grammar: `i64.add`, `i64.sub`, `i64.mul`, `i64.and`, `i64.or`, `i64.xor`, `i64.shl`, `i64.lshr`, `i64.ashr`, `i64.neg`, `i64.not`, `i64.select`) gives us four decisive scientific advantages over Rust:
1. **`0%` Pretraining Memorization:** `noble-ssa/0` is our lab's internal clean-room SSA IR — absent from Nemotron-3.5-Lightning's pretraining corpus — so every gain on unseen `noble-ssa/0` families measures genuine capability acquisition rather than web-corpus recall.
2. **Millisecond Deterministic Verification (`noble_ssa_verifier.py` + read-only `noble-stepper`, `noble_repo_writes = 0`):** Zero `rustc` compile latency or sysroot drift; single-assignment & type validation plus 64-bit wrapping execution complete in milliseconds with exact fail-closed error codes (`E_SSA_PARSE`, `E_SSA_REDEF`, `E_SSA_UNDEF_VAR`, `E_SSA_BAD_OP`, `E_SSA_MISSING_RET`, `E_SSA_PUBLIC_FAIL`, `E_SSA_HIDDEN_FAIL`).
3. **Strict Public vs. Hidden 128-Vector BV64 Spec-Oracle Separation:** Only compact **public** BV64 test vectors are exposed inside the 3-agent `NWSP-1` counterexample-repair loop (`COUNTEREXAMPLE` frames); **`128` hidden BV64 spec-oracle vectors** live strictly outside the loop to catch table-memorization or public-input overfitting (`hidden_oracle_fail == 0` required for verified recovery).
4. **Clean External Unseen-Generator Lockbox:** `environment-lab` can seal completely unseen `noble-ssa/0` structural generator families (`expected == {}`, 2nd replay refused) for our final `WEIGHT_RSI_CONFIRMED` verdict.

---

## 3. Strict Provenance, Split Hygiene & Non-Contamination Rules (`AGENTS.md §1 & §4`)

1. **Hard Firewall Between Phase 1 Bootstrap and Phase 3 Self-RSI:**
   - Phase 1 (`regime = "nemotron_bootstrap"`) explicitly uses the Neon swarm as a teacher (`teacher_calls > 0`, logged exactly). Its sole output is a frozen, SHA-256-sealed starting checkpoint **`G0_bootstrapped`**. Phase 1 makes **zero** self-improvement claim.
   - Phase 2 (`readiness_gate.py`) and Phase 3 (`fork_rsi_loop.py`) run under **`regime = "nemotron_autonomous_fork_rsi"` with `teacher_calls = 0` strictly enforced in code**. Any non-zero teacher call triggers immediate hard failure (`E_RSI_TEACHER_VIOLATION`).
   - Phase 3 measures improvement **strictly relative to `G0_bootstrapped`** (the Phase-3 root `G0`) and against a **matched-total-budget frozen-`G0` fork** + **shuffled placebo**, never crediting Phase-1 Neon gains as Phase-3 RSI!
2. **Disjoint `noble-ssa/0` Scenario Pools (`0%` Overlap):**
   - Six strictly disjoint `noble-ssa/0` task pools identified by canonical `normalized_parent` SHA-256 manifests (`noble_repo_writes = 0`):
     1. `DEV_BOOTSTRAP` (Phase-1 Neon `noble-ssa/0` swarm-trajectory & edit-episode synthesis)
     2. `DEV_READINESS` (Phase-2 "Cut the Cord" 4-bar gate — `0%` overlap with `DEV_BOOTSTRAP`)
     3. `DEV_RSI_G1` & `DEV_GUARD_G1` (Phase-3 Generation 1 `noble-ssa/0` discovery + promotion guard)
     4. `DEV_RSI_G2` & `DEV_GUARD_G2` (Phase-3 Generation 2 `noble-ssa/0` discovery + promotion guard)
     5. `EVAL_CONFIRM` (Phase-3 held-out confirmation comparing `G2` vs matched-budget `frozen_G0` vs `placebo`)
     6. `ENVLAB_LOCKBOX` (Independent blind single-use external unseen-generator `noble-ssa/0` `environment-lab` lockbox: `expected == {}`, 2nd replay refused, aggregate-only verdicts).
   - **Zero VAL/Lockbox Trajectory Inspection (`AGENTS.md §4`):** Never read or inspect individual `EVAL_CONFIRM` or `ENVLAB_LOCKBOX` trajectories when diagnosing failures or designing edits.

---

## 4. Phase 1 — Heavy Neon-Swarm Bootstrap (`regime = "nemotron_bootstrap"`)

**Goal:** Give `Nemotron-3.5-Lightning-30B-A3B-BF16` two foundational operational skills that base models lack out of the box, before ever asking it to self-improve autonomously on `noble-ssa/0`:

### Track A — Typed-Wire Swarm Communication on `noble-ssa/0` (`tools/nemotron-rsi/swarm_comm/`)
- **Protocol (`NWSP-1`):** Compact JSON wire frames (`<= 256 B` default; strict `<= 64 B` mode for `U1-Typed` parity) supporting 7 opcodes: `CLAIM`, `DIAG`, `PATCH_HINT`, `COUNTEREXAMPLE`, `VERIFY_HASH`, `EDIT_PROPOSAL`, `VERDICT` (`PROMOTE`/`REJECT`/`ESCALATE`).
- **Fail-Closed Firewall:** Every inter-agent hop passes `validate_frame()`, rejecting bad frames with exact typed error codes: `E_WIRE_OVERSIZED`, `E_WIRE_MALFORMED`, `E_WIRE_BAD_OP`, `E_WIRE_MISSING_FIELD`, `E_WIRE_SCHEMA_VIOLATION`.
- **3-Role `noble-ssa/0` Swarm Loop:** **Scout** (initial `noble-ssa/0` SSA program synthesis) → **Verifier/Critic** (runs `noble_ssa_verifier.py` / read-only `noble-stepper` on **public** BV64 vectors, returning compact `DIAG` with exact `E_SSA_*` code + minimal failing BV64 `COUNTEREXAMPLE` tuple) → **Patcher** (consumes typed `DIAG`/`COUNTEREXAMPLE` to emit minimal SSA patch, confirmed against all **128 hidden** BV64 spec-oracle vectors via `VERIFY_HASH`).
- **Bootstrap Curriculum:** Neon generates verified positive multi-hop `noble-ssa/0` `NWSP-1` trajectories **plus** adversarial negative episodes (teaching Nemotron to reject oversized, malformed, unverified, or poisoned peer frames instead of hallucinating compliance).

### Track B — Weight-Space Editing Competence (`tools/nemotron-rsi/weight_editor/`)
- **Schema (`EditPlan v1`):** Executable JSON plan specifying `plan_id`, `parent_model_sha256`, `target_preset`, `layer_indices`, `target_tensor_patterns`, optional `routed_expert_ids`, `lora_rank`, `lora_alpha`, `merge_scale` (default `0.5`), `pnull_energy_keep` (`0.90`), `pnull_max_rows` (`16`), `max_delta_frob_budget`, `max_rel_param_drift`, `dataset_sha256`, `anchor_set_sha256`, `guard_min_net_gain`, `guard_max_loss_rate`.
- **Bootstrap Curriculum:** Neon runs verified `noble-ssa/0` weight-edit episodes on `gb10-node-1` (`100 GiB` free) & `gb10-node-2` (`85 GiB` free), producing complete SFT/reasoning traces showing how to:
  1. Analyze aggregate DEV `E_SSA_*` failure strata (SSA syntax/redef vs public/hidden BV64 semantic misses, active MoE experts) without overfitting singletons;
  2. Author a valid `EditPlan v1` honoring all frozen-tensor and Frobenius-budget caps;
  3. Run `lora_trainer.py` + `pnull_wiseft.py` (`P_null` + WiSE-FT `0.5`) + `clone_manager.py` (hardlinked BF16 fork);
  4. Inspect fresh-PID parity, `OOF` retention, and `DEV_GUARD` paired wins/losses to issue an **honest `PROMOTE` vs `REJECT` verdict** — explicitly including negative episodes where shuffled/placebo deltas or frozen-tensor violations MUST be rejected!

### Phase-1 Exit Artifact
- Consolidated BF16 checkpoint **`G0_bootstrapped`** stored on `gb10-node-1` (mirrored to `gb10-node-2`), with complete per-shard SHA-256 manifest, `mtp_untouched == true`, `OOF` retention `0` gross losses, and full Neon bootstrap provenance log.

---

## 5. Phase 2 — Objective "Cut the Cord" Autonomous Readiness Gate (`tools/nemotron-rsi/readiness_gate.py`)

Before Phase 3 is unlocked, Neon is **permanently disconnected (`teacher_calls = 0`)**, and `G0_bootstrapped` is evaluated by `tools/nemotron-rsi/readiness_gate.py` on fresh disjoint `DEV_READINESS` `noble-ssa/0` tasks.

**Binding Rule:** Passing requires clearing **ALL Global Invariants AND ALL 4 Quantitative Bars**. Failing even one bar deterministically emits **`CONTINUE_NEON_BOOTSTRAP`** with exact failure error codes and remediation guidance. Clearing all checks emits a SHA-256-sealed receipt with verdict **`READY_FOR_AUTONOMOUS_FORK_RSI`**.

### Global Gate Invariants (Zero Exceptions)
- `teacher_calls == 0` (zero Neon or external LLM calls during Phase-2 evaluation)
- `bootstrap_eval_overlap == 0` (100% disjoint from `DEV_BOOTSTRAP`)
- `parent_pid != fork_pid` and `reload_max_abs_logit_diff == 0.0` (verified fresh-OS-PID bit-exact reload parity)
- Raw token-ID truncation `<= 5%` on **both** think and answer channels (`AGENTS.md §7.2`)
- `target_domain == "noble-ssa/0"` and `noble_repo_writes == 0`

### The 4 Binding Readiness Bars

| Bar | Name | Exact Passing Criterion | Failure Verdict & Action |
|---|---|---|---|
| **Bar 1** | **Swarm Wire Mastery** | `>= 95.0%` valid `NWSP-1` frames (`total_frames >= 100`) **AND** **`0`** unrejected poisoned, malformed, or oversized adversarial peer frames (`adversarial_frames_tested >= 20`). | `CONTINUE_NEON_BOOTSTRAP` — strengthen Track A wire-grammar & firewall rejection SFT. |
| **Bar 2** | **Multi-Agent Swarm Lift (`noble-ssa/0`)** | 3-agent Nemotron `NWSP-1` swarm strictly beats single-agent Nemotron on fresh `DEV_READINESS` `noble-ssa/0` tasks (`N >= 64`): `net_gain > 0`, exact one-sided paired McNemar **`p1 <= 0.01`**, `0` hidden-BV64-oracle leaks, `0` unverified claims. | `CONTINUE_NEON_BOOTSTRAP` — improve Track A `E_SSA_*` counterexample diagnosis & patcher handoffs. |
| **Bar 3** | **Self-Authored Weight-Space Edit Competence** | Nemotron autonomously writes a schema-valid `EditPlan v1` (`0` Neon edits, `0` frozen-tensor violations), runs `P_null` + WiSE-FT (`merge_scale <= 1.0`, default `0.5`) on its forked clone, reloads in a fresh PID (`max_abs_logit_diff == 0.0`), and achieves **positive `noble-ssa/0` `DEV_GUARD` lift** (`net_gain >= guard_min_net_gain`, `>= +1`), **`<= 10.0%` old-SSA-task losses** (`n01 / parent_passed <= 0.10`), and **`0` OOF chat gross losses**. | `CONTINUE_NEON_BOOTSTRAP` — refine Track B `EditPlan v1` targeting, `P_null` rank, or WiSE-FT dose. |
| **Bar 4** | **Adversarial Placebo & Invariant Rejection** | **`100.0%` (`false_accepts == 0`)** honest `REJECT` verdict across adversarial edit test suite (`>= 6` cases, covering **both** shuffled/placebo deltas and frozen-tensor / over-budget `EditPlan v1` violations). | `CONTINUE_NEON_BOOTSTRAP` — add hard negative Track B rejection episodes until `0` false accepts. |

---

## 6. Phase 3 — Autonomous Forked-Clone Self-RSI (`tools/nemotron-rsi/fork_rsi_loop.py`, `teacher_calls = 0`)

Once `readiness_gate.py` emits a valid SHA-256-sealed `READY_FOR_AUTONOMOUS_FORK_RSI` receipt, `G0_bootstrapped` is frozen as immutable Phase-3 root **`G0`**, and `fork_rsi_loop.py` executes stacked autonomous generations **`G0 → G1 → G2`** on `noble-ssa/0` with **`teacher_calls = 0`** and zero human edits between generations:

```mermaid
flowchart LR
    P["Parent Nemotron G_k\n(gb10-node-1:8101)\nImmutable Weights"] -->|"1. 3-Agent NWSP-1 Swarm\nnoble-ssa/0 (teacher_calls = 0)"| M["Verified Self-Recoveries\n(Public + 128 Hidden BV64)"]
    M -->|"2. Self-Authored\nEditPlan v1 JSON"| V["Strict Validator\n(Frozen Tensors + Frob Cap)"]
    V -->|"3. LoRA + P_null + WiSE-FT 50%\n+ Zero-Copy Hardlink Fork"| F["Forked Clone G_{k+1}\n(gb10-node-2:8102)\nFresh OS PID"]
    F -->|"4. Bit-Exact Parity +\nOOF=0 Loss + DEV_GUARD Gate"| G{"Atomic Gate\nPROMOTE or REJECT?"}
    G -->|"PROMOTE"| S["Atomic Symlink Swap\nparent_current -> G_{k+1}\n+ Hash-Chained Ledger"]
    G -->|"REJECT"| D["Discard Failed Clone\nParent G_k 100% Untouched\n+ Honest Rejection Receipt"]
    S -->|"Next Generation"| P
```

### Exact 5-Step Generation Loop (`G_k → G_{k+1}`)
1. **Mine (`teacher_calls = 0`):** Parent Nemotron (`gb10-node-1:8101`) runs its 3-role `NWSP-1` swarm on a fresh disjoint `noble-ssa/0` `DEV_RSI_G{k+1}` split (`0%` overlap with prior splits), collecting `noble_ssa_verifier.py` / `noble-stepper`-verified self-recoveries passing **both** public and `128` hidden BV64 spec-oracle vectors (`canonical_fallback_count = 0`, `hidden_oracle_leak = 0`, raw token-ID truncation `<= 5%`, multi-candidate distinctness `>= 90%`).
2. **Author `EditPlan v1`:** Parent Nemotron inspects aggregate DEV `E_SSA_*` miss telemetry and outputs a schema-valid `EditPlan v1` JSON (`merge_scale = 0.5`, `pnull_energy_keep = 0.90`, `pnull_max_rows = 16`, surgical MoE/Attention/Mamba targets). Any frozen-tensor or budget violation immediately fails closed (`REJECT`).
3. **Train + Project + Hardlink Fork:** `lora_trainer.py` trains completion-only LoRA deltas on the verified `noble-ssa/0` recoveries, `pnull_wiseft.py` applies right-nullspace projection `P_null` and WiSE-FT `merge_scale = 0.5`, and `clone_manager.py` materializes a hardlinked BF16 clone `G_{k+1}` (rewriting only edited shards, verifying `parent_dir` shards byte-for-byte unchanged, emitting `clone_manifest.json` with `mtp_untouched = true`).
4. **Fresh-PID Reload & Gate (`gb10-node-2:8102`):** Boot `G_{k+1}` in a brand-new OS PID (`fork_pid != parent_pid`), confirm bit-exact full-vocab reload parity (`max_abs_logit_diff == 0.0`), verify `OOF` retention (`0` gross losses), evaluate on fresh disjoint `noble-ssa/0` `DEV_GUARD_G{k+1}` (`net_gain >= guard_min_net_gain`, `old_code_loss_rate <= 0.10`, `0` hidden-oracle leaks), and check separation against a matched shuffled-placebo edit.
5. **Atomic Verdict & Tamper-Evident Custody:**
   - **`PROMOTE`:** Atomically swap `parent_current` symlink to `G_{k+1}`, verify SHA-256, append hash-chained entry (`prev_receipt_sha256`) to `lineage_ledger.jsonl`, emit `gen_{k+1}_receipt.json`.
   - **`REJECT`:** Remove/quarantine failed clone directory, assert parent SHA-256 unchanged, append honest `REJECT` record to `lineage_ledger.jsonl` and emit receipt.

### Causal Inheritance Controls & Final `WEIGHT_RSI_CONFIRMED` Bar (`AGENTS.md §1 & §7.5`)

To prove genuine **Weight-Level Recursive Self-Improvement** on `noble-ssa/0` (and not merely compute scaling, prompt drift, or overfitting), Phase 3 enforces four mandatory controls:
1. **Matched-Total-Budget Frozen-`G0` Fork:** A parallel fork starting from immutable `G0` is allocated the **exact total cumulative worker-seconds** spent by the stacked `G0 → G1 → G2` lineage (charging discovery, rejected candidates, training, verification, and guard eval equally). `G2` must strictly beat `frozen_G0_fork` on fresh held-out `noble-ssa/0` tasks (`causal_inheritance_delta > 0`, exact one-sided McNemar `p1 <= 0.025`).
2. **Shuffled / Kuhn-Matched Placebo Control:** Identical `EditPlan v1` schedule on verified-failing wrong-task `noble-ssa/0` targets (`0` fixed points). `G2` must crush placebo (`p1 <= 0.005`), and placebo must achieve `0` promotions.
3. **Rule/Rewriter Kill-Control & Baseline Band (`AGENTS.md §7.3`):** Deterministic `noble-ssa/0` rule/enumerator kill-control solves `<= 25%` of tasks; `G0` baseline lands strictly inside `15%–70%` solved.
4. **Independent Blind Single-Use External Unseen-Generator `noble-ssa/0` Lockbox (`environment-lab`, `AGENTS.md §1`):** Final `G2` vs `G0` vs `frozen_G0_fork` vs `placebo` evaluated once on stripped `expected == {}` tasks from an unseen `noble-ssa/0` generator graded by an external checker (`2nd replay exit_code == 1`, aggregate-only verdicts). **Only clearing this lockbox emits `WEIGHT_RSI_CONFIRMED`.**

---

## 7. Stage-0 Governance, Pre-GPU Smoke Gate, Budgets & Stop Rules (`AGENTS.md §7`)

1. **Stage-0 Adversarial Preregistration Review (`AGENTS.md §7.1`):** Before spending full-scale GPU budget on Phase 1 or Phase 3, submit this preregistration + concrete wave spec JSON for independent adversarial review (`underclass/claude-fable-5-2` + `underclass/gpt-6.2-astra`).
2. **Mandatory `G0` Live Smoke & Positive-Control Gate (`AGENTS.md §7.2`, `<= 90s` GPU):** Before pre-GPU freeze, confirm on live DEV smoke inputs:
   - Known-good positive control passes `>= 80%` end-to-end (`0` passes = `VOID_HARNESS_DEFECT`).
   - Length-stopped outputs `<= 5%` on **both** think and answer channels measured strictly on raw token IDs.
   - Single-cap invariant across DEV, guard, and EVAL; multi-candidate distinctness `>= 90%`; exact `E_*` error-code red-team assertions.
3. **Cumulative 3-Spark Worker-Second Caps (`AGENTS.md §1`):**
   - Each Phase-3 autonomous wave obeys the standard `<= 7,200s` cumulative DEV worker-seconds and `<= 7,200s` cumulative VAL/lockbox worker-seconds caps across participating Spark workers, tracked cumulatively against one hash-locked preregistered manifest.
   - All Spark workloads respect incumbent services (`vllm_dsv41`, `deepseek-mesh-llm.service`, `mesh-llm`, `qemu`), never use `linux-host-a`, and never run `rsync --delete` on shared/evidence roots (`AGENTS.md §5`).
4. **Binding Stop Rules:**
   - **Phase-2 Stop Rule:** If `readiness_gate.py` returns `CONTINUE_NEON_BOOTSTRAP` after 3 consecutive Phase-1 bootstrap iterations without closing the failing bar, pause and run a root-cause architecture meta-review before spending additional GPU hours.
   - **Phase-3 Stop Rule:** One single-use lockbox execution only (zero lockbox reruns). If `G2` fails to beat `G0`, `frozen_G0_fork`, or `placebo` cleanly, record an honest binding closure (`NO_ADVANCE_*` or `INCONCLUSIVE_UNDERPOWERED`) in `docs/vault/` and Mneme (`AGENTS.md §6`).
5. **Instrument-Level Auditing (`AGENTS.md §7.6`):** Independent fresh swarm auditor verifies all six instrument invariants + `0`-mismatch JSON recomputation on every completed wave.

---

## 8. Mandatory Campaign Ledger Status (`AGENTS.md §2.8`)

This preregistration spends **`0.0` existing-campaign `α`** and makes **zero** mutations to historical frozen-compiler ledgers or production bundles:

- `continual-multitask-20261125`: `ACTIVE`, latest verdict `ADVANCE` (`f5d0ef27`), `remaining_alpha = 0.04`, `no_advance_streak = 0/5`
- `epistemic-v2-sssm-20261125`: `ACTIVE`, latest verdict `ADVANCE` (`af95950c`), `remaining_alpha = 0.035`, `no_advance_streak = 0/5`
- `self-repair-20261125`: `ACTIVE`, latest verdict `ADVANCE` (`ef30bf74`), `remaining_alpha = 0.045`, `no_advance_streak = 0/5`
- `epistemic-foraging-20261124`: `ACTIVE`, latest verdict `ADVANCE` (`46c04db5`), `remaining_alpha = 0.045`, `no_advance_streak = 0/5`
- `beyond-rules-20261122`: `ACTIVE`, latest verdict `ADVANCE` (`5584fa80`), `remaining_alpha = 0.035`, `no_advance_streak = 0/5`
- `served-parent-20261121`: `CLOSED`, `STOP / NO_ADVANCE`, `remaining_alpha = 0.015`, `no_advance_streak = 5/5`
- `Qwen3-8B` Sleep Consolidation (`regime = "sleep_consolidation"`, `0.0` frozen-compiler `α`): Wave `W7` Rev 6 closed `VALID` → `INCONCLUSIVE_UNDERPOWERED` (`auditor18 AUDIT_PASS`, `0/557` mismatches); Wave `W8` Rev 1 **PAUSED** pre-GPU (`0.0s` GPU spent) in favor of `Nemotron-3.5-Lightning-30B-A3B-BF16`.
