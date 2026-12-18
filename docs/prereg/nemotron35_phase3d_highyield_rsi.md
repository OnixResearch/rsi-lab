# Stage-0 Preregistration (v2 — Post-Claude Opus 5.5 Review `#531` & Live `G0_raw` Smoke Verified): Phase-3d — High-Yield Untouched-Base Compositional Synthesis Self-RSI (`G0_raw -> G1 -> G2`)

- **Status:** Stage-0 v2 **PRE-GPU FREEZE READY** (all 9 MUST-FIX blockers `MF1–MF9` and recommended tightenings `R1–R7` from `p3d-rev-claude` `#531` implemented and verified; live `G0_raw` calibration + Rust `compiler-lab` Cranelift parity + red-team `E_*` tests ALL PASS)
- **Date:** `2026-12-04`
- **Regime:** `sleep_consolidation` (`--enable-experiment`, authorized `AGENTS.md §1`, `2026-11-27` amendment; `0.0` existing-campaign `α` spent; production Harbor/Rust bundle untouched)
- **Target Provenance (`AGENTS.md §1`):** Pure learner self-rollouts (`G0_raw` for `D1` and `D2_frozen`, `G1` for `D2`), `teacher_calls = 0`, admitted solely by binary `noble-ssa/0` BitVec64 `all_correct ∈ {0, 1}` over public + hidden vectors (`hidden_vectors` never checked or exposed during repair rounds `0..3`; public smoke verifier error codes + first public counterexample only during repair).
- **Scope Qualifier:** Dual-Spark `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` untouched public base checkpoint (`G0_raw`, zero prior `noble-ssa/0` SFT), pure from-scratch `noble-ssa/0` synthesis (`enable_thinking=False`, unified `max_tokens=768` across 100% of calls including `eval_oof_36_unified`), evaluating **in-family constant-variant transfer (`N = 96`) + strictly held-out out-of-family transfer (`N = 32`, 2 unseen families `p3d_oof_range_mux` & `p3d_oof_bit_fold`)** on `P3D_EVAL_CONFIRM (N = 128)` plus out-of-family transfer on the 4-arm single-use blind external `environment-lab @ e2a873d` lockbox (`N = 48`).
- **Binding Campaign Stop Rule (`AGENTS.md §2.6`):** Phase-3d is the **final** preregistered wave of the Phase-3 `no_think` LoRA synthesis line (`α = 0.05` per conjunctive gate; single primary test per clause, zero double-look). If Phase-3d ends `HOLD`, the Phase-3 `no_think` synthesis line closes cleanly and the sprint pivots to `Nemotron-Latent-v1` (`docs/prereg/nemotron_latent_v1.md`).

---

## 1. Pre-Freeze Live `G0_raw` Calibration & Instrument Checks (`AGENTS.md §7.2 & §7.3`)

| Invariant | Measured Result | Bar | Status |
|---|---|---|:---:|
| Positive control (Python BitVec64) | `368 / 368` (`100.0%`) | `>= 80%` | PASS |
| Positive control (Rust `compiler-lab` Cranelift JIT) | `24 / 24` (`100.0%`, 8 train families × 3 tiers) + `4 / 4` OOF families | `100%` | PASS |
| Deterministic rule-kill control | `0 / 368` (`0.0%`) | `<= 25%` | PASS |
| `G0_raw` `P3D_DEV_GUARD (48)` (`max_tokens=768`) | **`20 / 48` (`41.7%`; T2 `12/16`, T3 `8/32`)** in `112.5s` | `[15%, 70%]` | PASS |
| `G0_raw` `P3D_DEV_RSI_G1` sample (`16 = 8 T1 + 8 T2`, 4 rounds) | **`11/16 → 13/16` (`81.2%`; T1 `7/8`, T2 `6/8`)** in `56.5s` | high yield | PASS |
| `G0_raw` `P3D_DEV_RSI_G2` sample (`16` T3, 4 rounds) | **`2/16 → 4/16` (`25.0%`)** in `153.8s` | low base | PASS |
| Truncation across all `127` live calls | `think = 0.0%`, `answer = 0.0%`, `0` `<think>` leaks | `<= 5%` | PASS |
| Disjoint `HELD_OUT_RETENTION_24` (never in `P_null`) | `15 / 24` (`62.5%`, `0.0%` trunc) | locked | PASS |
| In-sample `P_null` anchor check (`OOF_36`, unified `768`) | `34 / 36` (`94.4%`, `0.0%` trunc) | locked | PASS |

---

## 2. All 9 Stage-0 MUST-FIX Amendments (`#531`) & Itemized Compute Budget

1. **MF1 & MF2 (Content-Verified Gram Cache + Fail-Closed Codes):** `lora_trainer.py` hashes loaded BF16 target-tensor bytes + `anchor_set_sha256` + `max_anchor_samples` + `anchor_max_seq_len` + `tokenizer_chat_template_sha256` into `pnull_gram_cache.v1`, uses `torch.load(..., weights_only=True)` on tensor-only `.pt` + `.meta.json`, and raises exact `E_GRAM_CACHE_MISS` / `E_GRAM_CACHE_KEY_MISMATCH` under `--require-gram-cache-hit`.
2. **MF3 (Single-Load Stage-B Batch Trainer + Itemized Budget Projection):**
   - `lora_trainer.py --batch-stage-b-manifest` loads 66 GB BF16 `G1` **ONCE**, captures exact `float64` `P_null` Grams & PCA bases **ONCE** (`shared_gram_sha256` verified across all 3 receipts), and runs `G2`, `frozen_G0_fork`, and `placebo_fork` sequentially with identical re-seeded LoRA init + fresh AdamW + exact `--exact-steps S_2` (R3: `G2` uses the literal identical `--exact-steps` loop with zero partial-bucket flush asymmetry).
   - **Itemized DEV Budget (from live `task-9463` & Phase-3c receipts):**
     - `mine-g1` (`96` tasks = `6 × 56.5s`): `~340s`
     - `train-g1` (`1` load `250s` + Grams `150s` + `~58` steps `230s` + 6-shard merge `430s`): `~1,060s`
     - `mine-g2` (`96` T3 tasks on stronger `G1`): `~750s`
     - `mine-frozen-g0-g2` (`96` T3 tasks on `G0_raw` = `6 × 153.8s`): `~925s`
     - `train-stage-b-batch` (`1` load `250s` + `1` Gram+PCA `190s` + `3 × ~90` steps `3 × 340s = 1,020s` + `3 × 420s` shard merges `1,260s`): `~2,720s`
     - **Projected Total DEV:** **`~5,795s <= 7,200s` (`~1,405s` margin)**, guarded by fail-fast headroom checks before `mine-g2` (`>= 3,000s` left) and `train-stage-b-batch` (`>= 1,800s` left).
   - **Itemized VAL Budget:**
     - `baseline` (`48 + 128 + 24 + 36`): `~420s`
     - `eval-g1` (`650s` reload + `420s` eval): `~1,070s`
     - `eval-stage-b-arms` (`placebo -> frozen -> G2`, `3 × 1,070s`): `~3,210s` (`G2` stays hot!)
     - **Pre-lockbox Total VAL:** **`~4,700s <= 7,200s`**; if promoted, 4-arm lockbox adds only 2 reloads (`frozen`, `G1` — `G0_raw` & `G2` already hot!) = `~1,500s` → **`~6,200s <= 7,200s`**.
3. **MF4 & MF7 (Power `N = 128` + Out-of-Family Transfer Stratum + Matched Constant Magnitude):**
   - `P3D_EVAL_CONFIRM` enlarged to `N = 128` (`96` in-family `24 T2 + 72 T3` with matched variant range `260..355` + `32` strictly held-out out-of-family transfer `16 T2 + 16 T3` across `p3d_oof_range_mux` & `p3d_oof_bit_fold`, never seen in DEV mining). At `N = 128`, a `+12%` `G2 vs frozen` lift (`15W:3L`) yields exact McNemar `p = 0.0038` (`> 85%` power).
   - Primary blind lockbox confirmation gate (`N = 48` out-of-family `envlab_*`): `G2 > G0_raw` (`p1 < 0.05`) + `G2 >= frozen_G0_fork` non-regression + 2nd replay refused (all 4 arms graded atomically by `environment-lab @ e2a873d`).
4. **MF5 (Zero Double-Look):** Single primary one-sided exact McNemar test per clause (`p1 < 0.05` on overall `P3D_EVAL_CONFIRM` for `G2 > G0_raw`, `G2 > G1`, `G2 > placebo`, `G2 > frozen_G0_fork`).
5. **MF6 (Strict Cross-Family Deranged Placebo):** `build_cross_family_deranged_placebo` guarantees `same_family_rate == 0.0`, verifies every deranged SSA fails the recipient's hidden vectors, and raises exact `E_PLACEBO_SAME_FAMILY` if `< 2` distinct families exist.
6. **MF8 (True Unified Cap & Honest Retention Naming):** `eval_oof_36_unified` uses `max_tokens = 768` (`enable_thinking = False`), labeled explicitly as **in-sample `P_null` anchor check**, while `HELD_OUT_RETENTION_24` is the **disjoint held-out retention exam**.
7. **MF9 & R1–R5:** Fail-fast on `G1` (`net_gain < +3` on `DEV_GUARD`) and `mine-g2` (`|D2(G1)| < 16` or `< 2` families); identical mining seed `20261205` across `mine-g2` and `mine-frozen-g0-g2`; secondary paired McNemar test `G1 vs G0_raw` on `P3D_DEV_RSI_G2` mining logged; red-team unit tests assert exact `E_*` codes; `clone_manager.py` fixed to never hardlink `train_receipt.json`.
