# Sprint 23 Flagship Wave `W7` (Rev 5 — Stage-0 Frozen Manifest): `RustCore-8 v3 x12` First-Order Causal Weight Acquisition (`G0 → G1`)

- **Single Executable Manifest (Source of Truth):** [sprint23_wave_w7_rustcore8_spec.json](sprint23_wave_w7_rustcore8_spec.json) (`format = rwkv-clm-wave-w7-spec/5`). Every split size, token cap, W6-anchored custody rate, GPU anchor rate, kill gate, bipartite matching predicate, and first-match dual-verdict precedence array is encoded directly in JSON (`0` hardcoded thresholds in Rust).
- **Regime, Target Provenance & Scope:** Default-off (`--enable-experiment`), `regime = "sleep_consolidation"`, `teacher_calls = 0`, `canonical_fallback_count = 0`, `optimizer_updates = 28` per trained arm (`4` epochs × `(40 unique pure G0-miss discoveries + 16 REPLAY_SELF_16)` at `grad_accum = 8`, `84` across `arm_2`/`arm_3`/`arm_4` + `4` discarded Stage 1b-2 smoke merge-verification steps = `88` total), `existing_campaign_alpha_spent = 0.0`, `noble_repo_writes = 0`. **NO `WEIGHT_RSI_CONFIRMED` verdict and NO production promotion in Sprint 23**; passing `ADVANCE_TO_SPRINT24_G2` unlocks Sprint 24 Wave `W8` (`G0 → G1 → G2` causal recursion vs matched-total-budget frozen-`G0` fork + blind single-use external `environment-lab` lockbox `expected == {}`).

## 1. Rev 4 → Rev 5 Final Mechanical Closure (Fable 5.2 + Astra 6.2)

1. **Exact Trainer LR Schedule (`deep_qwen3_engine.rs:5019`, Fable P0-1 & Astra #1):** JSON now records the exact engine rule `warmup = max(1, floor(max_steps / 10))` (`1` in the 4-step Stage 1b-2 smoke and 9-step anchor; `2` in 28-step Stage 2b, followed by cosine decay from `2.0e-4` to `2.0e-5`, pinned by a unit test on the exact 28-step LR vector), removes unused `data_order_seed`, and fixes `slot[k] = k % 56` contiguous over `[40 coding, 16 REPLAY_SELF_16]`.
2. **W6-Anchored Custody/IO Rates & Stage 1b-2 / Stage 2c Caps (Fable P0-2):** Anchored to [wave_w6_rev4_stage1b_p0.json](../../data/evidence/wave_w6_rev4_stage1b_p0.json) (`sha256 = b8c2b170…`: `base_load_sha = 64.9s → 65s`, `merge_snap_sha_save = 87.3s → 90s`, `fresh_merged_reload = 101.9s → 105s`). Raised Stage 1b-2 cap to `500s` (projected `375s`), resized `DEV_TRAIN = 256` (`32`/fam, strict `(0.15, 0.70)` band `39..=179`, `max_misses = 144`) with `exposed = 40 + 16 replay × 4 ep = 28 steps/arm`, and raised `stage2c_systemd_runtime_max_secs = 5400` (each arm runs in its own fresh OS process, `~806s`/arm):

| Stage | Meter | Conservative W6+x12-Anchored Projection (Worker-Secs) | × 1.15 Margin | Cap |
| :--- | :---: | :---: | :---: | :---: |
| **1b-1** (`DEV_SMOKE=8`, 1 padded `b16` batch) | DEV | `107.0s` (`42.0s` active GPU `<= 90s`) | — | `<= 160s` (`<= 90s` GPU) |
| **1b-2** (`OOF_200` + `16`-seed canary + `4`-step smoke merge + `90s` save + `105s` reload + parity) | DEV | `375.0s` | — | `<= 500s` |
| **1c** (`CALIB_64`: `G0` + `3`-round rec + `N=64` dist) | DEV | `975.4s` (`940.4s` active GPU) | `1,121.7s` | `<= 1,250s` |
| **2a** (`DEV_TRAIN=256` across 3 Sparks: `G0` + `3`-round rec, `max_misses=144`) | DEV | `2,265.0s` cum (`~12.6m` wall on 3 Sparks) | `2,604.8s` | — |
| **2b** (`3×28` steps @ `17s` + `40` `arm_3` blind + `3×(15s cache + 15s nll + 90s merge/save)` + `40` install + `PCA/Rep/OOF`) | DEV | `2,164.0s` | `2,488.6s` | — |
| **Total DEV (`1b1+1b2+1c+2a+2b`)** | **DEV** | **`5,886.4s`** | **Stage 2a launch gate: `6,550.8s`** | **`<= 7,200.0s` (`649.2s` headroom)** |
| **2c** (`EVAL_FRESH=256`, 4 fresh OS procs on `gb10-node-3`, `105s` reload/arm) | **VAL** | **`3,224.8s`** | **`3,708.5s`** | **`<= 7,200.0s` (`3,491.5s` headroom)** |

3. **`arm_4` Non-Panicking Full-Hidden Attestation + Pre-2c `scientific_verdict: null` + Pooled Kill Gate (Astra #2/#3 & Fable caveats):**
   - `arm_4` edges require `nonce_attested == true && hidden_executed == true && error_code != "E_RUST_RUNTIME_PANIC" && hid_passed < 14` (rejecting `PANIC_HID` edges so all `14` hidden cases ran cleanly).
   - If Stage 2c does not complete (including pre-merge stops OR a post-2b Stage 1a-EVAL VOID stop) and no Stage 2b `FAIL_CLOSE` fired, `scientific_verdict` is strict JSON `null`.
   - The `<= 25%` overall / `<= 35%` per-family kill gate applies to pooled `DEV_TRAIN (256)` and pooled `EVAL_FRESH (256, n=32/family)`; `EVAL_MATCHED_192` and `EVAL_OOD_64` are logged diagnostically.
