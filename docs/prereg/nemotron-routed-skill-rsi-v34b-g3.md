# Preregistration — `Nemotron-RoutedSkill-RSI-v34b-G3` (Sprint 74b: `v34-G3` + Checkpointed Chunked-LM-Head Trainer OOM Fix + Symmetric 7-Step `kl = 0.06`)

- **Wave ID:** `Nemotron-RoutedSkill-RSI-v34b-G3`
- **Workflow DAG:** `workflows/nemotron-routed-skill-rsi-v34b-g3.ncl` (11-node typed Lattice Nickel DAG)
- **Model, Parent & Fleet:** Identical to `v34-G3` (`dc32a294`): `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` reloading SHA-256-verified `v32` (`WEIGHT_RSI_CONFIRMED`, `g1_c{0,1,3}`, `g2_c{0,1,3}`) on warm `gb10-node-1:8101` + offline trainer on `gb10-node-2` (`vllm_dsv41` cleanly paused and to be restored on completion).
- **Regime & Provenance:** `regime = "sleep_consolidation"`, `teacher_calls = 0`, `0.0` existing-campaign `α` spent, `sidecar = null`, deterministic `argmax` (`B = 1`, `enable_thinking = False`), production Harbor/Rust bundle `5c2461cf…` strictly untouched.
- **Upstream Friction:** `none` (`OnixResearch/environment-lab @ a24f297`, `lattice @ e25965be`, `data-lab @ 2cb1f15`, `mneme @ 15eb7283` all clean on `main`).

## 1. Exact Delta from `v34-G3` (`dc32a294`, Node-4 OOM Abort with `0.0s` VAL)

In `v34-G3`, Node 1 (`search-stage-c`, `2,508.58s` DEV, `0.0s` VAL, `0` lockbox) succeeded cleanly with **all 3 active clusters `[0, 1, 3]` qualifying** (`C0: 4+6=10/12`, `C1: 8+2=10/12`, `C3: 8+1=9/12`, `trunc = 4.13%`, `distinct = 0.934`), and the first 4 training jobs (`g3_c0` `loss = 0.0393`, `frozen_c0` `loss = 0.0428`, `placebo_c0` `loss = 0.4394`, **`g3_c1` `loss = 0.0932` — `4.3×` lower than `v33-G3`'s `0.3976`**) completed cleanly before Job 5 (`frozen_c1`) hit Linux OOM (`rc=137`) on a single `14,520`-char (`~4,000`-token) completion because `_seq_logprobs` materialized full-sequence `[1, T, 131072]` float32 logits + autograd cross-entropy buffers (`~11.7 GiB` on top of the `63.3 GiB` BF16 model).

**Two surgical fixes in `v34b-G3` (zero VAL/control/lockbox changes):**
1. **Checkpointed 256-token chunked `lm_head` CE (`tools/nemotron-rsi/routed_skill_trainer.py`):** Uses `model.backbone` + `torch.utils.checkpoint.checkpoint` over 256-token `lm_head` slices (reducing LM-head + CE VRAM peak from `~11.7 GiB` to `~150 MiB`, `78×` lower, verified bit-exact by a fail-closed Step-0 parity check `max|lp_chunked - lp_full| < 1e-3`!) plus explicit per-microbatch tensor `del` and per-step `torch.cuda.empty_cache()`.
2. **Symmetric `7` steps (`--g3-steps 7 --frozen-steps 7`):** Anchored on `v34-G3`'s exact measured `search_stage_c = 2,509s` and `~39s/step` across `9` jobs (`<= 63` steps -> `~2,930s` train + `828s` gate = **`~6,267s <= 7,200s`**, `+933s` DEV headroom!).
3. **Fresh `base_seed = 2027040200`**, excluding all `v34-G3` DEV & untouched EVAL manifests in addition to all `58+` prior manifests.

## 2. Empirical `v34-G3`-Anchored Budget Table & Stop Rules

| Pool / Stage | `v34-G3` Measured | `v34b-G3` Sizing | Projected `v34b-G3` Worker-Secs | Hard Cap |
| :--- | ---: | :--- | ---: | ---: |
| `DEV: search_stage_c` | `2,508.6s` (`48` T3, 3 turns) | `48` T3 (`12/fam`), 3 turns | `~2,200–2,510s` | — |
| `DEV: train_stage_c` | `~39s/st` + `475s` load | `9` jobs × `<= 7` st (`<= 63` st) | `~2,930s` | — |
| `DEV: gate_stage_c` | `828.3s` (`v33-G3`) | `16` CG3 (`4/fam`) | `~830s` | — |
| **Total `DEV`** | — | — | **`~5,960–6,270s` (`~930–1,240s` margin)** | **`<= 7,200s`** |
| `VAL: eval_stage_c` | `5,481.5s` (`v33-G3`, `32` T3) | `EVAL_TIER3_24 + T2_12 + T1_12 + OOD_16` | `~4,460–4,620s` | **`<= 5,325s`** |
| `VAL: blind_lockbox` | `0.0s` | `6` cohorts (`24` blind T3 tasks, `1,875s` reserve) | `~1,950s` | — |
| **Total `VAL + Lockbox`** | — | — | **`~6,410–6,570s` (`~630–790s` margin)** | **`<= 7,200s`** |

- **Stop Rules (binding):** Identical to `v34-G3` (`HOLD_STAY_DEV` on Stage-C saturation/cluster gate fail; `HOLD` with `0` blind lockbox spend if any of the 6 Berger IUT contrasts fails `p1 < 0.05` or retention/OOD/instrument gates fail; **`WEIGHT_RSI_G3_CONFIRMED`** requires `PROMOTE` + single-use blind `environment-lab python-algo-t3` [`--cohorts 6`] pass with replay refusal).
