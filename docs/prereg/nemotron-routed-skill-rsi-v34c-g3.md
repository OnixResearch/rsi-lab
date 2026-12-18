# Preregistration — `Nemotron-RoutedSkill-RSI-v34c-G3` (Sprint 74c: `v34b-G3` + `--repair-temp 1.30` Diversity Margin + Event-Driven `systemd-run --wait` Completion Hook)

- **Wave ID:** `Nemotron-RoutedSkill-RSI-v34c-G3`
- **Workflow DAG:** `workflows/nemotron-routed-skill-rsi-v34c-g3.ncl` (11-node typed Lattice Nickel DAG, launched under event-driven `systemd-run --user --wait` so completion/failure triggers instant reactive wakeup with zero timer overshoot)
- **Model, Parent & Fleet:** Identical to `v34b-G3` (`4ec29ebc`): `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` reloading SHA-256-verified `v32` (`WEIGHT_RSI_CONFIRMED`, `g1_c{0,1,3}`, `g2_c{0,1,3}`) on warm `gb10-node-1:8101` + offline trainer on `gb10-node-2` (`vllm_dsv41` cleanly paused and to be restored immediately on completion).
- **Regime & Provenance:** `regime = "sleep_consolidation"`, `teacher_calls = 0`, `0.0` existing-campaign `α` spent, `sidecar = null`, deterministic `argmax` (`B = 1`, `enable_thinking = False`), production Harbor/Rust bundle `5c2461cf…` strictly untouched.
- **Upstream Friction:** `none` (`OnixResearch/environment-lab @ a24f297`, `lattice @ e25965be`, `data-lab @ 2cb1f15`, `mneme @ 15eb7283` all clean on `main`).

## 1. Exact Delta from `v34b-G3` (`4ec29ebc`, Clean Stage-C Search Hold with `0.0s` VAL)

In `v34b-G3`, Node 1 (`search-stage-c`, `2,127.53s` DEV, **`0.0s` VAL**, **`0` lockbox**) qualified all 3 active clusters (`g3_eligible_cids = [0, 1, 3]`, `C0: 5+7=12/12`, `C1: 5+4=9/12`, `C3: 2+2=4/12`) with **`0.0%` truncation** (`think = 0`), halting cleanly at Node 2 (`sat-hold-seal`, `HOLD_STAY_DEV`) solely because specialized `G2` LoRAs hit `distinct_ratio = 0.8879` (2 calls shy of `>= 0.90`) at `--repair-temp 1.25`.

**Single strictly-DEV search tweak in `v34c-G3` (zero code changes, zero VAL/control/lockbox changes):**
- Bump `--repair-temp 1.25 → 1.30` identically in `prepare-corpus` and `search-stage-c` (with `0.0%` trunc headroom at `1.25`, `1.30` lifts specialized `G2` repair diversity comfortably past `0.90` while keeping `trunc <= 5.0%`).
- Fresh `base_seed = 2027040300`, excluding all `v33_g3`, `v34_g3`, and `v34b_g3` DEV & untouched EVAL manifests in addition to all prior manifests.
- Every training, `EVAL_TIER3_24`, and `6`-cohort `python-algo-t3` blind lockbox flag stays byte-for-byte identical to `v34b-G3` (`DEV ~5,960–6,270s <= 7,200s`; `VAL eval_stage_c ~4,460–4,620s <= 5,325s`; `VAL + 6-cohort lockbox ~6,410–6,570s <= 7,200s`).
