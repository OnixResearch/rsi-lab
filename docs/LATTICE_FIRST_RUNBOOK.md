# Lattice-First Execution Runbook (`rsi-lab`)

Per `AGENTS.md §0` (Lattice-First Orchestration Mandate), **all future multi-step, multi-epoch, and multi-lab runs in `rsi-lab` MUST be authored and executed as typed Lattice Nickel DAGs (`workflows/*.ncl`)** via `lattice` — never as ad-hoc Bash or Python glue loops.

## Canonical Lattice Workflows

| Workflow DAG | Nodes | Purpose |
|---|---:|---|
| [`workflows/open_ended_meta_rsi_campaign.ncl`](../workflows/open_ended_meta_rsi_campaign.ncl) | 10 | **Top-level multi-epoch campaign orchestrator:** chains `Epoch A -> Mneme Epistemic Audit A -> Condition(Epoch B / early-promote stop) -> Epoch B -> Mneme Epistemic Audit B` with unconditional `Merge("settled")` 3-Spark `vllm_dsv41` custody restoration. |
| [`workflows/open_ended_meta_rsi_3spark.ncl`](../workflows/open_ended_meta_rsi_3spark.ncl) | 26 | **Single-epoch 3-Spark parallel Meta-RSI DAG:** 5-way parallel `M_t -> M_{t+1}` + 4 Noble runtime kernels -> frontier proposal -> `data-lab` novelty audit -> DEV search (`STOP_DEV_NO_REPAIR_GAIN` native branch) -> Spark 2 offline consolidation -> Phase-2 eval -> conditional blind `environment-lab` Tier-3 lockbox -> `Merge("settled")` fleet restore. |
| [`workflows/mneme-epistemic-audit.ncl`](../workflows/mneme-epistemic-audit.ncl) | 8 | **Live Mneme Epistemic Loop:** `mneme check --strict` + pinned playbook sync + idempotent `mneme lab ingest` + 4-way parallel `lab frontier`, `check-bounds`, Pearl `causal-audit`, and ALBI `induce-rules` + VOI `plan-experiments` -> `epistemic_brief.json`. |
| [`workflows/mneme-wave-verify.ncl`](../workflows/mneme-wave-verify.ncl) | 6 | **Fail-closed Wave Observation & Hygiene Gate:** replaces legacy `scripts/mneme-verify-wave.sh` with typed `Condition` gating against forbidden trajectory keys (`eval_rows`, `per_task_rows`, `raw_token_ids`, `verify_detail`). |
| [`workflows/onix-stack-sync-and-audit.ncl`](../workflows/onix-stack-sync-and-audit.ncl) | 7 | **4-way Parallel OnixResearch Stack Auditor:** strict-lints all active `workflows/*.ncl`, validates `cairn validate --mneme-check` + `mneme check --strict`, records stack repo/binary provenance, and runs core unit invariants. |
| [`workflows/fleet-self-improve-rsi.ncl`](../workflows/fleet-self-improve-rsi.ncl) | 17 | **Autonomous Mneme-backed code self-improvement DAG:** parallel `cairn` + `cargo-octet` + `unittest` oracle gates with `Merge("settled")` cleanup. |
| [`workflows/gb10-silicon-qual.ncl`](../workflows/gb10-silicon-qual.ncl) | 7 | **3-Spark GB10 Silicon Qualification DAG** (pre-flight compute/memory/service qualification). |
| [`workflows/pre-commit.ncl`](../workflows/pre-commit.ncl) | 11 | **Live Git Pre-Commit Shift-Left Gate:** hygiene shield, `AGENTS.md` size cap, strict workflow linting, and core safety checks. |

## Launching Future Multi-Epoch Campaigns (Zero Bash Glue)

Launch directly through `systemd-run --user --wait` executing a single `lattice run` of `open-ended-meta-rsi-campaign`:

```bash
lattice import --data-dir "$CAMPAIGN_WS/lattice_data" workflows/open_ended_meta_rsi_campaign.ncl
RSI_CAMPAIGN_WS="$CAMPAIGN_WS" \
RSI_CAMPAIGN_EPOCH_A="meta_epoch_040" \
RSI_CAMPAIGN_EPOCH_B="meta_epoch_041" \
RSI_CAMPAIGN_HISTORY_EPOCHS="meta_epoch_019 ... meta_epoch_039" \
  lattice run --allow-local-effects \
    --data-dir "$CAMPAIGN_WS/lattice_data" \
    --record-cassette "$CAMPAIGN_WS/cassette" \
    open-ended-meta-rsi-campaign
```

## Auditing the OnixResearch Stack

```bash
lattice import --data-dir /tmp/onix-audit/lattice_data workflows/onix-stack-sync-and-audit.ncl
lattice run --allow-local-effects --data-dir /tmp/onix-audit/lattice_data onix-stack-sync-and-audit
```

## Deprecated Legacy Shell Runners

`scripts/run-wave.sh`, `scripts/mneme-verify-wave.sh`, and `scripts/mneme-sync-direction.sh` are preserved strictly for historical archive reproduction; all new experiments and verifications MUST invoke the Lattice DAGs above.
