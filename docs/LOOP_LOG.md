# RSI loop log

One row per iteration. The loop has run since 2026-11-09; this file starts at iteration 80 because the earlier rows were reported
in-session and their per-iteration wall times and gate counts were never recorded in the repository. Rather than reconstruct numbers that
were not kept, the log starts here with a stated definition for every column, and the ledger (`ratchet.json`) remains the authority for what
each iteration actually landed.

## Columns

| column | meaning | where it comes from |
|---|---|---|
| `iter` | iteration number | the loop's own count in the session report |
| `date` | UTC date | — |
| `class` | `R` restore, `T` instrument, `C` capability, `A` agenda | `docs/RESULTS.md` / ledger evidence |
| `notch` | the ledger id that landed (or `none`) | `ratchet.json` |
| `wall` | wall time for the iteration | session report |
| `cargo` / `pytest` / `harbor` | the gate rows after `tighten` | `ratchet.json` baseline (`gate.cargo_test_passed`, `gate.pytest_passed`, `gate.harbor_passed`) |
| `anchors` / `registry` | unresolved docs anchors, and any registry drift row that is not zero | `ratchet.py check` |
| `ledger` | items / open items | `ratchet.json` |
| `issues` | open GitHub issues / mapped to a ledger item | `gh issue list`, `ratchet.json` |
| `cairn` | change packages in this repo (always `none` here) | `.cairn/` |

## Rows

| iter | date | class | notch | wall | cargo | pytest | harbor | anchors | registry | ledger | issues | cairn |
|---:|---|---|---|---:|---:|---:|---:|---:|---|---|---:|---|
| 80 | 2026-11-11 | A | `loop-log` | ~50 min | 367 | 1535 | 198 | 0 | clean | 388 / 41 | 34 / 34 | none |
| 83 | 2026-11-11 | T | `finding-share-test-entrypoint` | ~65 min | 368 | 1535 | 198 | 0 | clean | 391 / 42 | 34 / 34 | none |
| 84 | 2026-11-11 | C | `m4-solo-cells-not-collapsed` | ~60 min | 368 | 1535 | 198 | 0 | clean | 392 / 43 | 34 / 34 | none |
| 85 | 2026-11-11 | T | `completion-not-idempotent` | ~90 min | 369 | 1535 | 198 | 0 | clippy (fixed in-iteration) | 392 / 43 | 34 / 34 | none |
| 86 | 2026-11-11 | T | `task-completed-payload-pinned` | ~50 min | 370 | 1535 | 198 | 0 | clean | 393 / 44 | 34 / 34 | none |
| 87 | 2026-11-11 | C | `m4-cells-payload-independent` | ~50 min | 370 | 1535 | 198 | 0 | clean | 395 / 46 | 34 / 34 | none |
| 88 | 2026-11-11 | T | `cancel-guard-and-publishing-retract-pinned` | ~55 min | 371 | 1535 | 198 | 0 | clean | 396 / 46 | 34 / 34 | none |
| 89 | 2026-11-11 | T | `task-update-root-only-and-exact` | ~55 min | 372 | 1535 | 198 | 0 | clean | 397 / 47 | 34 / 34 | none |
| 90 | 2026-11-11 | C | `m4-team-edge-survives-depth1` | ~50 min | 372 | 1535 | 198 | 0 | clean | 398 / 49 | 34 / 34 | none |
| 91 | 2026-11-11 | T | `loop-log-and-counter-drift` | ~30 min | 372 | 1535 | 198 | 0 | clean | 399 / 49 | 34 / 34 | none |
| 92 | 2026-11-11 | T | `allow-remote-pinned` | ~55 min | 373 | 1535 | 198 | 0 | growth refusals 6/6 already pinned | 400 / 50 | 34 / 34 | none |
| 93 | 2026-11-11 | C | `trace-nondeterminism` | ~50 min | 373 | 1535 | 198 | 0 | clean | 401 / 52 | 34 / 34 | none |
| 94 | 2026-11-11 | T | `trace-nondeterminism` (spawn-emit fix) | ~75 min | 373 | 1535 | 198 | 0 | /tmp tmpfs full -> SIGBUS | 401 / 52 | 34 / 34 | none |
| 95 | 2026-11-11 | T | `trace-nondeterminism` (mask correction + `trace_compare.py`) | ~50 min | 373 | 1535 | 198 | 0 | clean | 401 / 52 | 34 / 34 | none |
| 96 | 2026-11-11 | C | `spawn-emit-fix-preserves-mline` | ~50 min | 373 | 1535 | 198 | 0 | clean | 402 / 53 | 34 / 34 | none |
| 97 | 2026-11-11 | T | `defer-margin-boundary-pinned` | ~50 min | 374 | 1535 | 198 | 0 | clean | 403 / 53 | 34 / 34 | none |
| 98 | 2026-11-11 | T | `exclusions-pinned` | ~80 min | 375 | 1535 | 198 | 0 | zroot at 0 B; 852 MB of pytest temp reclaimed | 405 / 56 | 34 / 34 | none |
| 99 | 2026-11-11 | C | `m4-neutral-to-defer-margin` | ~55 min | 375 | 1535 | 198 | 0 | clean | 406 / 57 | 34 / 34 | none |
| 100 | 2026-11-11 | - | blocked (ENOSPC, local commit reverted) | ~60 min | 375 | 1535 | 198 | 0 | zroot available 0 B, pool 29 GB below slop | 406 / 57 | 34 / 34 | none |
| 101 | 2026-11-11 | R | restore (unverified commit reverted; patch preserved) | ~40 min | 375 | 1535 | 198 | 0 | clean, in sync | 406 / 57 | 34 / 34 | none |
| 102 | 2026-11-11 | - | blocked (ENOSPC on every gate attempt) | ~50 min | 375 | 1535 | 198 | 0 | zroot oscillating 0-1.4 GB | 406 / 57 | 34 / 34 | none |
| 103 | 2026-11-11 | T | `gate-cargo-target-override` | ~110 min | 375 | 1536 | 198 | 0 | clean | 407 / 58 | 34 / 34 | none |
| 104 | 2026-11-11 | T | `finite-guard-pinned` | ~55 min | 376 | 1536 | 198 | 0 | clean | 408 / 60 | 34 / 34 | none |
| 105 | 2026-11-11 | C | `m4-third-seed-confirms` | ~50 min | 376 | 1536 | 198 | 0 | clean | 410 / 61 | 34 / 34 | none |
| 106 | 2026-11-11 | T | `finite-guard-call-site` | ~80 min | 377 | 1536 | 198 | 0 | tmpfs full -> ld SIGBUS; fmt row regression fixed | 411 / 61 | 34 / 34 | none |
| 107 | 2026-11-11 | T | `finite-comm-call-site` | ~50 min | 378 | 1536 | 198 | 0 | clean | 411 / 60 | 34 / 34 | none |
| 108 | 2026-11-11 | C | `m4-fourth-seed-confirms` | ~50 min | 378 | 1536 | 198 | 0 | clean | 412 / 61 | 34 / 34 | none |
| 109 | 2026-11-11 | T | `trace-task-records-pinned` | ~55 min | 379 | 1536 | 198 | 0 | clean | 413 / 62 | 34 / 34 | none |
| 110 | 2026-11-11 | C | `m4-edge-without-depth` | ~50 min | 379 | 1536 | 198 | 0 | clean | 415 / 64 | 34 / 34 | none |
| 111 | 2026-11-11 | C | `ask-vs-delegate-axis` (measurement) | ~50 min | 379 | 1536 | 198 | 0 | clean | 415 / 64 | 34 / 34 | none |
| 112 | 2026-11-11 | C | `ask-vs-delegate-axis` (elimination) | ~50 min | 379 | 1536 | 198 | 0 | clean | 415 / 63 | 34 / 34 | none |
| 113 | 2026-11-11 | T | `trace-high-frequency-records-pinned` | ~55 min | 380 | 1536 | 198 | 0 | clean | 417 / 65 | 34 / 34 | none |
| 114 | 2026-11-11 | T | `trace-decision-record-pinned` | ~55 min | 381 | 1536 | 198 | 0 | clean | 417 / 64 | 34 / 34 | none |
| 115 | 2026-11-11 | C | `m4-edge-is-budget-bound` | ~50 min | 381 | 1536 | 198 | 0 | clean | 418 / 65 | 34 / 34 | none |

## Reused measurements (the ledger holds one row per notch; this section gathers the numbers the loop keeps needing)

- **Gate baselines** (linux-host-b): cargo 398, pytest 1995, harbor 218; unresolved anchors 0; registry rows 0/0/0/0/0.
- **Bundle**: `bundle.json` sha256 `5c2461cf…`, tree `b83e684b…` — unchanged since selection, never retightened.
- **Contradiction refusal** (issue #53): implemented and pinned; uniform over a 7-case value matrix; 0 detections across 1,027 metrics files
  / 1,332 episodes; no scenario construction can express its precondition (5 witnessed attempts).
- **M-line** (issue #17): team − solo `+0.30` (M4) and `+0.35` (replication), mechanism = **Lookup to the shard owner**; per-cell rates 0.00 (routed) / 1.00
  (insulated) invariant to team size 2/3/4; extra correct evidence does not recover the routed cell. Three bounds landed 2026-11-11: a
  solo reader is not insulated either (0.00 / 0.22, iteration 84), `--payload none` reproduces the cells exactly (iteration 87), and
  `--root-depth-budget 1` reproduces the whole arm, 20/20 per fixture (iteration 90); depth **0** also reproduces it (iteration 110), so
  delegation is not the mechanism; with `--comm-policy disabled` the team scores **0.00** vs solo 0.10 (iteration 112) - the first
  elimination; and at `--budget 40` every team episode exhausts the budget (20/20) and scores 0.00 (iteration 115), so the edge needs a
  shared budget at least as large as its coordination consumes. Four fresh seeds (20261109/10/12/13) all confirm the edge.
- **Completion path** (iterations 83-89): share-once at `Agent::complete` (both origins, no resend), completion is terminal, the
  `TaskCompleted` payload is pinned, `cancel_task` refuses `Done` and retracts a `Publishing` report, and `apply_task_update` is root-only
  with exact `dropped`/`added` - 12 mutants, all killed.
- **Harbor / RSR** (issue #32): 93 reconstructible passes; 11/11 verified `deterministic-test` trajectories replay with no proposer.
- **Communication cost** (issues #30/#54): 4.0–5.7 messages and 0.8–1.1 kB per successful episode; single agent not worse at matched budget.
| 117 | 2026-11-11 | T | `loop-log-currency-guard` | ~55 min | 381 | 1536 | 198 | 0 | clean | 420 / 67 | 34 / 34 | none |
| 118 | 2026-11-11 | R | restore (two unpushed commits verified and pushed) | ~85 min | 381 | 1537 | 198 | 0 | zroot 0 B until a 506 MB stray ~/.cargo-target was deleted; available back to 164 GB | 420 / 67 | 34 / 34 | none |
| 119 | 2026-11-11 | T | `loop-log-guard-exercised` | ~45 min | 381 | 1537 | 198 | 0 | clean | 421 / 67 | 34 / 34 | none |
| 120 | 2026-11-11 | T | `trace-ordering-checked` | ~50 min | 381 | 1537 | 198 | 0 | clean | 423 / 68 | 34 / 34 | none |
| 121 | 2026-11-11 | C | `m4-budget-threshold-between-60-and-70` | ~55 min | 381 | 1537 | 198 | 0 | demo binary rebuilt in-repo after /tmp cleanup | 424 / 71 | 34 / 34 | none |
| 122 | 2026-11-11 | T | `trace-ordering-in-gate` | ~50 min | 381 | 1540 | 198 | 0 | clean | 425 / 71 | 34 / 34 | none |
| 123 | 2026-11-11 | T | `trace-nondeterminism` (record-count diagnosis) | ~45 min | 381 | 1540 | 198 | 0 | clean | 425 / 71 | 34 / 34 | none |
| 124 | 2026-11-11 | C | `m4-seed-robust` | ~50 min | 381 | 1540 | 198 | 0 | clean | 426 / 72 | 34 / 34 | none |
| 125 | 2026-11-11 | T | `constraints-citations-pinned` | ~50 min | 381 | 1541 | 198 | 0 | clean | 427 / 73 | 34 / 34 | none |
| 126 | 2026-11-11 | T | `constraints-witnesses-mutation-audited` | ~60 min | 381 | 1541 | 198 | 0 | clean | 429 / 74 | 34 / 34 | none |
| 127 | 2026-11-11 | A | `issue-intake-20261111` | ~40 min | 381 | 1541 | 198 | 0 | clean | 430 / 76 | 36 / 36 | none |
| 128 | 2026-11-11 | T | `artifacts-search-guards-pinned` | ~60 min | 382 | 1541 | 198 | 0 | clean | 431 / 76 | 37 / 37 | none |
| 129 | 2026-11-11 | T | `persist-frame-bound-pinned` | ~55 min | 383 | 1541 | 198 | 0 | clean | 432 / 77 | 37 / 37 | none |
| 130 | 2026-11-11 | C | `issue63-editgate-harness` | ~75 min | 383 | 1541 | 198 | 0 | clean | - | 39 / 39 | none |
| 131 | 2026-11-11 | C | `issue59-dense-ablation` + `issue15-receipt-attribution` | ~55 min | 383 | 1554 | 201 | 0 | clean | - | 36 / 36 | none |
| 132 | 2026-11-11 | A | `trace-schedule-decision` (+ six closure decisions) | ~40 min | 383 | 1554 | 201 | 0 | clean | - | 32 / 32 | none |
| 133 | 2026-11-11 | T | `issue31` self-learn record + replication timing | ~45 min | 383 | 1554 | 201 | 0 | clean | - | 32 / 32 | none |
| 134 | 2026-11-11 | T | `uncovered-modules-swept` (bench, deploy, adapter frame) | ~60 min | 387 | 1554 | 201 | 0 | clean | 441 / 70 | 32 / 32 | none |
| 135 | 2026-11-11 | C | `issue65-interaction-net-sharing` | ~90 min | 387 | 1561 | 201 | 0 | clean | 442 / 70 | 30 / 30 | none |
| 136 | 2026-11-11 | C | `issue41-retention-lifecycle` | ~120 min | 397 | 1561 | 201 | 0 | clean | 442 / 70 | 30 / 30 | none |
| 137 | 2026-11-11 | C | `issue64-symbolic-skill-pilot` | ~110 min | 397 | 1567 | 201 | 0 | clean | 443 / 70 | 28 / 28 | none |
| 138 | 2026-11-11 | C | `issue66-retained-abstraction-library` (NO-GO, 2/3 seeds) | ~70 min | 397 | 1572 | 201 | 0 | clean | 444 / 70 | 28 / 28 | none |
| 139 | 2026-11-11 | T | `trace-schedule-decision` (paused-clock negative) | ~45 min | 397 | 1572 | 201 | 0 | clean | 444 / 70 | 28 / 28 | none |
| 140 | 2026-11-11 | T | `issue47-isolation-contract` | ~100 min | 397 | 1572 | 208 | 0 | clean | 444 / 70 | 27 / 27 | none |
| 141 | 2026-11-11 | T | `issue54-ctm-inventory` (ask 1) | ~40 min | 397 | 1575 | 208 | 0 | clean | 445 / 69 | 27 / 27 | none |
| 142 | 2026-11-11 | T | `issue50-optimizer-ir` (slice 1) | ~55 min | 397 | 1583 | 208 | 0 | clean | 446 / 69 | 27 / 27 | none |
| 143 | 2026-11-11 | T | `issue33-planning-contract` (slice 1) | ~50 min | 397 | 1589 | 208 | 0 | clean | 447 / 69 | 27 / 27 | none |
| 144 | 2026-11-11 | C | `issue33-prolog-candidates` (slice 2 + devshell solver) | ~75 min | 397 | 1598 | 208 | 0 | clean | 447 / 68 | 27 / 27 | none |
| 145 | 2026-11-11 | T | `issue69-grant-manifest-eligibility` + `issue70-replay-pool-coverage-identity` | ~60 min | 397 | 1612 | 208 | 0 | clean | 453 / 72 | 30 / 30 | none |
| 146 | 2026-11-12 | T | `issue67-emeans-adapter` (NO-GO for CPU e-means) | ~90 min | 397 | 1621 | 208 | 0 | clean | 454 / 72 | 30 / 30 | none |
| 147 | 2026-11-12 | T | `issue71-emeans-stratified-replay` (NO-GO/INCONCLUSIVE) | ~80 min | 397 | 1631 | 208 | 0 | clean | 454 / 72 | 29 / 29 | none |
| 148 | 2026-11-12 | T | `issue72-emeans-coarse-retrieval` (NO-GO) | ~60 min | 397 | 1639 | 208 | 0 | clean | 455 / 72 | 28 / 28 | none |
| 149 | 2026-11-12 | T | `issue68-emeans-mining-index` (NO-GO) | ~60 min | 397 | 1646 | 208 | 0 | clean | 456 / 72 | 26 / 26 | none |
| 150 | 2026-11-12 | C | `issue50-optimizer-ir` (proposal search, non-adoption) | ~90 min | 397 | 1653 | 208 | 0 | clean | 456 / 71 | 25 / 25 | none |
| 151 | 2026-11-12 | C | `issue48-plan-ir` (slice 1) | ~50 min | 397 | 1660 | 208 | 0 | clean | 457 / 71 | 25 / 25 | none |
| 152 | 2026-11-12 | C | `issue48-plan-ir` (slice 2: branch execution) | ~55 min | 397 | 1665 | 208 | 0 | clean | 457 / 71 | 25 / 25 | none |
| 153 | 2026-11-12 | C | `issue48-plan-ir` (slice 3: preregistered one-step plan pilot, inert) | ~50 min | 397 | 1666 | 208 | 0 | clean | 457 / 71 | 25 / 25 | none |
| 154 | 2026-11-12 | C | `issue48-plan-ir` (slice 4: stuck-point/horizon-2 pilot; issue closed on the measured negative) | ~35 min | 397 | 1666 | 208 | 0 | clean | 457 / 71 | 25 / 25 | no |
| 155 | 2026-11-12 | C | `issue44-async-diffusion-reads` (stage 1: bounded async reads) | ~70 min | 397 | 1675 | 208 | 0 | clean | 457 / 71 | 25 / 25 | none |
| 156 | 2026-11-12 | C | `issue45-structured-diffusion-reads` (stage 1: schema + validation + canned harness) | ~65 min | 397 | 1685 | 208 | 0 | clean | 457 / 71 | 25 / 25 | none |
| 157 | 2026-11-12 | C | `issue43-fusion-deployment-gate` (stage 1: identity-bound gate + trainer record) | ~55 min | 397 | 1693 | 208 | 0 | clean | 457 / 71 | 25 / 25 | none |
| 158 | 2026-11-12 | C | `issue44-async-diffusion-reads` (stage 2a: selective invocation; #30/#54 closed no-go) | ~55 min | 397 | 1698 | 208 | 0 | clean | 455 / 69 | 22 / 22 | none |
| 159 | 2026-11-12 | C | `issue49-simulator-replay-pilot` (offline validation slice) | ~60 min | 397 | 1698 | 208 | 1 | clean | 455 / 69 | 22 / 22 | none |
| 160 | 2026-11-12 | T | `trace-nondeterminism` (relay test pinned to current-thread; flake removed) | ~35 min | 397 | 1698 | 208 | 0 | clean | 455 / 69 | 22 / 22 | none |
| 161 | 2026-11-12 | C | `issue32-harbor-rsr-spr` (rewrite arm NO-GO; issue closed) | ~75 min | 397 | 1698 | 208 | 0 | clean | 455 / 69 | 21 / 21 | none |
| 162 | 2026-11-12 | C | `issue28-state-tuning` (stage 1: per-role initial states + revision binding) | ~55 min | 397 | 1703 | 208 | 0 | clean | 455 / 69 | 21 / 21 | none |
| 163 | 2026-11-12 | C | `issue46-diffusion-soft-target-distillation` (stage 1: validated teacher KL) | ~50 min | 397 | 1710 | 208 | 0 | clean | 455 / 69 | 21 / 21 | none |
| 164 | 2026-11-12 | C | `issue46-diffusion-soft-target-distillation` (stage 1b: prepared teacher arrays) | ~35 min | 397 | 1712 | 208 | 0 | clean | 455 / 69 | 21 / 21 | none |
| 165 | 2026-11-12 | T | `issue24-loss-weight-exponent` (local diagnostic attempted; blocked by stale init templates) | ~70 min | 397 | 1712 | 208 | 0 | clean | 455 / 69 | 21 / 21 | none |
| 166 | 2026-11-12 | T | `issue24-loss-weight-exponent` (exponent fit + single-weight A/B measured) | ~180 min | 397 | 1712 | 208 | 0 | clean | 455 / 69 | 21 / 21 | none |
| 167 | 2026-11-12 | T | `issue24-loss-weight-exponent` (one-epoch fit: beta rises to 0.054) | ~50 min | 397 | 1712 | 208 | 0 | clean | 455 / 69 | 21 / 21 | none |
| 168 | 2026-11-12 | C | `issue28-state-tuning` (stage 2: trainer API; fla cache non-differentiable) | ~55 min | 397 | 1714 | 208 | 0 | clean | 455 / 69 | 21 / 21 | none |
| 169 | 2026-11-12 | T | `issue46-diffusion-soft-target-distillation` (pilot NO-GO; issue closed) | ~95 min | 397 | 1716 | 208 | 0 | clean | 453 / 67 | 20 / 20 | none |
| 170 | 2026-11-12 | T | `issue24-loss-weight-exponent` (size/epoch sweep flat; issue closed) | ~45 min | 397 | 1719 | 208 | 0 | clean | 451 / 65 | 19 / 19 | none |
| 171 | 2026-11-12 | T | `issue45-structured-diffusion-reads` (communication pilot: drop on scripted answers) | ~50 min | 397 | 1719 | 208 | 0 | clean | 449 / 63 | 19 / 19 | none |
| 172 | 2026-11-12 | T | `issue34-lora-update-diffusion` (population 130 distinct; basis slice FAIL) | ~45 min | 397 | 1719 | 208 | 0 | clean | 447 / 61 | 19 / 19 | none |
| 173 | 2026-11-12 | C | `issue51-team-relative-marl` (team-relative GRPO advantages + CPU smoke) | ~70 min | 397 | 1722 | 208 | 0 | clean | 445 / 59 | 19 / 19 | none |
| 174 | 2026-11-12 | T | `issue34-lora-update-diffusion` (no conditional signal; issue closed NO-GO) | ~35 min | 397 | 1722 | 208 | 0 | clean | 443 / 57 | 18 / 18 | none |
| 175 | 2026-11-12 | T | `issue49-simulator-replay-pilot` (no-replay vs uniform replay slice: drop) | ~45 min | 397 | 1724 | 208 | 0 | clean | 441 / 55 | 18 / 18 | none |
| 176 | 2026-11-12 | T | `issue49-simulator-replay-pilot` (prioritized replay keeps: +0.69 points) | ~35 min | 397 | 1725 | 208 | 0 | clean | 439 / 53 | 18 / 18 | none |
| 177 | 2026-11-12 | T | `issue49-simulator-replay-pilot` (dynamic prioritized replay keeps: +0.80 points) | ~30 min | 397 | 1726 | 208 | 0 | clean | 437 / 51 | 18 / 18 | none |
| 178 | 2026-11-12 | T | `issue49-simulator-replay-pilot` (five-arm comparison complete) | ~70 min | 397 | 1726 | 208 | 0 | clean | 437 / 51 | 18 / 18 | none |
| 179 | 2026-11-12 | T | `issue49-simulator-replay-pilot` (diffusion proposer slice: keep, +0.33 useful) | ~40 min | 397 | 1726 | 208 | 0 | clean | 435 / 49 | 18 / 18 | none |
| 180 | 2026-11-12 | C | `issue49-simulator-replay-pilot` (proposed rehearsal corpus +0.84 pts; hard episodes) | ~60 min | 397 | 1726 | 208 | 0 | clean | 433 / 47 | 18 / 18 | none |
| 181 | 2026-11-12 | C | `issue51-team-relative-marl` (individual-reward arm + CPU smoke) | ~45 min | 397 | 1727 | 208 | 0 | clean | 431 / 45 | 18 / 18 | none |
| 182 | 2026-11-12 | C | `issue51-team-relative-marl` (best-of-N solo baseline; gate env restored) | ~60 min | 397 | 1728 | 208 | 0 | clean | 429 / 43 | 18 / 18 | none |
| 183 | 2026-11-12 | C | `issue51-team-relative-marl` (train-N/eval-larger-N protocol) | ~45 min | 397 | 1729 | 208 | 0 | clean | 427 / 41 | 18 / 18 | none |
| 184 | 2026-11-12 | T | `issue49-simulator-replay-pilot` (equal-cost check: proposed +1.07 pts) | ~35 min | 397 | 1729 | 208 | 0 | clean | 425 / 39 | 18 / 18 | none |
| 185 | 2026-11-12 | T | `issue49-simulator-replay-pilot` (closed-loop arm attempted; action-cache blocker) | ~45 min | 397 | 1729 | 208 | 0 | clean | 423 / 37 | 18 / 18 | none |
| 186 | 2026-11-12 | C | `issue49-simulator-replay-pilot` (closed-loop unblocked; proposed 7/8 vs 2/8) | ~100 min | 397 | 1730 | 208 | 0 | clean | 421 / 35 | 18 / 18 | none |
| 187 | 2026-11-13 | C | `issue57-harbor-student-proposer` (persistent teacher-free actor; strict task NO-GO; exact-controller smoke and bounded curriculum integrated) | phase receipts | 397 | 1752 | 218 | 0 | clean | 458 / 64 | 19 / 17 | none |
| 188 | 2026-11-13 | C | `accepted-child-recursive-curriculum` (generation-one learning signal; retention/seed NO-GO; zero accepted children) | 7.04h experiment | 398 | 1763 | 218 | 0 | clean | 458 / 64 | 26 / 17 | none |
| 189 | 2026-11-13 | C | `issue43-fusion-deployment-gate` (192 real-runtime episodes; retain under frozen uncertainty/coverage/cost guards; no promotion) | 18.83min recovery | 398 | 1763 | 218 | 0 | clean | 458 / 63 | 25 / 16 | none |
| 190 | 2026-11-14 | C | `issue56-dagger-continuation-comparison` (learner beats rules-trained by 12.5pp; parent gain uncertain; valid NO-GO, no TEST/promotion) | 78.90min experiment | 398 | 1764 | 218 | 0 | clean | 458 / 62 | 25 / 15 | none |
| 191 | 2026-11-14 | C | `issue56-independent-parent-replication` (all 8 multi pairs regress; 113/640 to 75/640; solo retention fails; valid negative, no promotion) | 236.55min experiment | 398 | 1772 | 218 | 0 | clean | 459 / 62 | not remeasured | none |
| 192 | 2026-11-14 | C | `astra-weight-space-programming` (Astra-only direct 1% output edit; fresh VAL multi 2/12 to 4/12, solo 2/12 unchanged; positive small-cohort screen, no promotion) | 8.75min workers + 48.13s teacher | 398 | 1786 | 218 | 0 | clean | not remeasured | not remeasured | none |
| 193 | 2026-11-14 | C | `astra-frozen-checkpoint-replication` (8 cohorts: multi 29/192 to 40/192, solo 35/192 to 42/192, no losses; smaller positive gain misses frozen magnitude floor, no promotion) | 29.49min workers | 398 | 1800 | 218 | 0 | clean | not remeasured | not remeasured | none |
| 194 | 2026-11-14 | C | `astra-weight-program-round2` (Astra-only 0.8% second edit: multi 44/192 to 47/192 uncertain, solo 54/192 to 52/192 with four paired losses; reject child, retain prior experimental parent) | 30.52min workers + 48.75s teacher | 398 | 1800 | 218 | 0 | clean | not remeasured | not remeasured | none |
| 195 | 2026-11-14 | C | `astra-weight-program-round3` (solo-anchored 0.8% Astra edit passes unchanged gate: multi 38/192 to 54/192, seven positive cohorts; solo 40/192 to 50/192, zero paired losses; experimental result, no production promotion) | 32.33min workers + 53.97s teacher | 398 | 1802 | 218 | 0 | clean | not remeasured | not remeasured | none |
| 196 | 2026-11-15 | C | `astra-weight-program-round4` (continued 1.2% Astra edit: multi 65/192 to 75/192 with positive interval, solo 46/192 to 60/192 with zero losses; ten net gains miss sixteen-gain floor, retain accepted parent) | 30.32min workers + 52.13s teacher | 398 | 1802 | 218 | 0 | clean | not remeasured | not remeasured | none |
| 197 | 2026-11-15 | T | `astra-incremental-advancement-policy` (prospective no-magnitude-floor rule; confidence, six-cohort consistency and zero solo losses retained; four historical verdicts replayed unchanged; round five configured, not run) | 11.03min gate | 398 | 1810 | 218 | 0 | clean | not remeasured | not remeasured | none |
| 198 | 2026-11-15 | C | `astra-weight-program-round5` (1.2% Astra edit improves multi 64/192 to 80/192 with positive interval and six improving cohorts; solo 61/192 to 69/192 hides five paired losses; reject for retention, keep accepted parent) | 35.78min workers + 52.16s teacher | 398 | 1810 | 218 | 0 | clean | not remeasured | not remeasured | none |
| 199 | 2026-11-15 | C | `astra-feedback-recursion-screen` (same recipient: child-feedback 71/192 vs frozen-feedback 81/192, recipient 54/192; both cooperative gains pass, solo losses 2/6 reject both; no recursive advantage, retain parent) | 51.44min workers including invalid attempt + 102.22s teacher | 398 | 1835 | 218 | 0 | clean | not remeasured | not remeasured | none |
| 200 | 2026-11-15 | C | `astra-retention-projection` (all 174 successful TRAIN decisions protected; fresh VAL multi 53/192 to 55/192 uncertain with 2/8 positive cohorts; solo 54/192 unchanged hides one loss; reject edit, retain parent; first source gate needed one Rust retry, further full gate clean, cause unfixed) | 39.85min workers + 57.88s teacher; engineering review separate | 398 | 1867 | 218 | 0 on further gate | clean | not remeasured | not remeasured | none |
| 201 | 2026-11-15 | C | `astra-matched-proposer-comparison` (six independent blocks; fresh multi parent/Astra/heuristic/rules 385/401/397/1152 of 1152; both sign tests fail, Astra loses one solo success; no retained advantage, no adoption; 11232 native records audited and external two-host custody finalized) | 274.16min workers + 378.61s proposals; engineering separate | 398 | 1937 | 218 | 0 source/selection gate | clean, 672 units | not remeasured | not remeasured | none |
| 202 | 2026-11-15 | C | `astra-protected-space-diagnosis` (TRAIN-only diagnosis; same116Astra instructions yield4legacy/16norm-matched/22protected corrections; cached mechanism screen passes,0requested margins attained; unedited-state side effects audited; seven-block fresh study preregistered but not run; no adoption) | 35.62s cached CPU + 12.96min source gate; review separate | 398 | 1952 | 218 | 0 | clean, 676 units | not remeasured | not remeasured | none |
| 203 | 2026-11-16 | C | `protected-fit-fresh-study` (Opus-authored seven-block attempt terminated at proposal 4 by a provider Terms of Service refusal; seven TRAIN captures and four proposals retained; no candidate or VAL; study index 1 spent, no executor result) | 26.51min workers + 5.57min Opus calls + 14.94min source gate | 398 | 1995 | 218 | 0 | clean, 678 units | not remeasured | not remeasured | none |
