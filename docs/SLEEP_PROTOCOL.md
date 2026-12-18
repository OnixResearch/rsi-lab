# Sleep-inspired sequential-retention protocol (frozen)

Issue #4 asks whether *offline consolidation* retains earlier skills while new ones are learned,
separately from explicit retrieval and recurrent-state carryover. This document and
`python/configs/sleep/protocol-v1.json` are the preregistration: they are committed **before any
model-quality run**, and a run must match the protocol's sha256 exactly.

Nothing here is a reproduction of Google's Sleep framework, and nothing here trains anything. The
label is deliberately **Sleep-inspired**: no MoE expansion, no continuum-memory hierarchy, no
token-level seeding, no full dreaming loop is claimed or implemented.

## What is frozen

| item | value |
|---|---|
| arms | `frozen_baseline`, `explicit_retrieval`, `replay_only`, `consolidation_candidate` — exactly these four, in that order |
| phases | A (earlier family), then B and C (fixed new TRAIN phases), from one common initial checkpoint |
| paired seeds | three per cohort: development `2026110101-03`, selection `2026110201-03`, final `2026110301-03` |
| budgets | replay rows 5000, updates 4000, wall clock 21600 s |
| schedule | per phase: task family, source manifest sha256, trainable parameters, candidate set, exposure, stopping rule |
| gates | decision accuracy and closed-loop success each need `min_acquisition` 0.05 and `max_worst_forgetting` 0.30 |
| reset before every episode | recurrent state, inboxes, temporary context, mutable caches |

The loader (`train/sleep/protocol.py`) refuses a protocol that misses any of these, naming the
field, and refuses an arm order other than the four. It also refuses a candidate that does not
state what it distils, whether it claims token-level KD, and how samples are selected.

## The four arms, and what separates them

1. **Frozen baseline** - unchanged checkpoint, no cross-episode retrieval, no parameter updates.
2. **Explicit retrieval** - the same frozen checkpoint plus bounded, current, authorized
   source-memory reads only. A source-read receipt is not permission to train.
3. **Replay-only adaptation** - sequential adaptation with a fixed-budget TRAIN replay pool and no
   new consolidation objective.
4. **Consolidation candidate** - an isolated adapter/head objective that distils authorized
   earlier experience while the new phase is learned; base weights stay frozen.

The candidate is capacity- and data-matched to arm 3 on purpose: the same projection/head, the same
authorized rows, no synthetic examples. If that ever changes, `capacity_matched_ablation` becomes
mandatory and the loader refuses the protocol without it - a gain may not be attributed to
consolidation when only capacity, data or compute changed.

## The matrix and the quantities

`R[t][j]` is held-out family `j`'s accuracy after learning phase `t` (`0` pre-exposure, `1` after A,
`2` after B, `3` after C). Decision accuracy and closed-loop episode success are kept as **separate
matrices**, and neither is reported as the other.

- acquisition of family `j` = `R[acquired_at(j)][j] - R[0][j]`
- backward transfer of `j` = `R[last][j] - R[acquired_at(j)][j]`
- worst forgetting = `R[acquired_at(j)][j] - min over t > acquired_at(j) of R[t][j]`
- mean forgetting = the mean of `R[acquired_at(j)][j] - R[t][j]` over the same later rows

`gate()` names any family with negative backward transfer rather than letting the mean hide it:
an aggregate improvement cannot mask a predeclared subgroup regression.

## CPU fixtures, committed first

`train/sleep/fixtures.py` computes all of the above on a synthetic outcome grid whose bytes depend
only on the spec: each `(arm, family)` stream is `np.random.default_rng` seeded from a sha256 of the
spec seed, arm and family (`fixtures.stream_seed`), never from Python's `hash()`, whose `str` salt
changes per process. The tests check this in two interpreters with different `PYTHONHASHSEED`.
There are 40 checks per family per measurement, so accuracy is not binary. Untrained, a family keeps
its pre-exposure row until its own phase. `python/tests/test_sleep_protocol.py`
pins fifteen behaviours: the four arms, the three-seed floor, no final/development seed overlap, an
unfrozen schedule field refused by name, unfrozen gates refused, determinism, the matrix shape, and
the definitions of acquisition, backward transfer and forgetting on a hand-checkable row.

These fixtures are what a model-quality run will be judged by. They are not evidence about any
model.

## Budget outcome: reached, not reached, refused

Any equal-score comparison must carry a preregistered target per metric and report
`reached` / `not_reached`. A run that exhausts its frozen budget before its target is
`not_reached`, never a score, and spending more than a budget is an error rather than a quiet
overrun.

## The authorized pilot run (2026-10-30)

Three development seeds of the frozen protocol's cohort (`2026110101-03`), the frozen budgets
(4000 updates, 5000 replay rows), and three of the four arms. Rows are family accuracy at
pre-exposure and after phases A, B, C — mean over the three seeds:

| arm | A: pre -> after A / after C | B: pre -> after B / after C | C: pre -> after C |
|---|---|---|---|
| frozen baseline | 0.311 -> 0.311 / 0.311 | 0.273 -> 0.273 / 0.273 | 0.297 -> 0.297 |
| replay-only | 0.311 -> **0.728** / 0.728 | 0.273 -> **0.327** / 0.327 | 0.297 -> **0.276** |
| consolidation candidate | 0.311 -> **0.728** / 0.728 | 0.273 -> **0.327** / 0.317 | 0.297 -> **0.280** |

Per-seed paired deltas of the mean accuracy against the frozen baseline (criterion 3, three seeds):

| arm | seed 2026110101 | 2026110102 | 2026110103 | mean | sd |
|---|---|---|---|---|
| replay-only | +0.0957 | +0.1116 | +0.1305 | **+0.1126** | 0.0174 |
| consolidation candidate | +0.0948 | +0.1123 | +0.1311 | **+0.1127** | 0.0182 |
| explicit retrieval | -0.0052 | -0.0171 | -0.0052 | **-0.0092** | 0.0069 |

Replay-only and the consolidation candidate are the same to four digits on every seed: whatever the
distillation objective did here, it did not separate from replay. Retrieval is consistently negative
on all three seeds, small and tight (sd 0.0069).

| arm | A acquisition / worst forgetting | B acquisition | C acquisition | gate |
|---|---|---|---|---|
| frozen baseline | 0 / 0 | 0 | 0 | fail (no acquisition) |
| explicit retrieval | 0 / **0.031** | **-0.022** | **-0.009** | fail, family A regressed |
| replay-only | +0.418 / 0.004 | +0.053 | -0.021 | **pass** |
| consolidation candidate | +0.418 / 0.012 | +0.053 | -0.017 | **pass** |

Four things this says, and three it does not:

- the synthetic task is **learnable and retained**: family A rises +0.42 and its worst forgetting is
  0.004, so this task family poses no catastrophic forgetting at all;
- families B and C are barely acquired (+0.05 and **negative**), so a sequential run here dilutes
  rather than consolidates - the protocol's `min_acquisition` gate of 0.05 fails for C on its own;
- **consolidation and replay-only are indistinguishable** (differences <= 0.003 apart from B's worst
  forgetting, 0.012 vs -0.002), which is the honest outcome of a matched comparison, not a refusal;
- the **explicit-retrieval arm now runs** through an authorized, current and bounded evidence
  channel (`train/sleep/retrieval.py`): a read needs a grant naming the manifest digests it
  authorizes, the digest must be current, reads are counted against a budget, the arm may read
  earlier phases' TRAIN rows only, and no parameter moves. Its measured effect here is **negative**:
  mixing earlier-phase candidate priors into a frozen policy degrades every family (worst
  forgetting 0.031, A regressed), which is what "retrieve but do not learn" looks like on this
  synthetic set.

Reused controls, so the ticket's criterion 2-5 status is not overstated: the protocol's frozen
gates and the per-family regression naming are exercised; the retrieval channel refuses
unauthorized, stale and over-budget reads in tests; the **closed-loop success matrix is not
measured** (synthetic features have no episode success to report, and decision accuracy is not it);
expired/withdrawn grants, `select_best` incumbent protection and Neural Stream's authorization reuse
are **not yet exercised** by this run.

It does not say anything about the hybrid RWKV head: features here are deterministic synthetic ones.
It is a pilot of the protocol's machinery under the frozen budgets, with the fourth arm absent and
stated as absent. The final cohort (`2026110301-03`) stays unread.

### Correction: the pilot's values cannot be re-derived (2026-11-05)

The pilot's synthetic families (`run._family_prepared`) and its replay mix were seeded from
`hash()` of a tuple holding a `str`, as were the CPU fixtures. That hash is salted per process unless
`PYTHONHASHSEED` is fixed; devenv fixes it at 0, so the gate saw one fixed draw. The same `run_arm`
call returns different rows under different salts (family C's pre-exposure accuracy is 0.475, 0.275
and 0.375 under salts 0, 1 and 2, at `spec_seed=1, n_train=200, n_measure=40`).

The pilot's driver, its `PilotConfig.spec_seed` and its environment were not recorded. Under
`PYTHONHASHSEED=0` and `PilotConfig`'s default sizes, none of seven plausible spec seeds (20261030, 0,
1, 4, 20261101, 2026110101, and each cohort seed itself) reproduces its frozen-baseline pre-exposure
means (0.311 / 0.273 / 0.297).
The tables above therefore cannot be re-derived from this repository. All three arms show the same
pre-exposure rows, so within the pilot the arms shared their families, and its comparisons between
arms stand as recorded. Its individual values do not reproduce.

From this correction on:
- both seeds come from a sha256 of their inputs (`fixtures.stream_seed`);
- `run_arm` returns the `PilotConfig` it ran;
- tests check a fixture and a training arm across processes with different salts.

A later run of this protocol therefore draws other synthetic families than the pilot did. The frozen
protocol file, its seeds, budgets and gates are unchanged.

## What this protocol does not authorize

Backbone retraining, live deployment, automatic promotion, a new authority mechanism, or compute
spending. A model-quality run needs a separately authorized execution target and budget. A result
is a benchmark recommendation, and rollback state plus immutable attempt records are preserved;
`select_best` keeps the incumbent eligible and a losing checkpoint is never deployed.

**This does not establish erasure or unlearning from weights.** Retention here means measured
performance on held-out families, nothing more.
