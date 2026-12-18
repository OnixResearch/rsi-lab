# Soft-MTP applicability in RWKV-CLM (issue #5)

Verdict, criterion 1: **no-go for the current scorer**, documented rather than forced. The decision
rests on four inventory facts, and `python/tests/test_soft_mtp_applicability.py` pins each of them
so that a future change fails a test instead of silently inheriting this verdict.

## Inventory: what the code actually exposes

Inspected at this revision:

| ingredient Soft-MTP needs | what RWKV-CLM has | verdict |
|---|---|---|
| student logits `[positions, vocab]` from a **shared linear readout** | Stage C projects a *pooled* feature row: `features_grad` = `cat[last hidden, mean hidden]` over a read suffix, then `head(feats)` -> `z [B, P]`, candidate logits `[B, Kmax]` | **absent**: no token axis in the scorer (`test_candidate_logits_have_no_token_axis`) |
| aligned student/teacher **target position** | there is no position to align: decisions are one pooled row each; candidates are arbitrary rendered texts with unequal supports | **absent** |
| a **token-level teacher** distribution at those positions | the teacher channel is *candidate-level*: `teacher_p` (soft target over candidates) and `teacher_z` (embeddings); no `teacher_logits`/`teacher_tokens` anywhere | **absent** (`test_targets_are_candidate_distributions`) |
| a trainable shared readout whose CE gradient can be routed | `lm_logits_grad` exists and carries autograd (adapters get gradient through hidden rows), but the readout module is the frozen base `lm_head`; inference `logits()` is `no_grad` | **partial**: token-level logits yes, *shared trainable* readout no (`test_the_lm_readout_is_frozen_and_reached_without_grad_in_inference`) |

Soft-MTP's paper recovers a stop-teacher KL gradient upstream through an aligned-CE path on a shared
readout. Nothing above supplies an alignment, a token-level teacher, or a trainable readout, so
applying the paper's one-line routing here would be an unmatched-candidate relabel, which the
ticket forbids by name.

## Why the candidate-action route is closed, not merely unproven

`JointPolicy` scores explicit masked candidate lists; two decisions generally have different
candidates, different orders, different mask denominators and different normalizations. The existing
candidate KL (`lambda_kl` over candidate log-probabilities) is already the honest baseline for that
channel. Deriving Soft-MTP for unmatched candidate support is a research derivation, not an
implementation step, and no such derivation exists in this repo.

## The conditions for a future token-level path

If someone wants the token-level path later, it needs, in this order, all four:

1. **A token-stream decision dataset**: contiguous token windows with episode-boundary and
   padding masks, per-head valid-target counts and the paper's per-head normalization.
2. **A causal future-token head set** (`h` horizons) over the student hidden rows, at identical
   target positions for student and teacher.
3. **A token-level teacher** that scores *the same* tokens at *the same* positions, with the
   stop-gradient at the teacher boundary. Our current teacher channel cannot do this; provisioning a
   token teacher is a separate, costed experiment.
4. **A shared trainable readout** replacing the frozen `lm_head` for the auxiliary path while keeping
   ordinary NTP on the same readout — with independent verification that the output-head CE gradient
   is unchanged and that no teacher-path gradient leaks.

Tiny fixtures (criterion 2: routed hidden-state and upstream-parameter gradients against an explicit
detached-teacher forward-KL oracle, unequal valid-target counts, padding/short/empty sequences,
episode resets, forward-value invariance, precision tolerances) become meaningful **only after**
ingredients 2-4 exist. Writing them now would be testing a head that does not exist.

## Boundaries respected

No training run, model/provider call, GPU job, paid compute, backbone change, dataset and no code
change to the trainer or `JointPolicy`. The four applicability tests are structural assertions about
existing source, not a new capability. #4's retention controls and NeuralStream #3's export/promotion
boundaries remain where they are; nothing here needs them yet because nothing was fit.
