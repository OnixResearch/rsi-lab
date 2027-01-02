# rsi-lab

Renamed from `rwkv-clm` on 2026-11-07. Inside the repo the old name stays where recorded artifacts and
receipts bind it: the Python package `rwkv_clm_adapter`, `RWKV_CLM_*` environment variables,
`rwkv-clm-*` artifact formats, and host paths such as `~/git/rwkv-clm` and `~/rwkv-clm-data`.

Research prototype of a continuously running, cooperative agent swarm. Many logical agents
share one set of model weights but keep private recurrent memory, tasks and inboxes. Each
agent is an **RWKV-7** recurrent state. Decisions rank explicitly supplied candidate
actions with **CLM-style contrastive scoring** (CLM-v0.1-8B on a Qwen3-8B encoder).
Agents talk to each other with targeted, asynchronous messages. The runtime is Rust/Tokio
with **irpc**: in-process channels locally, and irpc over **Iroh** (QUIC, postcard)
between processes and hosts. Inference, weight compilation, governance, simulation, and fleet
orchestration run natively in pure Rust (`swarm-cuda`, `swarm-model`, `swarm-server`, `rsi-tools`,
`rsi-run`, `cargo xtask`) with frozen experiment configs and ledgers under `configs/` (see
[docs/RUST_MIGRATION_PLAN.md](docs/RUST_MIGRATION_PLAN.md)).

Policies only score the candidates they are given. The runtime validates and executes the
chosen action; routing, delivery, identity, persistence and tool execution stay in the
runtime. Latent messages (issue #16) are off by default: with `--latent-k K` a sender's decision
also composes `k` input-embedding vectors that ride beside its message text and that the receiver
ingests after it; raw states are never sent or merged.

## Status

| claim | status | evidence |
|---|---|---|
| **Messages were delivered**: runtime, transport, persistence and recovery work | **Yes, on every transport tested (2026-10-23).** With no model in the loop (deterministic-test), one 180-job fault matrix ran in one process (local channels and Iroh loopback), across two node processes, and across two hosts (linux-host-b ↔ linux-host-a over Tailscale on a Wi-Fi LAN, ping median 73 ms). Over 720 runs, no message arrived that was not sent, arrived twice, arrived altered, or arrived after the fault dropped it. Clean controls gave byte-identical answers on all four transports. Fault runs succeeded 150, 150, 150 and 149 of 150; the miss was a node that could not bind its port. A node SIGKILLed on the other host recovered correctly 5 of 5 times. With real models (hybrid, selected bundle), agents talking over Iroh loopback solved the same 88 of 88 paired episodes as agents in one process. On Harbor, teams with one `swarm node` process per agent matched the same teams in one process in 32 paired real-model trials over four tasks (10 of 32 each, 2 discordant pairs each way), with intact message logs | [docs/RESULTS.md § Agent-to-agent channel](docs/RESULTS.md#agent-to-agent-channel-2026-10-23), [§ Harbor with one node per agent](docs/RESULTS.md#harbor-with-one-node-per-agent-2026-10-23), [§ Runtime and transport](docs/RESULTS.md#runtime-and-transport-deterministic-test-backend), [§ Real-network](docs/RESULTS.md#real-network-infra) |
| **Real models made decisions**: reference CLM + RWKV through the adapter, driven by the runtime | **Yes. With the shipped liveness calibration the selected bundle solves every sealed runtime episode; on Harbor it passes solo but rarely the cooperative arm.** In seven one-shot seals (2026-10-20 to 10-22, one a 12-pair smoke; hybrid backend on linux-host-a, fresh scenarios, three repetitions) covering cooperative teams, w4/w8 and w16 coordinator trees, message loss and faults, and dynamic growth, the calibrated candidate arm solved every episode with no paired loss. With the default, Harbor's independent verifier passes the real-weight solo arm in 16 of 16 frozen-rule trials over two tasks (`off`: 0 of 16) and the multi-comm arm in 4 of 16 (fetch-retirement 0 of 8, report-publication 4 of 8). Over four tasks on 2026-10-23 (two of them new), solo passed 32 of 32 and the cooperative arm 10 of 32, whether the team ran in one process or with one node per agent: crash-recovery 8 of 8, report-publication 2 of 8, fetch-retirement and the new message-delivery 0 of 8, every failure the same stall just above the calibration's margin. Before the calibration and the later runtime repairs, the final runs on the DGX Sparks (2026-09-27) solved 0 of 80 episodes: tasks correct **reference** 10/40, **hybrid + rules** 10/40, **hybrid + learned** 9/40, and with the DAgger round-3 head 19/40 tasks but 0/20 episodes, mostly deferring to the timeout. | [docs/RESULTS.md § Headroom probe](docs/RESULTS.md#headroom-probe-growth-16-worker-trees-and-harbor-under-the-shipped-default-2026-10-22), [§ Harbor trials](docs/RESULTS.md#harbor-trials-solo-reliable-cooperative-rare-2026-10-22), [§ Production-default seal](docs/RESULTS.md#production-default-seal-2026-10-21), [§ Real models through the runtime](docs/RESULTS.md#real-models-through-the-runtime), [§ DAgger](docs/RESULTS.md#dagger-action-policy) |
| **Training improved cooperation**: Stage C hybrid projection, Stage D communication heads | **Action policy: yes, partly (simulator, DAgger). Communication: no evidence yet.** Stage C (synthetic, sim/5 test split, n = 564): the trained hybrid projection beats zero-shot reference CLM and the rules table per decision (linux-host-a: acc 0.691 / opt 0.729; DGX Spark rerun: 0.654 / 0.676; reference 0.48 / 0.52, rules 0.45 / 0.50). But in closed loop it fails: on 80 held-out sim episodes it succeeds in 0.131 of multi-agent and 0.050 of single-agent episodes, and picks the gold candidate at only 0.131 of the states it visits itself (0.649 on the rules policy's states). Three DAgger rounds (learner-visited states labelled by counterfactual branching, aggregated with Stage C) raise closed-loop success to 0.406 multi-agent and 0.49–0.57 single-agent, still far below the rules policy (0.988). Through the Rust runtime the gain transfers only at task level: the round-3 head gets 19/40 tasks vs 10/40 with the Stage D head (4 suite-v2 scenarios × 5 conditions), but 0/20 episodes succeed. Stage D (communication heads): RL improves over its own warm start (linux-host-a 0.319 vs 0.219; Spark 0.206 vs 0.138) but does not beat the deterministic comm rules (0.363 / 0.238); in Lowe-style interventions listeners react but team reward does not change. Real data (MiMo-V2.6-RL-oss prompts, metadata routing labels): on 2,227 held-out real routing decisions the hybrid trained on sim + real routes 0.962, against 0.41 for zero-shot CLM. The cost is on the sim split: acc 0.654 → 0.578. | [docs/RESULTS.md § Stage C](docs/RESULTS.md#stage-c-hybrid), [§ Stage D](docs/RESULTS.md#stage-d-cooperative), [§ DAgger](docs/RESULTS.md#dagger-action-policy), [§ Real data](docs/RESULTS.md#real-data-mimo-v26-rl-oss-task-routing), [docs/TRAINING.md](docs/TRAINING.md) |
| **Coordination learned from teacher labels**: P (from DAgger round 3) + a coordination action head on frontier-teacher labels of runtime views, djev fusion | **Per decision and in suite-v2: yes. Hierarchical tasks: no.** Held-out teacher views (test, n = 3,267): accuracy 0.115 (round 3) → 0.650, 0.007 → 0.612 where both teachers agree; defer on 94% → 1.3% of views. Simulator closed loop 0.406 → 0.469 (multi) / 0.488 → 0.688 (single-agent), Stage C unchanged. Through the Rust runtime (gb10-node-3, 2 adapters + djev concurrent): suite-v2 26/40 tasks, 3/20 episodes solved (isolated round-3 reference 19/40, 0/20); suite-hier-v1 w4/w8: 0/12 for every policy — the trained coordinator assigns / reassigns / asks status but still defers on 92% of its decisions. The fitted djev fusion adds nothing measurable and costs about 0.2 s per read | [docs/RESULTS.md § Coordination specialisation](docs/RESULTS.md#coordination-specialisation-teacher-labels-coordination-head-djev-fusion) |
| **Self-learning on a private code base** (noble: self-supervised next-chunk / recall decisions, joint LoRA + P + action head) | **Learns the task a little, loses the swarm policy.** Best round: accuracy 0.198 → 0.284 on 800 held-out noble decisions (lexical BM25 0.677), bits per byte 1.054 → 1.032. The shipped round-2 bundle was not the best round (the run kept the last; `best/` selection by validation exists since 1e8a04b) and regressed the swarm: closed loop 0.156 → 0.069 (multi), 0/40 runtime tasks vs 19/40 | [docs/RESULTS.md § Self-learning hybrid](docs/RESULTS.md#self-learning-hybrid-noble) |
| **Multi-generation sleep-consolidation weight RSI** (`regime = "sleep_consolidation"`, `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` routed LoRA skill-adapter bank `G0 → G1 → G2`, `teacher_calls = 0`, zero retrieved helpers at eval; production Harbor/Rust bundle `5c2461cf…` untouched) | **`WEIGHT_RSI_CONFIRMED` on blind single-use external `environment-lab` `python-algo-t2` lockbox (Sprint 65 / `v32`, 2026-12-09).** Executed end-to-end in one 16-node native Lattice DAG (`workflows/nemotron-routed-skill-rsi-v32.ncl`, `e6907324`, `2,328` prior EVALs excluded, `dev_secs = 6,647.1s`, `val_total_secs = 6,616.7s`, `0` parity drift). Swept all `5/5` Berger IUT contrasts on held-out `EVAL_TIER2_40` (`G2 = 25/40 [62.5%]` vs `G0_raw = 6/40`, `frozen_G0 = 6/40`, `G1 = 14/40`, `placebo_wrong_route = 4/40`, `placebo_shuffled = 16/40`; ALL `p <= 0.0176`) with `EVAL_TIER1_16`, `EVAL_OOD_16`, chat (`0` loss), and coding (`0` loss) retention passing, then confirmed **`WEIGHT_RSI_CONFIRMED`** on the blind single-use `environment-lab @ 45e8dd6` `python-algo-t2` lockbox (`32` blind tasks × `16` hidden tests, `second_replay_refused = true`): **`G2 = 19/32 (59.4%, 358/512 hidden tests)`** vs `G0_raw = 11/32` (`9W:1L, p = 0.0107`), **`frozen_G0 = 10/32` (`9W:0L, p = 0.00195`, zero losses)**, `placebo_wrong_route = 9/32` (`12W:2L, p = 0.0065`), `placebo_shuffled = 12/32` (`11W:4L`), `G1 = 18/32` (`5W:4L, +27` hidden tests). Follow-up 3rd-gen `G0 → G1 → G2 → G3` test (`Sprint 66 / v33-G3`, 2026-12-10, `2c1c4a0d`, reloading hash-verified `v32` parent) passed multi-tier retention across Tier-1 (`58.3%`), Tier-2 (`66.7%`), OOD, chat, and coding (`0` losses) and lifted `EVAL_TIER3_32` (`G0_raw 13/32 -> G2 15/32 -> G3 19/32 [p = 0.035 vs G0]`), but cleanly held (`HOLD`, `0` blind lockbox calls) when `placebo_shuffled` (`20/32`) and `placebo_wrong_route` (`19/32`) matched `G3`, catching a Tier-2 template un-specialization confound | [docs/RESULTS.md § Sprint 65](docs/RESULTS.md#sprint-65--nemotron-routedskill-rsi-v32-weight_rsi_confirmed-end-to-end-55-berger-iut-sweep-g2--2540-625--blind-single-use-environment-lab-python-algo-t2-lockbox-1932-594-9w0l-p--000195-vs-frozen_g0-2026-12-09), [Vault Note 110](docs/vault/110-nemotron-routed-skill-rsi-v32-weight-rsi-confirmed-blind-python-algo-t2-lockbox.adoc), [Vault Note 111](docs/vault/111-nemotron-routed-skill-rsi-v33-g3-stage-c-hold-causal-control-catch.adoc) |
| **Noble v3 compiled-kernel weight RSI + Real Code-Level Open-Ended Meta-RSI on Noble `b982d2fb` Mantle CA Store** (`regime = "sleep_consolidation"`, `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`, `teacher_calls = 0`, `0.0` existing-campaign `α` spent, Noble Mantle CA Store + 4 KiB Bao verification) | **`WEIGHT_RSI_CONFIRMED` on blind single-use external `environment-lab` `noble-nssa-t2-ood` lockbox (`v58`, `10/10` zero-loss sweep) + back-to-back `PROMOTE` (`v59`, Caveat 1 closed vs admitted `frozen_G0`) + `12/12 (100%)` Stage-A pass streak (`v60..v61`) + FIRST LIVE CODE-LEVEL `PROMOTE_META` (`M_0 → M_1`, `meta_epoch_011`, 2026-12-26).** `v58` (`aa8b9715`, `21`-node Lattice DAG, `228` prior manifests excluded) swept all `5/5` Berger IUT contrasts on `EVAL_TIER2_36` with zero losses (`G2 = 15/36` vs `G0/frozen_G0 2/36 [+13W:0L, p = 0.00012]`, `G1/pl_shuf 3/36 [+12W:0L]`, `pl_wrong 1/36 [+14W:0L]`, `EVAL_TIER1_16 +4W:0L`, `0L` OOD/coding/chat) and confirmed **`WEIGHT_RSI_CONFIRMED`** on the blind external `noble-nssa-t2-ood` lockbox (`G2 = 15/30` vs `G0/G1/frozen_G0/pl_shuf 7/30 [+8W:0L, p = 0.0039]`, `pl_wrong 5/30 [+10W:0L, p = 0.00098]`, `second_replay_refused = true`, `verdict_digest_sha256 = 194d7851…`). `v59` (`1711fa45`) replicated `PROMOTE` (`5/5` zero-loss `EVAL_TIER2_36` sweep including `G2 9/36` vs admitted `frozen_G0 4/36 [+5W:0L, p = 0.03125]`, record `DEV_GUARD_48 +15W:0L`). On the open-ended Full-RSI v2 track (`meta_epoch_002..011`, `192` cumulative novelty-accepted Noble + Python families, `2,851` verified Mantle `castore_roots`), **`meta_epoch_011` (`dcbf7cea`) achieved our FIRST LIVE `PROMOTE_META` (`meta_generation: 0 → 1`)**: Nemotron autonomously authored an algorithmic `plan_repair_schedule` hook (`870` AST nodes), beat human-written `M_0` **`+2W:0L`** (Lean-4 CA `rsi_paired_gate: admit = true`, BLAKE3 `ffde92a7…` + 4 KiB Bao root `6a1c3dfd…` verified), immediately unlocked record `GOLDILOCKS_OK` `14/24` DEV recovery (`5` fixes), and verified `0` anchor regressions (`anchor_gen1_tier1 8/8`, `anchor_gen2_tier2 4/4`) | [Vault Note 192](docs/vault/192-meta-epoch-011-first-live-promote-meta-m0-to-m1.adoc), [Vault Note 184](docs/vault/184-nemotron-noblev3-rsi-v59-back-to-back-promote-caveat1-closed.adoc), [Vault Note 181](docs/vault/181-nemotron-noblev3-rsi-v58-weight-rsi-confirmed-blind-noble-nssa-t2-ood-lockbox.adoc), [Vault Note 177](docs/vault/177-code-level-open-ended-meta-rsi-engine.adoc) |

**Bounded recursive-improvement campaign (2026-11-13): learning signal, no accepted child.** The frozen
curriculum run completed with **NO-GO**: adaptive training won 25/96 selection episodes versus 8/96 for
the parent and 4/96 for procedural training, but one seed regressed and retention noninferiority failed.
Succession stopped at generation one; neither an inherited-asset ablation nor recursive improvement
was demonstrated ([full outcome and cost accounting](docs/RESULTS.md#recursive-curriculum-attempt-02-completed-learning-signal-without-an-accepted-child-2026-11-13)).
The teacher-free Harbor actor learned valid commands, not better complete-task success. The exact
fused-controller pilot completed 192 real-runtime validation episodes and **retained the incumbent**:
small success differences did not meet the frozen uncertainty, coverage and cost guards
([deployment result](docs/RESULTS.md#exact-controller-three-arm-pilot-completed-retain-the-incumbent-issue-43-2026-11-13)).
The corrected continuation comparison completed: learner-continuation training beat rules-continuation
training by 12.5 percentage points, but its 2.5-point gain over the unchanged parent was uncertain.
The frozen gate rejected adoption and did not admit TEST
([complete comparison](docs/RESULTS.md#continuation-comparison-completed-learner-beats-rules-training-but-parent-gain-is-uncertain-issue-56-2026-11-14)).
A separately authorized [eight-cohort parent replication](docs/RESULTS.md#independent-parent-replication-completed-all-eight-multi-agent-pairs-regressed-2026-11-14)
found a 5.94-point multi-agent regression (95% interval −7.85 to −4.02 points); all eight children
scored below their parent. This does not erase the earlier learner-versus-rules result, but the
fixed recipe did not replicate an improvement over the unchanged parent.
**Current priority: Astra-authored weight-space programs, not more action-label imitation.**
The first bounded direct-edit screen improved fresh-VAL multi-agent whole-task success from
2/12 to 4/12, with solo unchanged at 2/12. Only the output affine weights changed; no gradient
updates or runtime teacher calls. This is a small-cohort signal, not an established baseline
or production promotion ([protocol, amendment and result](docs/RESULTS.md#astra-weight-program-screen-completed-positive-small-cohort-signal-2026-11-14)).
An [independent eight-cohort replication](docs/RESULTS.md#astra-frozen-checkpoint-replication-completed-smaller-gain-magnitude-target-missed-2026-11-14)
found a smaller positive effect: multi-agent 29/192 → 40/192 and solo 35/192 → 42/192,
with no paired losses. Seven cohorts improved, one was flat; the multi-agent gain's
cohort-level 95% interval is +2.03 to +9.42 points. The observed +5.73 points missed the
preregistered +8.33-point magnitude target, so the formal gate remains **not established**.
The frozen rule was not relaxed, and no checkpoint was promoted.
A [second weight-programming round](docs/RESULTS.md#second-astra-weight-round-completed-uncertain-gain-and-solo-regression-2026-11-14)
was rejected: against that experimental parent on new cohorts, multi-agent success rose
44/192 → 47/192, but its 95% interval includes zero; solo fell 54/192 → 52/192, with four
paired losses. That round retained its prior experimental checkpoint under its frozen
magnitude, consistency and retention requirements.
Round three subsequently passed that rule; `d9adc16f…` remains the accepted experimental
parent. Round four's smaller positive effect did not advance under its frozen magnitude floor.
**From round five, experimental advancement has no fixed gain-magnitude hurdle:** require
a strictly positive cohort-t95 lower bound, at least six of eight improving cohorts and
zero paired solo losses. TRAIN-only selection, fresh VAL, frozen budgets and no retries
remain mandatory. Historical verdicts and checkpoint selections are unchanged
([prospective policy](docs/RESULTS.md#prospective-incremental-advancement-policy-for-astra-weight-edits-2026-11-15)).
This is not production admission or an across-round false-positive guarantee.
The [fifth round](docs/RESULTS.md#fifth-astra-weight-edit-completed-multi-agent-gain-solo-retention-failure-2026-11-15)
passed the multi-agent improvement requirements but failed solo retention: five
parent-successful cases regressed despite a higher overall solo score. The measured
candidate is retained, not adopted; `d9adc16f…` remains the accepted experimental parent.
The [same-recipient feedback comparison](docs/RESULTS.md#astra-feedback-comparison-completed-2026-11-15)
then tested whether that accepted child's trajectories help Astra make a better next edit
than frozen-ancestor trajectories. On the same fresh scenarios, multi-agent success was
54/192 for the recipient, 71/192 for the child-feedback successor and 81/192 for the
frozen-feedback successor. Both edits lost previously successful solo cases (two and six).
Neither advances; the recursive-feedback benefit is not established. The accepted floor
is held, not raised, and the current bottleneck is retention rather than mean improvement.
The [complete-trajectory retention experiment](docs/RESULTS.md#complete-trajectory-retention-completed-train-protected-fresh-retention-failed-2026-11-15)
then protected all 174 decisions from successful fresh TRAIN trajectories. All three edits
retained those TRAIN successes, but the selected edit failed fresh validation: multi-agent
53/192 → 55/192, confidence interval including zero, only two of eight improving cohorts.
Solo remained 54/192 while losing one success and gaining another. It is rejected;
`d9adc16f…` remains the accepted experimental parent. Protecting sampled trajectories
does not guarantee retention on unseen tasks.
Through the matched-proposer comparison, the sole LLM proposer was `openai-codex/gpt-6-astra`,
with no Opus fallback or adjudication. Astra's subscription is exhausted until 21 November, so at
the user's instruction the next protected-fit study uses `anthropic/claude-opus-5-5` programs.
That [seven-block attempt](docs/RESULTS.md#fresh-protected-fit-attempt-failed-opus-refused-one-proposal-2026-11-16)
terminated when Opus refused the fifth proposal under a provider Terms of Service policy;
it produced no executor result.
The [six-block matched-proposer comparison](docs/RESULTS.md#matched-proposer-result-no-retained-astra-advantage-2026-11-15)
is complete: fresh multi-agent success was 385/1,152 for the parent, 401/1,152 for
Astra-selected edits and 397/1,152 for a deterministic rules-informed proposer.
Both prospective sign tests failed; Astra also lost one previously successful solo case.
The rules reference solved all 1,152 scenarios in both conditions. All twelve edits fail
the unchanged descriptive candidate gate. **A retained Astra advantage is not established**;
this is neither equivalence evidence nor sustained RSI. The accepted parent remains
`d9adc16f…`. All 9,216 validation records were audited, and the complete evidence has
independently digest-verified copies on two hosts.
The subsequent [TRAIN-only diagnosis](docs/RESULTS.md#train-diagnosis-completed-correction-loss-in-protected-weight-space-2026-11-15)
found that retention projection erased 37 of 41 Astra-requested pair flips surviving
the raw update. The [protected-space cached probe](docs/RESULTS.md#protected-space-cached-probe-mechanism-screen-passes-fresh-performance-unknown-2026-11-15)
realized 22 requested contrasts versus 16 for a norm-matched legacy direction and
4 for the original update. Its necessary mechanism screen passes, but unedited
TRAIN choices also change and no requested margin is attained.
**Constrained oracle distillation campaign (`editgate/compiler.py` through `comm_latent_apex.py`, Rounds 1–34; retiring Opus and Astra LLM proposers).**
All rounds run with `teacher_calls = 0` and `optimizer_updates = 0` — no LLM and no gradient step; targets come from a symbolic or simulator oracle (**rules-table scores from `rules.py` in Rounds 1–11; simulator counterfactual branching from `sim/plan_exec.py` with hand-set weights and `rules.py` fallback from Round 12 onward**). Per Audit E4 below, plain closed-form `float64` ridge distillation under the identical solo nullspace and norm budget matches the weight compiler (`+1` net across 192 episodes, `p = 0.50`), so the method is described as **constrained oracle distillation**, not self-improvement. All historical validation (`VAL`) numbers below are measured in the **Python simulator, rules-table messaging, 2–4-agent VAL teams** (`8 × 24 = 192` fresh scenarios per VAL run); the production Rust/Harbor runtime bundle (`runs/coord/r2/best/bundle`, `5c2461cf…`) is untouched throughout.

**Campaign summary (15 VAL runs across Rounds 1–26; Python simulator, rules-table messaging, 2–4-agent VAL teams):**
- **Chained promotions (4 promotions, sum `+44` net multi-agent gains: `47` gains, `3` losses):**
  - Round 6 (`d9adc16f…` → `child_1` `ae9fb91a…`): `+18` (`18/0`, `7/8` positive cohorts, `0` solo losses).
  - Round 8 (`child_1` → `child_2` `18581b7e…`): `+10` (`12/2`, `7/8` positive cohorts, `0` solo losses).
  - Round 9 (`child_2` → `child_3` `c035265d…`): `+10` (`11/1`, `7/8` positive cohorts, `0` solo losses).
  - Round 13 (`child_3` → `child_4` `f6ccd178…`): `+6` (`6/0`, `5/8` positive cohorts, `0` solo losses; **measured under legacy defer `RUST_PARITY_DEFER = False` on VAL while TRAIN ran with parity**) — passes Option A, **would fail the pre-Round-8 rule (`5/8 < 6/8` cohorts)**, **does not survive a 15-run Holm–Bonferroni correction** (one-sided exact sign test `p = 0.0156`), and per Audit E3 below is **specific to 2–4-agent teams** (disappears on 2–12-agent + `harbor_shape` VAL).
  - Across the 15 historical VAL runs, only Rounds 3, 4, 6, and 9 survive a 15-run Holm correction (see [the exact stratified re-analysis table in `docs/RESULTS.md`](docs/RESULTS.md#audit-re-analysis-exact-stratified-paired-tests-and-15-run-holm-correction-2026-11-21); **parity-bug erratum**: 6 of the 15 runs — R13, R16, R23–R26 — plus Audits E1–E4 and served R2/R4/R5 declared `rust_parity_defer: true` pre-`89d562c7` but silently executed VAL under legacy defer `RUST_PARITY_DEFER = False` while TRAIN ran with parity; see [Widened Erratum in `docs/RESULTS.md`](docs/RESULTS.md#widened-erratum-2026-11-22-pre-89d562c7-val--audit-rust_parity_defer-omission-across-all-14-affected-configs)).
  - **Phase-1 audit experiments complete (`0` teacher calls, `0` optimizer updates, `production_promotion = false`; all four within the `<= 3,600s` worker cap; all four executed pre-`89d562c7` and therefore measured under legacy defer `RUST_PARITY_DEFER = False` on VAL while R12+ TRAIN ran with parity):**
    - [Audit E2 (`d9adc16f…` root vs `child_4` `f6ccd178…`, 2–4-agent VAL)](docs/RESULTS.md#audit-experiment-e2-head-to-head-root-compounding-check-d9adc16f-vs-child_4-2026-11-21): **`status: "replicated"`** *(measured under legacy defer `RUST_PARITY_DEFER = False` on VAL while R12–R13 TRAIN ran with parity)* — multi `66/192 -> 104/192` (`39` gains / `1` loss, net **`+38`**, `8/8` positive cohorts, `t95 [+0.1533, +0.2426]`, stratified exact one-sided `p = 3.73e-11 <= 0.01`, CMH `p = 9.37e-10`), solo `59/192 -> 59/192` (`0/0`), `2,390.3s`; compounding from root to `child_4` is supported under legacy defer (optional E2b `child_3` vs `d9adc16f…` was frozen pre-`89d562c7` with `rust_parity_defer: true` and never executed).
    - [Audit E1 (`child_4` vs `child_4` A/A noise floor, 2–4-agent VAL)](docs/RESULTS.md#audit-experiment-e1-aa-noise-floor-control-child_4-vs-child_4-2026-11-21): **`status: "bound_confirmed"`** *(measured under legacy defer `RUST_PARITY_DEFER = False` on VAL while R12+ TRAIN ran with parity; does NOT cover `rust_parity_defer = true` or `harbor_shape`)* — multi `106/192 -> 106/192` (`0` discordant pairs `<= 2`, stratified exact `p = 1.0`, CMH `p = 1.0`, `t95 [0.0000, 0.0000]`), solo `58/192 -> 58/192` (`0` discordant pairs), `2,300.4s`; confirms the legacy-defer noise bound without gate re-derivation (superseded for the served line by standalone `python/configs/served_aa_control_child1.json`).
    - [Audit E4 (`ridge_candidate` `d2fc0978…` vs `child_4` `f6ccd178…`, 2–4-agent VAL)](docs/RESULTS.md#audit-experiment-e4-constrained-ridge-distillation-vs-weight-compiler-2026-11-21): **`status: "not_established"`** *(measured under legacy defer `RUST_PARITY_DEFER = False` on VAL while R13 TRAIN ran with parity)* — multi `86/192 -> 87/192` (`5` gains / `4` losses, net **`+1`**, `2/8` positive / `1/8` negative cohorts, `t95 [-0.0171, +0.0275]`, stratified exact one-sided `p = 0.5000`, two-sided `p = 1.0000`, CMH `p = 0.3694`), solo `60/192 -> 60/192` (`0/0`), `2,389.7s`; plain closed-form `float64` ridge distillation under the identical solo nullspace and norm budget matches the weight compiler, classifying the method as **constrained oracle distillation**, not self-improvement.
    - [Audit E3 (`child_3` `c035265d…` vs `child_4` `f6ccd178…`, TRAIN-matched 2–12-agent + `harbor_shape` VAL)](docs/RESULTS.md#audit-experiment-e3-train-sample-val-check-child_3-vs-child_4-on-2-12-agents-2026-11-21): **`status: "not_established"`** *(measured under legacy defer `RUST_PARITY_DEFER = False` on VAL while R13 TRAIN ran with parity)* — multi `87/192 -> 88/192` (`1` gain / `0` losses, net **`+1`**, `1/8` positive / `0/8` negative cohorts, `t95 [-0.0071, +0.0175]`, stratified exact one-sided `p = 0.5000`, two-sided `p = 1.0000`, CMH `p = 0.1587`; `0/0` across all `117` episodes with `5–12` agents and all `22` `harbor_shape` episodes), solo `49/192 -> 51/192` (`2/0`), `2,612.9s`; Round 13's gain disappears on the widened TRAIN distribution and is recorded as **specific to 2–4-agent teams**.
- **Unchained / rejected VAL candidates, reported separately by parent (not additive with the chained total):**
  - Against root `d9adc16f…` (Rounds 1–5): R1 `+5` (`6/1`), R2 `+3` (`3/0`), R3 `+26` (`28/2`), R4 `+34` (`34/0`), R5 `+9` (`10/1`).
  - Against `child_1` (`ae9fb91a…`): R7 `+5` (`6/1`).
  - Against `child_4` (`f6ccd178…`, Rounds 16, 23–26; all five measured under legacy defer `RUST_PARITY_DEFER = False` on VAL while TRAIN ran with parity): R16 `+4` (`4/0`, head), R23 `+4` (`25/21`, prefix), R24 `+1` (`4/3`, head), R25 `+1` (`1/0`, head), R26 `−12` (`17/29`, owner-authorized composite override).

**Rounds 1–11 (rules-table oracle `rules.py`; Python simulator, rules-table messaging, 2–4-agent VAL teams):**
On the [13-block cached mechanism probe and prospective Round 1](docs/RESULTS.md#oracle-distilled-subspace-weight-compiler-cached-mechanism-probe-and-prospective-round-1-2026-11-16),
`compile_program` lifted cached flips from 22/116 to 34/116 (Astra) and 29/144 to 43/144
(Heuristic) with zero higher-regret shifts, and rules-oracle `compile_candidates`
succeeded on 52/52 block-slots with zero anchor regressions. On 36 fresh TRAIN scenarios,
all four compiled slots had zero paired solo or multi losses, selecting `reach-solo-hard`
(`a5a50792…`, multi 8/36 → 11/36, solo 11/36 → 11/36). On 8 × 24 fresh validation
scenarios (Python simulator, rules-table messaging, 2–4-agent VAL teams; `0` teacher calls,
`0` optimizer updates), multi-agent success rose **60/192 → 65/192**
(6 gains, 1 loss; cohort-`t95` **[+0.012%, +5.196%] > 0**) and solo rose **55/192 → 56/192**
with **zero paired solo losses** across all 228 TRAIN + VAL scenarios, but only four of eight
cohorts were strictly positive (four flat, zero negative), below the frozen 6/8 cohort-consistency
clause (`not_established`; `d9adc16f…` retained).
In [prospective Round 2 (`editgate/flip_pack.py`)](docs/RESULTS.md#active-set-flip-packing-weight-compiler-prospective-round-2-and-subspace-diagnosis-2026-11-16),
active-set flip packing eliminated sub-zero target dilution on 48 fresh TRAIN scenarios (`0` paired
losses across all four slots; selected `cc341025…`, multi 22/48 → 24/48, solo 16/48 → 17/48) and
reached **60/192 → 63/192** multi-agent success (Python simulator, rules-table messaging, 2–4-agent
VAL teams) with **zero paired multi losses** (`3` positive, `5` flat, `0` negative cohorts; `t95`
`[-0.241%, +3.366%]`) and **48/192 → 47/192** solo (`1` loss; `not_established`, `d9adc16f…`
retained). Subspace diagnosis traced the `+3..+5` multi gain ceiling to
anchoring stalled `defer` steps inside `multi_success` episodes (`~99%` overlap with `multi_failure`),
dropping helper terminal `complete` in Slot 2, and `4096 → 1536` trunk truncation before `head.out`
(`161` exposed pools / `6,414` identities).
In [prospective Round 3 (`editgate/liberated_pack.py`)](docs/RESULTS.md#liberated-solo-nullspace-and-4096-d-input-nullspace-compiler-prospective-round-3-2026-11-16),
freeing stalled `multi_success` steps from hard anchors and compiling `4096`-d `head.inp` inside
`Null([X_solo_anchors; 1])` lifted fresh TRAIN multi-agent success **17/48 → 31/48** (`+14/0`; solo
13/48 → 14/48, `0` losses across all four slots; selected `3e2995eb…`) and passed the primary
multi-agent gate on 8 × 24 fresh validation cohorts (Python simulator, rules-table messaging,
2–4-agent VAL teams; `0` teacher calls, `0` optimizer updates):
multi-agent rose **71/192 → 97/192** (**+26 net gains**: 28 gains, 2 losses; **+13.54 pp**; **7/8**
positive cohorts, `0` negative; `t95` **[+7.73%, +19.36%] > 0**, lifting all five categories), while
solo moved **53/192 → 54/192** (`2` gains, **`1` paired solo loss** in Cohort 0 `delayed_fact`),
keeping overall status `not_established` (`d9adc16f…` retained; `170` exposed pools / `6,654`
identities).
In [prospective Round 4 (`editgate/fortress_inp.py`)](docs/RESULTS.md#all-solo-4096-d-input-nullspace-compiler-prospective-round-4-and-selection-cv-diagnosis-2026-11-16),
compiling pure `4096`-d `head.inp` (`head.out` frozen) inside `Null([X_solo_all; 1])` (`651` solo
states → `3,446 / 4,097` free dims) with Woodbury solo-channel whitening yielded `0` closed-loop
solo step perturbations across all four slots on 56 fresh TRAIN scenarios (selected `32e0e645…`,
multi 17/56 → 28/56, `+11/0`) and produced the largest single-round unchained multi-agent VAL delta
in this campaign (Python simulator, rules-table messaging, 2–4-agent VAL teams; `0` teacher calls,
`0` optimizer updates): multi-agent rose **49/192 → 83/192**
(**+34 gains, 0 paired multi losses**; **+17.71 pp**; **all 8/8 cohorts strictly positive**; `t95`
**[+13.24%, +22.17%] > 0**, lifting every category with `0` losses). Solo finished
**53/192 → 53/192** (`7/8` cohorts zero-loss; `1` gain, `1` loss in Cohort 4 `delayed_fact` at
`0.016` norm because `Null([X_solo_all; 1])` made in-sample `select` blind to out-of-sample solo
variance), keeping overall status `not_established` (`d9adc16f…` retained; `179` exposed pools /
`6,902` identities).
In [prospective Round 5 (`editgate/vault_inp.py`)](docs/RESULTS.md#cumulative-solo-bank-and-cv-gated-4096-d-compiler-prospective-round-5-2026-11-16),
pooling `1,992` `TRAIN` solo states (`R3 + R4 + R5`) into `Null([X_solo_bank; 1])` and gating
`select` on 8-fold held-out scenario solo CV (`0/760` unseen solo flips on selected `604b939b…`,
TRAIN multi 14/56 → 24/56, `+10/0`) achieved zero paired solo losses on 8 × 24 fresh validation
cohorts (Python simulator, rules-table messaging, 2–4-agent VAL teams; **56/192 → 58/192** solo,
`+2/0`, `passes_observed_rule`; `0/248` across TRAIN + VAL) and
positive multi-agent Student-`t95` (**67/192 → 76/192**, `+9` net gains, `[+1.23%, +8.14%] > 0`),
but finished 1 cohort short on cohort density (`5/8 < 6/8`, 3 flat; `not_established`,
`d9adc16f…` retained; `188` exposed pools / `7,150` identities).
In [prospective Round 6 (`editgate/apex_inp.py`)](docs/RESULTS.md#two-tier-split-svd-solo-bank-and-two-phase-chain-compiler-prospective-round-6-generation-1-replicated-2026-11-16),
combining a two-tier split-SVD solo nullspace (`2,703` total solo bank states → `2,860 / 4,097` free
dims), two-phase multi-step chain packing, and 8-fold scenario solo CV (`0/711` unseen CV solo flips
at every slot; selected `ae9fb91a…` at `1.598%` `head.inp` norm, TRAIN multi 15/56 → 25/56, `+10/0`)
**passed all three prospective advancement clauses (`status: "replicated"`, Python simulator,
rules-table messaging, 2–4-agent VAL teams; `0` teacher calls, `0` optimizer updates)**:
multi-agent success rose **62/192 → 80/192** (**+18 gains, 0 paired multi losses**; **+9.38 pp**;
**7/8** strictly positive cohorts, `0` negative; `t95` **[+5.32%, +13.43%] > 0**) and solo finished
**47/192 → 47/192** (**0 paired solo losses**, 192/192 exact ties), promoting
**`ae9fb91ae2255b31f0cb174377a1731ad451f8498f569cd0c19b5c691b62a1fc` (`runs/weight-compiler/20261116-06/candidate-3`)**
as the new accepted experimental parent (`child_1`, Generation 1; chained total `+18`; `197` exposed
pools / `7,398` identities).
In [prospective Round 7 (Generation 2 Attempt 1 on the 3-Spark sharded fleet)](docs/RESULTS.md#generation-2-single-layer-saturation-probe-on-3-spark-sharded-fleet-prospective-round-7-2026-11-16),
re-editing `head.inp` alone on `child_1` (`3,295` total solo bank states → `2,934 / 4,097` free dims;
selected `4e286a25…` at `1.099%` norm with `0/592` unseen CV solo flips, TRAIN multi 22/56 → 27/56,
`+5/0`) executed across all three DGX Sparks (`gb10-node-2`, `gb10-node-1`, `gb10-node-3`) in 14.1
minutes wall-clock (`2.71x` parallel speedup): `child_1` scored **78/192 (40.6%)** and `4e286a25…`
scored **83/192** (Python simulator, rules-table messaging, 2–4-agent VAL teams; `+6/-1 = +5` net,
`4/8` positive cohorts, `t95` `[-1.09%, +6.30%]`) with a third consecutive zero-solo-loss validation
(**57/192 → 57/192**, `0/576` paired solo losses across Rounds 5–7). Because adding a second linear
perturbation to `head.inp` stays inside the same pre-GELU linear operator (`23` active targets / `50`
flips), formal status is `not_established` (`ae9fb91a…` retained; `206` exposed pools / `7,646`
identities), motivating compositional Layer-1 `head.hidden.0` post-GELU compilation next.
**From Round 8 onward ([prospective Compounding RSI Gate & 5-round meta-review policy](docs/RESULTS.md#prospective-governance-amendment-round-8-compounding-rsi-gate-and-five-round-meta-review-cadence-2026-11-16), [AGENTS.md](AGENTS.md)):**
Option A lowered the cohort-density clause from `6/8` to `4/8` positive cohorts (at most `1/8`
negative), kept `ci95_t[0] > 0`, and allowed at most `1/192` paired solo loss with `solo_child >=
solo_parent` (committed after Round 7's near-misses; Rounds 1–7 verdicts unaltered), with a mandatory
5-round meta-review pause (`Round 10, 15, 20, …`). Going forward, [AGENTS.md](AGENTS.md) §2–§3
supersedes Option A with campaign-level $\alpha$/FDR budgeting, exact stratified paired testing as
primary statistic, matched TRAIN/VAL sampling, post-promotion root comparisons, and scheduled A/A and
sealed Rust-runtime checks.
In [prospective Round 8 (`editgate/hidden_apex.py`, Generation 2 replicated)](docs/RESULTS.md#compositional-two-layer-post-gelu-compiler-and-generation-2-advancement-prospective-round-8-2026-11-17),
unlocking compositional two-layer `head.inp + head.hidden.0` post-GELU compilation and unifying the
3-Spark `.venv`/Triton fleet environment (`4,808` total solo bank states → `948 / 1,537` free Layer-1
dims; `0/699` 8-fold CV solo flips and `0` cross-host solo step changes across all 4 slots; selected
`18581b7e…` at `2.570%` combined norm, TRAIN multi 25/56 → 31/56, `+6/0`) **passed both Option A and
the pre-Round-8 gate on `8 × 24` fresh validation cohorts (`status: "replicated"`, Python simulator,
rules-table messaging, 2–4-agent VAL teams; `10.9 min` wall-clock)**: multi-agent success rose
**71/192 → 81/192** (**+12 gains, 2 losses = +10 net gains**, `+5.21 pp`, **7/8** strictly positive
cohorts, `0` negative, `t95` **[+2.74%, +7.67%] > 0**; narrowly misses 15-run Holm at sign-test
`p = 0.0065`) and solo finished **51/192 → 51/192** (**0 paired solo losses**, 192/192 exact ties —
`0/768` solo losses across Rounds 5–8), promoting
**`18581b7ee87fb9d03c31aba2de34a09ce5284d641b4a12184e5110445974921a` (`runs/weight-compiler/20261117-08/candidate-3`)**
as the new accepted experimental parent (`child_2`, Generation 2; chained total `+28`; `216` exposed
pools / `7,950` identities).
In [prospective Round 9 (`editgate/hidden_apex.py`, Generation 3 replicated)](docs/RESULTS.md#generation-3-compounding-two-layer-advancement-prospective-round-9-2026-11-18),
chaining onto `child_2` (`5,456` total solo bank states → `888 / 1,537` free Layer-1 dims; `0/648` 8-fold CV
solo flips and `0` closed-loop solo step changes across all 4 slots across all 3 Sparks; selected
`Slot 3` `c035265d…` with `0` refused CV folds at `2.568%` combined norm, TRAIN multi `23/56 → 32/56`,
`+10/-1 = +9`) **passed both Option A and the pre-Round-8 gate on `8 × 24` fresh validation cohorts
(`status: "replicated"`, Python simulator, rules-table messaging, 2–4-agent VAL teams; `11.2 min`
wall-clock)**: multi-agent success rose **84/192 → 94/192**
(**`43.75% → 48.96%`**, **+11 gains, 1 loss = +10 net gains**, `+5.21 pp`, **7/8** strictly positive
cohorts, `1` flat, `0` negative, `t95` **[+2.12%, +8.30%] > 0**; survives 15-run Holm narrowly at
sign-test `p = 0.0032`) and solo finished **60/192 → 60/192**
(**0 paired solo losses**, `192/192` exact ties — `0/960` solo losses across Rounds 5–9), promoting
**`c035265d3f732a6c32310a47a4b8cd0c300ac3ef9bd4db086df5d3746ef220be` (`runs/weight-compiler/20261117-09/candidate-3`)**
as the new accepted experimental parent (`child_3`, Generation 3; chained total `+38`; `225` exposed
pools / `8,198` identities).
In [prospective Round 10 (Generation 4 Attempt 1, `Projection.head` saturation on `TRAIN`)](docs/RESULTS.md#two-layer-head-saturation-and-preregistered-no-eligible-closeout-prospective-round-10-2026-11-18),
chaining `hidden_apex` onto `child_3` (`6,107` total solo bank states -> `826` Tier-1 locked, `880 / 1,537`
free Layer-1 dims; `child_3` at `30/56` [`53.57%`] `TRAIN` multi, `17/56` solo) saw
`Slots 0–1` (`hidden_only`) refuse and `Slots 2–3` (`coupled_inp_hidden`) drop to `13` active targets / `10`
episodes (`stage_b_added_episodes = 0`); both measured `30/56 -> 37/56` (`+7/0`) multi with
`17/56 -> 17/56` solo (`0` changed steps) but failed the strict zero-refusal 8-fold CV gate
(`refused_folds = 6` and `3`), triggering `status: "no_eligible_candidate"` (`0` `VAL` pools, `child_3`
retained; `226` exposed pools / `8,254` identities) and the Round 10 meta-review pause.
In [prospective Round 11 (Generation 4 Track B Attempt 2, `budget_exceeded` closeout on `TRAIN`)](docs/RESULTS.md#generation-4-track-b-attempt-2-and-budget-exceeded-closeout-prospective-round-11-2026-11-18),
3-layer `comm_latent_apex` (`runs/weight-compiler/20261118-11`, `80` `TRAIN` scenarios with widened
`harbor_shape` + `2–12`-agent mix while VAL kept the original 5-category `2–4`-agent mix) compiled
3 slots (`Slot 0` full-head `39/80 -> 40/80`, `Slot 1` `CommHeads` `39/80 -> 16/80`, `Slot 2`
`latent_k=1` `39/80 -> 29/80`), exceeding the `1,800s` cap (`1,939.315s`; `status: "budget_exceeded"`,
`0` `VAL` pools, `child_3` retained; `230` exposed pools / `8,414` identities).

**Rounds 12–26 (counterfactual simulator oracle `sim/plan_exec.py` with `rules.py` fallback; Python simulator, rules-table messaging, 2–4-agent VAL teams):**
[Round 12](docs/RESULTS.md#generation-4-track-b-attempt-3-and-budget-exceeded-closeout-prospective-round-12-2026-11-19)
switched target provenance to simulator counterfactual branching (`sim/plan_exec.py`, hand-set weights,
fallback to `rules.py`), compiled `Slot 0` to `40/64 -> 42/64` TRAIN multi (`+2/-0`), and closed
`budget_exceeded` (`1,878.877s > 1,800s`, `0` VAL, `child_3` retained).
In [prospective Round 13 (`child_4` promoted under Option A)](docs/RESULTS.md#generation-4-track-b-validated-advance-prospective-round-13-2026-11-19),
`Slot 0` (`f6ccd178b30b7cf5f117b2ebb6e5077de540f7ca028acfd60db3547293a6f220`, selected on TRAIN
`42/64 -> 43/64`, `+1/-0`) scored **79/192 → 85/192** multi (`+6` gains, `0` losses, `5/8` positive
cohorts, `0` negative, `t95 [+0.006618, +0.055882]`) and **48/192 → 48/192** solo (`192/192` ties) on
fresh VAL (Python simulator, rules-table messaging, 2–4-agent VAL teams; chained promotion total
**`+44`** across Rounds 6, 8, 9, and 13). **Audit caveat on Round 13 (`child_4`):** it passes Option A,
**would fail the pre-Round-8 rule (`5/8 < 6/8` cohorts)**, and **does not survive a 15-run Holm
correction (`p = 0.0156`)**.
Nothing advanced in Rounds 14–26 (`child_4` retained throughout): [Round 14](docs/RESULTS.md#round-14-invalid-attempt-cold-per-host-action-cache-2026-11-19)
was staging-invalid (`CacheMiss`), [Round 15](docs/RESULTS.md#round-15-budget-exceeded-closeout-three-variant-train-sweep-over-child_4-2026-11-19)
closed `budget_exceeded` (`1,841.223s`), [Round 16](docs/RESULTS.md#round-16-full-head-only-replication-train-gain-fresh-val-refusal-2026-11-19)
(`apex3-full-head` only, TRAIN `+4/-0`) failed fresh VAL (`106/192 -> 110/192`, **net `+4`, `3/8`
positive cohorts**, `t95 [-0.005500, +0.047170]`, `1` paired solo loss), and
[Rounds 17–22](docs/RESULTS.md#round-17-train-only-round-no-eligible-candidate-192-val-scenarios-preserved-2026-11-19)
all closed `no_eligible_candidate` on TRAIN (R17–R18 full-head CV refusals; R19–R22 forward-ingested
state-prefix surface). Three further VAL runs against `child_4` (Python simulator, rules-table
messaging, 2–4-agent VAL teams) all failed: [Round 23](docs/RESULTS.md#round-23-128-episode-power-probe-strong-train-signal-fresh-val-refusal-2026-11-20)
(coordination prefix: multi `87/192 -> 91/192`, `+25/-21 = +4`, `3/8` negative cohorts, `5` solo losses),
[Round 24](docs/RESULTS.md#round-24-headprefix-composition-the-composite-outgains-the-head-but-is-blocked-by-one-solo-loss-2026-11-20)
(head: `80/192 -> 81/192`, `+4/-3 = +1`, `2/8` positive),
[Round 25](docs/RESULTS.md#round-25-aligned-solo-screen-composite-now-blocked-by-the-trajectory-clause-head-fails-val-a-third-time-2026-11-20)
(head: `96/192 -> 97/192`, `+1/-0 = +1`, `1/8` positive), and
[Round 26](docs/RESULTS.md#round-26-composition-under-an-owner-authorized-exception-fresh-val-is-clearly-negative-2026-11-20)
(owner-authorized composite override: multi `98/192 -> 86/192`, `+17/-29 = -12`, `5/8` negative cohorts,
`13` solo losses). The Rounds 21–25 meta-review formally **closed the head re-screening, state-prefix,
and head+prefix composition lines**.

**Runtime promotion audit, stop-rule status, and served-parent Rounds 27–34 (through `38b14eca`; Rounds 32–34 invalidated by issue #150):**
The [runtime promotion audit (Parts 1 & 2)](docs/RESULTS.md#runtime-promotion-audit-child_4-is-not-bundle-compatible-with-the-production-runtime-2026-11-21)
established that `child_4` (`f6ccd178…`, CLM-base v3 head) is not bundle-compatible with the deployed
production bundle (`runs/coord/r2/best/bundle`, `5c2461cf…`, self-learned action head `bd792f45…`,
coordination head `coord_coord.safetensors` `7c6297f5…`, v2 text templates equivalent to v3, and inert
zero-`B` LoRA by design from `train/coord/cli.py:213`, issue #149, now detected at load time as
`lora_inert`), whereas the served policy projection (`runs/coord/r2/best/bundle/policy`, `2e3ca8ce…`, a
distinct network from `action_head.safetensors`) can be loaded directly as a compiler parent so any future
VAL advance can be packaged as a non-mutating candidate bundle replacing **only `policy/`** via
`candidate_bundle.py` for the sealed Rust-runtime gate (`ratchet.json`).
Under the Rounds 26–30 meta-review stop rule, the `d9adc16f…` experimental line hit **Round 30 with no
advance after Round 13 (`closed_negative`; all four core Phase-1 audit experiments complete: E2 `replicated`,
E1 `bound_confirmed`, E4 `not_established` [plain ridge distillation matches], E3 `not_established` [R13 gain
specific to 2–4-agent teams]; optional E2b remains available)**; continuing under
the served parent (`2e3ca8ce…`) requires a fresh preregistration with its own campaign error budget
([stop-rule audit note](docs/RESULTS.md#audit-re-analysis-exact-stratified-paired-tests-and-15-run-holm-correction-2026-11-21)).
[Rounds 27–31](docs/RESULTS.md#round-27-invalid-attempt-served-parent-rejected-by-the-compilers-revision-check-2026-11-21)
were invalid on served-parent loader, revision-guard, and action-cache namespace plumbing, and
[Rounds 32–34](docs/RESULTS.md#served-parent-erratum-rounds-32-34-invalidation-issue-150-and-inert-lora-root-cause-issue-149-2026-11-21)
([R33](docs/RESULTS.md#round-33-first-complete-served-space-round-a-small-clean-edit-cv-refused-2026-11-21),
[R34](docs/RESULTS.md#round-34-larger-served-space-edit-7-0-multi-still-cv-refused-campaign-paused-2026-11-21);
both CV-refused with `ho_solo_succ_flips = 1, refused_folds = 1, 0 VAL`) are **invalidated under issue #150**:
`_ServedSpace` delegated `encode_actions` to the released CLM head (`b2b4a8c9…`) instead of
`action_head.safetensors` (`bd792f45…`), mislabeling cached action vectors, and R33–R34 also inherited
24–25 cross-lineage solo banks from `d9adc16f..child_4` (`43%` choice match), saturating
`max_hard_rank = 360`. Both defects are fixed for the fresh Phase-2 served-parent campaign.
In [Served-parent campaign Round 1 (`weight_compiler_served_r1.json`, `served-parent-20261121`)](docs/RESULTS.md#served-parent-campaign-round-1-real-served-action-head-train-gain-cv-refused-2026-11-21)
(linear alpha-spending `alpha = 0.05` across `10` rounds -> `alpha_k = 0.005`, pre-run freeze `ce1c5421`,
Python simulator, rules-table messaging, unified 2–4-agent teams including `harbor_shape`; counterfactual
oracle `sim/plan_exec.py` with `rules.py` fallback; `0` teacher calls, `0` optimizer updates), running with
the verified served action head (`served_head_verified: true`, `action_head_sha256 = bd792f45…`) and an
empty `prior_solo_banks = []` (`tier1_hard_rank = 240`, unsaturated) lifted the served parent's TRAIN baseline
to `67/96` multi and `63/96` solo and compiled `candidate-0` (`5701da0b…`, `relative_norm = 0.0299`) to
**`67/96 -> 77/96` multi (`+10/-0`)** and **`63/96 -> 63/96` solo (`0/0`, `0` protected trajectory changes)**
in `1,024.6s` on `gb10-node-2`, but was **refused by 8-fold held-out solo CV** (`ho_solo_succ_flips = 5`,
`refused_folds = 3/8`; `status: "no_eligible_candidate"`, **`0` VAL runs spent, `0` campaign alpha spent**,
`runs/weight-compiler-served/20261121-served-r1` registered on `linux-host-b` + `gb10-node-3`).
In [Served-parent campaign Round 2 (`weight_compiler_served_r2.json` / `weight_compiler_served_r2_val.json`, `served-parent-20261121`)](docs/RESULTS.md#served-parent-campaign-round-2-train-cv-cleared-val-not-established-2026-11-21)
(pre-run freeze `3fd6e18c`, pre-VAL freeze `c9b3f866`, unified 2–4-agent + `harbor_shape` TRAIN/VAL sample
parity, `served_head_verified: true`, `action_head_sha256 = bd792f45…`, `0` `CacheMiss`; `0` teacher calls,
`0` optimizer updates), seeding `prior_solo_banks` with Round 1's verified served-space bank (`681/681` match)
across a 3-slot norm ladder (`rel_norm = 0.0084 / 0.0138 / 0.0212`) cleared 8-fold solo CV on all 3 slots
(`0` CV solo-success flips, `0/8` refused folds, `0/0` solo, `0` protected trajectory changes; `1,624.8s`
across 3 Sparks) and selected `candidate-1` (`fce8f61f…`, **`62/96 -> 68/96` TRAIN multi `+6/-0`**), but
**VAL (`8x24 = 192` fresh episodes, `2,348.2s`; measured under legacy defer `RUST_PARITY_DEFER = False` on VAL while TRAIN ran with parity — see widened erratum) was `not_established`**: **`95/192 -> 95/192` multi
(`0/0` ties, `stratified_exact_p = 1.0` vs `alpha_1 = 0.005`)** and **`106/192 -> 104/192` solo (`0/2`,
`regressed`)** (`served_parent_campaign_ledger.json`: `1/10` VAL rounds spent, `no_advance_streak = 1/5`;
CandidateBundle not built; TRAIN + VAL registered on `linux-host-b` + `gb10-node-3`).
In [Served-parent campaign Round 3 (`weight_compiler_served_r3.json`, `served-parent-20261121`)](docs/RESULTS.md#served-parent-campaign-round-3-role-routed-residualhead-train-signal-and-budget-exceeded-closeout-2026-11-21)
(pre-run freeze `091732a8`, role-routed `ResidualHead(z0)` `rank = 8`, `routes = [multi_root, helper]`,
`solo_drift_max_f64 = 0.0`, pooled R1+R2+R3 served-space multi captures `4,739` / `778` positive-regret CF targets,
`served_head_verified: true`, `action_head_sha256 = bd792f45…`, `0` `CacheMiss`; `0` teacher calls, `0` optimizer updates),
3-slot anchored `w_ok` compilation (`{30, 10, 3}`) produced strong TRAIN multi gains (`Slot 0` `w_ok=30` `53529745…`
on `gb10-node-2`: **`62/96 -> 66/96` `+4/-0` multi**, **`51/96 -> 51/96` solo `0/0` with `0/96` solo step changes**;
`Slot 1` `w_ok=10` `37289ee2…`: **`62 -> 68/96` `+8/-2` multi**; `Slot 2` `w_ok=3` `f0b6d21b…`: **`62 -> 83/96`
`+22/-1` multi across all 6 categories**), but omitting `cache/triton` and `cache/inductor` when syncing to
`gb10-node-1`/`gb10-node-3` triggered `~188s`/host cold Triton autotuning (total **`1,981.3s > 1,800.0s` dev cap**)
and cross-host bf16 solo trajectory flips on Slots 1–2. Round 3 closed transparently via `merge --closeout-exceeded` as
**`status: "budget_exceeded"`** (`selected: null`, **`0` VAL pools materialized, `0` campaign alpha spent**,
`served_parent_campaign_ledger.json` unchanged at `1/10` VAL rounds / `no_advance_streak = 1/5`; CandidateBundle not built;
TRAIN `runs/weight-compiler-served/20261121-served-r3` registered on `linux-host-b` + `gb10-node-3`).
In [Served-parent campaign Round 4 (`weight_compiler_served_r4.json`, `served-parent-20261121`)](docs/RESULTS.md#served-parent-campaign-round-4-role-routed-residualhead-clean-train-selection-and-positive-val-transfer-below-alpha-budget-2026-11-22)
(pre-run freeze `8a139c93`, pre-VAL freeze `2d852a6a`, role-routed `ResidualHead(z0)` `rank = 8`,
`routes = [multi_root, helper]`, `solo_drift_max_f64 = 0.0`, pooled R1–R4 served-space multi captures `6,367` / `2,103` CF /
`1,014` positive-regret targets, `served_head_verified: true`, `action_head_sha256 = bd792f45…`, `0` `CacheMiss`;
`0` teacher calls, `0` optimizer updates), syncing the full `cache/` (`actions.sqlite`, `triton/`, `inductor/`) across all
3 Sparks brought TRAIN within budget (**`1,657.1s <= 1,800.0s`**) and eliminated cross-host solo drift (**exact `0/96` solo
step changes across all 3 slots/Sparks**). All 3 `w_ok` ladder slots passed TRAIN (`Slot 0` `+3/-0`, `Slot 1` `+14/-1`,
`Slot 2` selected: **`71/96 -> 87/96` `+16/-0` multi**, **`62/96 -> 62/96` `0/0` solo**, `residual_sha256 = 8a49d3a9…`).
On fresh **VAL (`8x24 = 192` episodes, `1,994.9s <= 3,600s`, Python simulator, rules-table messaging, unified 2–4-agent
teams including `harbor_shape`; measured under legacy defer `RUST_PARITY_DEFER = False` on VAL while TRAIN ran with parity)**, `Slot 2` transferred positively (**`79/192 -> 93/192` multi `+25/-11 = +14` net, `+7.29 pp`,
`7/8` positive / `0/8` negative cohorts, `t95 = [+3.23 pp, +11.35 pp]`**) with **exact `0/0` solo retention (`82/192 -> 82/192`,
`192/192` ties, `passes_observed_rule`)**, but **`stratified_exact_p = 0.014408` (`cmh_p = 0.009815`) exceeded the strict
linear alpha-spending threshold `alpha_2 = 0.005`**, leaving Round 4 **`not_established`**
(`served_parent_campaign_ledger.json`: `2/10` VAL rounds spent, `remaining_alpha = 0.040`, `no_advance_streak = 2/5`;
CandidateBundle not built; TRAIN + VAL registered on `linux-host-b` + `gb10-node-3`).
In [Served-parent campaign Round 5 (`weight_compiler_served_r5.json`, `served-parent-20261121`)](docs/RESULTS.md#served-parent-campaign-round-5-b5-multi_root-only-residualhead-clean-train-selection-and-tighter-loss-val-transfer-below-alpha-budget-2026-11-22)
(pre-run freeze `278fd89b`, pre-VAL freeze `9bce8657`, B5 IRLS/episode-normalized `ResidualHead(z0)` `rank = 8`,
`routes = [multi_root]`, `target_type = v_minus_vc`, `ep_norm = sqrt_inv`, `reweight_passes = 3`, `ridge_lambda = 0.15`,
`solo_drift_max_f64 = 0.0`, pooled R1–R5 served-space multi captures `7,951` / `2,667` CF / `5,179` `multi_root` /
`1,235` positive-regret targets, `served_head_verified: true`, `action_head_sha256 = bd792f45…`, `0` `CacheMiss`;
`0` teacher calls, `0` optimizer updates), all 3 `w_ok` ladder slots (`{1.0, 0.75, 0.5}`) cleared TRAIN within budget
(**`1,386.94s <= 1,800.0s`**) with **exact `0/96` solo step changes across all 3 slots/Sparks** (`Slot 0` `+5/-1`,
`Slot 1` selected: **`65/96 -> 71/96` `+7/-1 = +6` multi**, **`56/96 -> 56/96` `0/0` solo**, `residual_sha256 = 386f39be…`;
`Slot 2` `+7/-1`). On fresh **VAL (`8x24 = 192` episodes, `1,915.10s <= 3,600s`, Python simulator, rules-table messaging,
unified 2–4-agent teams including `harbor_shape`; measured under legacy defer `RUST_PARITY_DEFER = False` on VAL while TRAIN ran with parity)**, `Slot 1` transferred positively with sharply fewer multi losses
(**`76/192 -> 80/192` multi `+7/-3 = +4` net, `+2.08 pp`, `3/8` positive / `1/8` negative / `4/8` tied cohorts,
`t95 = [-4.63 pp, +8.80 pp]`**) and **exact `0/0` solo retention (`95/192 -> 95/192`, `192/192` ties,
`passes_observed_rule`)**, but its conservative `10` discordant pairs yielded **`stratified_exact_p = 0.171875`
(`cmh_p = 0.102952`) > `alpha_3 = 0.005`**, leaving Round 5 **`not_established`** (`served_parent_campaign_ledger.json`:
`3/10` VAL rounds spent, `remaining_alpha = 0.035`, `no_advance_streak = 3/5`; CandidateBundle not built; TRAIN + VAL
registered on `linux-host-b` + `gb10-node-3`).
In [Served-parent campaign Round 6 (`weight_compiler_served_r6.json`, `served-parent-20261121`)](docs/RESULTS.md#served-parent-campaign-round-6-orth_dw_k1-multi_root-only-residualhead-advances-on-val-34-net-total--12-net-ex-harbor_shape-p--155e-7-88-cohorts-00-solo-and-derives-non-mutating-candidatebundle-2026-11-22)
(constrained oracle distillation — pre-run freeze `89d562c7` with the `spark_fleet_replication.py` `rust_parity_defer = true` fix and canonical
`orth_dw_k = 1`, pre-VAL freeze `4ba767a2`, following a TRAIN-only 6-candidate live bake-off on R1–R3 → R4+R5 where simple `orth_dw_k = 1` ridge `C6` [`+39`] and IRLS `C2` [`+36`] beat all three DMR variants [`+26..+33`]; deterministic gradient-free closed-form `ResidualHead(z0)` `rank = 8`,
`routes = [multi_root]`, `ep_norm = none`, `orth_dw_k = 1`, `solo_drift_max_f64 = 0.0`, pooled R1–R6 served-space multi
captures `9,514` / `3,203` CF / `6,200` `multi_root` / `1,493` positive-regret targets / `1,648` `defer <-> wait` pairs
with `dw_sv_ratio = 4.117e-14`, `served_head_verified: true`, `action_head_sha256 = bd792f45…`, `0` `CacheMiss`; no LLM
and no gradient step — counterfactual simulator oracle targets from `sim/plan_exec.py`, `0` teacher calls, `0` optimizer
updates), all 3 slots cleared TRAIN within budget (**`1,381.01s <= 1,800.0s`**) with **exact `0/96` solo step changes
across all 3 slots/Sparks** (`Slot 0` `+17/-2 = +15`, `Slot 1` selected: **`67/96 -> 86/96` `+21/-2 = +19` multi** vs `rules.py` `96/96 = 100.00%` [`-10.42 pp` gap],
**`60/96 -> 60/96` `0/0` solo** vs `rules.py` `96/96`, `residual_sha256 = c9d32bb4…`; `Slot 2` `+21/-2 = +19`). On fresh **VAL (`8x24 = 192`
episodes, `1,584.09s <= 3,600s`, Python simulator, rules-table messaging, unified 2–4-agent teams including
`harbor_shape`, `rust_parity_defer = true` verified in all 8 `binding.json` & 3 shard embedding receipts)**, `Slot 1`
**ADVANCED in the Python simulator (`replicated`, `passed_budget = true`)**: total **`125/192 -> 159/192` multi (`65.10% -> 82.81%`, `+40/-6 = +34`
net, `+17.71 pp`, `8/8` positive / `0/8` negative cohorts, `t95 = [+10.80 pp, +24.61 pp]`, `stratified_exact_p = 1.5514e-7`
[reduces under uniform cohort weights to pooled exact McNemar `Binomial(46, 1/2)`, with cohort consistency checked via `cohort_sign_flip_p = 0.0039` and `t95`],
`cmh_p = 2.6790e-7 << alpha_4 = 0.005`; vs `rules.py` `192/192 = 100.00%`, remaining gap `-17.19 pp`)** — driven predominantly by `harbor_shape` (`5 -> 27/29`, `+22/-0` at `1/6.5` weight), while **excluding `harbor_shape`** (`163` eps) multi moved **`120/163 -> 132/163` (`+18/-6 = +12` net, `+7.36 pp`, one-sided exact `p = 0.0113 > 0.005`, positive across all 5 core categories with none individually `< 0.005`)** — with **exact `0/0` solo retention (`116/192 -> 116/192`, `192/192` ties,
`passes_observed_rule`, vs `rules.py` `192/192 = 100.00%`, solo gap `-39.58 pp`)** (`served_parent_campaign_ledger.json`: `4/10` VAL rounds spent, `remaining_alpha = 0.030`,
`no_advance_streak = 0/5`, `current_promoted_sha256 = c9d32bb4…`). A non-mutating `CandidateBundle` was derived via
`derive_candidate` at `runs/weight-compiler-served/20261122-served-r6-candidate-bundle` (`bundle.json` `d7fe9251…`,
`tree_sha256 = 2dc67156…`, verified via `verify_candidate`/`read_bundle`/`load_bundle`, ready for
`sealed_runtime_eval.py`); TRAIN, VAL, and `CandidateBundle` are registered with 2-host custody on `linux-host-b` +
`gb10-node-3`.
In [Live Rust runtime sealed evaluation of Round 6 `CandidateBundle` (`runs/coord/sealed_served_r6_20261122`)](docs/RESULTS.md#live-rust-runtime-sealed-evaluation-of-round-6-candidatebundle-root-vs-child_1-negative--2-multi--4-single-agent--6-combined-child_1--root-not-established-on-live-rust-2026-11-22)
(pre-run freeze `d28b8836` with `v46` exclusions `363` pools / `13,534` IDs, live compiled Rust `swarm` `373f86df…` +
`rwkv_clm_adapter.server` `9a2d29c5…` on `gb10-node-2`, `plan_sha256 = 152aa467…`, independent audit `MATCH`, `0`
errors/timeouts/invalid actions across `216` episodes; `LIVENESS_CALIBRATION = off`, `accept_v2_text_artifacts = true`,
`0` teacher calls / `0` optimizer updates, test-only), the result was **NEGATIVE**: **`87/96 -> 85/96` (`+1/-3 = -2` net multi, `p = 0.9375`) across `12` effective scenarios repeated `3×`** (all `3` multi losses on `1` scenario, `loss/multi-comm` `cooperative-3`; `loss/drop:all:0.2` `+1/-0`; `6/8` multi conditions tied at `12/12` because the standard 3-group suite omits `harbor_shape`), **`6/12 -> 2/12` (`-4`) on `cooperative/single-agent`**, and **`93/108 -> 87/108` (`-6`) combined** (`production_promotion = false`). **`child_1 > root` is therefore established ONLY in the Python simulator (`rules`-table messaging, 2–4-agent teams), NOT yet on the live Rust runtime**, and attributing the `-4` `single-agent` delta (where `context_residual` is bypassed by routing) to `"cross-process Triton/bf16 autotuning variance"` remains an **unverified hypothesis** until confirmed by a `triton_pin` Live Rust A/A control; registered with 2-host custody on `linux-host-b` + `gb10-node-3`.
In [Served-parent campaign Round 7 (`weight_compiler_served_r7.json`, `served-parent-20261121`)](docs/RESULTS.md#served-parent-campaign-round-7-generation-2-compositional-child_1---child_2-train-gain-val-not_established-near-90-baseline-ceiling-2026-11-22)
(iterated DAgger-style constrained oracle distillation — pre-run freeze `2e65a80b` with archived `child_1` R4–R6
TRAIN-pool captures [in-sample for `child_1`, never "held-out"] and `v47` exclusions `364` pools / `13,549` IDs including all `15` sealed Rust scenarios, pre-VAL
freeze `49b1ac4d` with `v48` `365` pools / `13,645` IDs; closed-form `float64` compositional `W_total = W_1 + dW_2`
`multi_root`-only `ResidualHead(z0)` `rank = 8`, `target_type = v_minus_vc`, `orth_dw_k = 1`, `solo_drift_max_f64 = 0.0`,
`served_head_verified: true`, `action_head_sha256 = bd792f45…`, `0` `CacheMiss`; no LLM and no gradient step —
counterfactual simulator oracle targets from `sim/plan_exec.py`, `0` teacher calls, `0` optimizer updates), all 3
Generation-2 slots cleared TRAIN within budget (**`1,461.95s <= 1,800.0s`**) with **exact `0/96` solo step changes
across all 3 Sparks** (`Slot 1` `gen2-c1b-w015-l015-r3-odw1` selected: **`80/96 -> 91/96` `+12/-1 = +11` multi** vs `rules.py` `95/96 = 98.96%` [`-4.17 pp` gap],
**`56/96 -> 56/96` `0/0` solo** vs `rules.py` `96/96`, `residual_sha256 = 72704850…` over `child_1` `c9d32bb4…`). On fresh **VAL (`8x24 = 192`
episodes, `1,715.23s <= 3,600.0s`, Python simulator, rules-table messaging, unified 2–4-agent teams including
`harbor_shape`, `rust_parity_defer = true` verified in all 8 `binding.json` & 3 shard embedding receipts)**, `child_1`
already scored **`173/192` (`90.10%`, `-9.90 pp` vs `rules.py` `192/192 = 100.00%`)** multi and `child_2` (`72704850…`) rose to **`178/192` (`92.71%`, `+8/-3 = +5`
net, `+2.60 pp`, `-7.29 pp` vs `rules.py` `192/192 = 100.00%`, `4/8` positive / `1/8` negative / `3/8` tied cohorts, `t95 = [-1.09 pp, +6.30 pp]`,
`stratified_exact_p = 0.11328125` [pooled exact McNemar `Binomial(11, 1/2)` under uniform cohort weights],
`cmh_p = 0.065834`, `cohort_sign_flip_p = 0.125 > alpha_5 = 0.005`)** with **exact `0/0` solo retention (`131/192 -> 131/192`,
`192/192` ties, `passes_observed_rule`, vs `rules.py` `192/192 = 100.00%`, solo gap `-31.77 pp`)**, leaving Round 7 **`not_established`** (`served_parent_campaign_ledger.json`:
`5/10` VAL rounds spent, `remaining_alpha = 0.025`, `no_advance_streak = 1/5`, `child_1` `c9d32bb4…` retained, no Gen-2
`CandidateBundle` derived; TRAIN + VAL + R4–R6 `child_1` captures registered on `linux-host-b` + `gb10-node-3`).
[Governance Wave A (pre-`alpha_6`)](docs/RESULTS.md#served-parent-5-round-governance-audit-accept_v2_text-newline-audit-plan_val_power-curves--wave-b-preregistration-2026-11-22)
completed the widened parity erratum, `accept_v2_text` newline audit (partially verified on disk), automatic CPU `rules_reference_rate` wiring, exact `plan_val_power` curves (`N = 192` has only `6.6%–9.8%` power for `+2.5 pp` at `alpha = 0.005`), exclusions `v49` (`373` pools / `13,837` IDs), single-use lockbox reservation (`served_campaign_lockbox_reservation.json`, `8×24 = 192` untouched scenarios), exclusions `v50` (`381` pools / `14,029` IDs), and standalone Python-sim A/A control preregistration (`served_aa_control_child1.json`, pre-outcome `> 2` discordant-pair invalidation rule).
In [Wave B1 (standalone served-line Python-sim A/A control `20261122-served-aa-child1`)](docs/RESULTS.md#wave-b1-standalone-served-line-python-sim-aa-control-child_1-vs-child_1-rust_parity_defer--true-harbor_shape--bound_confirmed-0192-discordant-pairs-2026-11-22) (`0` campaign alpha spent, `rust_parity_defer = true`, unified R7 sample + `harbor_shape`, `v50` exclusions, `1,673.94s` across 3 Sparks), `child_1` vs `child_1` achieved **`status: "bound_confirmed"`** with **`0/192` discordant multi pairs (`176 -> 176/192`)** and **`0/192` discordant solo pairs (`114 -> 114/192`)** (`rules.py` `192/192` multi & solo; 2-host registered on `linux-host-b` + `gb10-node-3`), confirming the Python-sim noise floor; [Wave B2 & B3 Pre-Run Freeze](docs/RESULTS.md#wave-b2--b3-pre-run-freeze-pinned-live-rust-triton_pin-aa-and-harbor-shaped--standard-protocol-2026-11-22) (`d55a4404`) froze exclusions `v51` (`389` pools / `14,221` IDs), `--triton-pin-snapshot` / `--allow-aa-control` / `harbor-shape` / `harbor-tasks` support in `sealed_runtime_eval.py`, and the pre-committed Live-Rust stop/continuation gate (`wave_b_live_rust_protocol.json`).
In [Wave B2 (`runs/coord/sealed_aa_root_triton_pin_20261122`, standalone `triton_pin` Live-Rust A/A `root` vs `root`)](docs/RESULTS.md#wave-b2-standalone-triton_pin-live-rust-aa-control-root-vs-root--solo-040-multi-3-3-6--1---fails-pre-committed-b2-gate-2026-11-22) (`120` pairs, `0` `triton_pin` misses/rewrites across `6` receipts, `sealed_report_audit.py` `MATCH`), `triton_pin` eliminated single-agent variance (**`0/40` solo discordant pairs**: `cooperative/single-agent` `6/8 -> 6/8`, `harbor-shape/single-agent` `0/32 -> 0/32`), while multi-agent live Rust still showed **`6/80` (`+3/-3 = 0` net) async scheduling discordances** (**FAILS** pre-committed `<= 1` B2 gate).
In [Wave B3 (`runs/coord/sealed_harbor_r6_triton_pin_20261122`, standalone `triton_pin` Live-Rust `root` vs `child_1`)](docs/RESULTS.md#wave-b3-standalone-triton_pin-live-rust-harbor-shaped--standard-sealed-eval-root-vs-child_1--massive-harbor-shape-multi-gain-16-0-p--153e-5-persistent-solo-regression--2---pre-committed-verdict-stop--diagnose-2026-11-22) (`136` pairs across `cooperative`, `loss`, `16` distinct fresh `harbor-shape` scenarios, and `4` canonical `harbor-tasks`, `0` `triton_pin` misses/rewrites across `8` receipts, `sealed_report_audit.py` `MATCH`, `0` campaign alpha spent, `production_promotion = false`), `child_1` delivered a large live-Rust Harbor-shape multi gain (**`12/32 -> 28/32`, `+16/-0`, `+50.00 pp`, `p = 1.526e-5`**; `harbor-tasks` `8/8 -> 8/8` multi & solo; **all multi `57/88 -> 73/88`, `+17/-1 = +16`, `p = 7.25e-5`**), **but `cooperative/single-agent` STILL regressed `6/8 -> 4/8` (`+0/-2 > 1` solo loss) under `triton_pin`** (proving a real live-Rust single-agent divergence rather than Triton autotuning variance); by the pre-committed Wave B Live-Rust decision rule (B2 `6 > 1` and B3 solo losses `2 > 1`), the binding verdict is **`STOP / DIAGNOSE`** before any Round 8 / Gen-2 work on `child_1` (B2 & B3 registered 2/2 on `linux-host-b` + `gb10-node-3`).
In [Wave C Live-Rust Proof (`0736fdc6`, `wave_c_det_rust_protocol.json`, `0` campaign alpha spent, `0` `triton_pin` misses/rewrites across `22/22` receipts, `sealed_report_audit.py` `MATCH` on all 3 runs, Wave B `STOP / DIAGNOSE` preserved intact)](docs/RESULTS.md#wave-c-live-rust-proof-deterministic-b2-det-aa-0120-discordant-bit-exact--b3-det-048-solo-losses-4-0-harbor-shape--6-on-losscooperative-3---stop--diagnose--production-mode-companion-b3-prod-048-solo-losses-7-4-multi-2026-11-22):
(1) **`B2-det`** (`runs/coord/sealed_aa_root_det_20261122`, `--deterministic-eval` + `--deterministic-ingest` + `triton_pin` A/A `root` vs `root`, `120` pairs) achieved **`0/120` discordant pairs (`0/80` multi, `0/40` solo; `0/2,594` trace decision diffs, `max |score_diff| = 0.0`, `0` stale decisions, `0` repeat flips)** -> **PASS** (`0 <= 1`);
(2) **`B3-det`** (`runs/coord/sealed_harbor_r6_det_20261122`, deterministic `root` vs `child_1`, `136` pairs) confirmed **`0/48` solo losses (`0/202` solo decision diffs, `max |score_diff| = 0.0`)** and **`harbor-shape/multi-comm` `28/32 -> 32/32` (`+4/-0`, `100.00%`, `p1 = 0.0625`)**, **but regressed `-6` on a single non-Harbor `loss/cooperative-3` scenario across 3 conditions × 2 repeats (`all multi 80/88 -> 78/88`, `+4/-6 = -2`)** -> fails Clause 3 of the pre-committed Wave C gate -> binding verdict **`STOP / DIAGNOSE`**;
(3) companion **`B3-prod`** (`runs/coord/sealed_harbor_r6_prod_20261122`, real wall-clock production mode WITHOUT `--deterministic-eval` using the `0736fdc6` production `Agent::defer_decision_for_local_tool` fix + `triton_pin`, `136` pairs) confirmed **`0/48` solo losses (`0` solo stale decisions, `0/198` per-task action diffs; `45/48` bit-exact, `3/8` `cooperative` pairs with expected production-mode task/ingest-order score drift `max |score_diff| = 0.3826` and `0` action flips)** under real wall-clock timing, alongside `harbor-shape/multi-comm` `19/32 -> 22/32` (`+7/-4 = +3`, `p1 = 0.2744`, latency `-21.3%`) and `all multi 71/88 -> 74/88` (`+7/-4 = +3`, `loss/*` `36/40 -> 36/40`; all 3 runs registered 2/2 on `linux-host-b` + `gb10-node-3`).
[Wave C Zero-GPU & GPU Diagnostics](docs/RESULTS.md#wave-c-zero-gpu--gpu-diagnostic-findings-hidden-oracle-audit-live-rust-rc1rc4-root-cause-headroom-map--beyond-rulespy-pure-binary-proof-of-concept-2026-11-22) (`0` campaign alpha spent, ZERO VAL reads) established: (a) `sim/plan_exec.py` hidden-oracle audit (`74.28%` `subtasks_ok` shaping, `99.65%` `_neutral` continuation) and strictly oracle-free pure-binary `all_correct ∈ {0, 1}` 6-fold LORO CV (`rng.randrange` `38.89%` + `rules_comm`: `B3m` `G01 = 118` vs `C6` `116`, `C3m` `G01 = 113`); (b) live-Rust RC1–RC4 root cause (111ms wall-clock solo race fixed in `0736fdc6`); (c) `N = 768` Fable headroom replication (`0` standard `comm = "rules"` regimes pass `>= 33.3%` decision-only; `4` valid-v1 structural blindspots; `100%` premature-`complete` solo anatomy with `96.36%` `z0` linear separability) and 4-regime `N = 96` GPU headroom table; and (d) `beyond-rules-poc` anti-gaming audit (`always_prefer_request = 100%` on `mixed_slow_local_decoy`, `50%` on `nontrivial_local_vs_remote`) + fresh unseen `N = 96` `nontrivial_local_vs_remote` proof of concept where **`pure_binary_gen1_sym` (`688b9596…`, `0` `rules_choice`, `0` `plan_exec.py` weights, `0` LLM, `0` gradients) reached `61/96` (`63.54%`)**, beating `root` (`40/96`, `+21`, `p1 = 0.0012`), `child_1` (`42/96`, `+19`, `p2 = 0.0034`), `rules.py` (`48/96`, `+13`, `p1 = 0.0266`), and `always_prefer_request` (`48/96`, `+13`) with `0/96` solo drift.
In [Wave D Single-Use `v50` Lockbox Replication (`runs/weight-compiler-replication/20261122-served-lockbox-r6`)](docs/RESULTS.md#wave-d-single-use-v50-lockbox-replication-root-vs-child_1-status-replicated-47-full-192-p--888e-14-26-ex-harbor_shape-p--108e-7-00-solo-2026-11-23) (Pre-Run Freeze `90940bb2`, `8/8` `pool_sha256`s matching `served_campaign_lockbox_reservation.json` identically, `rust_parity_defer = true`, real served head `bd792f45…`, `0` `CacheMiss`, `1,641.20s` across 3 Sparks, `0` campaign alpha spent, ZERO lockbox trajectory reads, 2-host verified on `linux-host-b` + `gb10-node-3`, receipt marked `consumed`), `child_1` (`c9d32bb4…`) replicated strongly over campaign root (`2e3ca8ce…`) in the **Python simulator, rules-table messaging, unified 2–4-agent teams**: **full `192` multi `126 -> 173/192` (`+48/-1 = +47`, `+24.48 pp`, `8/8` positive cohorts, `stratified_exact_p = 8.8818e-14`, `cmh_p = 9.4495e-12`, `t95 = [+17.40 pp, +31.55 pp]`)**, **`harbor_shape`-excluded `125 -> 151/169` (`+27/-1 = +26`, `+15.38 pp`, `p1 = 1.0803e-7`)**, **solo `116 -> 116/192` (`0/0` ties)**, and `rules.py = 192/192` (`100.00%`, `9.90 pp` multi oracle gap).
Following the [Formal 5-Round Meta-Review (`AGENTS.md` §3) & Campaign Closeout](docs/RESULTS.md#formal-5-round-meta-review-agentsmd-3-campaign-closeout-of-served-parent-20261121--prospective-agentsmd-1-amendment-2026-11-23), **`served-parent-20261121` is formally closed (`status: "closed"` in `served_parent_campaign_ledger.json`, `5/10` historical rounds immutable, `remaining_alpha = 0.025` unspent)** because the current distribution is saturated (`rules.py = 100%`, `child_1 = 90.10%` multi) and live-Rust `B3-det` retains its `STOP / DIAGNOSE` hold (`production_promotion = false`); `AGENTS.md` §1 is prospectively amended to authorize **pure binary environment-verifier (`all_correct ∈ {0, 1}`) compilation** with mandatory co-primary reporting against `root`, `rules.py`, and an anti-gaming constant-action baseline for the next freshly preregistered campaign (`nontrivial_local_vs_remote`).
In [Wave E Beyond-`rules.py` Pure-Binary Campaign (`beyond-rules-20261122`, Pre-Run Freeze `8948b339`, Pre-VAL Freeze `865c7a4b`)](docs/RESULTS.md#wave-e-beyond-rulespy-pure-binary-campaign-beyond-rules-20261122-standalone-aa-0192-round-1-val-advance-74---140192-p--310e-11-2292-pp-above-rulespy--always_prefer_request-00-solo-candidatebundle--live-rust-transfer-proof-2026-11-23) (`0` `rules_choice`, `0` `plan_exec.py` dense weights, `0` LLM, `0` gradients, `rust_parity_defer = true`, real served head `bd792f45…`, `0` `CacheMiss`, `production_promotion = false`, `test_execution = false`, 2-host verified on `linux-host-b` + `gb10-node-3`):
(1) **Standalone Python-sim A/A control** (`runs/weight-compiler-replication/20261122-beyond-rules-aa-root`, `1,220.84s`, `0` alpha) confirmed **`status: "bound_confirmed"`** with **`0/192` discordant multi pairs (`66 -> 66/192`)** and **`0/192` solo (`146 -> 146/192`)** (`rules.py = 96/192 [50.0%]`, `always_prefer_request = 96/192 [50.0%]`);
(2) **Round 1 pure-binary TRAIN** (`runs/weight-compiler-beyond-rules/20261122-beyond-rules-r1`, `1,613.75s <= 1,800s`, `pure_binary_env_verifier = true`) selected slot 2 (`binary-sym-mc8-lam0003`, `residual_sha256 = 0836057f…`, `frob = 102.75`) at `149/192 (77.60%)` multi (`+92/-10`, net `+82`) and `141 -> 141/192 (0/0)` solo, frozen before VAL in `865c7a4b`;
(3) **Round 1 3-Spark VAL** (`runs/weight-compiler-replication/20261122-beyond-rules-r1-val`, `1,318.35s <= 3,600s`, ZERO VAL trajectory reads) **ADVANCED (`status: "replicated"`) across all 4 co-primary endpoints**: multi **`74 -> 140/192 (72.92%)`** (`+86/-20 = +66` net, `+34.38 pp`, `8/8` positive cohorts, `stratified_exact_p = 3.0967e-11 << 0.005`), beating BOTH hand-written **`rules.py` (`96/192 = 50.0%`, `+44 / +22.92 pp`, exact binomial `p1 = 8.1823e-11 << 0.005`)** and constant anti-gaming **`always_prefer_request` (`96/192 = 50.0%`, `+44 / +22.92 pp`, `p1 = 8.1823e-11 << 0.005`)** with exact **`146 -> 146/192 (0/0)` solo retention**, deriving non-mutating `CandidateBundle` `20261122-beyond-rules-r1-candidate-bundle` (`bundle_json_sha256 = 9ecd9f13…`, `tree_sha256 = 1976e30f…`) and advancing `beyond_rules_campaign_ledger.json` (`remaining_alpha = 0.045`);
(4) **Live-Rust Transfer Proof** (`0736fdc6` binary `0958dffb…`, GB10 `triton_pin` `31b2b1ce…`, `0` misses/rewrites, `MATCH` on all 3 runs, `N = 16` independent `nontrivial-local-vs-remote` + `single-agent`, `repeats = 1`, disjoint from `v56`): `4a` deterministic A/A proved exact **`0/32` discordant noise floor**; `4b` deterministic A/B (`timeout_ms = 1000`) hit a Live-Rust timing-scale mismatch (`0 -> 0/16` multi timeouts because Live-Rust multi-step exceeds `1000ms`, while `binary_child_1` shifted `7/8` `remote_needed` tasks from `0` msgs to `3–4` `request_information` msgs + `complete`; solo `8 -> 10/16`); `4c` companion production mode (`timeout_ms = 120000`) verified **exact `10 -> 10/16 (0/0)` solo retention** and `14 -> 14/16 (+1/-1)` multi pass rate with **`-33.15%` (`-784.2 ms`) mean multi latency (`2,365.6 -> 1,581.4 ms`; `-44.92%` / `-1,519.8 ms` on passing `remote_needed` tasks)**.
In [Wave F Stage 2 (`beyond-rules-20261122` Gen-2 R2/R2b + Single-Use External Lockbox)](docs/RESULTS.md#wave-f-stage-2-gen-2-learner-continued-pure-binary-r2r2b-val-not-established-00-solo-and-single-use-external-lockbox-verification-76---139192-p--208e-10-2026-11-23) (`0` `rules_choice`, `0` `plan_exec.py` weights, `0` LLM, `0` gradients, `0` `CacheMiss`, 2-host verified on `linux-host-b` + `gb10-node-3`, `production_promotion = false`):
(1) **Gen-2 learner-continued pure-binary (`binary_self_rollout`) R2** (`20261122-beyond-rules-r2`, `N = 192` TRAIN) reached `141 -> 155/192 (80.73%, +21/-7, 0/0 solo)` on slot 2 (`bf209ccd…`) but hit `2,103.53s > 1,800s` dev cap and closed transparently via `--closeout-exceeded` (`status: "budget_exceeded"`, `0` VAL, `0` alpha, `UnobservedClosed` event, `v58` exclusions); prospective budget-fit **R2b** (`20261122-beyond-rules-r2b`, `N = 128` TRAIN, `1,203.47s <= 1,800s`) selected slot 1 (`2fa5c10e…`, `90 -> 103/128`, `+15/-2`, `0/0` solo, Pre-VAL Freeze `a4c11009`, `v59` exclusions), which on **3-Spark `N = 384` VAL** (`20261122-beyond-rules-r2b-val`, `2,256.32s <= 3,600s`, ZERO VAL trajectory reads) closed honestly as **`status: "not_established"`** (`multi 283 -> 282/384`, `+25/-26 = -1`, `stratified_exact_p = 0.6101 >> 0.005`, exact `281 -> 281/384` `0/0` solo; `remaining_alpha = 0.040`, `no_advance_streak = 1/5`, `CHAMPION` stays `binary_child_1` `0836057f…` which independently replicated `283/384 = 73.70%`);
(2) **Single-Use External Lockbox (`OnixResearch/environment-lab` `envlab-nontrivial-lockbox-v1`, `20261122-envlab-lockbox-v1`, `8 × 24 = 192` stripped tasks `expected: {}`, `1,401.19s` total / `1.365 s/ep-rollout` eval across 3 Sparks)** graded **ONCE** by `environment-lab`'s independent pure-Rust checker (`verdict_receipt_sha256 = 7e70517a…`, `0` forged successes, `192/192` accounted, replay refused `rc = 1`): **`binary_child_1` (`0836057f…`) beat `root` (`76 -> 139/192`, `39.58% -> 72.40%`, `+84/-21 = +63`, `+32.81 pp`, `8/8` positive cohorts, exact & stratified `p = 2.0785e-10`)**, beat **`rules.py` (`96/192 = 50.0%`, `+43 / +22.40 pp`, `p = 3.6743e-6`)**, beat **`always_prefer_request` (`96/192 = 50.0%`, `+43 / +22.40 pp`, `p = 1.1185e-5`)**, preserved exact **`137 -> 137/192 (0/0)` solo retention**, and solved both sub-regimes simultaneously (`remote_needed 2 -> 67/96`, `local_needed 74 -> 72/96`); R2b VAL + lockbox archived in `v60` (`448` pools / `16,078` IDs).
In [Wave G Stage 2 (`beyond-rules-20261122` Gen-2 Zero-Anchor Additive-Rank R3/R3b VAL ADVANCE)](docs/RESULTS.md#wave-g-stage-2-gen-2-zero-anchor-additive-rank-pure-binary-r3r3b-val-advance-280---311384-p--585e-5-00-solo-016-negative-cohorts-2026-11-23) (`0` `rules_choice`, `0` `plan_exec.py` weights, `0` `mc_random`, `0` LLM, `0` gradients, `0` `CacheMiss`, `0` stray GPU PIDs, 2-host verified on `linux-host-b` + `gb10-node-3`, `production_promotion = false`, ZERO VAL trajectory reads):
(1) **Round 3** (`20261123-beyond-rules-r3`, `N = 256` TRAIN, `rank = 12`, `additive_delta_rank = 4`, `anchor_target = "zero"`, `sum_truncation_err <= 1.68e-13`) hit `179 -> 220/256 (85.94%, +44/-3, 0/0 solo)` on slot 0 (`lam = 1e-4`) and `210/256 (+34/-3)` on slot 1 (`lam = 1e-3`) but exceeded the `1,800s` dev cap (`2,459.91s`) and closed cleanly via `--closeout-exceeded` (`0` VAL, `0` alpha, `UnobservedClosed` seq `4`, `v61` exclusions `16,334` IDs);
(2) prospective budget-fit **Round 3b** (`20261123-beyond-rules-r3b`, Pre-Run Freeze `270a589a`, `N = 176` fresh TRAIN, `1,427.01s <= 1,800s`, 2 slots `[1e-4, 1e-3]`) selected slot 0 (`5584fa80…`, `127 -> 155/176 = 88.07%, +31/-3 = +28, 0/0 solo`, Pre-VAL Freeze `306239f7`, `v62` exclusions `16,510` IDs), which on **3-Spark `N = 384` Paired VAL** (`20261123-beyond-rules-r3b-val`, `16 × 24`, `2,363.16s <= 3,600s`, `rust_parity_defer = true` on `16/16` cohorts) **ADVANCED (`status: "replicated"`) across ALL 4 co-primary endpoints**: **`binary_child_2` (`5584fa80…`) beat `binary_child_1` (`0836057f…`) `280 -> 311/384 (72.92% -> 80.99%, +47/-16 = +31 net, +8.07 pp, 13/16 positive / 3 tie / 0/16 negative cohorts, t95 = [+5.33 pp, +10.82 pp], CMH p = 4.70e-5, stratified_exact_p = 5.8528e-5 << α₃ = 0.005)`**, beat BOTH **`rules.py` (`192/384 = 50.0%, +119 / +30.99 pp, p1 = 2.22e-36`)** and **`always_prefer_request` (`192/384 = 50.0%, +119 / +30.99 pp, p1 = 2.22e-36`)**, and preserved exact **`287 -> 287/384 (0/0)` solo retention**; derived non-mutating `rank = 12` `CandidateBundle` `20261123-beyond-rules-r3b-candidate-bundle` (`bundle_json_sha256 = 4eb4909d…`, `tree_sha256 = d8d7ee18…`, verified via `verify_candidate`/`read_bundle`/`load_bundle`), promoted `beyond_rules_campaign_ledger.json` & `beyond_rules_campaign_events.jsonl` (`remaining_alpha = 0.035`, `no_advance_streak = 0/5`), and archived R3b VAL in `v63` (`466` pools / `16,894` IDs).
In [Wave H Stage 2 (Pure-Rust CUDA Single-Use External Lockbox v2 + Live-Rust Prod-Bench + Zero-Alpha `#181`)](docs/RESULTS.md#wave-h-stage-2-pure-rust-cuda-single-use-external-lockbox-v2-132---157192-p--112e-5-00-solo-live-rust-prod-bench-and-zero-alpha-181-diagnostics-2026-11-24) (`0` Python, `0` `CacheMiss`, `0` stray GPU PIDs, `0` VAL/lockbox trajectory reads, `0` campaign `α` spent, 2-host verified custody on `linux-host-b` + `gb10-node-3`):
(1) **Single-Use External Lockbox v2 (`OnixResearch/environment-lab` `envlab-nontrivial-lockbox-v2`, `8 × 24 = 192` stripped tasks `expected: {}`, `1,672.51s` on single DGX Spark `gb10-node-2` via `rsi-run lockbox eval-gpu --require-cuda --rust-parity-defer`)** graded **ONCE** by `environment-lab`'s independent pure-Rust checker (`submission_sha256 = 0a4c0510…`, `verdict_receipt_sha256 = cd9d42ea…`, `0` forged successes, `192/192` accounted, replay refused `rc = 1`): **`binary_child_2` (`5584fa80…`, `rank = 12`) beat `binary_child_1` (`0836057f…`, `rank = 8`) `132 -> 157/192 (68.75% -> 81.77%, +30/-5 = +25 net, +13.02 pp, 7/8 positive / 1 tie / 0/8 negative cohorts, exact & stratified p = 1.1181e-5)`**, beat **`rules.py` (`157 vs 96/192, +61 / +31.77 pp, 8/8 pos, p = 7.9695e-12`)**, beat **`always_prefer_request` (`157 vs 96/192, +61 / +31.77 pp, 8/8 pos, p = 8.0898e-10`)**, preserved exact **`153 -> 153/192 (0/0)` solo retention**, and improved both sub-regimes simultaneously (`remote_needed 63 -> 74/96`, `local_needed 69 -> 83/96`); archived in `configs/weight_compiler_exclusions_v64.json` (`467` pools / `17,086` IDs, `0` overlap) and `runs/weight-compiler-beyond-rules/20261124-beyond-rules-r3b-lockbox-v2/` (`tree_sha256 = 260fd16d…`);
(2) **Live-Rust `sealed-eval prod-bench`** on `binary_child_2` (`20261123-beyond-rules-r3b-candidate-bundle`, `4eb4909d`, `rank = 12`) verified **`32/32` deterministic A/A (`0` flips, `0.0` max score diff, `mean = 0.180 ms`, `p50 = 0.170 ms`, `p95 = 0.258 ms`)** and **`16/16` exact solo invariance (`solo_drift_max_f64 = 0.0`, `all_checks_ok = true`)**;
(3) **Zero-`α` `#181` default-off implementation & `diag-gen3` TRAIN cross-pool sweep (`117` configs, `0` `α` spent, `0` VAL reads, `all_solo_drift_zero = true`, `gate_clamp_ablation_ok = true`)** confirmed margin-gated `ok_multi`-anchored sidecars slash unanchored `#163`'s `+253` collateral flips by **`92.5%`** (`314 -> 80` flips, `oos_net: -259 -> -30`), `obs_4phase` increases OOS rescues (`46 -> 74/213`) but overfits `ok_multi` (`201` flips, `-127` net), and Global-Workspace `top_k ∈ {1, 2, 3}` compresses multi-agent waves `3.73x–11.08x` with `0` default-off suppressions — none beat `binary_child_2` by `>= +5 pp`, so `0` `α` was spent.
In [Wave I (Cross-Task Pure-Rust CUDA GPU RSI on `epistemic-foraging-v1` + `mneme` Workspace Port + Blind Lockbox)](docs/RESULTS.md#wave-i-cross-task-pure-rust-cuda-gpu-rsi-on-epistemic-foraging-v1--mneme-retractable-workspace-port--blind-single-use-lockbox-24---9696-7500-pp-p--212e-22-2026-11-25) (`0` oracle labels, `0` hand-written heuristics, `0` teacher LLM, `0` gradients, `0` Python, `0` stray GPU PIDs, ZERO lockbox trajectory reads, `phenomenal_consciousness_claim = false`, separate campaign `epistemic-foraging-20261124` leaving `beyond-rules-20261122` & `runs/coord/r2/best/bundle` `5c2461cf…` untouched, 2-host verified custody on `linux-host-b` + `gb10-node-3`):
the **EXACT SAME frozen models (`RWKV7-G1j-1.5B` + `Qwen3-8B` + `ProjectionHead` `2e3ca8ce…` + `ActionHead`) + pure-binary observational self-rollout + closed-form `rsi-compiler`** generalized cleanly to a completely different multi-step benchmark (`environment-lab#14` `epistemic-foraging-v1` with `mneme.global-workspace-bundle.v1` retractable workspace hook):
(1) **TRAIN (`N = 128`, `644.07s <= 1,800s` on `gb10-node-2`, Pre-Run Freeze `24a4b69c`)** advanced from Gen-0 **`32/128` (`25.00%`, `0.0` queries)** to selected Gen-1 slot 3 **`46c04db5…` (`rank = 8, lam = 1e-4`, Pre-Eval Freeze `100ae58a`) `128/128` (`100.00%`, `+96`, `2.0` mean queries/solved, `0` Dark-Room, `0` budget violations)**;
(2) **Single-Use Blind External Lockbox (`envlab-epistemic-foraging-lockbox-v1`, `8 × 12 = 96` fresh stripped tasks `expected: {}`, `79.13s` on `gb10-node-2`, graded ONCE via `environment-lab grade-epistemic-foraging-submission`, `verdict_receipt_sha256 = 3f17bf64…`, `0` forged claims, 2nd replay refused `rc = 1`)** confirmed **`24 -> 96/96` (`25.00% -> 100.00%`, `+72/-0`, `+75.00 pp`, `8/8` positive cohorts, McNemar & stratified exact `p = 2.1176e-22 << α₁ = 0.005`, `0/96` Dark-Room stagnation, `0/96` retraction traps, `0/96` budget violations, `2.0000` mean queries/solved)** (`ADVANCED`, `remaining_alpha = 0.045`, `runs/epistemic-foraging/20261124-epistemic-foraging-r1-lockbox-v1/`, `tree_sha256 = 7f0dd927…`).
In [Wave J (Continual Multi-Task Pure-Rust Stacking on One Unified `ResidualHead`, Dual Blind Lockboxes, Zero Catastrophic Forgetting)](docs/RESULTS.md#wave-j-continual-multi-task-pure-rust-stacking-on-one-unified-residualhead-binary_unified_1-rank--20-dual-blind-single-use-lockboxes-zero-catastrophic-forgetting-2026-11-25) (`0` oracle labels, `0` hand-written heuristics, `0` teacher LLM, `0` gradients, `0` Task A VAL reads, `0` Python, `0` stray GPU PIDs, ZERO lockbox trajectory reads, `task_id_routing = false`, `phenomenal_consciousness_claim = false`, separate campaign `continual-multitask-20261125`, 2-host verified custody on `linux-host-b` + `gb10-node-3`):
starting from promoted Task A champion **`binary_child_2` (`5584fa80…`, `rank = 12`)**, lossless additive-rank SVD stacked Task B (`epistemic-foraging-v1`) onto the **EXACT SAME single shared `multi_root` route** (`binary_unified_1` `0ac3ab47…`, `rank = 20 = 12 + 8`, `CandidateBundle 237a42ef`, `prod-bench` `32/32` A/A `0` flips `0.502 ms` mean `16/16` `solo_drift = 0.0`, Pre-Run Freeze `a7b7ae5a`, Pre-Eval Freeze `5a3073bd`), then graded that **exact same `0ac3ab47…` weight file** simultaneously on **BOTH** fresh single-use blind external lockboxes (`expected: {}`, `0` forged claims, 2nd replay refused `rc = 1` on BOTH):
(1) **Blind Task A Retention (`envlab-nontrivial-lockbox-v3`, `N = 192`, `verdict_receipt_sha256 = d7c200b1…`, `configs/weight_compiler_exclusions_v65.json` `17,278` IDs):** **`150 -> 152/192` (`78.12% -> 79.17%`, `+2`, `+3/-1`, `1/8` pos `0/8` neg, zero catastrophic forgetting)**, beating **`rules.py` (`152 vs 96/192`, `+56`, `p = 1.13e-10`)** and **`always_prefer_request` (`152 vs 96/192`, `+56`, `p = 4.15e-8`)**, with exact **`150 -> 150/192` (`0/0`) solo retention**;
(2) **Blind Task B Acquisition (`envlab-epistemic-foraging-lockbox-v2`, `N = 96`, `verdict_receipt_sha256 = 83a4da81…`):** **`0 -> 89/96` (`0.00% -> 92.71%`, `+89/-0`, `8/8` pos, McNemar & stratified exact `p = 1.62e-27 << α₁ = 0.005`)**, beating **`blind_commit_baseline` (`89 vs 24/96`, `+65/-0`, `p = 2.71e-20`)** with **`0/96` Dark-Room stagnation, `0/96` retraction traps, `0/96` budget violations, `2.0000` mean queries/solved** (`ADVANCED`, `remaining_alpha = 0.045`, `runs/continual-multitask/20261124-continual-multitask-r1-eval/`, `tree_sha256 = 4deb8eef…`).
In [Wave K (Pure-Binary Damaged-Copy Self-Repair & Mneme SIM)](docs/RESULTS.md#wave-k-pure-binary-damaged-copy-self-repair-and-mneme-sim-2026-11-25) (`arXiv:2611.21885` + `arXiv:2611.18856`, `0` clean `0ac3ab47` weight reads, `0` oracle labels, `0` hand-written heuristics, `0` teacher LLM, `0` gradients, `0` Python, `0` stray GPU PIDs, ZERO lockbox trajectory reads, `task_id_routing = false`, `phenomenal_consciousness_claim = false`, separate campaign `self-repair-20261125`, 2-host verified custody on `linux-host-b` + `gb10-node-3`):
a severely corrupted copy of `binary_unified_1` (`damaged_copy` `8a8b1666…`, `rank = 20`, `sign_flip_permute_and_gaussian_uv_v1`, `||W||_F 200.5 -> 1440.6`, `cos = -0.0129`, crashed to `3/96` Task A & `0/128` Task B on TRAIN) autonomously repaired BOTH tasks on **ONE shared `multi_root` weight matrix** purely via its own binary self-rollouts (`1,515.71s <= 1,800s` on `gb10-node-2` after honest zero-`α` `UnobservedClosed` closeouts of `r1` & `r1b`; `zero_anchor_reprojection` Slot 1 `ef30bf74…`, `rank = 16`, `CandidateBundle 484354ce`, `prod-bench` `32/32` A/A `0` flips `0.493 ms` mean `16/16` `solo_drift = 0.0`, Pre-Run Freeze `cf0a1082`, Pre-Eval Freeze `f8ee3d85`; whereas `additive_on_damaged` suffered `||W||_F` blowup and `0/128` Task B Dark-Room collapse), verified simultaneously across all 3 Sparks on **BOTH** fresh single-use blind external lockboxes (`expected: {}`, `0` forged claims, 2nd replay refused `rc = 1` on BOTH):
(1) **Blind Task A Self-Repair (`envlab-nontrivial-lockbox-v4`, `N = 192`, `verdict_receipt_sha256 = f459e5fe…`, `configs/weight_compiler_exclusions_v66.json` `17,470` IDs):** **`7 -> 120/192` (`3.65% -> 62.50%`, `+113`, `+116/-3`, `8/8` pos `0/8` neg, `p = 4.23e-31 << α₁ = 0.005`)**, beating **`always_prefer_request` (`120 vs 96/192`, `+24`, `p = 2.45e-3`)** and **`rules.py` (`120 vs 96/192`, `+24`, `8/8` pos, `p = 1.92e-2` nominal)**, with exact **`138 -> 138/192` (`0/0`) solo retention**;
(2) **Blind Task B Self-Repair (`envlab-epistemic-foraging-lockbox-v3`, `N = 96`, `verdict_receipt_sha256 = cbf271b4…`):** **`0 -> 48/96` (`0.00% -> 50.00%`, `+48/-0`, `8/8` pos, McNemar & stratified exact `p = 3.55e-15 << α₁ = 0.005`)**, beating **`blind_commit_baseline` (`48 vs 24/96`, `+24/-0`, `p = 5.96e-8`)** with **`0/96` Dark-Room stagnation, `0/96` retraction traps, `0/96` budget violations, `2.0000` mean queries/solved** (`ADVANCED`, `remaining_alpha = 0.045`, `runs/self-repair/20261124-self-repair-r1-eval/`, `tree_sha256 = 5e75e5cc…`, plus `rsi-run sim {render-note,query}` wired into live Mneme SIM vaults).
In [Wave L (Noisy `3×` Long-Horizon `epistemic-foraging-v2` + Live `mneme` SQLite SSSM + `EscalateSlowModel`)](docs/RESULTS.md#wave-l-noisy-3x-long-horizon-epistemic-foraging-v2-live-mneme-sqlite-sssm-and-escalateslowmodel-2026-11-25) (`arXiv:2611.05306` + `arXiv:2611.08977` + `arXiv:2611.21486` + `arXiv:2611.18856`, `0` discrete `obs_sig` lookups, `0` oracle labels, `0` heuristics, `0` teacher LLM, `0` gradients, `0` Python, `0` stray GPU PIDs, ZERO lockbox trajectory reads, `phenomenal_consciousness_claim = false`, separate campaign `epistemic-v2-sssm-20261125`, 2-host verified custody on `linux-host-b` + `gb10-node-3`):
trained **only on short-horizon (`3–4` step) noisy paraphrased episodes (`train_v2_a`, `N = 128`, `1,125.90s <= 1,800s` on `gb10-node-2` after honest zero-`α` `UnobservedClosed` closeouts of `r1`/`r1b`/`r1c`)** using a live per-episode `rusqlite` `MnemeSqliteSssm` (`mneme.global-workspace-bundle.v1`, `WITH RECURSIVE` transitive ancestry exclusion) and fused frozen `RWKV7-G1j-1.5B (0.15) + Qwen3-8B CLM (0.85)` exact action-subspace low-rank compilation (**Slot 4 `43f35e2b…`, `rank = 9`, `lam = 0.10`, `||W||_F = 16.72`**, `CandidateBundle 0ffdd54a…`, `prod-bench` `32/32` A/A `0` flips `0.633 ms` mean `16/16` `solo_drift = 0.0`, Pre-Run Freeze `91c26e47`, Pre-Eval Freeze `f058cb2c`; short TRAIN `27 -> 116/128 = 90.63%`, disjoint `5–7` step `MediumDev` `8 -> 29/48 = 60.42%` with `0` violations/leaks), then evaluated in parallel across `gb10-node-1` + `gb10-node-2` on the blind single-use **`3×` long-horizon (`9–12` steps, disjoint `lockbox_v2_b`, `N = 96`)** external lockbox `envlab-epistemic-foraging-v2-lockbox-v1` (`expected: {}`, `0` forged claims, 2nd replay refused `rc = 1`, `verdict_receipt_sha256 = 3fc939fd…`):
**`16 -> 50/96` (`16.67% -> 52.08%`, `+34`, `+43/-9`, `8/8` positive cohorts, exact stratified 1-sided `p = 1.02e-6 << α₁ = 0.005`)**, beating **`blind_commit_baseline` (`50 vs 16/96`, `p = 1.66e-5`)**, **`always_escalate_baseline` (`50 vs 32/96`, `+18`, `7/8` pos `0/8` neg, `p = 2.67e-4`)**, **`dark_room_baseline` (`0/96`)**, and **`stale_trap_baseline` (`0/96`)**, with **`0/96` Dark-Room, `0/96` retraction traps, `0` retracted leaks across `1,995` live SQLite calls (`464` transitive descendants purged, `max_bundle_bytes = 1,783 <= 2,048`), `0` foraging step/query/uncertainty overshoots, `7.60` mean steps/solved, `28/32` escalate-required, `22/64` fast-solvable**. Recorded honestly as **`NO_ADVANCE`** (`remaining_alpha = 0.045`, `no_advance_streak = 1/5`, `runs/epistemic-v2-sssm/20261125-epistemic-v2-sssm-r1-eval/`, `tree_sha256 = e829c84b…`) because `19/64` fast-solvable episodes conservatively invoked `EscalateSlowModel` under `3×` horizon shift, tripping the strict pre-registered `max_budget_violations = 0` gate.
In [Wave L-r2 (Horizon-Invariant Escalation Calibration + `OnixResearch/rsi-lab#175` Differentiable Exact Learning)](docs/RESULTS.md#wave-l-r2-horizon-invariant-escalation-calibration-and-onixresearchrsi-lab175-differentiable-exact-learning-arxiv261121486-2026-11-26) (Pre-Run Freeze `9b65c18c`, Pre-Eval Freeze `3de49e27`, `OnixResearch/environment-lab @ 1edcc15`): adding depth-3 query child bounds, unexhausted-channel escalation gating (`tau_escalate_unexhausted_bonus = 1e9`), and zero-violation `MediumDev` plateau calibration (**Slot 5 `630b5354…`, `rank = 9`, `lam = 0.50`, `||W||_F = 12.67`**, `1,137.94s` on `gb10-node-2`, short TRAIN `114/128`, `MediumDev` `31/48` `0` violations, `CandidateBundle 7b3ef5c6…`, `prod-bench` `32/32` A/A `0` flips `0.502 ms` mean `16/16` `solo_drift = 0.0`) on fresh blind single-use **`3×` lockbox `envlab-epistemic-foraging-v2-lockbox-v2`** (`N = 96`, `9–12` steps, `2nd replay refused rc = 1`, `verdict_receipt_sha256 = 27bbed0b…`) lifted blind `3×` accuracy to **`54/96` (`56.25%` vs `16/96 = 16.67%` `base_parent`, `+38`, `8/8` positive cohorts, exact stratified 1-sided `p = 2.55e-9 << α₂ = 0.005`)**, beating **`blind_commit` (`16/96`, `p = 1.41e-6`)** and **`always_escalate` (`32/96`, `+22`, `8/8` pos `0/8` neg, `p = 1.49e-6`)**, with **`31/32` escalate-required, `0` Dark-Room/traps/forged claims, `0` retracted leaks across `2,604` live SQLite calls (`653` transitive descendants purged)**, and more than halved fast-solvable false-positive escalations (`19 -> 8 / 64`); recorded honestly as **`NO_ADVANCE`** (`remaining_alpha = 0.04`, `no_advance_streak = 2/5`, `runs/epistemic-v2-sssm/20261126-epistemic-v2-sssm-r2-eval/`, `tree_sha256 = 928753b2…`) because the `8` remaining false escalations tripped strict `max_budget_violations = 0`, alongside Mneme vault closeout (`docs/vault/08-wave-l2-horizon-invariant-escalation-and-del.adoc`) for `#175`.
In [Wave L-r3 (Post-Exhaustion Escalation Calibration & Clean `0`-Violation `ADVANCE`)](docs/RESULTS.md#wave-l-r3-post-exhaustion-escalation-calibration-and-clean-0-violation-advance-epistemic-v2-sssm-20261125-round-3-2026-11-26) (Pre-Run Freeze `816d3a9a`, Pre-Eval Freeze `a8d88086`, `OnixResearch/environment-lab @ 40d1793`, 2-host verified custody on `linux-host-b` + `gb10-node-1`): omitting cumulative `[bytes=...][retract=...]` prompt counters (`horizon_invariant_prompt = true`), doubling pure-binary short TRAIN (`N = 256` `train_v2_a` `3–4` step episodes, `908` decisions, `416.16s <= 1,800s` on `gb10-node-2` via `4.76×` Wave M `swarm-cuda`), and selecting **Slot 2 (`af95950c…`, `rank = 9`, `ridge_lambda = 1.0`, `||W||_F = 8.8929`)** via `select_upper_margin_plateau` (`tau_escalate_gap = 0.80`, `tau_query_override = -0.10`) across disjoint `MediumDev` (`5–7` steps, `34/48`, `0` viol, margin `+4.263`) and `DevShift79` (`7–9` steps, `32/48`, `0` viol, margin `+3.260`, TRAIN `255/256`, `CandidateBundle 151e453f…`, `prod-bench` `32/32` A/A `0` flips `0.5026 ms` mean `16/16` `solo_drift = 0.0`) completely eliminated the remaining `8` post-exhaustion false escalations (`19 -> 8 -> 0 / 64`). Evaluated ONCE on fresh blind **`3×` lockbox `envlab-epistemic-foraging-v2-lockbox-v3`** (`N = 96`, `9–12` steps, `2–3` staggered retractions, 2nd replay refused `rc = 1`, `verdict_receipt_sha256 = 317ab6ec…`), `wave_l3_sssm_child` scored **`73/96` (`76.04%` vs `16/96 = 16.67%` `base_parent`, `+57`, `8/8` positive cohorts, `0/8` negative, exact stratified 1-sided `p = 7.097670e-14 << α₃ = 0.005`)**, beating **`blind_commit` (`16/96`, `p = 3.83e-12`)**, **`always_escalate` (`32/96`, `+41`, `8/8` pos `0/8` neg, `p = 4.55e-13`)**, **`dark_room` (`0/96`)**, and **`stale_trap` (`0/96`)**, with **`41/64` fast-solvable, `32/32` escalate-required, `0` budget/escalation violations, `0` Dark-Room/traps/forged claims, `0` retracted leaks across `2,752` live SQLite calls (`736` transitive descendants purged)**; recorded as **`ADVANCE`** (`remaining_alpha = 0.035`, `no_advance_streak = 0/5`, `runs/epistemic-v2-sssm/20261126-epistemic-v2-sssm-r3-eval/`, `tree_sha256 = 7398aa0e…`, `docs/vault/11-wave-l3-post-exhaustion-escalation-calibration.adoc` imported into both Mneme vaults).
In [Wave N (Continual 3-Task Unified Stacking on ONE Shared `multi_root` Matrix, Triple Blind Lockboxes, Zero Forgetting)](docs/RESULTS.md#wave-n-continual-3-task-unified-stacking-binary_unified_2-rank--29-triple-blind-single-use-lockboxes-zero-forgetting-2026-11-26) (Pre-Run Freeze `c20877d4`, Pre-Eval Freeze `c4f7b43a`, `OnixResearch/environment-lab @ 0dcf7ad7`, `0` oracle/`obs_sig`/heuristics/teacher/gradients/VAL reads, `task_id_routing = false`, 2-host verified custody on `linux-host-b` + `gb10-node-1`): folding Task C (`epistemic-foraging-v2` `3×` SSSM) directly into promoted 2-task unified head **`binary_unified_1` (`0ac3ab47…`, `rank = 20`)** via `subspace_uc` while anchoring BOTH Task A TRAIN and Task B TRAIN (**Slot 1 `binary_unified_2` `f5d0ef27…`, `rank = 29 = 20 + 9`, `||W||_F = 203.81`, `CandidateBundle 6e688dca`, `prod-bench` `32/32` A/A `0` flips `0.5011 ms` mean `16/16` `solo_drift = 0.0`**, `649.63s <= 1,800s` on `gb10-node-2`) improved Task A TRAIN (`153 -> 154/176`, `0` solo flips), improved Task B TRAIN (`119 -> 122/128`), and solved Task C (`209/256` TRAIN, `26/48` `MediumDev`, `31/48` `DevShift79`, `0` viol, `tau_escalate_gap = 0.50`). Evaluated simultaneously across **THREE fresh blind single-use external lockboxes** (`expected: {}`, `0` forged claims, `rc = 1` 2nd replay refused on ALL 3), the exact same `f5d0ef27…` matrix scored (1) **Task A `envlab-nontrivial-lockbox-v5` (`N = 192`, `configs/weight_compiler_exclusions_v67.json` `17,662` IDs):** **`164/192` (`85.42%` vs parent `165/192`, `-1`, `p = 1.80e-13` vs `rules`, `p = 6.99e-13` vs `apr`, exact `143->143/192` `0/0` solo)**, (2) **Task B `envlab-epistemic-foraging-lockbox-v4` (`N = 96`):** **`92/96` (`95.83%` vs parent `91/96`, `+1`, `+68/-0` vs `blind_commit` `p = 3.39e-21`, `0` viol)**, AND (3) **Task C `3×` `envlab-epistemic-foraging-v2-lockbox-v4` (`N = 96`, `9–12` steps):** **`16 -> 58/96` (`60.42%`, `+42`, `8/8` positive cohorts, `p = 1.37e-7 << α₂ = 0.005`, `32/32` esc, `26/64` fast, `+26/-0` vs `always_escalate` `p = 1.49e-8`, `0` viol/Dark-Room/traps/leaks across `2,726` SQLite calls)** (`ADVANCE`, `remaining_alpha = 0.04`, `runs/continual-multitask/20261126-continual-multitask-r2-eval/`, `tree_sha256 = 924f0b71…`, `docs/vault/12-wave-n-three-task-continual-unified-stacking.adoc` imported into both Mneme vaults).
The selected production bundle remains unchanged
([execution boundaries](docs/RESULTS.md#spark-continuation-input-refusal-and-fresh-cohort-recovery-2026-11-13),
[fusion calibration and refusal](docs/RESULTS.md#real-train-fusion-calibration-and-pre-evaluation-runtime-refusal-issue-43-2026-11-13)).

**Teacher flywheel round 2 (2026-09-28): no new selected checkpoint.** Five
fresh real-model collection groups and 6,438 Sol+djev-labelled views fed a
guarded training run. Every trained step failed closed-loop/replay selection;
the selected bundle is byte-identical to round 1. In 56 real-model ablation
runs, adding case memory prematurely completed incomplete tasks and reduced
suite-v2 multi-comm from 7/8 to 0/8 correct root tasks. Sensorium also did
not pass the no-regression gate. Neither is enabled by default. See
[RESULTS § Teacher flywheel round 2](docs/RESULTS.md#teacher-flywheel-round-2-2026-09-28)
and [EVALUATION § Sensorium and case-memory ablations](docs/EVALUATION.md#sensorium-and-case-memory-ablations).

**Failure-focused follow-up: still no new selected policy.** Reconstructed
round-2 step 100 raises teacher-view accuracy 0.255 → 0.776 while dropping
held-out closed-loop success 0.609 → 0.313. A train-only correction used 45
learner-visited, counterfactual-oracle views (also read by GPT-6-sol for
diagnosis) and replay-anchored updates. All four corrected checkpoints failed
the unchanged closed-loop and/or replay guard. The selected bundle remains
byte-identical to round 1; no failed checkpoint or case-memory augmentation
is deployed. On four fixed plus four cases from two new seeds per family, that
unchanged real-model policy solves 1/8 flat multi-agent, 0/8 hierarchical and
0/8 dynamic-growth episodes; the deterministic rule-table reference solves
8/8 in each. No corrected checkpoint was eligible for a runtime comparison.
See [RESULTS § Round-2 failure-focused correction](docs/RESULTS.md#round-2-failure-focused-correction-2026-09-28).

**Opt-in search/liveness correction; not a new bundle.** A margin fitted on
181 train-pool initial-policy states changes only missing-fact
`search_local` scores when `wait`/`defer` would win. The unchanged bundle
plus a SHA-pinned sidecar passes the existing aggregate replay/closed-loop
selection: validation success 0.617 → 0.734. Its multi-agent slice,
however, falls 0.547 → 0.516 while single-agent rises 0.688 → 0.953.
On matched real flat suites, multi-agent completion is 1/8 → 0/8 and
single-agent 6/8 → 8/8; hierarchical and dynamic-growth completion
remain 0/8, with dynamic-growth timeouts increasing 4 → 6.
The sidecar is not enabled by default; aggregate validation and these
runtime outcomes do not establish a cooperative improvement. See
[RESULTS § Initial-policy search/liveness calibration](docs/RESULTS.md#initial-policy-searchliveness-calibration-2026-09-28).

**Hierarchical runtime now completes the matched test suite (2026-09-29).**
With the original selected bundle unchanged and the optional calibration
off, source-side dependency checks, bounded coordinator/lookup deferral and
guards against premature `complete` raise matched hierarchical success
from 0/8 (all timed out) to **8/8** (zero timeouts, invalid actions or
unresolved requests). This is a runtime protocol/candidate-set result,
**not** a newly trained policy; `defer` still accounts for 38% of decisions
and other cooperative conditions have not been remeasured here. The
failing-before/passing-after regressions and all five outcome-labelled
trace runs are described in [RESULTS § Source-bound coordination and worker
progress](docs/RESULTS.md#source-bound-coordination-and-worker-progress-2026-09-29).

**Cooperative DAgger, RSI `rsi7`–`rsi9` and native G1j (2026-10-01 to 10-08):
nothing promoted.** The cooperative DAgger lineage never certified a cohort,
so no learner was trained, and a frozen TRAIN-only diagnostic found no
learned cooperative advantage for the selected bundle. `rsi7` ended in a
quality NO_GO and `rsi8` was invalidated; `rsi9` passed FIT and CHECK and
raised fresh matched heldout delegated-root correct choices 3/28 → 12/28,
without promotion. The native G1j CPU path matches upstream logits but runs
at about 0.98 tokens/s and is library-only. The selected bundle
(`runs/coord/r2/best/bundle`) is unchanged; details under
[Known limitations](#known-limitations).

**Message-loss recovery (2026-10-16): runtime protocol, measured on deterministic-test, spot-checked with real models.**
Lost requests are detected by an ack timeout, lost replies by a `Result` missing its
Finding or a finished peer's status reply, retried requests reuse evidence already found,
nested coordinators keep their parent's request alive while they recover, and
corrections are acknowledged and re-sent. Over 300 fault runs (loss, delay, reorder,
partition; flat and coordinator-tree suites; local and loopback) the share of fully
correct episodes rose from 51.0% to 98.3% (mean episode time under faults 5.8 → 2.8 s),
and from 39.7% to 100% on a held-out matrix; fault-free runs send one more `Ack` per
correction (+4% messages). A second pass made recovery fast: timers follow measured round
trips and reply times, idle peers and stalled requests are detected from what peers
advertise, and lost replies are re-asked within a round trip. All 300 fault runs are now
correct, the mean time to a correct answer fell from 3.2 s to 0.9 s (fault-free 0.71 s),
and on held-out 11–25-agent trees from 262/288 correct in 7.5 s to 288/288 in 1.1 s, with
fault-free messages per task 9.85 → 9.98. With real models (hybrid backend, selected
bundle, DGX Sparks) the recovery work changed none of 36 sealed fault-free multi-agent
pairs, and on a 30-run lossy diagnostic it fully solved 24 runs instead of 7 (every
coordinator tree), with no 60 s request timeout (35 before) but more status probes. The
Python worker simulator now mirrors those mechanisms as `rwkv-clm-sim/15`, plus delegated
Findings-before-Result and root fetch-before-complete candidates. `/7` also mirrors the
working-reply fallback from quick-repeat ACK cadence and the bounded first-receipt patience
floor ([CPU evidence](docs/RESULTS.md#simulator-working-peer-cadence-and-patience-2026-10-17)).
`/8` adds completed-lookup response replay, stale settled-source receipts and same-peer
retry retirement ([CPU evidence](docs/RESULTS.md#simulator-completed-lookup-repair-and-receipt-lifecycle-2026-10-17)).
`/9` keeps possibly delivered work useful after a missing Ack, backs off receipt loss per
peer and retires abandoned attempts at owner transitions or alternate-peer assignment
([CPU evidence](docs/RESULTS.md#simulator-unacknowledged-work-lifecycle-and-receipt-backoff-2026-10-17)).
`/10` lets valid ready Finding/EvidenceResponse/Result replies supersede their queued
admission Acks, preserving required correction Acks and ordinary reply loss
([CPU evidence](docs/RESULTS.md#simulator-ready-reply-ack-supersession-2026-10-17)).
`/11` retires completed requests' correction subscriptions on authenticated cancellation,
including queued corrections and in-flight re-checks, without affecting other subscribers
or the completed parent result
([CPU evidence](docs/RESULTS.md#simulator-completed-request-correction-retirement-2026-10-17)).
`/12` lets authenticated older correction receipts settle their identical retry lineage
and shares only still-queued full-body-matching correction Acks. Different revisions
remain independent; light snapshots preserve the associations
([CPU evidence](docs/RESULTS.md#simulator-correction-retry-receipt-lineage-2026-10-17)).
`/13` retires obsolete artifact fetch jobs on cancellation, correction or fact removal,
and checks completion identity before ingesting a result. Same-hash replacement spans
cannot consume an older fetch; kept facts and other tasks retain their live fetches
([CPU evidence](docs/RESULTS.md#simulator-artifact-fetch-ownership-2026-10-17)).
`/14` releases simulated delay, retry-backoff and admission-link waits at an envelope's
expiry plus one millisecond, preserving admission throughout the expiry millisecond,
deadline-less waits, drop precedence and shuffle windows
([CPU evidence](docs/RESULTS.md#simulator-expiry-aware-outbound-queues-2026-10-18)).
`/15` clears a withdrawn send's marker when its obsolete outgoing callback is discarded,
so a later non-overlapping reissue of the same id is admitted normally. Original
withdrawals and unrelated live waits remain protected
([CPU evidence](docs/RESULTS.md#simulator-retired-send-markers-2026-10-18)).
This changes no selected model bundle or historical result; new training data/pools need fresh directories. Typed
coordinator actions and Iroh/Hello timing are not simulated
([RESULTS § Message-loss recovery](docs/RESULTS.md#message-loss-recovery-deterministic-test-2026-10-16)).

A later runtime-only pass retained useful work after missing Acks, retired abandoned
unacked attempts when the policy chose another peer, and let ready replies supersede
queued admission Acks. With measured receipt-loss backoff and Tokio timer precision,
the unchanged 300-fault benchmark improved from **861 to 776 ms** (repeat **773 ms**,
final restored-source check **780 ms**),
all runs correct; clean traffic stayed **9.98 messages/task**. All **636** wider checks
and **96** loaded race checks were correct. Fault traffic increased; that revision still
had a delayed-Ack quiescence defect, addressed by the receipt-lifetime repair below.
These later changes have not been benchmarked with real models or mirrored in simulator `/6`; the result is
runtime/protocol evidence, not a model-quality or real-model speed claim.

A further 28-run segment retained receipt-ordered idle-peer probing, withdrawal-aware
queue waits, and rejection of invalid Ack latency samples. Six retained-source controls
averaged **777.8 ms**, all **1,800/1,800** fault episodes correct. A counterbalanced
12-run comparison rejected a timing tweak that won only **3/6** pairs; its 0.3% aggregate
difference was not an established speedup. The final wider check was **634/636**, not
perfect: loaded traces reproduced the same finite-loss-budget partial-answer boundary
in the baseline and retained runtime. These remain Rust-runtime checks, not new
real-model or simulator-parity evidence.

A subsequent capped follow-up also releases queued waits when an envelope expires.
A public-API executable delivered the next message in about 0.5 s despite a 60 s
admission timeout or 10 s overload backoff. This is a liveness fix, not a speedup:
the fixed 12-run comparison averaged **776 ms control / 777 ms expiry-aware**, with
all 3,600 fault episodes correct. Both builds also passed **54/54** new CLI cases.
Real-model and simulator `/6` evidence is unchanged.

A later capped segment makes artifact fetches observe task cancellation, releasing a
stalled stream or retry sleep without cancelling another task's fetch. Four public-API
cases failed before and passed after the fix. All **139 core tests** passed; the fixed
24-run comparison averaged **776.08 ms control / 775.42 ms fixed**, with **7,200/7,200**
fault episodes correct. This is a cancellation/liveness fix, not a speedup. Both builds
also passed **54/54** fresh CLI cases; real-model and simulator evidence is unchanged.

A follow-up retires fetches when a changed question removes their fact or a Correction
replaces their evidence, without cancelling a kept fact's fetch. Eight public-API cases
failed the quiescence bound before the fix and passed after it, including stalled streams
and retry sleeps. This is a liveness repair, not a new model or speedup result
([RESULTS](docs/RESULTS.md#superseded-artifact-fetch-lifetime-deterministic-test-2026-10-17)).

A correction-receipt lifetime repair preserves earlier identical retry ids and lets those
retries share one still-queued Ack. All four fresh 3-second Ack-delay cases now finish
with correct answers and genuine quiescence in **3.20–3.26 s**, instead of timing out at
20 s after solving every task. Different revisions retain separate receipts; an Ack
that the transport accepted but lost is sent again when another retry arrives. This
is a protocol/liveness repair, not a real-model or simulator `/6` result
([RESULTS](docs/RESULTS.md#delayed-correction-ack-quiescence-deterministic-test-2026-10-17)).

**Document updates survive crashes; publications are versioned (2026-10-22).** A document
update logged just before a crash used to leave the owner uninformed. After restart the
root kept its stale answer and no correction was ever sent. Updates now carry an identity
and stay pending until the owner records them. They are redelivered after a restart, and a
duplicate is recognised and not applied again (10 crash, ordering and fault tests;
[RESULTS](docs/RESULTS.md#durable-document-update-obligations-deterministic-test-2026-10-22)).
A root's report is now bound to its generation and to every document version it read,
including the documents that resolved query placeholders. The report sink validates the
publisher's own documents in the same critical section as the write. A document changed
between the decision and the sink used to yield reports `[42, 43]`; it now yields only
`[43]`. Other agents' documents are fresh as of their holders' corrections. A later
correction retracts the published report, and the next publication names its predecessor.
On the same 168-run suite, either patch alone and both together change no outcome
([RESULTS](docs/RESULTS.md#versioned-report-publication-deterministic-test-2026-10-22)).
These are runtime protocol results on the deterministic-test backend.

**Optimizer-proposal pilot (2026-10-22): stop.** An isolated harness tests OPAL-style
optimizer proposals for the Stage C projection. Each trial runs from a complete
checkpoint inside bubblewrap (no network, secrets or held-out data). A fresh evaluator
scores the committed bytes, rejection rolls back byte-exactly, and every attempt gets a
hash-chained record. Under a protocol frozen beforehand, the best replayed proposal
(AdaBelief) did not beat tuned AdamW on every seed:

- equal updates: −0.4 points [−4.2, +3.4] (selection accuracy, 3 seeds);
- equal wall clock: +2.0 [−3.6, +7.6], where every arm overfits.

Three failing proposals were rejected without leaving state
([RESULTS](docs/RESULTS.md#optimizer-proposal-pilot-cpu-2026-10-22-stop),
[design](docs/TRAINING.md#optimizer-proposal-pilot-issue-3)).

**Headroom probe (2026-10-22): no runtime family left to adopt; Harbor multi-comm still
fails.** A probe frozen before any episode sealed the shipped default against `off` on two
regimes no seal had covered: dynamic growth on deliberately too-small teams, and 16-worker
coordinator trees (11–25 agents). It also reran Harbor. The default solved all 36 sealed
episodes (growth 12/12, w16 24/24), and so did `off` apart from one stall, so the frozen rule
adopted no family. The episodes are slow rather than failing: 23–80 s against the rules
policy's 0.2–1.4 s, because every decision waits for the adapter's single scoring thread.
With the default, Harbor's verifier passed the real-weight solo arm for the first time (`off`
still completes early). Multi-comm still times out. After all five facts are known, the root
defers 57 times, each time over `fetch_evidence` by 5.6–6.0 logits, just beyond the rule's 5.0
margin. The frozen next step is a second, new Harbor task.

The probe also found a cold-start stall. The first episode after an adapter loads in a fresh
workspace stalls while Triton compiles its kernels, and that episode times out. Because seals
start with the baseline, it hit the first baseline episode of every earlier seal and the first
arm of two comparisons, so one recorded gain in each is this artifact. No gate changes
([probe](docs/RESULTS.md#headroom-probe-growth-16-worker-trees-and-harbor-under-the-shipped-default-2026-10-22)).
Seals and served comparisons now warm each adapter on an unmeasured scenario first. A smoke from
empty kernel caches reproduced the stall without the warm-up (120 s timeout, 2,345 kernel files
compiled while measuring) and found none with it (0 stalls in 28 measured episodes, nothing
compiled while measuring)
([warm-up](docs/RESULTS.md#adapter-warm-up-removes-the-cold-start-stall-2026-10-22)).

**Second Harbor task (2026-10-22): solo replicates, multi-comm is unstable.** A new
source-grounded task, `report-publication`, has fetch-retirement's shape with fresh sources.
With the default and warmed adapters, the verifier passed real-weight solo in 2 of 2 trials and
multi-comm in 1 of 2; `off` failed every model arm. Under the rule frozen beforehand, that is
unstable, so more trials on both tasks come before any Harbor claim. In the failed trial the root
deferred 58 times over a request for a missing fact by 5.05–5.22 logits. Every default failure on
Harbor so far is such a stall, with the best acquisition 5.0–6.0 logits below `defer` [exploratory]
([second task](docs/RESULTS.md#second-harbor-task-report-publication-2026-10-22)).

**Harbor trials (2026-10-22): solo is reliable, the cooperative arm rarely passes.** A frozen
rule ran 8 trials per task and mode, on four warmed adapter blocks:

- **Solo:** the default passed the verifier in **16 of 16** trials and `off` in 0 of 16
  (p = 1.7 × 10⁻⁹).
- **Cooperative arm:** the default passed **4 of 16** (fetch-retirement 0 of 8, report-publication
  4 of 8), which the rule rates "rare", exactly at its 0.25 boundary. `off` passed 0 of 16
  (p = 0.0506, no evidence of an effect).
- **Failures:** all 12 default failures are the same stall. The root defers 57–58 times while an
  acquisition the rule counts as actionable sits 5.0–6.0 logits below `defer`, just outside the
  5.0 margin.

The frozen next step is a refit of the progress calibration whose training data includes this
Harbor shape, gated on fresh held-out episodes. The two Harbor tasks are exposed, so they cannot
choose the margin
([trials](docs/RESULTS.md#harbor-trials-solo-reliable-cooperative-rare-2026-10-22)).

**Harbor end-to-end evaluation.** A pinned, isolated Harbor integration runs the
actual Rust swarm as one agent and grades a source-grounded investigation artifact
in a separate, network-disabled verifier. Its four serial controls share task bytes,
time limits and a total node inference scheduling threshold. In solo / no-comm /
communicating / rules order, CPU controls score **1 / 0 / 1 / 1**; the real-weight
hybrid run scores **0 / 0 / 0 / 1**. Solo publishes a partial answer; both multi-agent
model arms time out. Optional Djev fusion is absent, and a recovered ingestion timeout
confounds solo latency. This proves integration, not learned cooperation or speedup
([results](docs/RESULTS.md#harbor-investigation-harness-2026-10-18),
[running Harbor](docs/EVALUATION.md#harbor-source-grounded-investigation)).

**Benchmarks with a frontier proposer (2026-10-27): the chain scores 4/6 on
Terminal-Bench and 1/6 on SWE-bench.** With the runtime's new task environment, a
subscription frontier teacher (`openai-codex/gpt-6-sol`, never reading `solution/`) proposed
one-command steps from the instruction and the shell output; the deterministic rules table
ranked them, the runtime validated and ran the choice, and the tasks' own verifiers graded
the containers. Six Terminal-Bench tasks: **4/6** (regex-log, log-summary-date-ranges,
configure-git-webserver, sqlite-with-gcov); six SWE-bench Verified instances: **1/6**
(`sympy__sympy-11618`, a real `zip_longest` patch that passes FAIL_TO_PASS). Controls: no
proposer **0/6** on both sets, `nop` 0/10 and 0/8 (wider census), the same tasks' gold
solutions 6/6. The campaign found and fixed three of our own runtime defects (a stall loop
that spent ~28 decisions per command step, short-instruction facts that could never be
found, and a proposer that saw only the runtime's 8-observation window). This measures the
runtime and selection chain, **not** the swarm's own proposal competence — the failures are
proposal-strategy failures
([benchmark trials](docs/RESULTS.md#benchmark-trials-the-swarms-chain-with-a-frontier-proposer-on-terminal-bench-and-swe-bench-2026-10-27),
[Harbor terminal trials](docs/HARBOR_TERMINAL.md)).

**Trainable student command author (2026-11-12): integration and persistent learning, not task success.**
The opt-in `proposer=student` loads a revision-bound CPU byte actor in an isolated worker, with bounded
generation, command-author/checkpoint/data attribution and zero live teacher calls. In the frozen owned-task
pilot, training changed parameters and survived fresh-process reload; valid proposals rose from 0/16 to
16/16, but independently verified complete-task success stayed 0/16. Verdict **NO-GO**; defaults unchanged.
The fixed pass-through scorer in this pilot is not a Rust-swarm/Terminal-Bench capability claim
([result](docs/RESULTS.md#trainable-harbor-command-actor-valid-commands-no-complete-task-gain-issue-57-2026-11-12)).

**The whole swarm performing the task (2026-10-28): 5/6 and 4/6 on Terminal-Bench,
4/6 and 3/6 on SWE-bench across two runs — against 4/6 and 4/6 for a cost-matched solo
agent.** The workload is split into one part per agent, so a coordinator plus three workers
each hold a root task, each asks the task environment for its own commands, and the
coordinator's completion depends on the workers' answers (its facts belong to their topics
and it owns no shard). The swarm therefore genuinely performs the task, but it does **not**
yet beat a solo agent with the same ~60-step proposal budget: every difference is one trial
of six. What the campaign does establish: the earlier 1/6 SWE score was a proposal-budget
artifact (1/6 at 25 steps, 4/6 at 60 on the same solo agent), splitting the work across
agents is what made 60 steps per trial affordable, and the multi-agent arm exposed a fourth
runtime defect — once the 8-observation window filled, a rerun of the same command looked
like a replay of the last step and never reached the container; the step number now comes
from a committed command counter
([results](docs/RESULTS.md#benchmark-trials-the-whole-swarm-performing-the-task-priced-against-a-solo-agent-2026-10-28),
[Harbor terminal trials](docs/HARBOR_TERMINAL.md#the-whole-swarm-in-the-container---ak-agentsn)).

**Untrusted text can no longer forge the stream's structure (issue #10, 2026-11-05).** Inserted
text (a teammate's message, a search hit, a read-suffix field) renders each line break as `\n` plus
`"  | "` (text templates v3). Only the templates' own lines start at column 0; tests pin this in the
runtime and in the adapter. The served head still reads role labels through the escape. On fixture
decisions, a forged chat turn inside a teammate's text changes G1j's hybrid choice in 68% of cases
under v2 and 59% under v3 (p = 0.02, not resolved). The same words as plain text change it in 4%. In
the read suffix, v3 removes a forged result line's effect, and in replayed Harbor decisions it changes
6.2% of choices. A live interleaved Harbor arm scored the same under both, 5/6 on every repetition
([measurement](docs/RESULTS.md#outcome-a-forged-g1-turn-moves-the-hybrid-decision-and-v3s-escape-does-not-resolvably-stop-it-2026-11-05)).
Artifacts trained before v3, the shipped bundle included, need `--accept-v2-text-artifacts` to be
served.

**The swarm can act in a task container (2026-10-26).** The runtime gained one candidate
action, `run_command`: a task environment proposes candidate shell commands each step, the
swarm scores and selects among them like any other action, the runtime validates the exact
`(proposal id, command)` pair, and the environment executes it once in the container; the
observation feeds the next step, and the environment's empty list ends the task. Three real
Harbor trials with the task's own solution script as the single proposer (a wiring smoke,
**not** a capability measurement) returned reward 1: `regex-log` and `polyglot-c-py` on
`terminal-bench-sample@2.0`, and `django__django-11265` on `swebench-verified@1.0`, where the
container executed the gold patch through the swarm's chosen command and the verifier printed
`PASSED`. On this host `nop` scores 0/10 and 0/8 there while the tasks' gold solutions score
7/10 and 7/8, which bounds what any later swarm number can mean
([results](docs/RESULTS.md#task-environments-runtime-run_command-and-three-real-harbor-trials-2026-10-26),
[task environments](docs/ARCHITECTURE.md#task-environments-environmentrs-agentrs-policydecisionrs-opt-in),
[Harbor terminal trials](docs/HARBOR_TERMINAL.md)).

**Native action-selection diagnosis.** On three fresh TRAIN cases with the unchanged
selected bundle, limits and no Djev fusion, the real hybrid arms solve the local case
(3/3) but fail both remote cases. Solo and communicating `defer` 61 times to the 120 s
deadline with zero messages; communicating completes a mixed task with two missing facts
after 3 decisions even though `request_information` was offered every time. The rule table
solves 3/3. All 201 decisions bind exactly to captured score vectors (served scores
float32-identical). The existing FIT gates refuse this exposed diagnostic, so no policy
update was made
([results](docs/RESULTS.md#native-train-action-selection-diagnostic-2026-10-1819)).

**Default acquisition calibration.** A train-fitted, bundle-pinned adjustment that
promotes an actionable `search_local`/`request_information`/`fetch_evidence` over
`wait`/`defer` or premature `complete` was fitted on a fresh `/15` Stage D pool. The
paired gate selected it (closed-loop 0.609 → 0.898; both conditions improved; 17 gains /
1 loss), and the corrected A/B on the three TRAIN fixtures cut idle stalls from
**189/198 to 0/20** and solved `mixed-completion/multi-comm` that previously failed.
The ready-root deferral that remained is covered by the one-rule progress calibration
(acquire while unfinished, complete when ready, margin 5.0, closed-loop 0.609 → 0.977):
the same A/B goes from **1/9 to 7/9** hybrid, with only the two no-communication remote
cases failing. The sidecar is **on by default** for the selected bundle: the shipped
report loads only when its `init_bundle_sha256` pins the loaded bundle;
`--liveness-calibration off` (or `LIVENESS_CALIBRATION=off`) restores a clean baseline,
and an explicit path overrides
([acquisition](docs/RESULTS.md#bundle-pinned-acquisition-calibration-2026-10-20),
[progress](docs/RESULTS.md#one-rule-progress-calibration-2026-10-20)).
Since 2026-10-24 the shipped report is `progress-calibration-v4.json` (`fbcf2b2e…`):
`favor_resolvable_progress` at margin 6.0, refitted on a pool that contains the Harbor task
shape (a lead without a shard). On 160 fresh held-out episodes it solves 160 against v3's 159
(1 gain, 0 losses, the gain a `harbor_shape` episode) and a replacement seal against v3 found
no paired difference over 108 pairs
([refit](docs/RESULTS.md#harbor-shape-refit-of-the-shipped-default-2026-10-24)).
Until 2026-10-24 the shipped report was `progress-calibration-v3.json` (`0c12e99b…`):
`favor_resolvable_progress` at the same margin 5.0, which no longer sends a request before the
facts it depends on are known. On 160 fresh held-out multi-agent episodes it solves 159
against v2's 137 (22 gains, 0 losses), and a sealed runtime test against v2 found no paired
difference over 108 pairs (its one recorded gain was a cold-start stall)
([replacement](docs/RESULTS.md#the-shipped-default-moves-to-the-resolvable-rule-2026-10-21)).
A fresh-seed paired validation on six new cases found **7 gains / 0 losses**,
timeouts 6→2 and idle stalls 378→0; one solvable pair remains, a 5.106 score gap just
outside the fitted 5.0 margin
([validation](docs/RESULTS.md#fresh-seed-paired-validation-2026-10-20)).
After making premature completion unconditional on the rule side, a **new** fresh-seed
set gives **8 gains / 0 losses**, all twelve solvable hybrid pairs correct and zero
premature completions, with the pool validation unchanged.
The one-shot sealed test (identical runtime binary, candidate arm carrying only the
pinned calibration) confirms it on 48 fresh matched pairs: **18 gains / 0 losses** once a
cold-start stall is excluded (19 recorded), zero invalid actions, and baseline timeouts 2 → 0
([sealed](docs/RESULTS.md#sealed-liveness-sidecar-test-2026-10-20)).
A second fresh seal through the production default (candidate with no calibration flag,
baseline `off`) gives **12 gains / 0 losses**, all single-agent (13 recorded, one a cold-start
stall)
([production](docs/RESULTS.md#production-default-seal-2026-10-21)).
A third seal covers the regime the earlier two skipped: the same default on
message-loss conditions, with a no-loss control on the identical episodes. Over 36
matched pairs it gives **6 gains / 0 losses** (7 recorded; the control's one baseline failure
was a cold-start stall) — `drop:all:0.2` 6/12 → 12/12 at 61.2 s → 6.3 s mean and
`drop:finding,evidence_response:0.5` 12/12 → 12/12 at 36.0 s → 6.5 s, with zero invalid
actions
([message loss](docs/RESULTS.md#message-loss-seal-of-the-shipped-default-2026-10-21)).
A fourth covers the benchmark's remaining fault labels: over 24 matched pairs the
same default gives **7 gains / 0 losses** (8 recorded, one a cold-start stall) —
`drop:delegate,evidence_request:0.5` 6/11 → 11/11 (34.5 s → 5.6 s, baseline timeouts 2 → 0) and
`peer-down:a1:0..800` 10/12 → 12/12 (22.9 s → 5.1 s)
([message faults](docs/RESULTS.md#message-fault-seal-of-the-shipped-default-2026-10-21)).
DAgger can carry the same sidecar (`DaggerConfig.sidecar`). One real sim/15 round improved held-out
point accuracy 0.571→0.633 but lost one single-agent episode, so the predeclared gate returned NO-GO
and nothing was promoted ([DAgger](docs/RESULTS.md#dagger-with-the-sidecar-2026-10-21)).
Two more rounds on a fresh 160-episode-per-condition pool are also **NO-GO**: with the sidecar,
multi-agent success falls 159→140 of 160, while a no-sidecar twin of the same checkpoints rises from
27 to 50 (single 14→40) — the learner absorbs some liveness but remains far below the sidecar's own
effect ([absorption](docs/RESULTS.md#two-round-sidecar-dagger-and-absorption-2026-10-21)).
Training the same rounds on the learner's own unhelped states removes that regression —
sidecar-assisted multi-agent success stays flat (157→157→158 of 160) instead of falling, and the
unhelped total rises 50→99 — but it is still **NO-GO** because the frozen rule also required +2 in
the served evaluation, where round 0 already sits at 157/160
([unhelped rollouts](docs/RESULTS.md#two-round-dagger-on-unhelped-rollouts-2026-10-21)).

Every output names its backend (`deterministic-test`, `reference`, `hybrid`, as reported by
the backend itself) and its transport (`local-process`, `loopback-network`,
`real-network`). A deterministic-test result says nothing about model quality.

## Architecture

```mermaid
flowchart LR
  subgraph NODE["swarm node (Rust process)"]
    SVC["SwarmHandler<br/>admission, bounded frames"]
    subgraph AG["agent (one per logical agent)"]
      INB["inbox + journal"] --> LOOP["event loop<br/>write-ahead log, apply"]
      LOOP -->|"task view + backend snapshot"| DEC["decision task<br/>candidates → scores"]
      DEC -->|"choice (if not stale)"| LOOP
    end
    ING["ingest batcher<br/>(all agents)"]
    TOOLS["tool executor<br/>search_shard, publish_report<br/>idempotency ledger"]
    ART[("artifact store<br/>shards, content-addressed")]
    OUT["outbound queues<br/>per recipient, retry"]
    SVC --> INB
    LOOP --> ING
    LOOP --> TOOLS --> ART
    LOOP --> OUT
  end
  OUT -- "irpc local channel (same process)<br/>or irpc over Iroh / QUIC, postcard" --> PEER["other nodes"]
  CTL["controller / eval driver"] -- "Control, Subscribe" --> SVC
  ING --> BE{{"InferenceBackend"}}
  DEC --> BE
  BE -->|"deterministic-test"| DT["in-process rules<br/>(no weights)"]
  BE -->|"reference / hybrid"| AD
  subgraph AD["Python adapter (one per host), UDS"]
    FR["RWCL frames<br/>msgpack meta + tensor blob"]
    RW["ONE RWKV-7 model<br/>per-agent state tensors"]
    CLM["ONE Qwen3-8B encoder + CLM heads<br/>action-embedding cache"]
    PROJ["trained hybrid projection<br/>(--projection, Stage C)"]
    COMM["score_communication heads<br/>(Stage D)"]
  end
```

Backends:
- **reference**: CLM scores a bounded text packet (state summary, question and exact
  evidence).
- **hybrid**: RWKV state features pass through a trained projection into CLM's action
  space. It refuses to run without a projection that matches the loaded revisions.
- **deterministic-test**: hash-chain "state" plus a fixed rule table, used for tests and
  runtime measurements.
- **Learned communication** (`--comm-policy learned`): the runtime asks the backend's
  `score_communication` heads for the send gate, message type, recipients and payload
  items, and refuses to start if the backend does not support them. With the adapter this
  requires `--backend hybrid` (the trained heads ship with the Stage D checkpoint).

```
 node A (Rust) ──irpc/Iroh──► node B (Rust)        agents: inbox → log → decide on snapshot
   │ UDS (RWCL, msgpack)          │ UDS                    → validate → execute (send/tool/fetch)
   ▼                              ▼
 adapter: 1×RWKV-7 + 1×Qwen3-8B/CLM, per-agent RWKV states, action cache, [projection]
```

The details are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): protocol v4, limits,
admission, persistence and recovery, payload items and controller semantics. The adapter
wire format is in [docs/MODEL_ADAPTER.md](docs/MODEL_ADAPTER.md).

## Repository

| path | contents |
|---|---|
| `crates/swarm-model` | `InferenceBackend` trait and types, native RWKV-7 G1j CPU/accelerated backend, action catalog, embedding cache, deterministic-test backend, `adapter/` (UDS client) |
| `crates/swarm-cuda` | zero-dependency runtime `libcuda.so.1` / `libnvrtc.so` / `libcublas.so` GPU kernels and resident RWKV-7 / Qwen3 / `Projection.head` / GDN models |
| `crates/swarm-server` | native pure-Rust UDS model server (`swarm-server`) |
| `crates/swarm-core` | protocol + irpc service, limits and bounded framing (`wire.rs`), node, agents, policies, tools, artifacts, persistence, Iroh transport, deployment, driver, eval, bench, scenarios |
| `crates/swarm-cli` | the `swarm` binary |
| `crates/rsi-governance` | campaign statistics, hash-chained event ledger, `CandidateBundle`, custody digests, and `ratchet check --quick` |
| `crates/rsi-sim` | deterministic coordination simulator (`nontrivial_local_vs_remote`, `harbor_shape`), pool filtering, and pure-binary self-rollout verifier |
| `crates/rsi-compiler` | closed-form `f64` ridge/SVD residual compiler, `ResidualHead`, `ProjectionHead`, and opt-in `#163` associative residual |
| `crates/rsi-runner` | `rsi-run` pure-Rust execution, round controller, 3-Spark fleet dispatch, paired-rules VAL, lockbox, sealed eval, and GPU parity runner |
| `crates/rsi-tools` | `rsi-tools` pure-Rust CLI for `ratchet`, `registry`, `campaign-events`, `candidate-bundle`, `campaign-stats`, and custody digests |
| `crates/xtask` | `cargo xtask` workspace automation (`check`, `fmt`, `build-release`, `ratchet`, `parity`, `cuda-bench`, `ckpt-parity`) |
| `configs/` | frozen experiment protocols, campaign ledgers, hash-chained event logs, exclusion manifests (`v1..v63`), example two-node deployment, and `eval/suite-v2` ([configs/README.md](configs/README.md)) |
| `docs/` | design, formats, environment, results (links below) |
| `scripts/` | `remote.sh` (sync/run/jobs on the build/run host), `fetch-models.sh` (pinned model downloads) |
| `models/`, `runs/` | large artifacts and outputs on the build/run host (gitignored) |

## Commands

Build and run on a remote build/run host, chosen with `REMOTE_HOST`. The **DGX Sparks** are in
use now: `export REMOTE_HOST=gb10-node-3` (training, DAgger) or `REMOTE_HOST=gb10-node-2`
(runtime evals). `scripts/remote.sh` also knows **linux-host-a** (its default when `REMOTE_HOST` is
unset; offline from 2026-09-26, back online at a 2026-10-15 probe) and **bonsai**.
From the development machine, `scripts/remote.sh run '<cmd>'` syncs the tree and runs `<cmd>`
in `~/git/rwkv-clm` on that host. Long jobs use `scripts/remote.sh job start <name> --
'<cmd>'`. See [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md). The commands below are written as
run on the host from the repo root inside the zero-Nix Mantle devshell (`mantle shell` or
`mantle direnv`); wrap them in `scripts/remote.sh run 'mantle shell -c bash -c "…"'` from
the development machine.

Build and test:

```sh
mantle eval mantle.ncl >/dev/null             # validate zero-Nix Mantle manifest (or: cargo xtask mantle-check)
mantle shell -c bash -c "cargo fmt --all --check && cargo clippy --all-targets -- -D warnings && cargo test"
cargo build --release -p swarm-cli            # → target/release/swarm
alias swarm=$PWD/target/release/swarm         # used as `swarm` below
```

Progress ratchet: the omp slash command `/ratchet` (`.omp/commands/ratchet.md`) advances the
project one verified notch at a time. `rsi-tools ratchet check --quick` (or `cargo xtask ratchet`)
measures the registry counts, the selected-bundle digests, the docs' anchors, trace ordering, and
the git state against the baselines in `ratchet.json`, which also holds the ledger of done, open,
and blocked items (`cargo xtask ratchet --full` also runs the full Rust workspace test gate).
`/ratchet status` reports without changing anything.

Local demo (all agents in one process, irpc local channels):

```sh
swarm demo local --agents 4                                        # built-in cooperative scenario
swarm demo local --agents 4 --scenario builtin:cooperative-dependent \
  --events-jsonl trace.jsonl --metrics-json metrics.json           # payload dependency chain
```

Two-process demo over Iroh on loopback. It SIGKILLs one node mid-task, restarts it,
recovers from checkpoint plus event log, and completes:

```sh
swarm demo two-process                 # add --no-kill to skip the crash
```

Real two-host run. Keys are generated per host and never committed; peers are named by
`.id` files. Step by step in [configs/README.md](configs/README.md):

```sh
cd configs/two-node && swarm keygen --out keys/n1.key     # likewise n2 / ctl on their hosts
swarm node --config n1.toml                               # host 1
swarm node --config n2.toml                               # host 2
swarm demo controller --config ctl.toml                   # anywhere with keys/ctl.key
swarm bench network --config n1.toml --target n2          # RTT to n2 (with n1's node stopped)
```

Evaluation and benchmarks (see [docs/EVALUATION.md](docs/EVALUATION.md); the exact
measurement commands are in [docs/RESULTS.md](docs/RESULTS.md)):

```sh
swarm eval --suite configs/eval/suite-v2 --transport local \
  --condition multi-comm --condition multi-no-comm --condition single-agent \
  --condition multi-no-payload --out target/eval/suite-v2.jsonl   # + .summary.{json,md}
swarm bench --json bench.json
```

Real models through the runtime. Start the adapter, then point the runtime at its socket.
Adapter flags are from [docs/MODEL_ADAPTER.md §1](docs/MODEL_ADAPTER.md#1-running) and
`python/scripts/run_stage_b.sh`. Model paths come from `models/MANIFEST.tsv`
(`scripts/fetch-models.sh`).

```sh
cd python && uv sync --extra rocm
SOCK=/run/user/$UID/rwkv-clm.sock
uv run --extra rocm python -m rwkv_clm_adapter.server --socket $SOCK --device cuda \
    --memory fla --rwkv-path ../models/hf/fla-hub/RWKV7-G1j-1.5B-20260831 \
    --rwkv-id fla-hub/RWKV7-G1j-1.5B-20260831 --rwkv-revision 1045beb21e5be5cad784a9f47531850586e74015 --rwkv-dtype bf16 \
    --reference clm --encoder-path ../models/hf/Qwen/Qwen3-8B --encoder-revision b968826d9c46dd6066d109eabc6255188de91218 \
    --encoder-dtype bf16 --head-path ../models/hf/Contrastive-LM/CLM-v0.1-8B/CLM_v0.1-8B.pt \
    --head-revision e939398d4556fcd9400c76fa8c5a513202f42b0a --max-tokens 2048 \
    --cache-db ../runs/cache/actions.sqlite &
cd .. && swarm demo local --agents 3 --backend reference --adapter-socket $SOCK \
    --adapter-timeout-s 900 --timeout-ms 600000 --events-jsonl trace.jsonl --metrics-json metrics.json
```

`python/scripts/run_stage_b.sh` runs the adapter-only Stage B example (cold and disk-warm
start). `python/scripts/run_runtime_demo.sh` runs the scenario through the runtime with
`BACKEND=reference`, or with `BACKEND=hybrid PROJECTION=<dir>`; that script uses the
templates the projection was trained with. For adapter tests without weights, use
`--memory deterministic-test --reference deterministic-test`: outputs are then labelled
deterministic-test. Raise `request_timeout_ms` or `--request-timeout-ms` for real-model
peers.

### Training and learning evaluation

Copied from [docs/TRAINING.md](docs/TRAINING.md) (written for linux-host-a, `--extra rocm`; long
runs as detached jobs). On the DGX Sparks use `--extra cuda`; their run plan is in
docs/TRAINING.md ("DGX Spark (GB10, CUDA): environment and run plan").
Everything is trained on synthetic simulator data. Don't run large `cargo build`s while
`prepare` or a Stage D step is loading Qwen3-8B plus RWKV (host RAM).

Stage C, the hybrid projection: generate → prepare → train (hybrid, hybrid+facts) →
bench → evaluate → LoRA smoke. Re-running the same command resumes; `prepare` skips cached
work, and training resumes from `<out>/train/<variant>/latest`. The larger config
(`configs/gen_large.json`, 6000 episodes) uses the same pipeline with
`CONFIG=python/configs/train_large.json` and `OUT=runs/stage_c/large`.

```sh
scripts/remote.sh job start stage-c-smoke -- bash -c 'mantle shell -c bash -c "cd python && \
  uv run --extra rocm python -m rwkv_clm_adapter.train.cli generate --config configs/gen_smoke_runtime.json \
    --out ../runs/stage_c/smoke/episodes.jsonl && cd .. && \
  DATA=runs/stage_c/smoke/episodes.jsonl OUT=runs/stage_c/smoke CONFIG=python/configs/train_smoke.json \
    BENCH_N=100 bash python/scripts/stage_c_pipeline.sh"'
scripts/remote.sh job status stage-c-smoke; scripts/remote.sh job log stage-c-smoke -n 50
scripts/remote.sh fetch runs/stage_c/smoke/eval_test.json runs/stage_c/smoke/
```

Stage D, the communication heads: pool → embed → warm → rl → eval. Steps are OOM-retried
and every step resumes when re-run. New Stage D runs need Stage C data generated with the
current simulator (`rwkv-clm-sim/15`) and a fresh pool/output directory. The `smoke_v5`
commands below describe the historical `/5` run; for new runs first regenerate/retrain
in fresh directories and point `STAGE_C`, the projection and pool paths there. The large
config is `python/configs/stage_d_large.json`; the historical run took about 5–6 h and
can run in pieces.

```sh
scripts/remote.sh job start stage-d-smoke -- bash -c 'mantle shell -c bash -c "\
  STAGE_C=runs/stage_c/smoke_v5 OUT=runs/stage_d/smoke CONFIG=python/configs/stage_d_smoke.json \
  bash python/scripts/stage_d_pipeline.sh"'
scripts/remote.sh job status stage-d-smoke; scripts/remote.sh job log stage-d-smoke -n 50
scripts/remote.sh fetch runs/stage_d/smoke/eval.json runs/stage_d/smoke/
# in-sim evaluation alone (inside python/, `uv run --extra rocm python -m rwkv_clm_adapter.train.cli ...`)
stage-d-eval  --config configs/stage_d_smoke.json --pool ../runs/stage_d/smoke/pool \
  --policy trained=../runs/stage_d/smoke/rl/policy/best --policy warm=../runs/stage_d/smoke/warm/policy/best \
  --projection ../runs/stage_c/smoke_v5/train/hybrid/best --out ../runs/stage_d/smoke/eval.json \
  --device cuda --memory fla --rwkv-path ../models/hf/fla-hub/RWKV7-G1j-1.5B-20260831 --cache-dir ../runs/cache
# serve the result (inside python/): the adapter loads the Stage D dir instead of --projection
uv run --extra rocm python -m rwkv_clm_adapter.server --socket ../runs/stage_d/adapter.sock --device cuda \
  --memory fla --rwkv-path ../models/hf/fla-hub/RWKV7-G1j-1.5B-20260831 --rwkv-id fla-hub/RWKV7-G1j-1.5B-20260831 \
  --rwkv-revision 1045beb21e5be5cad784a9f47531850586e74015 --rwkv-dtype bf16 \
  --reference clm --encoder-path ../models/hf/Qwen/Qwen3-8B --encoder-revision b968826d9c46dd6066d109eabc6255188de91218 \
  --head-path ../models/hf/Contrastive-LM/CLM-v0.1-8B/CLM_v0.1-8B.pt --head-revision e939398d4556fcd9400c76fa8c5a513202f42b0a \
  --packet-template prose_v3 --candidate-template prose_v1 --hybrid-variant hybrid \
  --cache-db ../runs/cache/actions.sqlite --reserve-vram-gb 20 --comm-policy ../runs/stage_d/smoke/rl/policy/best
# learned communication through the Rust runtime (`swarm eval`, 4 suite-v2 scenarios x 5 conditions)
S="configs/eval/suite-v2/random-2026006078-n2.json configs/eval/suite-v2/random-2026006082-n2-dependent.json \
   configs/eval/suite-v2/random-2026006084-n3.json configs/eval/suite-v2/random-2026006087-n3-dependent.json"
P=runs/stage_d/smoke/rl/policy/best
scripts/remote.sh job start rt-hybrid-learned -- bash -c "mantle shell -c bash -c \"BACKEND=hybrid COMM=learned \
  POLICY=$P OUT=runs/stage_d/rt_hybrid_learned TIMEOUT_MS=180000 SUITE='$S' bash python/scripts/run_runtime_eval.sh\""
```

The rules-comm and reference runtime evals (`rt-hybrid-rules`, `rt-reference`), the
single Stage D steps and the CPU fallback (`CPU_SMOKE=1`) are in docs/TRAINING.md.

DAgger, the action policy on its own states: round-0 eval → rounds (learner-driven rollouts,
counterfactual labels at the visited states, aggregation with Stage C, warm-started retraining)
→ closed-loop eval of rules, the Stage C projection and every round. It needs the Stage C v5
run; builds and embeds the Stage D smoke pool if missing; OOM-retried, under the host-memory
guard, resumes when re-run. On the APU host bonsai, follow docs/TRAINING.md "GPU host memory". The CPU fallback and
single steps are in docs/TRAINING.md ("DAgger").

```sh
scripts/remote.sh job start dagger-smoke -- bash -c 'mantle shell -c bash -c "\
  STAGE_C=runs/stage_c/smoke_v5 POOL=runs/stage_d/smoke/pool OUT=runs/dagger/smoke \
  CONFIG=python/configs/dagger_smoke.json bash python/scripts/dagger_pipeline.sh"'
scripts/remote.sh fetch runs/dagger/smoke/eval.json runs/dagger/smoke/
```

## Known limitations

- **Host availability (2026-10-16).** linux-host-a, offline from about 21:15 EDT on 2026-09-26,
  is back online; its surviving outputs (including the Stage C v5 projection once thought
  lost) are now digest-verified on linux-host-b, while the DGX Spark reruns of 2026-09-27 remain
  the reported results (docs/RESULTS.md § Real models through the runtime), and three of its
  job records still say `running` with dead PIDs. Bonsai is back online; its rsi6/rsi7 run
  directories, including the rsi7 FIT weights and candidate bundle, now have verified copies
  on linux-host-b and gb10-node-3 (data/README.md, "October 16 recovery"). DeepSeek was borrowed
  for the 2026-10-16 real-model checks and is resident again on all three Sparks (about
  94 GB GPU each), so Spark GPU work needs a user-authorized borrow
  (docs/ENVIRONMENT.md, DGX Sparks).
- **Shared GPU on linux-host-a.** A system llama.cpp service
  (`llamacpp-server-qwen38-flash-next-linux-host-a.service`, owned by the user) is in a restart
  loop (still on 2026-10-15, 485 restarts since boot) and competes for VRAM and host RAM.
  Model loads are OOM-retried, but timings vary (docs/ENVIRONMENT.md, "Known blockers").
- **DAgger closes only part of the closed-loop gap.** One smoke run (DGX Spark, 3 rounds × 128
  episodes; docs/RESULTS.md § DAgger) took held-out multi-agent success from 0.131 to 0.406 and
  single-agent success from 0.050 to 0.569 at best. The expert rules reach 0.988, and the
  per-round gain is shrinking. Through the Rust runtime (hybrid + rules, 4 suite-v2 scenarios ×
  5 conditions, gb10-node-3) the round-3 head gets 19/40 tasks vs 10/40 with the Stage D head,
  but 0/20 episodes succeed and 19/20 time out, so the gain transfers only at task level.
  Re-measured on four fresh scenarios (2026-10-21, 120 s/60 s, two repetitions) the head still
  timed out in **8/8 episodes** (6/16 tasks) while the unchanged selected bundle without any
  sidecar solved 7/8 (14/16 tasks; its one timeout was a cold-start stall)
  ([results](docs/RESULTS.md#dagger-round-3-head-through-the-runtime-the-sidecar-cannot-apply-2026-10-21)).
  The shipped calibration cannot be borrowed (it pins the selected bundle's scores), but a
  calibration **fitted for that head** now exists and is served through the adapter: margin 6.0
  of the same progress rule moves 32 fresh runtime episodes from **11/32 to 32/32** (17/41 →
  41/41 tasks, 19 → 0 timeouts, 79.6 s → 6.4 s mean) with 21 paired gains and no losses
  ([head calibration](docs/RESULTS.md#liveness-calibration-fitted-for-a-projection-only-head-2026-10-21)).
  It is fitted for this head only and is not a runtime default. On the next 32 untouched test
  scenarios that corrected head is at parity with the shipped default: **32/32** episodes and
  43/43 tasks with zero timeouts at 4.4 s mean, against the bundle's 31/32 and 42/43 at 7.5 s,
  whose one timeout was a cold-start stall, so the arms tie on every other scenario
  ([comparison](docs/RESULTS.md#corrected-head-at-parity-with-the-shipped-default-2026-10-21)).
  The same recipe, without retuning, transfers to a second head — the unhelped-rollout DAgger
  round-2 projection: 5/32 → **32/32** episodes (27 gains, no losses) and parity with the
  shipped default
  ([transfer](docs/RESULTS.md#the-head-calibration-recipe-transfers-to-a-second-head-2026-10-21)).
  `python/scripts/head_calibration.sh` now runs that recipe end to end. Its first run repaired
  the sidecar-rollout DAgger head in the runtime: 2/32 → **32/32**, with parity. In simulated
  multi-agent validation, that head stays weaker than the unhelped-rollout head (25/32 vs
  32/32, exploratory)
  ([third head](docs/RESULTS.md#third-head-the-sidecar-rollout-dagger-head-under-its-own-rule-2026-10-21)).
  Those failures were the progress rule's own defect. It promotes requests whose needed facts
  are still unknown, and such requests use up their retry attempts. `favor_resolvable_progress`
  holds those requests. Across three heads' held-out multi-agent episodes (128 each) it
  solves 32 more and 1 fewer (p < 10⁻⁵), and head 3 then matches head 2
  ([resolvable rule](docs/RESULTS.md#a-progress-rule-that-holds-unresolved-requests-2026-10-21)).
  The shipped default now uses it: on 160 fresh multi-agent episodes, 137 → 159 solved against
  the old default, and no loss in a 108-pair sealed runtime test
  ([replacement](docs/RESULTS.md#the-shipped-default-moves-to-the-resolvable-rule-2026-10-21)).
  Re-evaluated with it, the two-round sidecar DAgger loses no multi-agent episodes (round 2
  159/160, was 140). A two-episode single-agent loss remains, so that line stays closed
  ([re-evaluation](docs/RESULTS.md#sidecar-dagger-under-the-corrected-rule-2026-10-21)).
  Larger rounds and the large config are untested; the selected-learner train-only
  continuation probe below was tested but did not pass validation.
- **Only smoke configs are trained.** The large Stage C and Stage D configs have not been
  run.
- **Seals through 2026-10-22 started cold.** In a fresh workspace the first episode after an
  adapter loads stalled while Triton compiled its kernels, and it timed out. Seals start with the
  baseline, so every seal through 2026-10-22 recorded one artifact gain, and two comparisons
  lost one bundle episode; no gate changed
  ([cold-start stall](docs/RESULTS.md#headroom-probe-growth-16-worker-trees-and-harbor-under-the-shipped-default-2026-10-22)).
  Seals and served comparisons now warm each adapter first
  ([warm-up](docs/RESULTS.md#adapter-warm-up-removes-the-cold-start-stall-2026-10-22)); other
  `run_runtime_eval.sh` callers opt in with `WARMUP_SUITE`.
- **Cooperative success needed the delegated-findings fix; single-agent needed the liveness
  default.** The 2026-09-29 sealed check took hierarchical and flat conditions from 0/12 to
  12/12 but left cooperative multi-comm at 0/12
  ([results](docs/RESULTS.md#sealed-one-time-paired-runtime-source-check-2026-09-29)).
  On fresh sealed seeds (2026-10-16) the M1 fix `916c4e4` took cooperative multi-comm from
  1/12 to 11/12 episodes (10 paired gains, no loss); the root-worker fetch guard changed no
  outcome on a second seal. Single-agent solved 1–7 of 12 across seals, with paired
  differences between arms that cannot affect it, so without the calibration it is noisy and weak
  ([results](docs/RESULTS.md#sealed-real-model-checks-of-the-delegated-findings-fix-and-the-root-worker-fetch-guard-2026-10-16)).
  With the shipped default it solved 12/12 in the production-default seal, and Harbor's solo arm
  passed its verifier on 2026-10-22.
- **The selected-learner pairwise candidate was rejected.** Its paired val mean
  root-correct fraction moved 0.546875→0.578125 over 32 multi-agent UIDs, a net
  one-UID gain below the predeclared two-UID minimum; the original bundle remains
  selected. See [the train continuation and one-shot val](docs/RESULTS.md#selected-learner-paired-train-continuation-and-fixed-pairwise-fit).
- **Independent-topology RSI round 3 remains NO-GO.** On 192 further TRAIN UIDs,
  100/104 learner-visited points had stable batch-16/solo action-root labels;
  the fixed candidate improved UID-disjoint TRAIN check 4→7. On 64 *new*
  VAL UIDs, multi-agent mean root-correct fraction rose
  0.515625→0.578125 (5 paired UID gains, no losses), but matched
  single-agent root-correct fraction regressed 0.609375→0.6015625
  despite one gain and one loss, violating its predeclared zero-loss
  veto. The `rsi3-val-*` pool is selection-only; do not train on its
  outcomes or reuse them to select another checkpoint. The original
  bundle/fusion remains selected, with no rejected Rust run.
  [Measured evidence](docs/RESULTS.md#independent-topology-rsi-round-3-fresh-validation-no-go-2026-09-30).
- **RSI round 4 stopped at its frozen TRAIN diagnostic.** The original
  selected learner reproduced all 256 original TRAIN single-agent episodes
  and all 512 selected decisions from exact World/RWKV states. Its first
  16-UID batch-16/solo counterfactual diagnostic had **0 stable UIDs**
  against a predeclared minimum of 8: 31/32 native score vectors drifted
  beyond the fixed tolerance, and 4/32 native roots differed. No checkpoint
  was fitted, the independent `rsi4-val-*` pool was not evaluated, and no
  candidate was promoted or run through Rust. The original bundle/fusion
  remains selected. [TRAIN-only evidence](docs/RESULTS.md#rsi-round-4-frozen-single-agent-train-diagnostic-no-go-2026-09-30).
- **Cooperative DAgger (`coop_dagger_20261001`) trained nothing.** v4 stopped on a
  certification integrity failure (the Python recipe mirror did not reproduce the locked
  binary's scenario). v6 and v7 stopped in certification on identity mismatches, before any
  quality outcome was read. v8's final `certify` returned a terminal cohort `INVALID`. No
  certified manifests, learner FIT, CHECK/VAL/TEST gate or promotion exist.
  [Evidence](docs/RESULTS.md#cooperative-dagger-v4-terminal-certification-failure-no-v5-l1).
- **No learned cooperative advantage, even on TRAIN.** A frozen v7 diagnostic of the
  selected bundle (six TRAIN sources, rule communication) found multi-comm failing the remote
  `t1` root on all four cooperative sources, as no-comm does; flat solves both hierarchy
  sources too. This is a within-TRAIN NO-GO, not a heldout claim.
  [TRAIN-only evidence](docs/RESULTS.md#separate-frozen-v7-selected-bundle-six-case-train-only-diagnostic-no-go).
  The 503/504/506 remote-`t1` failures trace to a runtime bug: a delegated `complete` sent
  its `Result` without the Findings. It is fixed in `916c4e4`, with a deterministic-test
  regression. 505 is a separate root-completion choice (M2), now guarded in `21ed87d` at the
  user's request. With real models on fresh sealed seeds, the fix took cooperative
  multi-comm from 1/12 to 11/12 episodes; the guard changed no outcome.
  [Diagnosis and fix](docs/RESULTS.md#delegated-complete-dropped-its-findings-train-only-diagnosis-and-runtime-fix-2026-10-15).
- **RSI `rsi7`–`rsi9`: no promotion.** `rsi7`'s Fresh64
  v8/r2 completed as a quality NO_GO: delegated multi root mean 0.3828125 → 0.4140625
  (+1/32, below the required 2/32; 6 paired gains, 4 losses), matched solo unchanged.
  [`rsi7`](docs/RESULTS.md#bonsai-rsi7-v8r2-same-frozen-fresh64-terminal-paired-quality-no_go-2026-10-08).
  `rsi8` is invalid: CHECK text was read before FIT freeze.
  [`rsi8`](docs/RESULTS.md#separate-spark-cuda-train-invalidated-by-its-own-check-text-embargo-rsi8-tag-run-2026-10-06).
  `rsi9` passed FIT and its one TRAIN CHECK; on a fresh matched heldout, delegated-root
  correct choices rose 3/28 → 12/28 with zero regressions. Its preregistered whole-episode
  Fresh64 gate (2026-10-16) is a quality NO_GO: multi root mean 0.328 → 0.477 with 10
  paired gains but one paired loss, where the gate allows none; single-agent unchanged.
  Nothing was promoted; the selected bundle (`runs/coord/r2/best/bundle`) is unchanged.
  [`rsi9`](docs/RESULTS.md#separate-spark-cuda-one-time-train-check-and-fresh-matched-heldout-rsi9-tag-2026-10-0607).
  [`rsi9` Fresh64](docs/RESULTS.md#rsi9-whole-episode-fresh64-gate-on-gb10-node-3-paired-quality-no_go-2026-10-16).
- **Native G1j is library-only.** `NativeG1jClefBackend` matches upstream FP32 logits on CPU
  (cosine 1.0, same top-1) but ingests at about 0.98 tokens/s against a 32 tokens/s gate; the
  CLI cannot select it.
  [Measured parity and speed](docs/MODEL_ADAPTER.md#native-admission-and-parity-boundary-not-a-cli-backend).
- **Self-learning regressed the swarm policy.** The noble run (one smoke config) lost closed-loop
  and runtime competence despite replay; its evaluated bundle was the last round, not the best
  (docs/RESULTS.md § Self-learning hybrid).
- **djev is stopped.** djev's `dgemma` container (DiffusionGemma NVFP4, about 22–30 GiB
  resident) on gb10-node-3 was stopped at 02:21:53 UTC on 2026-10-05 so DeepSeek could be
  restored. It is preserved, not removed, and must not be auto-resumed while DeepSeek
  remains resident (docs/ENVIRONMENT.md, DGX Sparks). When it ran, it shared e442 with at
  most two of our adapters (or one training process), each capped by `GPU_BUDGET_GB`
  under a 12 GiB memguard. Concurrent-run latencies are not comparable to isolated runs,
  and djev reads are not bit-reproducible under load.
- **Historical teacher labels came from subscription models, not outcomes.** Sol (bulk) and Opus (≤ 10%
  adjudication) labelled views through omp on subscriptions only, behind a quota gate. In the
  earlier bulk run, only 607 of 8,655 labels were two-teacher `agree`, biased against djev
  (djev disagreements were adjudicated first). Round 2 added 6,438 Sol+djev-labelled
  views without Opus adjudication; its selected checkpoint remains the prior bundle.
  The current weight-programming experiment uses Astra only; historical Opus use is not
  authorization for new calls.
- **No outcome-labelled real data.** Training and in-sim evaluation use simulator episodes plus
  real prompts from XiaomiMiMo/MiMo-V2.6-RL-oss (Apache-2.0) for task routing. The routing
  labels come from dataset metadata (the task's domain), not from outcomes. Real responses
  labelled by a verifier are still absent: for music, only a 66-response generation probe exists
  (docs/RESULTS.md, MiMo section).
- **Latent messages are opt-in, and have shown no gain in the swarm** (`--latent-k`;
  docs/ARCHITECTURE.md "Latent messages"). A one-hop probe at 1.5B (docs/RESULTS.md "Latent
  messages between agents") measured two kinds of construction:
  - The training-free constructions carry no usable information: the best scores 0.198 against
    0.146 without a latent, p = 0.27, with chance at 0.125.
  - A learned map (adapter `--latent-mode learned --latent-map`) carries it. Maps trained at
    k = 16 do so about half the time: 0.479 for the closed-form map and 0.510 for the trained one.
    The documented construction, a map trained at k = 2, scores 0.792 at 50 ms a compose.
    Stating the fact as text scores 1.000.
  In the live swarm, latents did no harm, but they brought no gain:
  - Every arm solves both suites, so success could not rise.
  - On fresh scenarios, real latents added decisions (+1.2 per run, p = 2.4e-5), and so did
    random rows of the same norm. The real latents did not save decisions against those random
    rows (p = 0.063).
  - Measured as wall time against no latent, the k = 2 map costs 1.15×, at 50 ms per compose.
    The k = 4 map cost 1.36× and the k = 16 map 2.02×.
  - A latent also has no fading text to stand in for. A fact stated as text still scores 1.000
    after 512 unrelated events (about 13,000 tokens), while the latent's information fades within
    32 events (0.792 to 0.281).
- **No discovery or relays.** Peers are dialed at configured direct addresses. There is
  no address lookup, and Iroh relays are off.

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): decisions, protocol, transport, persistence, CLI and configuration
- [docs/SCENARIO_FORMAT.md](docs/SCENARIO_FORMAT.md): scenario JSON (tasks, facts, needs, events)
- [docs/TRACE_FORMAT.md](docs/TRACE_FORMAT.md): exported JSONL traces (ingest stream, decision records)
- [docs/EVALUATION.md](docs/EVALUATION.md): eval harness, conditions, ablations, records
- [docs/RESULTS.md](docs/RESULTS.md): measured numbers with labels
- [docs/MODEL_NOTES.md](docs/MODEL_NOTES.md): CLM and RWKV-7 findings, backend design
- [docs/MODEL_ADAPTER.md](docs/MODEL_ADAPTER.md): adapter process, frame format, ops
- [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md): DGX Sparks, linux-host-a, bonsai, `scripts/remote.sh`, toolchains, models
- [configs/README.md](configs/README.md): example deployment and fixed eval suite
