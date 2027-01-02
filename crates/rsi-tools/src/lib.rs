//! Pure-Rust tooling and zero-teacher weight-compiler math ported from Python:
//! - [`custody`]: bit-for-bit `registry.py` parallel tree digests, `registry.jsonl` status, and safe artifact freeze validation.
//! - [`ablation`]: Student-t95 (`df = n - 1`), 5-arm causal ablation matrix (`#100`), and shared-pool root-to-tip lineage evaluator (`#115`).
//! - [`gate`]: Option A Compounding RSI Gate evaluating 5 clauses across 8x24 VAL cohorts with Student-t95 and SHA-256 receipts.
//! - [`planning`]: strict typed planning contract & hyphenated task ID parser (`#135`) plus typed Plan IR validation.
//! - [`safetensors`]: dependency-free `safetensors` v1 reader/writer with SHA-256 verification.
//! - [`projection`]: native `float32`/`float64` `Projection.head` forward pass & checkpoint verification.
//! - [`gdn`]: pure-Rust Gated DeltaNet recurrent state working-memory & multi-agent packed-read verification.
//! - [`qp`]: zero-teacher (`optimizer_updates = 0`, `teacher_calls = 0`) `float64` orthonormal nullspace projection,
//!   Cholesky whitening, and FISTA box-constrained dual QP solver with adaptive restart and exact trust-region bisection.
//! - [`trace`]: causal ordering, monotonic per-agent timestamps, and paired baseline-vs-candidate trace diff audits.
//! - [`round`]: pure-Rust zero-teacher weight-compiler round orchestrator (`RoundConfig`, `RoundReport`, candidate sweep, Option A gate).
//! - [`domain_router`]: prompt-only DEV-fitted TF-IDF + optional SplitMix64 Engram n-gram domain specialist router with SHA-256 tamper seal.
//! - [`lora_surgery`]: dependency-free `f64` thin-QR/Jacobi low-rank SVD and Sinkhorn-Knopp Birkhoff polytope LoRA consolidation.
//! - [`iroh_ca_cli`]: pure-Rust content-addressed deterministic eval memoization (`ca-memo`) and Bao/Iroh-verified P2P adapter sync (`ca-sync`).
//! - [`lab_bridge`]: pure-Rust Data Lab lineage/archetype-survival exporter, `mneme.lab-run.v1` wave bundler, and cross-wave Albi summary emitter.

pub mod ablation;
pub mod compiler;
pub mod counterfactual;
pub mod custody;
pub mod domain_router;
pub mod gate;
pub mod gdn;
pub mod iroh_ca_cli;
pub mod lab_bridge;
pub mod lora_surgery;
pub mod noble_gate_shell;
pub mod parity_cli;
pub mod planning;
pub mod projection;
pub mod qp;
pub mod ratchet;
pub mod round;
pub mod safetensors;
pub mod strategy;
pub mod trace;
pub mod vjp;
pub mod world;
