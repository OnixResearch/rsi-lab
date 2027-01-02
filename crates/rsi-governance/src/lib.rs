//! Pure-Rust RSI Governance crate (Stage 1 of the Pure-Rust `rsi-lab` migration):
//! - [`stats`]: Exact paired McNemar, stratified exact convolution, CMH, Holm-Bonferroni,
//!   Lan-DeMets alpha spending, LORD++ online FDR, `CampaignLedger`, O'Brien-Fleming bounds,
//!   `plan_val_power`, and `TrainValTracker` (`< 1e-12` parity with `editgate/campaign_stats.py`).
//! - [`events`]: Bit-for-bit hash-chained `CampaignEventRecorder`, `verify_event_chain`,
//!   and enforced `STOP`/`CLOSED` preflight guard (`assert_campaign_open`, matching
//!   `editgate/campaign_events.py`).
//! - [`bundle`]: Non-mutating `CandidateBundle` (`read_bundle`, `derive_candidate`,
//!   `verify_candidate`, enforcing `1 <= rank <= 64` and never mutating `runs/coord/r2/best/bundle`).
//! - [`custody`]: Parallel tree digests (`rayon`), `registry_status`, and `registry_verify_local`
//!   (matching `python/scripts/registry.py`).
//! - [`ratchet`]: Pure-Rust `ratchet check --quick` matching `python/scripts/ratchet.py`.
//! - [`godel_corpus`]: Unison-style `#t` / `#eq` content-addressed 3-tier formal + statistical
//!   Gödel corpus store, frozen pre-eval Merkle snapshot verifier, TCB revision manifest,
//!   pluggable `noble-lang` Spec §12 upgrade traits, and concurrent swarm hash-memoization.

pub mod bundle;
pub mod custody;
pub mod derive_world_gate;
pub mod events;
pub mod godel_corpus;
pub mod parity_arena_gate;
pub mod ratchet;
pub mod stats;
