//! Offline optimisation of the djev coordination program with DSRs (`dspy-rs`), exporting djev templates
//! that `python/src/rwkv_clm_adapter/djev.py` applies exactly. docs/TRAINING.md, "Self-improving djev
//! program (DSRs)".
//!
//! - [`djev`]: the `/v1/systemone` decision request, byte-identical to the Python builder; templates.
//! - [`shim`]: the two LM clients (djev reads, the omp subscription bridge) as loopback
//!   OpenAI-compatible endpoints for DSRs.
//! - [`program`]: `Predict<Coordinate>` (situation -> action letter).
//! - [`data`]: dataset rows, metric (oracle opt with feedback), evaluation report.

pub mod data;
pub mod djev;
pub mod program;
pub mod shim;
