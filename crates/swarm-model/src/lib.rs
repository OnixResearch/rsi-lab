//! Inference abstraction for the swarm runtime.
//!
//! Backends: `reference` and `hybrid` are served by the Python model adapter (Rust client
//! lives in `adapter`, added by the models workstream); `deterministic-test` is implemented
//! here and contains no ML. The source-bound native G1j/Clef backend is
//! exposed as a library, not selected by the CLI before closed-loop gates.

pub mod adapter;
pub mod backend;
pub mod cache;
pub mod catalog;
pub mod clef;
pub mod deterministic;
pub mod rwkv7_backend;
pub mod rwkv7_cpu;
pub mod rwkv7_recurrent;
pub mod rwkv7_tokenizer;
pub mod rwkv7_weights;
pub mod sharded;
pub mod stream_text;
pub mod types;

/// Re-exported so backend implementations use the same macro version as the trait.
pub use async_trait::async_trait;
pub use backend::{InferenceBackend, ModelError, ModelResult, check_checkpoint_compat};
pub use cache::{ActionEmbeddingCache, CacheStats};
pub use deterministic::DeterministicTestBackend;
pub use rwkv7_backend::NativeG1jClefBackend;
pub use sharded::{RebalanceConfig, ShardedBackend};
pub use stream_text::{
    CONTINUATION, escape_lines, escape_quoted, escaped_len, render_ingest_event,
    render_read_suffix, rendered_ingest_bytes,
};
pub use types::*;
