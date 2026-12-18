//! Error types for the pure-Rust closed-form residual compiler (`rsi-compiler`).

use thiserror::Error;

/// Unified error type for `rsi-compiler`, preserving Python `editgate.contracts.Refused` semantics.
#[derive(Debug, Error)]
pub enum CompilerError {
    /// Deterministic contract / precondition / invariant refusal (mirrors Python `Refused`).
    #[error("refused: {0}")]
    Refused(String),

    /// Filesystem I/O failure.
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    /// JSON serialization / deserialization failure.
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),

    /// SafeTensors parsing / encoding failure.
    #[error("safetensors error: {0}")]
    SafeTensors(String),

    /// Numerical linear algebra failure.
    #[error("math error: {0}")]
    Math(String),
}

impl CompilerError {
    pub fn refused(msg: impl Into<String>) -> Self {
        Self::Refused(msg.into())
    }
}

pub type Result<T> = std::result::Result<T, CompilerError>;
