#![forbid(unsafe_code)]

//! Reusable Wave Harness Foundation (Standardization #1, #3, and #4).
//!
//! Provides the shared benchmark abstraction, strict two-file EVAL custody split,
//! and pre-review executable preregistration manifest validator so future waves
//! (`W8`, `W9`, ...) can plug in a minimal benchmark implementation instead of
//! duplicating runner and custody boilerplate:
//!
//! - [`WaveBenchmark`]: minimal per-wave benchmark trait (`Task`, `VerifyOutcome`,
//!   deterministic split generation, prompt builder, and candidate verifier).
//! - [`WaveSplitCustody`]: canonical split-pool metadata and SHA-256 summary struct.
//! - [`custody`]: strict two-file EVAL custody split (`stage2c_summary.json` strictly
//!   aggregate-only + `stage2c_sealed_rows.json` hash-linked by SHA-256 and basename).
//! - [`validator`]: generic pre-review executable manifest validator verifying anchor
//!   receipts, budget arithmetic, split salt uniqueness, token cap invariants, and
//!   precedence-to-rules bijections.

pub mod custody;
pub mod validator;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

pub use custody::{
    FORBIDDEN_SUMMARY_KEYS, TwoFileEvalCustodyReceipt, check_value_has_no_forbidden_keys,
    verify_two_file_eval_custody, write_two_file_eval_receipt,
};
pub use validator::{
    AnchorReceiptCheck, BudgetSanityCheck, PrecedenceBijectionCheck,
    STANDARD_SLEEP_CONSOLIDATION_WORKER_CAP_SECS, SaltUniquenessCheck, TokenCapCheck,
    ValidationIssue, ValidationSeverity, WaveSpecValidationReport, validate_wave_spec_file,
    validate_wave_spec_value,
};

/// Minimal per-wave benchmark surface shared across RSI consolidation waves.
///
/// Future waves (`W8`, `W9`, ...) implement only this small trait rather than
/// duplicating discovery, consolidation, custody, or verification harness logic.
pub trait WaveBenchmark: Sync {
    /// Concrete benchmark task representation.
    type Task: Clone + Send + Sync;
    /// Concrete verification outcome produced by [`WaveBenchmark::verify_candidate`].
    type VerifyOutcome: Clone + Send + Sync;

    /// Canonical benchmark name (e.g. `"RustCore-8-v3"`).
    fn benchmark_name(&self) -> &str;

    /// Deterministically generate a named split (`dev_smoke`, `calib_64`, `dev_train`, `eval_fresh`, ...)
    /// from `(seed_base, salt)`.
    fn generate_split(
        &self,
        split_name: &str,
        seed_base: u64,
        salt: &str,
    ) -> Result<Vec<Self::Task>>;

    /// Return the unique stable task identifier.
    fn task_id(task: &Self::Task) -> &str;

    /// Return the task's family/stratum identifier (e.g. `"F01"`).
    fn task_family(task: &Self::Task) -> &str;

    /// Render the canonical prompt for `task` with the required model `suffix`.
    fn build_prompt(&self, task: &Self::Task, suffix: &str) -> String;

    /// Verify a candidate model output against `task` using `rustc_bin` (or equivalent tool).
    fn verify_candidate(
        &self,
        task: &Self::Task,
        raw_output: &str,
        rustc_bin: &str,
    ) -> Self::VerifyOutcome;
}

/// Aggregate-only split custody summary recorded in stage receipts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WaveSplitCustody {
    pub benchmark_name: String,
    pub split_name: String,
    pub seed_base: u64,
    pub salt: String,
    pub task_count: usize,
    pub family_counts: BTreeMap<String, usize>,
    pub pool_sha256: String,
}

/// Lowercase hex SHA-256 digest of raw bytes.
pub fn sha256_bytes_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    format!("{:x}", hasher.finalize())
}

/// Lowercase hex SHA-256 digest of a file on disk.
pub fn sha256_file_hex(path: &Path) -> Result<String> {
    let bytes = fs::read(path)
        .with_context(|| format!("failed to read file for sha256: {}", path.display()))?;
    Ok(sha256_bytes_hex(&bytes))
}

/// Canonical SHA-256 digest over `(task_id, task_family, rendered_prompt)` for an ordered split.
pub fn hash_wave_split<B: WaveBenchmark>(
    bench: &B,
    tasks: &[B::Task],
    prompt_suffix: &str,
) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bench.benchmark_name().as_bytes());
    hasher.update(b"\n");
    for task in tasks {
        hasher.update(B::task_id(task).as_bytes());
        hasher.update(b"\x00");
        hasher.update(B::task_family(task).as_bytes());
        hasher.update(b"\x00");
        hasher.update(bench.build_prompt(task, prompt_suffix).as_bytes());
        hasher.update(b"\n");
    }
    format!("{:x}", hasher.finalize())
}

/// Build an aggregate-only [`WaveSplitCustody`] record for a generated task split.
pub fn summarize_wave_split<B: WaveBenchmark>(
    bench: &B,
    split_name: &str,
    seed_base: u64,
    salt: &str,
    tasks: &[B::Task],
    prompt_suffix: &str,
) -> WaveSplitCustody {
    let mut family_counts = BTreeMap::new();
    for task in tasks {
        *family_counts
            .entry(B::task_family(task).to_string())
            .or_insert(0) += 1;
    }
    WaveSplitCustody {
        benchmark_name: bench.benchmark_name().to_string(),
        split_name: split_name.to_string(),
        seed_base,
        salt: salt.to_string(),
        task_count: tasks.len(),
        family_counts,
        pool_sha256: hash_wave_split(bench, tasks, prompt_suffix),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, Clone)]
    struct DummyTask {
        id: String,
        family: String,
        body: String,
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    struct DummyOutcome {
        passed: bool,
    }

    struct DummyBenchmark;

    impl WaveBenchmark for DummyBenchmark {
        type Task = DummyTask;
        type VerifyOutcome = DummyOutcome;

        fn benchmark_name(&self) -> &str {
            "DummyWaveBench-v1"
        }

        fn generate_split(
            &self,
            split_name: &str,
            seed_base: u64,
            salt: &str,
        ) -> Result<Vec<Self::Task>> {
            Ok(vec![
                DummyTask {
                    id: format!("{split_name}_f01_000"),
                    family: "F01".to_string(),
                    body: format!("seed={seed_base} salt={salt} task=0"),
                },
                DummyTask {
                    id: format!("{split_name}_f02_001"),
                    family: "F02".to_string(),
                    body: format!("seed={seed_base} salt={salt} task=1"),
                },
            ])
        }

        fn task_id(task: &Self::Task) -> &str {
            &task.id
        }

        fn task_family(task: &Self::Task) -> &str {
            &task.family
        }

        fn build_prompt(&self, task: &Self::Task, suffix: &str) -> String {
            format!("Task {}: {}\n{suffix}", task.id, task.body)
        }

        fn verify_candidate(
            &self,
            task: &Self::Task,
            raw_output: &str,
            _rustc_bin: &str,
        ) -> Self::VerifyOutcome {
            DummyOutcome {
                passed: raw_output.contains(&task.id),
            }
        }
    }

    #[test]
    fn test_wave_benchmark_trait_and_split_custody() {
        let bench = DummyBenchmark;
        let tasks = bench
            .generate_split("dev_smoke", 20261209, "salt_a")
            .expect("split generation succeeds");
        assert_eq!(tasks.len(), 2);
        assert_eq!(DummyBenchmark::task_id(&tasks[0]), "dev_smoke_f01_000");
        assert_eq!(DummyBenchmark::task_family(&tasks[1]), "F02");

        let outcome = bench.verify_candidate(&tasks[0], "dev_smoke_f01_000 ok", "rustc");
        assert!(outcome.passed);

        let custody_a = summarize_wave_split(&bench, "dev_smoke", 20261209, "salt_a", &tasks, "");
        let custody_b = summarize_wave_split(&bench, "dev_smoke", 20261209, "salt_a", &tasks, "");
        assert_eq!(custody_a, custody_b);
        assert_eq!(custody_a.task_count, 2);
        assert_eq!(custody_a.family_counts.get("F01"), Some(&1));
        assert_eq!(custody_a.family_counts.get("F02"), Some(&1));
        assert_eq!(custody_a.pool_sha256.len(), 64);

        let tasks_other_salt = bench
            .generate_split("dev_smoke", 20261209, "salt_b")
            .expect("second split generation succeeds");
        let custody_other = summarize_wave_split(
            &bench,
            "dev_smoke",
            20261209,
            "salt_b",
            &tasks_other_salt,
            "",
        );
        assert_ne!(custody_a.pool_sha256, custody_other.pool_sha256);
    }
}
