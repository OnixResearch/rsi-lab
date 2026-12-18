#![forbid(unsafe_code)]

//! Strict Two-File EVAL Custody Split (Standardization #3).
//!
//! Enforces physical separation between:
//! - Aggregate-only summary receipts (`stage2c_summary.json`), which are safe for
//!   reporting, auditing, and vault archival and MUST NEVER contain per-task EVAL rows,
//!   raw token IDs, verifier trace details, or host-local absolute paths.
//! - Sealed raw row payloads (`stage2c_sealed_rows.json`), hash-linked from the
//!   summary via `"sealed_rows_sha256"` and basename-only `"sealed_rows_file"`.

use super::sha256_bytes_hex;
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fs;
use std::path::{Component, Path};

/// Raw-row and per-task detail keys that MUST NEVER appear anywhere inside an
/// aggregate EVAL summary JSON (top-level or nested at any depth).
pub const FORBIDDEN_SUMMARY_KEYS: &[&str] = &[
    "eval_rows",
    "per_task_rows",
    "raw_token_ids",
    "verify_detail",
    "g0_eval_rows",
    "g1_eval_rows",
    "task_eval_rows",
    "arm_eval_rows",
    "sealed_rows",
    "raw_output",
    "raw_outputs",
    "candidate_code",
    "verified_fenced_solution",
    "hidden_test_body",
    "public_test_body",
];

/// Cryptographic receipt returned by [`write_two_file_eval_receipt`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TwoFileEvalCustodyReceipt {
    pub summary_file: String,
    pub summary_sha256: String,
    pub sealed_rows_file: String,
    pub sealed_rows_sha256: String,
}

fn is_forbidden_summary_key(key: &str) -> bool {
    let lower = key.to_ascii_lowercase();
    FORBIDDEN_SUMMARY_KEYS.iter().any(|&f| lower == f)
}

fn scan_for_forbidden_keys(value: &Value, path: &str) -> Result<()> {
    match value {
        Value::Object(map) => {
            for (k, v) in map {
                let child_path = if path.is_empty() {
                    k.clone()
                } else {
                    format!("{path}.{k}")
                };
                if is_forbidden_summary_key(k) {
                    bail!(
                        "EVAL_CUSTODY_VIOLATION: forbidden raw-row key `{k}` found in aggregate summary at `{child_path}`"
                    );
                }
                scan_for_forbidden_keys(v, &child_path)?;
            }
            Ok(())
        }
        Value::Array(items) => {
            for (idx, item) in items.iter().enumerate() {
                let child_path = format!("{path}[{idx}]");
                scan_for_forbidden_keys(item, &child_path)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

/// Recursively verifies that `value` contains zero forbidden raw-row keys at any depth.
pub fn check_value_has_no_forbidden_keys(value: &Value) -> Result<()> {
    scan_for_forbidden_keys(value, "")
}

fn is_valid_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn validate_basename_only(name: &str) -> Result<()> {
    if name.is_empty() {
        bail!("EVAL_CUSTODY_VIOLATION: sealed_rows_file must be non-empty");
    }
    if name.contains('/') || name.contains('\\') {
        bail!(
            "EVAL_CUSTODY_VIOLATION: sealed_rows_file `{name}` must be a basename only (no path separators or host-local absolute paths)"
        );
    }
    let mut comps = Path::new(name).components();
    match (comps.next(), comps.next()) {
        (Some(Component::Normal(_)), None) => Ok(()),
        _ => bail!(
            "EVAL_CUSTODY_VIOLATION: sealed_rows_file `{name}` must be a single normal filename component"
        ),
    }
}

fn extract_utf8_basename(path: &Path, label: &str) -> Result<String> {
    let file_name = path.file_name().and_then(|s| s.to_str()).ok_or_else(|| {
        anyhow::anyhow!("{label} `{}` has no valid UTF-8 basename", path.display())
    })?;
    validate_basename_only(file_name)?;
    Ok(file_name.to_string())
}

fn serialize_pretty_json(value: &Value) -> Result<Vec<u8>> {
    let mut bytes = serde_json::to_vec_pretty(value)?;
    bytes.push(b'\n');
    Ok(bytes)
}

/// Write a strict two-file EVAL custody pair (`stage2c_summary.json` + `stage2c_sealed_rows.json`).
///
/// 1. Hard-rejects `summary_value` (writing ZERO files) if it is not a JSON object or if any
///    forbidden raw-row key (`"eval_rows"`, `"per_task_rows"`, `"raw_token_ids"`, `"verify_detail"`,
///    etc.) appears anywhere inside `summary_value` (including arbitrarily nested objects/arrays).
/// 2. Writes `sealed_rows_value` to `sealed_rows_path` and computes its exact SHA-256 hex digest.
/// 3. Injects `"sealed_rows_sha256"` and basename-only `"sealed_rows_file"` (zero host-local
///    absolute paths) into `summary_value`, then writes `summary_path`.
pub fn write_two_file_eval_receipt(
    summary_path: &Path,
    sealed_rows_path: &Path,
    mut summary_value: Value,
    sealed_rows_value: Value,
) -> Result<TwoFileEvalCustodyReceipt> {
    if !summary_value.is_object() {
        bail!("EVAL_CUSTODY_VIOLATION: summary_value must be a JSON object");
    }
    // Fail-closed BEFORE touching disk so rejected summaries never leave orphan sealed files.
    check_value_has_no_forbidden_keys(&summary_value)?;

    let summary_basename = extract_utf8_basename(summary_path, "summary_path")?;
    let sealed_basename = extract_utf8_basename(sealed_rows_path, "sealed_rows_path")?;

    if let Some(parent) = sealed_rows_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).with_context(|| {
            format!(
                "failed to create parent directory for sealed rows: {}",
                parent.display()
            )
        })?;
    }
    if let Some(parent) = summary_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).with_context(|| {
            format!(
                "failed to create parent directory for summary: {}",
                parent.display()
            )
        })?;
    }

    let sealed_bytes = serialize_pretty_json(&sealed_rows_value)
        .context("failed to serialize sealed_rows_value")?;
    let sealed_rows_sha256 = sha256_bytes_hex(&sealed_bytes);
    fs::write(sealed_rows_path, &sealed_bytes).with_context(|| {
        format!(
            "failed to write sealed rows file {}",
            sealed_rows_path.display()
        )
    })?;

    if let Some(obj) = summary_value.as_object_mut() {
        obj.insert(
            "sealed_rows_file".to_string(),
            Value::String(sealed_basename.clone()),
        );
        obj.insert(
            "sealed_rows_sha256".to_string(),
            Value::String(sealed_rows_sha256.clone()),
        );
    }

    // Defensive post-injection invariant check.
    check_value_has_no_forbidden_keys(&summary_value)?;

    let summary_bytes =
        serialize_pretty_json(&summary_value).context("failed to serialize summary_value")?;
    let summary_sha256 = sha256_bytes_hex(&summary_bytes);
    fs::write(summary_path, &summary_bytes)
        .with_context(|| format!("failed to write summary file {}", summary_path.display()))?;

    Ok(TwoFileEvalCustodyReceipt {
        summary_file: summary_basename,
        summary_sha256,
        sealed_rows_file: sealed_basename,
        sealed_rows_sha256,
    })
}

/// Verify an existing two-file EVAL custody pair on disk:
/// - `summary_path` parses as a JSON object with ZERO forbidden raw-row keys at any depth.
/// - `summary["sealed_rows_file"]` is basename-only (zero host-local absolute paths) and
///   matches `sealed_rows_path.file_name()`.
/// - `summary["sealed_rows_sha256"]` is a valid 64-hex SHA-256 matching the exact raw bytes
///   of `sealed_rows_path` (which must also parse as valid JSON).
pub fn verify_two_file_eval_custody(summary_path: &Path, sealed_rows_path: &Path) -> Result<()> {
    let summary_raw = fs::read(summary_path).with_context(|| {
        format!(
            "EVAL_CUSTODY_VIOLATION: failed to read summary file {}",
            summary_path.display()
        )
    })?;
    let summary_value: Value = serde_json::from_slice(&summary_raw).with_context(|| {
        format!(
            "EVAL_CUSTODY_VIOLATION: invalid JSON in summary file {}",
            summary_path.display()
        )
    })?;
    let Some(summary_obj) = summary_value.as_object() else {
        bail!(
            "EVAL_CUSTODY_VIOLATION: summary file {} must contain a top-level JSON object",
            summary_path.display()
        );
    };

    check_value_has_no_forbidden_keys(&summary_value)?;

    let declared_file = summary_obj
        .get("sealed_rows_file")
        .and_then(Value::as_str)
        .ok_or_else(|| {
            anyhow::anyhow!(
                "EVAL_CUSTODY_VIOLATION: summary {} missing string field `sealed_rows_file`",
                summary_path.display()
            )
        })?;
    validate_basename_only(declared_file)?;

    let expected_basename = extract_utf8_basename(sealed_rows_path, "sealed_rows_path")?;
    if declared_file != expected_basename {
        bail!(
            "EVAL_CUSTODY_VIOLATION: sealed_rows_file mismatch (summary declares `{declared_file}`, actual basename is `{expected_basename}`)"
        );
    }

    let declared_sha = summary_obj
        .get("sealed_rows_sha256")
        .and_then(Value::as_str)
        .ok_or_else(|| {
            anyhow::anyhow!(
                "EVAL_CUSTODY_VIOLATION: summary {} missing string field `sealed_rows_sha256`",
                summary_path.display()
            )
        })?;
    if !is_valid_sha256_hex(declared_sha) {
        bail!(
            "EVAL_CUSTODY_VIOLATION: summary {} has malformed `sealed_rows_sha256` (`{declared_sha}`)",
            summary_path.display()
        );
    }

    let sealed_raw = fs::read(sealed_rows_path).with_context(|| {
        format!(
            "EVAL_CUSTODY_VIOLATION: failed to read sealed rows file {}",
            sealed_rows_path.display()
        )
    })?;
    let _: Value = serde_json::from_slice(&sealed_raw).with_context(|| {
        format!(
            "EVAL_CUSTODY_VIOLATION: invalid JSON in sealed rows file {}",
            sealed_rows_path.display()
        )
    })?;

    let actual_sha = sha256_bytes_hex(&sealed_raw);
    if actual_sha != declared_sha {
        bail!(
            "EVAL_CUSTODY_VIOLATION: sealed_rows_sha256 mismatch (declared `{declared_sha}`, actual `{actual_sha}`)"
        );
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static TEST_DIR_COUNTER: AtomicUsize = AtomicUsize::new(0);

    struct TempTestDir {
        path: PathBuf,
    }

    impl TempTestDir {
        fn new(label: &str) -> Self {
            let n = TEST_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "rsi_wave_harness_custody_{}_{}_{}",
                label,
                std::process::id(),
                n
            ));
            fs::create_dir_all(&path).expect("create temp test dir");
            Self { path }
        }
    }

    impl Drop for TempTestDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    #[test]
    fn test_two_file_eval_custody_round_trip_and_verify() {
        let dir = TempTestDir::new("roundtrip");
        let summary_path = dir.path.join("stage2c_summary.json");
        let sealed_path = dir.path.join("stage2c_sealed_rows.json");

        let summary = json!({
            "format": "rwkv-clm-wave-w8-stage2c-summary/1",
            "run_validity": "VALID",
            "scientific_verdict": "ADVANCE_CANDIDATE",
            "aggregates": {
                "arm_1_solved": 90,
                "arm_2_solved": 112,
                "net_gain": 22
            }
        });
        let sealed_rows = json!({
            "format": "rwkv-clm-wave-w8-stage2c-sealed-rows/1",
            "eval_rows": [
                {
                    "task_id": "w8_eval_000",
                    "passed": true,
                    "raw_token_ids": [1, 2, 3],
                    "verify_detail": "ok"
                }
            ]
        });

        let receipt =
            write_two_file_eval_receipt(&summary_path, &sealed_path, summary, sealed_rows)
                .expect("clean aggregate summary + sealed rows should write cleanly");

        assert_eq!(receipt.summary_file, "stage2c_summary.json");
        assert_eq!(receipt.sealed_rows_file, "stage2c_sealed_rows.json");
        assert_eq!(receipt.sealed_rows_sha256.len(), 64);

        let written_summary: Value =
            serde_json::from_slice(&fs::read(&summary_path).expect("read written summary"))
                .expect("parse written summary");
        assert_eq!(
            written_summary["sealed_rows_file"].as_str(),
            Some("stage2c_sealed_rows.json")
        );
        assert!(
            !written_summary["sealed_rows_file"]
                .as_str()
                .unwrap()
                .contains('/'),
            "sealed_rows_file must be basename only"
        );
        assert_eq!(
            written_summary["sealed_rows_sha256"].as_str(),
            Some(receipt.sealed_rows_sha256.as_str())
        );

        verify_two_file_eval_custody(&summary_path, &sealed_path)
            .expect("custody verification must pass on untouched pair");

        // Tampering with sealed rows breaks SHA-256 verification.
        let mut tampered = fs::read(&sealed_path).expect("read sealed");
        tampered.push(b' ');
        fs::write(&sealed_path, tampered).expect("write tampered sealed");
        let err = verify_two_file_eval_custody(&summary_path, &sealed_path)
            .expect_err("tampered sealed rows must fail SHA-256 verification");
        assert!(err.to_string().contains("sealed_rows_sha256 mismatch"));
    }

    #[test]
    fn test_forbidden_keys_in_summary_are_hard_rejected() {
        let dir = TempTestDir::new("reject");
        let summary_path = dir.path.join("stage2c_summary.json");
        let sealed_path = dir.path.join("stage2c_sealed_rows.json");

        // 1. Top-level `eval_rows` rejected without touching disk.
        let bad_top = json!({
            "run_validity": "VALID",
            "eval_rows": [{"task_id": "t0"}]
        });
        let err_top = write_two_file_eval_receipt(&summary_path, &sealed_path, bad_top, json!([]))
            .expect_err("top-level eval_rows must be rejected");
        assert!(err_top.to_string().contains("eval_rows"));
        assert!(!summary_path.exists());
        assert!(!sealed_path.exists());

        // 2. Deeply nested `verify_detail` inside object -> array -> object rejected.
        let bad_nested_verify = json!({
            "run_validity": "VALID",
            "arms": {
                "arm_2": {
                    "samples": [
                        {"family": "F01", "verify_detail": "leaked stderr"}
                    ]
                }
            }
        });
        let err_nested =
            write_two_file_eval_receipt(&summary_path, &sealed_path, bad_nested_verify, json!([]))
                .expect_err("nested verify_detail must be rejected");
        assert!(err_nested.to_string().contains("verify_detail"));
        assert!(
            err_nested
                .to_string()
                .contains("arms.arm_2.samples[0].verify_detail")
        );
        assert!(!summary_path.exists());
        assert!(!sealed_path.exists());

        // 3. Nested `per_task_rows` and `raw_token_ids` also hard-rejected.
        for forbidden_key in ["per_task_rows", "raw_token_ids"] {
            let mut inner = serde_json::Map::new();
            inner.insert(forbidden_key.to_string(), json!([1, 2, 3]));
            let payload = json!({"nested": Value::Object(inner)});
            let err = check_value_has_no_forbidden_keys(&payload)
                .expect_err("forbidden key must be rejected");
            assert!(err.to_string().contains(forbidden_key));
        }
    }

    #[test]
    fn test_verify_rejects_absolute_path_and_posthoc_forbidden_key() {
        let dir = TempTestDir::new("verify_reject");
        let summary_path = dir.path.join("stage2c_summary.json");
        let sealed_path = dir.path.join("stage2c_sealed_rows.json");

        let sealed_bytes = b"{\"rows\":[]}\n";
        fs::write(&sealed_path, sealed_bytes).expect("write sealed");
        let sha = sha256_bytes_hex(sealed_bytes);

        // Absolute path in `sealed_rows_file` must fail verification.
        let abs_summary = json!({
            "sealed_rows_file": sealed_path.display().to_string(),
            "sealed_rows_sha256": sha
        });
        fs::write(
            &summary_path,
            serde_json::to_vec_pretty(&abs_summary).unwrap(),
        )
        .expect("write abs summary");
        let err_abs = verify_two_file_eval_custody(&summary_path, &sealed_path)
            .expect_err("absolute path in sealed_rows_file must be rejected");
        assert!(err_abs.to_string().contains("basename only"));

        // Post-hoc injected forbidden key in summary on disk must fail verification.
        let leaked_summary = json!({
            "sealed_rows_file": "stage2c_sealed_rows.json",
            "sealed_rows_sha256": sha,
            "diagnostics": {"verify_detail": "oops"}
        });
        fs::write(
            &summary_path,
            serde_json::to_vec_pretty(&leaked_summary).unwrap(),
        )
        .expect("write leaked summary");
        let err_leak = verify_two_file_eval_custody(&summary_path, &sealed_path)
            .expect_err("post-hoc forbidden key in summary must be rejected");
        assert!(err_leak.to_string().contains("verify_detail"));
    }
}
