#![forbid(unsafe_code)]

//! Pre-Review Executable Preregistration Manifest Validator (Standardization #4).
//!
//! Generically validates any wave preregistration JSON manifest (Sprint 22 W6,
//! Sprint 23 W7 Rev 5/Rev 6, and future W8/W9+ waves) BEFORE spending adversarial
//! review or GPU budget:
//!
//! 1. **Empirical anchor receipts:** every `artifact` + `sha256` pair inside
//!    `empirical_anchor_receipts` exists under `repo_root` and matches bit-for-bit.
//! 2. **Budget arithmetic sanity:** `wave_cumulative_dev_worker_cap_secs_lte <= 7200.0`
//!    (or explicitly flagged if prospectively amended), `wave_cumulative_val_worker_cap_secs_lte <= 7200.0`,
//!    `dev_total_projected_worker_secs <= dev_cap`, and launch-gate projections `<= cap`.
//! 3. **Split salt uniqueness:** all `benchmark.split_salts` values are pairwise distinct
//!    and have zero overlap with `benchmark.excluded_probe_salts`.
//! 4. **Token cap invariant:** `max_prompt_tokens_lte + max_answer_tokens <= max_train_seq_len`
//!    (preventing silent sample drops).
//! 5. **Precedence-to-rules bijective consistency:** `verdict_architecture.run_validity_precedence`
//!    matches `run_validity_rules` 1-to-1 and `verdict_architecture.scientific_verdict_precedence`
//!    matches `scientific_verdict_rules` 1-to-1 (with fallback to legacy single-tier
//!    `verdict_precedence` <-> `verdict_rules`).

use super::{sha256_bytes_hex, sha256_file_hex};
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Component, Path};

/// Standard Sprint 22+ `sleep_consolidation` cumulative worker-second cap per DEV or VAL meter
/// (`AGENTS.md` §1).
pub const STANDARD_SLEEP_CONSOLIDATION_WORKER_CAP_SECS: f64 = 7200.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ValidationSeverity {
    Error,
    Warning,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ValidationIssue {
    pub check: String,
    pub severity: ValidationSeverity,
    pub message: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnchorReceiptCheck {
    pub entry_path: String,
    pub artifact: String,
    pub expected_sha256: String,
    pub actual_sha256: Option<String>,
    pub exists: bool,
    pub matched: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BudgetSanityCheck {
    pub dev_cap_secs: Option<f64>,
    pub val_cap_secs: Option<f64>,
    pub dev_cap_within_standard_7200: bool,
    pub val_cap_within_standard_7200: bool,
    pub dev_projected_secs: Option<f64>,
    pub val_projected_secs: Option<f64>,
    pub dev_launch_gate_secs: Option<f64>,
    pub val_launch_gate_secs: Option<f64>,
    pub passed: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SaltUniquenessCheck {
    pub active_salt_count: usize,
    pub excluded_probe_salt_count: usize,
    pub duplicate_active_salts: Vec<String>,
    pub overlapping_probe_salts: Vec<String>,
    pub passed: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenCapCheck {
    pub max_prompt_tokens_lte: Option<u64>,
    pub max_answer_tokens: Option<u64>,
    pub max_ref_tokens_lte: Option<u64>,
    pub max_train_seq_len: Option<u64>,
    pub prompt_plus_answer: Option<u64>,
    pub headroom_tokens: Option<i64>,
    pub passed: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrecedenceBijectionCheck {
    pub scope: String,
    pub precedence_count: usize,
    pub rules_count: usize,
    pub duplicate_precedence_keys: Vec<String>,
    pub missing_in_rules: Vec<String>,
    pub extra_in_rules: Vec<String>,
    pub passed: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WaveSpecValidationReport {
    pub spec_file: String,
    pub spec_sha256: String,
    pub format: Option<String>,
    pub wave_id: Option<String>,
    pub passed: bool,
    pub error_count: usize,
    pub warning_count: usize,
    pub anchor_receipts: Vec<AnchorReceiptCheck>,
    pub budget_sanity: BudgetSanityCheck,
    pub salt_uniqueness: SaltUniquenessCheck,
    pub token_caps: TokenCapCheck,
    pub precedence_bijections: Vec<PrecedenceBijectionCheck>,
    pub errors: Vec<ValidationIssue>,
    pub warnings: Vec<ValidationIssue>,
}

fn push_error(errors: &mut Vec<ValidationIssue>, check: &str, message: impl Into<String>) {
    errors.push(ValidationIssue {
        check: check.to_string(),
        severity: ValidationSeverity::Error,
        message: message.into(),
    });
}

fn push_warning(warnings: &mut Vec<ValidationIssue>, check: &str, message: impl Into<String>) {
    warnings.push(ValidationIssue {
        check: check.to_string(),
        severity: ValidationSeverity::Warning,
        message: message.into(),
    });
}

fn is_valid_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn is_safe_repo_relative_path(raw: &str) -> bool {
    if raw.is_empty() {
        return false;
    }
    let p = Path::new(raw);
    if p.is_absolute() {
        return false;
    }
    p.components().all(|c| {
        !matches!(
            c,
            Component::ParentDir | Component::RootDir | Component::Prefix(_)
        )
    })
}

fn format_spec_file_label(spec_path: &Path, repo_root: &Path) -> String {
    if let Ok(rel) = spec_path.strip_prefix(repo_root) {
        return rel.to_string_lossy().replace('\\', "/");
    }
    spec_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("spec.json")
        .to_string()
}

/// Extract a leading non-negative/signed floating-point number from the start of `s`
/// (stripping optional whitespace and allowing trailing units like `"s"`).
fn parse_leading_number(s: &str) -> Option<f64> {
    let trimmed = s.trim_start();
    let mut end = 0usize;
    let bytes = trimmed.as_bytes();
    if end < bytes.len() && (bytes[end] == b'+' || bytes[end] == b'-') {
        end += 1;
    }
    let mut saw_digit = false;
    let mut saw_dot = false;
    while end < bytes.len() {
        let b = bytes[end];
        if b.is_ascii_digit() {
            saw_digit = true;
            end += 1;
        } else if b == b'.' && !saw_dot {
            saw_dot = true;
            end += 1;
        } else {
            break;
        }
    }
    if !saw_digit {
        return None;
    }
    trimmed[..end].parse::<f64>().ok().filter(|v| v.is_finite())
}

/// Parse `(evaluated_value, optional_upper_bound)` from either a direct JSON number or a
/// human-readable projection formula string such as
/// `"1457.4 + 1.15 * (2265.0 + 2164.0) = 6550.75 <= 7200.0 (649.25s headroom)"`.
fn parse_formula_value_and_bound(value: &Value) -> Option<(f64, Option<f64>)> {
    if let Some(num) = value.as_f64() {
        return num.is_finite().then_some((num, None));
    }
    let text = value.as_str()?;
    let bytes = text.as_bytes();
    let mut eq_idx = None;
    for i in 0..bytes.len() {
        if bytes[i] == b'=' {
            let prev = if i > 0 { Some(bytes[i - 1]) } else { None };
            let next = bytes.get(i + 1).copied();
            let is_compound =
                matches!(prev, Some(b'<' | b'>' | b'!' | b'=')) || matches!(next, Some(b'='));
            if !is_compound {
                eq_idx = Some(i);
            }
        }
    }
    let eq_pos = eq_idx?;
    let rhs_all = &text[eq_pos + 1..];
    let evaluated = parse_leading_number(rhs_all)?;
    let bound = rhs_all
        .find("<=")
        .and_then(|le_pos| parse_leading_number(&rhs_all[le_pos + 2..]));
    Some((evaluated, bound))
}

fn validate_anchor_receipts_recursive(
    value: &Value,
    path: &str,
    repo_root: &Path,
    checks: &mut Vec<AnchorReceiptCheck>,
    errors: &mut Vec<ValidationIssue>,
) {
    match value {
        Value::Object(map) => {
            let has_artifact = map.contains_key("artifact");
            let has_sha = map.contains_key("sha256");
            if has_artifact || has_sha {
                let artifact_opt = map.get("artifact").and_then(Value::as_str);
                let sha_opt = map.get("sha256").and_then(Value::as_str);
                match (artifact_opt, sha_opt) {
                    (Some(artifact), Some(expected_sha)) => {
                        if !is_safe_repo_relative_path(artifact) {
                            push_error(
                                errors,
                                "anchor_receipts",
                                format!(
                                    "{path}: artifact path `{artifact}` must be a safe repo-relative path"
                                ),
                            );
                            checks.push(AnchorReceiptCheck {
                                entry_path: path.to_string(),
                                artifact: artifact.to_string(),
                                expected_sha256: expected_sha.to_string(),
                                actual_sha256: None,
                                exists: false,
                                matched: false,
                            });
                        } else {
                            let full_path = repo_root.join(artifact);
                            let exists = full_path.is_file();
                            if !is_valid_sha256_hex(expected_sha) {
                                push_error(
                                    errors,
                                    "anchor_receipts",
                                    format!(
                                        "{path}: declared sha256 `{expected_sha}` is not valid 64-char lowercase hex"
                                    ),
                                );
                            }
                            if !exists {
                                push_error(
                                    errors,
                                    "anchor_receipts",
                                    format!(
                                        "{path}: declared anchor artifact `{artifact}` does not exist under repo root"
                                    ),
                                );
                                checks.push(AnchorReceiptCheck {
                                    entry_path: path.to_string(),
                                    artifact: artifact.to_string(),
                                    expected_sha256: expected_sha.to_string(),
                                    actual_sha256: None,
                                    exists: false,
                                    matched: false,
                                });
                            } else {
                                match sha256_file_hex(&full_path) {
                                    Ok(actual_sha) => {
                                        let matched = is_valid_sha256_hex(expected_sha)
                                            && actual_sha == expected_sha;
                                        if !matched {
                                            push_error(
                                                errors,
                                                "anchor_receipts",
                                                format!(
                                                    "{path}: sha256 mismatch for `{artifact}` (declared `{expected_sha}`, actual `{actual_sha}`)"
                                                ),
                                            );
                                        }
                                        checks.push(AnchorReceiptCheck {
                                            entry_path: path.to_string(),
                                            artifact: artifact.to_string(),
                                            expected_sha256: expected_sha.to_string(),
                                            actual_sha256: Some(actual_sha),
                                            exists: true,
                                            matched,
                                        });
                                    }
                                    Err(err) => {
                                        push_error(
                                            errors,
                                            "anchor_receipts",
                                            format!("{path}: failed to hash `{artifact}`: {err}"),
                                        );
                                        checks.push(AnchorReceiptCheck {
                                            entry_path: path.to_string(),
                                            artifact: artifact.to_string(),
                                            expected_sha256: expected_sha.to_string(),
                                            actual_sha256: None,
                                            exists: true,
                                            matched: false,
                                        });
                                    }
                                }
                            }
                        }
                    }
                    _ => {
                        push_error(
                            errors,
                            "anchor_receipts",
                            format!(
                                "{path}: anchor receipt entry must provide string fields for both `artifact` and `sha256`"
                            ),
                        );
                    }
                }
            }
            for (k, v) in map {
                if k == "artifact" || k == "sha256" {
                    continue;
                }
                let child = if path.is_empty() {
                    k.clone()
                } else {
                    format!("{path}.{k}")
                };
                validate_anchor_receipts_recursive(v, &child, repo_root, checks, errors);
            }
        }
        Value::Array(items) => {
            for (idx, item) in items.iter().enumerate() {
                let child = format!("{path}[{idx}]");
                validate_anchor_receipts_recursive(item, &child, repo_root, checks, errors);
            }
        }
        _ => {}
    }
}

fn validate_budgets(
    root: &Value,
    errors: &mut Vec<ValidationIssue>,
    warnings: &mut Vec<ValidationIssue>,
) -> BudgetSanityCheck {
    let err_start = errors.len();
    let Some(budgets) = root.get("budgets").and_then(Value::as_object) else {
        push_error(
            errors,
            "budget_sanity",
            "missing top-level `budgets` object",
        );
        return BudgetSanityCheck {
            dev_cap_secs: None,
            val_cap_secs: None,
            dev_cap_within_standard_7200: false,
            val_cap_within_standard_7200: false,
            dev_projected_secs: None,
            val_projected_secs: None,
            dev_launch_gate_secs: None,
            val_launch_gate_secs: None,
            passed: false,
        };
    };

    let has_prospective_cap_amendment = budgets
        .get("prospective_cap_amendment")
        .or_else(|| budgets.get("cap_amendment_note"))
        .and_then(Value::as_str)
        .is_some_and(|s| !s.trim().is_empty());

    let dev_cap = budgets
        .get("wave_cumulative_dev_worker_cap_secs_lte")
        .and_then(Value::as_f64)
        .filter(|v| v.is_finite());
    let val_cap = budgets
        .get("wave_cumulative_val_worker_cap_secs_lte")
        .and_then(Value::as_f64)
        .filter(|v| v.is_finite());

    let mut dev_within_std = false;
    match dev_cap {
        Some(cap) if cap > 0.0 => {
            if cap <= STANDARD_SLEEP_CONSOLIDATION_WORKER_CAP_SECS {
                dev_within_std = true;
            } else if has_prospective_cap_amendment {
                push_warning(
                    warnings,
                    "budget_sanity",
                    format!(
                        "wave_cumulative_dev_worker_cap_secs_lte ({cap}) exceeds standard {STANDARD_SLEEP_CONSOLIDATION_WORKER_CAP_SECS}s cap under explicit prospective amendment"
                    ),
                );
            } else {
                push_error(
                    errors,
                    "budget_sanity",
                    format!(
                        "wave_cumulative_dev_worker_cap_secs_lte ({cap}) exceeds standard {STANDARD_SLEEP_CONSOLIDATION_WORKER_CAP_SECS}s cap without an explicit prospective_cap_amendment"
                    ),
                );
            }
        }
        Some(cap) => {
            push_error(
                errors,
                "budget_sanity",
                format!("wave_cumulative_dev_worker_cap_secs_lte must be > 0.0 (got {cap})"),
            );
        }
        None => {
            push_error(
                errors,
                "budget_sanity",
                "missing numeric `budgets.wave_cumulative_dev_worker_cap_secs_lte`",
            );
        }
    }

    let mut val_within_std = true;
    if let Some(raw_val_cap) = budgets.get("wave_cumulative_val_worker_cap_secs_lte") {
        match raw_val_cap.as_f64().filter(|v| v.is_finite()) {
            Some(cap) if cap > 0.0 => {
                if cap <= STANDARD_SLEEP_CONSOLIDATION_WORKER_CAP_SECS {
                    val_within_std = true;
                } else {
                    val_within_std = false;
                    if has_prospective_cap_amendment {
                        push_warning(
                            warnings,
                            "budget_sanity",
                            format!(
                                "wave_cumulative_val_worker_cap_secs_lte ({cap}) exceeds standard {STANDARD_SLEEP_CONSOLIDATION_WORKER_CAP_SECS}s cap under explicit prospective amendment"
                            ),
                        );
                    } else {
                        push_error(
                            errors,
                            "budget_sanity",
                            format!(
                                "wave_cumulative_val_worker_cap_secs_lte ({cap}) exceeds standard {STANDARD_SLEEP_CONSOLIDATION_WORKER_CAP_SECS}s cap without an explicit prospective_cap_amendment"
                            ),
                        );
                    }
                }
            }
            _ => {
                val_within_std = false;
                push_error(
                    errors,
                    "budget_sanity",
                    "budgets.wave_cumulative_val_worker_cap_secs_lte must be a finite number > 0.0",
                );
            }
        }
    }

    if let Some(sf_val) = budgets.get("launch_gate_safety_factor") {
        match sf_val.as_f64().filter(|v| v.is_finite()) {
            Some(sf) if sf >= 1.0 => {}
            _ => {
                push_error(
                    errors,
                    "budget_sanity",
                    "budgets.launch_gate_safety_factor must be a finite number >= 1.0",
                );
            }
        }
    }

    // Check stage caps against cumulative caps and active_gpu <= total_worker pairings.
    for (k, v) in budgets {
        if k == "wave_cumulative_dev_worker_cap_secs_lte"
            || k == "wave_cumulative_val_worker_cap_secs_lte"
            || !k.ends_with("_cap_secs_lte")
        {
            continue;
        }
        let Some(cap_val) = v.as_f64().filter(|x| x.is_finite() && *x > 0.0) else {
            push_error(
                errors,
                "budget_sanity",
                format!("budgets.{k} must be a finite number > 0.0"),
            );
            continue;
        };
        let parent_cap = if k.contains("val") { val_cap } else { dev_cap };
        if let Some(upper) = parent_cap
            && cap_val > upper
        {
            push_error(
                errors,
                "budget_sanity",
                format!("budgets.{k} ({cap_val}) exceeds cumulative wave cap ({upper})"),
            );
        }
        if let Some(prefix) = k.strip_suffix("_active_gpu_cap_secs_lte") {
            let worker_key = format!("{prefix}_total_worker_cap_secs_lte");
            if let Some(worker_cap) = budgets.get(&worker_key).and_then(Value::as_f64)
                && cap_val > worker_cap
            {
                push_error(
                    errors,
                    "budget_sanity",
                    format!("budgets.{k} ({cap_val}) exceeds budgets.{worker_key} ({worker_cap})"),
                );
            }
        }
    }

    // Extract projections & launch gates from `budgets.projection_formulas` and/or top-level `budgets`.
    let mut dev_projected: Option<f64> = budgets
        .get("dev_total_projected_worker_secs")
        .and_then(parse_formula_value_and_bound)
        .map(|(v, _)| v);
    let mut val_projected: Option<f64> = budgets
        .get("val_total_projected_worker_secs")
        .or_else(|| budgets.get("stage2c_val_total_worker_secs"))
        .and_then(parse_formula_value_and_bound)
        .map(|(v, _)| v);
    let mut dev_launch_gate: Option<f64> = None;
    let mut val_launch_gate: Option<f64> = None;

    if let Some(formulas) = budgets
        .get("projection_formulas")
        .and_then(Value::as_object)
    {
        for (k, v) in formulas {
            let Some((lhs, maybe_rhs)) = parse_formula_value_and_bound(v) else {
                continue;
            };
            if lhs < 0.0 {
                push_error(
                    errors,
                    "budget_sanity",
                    format!("budgets.projection_formulas.{k} evaluated to negative value {lhs}"),
                );
            }
            if let Some(rhs) = maybe_rhs
                && lhs > rhs + 1e-9
            {
                push_error(
                    errors,
                    "budget_sanity",
                    format!(
                        "budgets.projection_formulas.{k} violates its own declared bound ({lhs} > {rhs})"
                    ),
                );
            }
            if k == "dev_total_projected_worker_secs" {
                dev_projected = Some(lhs);
            } else if k == "val_total_projected_worker_secs" || k == "stage2c_val_total_worker_secs"
            {
                val_projected = Some(lhs);
            }
            if k.contains("launch_gate") && k.contains("dev") {
                dev_launch_gate = Some(dev_launch_gate.map_or(lhs, |prev| prev.max(lhs)));
                if let Some(cap) = dev_cap
                    && lhs > cap + 1e-9
                {
                    push_error(
                        errors,
                        "budget_sanity",
                        format!("budgets.projection_formulas.{k} ({lhs}) exceeds DEV cap ({cap})"),
                    );
                }
            }
            if k.contains("launch_gate") && k.contains("val") {
                val_launch_gate = Some(val_launch_gate.map_or(lhs, |prev| prev.max(lhs)));
                if let Some(cap) = val_cap
                    && lhs > cap + 1e-9
                {
                    push_error(
                        errors,
                        "budget_sanity",
                        format!("budgets.projection_formulas.{k} ({lhs}) exceeds VAL cap ({cap})"),
                    );
                }
            }
        }
    }

    // Also allow direct launch-gate fields at `budgets.<key>`.
    for (k, v) in budgets {
        if !k.contains("launch_gate") || k.contains("formula") || k.contains("safety_factor") {
            continue;
        }
        let Some((lhs, _)) = parse_formula_value_and_bound(v) else {
            continue;
        };
        if k.contains("dev") {
            dev_launch_gate = Some(dev_launch_gate.map_or(lhs, |prev| prev.max(lhs)));
            if let Some(cap) = dev_cap
                && lhs > cap + 1e-9
            {
                push_error(
                    errors,
                    "budget_sanity",
                    format!("budgets.{k} ({lhs}) exceeds DEV cap ({cap})"),
                );
            }
        } else if k.contains("val") {
            val_launch_gate = Some(val_launch_gate.map_or(lhs, |prev| prev.max(lhs)));
            if let Some(cap) = val_cap
                && lhs > cap + 1e-9
            {
                push_error(
                    errors,
                    "budget_sanity",
                    format!("budgets.{k} ({lhs}) exceeds VAL cap ({cap})"),
                );
            }
        }
    }

    if let (Some(proj), Some(cap)) = (dev_projected, dev_cap)
        && proj > cap + 1e-9
    {
        push_error(
            errors,
            "budget_sanity",
            format!("dev_total_projected_worker_secs ({proj}) exceeds DEV cap ({cap})"),
        );
    }
    if let (Some(proj), Some(cap)) = (val_projected, val_cap)
        && proj > cap + 1e-9
    {
        push_error(
            errors,
            "budget_sanity",
            format!("val_total_projected_worker_secs ({proj}) exceeds VAL cap ({cap})"),
        );
    }

    BudgetSanityCheck {
        dev_cap_secs: dev_cap,
        val_cap_secs: val_cap,
        dev_cap_within_standard_7200: dev_within_std,
        val_cap_within_standard_7200: val_within_std,
        dev_projected_secs: dev_projected,
        val_projected_secs: val_projected,
        dev_launch_gate_secs: dev_launch_gate,
        val_launch_gate_secs: val_launch_gate,
        passed: errors.len() == err_start,
    }
}

fn validate_split_salts(root: &Value, errors: &mut Vec<ValidationIssue>) -> SaltUniquenessCheck {
    let err_start = errors.len();
    let Some(bench) = root.get("benchmark").and_then(Value::as_object) else {
        push_error(
            errors,
            "salt_uniqueness",
            "missing top-level `benchmark` object",
        );
        return SaltUniquenessCheck {
            active_salt_count: 0,
            excluded_probe_salt_count: 0,
            duplicate_active_salts: Vec::new(),
            overlapping_probe_salts: Vec::new(),
            passed: false,
        };
    };

    let mut active_by_salt: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut active_count = 0usize;
    match bench.get("split_salts").and_then(Value::as_object) {
        Some(salts_map) if !salts_map.is_empty() => {
            for (split_key, salt_val) in salts_map {
                match salt_val.as_str() {
                    Some(s) if !s.trim().is_empty() => {
                        active_count += 1;
                        active_by_salt
                            .entry(s.to_string())
                            .or_default()
                            .push(split_key.clone());
                    }
                    _ => {
                        push_error(
                            errors,
                            "salt_uniqueness",
                            format!("benchmark.split_salts.{split_key} must be a non-empty string"),
                        );
                    }
                }
            }
        }
        _ => {
            push_error(
                errors,
                "salt_uniqueness",
                "missing or empty `benchmark.split_salts` object",
            );
        }
    }

    let mut duplicate_active_salts = Vec::new();
    for (salt, keys) in &active_by_salt {
        if keys.len() > 1 {
            duplicate_active_salts.push(salt.clone());
            push_error(
                errors,
                "salt_uniqueness",
                format!(
                    "duplicate active split salt `{salt}` shared across keys: {}",
                    keys.join(", ")
                ),
            );
        }
    }

    let mut excluded_set: BTreeSet<String> = BTreeSet::new();
    if let Some(excluded_val) = bench.get("excluded_probe_salts") {
        match excluded_val.as_array() {
            Some(arr) => {
                for (idx, item) in arr.iter().enumerate() {
                    match item.as_str() {
                        Some(s) if !s.trim().is_empty() => {
                            excluded_set.insert(s.to_string());
                        }
                        _ => {
                            push_error(
                                errors,
                                "salt_uniqueness",
                                format!(
                                    "benchmark.excluded_probe_salts[{idx}] must be a non-empty string"
                                ),
                            );
                        }
                    }
                }
            }
            None => {
                push_error(
                    errors,
                    "salt_uniqueness",
                    "benchmark.excluded_probe_salts must be an array of strings",
                );
            }
        }
    }

    let mut overlapping_probe_salts = Vec::new();
    for (salt, keys) in &active_by_salt {
        if excluded_set.contains(salt) {
            overlapping_probe_salts.push(salt.clone());
            push_error(
                errors,
                "salt_uniqueness",
                format!(
                    "active split salt `{salt}` (keys: {}) collides with benchmark.excluded_probe_salts",
                    keys.join(", ")
                ),
            );
        }
    }

    SaltUniquenessCheck {
        active_salt_count: active_count,
        excluded_probe_salt_count: excluded_set.len(),
        duplicate_active_salts,
        overlapping_probe_salts,
        passed: errors.len() == err_start,
    }
}

fn validate_token_caps(root: &Value, errors: &mut Vec<ValidationIssue>) -> TokenCapCheck {
    let err_start = errors.len();
    let Some(bench) = root.get("benchmark").and_then(Value::as_object) else {
        push_error(errors, "token_caps", "missing top-level `benchmark` object");
        return TokenCapCheck {
            max_prompt_tokens_lte: None,
            max_answer_tokens: None,
            max_ref_tokens_lte: None,
            max_train_seq_len: None,
            prompt_plus_answer: None,
            headroom_tokens: None,
            passed: false,
        };
    };

    let max_prompt = bench.get("max_prompt_tokens_lte").and_then(Value::as_u64);
    let max_answer = bench.get("max_answer_tokens").and_then(Value::as_u64);
    let max_ref = bench.get("max_ref_tokens_lte").and_then(Value::as_u64);
    let max_seq = bench.get("max_train_seq_len").and_then(Value::as_u64);

    if max_prompt.is_none_or(|v| v == 0) {
        push_error(
            errors,
            "token_caps",
            "missing or zero `benchmark.max_prompt_tokens_lte`",
        );
    }
    if max_answer.is_none_or(|v| v == 0) {
        push_error(
            errors,
            "token_caps",
            "missing or zero `benchmark.max_answer_tokens`",
        );
    }
    if max_seq.is_none_or(|v| v == 0) {
        push_error(
            errors,
            "token_caps",
            "missing or zero `benchmark.max_train_seq_len`",
        );
    }

    let prompt_plus_answer = max_prompt.and_then(|p| max_answer.and_then(|a| p.checked_add(a)));
    let headroom_tokens = match (prompt_plus_answer, max_seq) {
        (Some(sum), Some(seq)) => {
            if sum > seq {
                push_error(
                    errors,
                    "token_caps",
                    format!(
                        "token cap overflow: max_prompt_tokens_lte ({}) + max_answer_tokens ({}) = {} > max_train_seq_len ({}) (risks silent sample drops)",
                        max_prompt.unwrap(),
                        max_answer.unwrap(),
                        sum,
                        seq
                    ),
                );
            }
            Some((seq as i64) - (sum as i64))
        }
        _ => None,
    };

    if let (Some(r), Some(a)) = (max_ref, max_answer)
        && r > a
    {
        push_error(
            errors,
            "token_caps",
            format!("benchmark.max_ref_tokens_lte ({r}) exceeds benchmark.max_answer_tokens ({a})"),
        );
    }

    TokenCapCheck {
        max_prompt_tokens_lte: max_prompt,
        max_answer_tokens: max_answer,
        max_ref_tokens_lte: max_ref,
        max_train_seq_len: max_seq,
        prompt_plus_answer,
        headroom_tokens,
        passed: errors.len() == err_start,
    }
}

fn check_single_precedence_bijection(
    scope: &str,
    precedence_val: Option<&Value>,
    rules_val: Option<&Value>,
    errors: &mut Vec<ValidationIssue>,
) -> PrecedenceBijectionCheck {
    let err_start = errors.len();
    let mut prec_keys: Vec<String> = Vec::new();
    let mut prec_set: BTreeSet<String> = BTreeSet::new();
    let mut duplicate_precedence_keys: Vec<String> = Vec::new();

    match precedence_val.and_then(Value::as_array) {
        Some(arr) if !arr.is_empty() => {
            for (idx, item) in arr.iter().enumerate() {
                match item.as_str() {
                    Some(s) if !s.trim().is_empty() => {
                        prec_keys.push(s.to_string());
                        if !prec_set.insert(s.to_string()) {
                            duplicate_precedence_keys.push(s.to_string());
                            push_error(
                                errors,
                                "precedence_bijection",
                                format!("{scope}: duplicate precedence key `{s}`"),
                            );
                        }
                    }
                    _ => {
                        push_error(
                            errors,
                            "precedence_bijection",
                            format!("{scope}: precedence[{idx}] must be a non-empty string"),
                        );
                    }
                }
            }
        }
        _ => {
            push_error(
                errors,
                "precedence_bijection",
                format!("{scope}: missing or empty precedence array"),
            );
        }
    }

    let mut rules_set: BTreeSet<String> = BTreeSet::new();
    match rules_val.and_then(Value::as_object) {
        Some(obj) if !obj.is_empty() => {
            for (k, v) in obj {
                rules_set.insert(k.clone());
                if v.as_str().is_none_or(|s| s.trim().is_empty()) {
                    push_error(
                        errors,
                        "precedence_bijection",
                        format!("{scope}: rule definition for `{k}` must be a non-empty string"),
                    );
                }
            }
        }
        _ => {
            push_error(
                errors,
                "precedence_bijection",
                format!("{scope}: missing or empty rules object"),
            );
        }
    }

    let missing_in_rules: Vec<String> = prec_set.difference(&rules_set).cloned().collect();
    let extra_in_rules: Vec<String> = rules_set.difference(&prec_set).cloned().collect();

    if !missing_in_rules.is_empty() {
        push_error(
            errors,
            "precedence_bijection",
            format!(
                "{scope}: precedence keys missing from rules map: {}",
                missing_in_rules.join(", ")
            ),
        );
    }
    if !extra_in_rules.is_empty() {
        push_error(
            errors,
            "precedence_bijection",
            format!(
                "{scope}: orphan keys present in rules map but absent from precedence array: {}",
                extra_in_rules.join(", ")
            ),
        );
    }

    PrecedenceBijectionCheck {
        scope: scope.to_string(),
        precedence_count: prec_keys.len(),
        rules_count: rules_set.len(),
        duplicate_precedence_keys,
        missing_in_rules,
        extra_in_rules,
        passed: errors.len() == err_start,
    }
}

fn validate_precedence_bijections(
    root: &Value,
    errors: &mut Vec<ValidationIssue>,
) -> Vec<PrecedenceBijectionCheck> {
    let mut out = Vec::new();
    if let Some(arch) = root.get("verdict_architecture").and_then(Value::as_object) {
        out.push(check_single_precedence_bijection(
            "run_validity",
            arch.get("run_validity_precedence"),
            root.get("run_validity_rules"),
            errors,
        ));
        out.push(check_single_precedence_bijection(
            "scientific_verdict",
            arch.get("scientific_verdict_precedence"),
            root.get("scientific_verdict_rules"),
            errors,
        ));
    } else if root.get("verdict_precedence").is_some() || root.get("verdict_rules").is_some() {
        out.push(check_single_precedence_bijection(
            "legacy_verdict",
            root.get("verdict_precedence"),
            root.get("verdict_rules"),
            errors,
        ));
    } else {
        push_error(
            errors,
            "precedence_bijection",
            "manifest missing `verdict_architecture` (or legacy `verdict_precedence` + `verdict_rules`)",
        );
    }
    out
}

/// Validate a parsed wave preregistration JSON [`Value`] against `repo_root`.
pub fn validate_wave_spec_value(
    spec_file_label: &str,
    spec_sha256: String,
    root: &Value,
    repo_root: &Path,
) -> WaveSpecValidationReport {
    let mut errors = Vec::new();
    let mut warnings = Vec::new();

    if !root.is_object() {
        push_error(
            &mut errors,
            "schema",
            "wave preregistration manifest root must be a JSON object",
        );
    }

    let format = root
        .get("format")
        .and_then(Value::as_str)
        .map(ToString::to_string);
    let wave_id = root
        .get("wave_id")
        .and_then(Value::as_str)
        .map(ToString::to_string);

    // 1. Empirical anchor receipts
    let mut anchor_receipts = Vec::new();
    match root.get("empirical_anchor_receipts") {
        Some(anchors) if anchors.is_object() || anchors.is_array() => {
            validate_anchor_receipts_recursive(
                anchors,
                "empirical_anchor_receipts",
                repo_root,
                &mut anchor_receipts,
                &mut errors,
            );
            if anchor_receipts.is_empty() {
                push_warning(
                    &mut warnings,
                    "anchor_receipts",
                    "empirical_anchor_receipts contains zero artifact/sha256 pairs",
                );
            }
        }
        Some(_) => {
            push_error(
                &mut errors,
                "anchor_receipts",
                "empirical_anchor_receipts must be a JSON object or array",
            );
        }
        None => {
            push_warning(
                &mut warnings,
                "anchor_receipts",
                "manifest omits `empirical_anchor_receipts`",
            );
        }
    }

    // 2. Budget arithmetic sanity
    let budget_sanity = validate_budgets(root, &mut errors, &mut warnings);

    // 3. Split salt uniqueness & excluded probe disjointness
    let salt_uniqueness = validate_split_salts(root, &mut errors);

    // 4. Token cap invariant
    let token_caps = validate_token_caps(root, &mut errors);

    // 5. Precedence-to-rules bijective consistency
    let precedence_bijections = validate_precedence_bijections(root, &mut errors);

    let error_count = errors.len();
    let warning_count = warnings.len();
    let passed = error_count == 0;

    WaveSpecValidationReport {
        spec_file: spec_file_label.to_string(),
        spec_sha256,
        format,
        wave_id,
        passed,
        error_count,
        warning_count,
        anchor_receipts,
        budget_sanity,
        salt_uniqueness,
        token_caps,
        precedence_bijections,
        errors,
        warnings,
    }
}

/// Read, hash, and validate any wave preregistration JSON manifest at `spec_path`
/// against `repo_root`.
pub fn validate_wave_spec_file(
    spec_path: &Path,
    repo_root: &Path,
) -> Result<WaveSpecValidationReport> {
    let raw = fs::read(spec_path)
        .with_context(|| format!("failed to read wave spec manifest {}", spec_path.display()))?;
    let spec_sha256 = sha256_bytes_hex(&raw);
    let root: Value = serde_json::from_slice(&raw)
        .with_context(|| format!("failed to parse wave spec JSON {}", spec_path.display()))?;
    let label = format_spec_file_label(spec_path, repo_root);
    Ok(validate_wave_spec_value(
        &label,
        spec_sha256,
        &root,
        repo_root,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static SPEC_TMP_COUNTER: AtomicUsize = AtomicUsize::new(0);

    fn workspace_root() -> PathBuf {
        if let Ok(explicit) = std::env::var("RSI_REPO_ROOT") {
            let p = PathBuf::from(explicit);
            if p.join("docs/prereg/sprint23_wave_w7_rustcore8_spec.json")
                .is_file()
            {
                return p;
            }
        }
        let mut cur = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        for _ in 0..5 {
            if cur
                .join("docs/prereg/sprint23_wave_w7_rustcore8_spec.json")
                .is_file()
            {
                return cur;
            }
            if !cur.pop() {
                break;
            }
        }
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("crates dir")
            .parent()
            .expect("workspace root")
            .to_path_buf()
    }

    fn load_live_w7_json() -> (PathBuf, PathBuf, Value) {
        let root = workspace_root();
        let spec_path = root.join("docs/prereg/sprint23_wave_w7_rustcore8_spec.json");
        let raw = fs::read(&spec_path).expect("read live W7 spec");
        let val: Value = serde_json::from_slice(&raw).expect("parse live W7 spec");
        (root, spec_path, val)
    }

    struct TempSpecFile {
        path: PathBuf,
    }

    impl TempSpecFile {
        fn write(label: &str, val: &Value) -> Self {
            let n = SPEC_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "rsi_wave_spec_validator_{}_{}_{}.json",
                label,
                std::process::id(),
                n
            ));
            fs::write(&path, serde_json::to_vec_pretty(val).unwrap()).expect("write temp spec");
            Self { path }
        }
    }

    impl Drop for TempSpecFile {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.path);
        }
    }

    #[test]
    fn test_live_w7_spec_passes_all_checks() {
        let root = workspace_root();
        let spec_path = root.join("docs/prereg/sprint23_wave_w7_rustcore8_spec.json");

        let report =
            validate_wave_spec_file(&spec_path, &root).expect("live W7 spec should parse cleanly");

        assert!(
            report.passed,
            "live W7 spec must pass with 0 errors, got: {:?}",
            report.errors
        );
        assert_eq!(report.error_count, 0);
        assert_eq!(report.warning_count, 0);
        assert_eq!(
            report.spec_file,
            "docs/prereg/sprint23_wave_w7_rustcore8_spec.json"
        );
        assert_eq!(report.anchor_receipts.len(), 4);
        assert!(report.anchor_receipts.iter().all(|a| a.exists && a.matched));
        assert!(report.budget_sanity.passed);
        assert_eq!(report.budget_sanity.dev_cap_secs, Some(7200.0));
        assert_eq!(report.budget_sanity.val_cap_secs, Some(7200.0));
        assert_eq!(report.budget_sanity.dev_projected_secs, Some(5886.4));
        assert_eq!(report.budget_sanity.dev_launch_gate_secs, Some(6550.75));
        assert_eq!(report.budget_sanity.val_projected_secs, Some(3224.8));
        assert_eq!(report.budget_sanity.val_launch_gate_secs, Some(3708.52));
        assert!(report.salt_uniqueness.passed);
        assert_eq!(report.salt_uniqueness.active_salt_count, 4);
        assert!(report.token_caps.passed);
        assert_eq!(report.token_caps.prompt_plus_answer, Some(1792));
        assert_eq!(report.token_caps.headroom_tokens, Some(16));
        assert_eq!(report.precedence_bijections.len(), 2);
        assert!(report.precedence_bijections.iter().all(|b| b.passed));
    }

    #[test]
    fn test_live_w6_legacy_spec_also_passes_generically() {
        let root = workspace_root();
        let spec_path = root.join("docs/prereg/sprint22_wave_w6_rust_ladder_spec.json");
        let report =
            validate_wave_spec_file(&spec_path, &root).expect("live W6 spec should parse cleanly");
        assert!(
            report.passed,
            "live W6 spec should pass generic validator, got: {:?}",
            report.errors
        );
        assert_eq!(report.error_count, 0);
        assert_eq!(report.precedence_bijections.len(), 1);
        assert!(report.precedence_bijections[0].passed);
        assert!(report.token_caps.passed);
        assert!(report.salt_uniqueness.passed);
        assert!(report.budget_sanity.passed);
    }

    #[test]
    fn test_corrupted_anchor_sha256_is_caught() {
        let (root, _, mut spec) = load_live_w7_json();
        spec["empirical_anchor_receipts"]["frozen_x12_gpu_recipe_anchor"]["sha256"] =
            json!("0000000000000000000000000000000000000000000000000000000000000000");

        let tmp = TempSpecFile::write("bad_sha", &spec);
        let report = validate_wave_spec_file(&tmp.path, &root).expect("parse temp spec");

        assert!(!report.passed);
        assert!(
            report
                .errors
                .iter()
                .any(|e| e.check == "anchor_receipts" && e.message.contains("sha256 mismatch")),
            "expected anchor sha256 mismatch error, got {:?}",
            report.errors
        );
        assert!(report.anchor_receipts.iter().any(|a| a.artifact
            == "data/evidence/wave_w7_frozen_recipe_anchor.json"
            && !a.matched));
    }

    #[test]
    fn test_overlapping_probe_salt_and_duplicate_split_salt_caught() {
        let (root, _, mut spec) = load_live_w7_json();
        // Overlap an active salt with excluded_probe_salts
        spec["benchmark"]["split_salts"]["eval_fresh"] = json!("w7_eval_fresh_s23_r5");
        // Duplicate another active salt across two splits
        spec["benchmark"]["split_salts"]["calib_64"] =
            spec["benchmark"]["split_salts"]["dev_smoke"].clone();

        let tmp = TempSpecFile::write("bad_salts", &spec);
        let report = validate_wave_spec_file(&tmp.path, &root).expect("parse temp spec");

        assert!(!report.passed);
        assert!(!report.salt_uniqueness.passed);
        assert_eq!(
            report.salt_uniqueness.overlapping_probe_salts,
            vec!["w7_eval_fresh_s23_r5"]
        );
        assert_eq!(
            report.salt_uniqueness.duplicate_active_salts,
            vec!["w7_dev_smoke_s23_r6"]
        );
    }

    #[test]
    fn test_token_cap_overflow_is_caught() {
        let (root, _, mut spec) = load_live_w7_json();
        spec["benchmark"]["max_prompt_tokens_lte"] = json!(1400);
        spec["benchmark"]["max_answer_tokens"] = json!(512);
        spec["benchmark"]["max_train_seq_len"] = json!(1808);

        let tmp = TempSpecFile::write("bad_tokens", &spec);
        let report = validate_wave_spec_file(&tmp.path, &root).expect("parse temp spec");

        assert!(!report.passed);
        assert!(!report.token_caps.passed);
        assert_eq!(report.token_caps.prompt_plus_answer, Some(1912));
        assert_eq!(report.token_caps.headroom_tokens, Some(-104));
        assert!(
            report
                .errors
                .iter()
                .any(|e| e.check == "token_caps" && e.message.contains("token cap overflow"))
        );
    }

    #[test]
    fn test_precedence_bijection_mismatch_is_caught() {
        let (root, _, mut spec) = load_live_w7_json();
        spec["run_validity_rules"]
            .as_object_mut()
            .unwrap()
            .remove("VOID_DEV_BAND");
        spec["scientific_verdict_rules"]
            .as_object_mut()
            .unwrap()
            .insert("ORPHAN_RULE".to_string(), json!("unused"));

        let tmp = TempSpecFile::write("bad_bijection", &spec);
        let report = validate_wave_spec_file(&tmp.path, &root).expect("parse temp spec");

        assert!(!report.passed);
        let run_v = report
            .precedence_bijections
            .iter()
            .find(|b| b.scope == "run_validity")
            .expect("run_validity check");
        assert!(!run_v.passed);
        assert_eq!(run_v.missing_in_rules, vec!["VOID_DEV_BAND"]);

        let sci_v = report
            .precedence_bijections
            .iter()
            .find(|b| b.scope == "scientific_verdict")
            .expect("scientific_verdict check");
        assert!(!sci_v.passed);
        assert_eq!(sci_v.extra_in_rules, vec!["ORPHAN_RULE"]);
    }

    #[test]
    fn test_budget_cap_and_launch_gate_violations_caught() {
        let (root, _, mut spec) = load_live_w7_json();
        spec["budgets"]["projection_formulas"]["dev_total_projected_worker_secs"] = json!(7500.0);
        spec["budgets"]["projection_formulas"]["stage2a_launch_gate_projected_dev_secs"] =
            json!("1457.4 + 1.15 * 6000.0 = 8357.4 <= 7200.0");

        let tmp = TempSpecFile::write("bad_budget", &spec);
        let report = validate_wave_spec_file(&tmp.path, &root).expect("parse temp spec");
        assert!(!report.passed);
        assert!(!report.budget_sanity.passed);
        assert!(
            report
                .errors
                .iter()
                .any(|e| e.message.contains("dev_total_projected_worker_secs"))
        );
        assert!(
            report
                .errors
                .iter()
                .any(|e| e.message.contains("stage2a_launch_gate_projected_dev_secs"))
        );

        // Cap > 7200.0 without prospective amendment is an error; with amendment it is flagged as a warning.
        let (_, _, mut spec_amended) = load_live_w7_json();
        spec_amended["budgets"]["wave_cumulative_dev_worker_cap_secs_lte"] = json!(10800.0);
        let tmp_unamended = TempSpecFile::write("unamended_cap", &spec_amended);
        let rep_unamended =
            validate_wave_spec_file(&tmp_unamended.path, &root).expect("parse unamended");
        assert!(!rep_unamended.passed);

        spec_amended["budgets"]["prospective_cap_amendment"] =
            json!("Sprint 24 W8 prospective 10800s amendment authorized");
        let tmp_amended = TempSpecFile::write("amended_cap", &spec_amended);
        let rep_amended = validate_wave_spec_file(&tmp_amended.path, &root).expect("parse amended");
        assert!(
            rep_amended.passed,
            "explicitly amended cap should pass with warning, got {:?}",
            rep_amended.errors
        );
        assert!(!rep_amended.budget_sanity.dev_cap_within_standard_7200);
        assert_eq!(rep_amended.warning_count, 1);
    }
}
