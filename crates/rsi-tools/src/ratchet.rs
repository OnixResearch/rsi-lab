//! Fast Rust custody, ratchet-quick, and bundle reproducibility audit (`ratchet.py` / `repro.py` parity).
//!
//! Zero network calls beyond optional `git ls-remote` (when `--offline` is not set),
//! zero teacher calls, zero optimizer updates.

use crate::custody::{RegistryStatusSummary, file_sha256, registry_status, tree_digest};
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;
use std::process::Command;

pub const DEFAULT_BUNDLE_REL: &str = "runs/coord/r2/best/bundle";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GitMeasure {
    pub head: String,
    pub dirty: Vec<String>,
    pub stashes: usize,
    pub remote: String,
    pub remote_sha: Option<String>,
    pub ahead: Option<usize>,
    pub behind: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BundleMeasure {
    pub absent: bool,
    pub path: String,
    pub bundle_json_sha256: Option<String>,
    pub tree_sha256: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RatchetRow {
    pub metric: String,
    pub kind: String,
    pub baseline: serde_json::Value,
    pub observed: serde_json::Value,
    pub status: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RatchetQuickReport {
    pub ok: bool,
    pub regressed: Vec<String>,
    pub state_blocks: Vec<String>,
    pub git: GitMeasure,
    pub registry: Option<RegistryStatusSummary>,
    pub bundle: BundleMeasure,
    pub loop_log_behind: usize,
    pub rows: Vec<RatchetRow>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReproBundleAudit {
    pub ok: bool,
    pub path: String,
    pub bundle_json_sha256: String,
    pub tree_sha256: String,
    pub files: usize,
    pub bytes: u64,
    pub checked_components: usize,
    pub errors: Vec<String>,
}

fn run_git(root: &Path, args: &[&str]) -> Result<std::process::Output> {
    Command::new("git")
        .args(args)
        .current_dir(root)
        .env("GIT_OPTIONAL_LOCKS", "0")
        .output()
        .with_context(|| format!("git {:?}", args))
}

/// Exact parity with `ratchet.py:dirty_paths()`.
pub fn dirty_paths(root: &Path) -> Result<Vec<String>> {
    let out = run_git(
        root,
        &["status", "--porcelain=v1", "-z", "--untracked-files=all"],
    )?;
    if !out.status.success() {
        bail!("git status failed");
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let parts: Vec<&str> = text.split('\0').collect();
    let mut paths = Vec::new();
    let mut i = 0;
    while i < parts.len() {
        let e = parts[i];
        if e.len() > 3 {
            paths.push(e[3..].to_string());
            let first = e.as_bytes()[0];
            if first == b'R' || first == b'C' {
                i += 1;
            }
        }
        i += 1;
    }
    Ok(paths)
}

pub fn measure_git(root: &Path, offline: bool) -> Result<GitMeasure> {
    let head = String::from_utf8_lossy(&run_git(root, &["rev-parse", "HEAD"])?.stdout)
        .trim()
        .to_string();
    let stash_out = String::from_utf8_lossy(&run_git(root, &["stash", "list"])?.stdout).to_string();
    let stashes = stash_out.lines().filter(|l| !l.is_empty()).count();
    let dirty = dirty_paths(root)?;

    let remote_sha = if offline {
        None
    } else {
        match run_git(root, &["ls-remote", "origin", "refs/heads/main"]) {
            Ok(r) if r.status.success() => String::from_utf8_lossy(&r.stdout)
                .split_whitespace()
                .next()
                .map(|s| s.to_string()),
            _ => None,
        }
    };

    let (remote, ahead, behind) = match &remote_sha {
        None => ("unknown-offline".to_string(), None, None),
        Some(sha) if sha == &head => ("in-sync".to_string(), Some(0), Some(0)),
        Some(sha) => {
            let check = run_git(root, &["cat-file", "-e", &format!("{sha}^{{commit}}")])?;
            if !check.status.success() {
                ("behind".to_string(), None, None)
            } else {
                let rev = run_git(
                    root,
                    &[
                        "rev-list",
                        "--left-right",
                        "--count",
                        &format!("{sha}...{head}"),
                    ],
                )?;
                let txt = String::from_utf8_lossy(&rev.stdout);
                let mut toks = txt.split_whitespace();
                let b: usize = toks.next().unwrap_or("0").parse().unwrap_or(0);
                let a: usize = toks.next().unwrap_or("0").parse().unwrap_or(0);
                let state = if b == 0 {
                    "unpushed"
                } else if a == 0 {
                    "behind"
                } else {
                    "diverged"
                };
                (state.to_string(), Some(a), Some(b))
            }
        }
    };

    Ok(GitMeasure {
        head,
        dirty,
        stashes,
        remote,
        remote_sha,
        ahead,
        behind,
    })
}

pub fn measure_bundle(root: &Path, bundle_rel: &str) -> Result<BundleMeasure> {
    let dir = root.join(bundle_rel);
    if !dir.is_dir() {
        return Ok(BundleMeasure {
            absent: true,
            path: bundle_rel.to_string(),
            bundle_json_sha256: None,
            tree_sha256: None,
        });
    }
    let bj = file_sha256(&dir.join("bundle.json"))?;
    let td = tree_digest(&dir)?;
    Ok(BundleMeasure {
        absent: false,
        path: bundle_rel.to_string(),
        bundle_json_sha256: Some(bj),
        tree_sha256: td.tree_sha256,
    })
}

/// Exact parity with `ratchet.py:loop_log_behind()`.
pub fn measure_loop_log_behind(root: &Path) -> usize {
    let ratchet_path = root.join("ratchet.json");
    let counter: i64 = fs::read_to_string(&ratchet_path)
        .ok()
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
        .and_then(|v| v.get("loop_iteration")?.as_i64())
        .unwrap_or(0);
    let log_path = root.join("docs/LOOP_LOG.md");
    let newest: i64 = fs::read_to_string(&log_path)
        .ok()
        .map(|s| {
            let mut mx = 0i64;
            for line in s.lines() {
                if let Some(rest) = line.strip_prefix('|')
                    && let Some(first_col) = rest.split('|').next()
                    && let Ok(n) = first_col.trim().parse::<i64>()
                    && n > mx
                {
                    mx = n;
                }
            }
            mx
        })
        .unwrap_or(0);
    (counter - newest).unsigned_abs() as usize
}

/// Fast Rust equivalent of `ratchet.py check --quick` for git, registry, bundle, and loop log.
pub fn ratchet_check_quick(root: &Path, offline: bool) -> Result<RatchetQuickReport> {
    let baseline: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(root.join("ratchet.json"))?)?;
    let git = measure_git(root, offline)?;
    let reg_path = root.join("data/registry.jsonl");
    let registry = if reg_path.is_file() {
        Some(registry_status(&reg_path)?)
    } else {
        None
    };
    let bundle = measure_bundle(root, DEFAULT_BUNDLE_REL)?;
    let loop_log_behind = measure_loop_log_behind(root);

    let mut rows = Vec::new();
    let mut regressed = Vec::new();
    let mut state_blocks = Vec::new();

    // Git state rows (never regressions, block lock-in)
    let dirty_status = if git.dirty.is_empty() { "OK" } else { "STATE" };
    if dirty_status == "STATE" {
        state_blocks.push("git.dirty_paths".to_string());
    }
    rows.push(RatchetRow {
        metric: "git.dirty_paths".into(),
        kind: "state".into(),
        baseline: serde_json::json!(0),
        observed: serde_json::json!(git.dirty.len()),
        status: dirty_status.into(),
    });

    let stash_status = if git.stashes == 0 { "OK" } else { "STATE" };
    if stash_status == "STATE" {
        state_blocks.push("git.stashes".to_string());
    }
    rows.push(RatchetRow {
        metric: "git.stashes".into(),
        kind: "state".into(),
        baseline: serde_json::json!(0),
        observed: serde_json::json!(git.stashes),
        status: stash_status.into(),
    });

    let remote_status = if git.remote == "in-sync" {
        "OK"
    } else {
        "STATE"
    };
    if remote_status == "STATE" {
        state_blocks.push("git.remote_main".to_string());
    }
    rows.push(RatchetRow {
        metric: "git.remote_main".into(),
        kind: "state".into(),
        baseline: serde_json::json!("in-sync"),
        observed: serde_json::json!(git.remote),
        status: remote_status.into(),
    });

    // Registry rows
    if let Some(ref reg) = registry {
        let reg_base = baseline.get("registry");
        let counts = [
            ("unreplicated", reg.unreplicated.len()),
            ("missing", reg.missing.len()),
            ("mismatch", reg.mismatch.len()),
            ("unavailable", reg.unavailable.len()),
        ];
        for (k, obs) in counts {
            let base = reg_base.and_then(|m| m.get(k)).and_then(|v| v.as_u64());
            let status = match base {
                None => "NEW",
                Some(b) if (obs as u64) <= b => "OK",
                Some(_) => {
                    regressed.push(format!("registry.{k}"));
                    "REGRESSED"
                }
            };
            rows.push(RatchetRow {
                metric: format!("registry.{k}"),
                kind: "max".into(),
                baseline: base.map(Into::into).unwrap_or(serde_json::Value::Null),
                observed: serde_json::json!(obs),
                status: status.into(),
            });
        }
    }

    // Bundle rows
    let bundle_base = baseline.get("bundle");
    for (k, obs_opt) in [
        ("bundle_json_sha256", &bundle.bundle_json_sha256),
        ("tree_sha256", &bundle.tree_sha256),
    ] {
        let base = bundle_base
            .and_then(|m| m.get(k))
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        let status = if bundle.absent {
            "ABSENT"
        } else {
            match (&base, obs_opt) {
                (None, _) => "NEW",
                (Some(b), Some(o)) if b == o => "OK",
                _ => {
                    regressed.push(format!("bundle.{k}"));
                    "REGRESSED"
                }
            }
        };
        rows.push(RatchetRow {
            metric: format!("bundle.{k}"),
            kind: "equal".into(),
            baseline: base.map(Into::into).unwrap_or(serde_json::Value::Null),
            observed: obs_opt
                .as_ref()
                .map(|s| serde_json::json!(s))
                .unwrap_or(serde_json::Value::Null),
            status: status.into(),
        });
    }

    // Docs loop_log_behind
    let ll_status = if loop_log_behind == 0 {
        "OK"
    } else {
        regressed.push("docs.loop_log_behind".into());
        "REGRESSED"
    };
    rows.push(RatchetRow {
        metric: "docs.loop_log_behind".into(),
        kind: "zero".into(),
        baseline: serde_json::json!(0),
        observed: serde_json::json!(loop_log_behind),
        status: ll_status.into(),
    });

    Ok(RatchetQuickReport {
        ok: regressed.is_empty(),
        regressed,
        state_blocks,
        git,
        registry,
        bundle,
        loop_log_behind,
        rows,
    })
}

/// Reproducibility audit for a bundle directory (`repro.py` fail-closed digest check).
/// Verifies `bundle.json` SHA-256, `tree_digest`, and every component `sha256` listed in `bundle.json`.
pub fn repro_audit_bundle(bundle_dir: &Path) -> Result<ReproBundleAudit> {
    let bj_path = bundle_dir.join("bundle.json");
    if !bj_path.is_file() {
        bail!("missing bundle.json in {}", bundle_dir.display());
    }
    let bundle_json_sha256 = file_sha256(&bj_path)?;
    let td = tree_digest(bundle_dir)?;
    let parsed: serde_json::Value = serde_json::from_str(&fs::read_to_string(&bj_path)?)?;

    let mut errors = Vec::new();
    let mut checked_components = 0usize;
    if let Some(obj) = parsed.as_object() {
        for (k, v) in obj {
            if let Some(comp) = v.as_object()
                && let (Some(rel), Some(expected)) = (
                    comp.get("path").and_then(|x| x.as_str()),
                    comp.get("sha256").and_then(|x| x.as_str()),
                )
            {
                checked_components += 1;
                let p = bundle_dir.join(rel);
                if !p.is_file() {
                    errors.push(format!("{k}: missing component file {rel}"));
                } else {
                    let actual = file_sha256(&p)?;
                    if actual != expected {
                        errors.push(format!(
                            "{k}: sha256 mismatch for {rel} (expected {expected}, got {actual})"
                        ));
                    }
                }
            }
        }
    }

    Ok(ReproBundleAudit {
        ok: errors.is_empty(),
        path: bundle_dir.display().to_string(),
        bundle_json_sha256,
        tree_sha256: td.tree_sha256.unwrap_or_default(),
        files: td.files.unwrap_or(0) as usize,
        bytes: td.bytes.unwrap_or(0),
        checked_components,
        errors,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repro_audit_catches_tampered_component() {
        let dir = std::env::temp_dir().join(format!("rsi_repro_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let w = dir.join("weights.bin");
        fs::write(&w, b"hello weights").unwrap();
        let h = file_sha256(&w).unwrap();
        let bj = serde_json::json!({
            "projection": { "path": "weights.bin", "sha256": h }
        });
        fs::write(dir.join("bundle.json"), serde_json::to_vec(&bj).unwrap()).unwrap();

        let ok_res = repro_audit_bundle(&dir).unwrap();
        assert!(ok_res.ok);
        assert_eq!(ok_res.checked_components, 1);

        // Tamper with weights.bin -> must fail closed
        fs::write(&w, b"tampered weights").unwrap();
        let bad_res = repro_audit_bundle(&dir).unwrap();
        assert!(!bad_res.ok);
        assert_eq!(bad_res.errors.len(), 1);

        let _ = fs::remove_dir_all(&dir);
    }
}
