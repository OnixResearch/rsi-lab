//! Pure-Rust `CandidateBundle`: `read_bundle`, `derive_candidate`, and `verify_candidate`.
//!
//! Exact parity with `python/src/rwkv_clm_adapter/bundle.py:read_bundle` and
//! `python/src/rwkv_clm_adapter/train/coop/bundles.py:{derive_candidate,verify_candidate}`.
//!
//! Safety invariants enforced unconditionally:
//! - `1 <= rank <= 64` for `context_residual` components (matches `bundle.py:257`).
//! - Never mutates `source` (including `runs/coord/r2/best/bundle`); refuses overlapping or
//!   existing destination paths, and writes atomically via a staging directory.
//! - Rejects path traversal (`..`, absolute paths, symlinks escaping bundle root).
//! - Proves every non-`bundle.json` / non-`context_residual.safetensors` payload file in a
//!   derived candidate bundle is byte-for-byte identical to the locked source bundle.

use crate::custody::file_sha256;
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

pub const BUNDLE_FORMAT: &str = "rwkv-clm-joint-bundle/2";
pub const BUNDLE_FORMAT_V1: &str = "rwkv-clm-joint-bundle/1";
pub const BUNDLE_META: &str = "bundle.json";
pub const LORA_FILE: &str = "lora.safetensors";
pub const HEAD_FILE: &str = "action_head.safetensors";
pub const POLICY_DIR: &str = "policy";
pub const CONTEXT_RESIDUAL_FILE: &str = "context_residual.safetensors";
pub const CONTEXT_RESIDUAL_FORMAT: &str = "rwkv-clm-context-residual/1";
pub const CONTEXT_RESIDUAL_DIM: usize = 512;
pub const MIN_RESIDUAL_RANK: usize = 1;
pub const MAX_RESIDUAL_RANK: usize = 64;

pub const COMPONENT_KINDS: &[&str] = &[
    "lora",
    "action_head",
    "projection",
    "comm_policy",
    "fusion",
    "context_residual",
];

pub const RESIDUAL_ROUTES: &[&str] = &["coordinator", "helper", "multi_root"];

/// Immutable protected default bundle path that must never be mutated as a destination.
pub const PROTECTED_DEFAULT_BUNDLE_REL: &str = "runs/coord/r2/best/bundle";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ResidualRevisionConfig {
    pub format: String,
    pub dim: usize,
    pub rank: usize,
    pub seed: i64,
    pub routes: Vec<String>,
}

impl ResidualRevisionConfig {
    pub fn validate(&self) -> Result<()> {
        if self.format != CONTEXT_RESIDUAL_FORMAT {
            bail!(
                "invalid context_residual format {:?}, expected {CONTEXT_RESIDUAL_FORMAT:?}",
                self.format
            );
        }
        if self.dim != CONTEXT_RESIDUAL_DIM {
            bail!(
                "invalid context_residual dim {}, expected {CONTEXT_RESIDUAL_DIM}",
                self.dim
            );
        }
        if !(MIN_RESIDUAL_RANK..=MAX_RESIDUAL_RANK).contains(&self.rank) {
            bail!(
                "context_residual rank {} out of allowed range [{MIN_RESIDUAL_RANK}, {MAX_RESIDUAL_RANK}]",
                self.rank
            );
        }
        if self.routes.is_empty() {
            bail!("context_residual routes must be non-empty");
        }
        let mut seen = BTreeSet::new();
        for r in &self.routes {
            if !RESIDUAL_ROUTES.contains(&r.as_str()) {
                bail!("unknown context_residual route {r:?}");
            }
            if !seen.insert(r.as_str()) {
                bail!("duplicate context_residual route {r:?}");
            }
        }
        Ok(())
    }
}

/// Resolve `rel` under `root` and refuse absolute paths, `..`, or symlinks escaping `root` (`#119`).
pub fn safe_bundle_path(root: &Path, rel: &str, label: &str) -> Result<PathBuf> {
    if rel.is_empty() || Path::new(rel).is_absolute() {
        bail!("bundle path {rel:?} escapes bundle root ({label})");
    }
    let root_real = fs::canonicalize(root)
        .with_context(|| format!("canonicalize bundle root {}", root.display()))?;
    let joined = root_real.join(rel);
    let cand = fs::canonicalize(&joined)
        .with_context(|| format!("bundle component file {rel:?} missing or invalid ({label})"))?;
    if !cand.starts_with(&root_real) {
        bail!("bundle path {rel:?} escapes bundle root ({label})");
    }
    Ok(cand)
}

fn v1_components(meta: &serde_json::Value) -> Result<serde_json::Value> {
    let lo = meta
        .get("lora")
        .ok_or_else(|| anyhow::anyhow!("v1 bundle missing lora"))?;
    let ah = meta
        .get("action_head")
        .ok_or_else(|| anyhow::anyhow!("v1 bundle missing action_head"))?;
    let po = meta
        .get("policy")
        .and_then(|v| v.as_object())
        .ok_or_else(|| anyhow::anyhow!("v1 bundle missing policy"))?;

    let mut lora_rev = serde_json::Map::new();
    for k in ["format", "rank", "alpha", "last_n", "targets", "revision"] {
        if let Some(v) = lo.get(k) {
            lora_rev.insert(k.to_string(), v.clone());
        }
    }
    let mut pol_rev = serde_json::Map::new();
    for (k, v) in po {
        if k != "kind" {
            pol_rev.insert(k.clone(), v.clone());
        }
    }
    let po_kind = po
        .get("kind")
        .cloned()
        .unwrap_or_else(|| serde_json::json!("projection"));

    Ok(serde_json::json!([
        {
            "name": "lora",
            "kind": "lora",
            "files": { LORA_FILE: lo.get("file_sha256").cloned().unwrap_or(serde_json::Value::Null) },
            "revision": serde_json::Value::Object(lora_rev),
        },
        {
            "name": "action_head",
            "kind": "action_head",
            "files": { HEAD_FILE: ah.get("file_sha256").cloned().unwrap_or(serde_json::Value::Null) },
            "revision": {
                "cfg": ah.get("cfg").cloned().unwrap_or(serde_json::Value::Null),
                "sha256": ah.get("sha256").cloned().unwrap_or(serde_json::Value::Null),
            },
            "applies_to": "*",
        },
        {
            "name": "policy",
            "kind": po_kind,
            "dir": POLICY_DIR,
            "revision": serde_json::Value::Object(pol_rev),
        }
    ]))
}

fn collect_all_files_sha256(root: &Path) -> Result<BTreeMap<String, String>> {
    let mut out = BTreeMap::new();
    collect_files_rec(root, root, &mut out)?;
    Ok(out)
}

fn collect_files_rec(root: &Path, dir: &Path, out: &mut BTreeMap<String, String>) -> Result<()> {
    for entry in fs::read_dir(dir).with_context(|| format!("read_dir {}", dir.display()))? {
        let entry = entry?;
        let p = entry.path();
        let meta = fs::symlink_metadata(&p)?;
        if meta.file_type().is_dir() {
            collect_files_rec(root, &p, out)?;
        } else if meta.file_type().is_file() {
            let rel = p
                .strip_prefix(root)
                .unwrap_or(&p)
                .to_string_lossy()
                .replace('\\', "/");
            out.insert(rel, file_sha256(&p)?);
        }
    }
    Ok(())
}

/// Pure-Rust `read_bundle` matching `python/src/rwkv_clm_adapter/bundle.py:read_bundle`.
///
/// Reads `bundle.json` (converting `/1` to `/2` components), verifies unique component names,
/// known component kinds, SHA-256 of every declared component file, and all `context_residual`
/// invariants (`1 <= rank <= 64`, `dim == 512`, routes, training provenance, unchanged source files).
pub fn read_bundle(bundle_dir: &Path) -> Result<serde_json::Value> {
    let mpath = bundle_dir.join(BUNDLE_META);
    if !mpath.is_file() {
        bail!("no self-learned bundle at {}", bundle_dir.display());
    }
    let raw = fs::read_to_string(&mpath).with_context(|| format!("read {}", mpath.display()))?;
    let mut meta: serde_json::Value =
        serde_json::from_str(&raw).with_context(|| format!("parse {}", mpath.display()))?;

    let fmt = meta.get("format").and_then(|v| v.as_str()).unwrap_or("");
    if fmt == BUNDLE_FORMAT_V1 {
        let comps = v1_components(&meta)?;
        if let Some(obj) = meta.as_object_mut() {
            obj.insert("components".to_string(), comps);
        }
    } else if fmt != BUNDLE_FORMAT {
        bail!("bundle format {fmt:?}, expected {BUNDLE_FORMAT:?} or {BUNDLE_FORMAT_V1:?}");
    }

    let comps = meta
        .get("components")
        .and_then(|v| v.as_array())
        .ok_or_else(|| anyhow::anyhow!("bundle.json missing components array"))?;

    let mut seen_names = BTreeSet::new();
    let mut residuals = Vec::new();
    for c in comps {
        let name = c
            .get("name")
            .and_then(|v| v.as_str())
            .ok_or_else(|| anyhow::anyhow!("component missing string name"))?;
        if !seen_names.insert(name) {
            bail!("component list has duplicate name {name:?}");
        }
        let kind = c
            .get("kind")
            .and_then(|v| v.as_str())
            .ok_or_else(|| anyhow::anyhow!("component {name:?} missing kind"))?;
        if !COMPONENT_KINDS.contains(&kind) {
            bail!("unknown component kind {kind:?} on {name:?}");
        }
        if let Some(files) = c.get("files").and_then(|v| v.as_object()) {
            for (fname, sha_val) in files {
                let expected = sha_val.as_str().ok_or_else(|| {
                    anyhow::anyhow!("component {name:?} file {fname:?} sha256 must be string")
                })?;
                let p = safe_bundle_path(bundle_dir, fname, name)?;
                if !p.is_file() || file_sha256(&p)? != expected {
                    bail!("component file {fname:?} on {name:?} missing or sha256 differs");
                }
            }
        }
        if kind == "context_residual" {
            residuals.push(c);
        }
    }

    if residuals.len() > 1 {
        bail!(
            "bundle declares {} context_residual components (max 1)",
            residuals.len()
        );
    }
    if let Some(res_comp) = residuals.first() {
        let rev = res_comp
            .get("revision")
            .ok_or_else(|| anyhow::anyhow!("context_residual missing revision"))?;
        let rev_cfg: ResidualRevisionConfig = serde_json::from_value(rev.clone())
            .context("invalid context_residual revision schema")?;
        rev_cfg.validate()?;

        // Reject boolean masquerading as int or non-integer rank/seed (JSON typed already by serde)
        let files_keys: Vec<&str> = res_comp
            .get("files")
            .and_then(|v| v.as_object())
            .map(|m| m.keys().map(String::as_str).collect())
            .unwrap_or_default();
        if files_keys != [CONTEXT_RESIDUAL_FILE] {
            bail!(
                "context_residual files must be exactly [{CONTEXT_RESIDUAL_FILE:?}], got {files_keys:?}"
            );
        }

        let training = res_comp
            .get("training")
            .and_then(|v| v.as_object())
            .ok_or_else(|| anyhow::anyhow!("context_residual missing training object"))?;
        let steps = training.get("steps").and_then(|v| v.as_i64()).unwrap_or(0);
        let fit_uids = training
            .get("fit_uids_sha256")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let plan_sha = training
            .get("plan_sha256")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        if steps <= 0 || fit_uids.is_empty() || plan_sha.is_empty() {
            bail!(
                "context_residual training metadata incomplete (need steps > 0, fit_uids_sha256, plan_sha256)"
            );
        }

        let source_bundle_path = meta
            .get("source_bundle_path")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let source_bundle_sha = meta
            .get("source_bundle_sha256")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let source_files_obj = meta
            .get("source_bundle_files_sha256")
            .and_then(|v| v.as_object())
            .ok_or_else(|| anyhow::anyhow!("missing source_bundle_files_sha256"))?;
        let recorded_bj_sha = source_files_obj
            .get(BUNDLE_META)
            .and_then(|v| v.as_str())
            .unwrap_or("");
        if source_bundle_path.is_empty()
            || recorded_bj_sha.is_empty()
            || recorded_bj_sha != source_bundle_sha
        {
            bail!("context_residual source bundle provenance invalid");
        }

        let mut expected_payload: BTreeMap<String, String> = BTreeMap::new();
        for (k, v) in source_files_obj {
            if k == BUNDLE_META {
                continue;
            }
            let s = v.as_str().ok_or_else(|| {
                anyhow::anyhow!("non-string sha256 in source_bundle_files_sha256")
            })?;
            expected_payload.insert(k.clone(), s.to_string());
        }

        let mut actual_payload = collect_all_files_sha256(bundle_dir)?;
        actual_payload.remove(BUNDLE_META);
        actual_payload.remove(CONTEXT_RESIDUAL_FILE);
        if actual_payload != expected_payload {
            bail!("unchanged source bundle payload files differ from source_bundle_files_sha256");
        }
    }

    Ok(meta)
}

fn copy_dir_recursive_no_symlinks(src: &Path, dst: &Path) -> Result<()> {
    fs::create_dir_all(dst)?;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let sp = entry.path();
        let dp = dst.join(entry.file_name());
        let meta = fs::symlink_metadata(&sp)?;
        if meta.file_type().is_symlink() {
            let target_meta = fs::metadata(&sp)?;
            if target_meta.is_dir() {
                copy_dir_recursive_no_symlinks(&sp, &dp)?;
            } else {
                fs::copy(&sp, &dp)?;
            }
        } else if meta.file_type().is_dir() {
            copy_dir_recursive_no_symlinks(&sp, &dp)?;
        } else if meta.file_type().is_file() {
            fs::copy(&sp, &dp)?;
        }
    }
    Ok(())
}

fn format_source_path(source: &Path, repo_root: Option<&Path>) -> String {
    if let Some(root) = repo_root
        && let Ok(rel) = source.strip_prefix(root)
    {
        return rel.to_string_lossy().replace('\\', "/");
    }
    source.to_string_lossy().replace('\\', "/")
}

fn paths_overlap(a: &Path, b: &Path) -> bool {
    let a_norm = fs::canonicalize(a).unwrap_or_else(|_| a.to_path_buf());
    let b_norm = fs::canonicalize(b).unwrap_or_else(|_| {
        if let (Some(parent), Some(name)) = (b.parent(), b.file_name()) {
            fs::canonicalize(parent)
                .map(|p| p.join(name))
                .unwrap_or_else(|_| b.to_path_buf())
        } else {
            b.to_path_buf()
        }
    });
    a_norm == b_norm || a_norm.starts_with(&b_norm) || b_norm.starts_with(&a_norm)
}

/// Non-mutating CandidateBundle operations (`derive_candidate`, `verify_candidate`, `read_bundle`).
pub struct CandidateBundle;

impl CandidateBundle {
    /// Validate and read a bundle directory (delegates to [`read_bundle`]).
    pub fn read_bundle(path: &Path) -> Result<serde_json::Value> {
        read_bundle(path)
    }

    /// Derive a brand-new candidate bundle from a locked `source` bundle by attaching
    /// `context_residual.safetensors` + provenance without ever mutating `source`.
    ///
    /// Exact parity with `python/src/rwkv_clm_adapter/train/coop/bundles.py:derive_candidate`:
    /// - Refuses if `dest` already exists, overlaps `source`, or targets `runs/coord/r2/best/bundle`.
    /// - Refuses if `source` already contains a `context_residual` component.
    /// - Requires `source` to have its 7 pinned files (including `bundle.json`).
    /// - Validates `1 <= residual_config.rank <= 64` and `dim == 512`.
    /// - Stages atomically and validates the resulting bundle with `read_bundle` before rename.
    pub fn derive_candidate(
        source: &Path,
        dest: &Path,
        residual_safetensors_bytes: &[u8],
        residual_config: &ResidualRevisionConfig,
        training: &serde_json::Value,
        repo_root: Option<&Path>,
    ) -> Result<serde_json::Value> {
        residual_config.validate()?;

        let dest_str = dest.to_string_lossy().replace('\\', "/");
        if dest_str.ends_with(PROTECTED_DEFAULT_BUNDLE_REL) {
            bail!(
                "refusing to write candidate bundle to protected baseline path {}",
                dest.display()
            );
        }
        if dest.exists() || fs::symlink_metadata(dest).is_ok() {
            bail!(
                "refusing to overwrite existing destination {}",
                dest.display()
            );
        }
        if paths_overlap(source, dest) {
            bail!(
                "refusing to write candidate bundle overlapping source {}",
                source.display()
            );
        }

        let meta = read_bundle(source)?;
        if meta
            .get("components")
            .and_then(|v| v.as_array())
            .is_some_and(|cs| {
                cs.iter()
                    .any(|c| c.get("kind").and_then(|v| v.as_str()) == Some("context_residual"))
            })
        {
            bail!("source must be an unmodified original bundle (already has context_residual)");
        }

        let source_files = collect_all_files_sha256(source)?;
        if !source_files.contains_key(BUNDLE_META) || source_files.len() != 7 {
            bail!(
                "expected source bundle's seven pinned files, found {}",
                source_files.len()
            );
        }

        let parent = dest
            .parent()
            .ok_or_else(|| anyhow::anyhow!("destination has no parent directory"))?;
        fs::create_dir_all(parent)?;
        let stage_dir = parent.join(format!(
            ".candidate_bundle.stage.{}.{}",
            std::process::id(),
            chrono::Utc::now().timestamp_nanos_opt().unwrap_or(0)
        ));
        let staged = stage_dir.join("bundle");

        let res = (|| -> Result<serde_json::Value> {
            copy_dir_recursive_no_symlinks(source, &staged)?;
            let res_path = staged.join(CONTEXT_RESIDUAL_FILE);
            fs::write(&res_path, residual_safetensors_bytes)?;
            let res_sha = file_sha256(&res_path)?;

            let mut derived = meta.clone();
            let src_path_str = format_source_path(source, repo_root);
            let bj_sha = source_files[BUNDLE_META].clone();

            if let Some(obj) = derived.as_object_mut() {
                obj.insert(
                    "source_bundle_path".to_string(),
                    serde_json::Value::String(src_path_str),
                );
                obj.insert(
                    "source_bundle_sha256".to_string(),
                    serde_json::Value::String(bj_sha),
                );
                obj.insert(
                    "source_bundle_files_sha256".to_string(),
                    serde_json::to_value(&source_files)?,
                );
                if let Some(comps) = obj.get_mut("components").and_then(|v| v.as_array_mut()) {
                    comps.push(serde_json::json!({
                        "name": "context_residual",
                        "kind": "context_residual",
                        "files": { CONTEXT_RESIDUAL_FILE: res_sha },
                        "revision": residual_config,
                        "training": training,
                    }));
                }
            }

            let bj_text = serde_json::to_string_pretty(&derived)? + "\n";
            fs::write(staged.join(BUNDLE_META), bj_text)?;

            // Fail-closed validation before atomic rename into dest.
            let verified = read_bundle(&staged)?;
            fs::rename(&staged, dest)?;
            Ok(verified)
        })();

        let _ = fs::remove_dir_all(&stage_dir);
        res
    }

    /// Verify a derived candidate bundle against its locked `source` bundle.
    ///
    /// Exact parity with `python/src/rwkv_clm_adapter/train/coop/bundles.py:verify_candidate`.
    pub fn verify_candidate(
        source: &Path,
        candidate: &Path,
        repo_root: Option<&Path>,
    ) -> Result<serde_json::Value> {
        let original = read_bundle(source)?;
        let derived = read_bundle(candidate)?;
        let source_files = collect_all_files_sha256(source)?;
        let expected_source_path = format_source_path(source, repo_root);
        let expected_source_files_val = serde_json::to_value(&source_files)?;

        if source_files.len() != 7
            || derived.get("source_bundle_path").and_then(|v| v.as_str())
                != Some(expected_source_path.as_str())
            || derived.get("source_bundle_files_sha256") != Some(&expected_source_files_val)
            || derived.get("source_bundle_sha256").and_then(|v| v.as_str())
                != Some(source_files[BUNDLE_META].as_str())
        {
            bail!("candidate source provenance or unchanged payload differs from locked source");
        }

        let mut stripped = derived.clone();
        if let Some(obj) = stripped.as_object_mut() {
            obj.remove("source_bundle_path");
            obj.remove("source_bundle_sha256");
            obj.remove("source_bundle_files_sha256");
            let comps = obj
                .get_mut("components")
                .and_then(|v| v.as_array_mut())
                .ok_or_else(|| anyhow::anyhow!("candidate missing components"))?;
            let residual_indices: Vec<usize> = comps
                .iter()
                .enumerate()
                .filter_map(|(i, c)| {
                    if c.get("kind").and_then(|v| v.as_str()) == Some("context_residual") {
                        Some(i)
                    } else {
                        None
                    }
                })
                .collect();
            if residual_indices.len() != 1 {
                bail!("candidate must add exactly one context residual component");
            }
            comps.remove(residual_indices[0]);
        }

        if stripped != original {
            bail!("candidate changed an existing selected-bundle field");
        }
        Ok(derived)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_mock_source_bundle(dir: &Path) {
        fs::create_dir_all(dir.join("policy")).unwrap();
        fs::write(dir.join("lora.safetensors"), b"lora-bytes").unwrap();
        fs::write(dir.join("action_head.safetensors"), b"head-bytes").unwrap();
        fs::write(dir.join("coord_a.safetensors"), b"coord-bytes").unwrap();
        fs::write(dir.join("fusion.json"), b"{\"per_kind\":{}}").unwrap();
        fs::write(dir.join("policy/projection.safetensors"), b"proj-bytes").unwrap();
        fs::write(dir.join("policy/projection.json"), b"{}").unwrap();

        let lora_sha = file_sha256(&dir.join("lora.safetensors")).unwrap();
        let head_sha = file_sha256(&dir.join("action_head.safetensors")).unwrap();
        let coord_sha = file_sha256(&dir.join("coord_a.safetensors")).unwrap();
        let fusion_sha = file_sha256(&dir.join("fusion.json")).unwrap();
        let bj = serde_json::json!({
            "format": BUNDLE_FORMAT,
            "components": [
                {"name": "lora", "kind": "lora", "files": {"lora.safetensors": lora_sha}},
                {"name": "action_head", "kind": "action_head", "applies_to": "*", "files": {"action_head.safetensors": head_sha}},
                {"name": "coord_a", "kind": "action_head", "applies_to": ["request"], "files": {"coord_a.safetensors": coord_sha}},
                {"name": "fusion", "kind": "fusion", "files": {"fusion.json": fusion_sha}},
                {"name": "policy", "kind": "projection", "dir": "policy"}
            ]
        });
        fs::write(
            dir.join("bundle.json"),
            serde_json::to_vec_pretty(&bj).unwrap(),
        )
        .unwrap();
    }

    #[test]
    fn derive_and_verify_candidate_bundle_enforces_rank_and_immutability() {
        let base = std::env::temp_dir().join(format!("rsi_gov_bundle_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let src = base.join("source");
        let dst = base.join("cand_rank12");
        make_mock_source_bundle(&src);

        let src_before = collect_all_files_sha256(&src).unwrap();
        let training = serde_json::json!({
            "steps": 1,
            "fit_uids_sha256": "aaaa",
            "plan_sha256": "bbbb",
        });

        // Rank 0 and rank 65 must be refused!
        let bad_rank0 = ResidualRevisionConfig {
            format: CONTEXT_RESIDUAL_FORMAT.into(),
            dim: 512,
            rank: 0,
            seed: 42,
            routes: vec!["multi_root".into()],
        };
        assert!(
            CandidateBundle::derive_candidate(
                &src,
                &dst,
                b"st",
                &bad_rank0,
                &training,
                Some(&base)
            )
            .is_err()
        );
        let bad_rank65 = ResidualRevisionConfig {
            rank: 65,
            ..bad_rank0.clone()
        };
        assert!(
            CandidateBundle::derive_candidate(
                &src,
                &dst,
                b"st",
                &bad_rank65,
                &training,
                Some(&base)
            )
            .is_err()
        );

        // Rank 12 succeeds and verifies cleanly
        let ok_cfg = ResidualRevisionConfig {
            rank: 12,
            ..bad_rank0
        };
        let derived = CandidateBundle::derive_candidate(
            &src,
            &dst,
            b"safetensors-payload",
            &ok_cfg,
            &training,
            Some(&base),
        )
        .unwrap();
        assert_eq!(derived["source_bundle_path"], "source");
        assert!(CandidateBundle::verify_candidate(&src, &dst, Some(&base)).is_ok());

        // Source bundle must be 100% untouched
        assert_eq!(src_before, collect_all_files_sha256(&src).unwrap());

        // Protected baseline path must always be refused
        let protected = base.join(PROTECTED_DEFAULT_BUNDLE_REL);
        assert!(
            CandidateBundle::derive_candidate(
                &src,
                &protected,
                b"safetensors-payload",
                &ok_cfg,
                &training,
                Some(&base),
            )
            .is_err()
        );

        // Tampering with copied payload file in candidate causes verify_candidate to fail closed
        fs::write(dst.join("lora.safetensors"), b"tampered").unwrap();
        assert!(CandidateBundle::verify_candidate(&src, &dst, Some(&base)).is_err());

        let _ = fs::remove_dir_all(&base);
    }
}
