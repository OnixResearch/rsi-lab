//! Wave K: Lightweight Mneme Self-Improvement Memory (`SIM`, `arXiv:2611.18856`) Helper.
//!
//! Wires committed source-first AsciiDoc notes under `docs/vault/*.adoc` to live `mneme` vaults
//! (`mneme document import --scope project:rsi-lab` and `mneme memory workspace-query` with a
//! deterministic local AsciiDoc section-index fallback) so every RSI wave inherits verified
//! failure modes, rationales, predicted vs. observed outcomes, commit SHAs, and artifact digests
//! with clean retraction support and ZERO host-local absolute path leaks.

use crate::backend::sort_json_value;
use crate::epistemic_foraging::query_live_mneme_workspace;
use anyhow::{Context, Result, bail};
use rsi_compiler::{sha256_bytes, sha256_file};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

pub const SIM_NOTE_SCHEMA: &str = "rwkv-clm-sim-note/1";
pub const SIM_QUERY_RESULT_SCHEMA: &str = "rwkv-clm-sim-query-result/1";
pub const DEFAULT_SIM_SCOPE: &str = "project:rsi-lab";
pub const DEFAULT_SIM_ACTOR: &str = "rsi-lab-sim";

/// Forbidden host-local path prefixes that committed or imported SIM vault notes must never carry.
fn forbidden_host_prefixes() -> [&'static str; 4] {
    [
        concat!("/ho", "me/"),
        concat!("/Us", "ers/"),
        concat!("/ro", "ot/"),
        concat!("/ni", "x/store/"),
    ]
}

/// Forbidden lockbox / sealed answer-key tokens that SIM vault notes must never carry.
const FORBIDDEN_LOCKBOX_TOKENS: [&str; 4] = [
    "sealed_contracts",
    "expected_decision",
    "reference_outcomes",
    "expected_values",
];

/// Validate an AsciiDoc SIM note against host-local path leaks and lockbox answer-key leaks.
pub fn validate_sim_note_content(content: &str, label: &str) -> Result<()> {
    if content.trim().is_empty() {
        bail!("SIM note {label} must not be empty");
    }
    for prefix in forbidden_host_prefixes() {
        if content.contains(prefix) {
            bail!(
                "SIM leakage firewall: {label} contains forbidden host-local path prefix {prefix:?}"
            );
        }
    }
    for tok in FORBIDDEN_LOCKBOX_TOKENS {
        if content.contains(tok) {
            bail!("SIM leakage firewall: {label} contains forbidden sealed-lockbox token {tok:?}");
        }
    }
    Ok(())
}

/// Structured Self-Improvement Memory (`SIM`, `arXiv:2611.18856`) note specification:
/// `problem -> rationale -> predicted vs. observed outcome -> failure modes -> commit SHAs -> artifact digests`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SimNoteSpec {
    pub title: String,
    #[serde(default = "default_note_scope")]
    pub scope: String,
    #[serde(default = "default_repo")]
    pub repo: String,
    #[serde(default)]
    pub campaign: Option<String>,
    #[serde(default)]
    pub tags: Vec<String>,
    pub updated: String,
    pub problem: String,
    pub rationale: String,
    pub predicted_outcome: String,
    pub observed_outcome: String,
    #[serde(default)]
    pub failure_modes: Vec<String>,
    #[serde(default)]
    pub commits: Vec<(String, String)>,
    #[serde(default)]
    pub artifact_digests: Vec<(String, String)>,
    #[serde(default)]
    pub lessons_for_next_wave: Vec<String>,
}

fn default_note_scope() -> String {
    "rsi-lab".to_string()
}

fn default_repo() -> String {
    "OnixResearch/rsi-lab".to_string()
}

/// Deterministically render a [`SimNoteSpec`] into source-first AsciiDoc matching `docs/vault/*.adoc`.
pub fn render_sim_note_asciidoc(spec: &SimNoteSpec) -> Result<String> {
    if spec.title.trim().is_empty() {
        bail!("SimNoteSpec.title must be non-empty");
    }
    let mut out = String::new();
    out.push_str(&format!("= {}\n", spec.title.trim()));
    out.push_str(&format!(":scope: {}\n", spec.scope.trim()));
    out.push_str(&format!(":repo: {}\n", spec.repo.trim()));
    if let Some(ref c) = spec.campaign
        && !c.trim().is_empty()
    {
        out.push_str(&format!(":campaign: {}\n", c.trim()));
    }
    if !spec.tags.is_empty() {
        out.push_str(&format!(":tags: {}\n", spec.tags.join(", ")));
    }
    out.push_str(&format!(":updated: {}\n\n", spec.updated.trim()));

    out.push_str("== 1. Problem\n\n");
    out.push_str(spec.problem.trim());
    out.push_str("\n\n== 2. Rationale\n\n");
    out.push_str(spec.rationale.trim());
    out.push_str("\n\n== 3. Predicted vs. Observed Outcome\n\n");
    out.push_str("* **Predicted outcome:** ");
    out.push_str(spec.predicted_outcome.trim());
    out.push('\n');
    out.push_str("* **Observed outcome:** ");
    out.push_str(spec.observed_outcome.trim());
    out.push('\n');

    if !spec.failure_modes.is_empty() {
        out.push_str("\n== 4. Verified Failure Modes & Audit Catches\n\n");
        for fm in &spec.failure_modes {
            out.push_str(&format!("* {}\n", fm.trim()));
        }
    }

    if !spec.commits.is_empty() || !spec.artifact_digests.is_empty() {
        out.push_str("\n== 5. Commits & Artifact Digests\n\n");
        for (label, sha) in &spec.commits {
            out.push_str(&format!(
                "* **Commit ({}):** `{}`\n",
                label.trim(),
                sha.trim()
            ));
        }
        for (label, digest) in &spec.artifact_digests {
            out.push_str(&format!(
                "* **Artifact ({}):** `{}`\n",
                label.trim(),
                digest.trim()
            ));
        }
    }

    if !spec.lessons_for_next_wave.is_empty() {
        out.push_str("\n== 6. Lessons Carried Forward\n\n");
        for lesson in &spec.lessons_for_next_wave {
            out.push_str(&format!("* {}\n", lesson.trim()));
        }
    }

    validate_sim_note_content(&out, &spec.title)?;
    Ok(out)
}

/// Resolve the `mneme` CLI binary (explicit flag -> `MNEME_BIN` env -> `mneme` on `PATH`).
pub fn discover_mneme_bin(explicit: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = explicit
        && p.is_file()
    {
        return Some(p.to_path_buf());
    }
    if let Ok(env_p) = std::env::var("MNEME_BIN") {
        let pb = PathBuf::from(env_p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let cand = dir.join("mneme");
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}

/// Import a validated AsciiDoc note into one Mneme workspace via
/// `mneme document import --scope <scope> --actor <actor> --idempotency-key <key> <root> <path>`.
#[allow(clippy::too_many_arguments)]
pub fn import_note_to_mneme_vault(
    mneme_bin: &Path,
    vault_root: &Path,
    source_note: &Path,
    logical_path: &str,
    scope: &str,
    actor: &str,
    idempotency_key: Option<&str>,
    dry_run: bool,
) -> Result<Value> {
    let raw = fs::read_to_string(source_note)
        .with_context(|| format!("read SIM note {}", source_note.display()))?;
    validate_sim_note_content(&raw, logical_path)?;
    let content_sha = sha256_bytes(raw.as_bytes());
    let key = idempotency_key
        .map(str::to_string)
        .unwrap_or_else(|| format!("sim-import:{logical_path}:{}", &content_sha[..16]));

    if logical_path.starts_with('/') || logical_path.contains("..") {
        bail!("invalid Mneme logical_path {logical_path:?}");
    }
    let working_dst = vault_root.join("working").join(logical_path);
    if !dry_run {
        if let Some(parent) = working_dst.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(&working_dst, raw.as_bytes())?;
    }

    let mut cmd = Command::new(mneme_bin);
    cmd.args([
        "document",
        "import",
        "--scope",
        scope,
        "--actor",
        actor,
        "--idempotency-key",
        &key,
    ]);
    if dry_run {
        cmd.arg("--dry-run");
    }
    cmd.arg(vault_root).arg(logical_path);

    let out = cmd
        .output()
        .with_context(|| format!("invoke mneme document import via {}", mneme_bin.display()))?;
    if !out.status.success() {
        bail!(
            "mneme document import failed (rc={:?}): {}",
            out.status.code(),
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    let import_json: Value = serde_json::from_slice(&out.stdout)
        .unwrap_or_else(|_| json!({ "raw_stdout": String::from_utf8_lossy(&out.stdout).trim() }));

    let status_out = Command::new(mneme_bin)
        .args(["workspace", "status"])
        .arg(vault_root)
        .output()
        .ok();
    let workspace_status: Option<Value> = status_out
        .filter(|o| o.status.success())
        .and_then(|o| serde_json::from_slice(&o.stdout).ok());

    let vault_name = vault_root
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "mneme-vault".to_string());

    Ok(sort_json_value(&json!({
        "vault_name": vault_name,
        "logical_path": logical_path,
        "scope": scope,
        "actor": actor,
        "idempotency_key": key,
        "content_sha256": content_sha,
        "dry_run": dry_run,
        "document_id": import_json.get("documentId").cloned().unwrap_or(Value::Null),
        "source_digest": import_json.get("sourceDigest").cloned().unwrap_or(Value::Null),
        "workspace_revision": workspace_status
            .as_ref()
            .and_then(|w| w.get("revision"))
            .cloned()
            .or_else(|| import_json.get("baseRevision").cloned())
            .unwrap_or(Value::Null),
        "workspace_sequence": workspace_status
            .as_ref()
            .and_then(|w| w.get("sequence"))
            .cloned()
            .unwrap_or(Value::Null),
        "workspace_record_count": workspace_status
            .as_ref()
            .and_then(|w| w.get("recordCount"))
            .cloned()
            .unwrap_or(Value::Null),
    })))
}

/// Render a structured SIM note to `out_path` (or validate an existing note when `spec == None`)
/// and optionally import it into one or more Mneme workspaces (`--scope project:rsi-lab`).
#[allow(clippy::too_many_arguments)]
pub fn render_and_optionally_import_sim_note(
    spec: Option<&SimNoteSpec>,
    out_path: &Path,
    import_vaults: &[PathBuf],
    logical_path: Option<&str>,
    scope: &str,
    actor: &str,
    idempotency_key: Option<&str>,
    mneme_bin: Option<&Path>,
    dry_run: bool,
) -> Result<Value> {
    if let Some(s) = spec {
        let rendered = render_sim_note_asciidoc(s)?;
        if let Some(parent) = out_path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(out_path, rendered.as_bytes())?;
    } else {
        let existing = fs::read_to_string(out_path)
            .with_context(|| format!("read existing SIM note {}", out_path.display()))?;
        validate_sim_note_content(&existing, &out_path.display().to_string())?;
    }

    let note_sha = sha256_file(out_path)?;
    let fname = out_path
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "sim-note.adoc".to_string());
    let eff_logical = logical_path
        .map(str::to_string)
        .unwrap_or_else(|| format!("rsi-lab/{fname}"));

    let mut imports = Vec::new();
    if !import_vaults.is_empty() {
        let bin = discover_mneme_bin(mneme_bin)
            .ok_or_else(|| anyhow::anyhow!("`mneme` CLI not found on PATH or --mneme-bin"))?;
        for vault in import_vaults {
            imports.push(import_note_to_mneme_vault(
                &bin,
                vault,
                out_path,
                &eff_logical,
                scope,
                actor,
                idempotency_key,
                dry_run,
            )?);
        }
    }

    Ok(sort_json_value(&json!({
        "schema": SIM_NOTE_SCHEMA,
        "note_file": fname,
        "logical_path": eff_logical,
        "note_sha256": note_sha,
        "scope": scope,
        "imports": imports,
    })))
}

// --------------------------------------------------------------------------- SIM Query (Live Mneme + AsciiDoc Fallback)

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SimQueryHit {
    pub source_file: String,
    pub title: String,
    pub section: String,
    pub tags: Vec<String>,
    pub file_sha256: String,
    pub score: f64,
    pub matched_terms: Vec<String>,
    pub excerpt: String,
}

fn tokenize_query_terms(query: &str) -> Vec<String> {
    let mut seen = BTreeSet::new();
    let mut terms = Vec::new();
    for raw in query.split(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '-') {
        let t = raw.trim().to_ascii_lowercase();
        if t.len() >= 2 && seen.insert(t.clone()) {
            terms.push(t);
        }
    }
    terms
}

fn truncate_utf8_bytes(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_string();
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}...", &s[..end])
}

/// Deterministic fallback text index over `docs/vault/*.adoc` returning bounded section hits
/// ranked by query-term coverage and term frequency.
pub fn query_asciidoc_vault_dir(
    vault_dir: &Path,
    query: &str,
    max_items: usize,
    max_bytes: usize,
) -> Result<Value> {
    let terms = tokenize_query_terms(query);
    if terms.is_empty() {
        bail!("SIM query must contain at least one alphanumeric term (>= 2 chars)");
    }
    if !vault_dir.is_dir() {
        bail!("SIM vault_dir {} is not a directory", vault_dir.display());
    }

    let mut files: Vec<PathBuf> = fs::read_dir(vault_dir)?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.is_file() && p.extension().and_then(|s| s.to_str()) == Some("adoc"))
        .collect();
    files.sort();

    let mut hits: Vec<SimQueryHit> = Vec::new();
    for path in &files {
        let raw = fs::read_to_string(path)?;
        let file_sha = sha256_bytes(raw.as_bytes());
        let file_name = path
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_default();

        let mut title = file_name.clone();
        let mut tags = Vec::new();
        let mut sections: Vec<(String, String)> = Vec::new();
        let mut cur_sec = "Overview".to_string();
        let mut cur_buf = String::new();

        for line in raw.lines() {
            if let Some(rest) = line.strip_prefix("= ") {
                title = rest.trim().to_string();
            } else if let Some(rest) = line.strip_prefix(":tags:") {
                tags = rest
                    .split(',')
                    .map(|t| t.trim().to_string())
                    .filter(|t| !t.is_empty())
                    .collect();
            } else if line.starts_with("== ") || line.starts_with("=== ") {
                if !cur_buf.trim().is_empty() {
                    sections.push((cur_sec.clone(), cur_buf.trim().to_string()));
                    cur_buf.clear();
                }
                cur_sec = line.trim_start_matches('=').trim().to_string();
            } else if !line.starts_with(':') {
                cur_buf.push_str(line);
                cur_buf.push('\n');
            }
        }
        if !cur_buf.trim().is_empty() {
            sections.push((cur_sec, cur_buf.trim().to_string()));
        }

        let tag_lower = tags.join(" ").to_ascii_lowercase();
        let title_lower = title.to_ascii_lowercase();

        for (sec_name, body) in sections {
            let haystack = format!(
                "{title_lower} {} {tag_lower} {}",
                sec_name.to_ascii_lowercase(),
                body.to_ascii_lowercase()
            );
            let mut matched = Vec::new();
            let mut score = 0.0_f64;
            for term in &terms {
                let count = haystack.matches(term.as_str()).count();
                if count > 0 {
                    matched.push(term.clone());
                    score += 2.0 + (count as f64).min(8.0) * 0.5;
                    if title_lower.contains(term.as_str())
                        || sec_name.to_ascii_lowercase().contains(term.as_str())
                    {
                        score += 1.5;
                    }
                    if tag_lower.contains(term.as_str()) {
                        score += 1.0;
                    }
                }
            }
            if !matched.is_empty() {
                hits.push(SimQueryHit {
                    source_file: file_name.clone(),
                    title: title.clone(),
                    section: sec_name,
                    tags: tags.clone(),
                    file_sha256: file_sha.clone(),
                    score,
                    matched_terms: matched,
                    excerpt: truncate_utf8_bytes(&body, 600),
                });
            }
        }
    }

    hits.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.source_file.cmp(&b.source_file))
            .then_with(|| a.section.cmp(&b.section))
    });

    // Enforce `max_items` and strict UTF-8 `max_bytes` envelope.
    let mut selected = Vec::new();
    let mut bytes_used = 0usize;
    for hit in hits.into_iter().take(max_items.max(1)) {
        let item_bytes = serde_json::to_vec(&hit)?.len();
        if !selected.is_empty() && bytes_used + item_bytes > max_bytes {
            break;
        }
        bytes_used += item_bytes;
        selected.push(hit);
    }

    Ok(sort_json_value(&json!({
        "schema": SIM_QUERY_RESULT_SCHEMA,
        "source": "asciidoc_vault_index",
        "query": query,
        "files_scanned": files.len(),
        "items_returned": selected.len(),
        "max_items": max_items,
        "max_bytes": max_bytes,
        "items": selected,
    })))
}

/// Query Mneme SIM (`mneme memory workspace-query` when `--mneme-workspace` is provided and
/// supported by the live `mneme` binary, falling back cleanly to the deterministic AsciiDoc vault
/// index over `vault_dir`).
#[allow(clippy::too_many_arguments)]
pub fn query_sim_memory(
    query: &str,
    vault_dir: &Path,
    mneme_workspace: Option<&Path>,
    mneme_bin: Option<&Path>,
    scope: &str,
    at: &str,
    max_items: usize,
    max_bytes: usize,
) -> Result<Value> {
    if let (Some(ws), Some(bin)) = (mneme_workspace, discover_mneme_bin(mneme_bin))
        && let Ok(bundle) = query_live_mneme_workspace(
            &bin,
            ws,
            query,
            scope,
            at,
            max_items as u64,
            max_bytes as u64,
        )
    {
        return Ok(sort_json_value(&json!({
            "schema": SIM_QUERY_RESULT_SCHEMA,
            "source": "mneme_workspace_query",
            "query": query,
            "scope": scope,
            "bundle": bundle,
        })));
    }
    query_asciidoc_vault_dir(vault_dir, query, max_items, max_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn render_sim_note_produces_clean_asciidoc_and_blocks_leaks() {
        let spec = SimNoteSpec {
            title: "Wave K Test SIM Note".into(),
            scope: "rsi-lab".into(),
            repo: "OnixResearch/rsi-lab".into(),
            campaign: Some("self-repair-20261125".into()),
            tags: vec!["rsi-lab".into(), "self-repair".into(), "sim".into()],
            updated: "2026-11-25".into(),
            problem: "Severely damaged copy collapses on Task A and Task B.".into(),
            rationale: "Compile pure-binary self-rollout repair on single multi_root route.".into(),
            predicted_outcome: "Recovery above rules.py and blind_commit with 0 solo drift.".into(),
            observed_outcome: "Pending GPU run.".into(),
            failure_modes: vec!["R2b anchor_target overwrite".into()],
            commits: vec![("Step A".into(), "abcdef01".into())],
            artifact_digests: vec![("repaired".into(), "0".repeat(64))],
            lessons_for_next_wave: vec!["Keep anchor_target=zero".into()],
        };
        let adoc = render_sim_note_asciidoc(&spec).unwrap();
        assert!(adoc.starts_with("= Wave K Test SIM Note\n"));
        assert!(adoc.contains("== 1. Problem"));
        assert!(adoc.contains("== 3. Predicted vs. Observed Outcome"));
        assert!(adoc.contains("== 5. Commits & Artifact Digests"));

        // Host-local path leak must be refused!
        let mut leaky = spec.clone();
        leaky.problem = format!("Found at {}user/secret", concat!("/ho", "me/"));
        assert!(render_sim_note_asciidoc(&leaky).is_err());

        // Sealed lockbox token leak must be refused!
        let mut sealed_leak = spec;
        sealed_leak.observed_outcome = "leaked sealed_contracts key".into();
        assert!(render_sim_note_asciidoc(&sealed_leak).is_err());
    }

    #[test]
    fn sim_query_indexes_asciidoc_vault_and_ranks_prior_failure_modes() {
        let tmp = std::env::temp_dir().join(format!("wavek-sim-query-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        fs::write(
            tmp.join("01-test.adoc"),
            "= Wave G Lessons\n:tags: r2b, anchor_target, overwrite\n\n== Failure Mode\nUsing anchor_target=v_chosen_minus_z0 caused R2b overwrite.\n",
        )
        .unwrap();
        fs::write(
            tmp.join("02-other.adoc"),
            "= Wave I Foraging\n:tags: epistemic, dark-room\n\n== Summary\nEliminated Dark-Room stagnation.\n",
        )
        .unwrap();

        let res = query_sim_memory(
            "R2b anchor_target overwrite",
            &tmp,
            None,
            None,
            DEFAULT_SIM_SCOPE,
            "2026-11-25T00:00:00Z",
            4,
            4096,
        )
        .unwrap();
        assert_eq!(res["source"], json!("asciidoc_vault_index"));
        assert_eq!(res["items_returned"], json!(1));
        assert_eq!(res["items"][0]["source_file"], json!("01-test.adoc"));
        let _ = fs::remove_dir_all(&tmp);
    }
}
