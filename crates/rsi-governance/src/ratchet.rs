//! Pure-Rust `ratchet check --quick` matching `python/scripts/ratchet.py`.
//!
//! Measures git state (`dirty_paths`, `stashes`, `remote_main`), registry counts
//! (`unreplicated`, `missing`, `mismatch`, `stale`, `unavailable`), selected bundle digests
//! (`runs/coord/r2/best/bundle`), and docs invariants (`unresolved_anchors`, `loop_log_behind`,
//! `ordering_violations`) against `ratchet.json`'s `baseline` object.

use crate::custody::{
    DEFAULT_REGISTRY_REL, REPLICA_ROOT, RegistryStatusSummary, file_sha256, lexical_normpath,
    registry_status, tree_digest,
};
use anyhow::{Context, Result, bail};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

pub const DEFAULT_BUNDLE_REL: &str = "runs/coord/r2/best/bundle";
pub const DATA_README_REL: &str = "data/README.md";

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
pub struct DocsMeasure {
    pub absent: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    pub unresolved_anchors: Option<usize>,
    pub host_local_links: usize,
    pub checked: usize,
    pub skipped_links: usize,
    pub unresolved: Vec<String>,
    pub loop_log_behind: usize,
    pub ordering_violations: usize,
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
    pub host: String,
    pub head: String,
    pub clean: bool,
    pub quick: bool,
    pub measured_at: String,
    pub regressed: Vec<String>,
    pub state_blocks: Vec<String>,
    pub git: GitMeasure,
    pub registry: Option<RegistryStatusSummary>,
    pub bundle: BundleMeasure,
    pub docs: DocsMeasure,
    pub loop_log_behind: usize,
    pub rows: Vec<RatchetRow>,
}

fn short_hostname() -> String {
    if let Ok(out) = Command::new("hostname").output()
        && out.status.success()
    {
        let s = String::from_utf8_lossy(&out.stdout);
        if let Some(first) = s.trim().split('.').next()
            && !first.is_empty()
        {
            return first.to_string();
        }
    }
    std::env::var("HOSTNAME")
        .ok()
        .and_then(|s| s.split('.').next().map(str::to_string))
        .unwrap_or_else(|| "unknown".to_string())
}

fn run_git(root: &Path, args: &[&str]) -> Result<std::process::Output> {
    Command::new("git")
        .args(args)
        .current_dir(root)
        .env("GIT_OPTIONAL_LOCKS", "0")
        .output()
        .with_context(|| format!("git {args:?}"))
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
                .map(str::to_string),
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
pub fn measure_loop_log_behind(root: &Path, ratchet_file: &Path) -> usize {
    let counter: i64 = fs::read_to_string(ratchet_file)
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

// ---------------------------------------------------------------------------
// Docs markdown anchor & relative link checker (`ratchet.py:measure_docs` parity)
// ---------------------------------------------------------------------------

/// GitHub slugger matching `ratchet.py:github_slug`.
pub fn github_slug(text: &str) -> String {
    let mut out = String::new();
    for ch in text.to_lowercase().chars() {
        if ch == ' ' || ch == '-' || ch == '_' || ch.is_alphanumeric() {
            out.push(if ch == ' ' { '-' } else { ch });
        }
    }
    out
}

fn strip_heading_inline(raw: &str) -> String {
    // Strip markdown images `![alt](url)`, unwrap links `[text](url)` -> `text`,
    // strip `<html...>` tags, unescape `\x`, remove backticks.
    let mut s = String::with_capacity(raw.len());
    let chars: Vec<char> = raw.chars().collect();
    let n = chars.len();
    let mut i = 0;
    while i < n {
        if chars[i] == '\\' && i + 1 < n {
            s.push(chars[i + 1]);
            i += 2;
            continue;
        }
        if chars[i] == '!'
            && i + 1 < n
            && chars[i + 1] == '['
            && let Some(rb) = chars[i + 2..].iter().position(|&c| c == ']')
        {
            let after_rb = i + 2 + rb + 1;
            if after_rb < n
                && chars[after_rb] == '('
                && let Some(rp) = chars[after_rb + 1..].iter().position(|&c| c == ')')
            {
                i = after_rb + 1 + rp + 1;
                continue;
            }
        }
        if chars[i] == '['
            && let Some(rb) = chars[i + 1..].iter().position(|&c| c == ']')
        {
            let after_rb = i + 1 + rb + 1;
            if after_rb < n
                && chars[after_rb] == '('
                && let Some(rp) = chars[after_rb + 1..].iter().position(|&c| c == ')')
            {
                let inner: String = chars[i + 1..i + 1 + rb].iter().collect();
                s.push_str(&inner);
                i = after_rb + 1 + rp + 1;
                continue;
            }
        }
        if chars[i] == '<'
            && let Some(gt) = chars[i + 1..].iter().position(|&c| c == '>')
        {
            i = i + 1 + gt + 1;
            continue;
        }
        if chars[i] != '`' {
            s.push(chars[i]);
        }
        i += 1;
    }
    s
}

fn parse_fence(line: &str) -> Option<(char, usize)> {
    let trimmed_start = line.trim_start_matches(' ');
    let leading = line.len() - trimmed_start.len();
    if leading > 3 {
        return None;
    }
    let first = trimmed_start.chars().next()?;
    if first != '`' && first != '~' {
        return None;
    }
    let count = trimmed_start.chars().take_while(|&c| c == first).count();
    if count >= 3 {
        Some((first, count))
    } else {
        None
    }
}

fn parse_atx_heading(line: &str) -> Option<String> {
    let trimmed_start = line.trim_start_matches(' ');
    let leading = line.len() - trimmed_start.len();
    if leading > 3 {
        return None;
    }
    let hashes = trimmed_start.chars().take_while(|&c| c == '#').count();
    if !(1..=6).contains(&hashes) {
        return None;
    }
    let rest = &trimmed_start[hashes..];
    if !rest.starts_with(' ') && !rest.starts_with('\t') {
        return None;
    }
    let inner = rest.trim().trim_end_matches('#').trim_end();
    Some(strip_heading_inline(inner))
}

fn md_blocks(text: &str) -> (Vec<String>, Vec<String>) {
    let mut heads = Vec::new();
    let mut prose = Vec::new();
    let mut fence: Option<(char, usize)> = None;
    for line in text.lines() {
        let m = parse_fence(line);
        if let Some((fc, flen)) = fence {
            if let Some((mc, mlen)) = m
                && mc == fc
                && mlen >= flen
            {
                fence = None;
            }
            prose.push(String::new());
            continue;
        }
        if let Some(f) = m {
            fence = Some(f);
            prose.push(String::new());
            continue;
        }
        if let Some(h) = parse_atx_heading(line) {
            heads.push(h);
        }
        prose.push(line.to_string());
    }
    (heads, prose)
}

fn anchors_of(heads: &[String]) -> BTreeSet<String> {
    let mut seen: BTreeMap<String, usize> = BTreeMap::new();
    let mut out = BTreeSet::new();
    for h in heads {
        let s = github_slug(h);
        let n = *seen.get(&s).unwrap_or(&0);
        if n == 0 {
            out.insert(s.clone());
        } else {
            out.insert(format!("{s}-{n}"));
        }
        seen.insert(s, n + 1);
    }
    out
}

fn strip_code_spans(para: &str) -> String {
    let bytes = para.as_bytes();
    let n = bytes.len();
    let mut out = String::with_capacity(n);
    let mut i = 0;
    while i < n {
        if bytes[i] == b'`' {
            let start = i;
            while i < n && bytes[i] == b'`' {
                i += 1;
            }
            let tick_len = i - start;
            // Find matching closing run of `tick_len` backticks.
            let mut found = None;
            let mut j = i;
            while j < n {
                if bytes[j] == b'`' {
                    let cs = j;
                    while j < n && bytes[j] == b'`' {
                        j += 1;
                    }
                    if j - cs == tick_len {
                        found = Some(j);
                        break;
                    }
                } else {
                    j += 1;
                }
            }
            if let Some(end) = found {
                i = end;
            } else {
                out.push_str(&para[start..start + tick_len]);
            }
        } else {
            let ch = para[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

fn extract_link_targets(prose: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    let joined = prose.join("\n");
    // Split on blank lines into paragraphs
    let mut paras = Vec::new();
    let mut cur = Vec::new();
    for line in joined.lines() {
        if line.trim().is_empty() {
            if !cur.is_empty() {
                paras.push(cur.join("\n"));
                cur.clear();
            }
        } else {
            cur.push(line);
        }
    }
    if !cur.is_empty() {
        paras.push(cur.join("\n"));
    }

    for raw_para in paras {
        let para = strip_code_spans(&raw_para);
        // Inline links: `](<target>)` or `](target)` or `](target "title")`
        let mut idx = 0;
        let pbytes = para.as_bytes();
        while let Some(pos) = para[idx..].find("](") {
            let start = idx + pos + 2;
            if start >= para.len() {
                break;
            }
            let rest = &para[start..];
            let (target, advance) = if let Some(after_lt) = rest.strip_prefix('<') {
                if let Some(gt) = after_lt.find('>') {
                    (&after_lt[..gt], gt + 2)
                } else {
                    idx = start;
                    continue;
                }
            } else {
                let end = rest
                    .find(|c: char| c == ')' || c.is_whitespace())
                    .unwrap_or(rest.len());
                (&rest[..end], end)
            };
            // Verify closing `)` exists (either immediately or after optional `"title"`)
            let after = &rest[advance..];
            let has_close = after.starts_with(')')
                || (after.starts_with(|c: char| c.is_whitespace())
                    && after.trim_start().starts_with('"')
                    && after.contains("\")"));
            if !target.is_empty() && has_close {
                out.push(target.to_string());
            }
            idx = start + advance;
            if idx >= pbytes.len() {
                break;
            }
        }
        // Reference definitions: `^[label]: <target>` or `^[label]: target`
        for line in para.lines() {
            let t = line.trim_start_matches(' ');
            if line.len() - t.len() <= 3
                && let Some(rest) = t.strip_prefix('[')
                && let Some(colon) = rest.find("]:")
            {
                let after = rest[colon + 2..].trim_start();
                if let Some(tok) = after.split_whitespace().next() {
                    let clean = tok.trim_start_matches('<').trim_end_matches('>');
                    if !clean.is_empty() {
                        out.push(clean.to_string());
                    }
                }
            }
        }
    }
    out
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(h), Some(l)) = (
                (bytes[i + 1] as char).to_digit(16),
                (bytes[i + 2] as char).to_digit(16),
            )
        {
            out.push(((h << 4) | l) as u8);
            i += 3;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn has_url_scheme(target: &str) -> bool {
    if target.starts_with("//") {
        return true;
    }
    let Some(colon) = target.find(':') else {
        return false;
    };
    let scheme = &target[..colon];
    let mut chars = scheme.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    first.is_ascii_alphabetic()
        && chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '.' | '-'))
}

fn gitignored_set(root: &Path, rels: &[String]) -> BTreeSet<String> {
    if rels.is_empty() {
        return BTreeSet::new();
    }
    let Ok(mut child) = Command::new("git")
        .args(["check-ignore", "--no-index", "--stdin"])
        .current_dir(root)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
    else {
        return BTreeSet::new();
    };
    if let Some(mut stdin) = child.stdin.take() {
        let payload = rels.join("\n") + "\n";
        let _ = stdin.write_all(payload.as_bytes());
    }
    let Ok(out) = child.wait_with_output() else {
        return BTreeSet::new();
    };
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect()
}

/// Pure-Rust `measure_docs` matching `ratchet.py:measure_docs`.
pub fn measure_docs(root: &Path, ratchet_file: &Path) -> Result<DocsMeasure> {
    let mut files = BTreeSet::new();
    for fixed in ["README.md", "AGENTS.md", DATA_README_REL] {
        if root.join(fixed).is_file() {
            files.insert(fixed.to_string());
        }
    }
    let docs_dir = root.join("docs");
    if docs_dir.is_dir() {
        for entry in fs::read_dir(&docs_dir)? {
            let entry = entry?;
            let p = entry.path();
            if p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("md") {
                let rel = p
                    .strip_prefix(root)
                    .unwrap_or(&p)
                    .to_string_lossy()
                    .replace('\\', "/");
                files.insert(rel);
            }
        }
    }

    let data_readme_present = root.join(DATA_README_REL).is_file();
    let mut anchor_cache: BTreeMap<String, Option<BTreeSet<String>>> = BTreeMap::new();
    let mut unresolved = Vec::new();
    let mut checked = 0usize;
    let mut skipped = 0usize;
    let mut missing_paths: Vec<(String, String, String)> = Vec::new();
    let replica_prefix = format!("../../{REPLICA_ROOT}/");

    for f in &files {
        let content = fs::read_to_string(root.join(f))
            .with_context(|| format!("read doc {}", root.join(f).display()))?;
        let (_, prose) = md_blocks(&content);
        let parent_dir = match f.rfind('/') {
            Some(idx) => &f[..idx],
            None => "",
        };

        for target in extract_link_targets(&prose) {
            if has_url_scheme(&target) {
                continue;
            }
            let (raw_path, hashed, frag) = match target.split_once('#') {
                Some((p, fr)) => (p, true, fr),
                None => (target.as_str(), false, ""),
            };
            let path_no_q = raw_path.split('?').next().unwrap_or("");
            let path = percent_decode(path_no_q);
            let rel = if path.is_empty() {
                f.clone()
            } else if parent_dir.is_empty() {
                lexical_normpath(&path)
            } else {
                lexical_normpath(&format!("{parent_dir}/{path}"))
            };

            if rel == DATA_README_REL && !data_readme_present {
                skipped += 1;
                continue;
            }
            if Path::new(&path).is_absolute() || rel == ".." || rel.starts_with("../") {
                if !hashed && !Path::new(&path).is_absolute() && rel.starts_with(&replica_prefix) {
                    if !root.join(&rel).exists() {
                        missing_paths.push((f.clone(), target, rel));
                    }
                    continue;
                }
                unresolved.push(format!("{f}: {target} (escapes the repository)"));
                continue;
            }
            if !hashed || !rel.ends_with(".md") {
                if root.join(&rel).exists() {
                    continue;
                }
                if hashed {
                    unresolved.push(format!("{f}: {target} (no such file)"));
                } else {
                    missing_paths.push((f.clone(), target, rel));
                }
                continue;
            }
            checked += 1;
            let anchors = anchor_cache.entry(rel.clone()).or_insert_with(|| {
                let p = root.join(&rel);
                if p.is_file() {
                    let txt = fs::read_to_string(&p).ok()?;
                    let (heads, _) = md_blocks(&txt);
                    Some(anchors_of(&heads))
                } else {
                    None
                }
            });
            match anchors {
                None => unresolved.push(format!("{f}: {target} (no such file)")),
                Some(set) => {
                    let decoded_frag = percent_decode(frag).to_lowercase();
                    if !set.contains(&decoded_frag) {
                        unresolved.push(format!("{f}: {target}"));
                    }
                }
            }
        }
    }

    let repo_missing: Vec<String> = missing_paths
        .iter()
        .filter(|(_, _, rel)| !rel.starts_with("../"))
        .map(|(_, _, rel)| rel.clone())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let ignored = gitignored_set(root, &repo_missing);
    let mut host_local = Vec::new();
    for (f, target, rel) in missing_paths {
        if ignored.contains(&rel) || rel.starts_with(&replica_prefix) {
            host_local.push(format!("{f}: {target}"));
        } else {
            unresolved.push(format!("{f}: {target} (no such file)"));
        }
    }

    let unresolved_anchors = if data_readme_present || !unresolved.is_empty() {
        Some(unresolved.len())
    } else {
        None
    };

    Ok(DocsMeasure {
        absent: !data_readme_present,
        path: if data_readme_present {
            None
        } else {
            Some(DATA_README_REL.to_string())
        },
        unresolved_anchors,
        host_local_links: host_local.len(),
        checked,
        skipped_links: skipped,
        unresolved,
        loop_log_behind: measure_loop_log_behind(root, ratchet_file),
        ordering_violations: measure_ordering_violations(root, 300),
    })
}

/// Pure-Rust port of `python/scripts/trace_ordering.py` wired into `ratchet check --quick`
/// (bounded to `limit` `.jsonl` files under `runs/issue17`, returning `0` when absent).
pub fn measure_ordering_violations(root: &Path, limit: usize) -> usize {
    let base = root.join("runs/issue17");
    if !base.is_dir() {
        return 0;
    }
    let mut files = BTreeSet::new();
    fn walk_jsonl(dir: &Path, out: &mut BTreeSet<PathBuf>) {
        let Ok(rd) = fs::read_dir(dir) else { return };
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_dir() {
                walk_jsonl(&p, out);
            } else if p.extension().and_then(|s| s.to_str()) == Some("jsonl") {
                out.insert(p);
            }
        }
    }
    walk_jsonl(&base, &mut files);
    let mut violations = 0usize;
    for path in files.into_iter().take(limit) {
        let Ok(raw) = fs::read(&path) else { continue };
        let content = String::from_utf8_lossy(&raw);
        let mut seen_offsets: std::collections::HashMap<(String, i64, u64), i64> =
            std::collections::HashMap::new();
        let mut run_id: std::collections::HashMap<String, u64> = std::collections::HashMap::new();
        let mut texts: std::collections::HashMap<(String, i64, i64, u64), Option<String>> =
            std::collections::HashMap::new();
        for line in content.lines() {
            if !line.contains("\"event\"") {
                continue;
            }
            let Ok(e) = serde_json::from_str::<serde_json::Value>(line) else {
                continue;
            };
            let Some(obj) = e.as_object() else { continue };
            let event = obj.get("event").and_then(|v| v.as_str());
            let agent = obj.get("agent").and_then(|v| v.as_str());
            if event == Some("agent_started")
                && let Some(ag) = agent
            {
                *run_id.entry(ag.to_string()).or_insert(0) += 1;
                continue;
            }
            if event == Some("ingest")
                && let Some(ag) = agent
            {
                let offset = obj.get("offset").and_then(|v| v.as_i64());
                let epoch = obj.get("epoch").and_then(|v| v.as_i64());
                let text = obj.get("text").and_then(|v| v.as_str()).map(str::to_string);
                let replay = obj.get("replay").and_then(|v| v.as_bool()).unwrap_or(false);
                if let (Some(off), Some(ep)) = (offset, epoch) {
                    let rid = *run_id.get(ag).unwrap_or(&0);
                    let key_id = (ag.to_string(), ep, rid);
                    let prev = *seen_offsets.get(&key_id).unwrap_or(&-1);
                    if off <= prev && !replay {
                        violations += 1;
                    }
                    seen_offsets.insert(key_id, prev.max(off));
                    let tkey = (ag.to_string(), ep, off, rid);
                    if let Some(prev_txt) = texts.get(&tkey) {
                        if *prev_txt != text {
                            violations += 1;
                        }
                    } else {
                        texts.insert(tkey, text);
                    }
                }
            } else if event == Some("decision")
                && let Some(ag) = agent
            {
                let snap = obj.get("snapshot").and_then(|v| v.as_object());
                let offset = snap.and_then(|s| s.get("offset")).and_then(|v| v.as_i64());
                let epoch = snap
                    .and_then(|s| s.get("epoch"))
                    .and_then(|v| v.as_i64())
                    .unwrap_or(0);
                if let Some(off) = offset
                    && off > 0
                {
                    let rid = *run_id.get(ag).unwrap_or(&0);
                    let written = *seen_offsets
                        .get(&(ag.to_string(), epoch, rid))
                        .unwrap_or(&-1);
                    if written < off - 1 {
                        violations += 1;
                    }
                }
            }
        }
    }
    violations
}

/// Pure-Rust equivalent of `ratchet.py check --quick`, reading `ratchet.json["baseline"]`.
pub fn ratchet_check_quick(
    root: &Path,
    ratchet_file: Option<&Path>,
    offline: bool,
) -> Result<RatchetQuickReport> {
    let rpath: PathBuf = ratchet_file
        .map(Path::to_path_buf)
        .unwrap_or_else(|| root.join("ratchet.json"));
    let parsed: serde_json::Value = if rpath.is_file() {
        serde_json::from_str(&fs::read_to_string(&rpath)?)?
    } else {
        serde_json::json!({"baseline": {}, "ledger": []})
    };
    let baseline = parsed.get("baseline").unwrap_or(&parsed);

    let git = measure_git(root, offline)?;
    let reg_path = root.join(DEFAULT_REGISTRY_REL);
    let registry = if reg_path.is_file() {
        Some(registry_status(&reg_path)?)
    } else {
        None
    };
    let bundle = measure_bundle(root, DEFAULT_BUNDLE_REL)?;
    let docs = measure_docs(root, &rpath)?;

    let mut rows = Vec::new();
    let mut regressed = Vec::new();
    let mut state_blocks = Vec::new();

    // Git state rows (STATE blocks lock-in, never regressions)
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

    // Registry rows (matching REGISTRY_COUNTS order in ratchet.py)
    let reg_base = baseline.get("registry");
    let reg_counts: [(&str, Option<usize>); 5] = match &registry {
        Some(reg) => [
            ("unreplicated", Some(reg.unreplicated.len())),
            ("missing", Some(reg.missing.len())),
            ("mismatch", Some(reg.mismatch.len())),
            ("stale", Some(reg.stale.len())),
            ("unavailable", Some(reg.unavailable.len())),
        ],
        None => [
            ("unreplicated", None),
            ("missing", None),
            ("mismatch", None),
            ("stale", None),
            ("unavailable", None),
        ],
    };
    for (k, obs_opt) in reg_counts {
        let base = reg_base.and_then(|m| m.get(k)).and_then(|v| v.as_u64());
        let status = match (obs_opt, base) {
            (None, _) => "ABSENT",
            (Some(_), None) => "NEW",
            (Some(obs), Some(b)) if (obs as u64) <= b => "OK",
            (Some(_), Some(_)) => {
                regressed.push(format!("registry.{k}"));
                "REGRESSED"
            }
        };
        rows.push(RatchetRow {
            metric: format!("registry.{k}"),
            kind: "max".into(),
            baseline: base.map(Into::into).unwrap_or(serde_json::Value::Null),
            observed: obs_opt.map(Into::into).unwrap_or(serde_json::Value::Null),
            status: status.into(),
        });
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
            .map(str::to_string);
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

    // Docs rows
    let anchors_status = match docs.unresolved_anchors {
        None => "ABSENT",
        Some(0) => "OK",
        Some(_) => {
            regressed.push("docs.unresolved_anchors".into());
            "REGRESSED"
        }
    };
    rows.push(RatchetRow {
        metric: "docs.unresolved_anchors".into(),
        kind: "zero".into(),
        baseline: serde_json::json!(0),
        observed: docs
            .unresolved_anchors
            .map(Into::into)
            .unwrap_or(serde_json::Value::Null),
        status: anchors_status.into(),
    });

    let ll_status = if docs.loop_log_behind == 0 {
        "OK"
    } else {
        regressed.push("docs.loop_log_behind".into());
        "REGRESSED"
    };
    rows.push(RatchetRow {
        metric: "docs.loop_log_behind".into(),
        kind: "zero".into(),
        baseline: serde_json::json!(0),
        observed: serde_json::json!(docs.loop_log_behind),
        status: ll_status.into(),
    });

    let ord_status = if docs.ordering_violations == 0 {
        "OK"
    } else {
        regressed.push("docs.ordering_violations".into());
        "REGRESSED"
    };
    rows.push(RatchetRow {
        metric: "docs.ordering_violations".into(),
        kind: "zero".into(),
        baseline: serde_json::json!(0),
        observed: serde_json::json!(docs.ordering_violations),
        status: ord_status.into(),
    });

    let host = short_hostname();
    let head = git.head.clone();
    let clean = git.dirty.is_empty();
    let loop_log_behind = docs.loop_log_behind;

    Ok(RatchetQuickReport {
        ok: regressed.is_empty(),
        host,
        head,
        clean,
        quick: true,
        measured_at: Utc::now().format("%Y-%m-%dT%H:%M:%S+00:00").to_string(),
        regressed,
        state_blocks,
        git,
        registry,
        bundle,
        docs,
        loop_log_behind,
        rows,
    })
}

/// Format a human-readable ratchet table matching `ratchet.py:print_table`.
pub fn format_ratchet_table(rep: &RatchetQuickReport) -> String {
    fn fmt_val(v: &serde_json::Value) -> String {
        match v {
            serde_json::Value::Null => "-".to_string(),
            serde_json::Value::String(s) => {
                if s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()) {
                    format!("{}…", &s[..12])
                } else {
                    s.clone()
                }
            }
            other => other.to_string(),
        }
    }

    let mut out = String::new();
    let head_short = &rep.git.head[..rep.git.head.len().min(12)];
    let remote_short = rep
        .git
        .remote_sha
        .as_deref()
        .map(|s| {
            if s.len() >= 12 {
                format!("{}…", &s[..12])
            } else {
                s.to_string()
            }
        })
        .unwrap_or_else(|| "-".to_string());
    out.push_str(&format!(
        "host {}  HEAD {}  remote main {}  quick  {}\n",
        rep.host, head_short, remote_short, rep.measured_at
    ));
    let w = rep.rows.iter().map(|r| r.metric.len()).max().unwrap_or(20);
    out.push_str(&format!(
        "{:<w$}  {:>14}  {:>14}  status\n",
        "metric", "baseline", "observed"
    ));
    for r in &rep.rows {
        out.push_str(&format!(
            "{:<w$}  {:>14}  {:>14}  {}\n",
            r.metric,
            fmt_val(&r.baseline),
            fmt_val(&r.observed),
            r.status
        ));
    }
    for u in &rep.docs.unresolved {
        out.push_str(&format!("  unresolved anchor: {u}\n"));
    }
    let res = if rep.regressed.is_empty() {
        "OK".to_string()
    } else {
        format!("REGRESSED ({})", rep.regressed.join(", "))
    };
    let state = if rep.state_blocks.is_empty() {
        String::new()
    } else {
        format!("; STATE blocks lock-in ({})", rep.state_blocks.join(", "))
    };
    out.push_str(&format!("RESULT: {res}{state}\n"));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn github_slug_and_anchors_match_ratchet_py() {
        assert_eq!(github_slug("Hello, World! (v2)"), "hello-world-v2");
        assert_eq!(
            github_slug("Phase_2: `alpha` & Beta"),
            "phase_2-alpha--beta"
        );
        let (heads, _) =
            md_blocks("# Foo\n## Foo\n```md\n# NotAHeading\n```\n## Bar [link](x.md)\n");
        assert_eq!(heads, vec!["Foo", "Foo", "Bar link"]);
        let a = anchors_of(&heads);
        assert!(a.contains("foo"));
        assert!(a.contains("foo-1"));
        assert!(a.contains("bar-link"));
        assert!(!a.contains("notaheading"));
    }

    #[test]
    fn ratchet_check_quick_runs_cleanly_on_repo() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .to_path_buf();
        let rep = ratchet_check_quick(&root, None, true).unwrap();
        // Registry baselines must be read from ratchet.json["baseline"]["registry"] (not null!)
        let reg_row = rep
            .rows
            .iter()
            .find(|r| r.metric == "registry.stale")
            .unwrap();
        assert_eq!(reg_row.baseline, serde_json::json!(0));
        assert_eq!(reg_row.status, "OK");
    }
}
