//! Pure-Rust custody digests, `data/registry.jsonl` status & verification (`python/scripts/registry.py` parity).

use anyhow::{Context, Result, bail};
use chrono::Utc;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read};
use std::path::{Component, Path, PathBuf};

pub const DEFAULT_REGISTRY_REL: &str = "data/registry.jsonl";
pub const REPLICA_ROOT: &str = "rwkv-clm-data";

/// Compute lowercase hex SHA-256 of a regular file (1 MiB streaming buffer).
pub fn file_sha256(path: &Path) -> Result<String> {
    let mut f = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex_lower(&hasher.finalize()))
}

pub fn sha256_bytes(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex_lower(&hasher.finalize())
}

pub fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Matches `SKIP = re.compile(r"(\.sock|\.lock|/__pycache__/.*)$")` on `"/" + rel`.
fn should_skip_rel(rel: &str) -> bool {
    let with_slash = format!("/{rel}");
    with_slash.ends_with(".sock")
        || with_slash.ends_with(".lock")
        || with_slash.contains("/__pycache__/")
}

/// Normalize a relative path lexically (matching Python `os.path.normpath`).
pub fn lexical_normpath(path: &str) -> String {
    let mut stack: Vec<&str> = Vec::new();
    for part in path.split('/') {
        match part {
            "" | "." => {}
            ".." => {
                if let Some(&last) = stack.last() {
                    if last != ".." {
                        stack.pop();
                    } else {
                        stack.push("..");
                    }
                } else {
                    stack.push("..");
                }
            }
            other => stack.push(other),
        }
    }
    if stack.is_empty() {
        ".".to_string()
    } else {
        stack.join("/")
    }
}

/// Whether symlink `link` (inside `root`) lexically escapes `root` (`registry.py:link_escapes`, `#132`).
pub fn link_escapes(root: &Path, link: &Path) -> Result<bool> {
    let target = fs::read_link(link).with_context(|| format!("readlink {}", link.display()))?;
    if target.is_absolute() {
        return Ok(true);
    }
    let rel = link
        .strip_prefix(root)
        .unwrap_or(link)
        .to_string_lossy()
        .replace('\\', "/");
    let parent = match rel.rfind('/') {
        Some(idx) => &rel[..idx],
        None => "",
    };
    let joined = if parent.is_empty() {
        target.to_string_lossy().replace('\\', "/")
    } else {
        format!("{parent}/{}", target.to_string_lossy().replace('\\', "/"))
    };
    let norm = lexical_normpath(&joined);
    Ok(norm == ".." || norm.starts_with("../"))
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TreeDigest {
    pub exists: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dir: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub files: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tree_sha256: Option<String>,
}

enum EntryKind {
    File,
    Symlink,
}

fn walk_collect(
    root: &Path,
    dir: &Path,
    items: &mut Vec<(String, PathBuf, EntryKind)>,
) -> Result<()> {
    let mut subdirs: Vec<(String, PathBuf)> = Vec::new();
    let mut names: Vec<(String, PathBuf, EntryKind)> = Vec::new();

    for entry in fs::read_dir(dir).with_context(|| format!("read_dir {}", dir.display()))? {
        let entry = entry?;
        let fname = entry.file_name().to_string_lossy().into_owned();
        let path = entry.path();
        let meta = fs::symlink_metadata(&path)?;
        let ft = meta.file_type();
        if ft.is_symlink() {
            let points_to_dir = fs::metadata(&path).map(|m| m.is_dir()).unwrap_or(false);
            if points_to_dir {
                if link_escapes(root, &path)? {
                    names.push((fname, path, EntryKind::Symlink));
                }
            } else {
                names.push((fname, path, EntryKind::Symlink));
            }
        } else if ft.is_dir() {
            subdirs.push((fname, path));
        } else if ft.is_file() {
            names.push((fname, path, EntryKind::File));
        }
    }

    subdirs.sort_by(|a, b| a.0.cmp(&b.0));
    names.sort_by(|a, b| a.0.cmp(&b.0));

    for (_, p, kind) in names {
        let rel = p
            .strip_prefix(root)
            .unwrap_or(&p)
            .to_string_lossy()
            .replace('\\', "/");
        if should_skip_rel(&rel) {
            continue;
        }
        items.push((rel, p, kind));
    }
    for (_, sub) in subdirs {
        walk_collect(root, &sub, items)?;
    }
    Ok(())
}

/// Bit-for-bit equivalent of `python/scripts/registry.py:tree_digest`.
pub fn tree_digest(path: &Path) -> Result<TreeDigest> {
    let meta = match fs::symlink_metadata(path) {
        Ok(m) => m,
        Err(_) => {
            return Ok(TreeDigest {
                exists: false,
                dir: None,
                bytes: None,
                files: None,
                tree_sha256: None,
            });
        }
    };
    let is_dir = meta.is_dir() && !meta.file_type().is_symlink();
    let mut items: Vec<(String, PathBuf, EntryKind)> = Vec::new();
    if is_dir {
        walk_collect(path, path, &mut items)?;
    } else {
        let base = path
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        let kind = if meta.file_type().is_symlink() {
            EntryKind::Symlink
        } else {
            EntryKind::File
        };
        items.push((base, path.to_path_buf(), kind));
    }

    let hashed: Result<Vec<(String, String, u64)>> = items
        .par_iter()
        .map(|(rel, p, kind)| match kind {
            EntryKind::Symlink => {
                let target = fs::read_link(p)?;
                Ok((
                    rel.clone(),
                    format!("link:{}", target.to_string_lossy()),
                    0u64,
                ))
            }
            EntryKind::File => {
                let d = file_sha256(p)?;
                let sz = fs::metadata(p)?.len();
                Ok((rel.clone(), d, sz))
            }
        })
        .collect();
    let hashed = hashed?;

    let mut h = Sha256::new();
    let mut total_bytes = 0u64;
    let count = hashed.len() as u64;
    for (rel, digest, sz) in hashed {
        total_bytes += sz;
        h.update(rel.as_bytes());
        h.update(b"\0");
        h.update(digest.as_bytes());
        h.update(b"\n");
    }

    Ok(TreeDigest {
        exists: true,
        dir: Some(is_dir),
        bytes: Some(total_bytes),
        files: Some(count),
        tree_sha256: Some(hex_lower(&h.finalize())),
    })
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
pub struct RegistryOrigin {
    pub host: String,
    pub path: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct RegistryLocation {
    pub host: String,
    pub path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub files: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tree_sha256: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dir: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verified_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub status: Option<String>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct RegistryEntry {
    pub id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub privacy: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub files: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tree_sha256: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub origin: Option<RegistryOrigin>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub part_of: Option<String>,
    #[serde(default)]
    pub locations: Vec<RegistryLocation>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegistryStatusSummary {
    pub entries: usize,
    pub bytes: u64,
    pub unreplicated: Vec<String>,
    pub missing: Vec<String>,
    pub mismatch: Vec<String>,
    pub stale: Vec<String>,
    pub unavailable: Vec<String>,
    pub per_host_ok: BTreeMap<String, usize>,
}

pub fn load_registry_entries(registry_path: &Path) -> Result<Vec<RegistryEntry>> {
    let f = File::open(registry_path)
        .with_context(|| format!("open registry {}", registry_path.display()))?;
    let mut entries = Vec::new();
    for (line_no, line) in BufReader::new(f).lines().enumerate() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let entry: RegistryEntry = serde_json::from_str(trimmed)
            .with_context(|| format!("parse {} line {}", registry_path.display(), line_no + 1))?;
        entries.push(entry);
    }
    Ok(entries)
}

/// Audit `data/registry.jsonl` purely locally (exact parity with `registry.py:status`, including `stale`).
pub fn registry_status(registry_path: &Path) -> Result<RegistryStatusSummary> {
    let entries = load_registry_entries(registry_path)?;
    let mut total_bytes = 0u64;
    let mut unreplicated = Vec::new();
    let mut missing = Vec::new();
    let mut mismatch = Vec::new();
    let mut stale = Vec::new();
    let mut unavailable = Vec::new();
    let mut per_host_ok: BTreeMap<String, usize> = BTreeMap::new();

    for entry in &entries {
        let mut ok_hosts: BTreeSet<&str> = BTreeSet::new();
        for loc in &entry.locations {
            match loc.status.as_deref() {
                Some("ok") => {
                    ok_hosts.insert(&loc.host);
                    if entry.part_of.is_none() {
                        *per_host_ok.entry(loc.host.clone()).or_insert(0) += 1;
                    }
                }
                Some("missing") => missing.push(format!("{}:{}", loc.host, loc.path)),
                Some("mismatch") => mismatch.push(format!("{}:{}", loc.host, loc.path)),
                Some("stale") => stale.push(format!("{}:{}", loc.host, loc.path)),
                Some("unavailable") => unavailable.push(format!("{}:{}", loc.host, loc.path)),
                _ => {}
            }
        }
        if ok_hosts.len() < 2 {
            unreplicated.push(entry.id.clone());
        }
        if entry.part_of.is_none() {
            total_bytes += entry.bytes.unwrap_or(0);
        }
    }

    Ok(RegistryStatusSummary {
        entries: entries.len(),
        bytes: total_bytes,
        unreplicated,
        missing,
        mismatch,
        stale,
        unavailable,
        per_host_ok,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegistryVerifyItem {
    pub id: String,
    pub host: String,
    pub path: String,
    pub status: String,
    pub expected_sha256: Option<String>,
    pub observed_sha256: Option<String>,
    pub bytes: Option<u64>,
    pub files: Option<u64>,
    pub verified_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegistryVerifyReport {
    pub ok: bool,
    pub host: String,
    pub checked: usize,
    pub ok_count: usize,
    pub not_ok_count: usize,
    pub skipped_other_hosts: usize,
    pub items: Vec<RegistryVerifyItem>,
}

fn expand_registry_path(repo_root: &Path, raw: &str) -> PathBuf {
    if let Some(rest) = raw.strip_prefix("~/")
        && let Ok(home) = std::env::var("HOME")
    {
        return PathBuf::from(home).join(rest);
    }
    let p = Path::new(raw);
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        repo_root.join(p)
    }
}

/// Pure-Rust local verification matching `python/scripts/registry.py verify --host <host> [--id ...]`.
///
/// Recomputes `tree_digest` for every recorded non-`unavailable` location on `local_host`
/// (without SSH/network calls) and compares against each entry's canonical `tree_sha256`.
/// Never mutates `data/registry.jsonl` unless `write_back` is explicitly true.
pub fn registry_verify_local(
    repo_root: &Path,
    registry_path: &Path,
    local_host: &str,
    ids_filter: Option<&[String]>,
    write_back: bool,
) -> Result<RegistryVerifyReport> {
    let raw_lines = fs::read_to_string(registry_path)
        .with_context(|| format!("read registry {}", registry_path.display()))?;
    let mut raw_entries: Vec<serde_json::Value> = Vec::new();
    for (line_no, line) in raw_lines.lines().enumerate() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        let v: serde_json::Value = serde_json::from_str(t)
            .with_context(|| format!("parse {} line {}", registry_path.display(), line_no + 1))?;
        raw_entries.push(v);
    }

    let id_set: Option<BTreeSet<&str>> =
        ids_filter.map(|ids| ids.iter().map(String::as_str).collect());
    let now_iso = Utc::now().format("%Y-%m-%dT%H:%M:%S+00:00").to_string();

    let mut items = Vec::new();
    let mut skipped_other_hosts = 0usize;
    let mut ok_count = 0usize;
    let mut not_ok_count = 0usize;

    for entry in &mut raw_entries {
        let eid = entry
            .get("id")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        if let Some(ref set) = id_set
            && !set.contains(eid.as_str())
        {
            continue;
        }
        let canonical_sha = entry
            .get("tree_sha256")
            .and_then(|v| v.as_str())
            .map(str::to_string);
        let origin_host = entry
            .get("origin")
            .and_then(|o| o.get("host"))
            .and_then(|v| v.as_str())
            .map(str::to_string);
        let origin_path = entry
            .get("origin")
            .and_then(|o| o.get("path"))
            .and_then(|v| v.as_str())
            .map(str::to_string);

        let mut origin_updated: Option<(String, u64, u64)> = None;

        if let Some(locs) = entry.get_mut("locations").and_then(|v| v.as_array_mut()) {
            for loc in locs.iter_mut() {
                if loc.get("status").and_then(|v| v.as_str()) == Some("unavailable") {
                    continue;
                }
                let host = loc
                    .get("host")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                let path_str = loc
                    .get("path")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                if host != local_host {
                    skipped_other_hosts += 1;
                    continue;
                }

                let resolved = expand_registry_path(repo_root, &path_str);
                let td = tree_digest(&resolved)?;
                let is_origin = origin_host.as_deref() == Some(host.as_str())
                    && origin_path.as_deref() == Some(path_str.as_str());

                let status = if !td.exists {
                    "missing".to_string()
                } else if td.tree_sha256 == canonical_sha {
                    "ok".to_string()
                } else if is_origin && write_back {
                    // Origin grew/changed: canonical becomes observed when write_back is enabled
                    origin_updated = Some((
                        td.tree_sha256.clone().unwrap_or_default(),
                        td.bytes.unwrap_or(0),
                        td.files.unwrap_or(0),
                    ));
                    "ok".to_string()
                } else {
                    "mismatch".to_string()
                };

                if status == "ok" {
                    ok_count += 1;
                } else {
                    not_ok_count += 1;
                }

                if write_back && let Some(obj) = loc.as_object_mut() {
                    obj.insert(
                        "verified_at".to_string(),
                        serde_json::Value::String(now_iso.clone()),
                    );
                    obj.insert(
                        "status".to_string(),
                        serde_json::Value::String(status.clone()),
                    );
                    if td.exists {
                        if let Some(b) = td.bytes {
                            obj.insert("bytes".to_string(), serde_json::json!(b));
                        }
                        if let Some(f) = td.files {
                            obj.insert("files".to_string(), serde_json::json!(f));
                        }
                        if let Some(ref s) = td.tree_sha256 {
                            obj.insert("tree_sha256".to_string(), serde_json::json!(s));
                        }
                    }
                }

                items.push(RegistryVerifyItem {
                    id: eid.clone(),
                    host,
                    path: path_str,
                    status,
                    expected_sha256: canonical_sha.clone(),
                    observed_sha256: td.tree_sha256,
                    bytes: td.bytes,
                    files: td.files,
                    verified_at: now_iso.clone(),
                });
            }
        }

        if write_back
            && let Some((new_sha, new_bytes, new_files)) = origin_updated
            && let Some(eobj) = entry.as_object_mut()
        {
            eobj.insert("tree_sha256".to_string(), serde_json::json!(new_sha));
            eobj.insert("bytes".to_string(), serde_json::json!(new_bytes));
            eobj.insert("files".to_string(), serde_json::json!(new_files));
            if let Some(locs) = eobj.get_mut("locations").and_then(|v| v.as_array_mut()) {
                for loc in locs.iter_mut() {
                    if loc.get("tree_sha256").and_then(|v| v.as_str()) != Some(new_sha.as_str())
                        && loc.get("status").and_then(|v| v.as_str()) == Some("ok")
                        && let Some(obj) = loc.as_object_mut()
                    {
                        obj.insert("status".to_string(), serde_json::json!("stale"));
                    }
                }
            }
        }
    }

    if write_back {
        raw_entries.sort_by(|a, b| {
            let ka = a.get("id").and_then(|v| v.as_str()).unwrap_or("");
            let kb = b.get("id").and_then(|v| v.as_str()).unwrap_or("");
            ka.cmp(kb)
        });
        let tmp = PathBuf::from(format!("{}.tmp", registry_path.display()));
        let mut out = String::new();
        for e in &raw_entries {
            out.push_str(&serde_json::to_string(e)?);
            out.push('\n');
        }
        fs::write(&tmp, out)?;
        fs::rename(&tmp, registry_path)?;
    }

    Ok(RegistryVerifyReport {
        ok: not_ok_count == 0,
        host: local_host.to_string(),
        checked: items.len(),
        ok_count,
        not_ok_count,
        skipped_other_hosts,
        items,
    })
}

/// Validate a safe single-component artifact freeze name (`artifact_store.py:freeze`, `#135`).
pub fn validate_freeze_name(name: &str) -> Result<&str> {
    if name.is_empty() || name.contains('/') || name.contains('\\') || name == "." || name == ".." {
        bail!("invalid artifact freeze name {name:?}: path traversal or empty name refused");
    }
    let p = Path::new(name);
    let mut comps = p.components();
    match (comps.next(), comps.next()) {
        (Some(Component::Normal(_)), None) => Ok(name),
        _ => bail!("invalid artifact freeze name {name:?}: must be a single normal path component"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_status_and_local_verify_work_on_synthetic_registry() {
        let dir = std::env::temp_dir().join(format!("rsi_gov_reg_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("runs/sample")).unwrap();
        fs::write(dir.join("runs/sample/a.txt"), b"payload-data").unwrap();
        let td = tree_digest(&dir.join("runs/sample")).unwrap();
        let sha = td.tree_sha256.clone().unwrap();

        let reg_path = dir.join("registry.jsonl");
        let entry = serde_json::json!({
            "id": "runs/sample",
            "kind": "raw",
            "privacy": "synthetic",
            "bytes": td.bytes,
            "files": td.files,
            "tree_sha256": sha,
            "origin": {"host": "linux-host-b", "path": "runs/sample"},
            "locations": [
                {"host": "linux-host-b", "path": "runs/sample", "bytes": td.bytes, "files": td.files, "tree_sha256": sha, "status": "ok"},
                {"host": "gb10-node-3", "path": "~/rwkv-clm-data/linux-host-b/runs/sample", "bytes": td.bytes, "files": td.files, "tree_sha256": sha, "status": "ok"}
            ]
        });
        fs::write(&reg_path, format!("{entry}\n")).unwrap();

        let st = registry_status(&reg_path).unwrap();
        assert_eq!(st.entries, 1);
        assert!(st.unreplicated.is_empty());
        assert!(st.stale.is_empty());

        let rep = registry_verify_local(&dir, &reg_path, "linux-host-b", None, false).unwrap();
        assert!(rep.ok);
        assert_eq!(rep.ok_count, 1);
        assert_eq!(rep.skipped_other_hosts, 1);

        // Tamper with local file -> mismatch detected without modifying registry
        fs::write(dir.join("runs/sample/a.txt"), b"tampered").unwrap();
        let rep_bad = registry_verify_local(&dir, &reg_path, "linux-host-b", None, false).unwrap();
        assert!(!rep_bad.ok);
        assert_eq!(rep_bad.not_ok_count, 1);
        assert_eq!(rep_bad.items[0].status, "mismatch");

        let _ = fs::remove_dir_all(&dir);
    }
}
