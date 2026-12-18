//! Bit-for-bit `python/scripts/registry.py` custody digests (parallelized via `rayon`),
//! `data/registry.jsonl` verification, and safe `artifact_store` freeze name validation (`#132`, `#135`).

use anyhow::{Context, Result, bail};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read};
use std::path::{Component, Path, PathBuf};

/// Compute the lowercase hex SHA-256 digest of a regular file (1 MiB streaming buffer).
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

/// Normalize a relative path lexically (matching Python's `os.path.normpath`).
fn lexical_normpath(path: &str) -> String {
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
            // Check whether target is a directory (like Python `os.walk` puts symlinked dirs in `dirs`).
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

/// Bit-for-bit equivalent of `python/scripts/registry.py:tree_digest`, hashing files in parallel
/// with `rayon` and combining lines in deterministic `os.walk` traversal order.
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

    // Hash all entries in parallel, preserving exact index order.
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

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct RegistryLocation {
    pub host: String,
    pub path: String,
    pub bytes: Option<u64>,
    pub files: Option<u64>,
    pub tree_sha256: Option<String>,
    pub status: Option<String>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct RegistryEntry {
    pub id: String,
    pub kind: Option<String>,
    pub bytes: Option<u64>,
    pub files: Option<u64>,
    pub tree_sha256: Option<String>,
    #[serde(default)]
    pub locations: Vec<RegistryLocation>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegistryStatusSummary {
    pub entries: usize,
    pub unreplicated: Vec<String>,
    pub missing: Vec<String>,
    pub mismatch: Vec<String>,
    pub unavailable: Vec<String>,
    pub per_host_ok: BTreeMap<String, usize>,
}

/// Audit `data/registry.jsonl` purely locally (zero network/SSH, zero contact with `linux-host-a`).
pub fn registry_status(registry_path: &Path) -> Result<RegistryStatusSummary> {
    let f = File::open(registry_path)
        .with_context(|| format!("open registry {}", registry_path.display()))?;
    let mut entries = 0usize;
    let mut unreplicated = Vec::new();
    let mut missing = Vec::new();
    let mut mismatch = Vec::new();
    let mut unavailable = Vec::new();
    let mut per_host_ok: BTreeMap<String, usize> = BTreeMap::new();

    for (line_no, line) in BufReader::new(f).lines().enumerate() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let entry: RegistryEntry = serde_json::from_str(trimmed)
            .with_context(|| format!("parse {} line {}", registry_path.display(), line_no + 1))?;
        entries += 1;
        let mut ok_hosts = 0usize;
        for loc in &entry.locations {
            match loc.status.as_deref() {
                Some("ok") => {
                    ok_hosts += 1;
                    *per_host_ok.entry(loc.host.clone()).or_insert(0) += 1;
                }
                Some("missing") => missing.push(format!("{}@{}", entry.id, loc.host)),
                Some("mismatch") => mismatch.push(format!("{}@{}", entry.id, loc.host)),
                Some("unavailable") => unavailable.push(format!("{}@{}", entry.id, loc.host)),
                _ => {}
            }
        }
        if ok_hosts < 2 {
            unreplicated.push(entry.id);
        }
    }

    Ok(RegistryStatusSummary {
        entries,
        unreplicated,
        missing,
        mismatch,
        unavailable,
        per_host_ok,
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
    fn freeze_name_blocks_traversal() {
        assert!(validate_freeze_name("checkpoint-01").is_ok());
        assert!(validate_freeze_name("").is_err());
        assert!(validate_freeze_name("..").is_err());
        assert!(validate_freeze_name("../escape").is_err());
        assert!(validate_freeze_name("a/b").is_err());
        assert!(validate_freeze_name("a\\b").is_err());
    }

    #[test]
    fn tree_digest_skips_sock_lock_pycache_and_is_deterministic() {
        let dir = std::env::temp_dir().join(format!("rsi_tools_digest_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("__pycache__")).unwrap();
        fs::create_dir_all(dir.join("sub")).unwrap();
        fs::write(dir.join("a.txt"), b"hello").unwrap();
        fs::write(dir.join("sub/b.txt"), b"world!").unwrap();
        fs::write(dir.join("ignored.lock"), b"lock").unwrap();
        fs::write(dir.join("__pycache__/x.pyc"), b"pyc").unwrap();

        let d1 = tree_digest(&dir).unwrap();
        let d2 = tree_digest(&dir).unwrap();
        assert_eq!(d1, d2);
        assert!(d1.exists);
        assert_eq!(d1.dir, Some(true));
        assert_eq!(d1.files, Some(2));
        assert_eq!(d1.bytes, Some(11));
        assert_eq!(d1.tree_sha256.as_ref().unwrap().len(), 64);

        let _ = fs::remove_dir_all(&dir);
    }
}
