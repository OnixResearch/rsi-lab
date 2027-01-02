use anyhow::{Context, Result, bail};
use std::collections::BTreeMap;
use std::fmt;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

pub const PYTHON_RATCHET_REL: &str = "python_ratchet.json";
pub const REQUIRED_BANNED_EXTENSIONS: [&str; 3] = ["py", "pyi", "ipynb"];
const MAX_JSON_DEPTH: usize = 16;
const MAX_JSON_ITEMS: usize = 1024;
const SUBMODULE_GITLINK_MODE: &str = "160000";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PythonRatchetConfig {
    pub policy: String,
    pub allowed_code_extensions: Vec<String>,
    pub banned_new_extensions: Vec<String>,
    pub max_py_files: usize,
    pub max_py_loc: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RatchetCeilingMetric {
    MaxPyFiles,
    MaxPyLoc,
}

impl fmt::Display for RatchetCeilingMetric {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MaxPyFiles => f.write_str("max_py_files"),
            Self::MaxPyLoc => f.write_str("max_py_loc"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RatchetViolation {
    NewPythonFileForbidden(String),
    PyFileCountExceeded {
        current: usize,
        max: usize,
    },
    PyLocExceeded {
        current: usize,
        max: usize,
    },
    RatchetCeilingRaised {
        metric: RatchetCeilingMetric,
        head: usize,
        staged: usize,
    },
    BannedExtensionRemoved {
        extension: String,
    },
}

impl fmt::Display for RatchetViolation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NewPythonFileForbidden(path) => write!(
                f,
                "NewPythonFileForbidden: {path} (new Python files are banned; use .rs, .nssa, .nsrc, or .ncl)"
            ),
            Self::PyFileCountExceeded { current, max } => write!(
                f,
                "PyFileCountExceeded: indexed Python files {current} exceeds ceiling {max}"
            ),
            Self::PyLocExceeded { current, max } => write!(
                f,
                "PyLocExceeded: indexed Python LOC {current} exceeds ceiling {max}"
            ),
            Self::RatchetCeilingRaised {
                metric,
                head,
                staged,
            } => write!(
                f,
                "RatchetCeilingRaised: staged {metric} ({staged}) exceeds HEAD ceiling ({head}); ratchet is strictly monotonic"
            ),
            Self::BannedExtensionRemoved { extension } => write!(
                f,
                "BannedExtensionRemoved: banned extension '{extension}' was removed from python_ratchet.json"
            ),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RatchetReport {
    pub policy: String,
    pub current_py_files: usize,
    pub max_py_files: usize,
    pub current_py_loc: usize,
    pub max_py_loc: usize,
    pub violations: Vec<RatchetViolation>,
}

impl RatchetReport {
    #[must_use]
    pub fn is_ok(&self) -> bool {
        self.violations.is_empty()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexedFileEntry {
    pub mode: String,
    pub oid: String,
    pub path: String,
}

#[must_use]
fn normalize_extension(ext: &str) -> String {
    ext.trim().trim_start_matches('.').to_ascii_lowercase()
}

#[must_use]
fn path_extension_lower(path: &str) -> Option<String> {
    Path::new(path)
        .extension()
        .and_then(|ext| ext.to_str())
        .map(str::to_ascii_lowercase)
}

#[must_use]
fn is_banned_extension(ext: &str, banned: &[String]) -> bool {
    let target = normalize_extension(ext);
    if target.is_empty() {
        return false;
    }
    banned
        .iter()
        .any(|item| normalize_extension(item) == target)
}

/// Computes the union of required, staged, and HEAD banned extensions so self-tampering
/// `banned_new_extensions` cannot suppress file-counting or new-file rejection.
#[must_use]
pub fn effective_banned_extensions(
    ratchet_cfg: &PythonRatchetConfig,
    head_cfg: Option<&PythonRatchetConfig>,
) -> Vec<String> {
    let mut out = Vec::new();
    let mut push_unique = |raw: &str| {
        let norm = normalize_extension(raw);
        if !norm.is_empty() && !out.iter().any(|existing| existing == &norm) {
            out.push(norm);
        }
    };
    for req in REQUIRED_BANNED_EXTENSIONS {
        push_unique(req);
    }
    for ext in &ratchet_cfg.banned_new_extensions {
        push_unique(ext);
    }
    if let Some(head) = head_cfg {
        for ext in &head.banned_new_extensions {
            push_unique(ext);
        }
    }
    out
}

/// Filters indexed entries case-insensitively by banned extensions, skipping gitlinks
/// and deduplicating unmerged paths deterministically.
#[must_use]
pub fn filter_tracked_banned_entries<'a>(
    entries: &'a [IndexedFileEntry],
    banned_extensions: &[String],
) -> BTreeMap<&'a str, &'a str> {
    let mut matched = BTreeMap::new();
    for entry in entries {
        if entry.mode == SUBMODULE_GITLINK_MODE {
            continue;
        }
        if let Some(ext) = path_extension_lower(&entry.path)
            && is_banned_extension(&ext, banned_extensions)
        {
            matched.insert(entry.path.as_str(), entry.oid.as_str());
        }
    }
    matched
}

fn check_self_tamper_violations(
    ratchet_cfg: &PythonRatchetConfig,
    head_cfg: Option<&PythonRatchetConfig>,
    violations: &mut Vec<RatchetViolation>,
) {
    for req in REQUIRED_BANNED_EXTENSIONS {
        if !is_banned_extension(req, &ratchet_cfg.banned_new_extensions) {
            violations.push(RatchetViolation::BannedExtensionRemoved {
                extension: req.to_string(),
            });
        }
    }

    let Some(head) = head_cfg else {
        return;
    };

    if ratchet_cfg.max_py_files > head.max_py_files {
        violations.push(RatchetViolation::RatchetCeilingRaised {
            metric: RatchetCeilingMetric::MaxPyFiles,
            head: head.max_py_files,
            staged: ratchet_cfg.max_py_files,
        });
    }
    if ratchet_cfg.max_py_loc > head.max_py_loc {
        violations.push(RatchetViolation::RatchetCeilingRaised {
            metric: RatchetCeilingMetric::MaxPyLoc,
            head: head.max_py_loc,
            staged: ratchet_cfg.max_py_loc,
        });
    }
    for ext in &head.banned_new_extensions {
        let norm = normalize_extension(ext);
        if norm.is_empty() || REQUIRED_BANNED_EXTENSIONS.contains(&norm.as_str()) {
            continue;
        }
        if !is_banned_extension(&norm, &ratchet_cfg.banned_new_extensions) {
            violations.push(RatchetViolation::BannedExtensionRemoved { extension: norm });
        }
    }
}

/// Pure-core evaluator for the No-New-Python monotonic ratchet and self-tamper guard.
#[must_use]
pub fn evaluate_python_ratchet(
    ratchet_cfg: &PythonRatchetConfig,
    head_cfg: Option<&PythonRatchetConfig>,
    staged_added_paths: &[String],
    current_py_files: usize,
    current_py_loc: usize,
) -> RatchetReport {
    let mut violations = Vec::new();
    check_self_tamper_violations(ratchet_cfg, head_cfg, &mut violations);

    let effective_banned = effective_banned_extensions(ratchet_cfg, head_cfg);
    for path in staged_added_paths {
        if let Some(ext) = path_extension_lower(path)
            && is_banned_extension(&ext, &effective_banned)
        {
            violations.push(RatchetViolation::NewPythonFileForbidden(path.clone()));
        }
    }

    if current_py_files > ratchet_cfg.max_py_files {
        violations.push(RatchetViolation::PyFileCountExceeded {
            current: current_py_files,
            max: ratchet_cfg.max_py_files,
        });
    }
    if current_py_loc > ratchet_cfg.max_py_loc {
        violations.push(RatchetViolation::PyLocExceeded {
            current: current_py_loc,
            max: ratchet_cfg.max_py_loc,
        });
    }

    RatchetReport {
        policy: ratchet_cfg.policy.clone(),
        current_py_files,
        max_py_files: ratchet_cfg.max_py_files,
        current_py_loc,
        max_py_loc: ratchet_cfg.max_py_loc,
        violations,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum JsonValue {
    Object(Vec<(String, JsonValue)>),
    Array(Vec<JsonValue>),
    Str(String),
    Uint(usize),
    Bool(bool),
    Null,
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            bytes: input.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while let Some(&b) = self.bytes.get(self.pos) {
            if matches!(b, b' ' | b'\n' | b'\r' | b'\t') {
                self.pos = self.pos.saturating_add(1);
            } else {
                break;
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn bump(&mut self) -> Option<u8> {
        let b = self.bytes.get(self.pos).copied()?;
        self.pos = self.pos.saturating_add(1);
        Some(b)
    }

    fn expect_byte(&mut self, expected: u8) -> Result<()> {
        match self.bump() {
            Some(actual) if actual == expected => Ok(()),
            Some(actual) => bail!(
                "JSON parse error at byte {}: expected '{}', found '{}'",
                self.pos,
                expected as char,
                actual as char
            ),
            None => bail!("JSON parse error at EOF: expected '{}'", expected as char),
        }
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonValue> {
        if depth > MAX_JSON_DEPTH {
            bail!("JSON parse error: nesting depth exceeds limit {MAX_JSON_DEPTH}");
        }
        self.skip_ws();
        let next_depth = depth.saturating_add(1);
        match self.peek() {
            Some(b'{') => self.parse_object(next_depth),
            Some(b'[') => self.parse_array(next_depth),
            Some(b'"') => self.parse_string().map(JsonValue::Str),
            Some(b'0'..=b'9') => self.parse_uint().map(JsonValue::Uint),
            Some(b't') => self.parse_literal(b"true", JsonValue::Bool(true)),
            Some(b'f') => self.parse_literal(b"false", JsonValue::Bool(false)),
            Some(b'n') => self.parse_literal(b"null", JsonValue::Null),
            Some(other) => bail!(
                "JSON parse error at byte {}: unexpected byte '{}'",
                self.pos,
                other as char
            ),
            None => bail!("JSON parse error: unexpected EOF"),
        }
    }

    fn parse_literal(&mut self, literal: &[u8], value: JsonValue) -> Result<JsonValue> {
        let end = self.pos.saturating_add(literal.len());
        match self.bytes.get(self.pos..end) {
            Some(slice) if slice == literal => {
                self.pos = end;
                Ok(value)
            }
            _ => bail!("JSON parse error at byte {}: invalid literal", self.pos),
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<JsonValue> {
        self.expect_byte(b'{')?;
        self.skip_ws();
        let mut entries = Vec::new();
        if self.peek() == Some(b'}') {
            self.bump();
            return Ok(JsonValue::Object(entries));
        }
        loop {
            if entries.len() >= MAX_JSON_ITEMS {
                bail!("JSON parse error: object exceeds {MAX_JSON_ITEMS} fields");
            }
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            self.expect_byte(b':')?;
            let val = self.parse_value(depth)?;
            entries.push((key, val));
            self.skip_ws();
            match self.bump() {
                Some(b',') => continue,
                Some(b'}') => return Ok(JsonValue::Object(entries)),
                _ => bail!(
                    "JSON parse error at byte {}: expected ',' or '}}'",
                    self.pos
                ),
            }
        }
    }

    fn parse_array(&mut self, depth: usize) -> Result<JsonValue> {
        self.expect_byte(b'[')?;
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.bump();
            return Ok(JsonValue::Array(items));
        }
        loop {
            if items.len() >= MAX_JSON_ITEMS {
                bail!("JSON parse error: array exceeds {MAX_JSON_ITEMS} items");
            }
            let val = self.parse_value(depth)?;
            items.push(val);
            self.skip_ws();
            match self.bump() {
                Some(b',') => continue,
                Some(b']') => return Ok(JsonValue::Array(items)),
                _ => bail!("JSON parse error at byte {}: expected ',' or ']'", self.pos),
            }
        }
    }

    fn parse_escape(&mut self) -> Result<u8> {
        match self.bump() {
            Some(b'"') => Ok(b'"'),
            Some(b'\\') => Ok(b'\\'),
            Some(b'/') => Ok(b'/'),
            Some(b'n') => Ok(b'\n'),
            Some(b'r') => Ok(b'\r'),
            Some(b't') => Ok(b'\t'),
            Some(other) => bail!(
                "JSON parse error at byte {}: unsupported escape '\\{}'",
                self.pos,
                other as char
            ),
            None => bail!("JSON parse error: unterminated escape sequence"),
        }
    }

    fn parse_string(&mut self) -> Result<String> {
        self.expect_byte(b'"')?;
        let mut buf = Vec::new();
        while let Some(b) = self.bump() {
            if b == b'"' {
                return String::from_utf8(buf).context("JSON string is not valid UTF-8");
            }
            if b == b'\\' {
                buf.push(self.parse_escape()?);
                continue;
            }
            if b < 0x20 {
                bail!(
                    "JSON parse error at byte {}: unescaped control char",
                    self.pos
                );
            }
            buf.push(b);
        }
        bail!("JSON parse error: unterminated string literal")
    }

    fn parse_uint(&mut self) -> Result<usize> {
        let start = self.pos;
        while let Some(b) = self.peek() {
            if b.is_ascii_digit() {
                self.pos = self.pos.saturating_add(1);
            } else {
                break;
            }
        }
        let Some(slice) = self.bytes.get(start..self.pos) else {
            bail!("JSON parse error at byte {start}: invalid integer slice");
        };
        let text = std::str::from_utf8(slice).context("JSON integer is not valid UTF-8")?;
        text.parse::<usize>()
            .with_context(|| format!("JSON parse error at byte {start}: invalid integer '{text}'"))
    }
}

fn find_field<'a>(entries: &'a [(String, JsonValue)], name: &str) -> Result<&'a JsonValue> {
    entries
        .iter()
        .find(|(k, _)| k == name)
        .map(|(_, v)| v)
        .with_context(|| format!("{PYTHON_RATCHET_REL}: missing required field '{name}'"))
}

fn expect_string(value: &JsonValue, field: &str) -> Result<String> {
    match value {
        JsonValue::Str(s) => Ok(s.clone()),
        JsonValue::Object(_)
        | JsonValue::Array(_)
        | JsonValue::Uint(_)
        | JsonValue::Bool(_)
        | JsonValue::Null => bail!("{PYTHON_RATCHET_REL}: field '{field}' must be a string"),
    }
}

fn expect_string_array(value: &JsonValue, field: &str) -> Result<Vec<String>> {
    let items = match value {
        JsonValue::Array(items) => items,
        JsonValue::Object(_)
        | JsonValue::Str(_)
        | JsonValue::Uint(_)
        | JsonValue::Bool(_)
        | JsonValue::Null => {
            bail!("{PYTHON_RATCHET_REL}: field '{field}' must be an array of strings")
        }
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        out.push(expect_string(item, field)?);
    }
    Ok(out)
}

fn expect_uint(value: &JsonValue, field: &str) -> Result<usize> {
    match value {
        JsonValue::Uint(n) => Ok(*n),
        JsonValue::Object(_)
        | JsonValue::Array(_)
        | JsonValue::Str(_)
        | JsonValue::Bool(_)
        | JsonValue::Null => {
            bail!("{PYTHON_RATCHET_REL}: field '{field}' must be a non-negative integer")
        }
    }
}

/// Strictly parses `python_ratchet.json` without external JSON dependencies.
pub fn parse_python_ratchet_json(raw: &str) -> Result<PythonRatchetConfig> {
    let mut parser = JsonParser::new(raw);
    let root = parser.parse_value(0)?;
    parser.skip_ws();
    if parser.peek().is_some() {
        bail!(
            "JSON parse error at byte {}: unexpected trailing content",
            parser.pos
        );
    }

    let entries = match root {
        JsonValue::Object(entries) => entries,
        JsonValue::Array(_)
        | JsonValue::Str(_)
        | JsonValue::Uint(_)
        | JsonValue::Bool(_)
        | JsonValue::Null => bail!("{PYTHON_RATCHET_REL}: top-level value must be a JSON object"),
    };

    let policy = expect_string(find_field(&entries, "policy")?, "policy")?;
    if policy.trim().is_empty() {
        bail!("{PYTHON_RATCHET_REL}: field 'policy' must not be empty");
    }
    let allowed_code_extensions = expect_string_array(
        find_field(&entries, "allowed_code_extensions")?,
        "allowed_code_extensions",
    )?;
    let banned_new_extensions = expect_string_array(
        find_field(&entries, "banned_new_extensions")?,
        "banned_new_extensions",
    )?;
    if banned_new_extensions.is_empty() {
        bail!("{PYTHON_RATCHET_REL}: field 'banned_new_extensions' must not be empty");
    }
    let max_py_files = expect_uint(find_field(&entries, "max_py_files")?, "max_py_files")?;
    let max_py_loc = expect_uint(find_field(&entries, "max_py_loc")?, "max_py_loc")?;

    Ok(PythonRatchetConfig {
        policy,
        allowed_code_extensions,
        banned_new_extensions,
        max_py_files,
        max_py_loc,
    })
}

/// Parses NUL-delimited `git ls-files -z -s` output into typed indexed entries.
pub fn parse_ls_files_stage_records(bytes: &[u8]) -> Result<Vec<IndexedFileEntry>> {
    let mut entries = Vec::new();
    for raw in bytes.split(|&b| b == 0) {
        if raw.is_empty() {
            continue;
        }
        let rec = std::str::from_utf8(raw)
            .context("git ls-files -z -s returned non-UTF-8 record during python-ratchet check")?;
        let Some((meta, path)) = rec.split_once('\t') else {
            bail!("malformed git ls-files -s record (missing tab): '{rec}'");
        };
        let mut parts = meta.split_whitespace();
        let Some(mode) = parts.next() else {
            bail!("malformed git ls-files -s record (missing mode): '{rec}'");
        };
        let Some(oid) = parts.next() else {
            bail!("malformed git ls-files -s record (missing oid): '{rec}'");
        };
        let Some(_stage) = parts.next() else {
            bail!("malformed git ls-files -s record (missing stage): '{rec}'");
        };
        entries.push(IndexedFileEntry {
            mode: mode.to_string(),
            oid: oid.to_string(),
            path: path.to_string(),
        });
    }
    Ok(entries)
}

/// Parses framed `git cat-file --batch` stdout and counts total `b'\n'` bytes across blobs.
pub fn parse_cat_file_batch_loc(stdout: &[u8], expected_blobs: usize) -> Result<usize> {
    let mut pos: usize = 0;
    let mut total_loc: usize = 0;
    let mut seen_blobs: usize = 0;

    while pos < stdout.len() {
        let Some(nl_rel) = stdout[pos..].iter().position(|&b| b == b'\n') else {
            bail!("git cat-file --batch output truncated before header newline at byte {pos}");
        };
        let header_end = pos.saturating_add(nl_rel);
        let header = std::str::from_utf8(&stdout[pos..header_end])
            .context("git cat-file --batch header is not valid UTF-8")?;
        let mut parts = header.split_whitespace();
        let Some(oid) = parts.next() else {
            bail!("git cat-file --batch emitted empty header line");
        };
        let Some(kind) = parts.next() else {
            bail!("git cat-file --batch header missing object type: '{header}'");
        };
        if kind != "blob" {
            bail!("git cat-file --batch returned non-blob object '{kind}' for {oid}");
        }
        let Some(size_str) = parts.next() else {
            bail!("git cat-file --batch header missing byte length: '{header}'");
        };
        let size = size_str
            .parse::<usize>()
            .with_context(|| format!("invalid git cat-file --batch size '{size_str}'"))?;

        let content_start = header_end.saturating_add(1);
        let content_end = content_start
            .checked_add(size)
            .with_context(|| format!("git cat-file --batch blob size overflow for {oid}"))?;
        let Some(blob) = stdout.get(content_start..content_end) else {
            bail!("git cat-file --batch truncated blob body for {oid} (expected {size} bytes)");
        };
        total_loc = total_loc.saturating_add(count_newlines(blob));

        if stdout.get(content_end) != Some(&b'\n') {
            bail!("git cat-file --batch missing trailing newline after blob {oid}");
        }
        pos = content_end.saturating_add(1);
        seen_blobs = seen_blobs.saturating_add(1);
    }

    if seen_blobs != expected_blobs {
        bail!("git cat-file --batch returned {seen_blobs} blob(s), expected {expected_blobs}");
    }

    Ok(total_loc)
}

fn read_git_nul_paths(repo_root: &Path, args: &[&str]) -> Result<Vec<String>> {
    let output = Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .args(["-c", "core.quotepath=false"])
        .args(args)
        .output()
        .with_context(|| format!("failed to execute git {}", args.join(" ")))?;
    if !output.status.success() {
        bail!(
            "git {} failed: {}",
            args.join(" "),
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }
    let mut paths = Vec::new();
    for raw in output.stdout.split(|&b| b == 0) {
        if raw.is_empty() {
            continue;
        }
        let rel = String::from_utf8(raw.to_vec())
            .context("git returned non-UTF-8 path during python-ratchet check")?;
        paths.push(rel);
    }
    Ok(paths)
}

fn read_optional_git_blob_utf8(repo_root: &Path, rev_spec: &str) -> Result<Option<String>> {
    let probe = Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .args(["cat-file", "-e", rev_spec])
        .output()
        .with_context(|| format!("failed to execute git cat-file -e {rev_spec}"))?;
    if !probe.status.success() {
        return Ok(None);
    }

    let output = Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .args(["show", rev_spec])
        .output()
        .with_context(|| format!("failed to execute git show {rev_spec}"))?;
    if !output.status.success() {
        bail!(
            "git show {rev_spec} failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }
    let text = String::from_utf8(output.stdout)
        .with_context(|| format!("git blob {rev_spec} is not valid UTF-8"))?;
    Ok(Some(text))
}

#[must_use]
pub fn count_newlines(bytes: &[u8]) -> usize {
    bytes.iter().filter(|&&b| b == b'\n').count()
}

fn count_batch_blob_loc(
    repo_root: &Path,
    oids_input: &str,
    expected_blobs: usize,
) -> Result<usize> {
    let mut child = Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .args(["cat-file", "--batch"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .context("failed to spawn git cat-file --batch")?;

    let mut stdin = child
        .stdin
        .take()
        .context("git cat-file --batch did not expose stdin pipe")?;

    let (write_res, output_res) = std::thread::scope(|scope| {
        let writer = scope.spawn(move || -> std::io::Result<()> {
            stdin.write_all(oids_input.as_bytes())?;
            drop(stdin);
            Ok(())
        });
        let out = child.wait_with_output();
        let w = writer.join();
        (w, out)
    });

    match write_res {
        Ok(Ok(())) => {}
        Ok(Err(err)) => {
            return Err(err).context("failed to stream blob OIDs to git cat-file --batch");
        }
        Err(_) => bail!("writer thread panicked while streaming blob OIDs to git cat-file --batch"),
    }

    let batch_output = output_res.context("failed waiting for git cat-file --batch")?;
    if !batch_output.status.success() {
        bail!(
            "git cat-file --batch failed: {}",
            String::from_utf8_lossy(&batch_output.stderr).trim()
        );
    }

    parse_cat_file_batch_loc(&batch_output.stdout, expected_blobs)
}

fn measure_indexed_python(repo_root: &Path, effective_banned: &[String]) -> Result<(usize, usize)> {
    let output = Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .args(["-c", "core.quotepath=false", "ls-files", "-z", "-s"])
        .output()
        .context("failed to execute git ls-files -z -s")?;
    if !output.status.success() {
        bail!(
            "git ls-files -z -s failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }

    let entries = parse_ls_files_stage_records(&output.stdout)?;
    let matched = filter_tracked_banned_entries(&entries, effective_banned);
    let file_count = matched.len();
    if file_count == 0 {
        return Ok((0, 0));
    }

    let mut oids_input = String::with_capacity(file_count.saturating_mul(42));
    for oid in matched.values() {
        oids_input.push_str(oid);
        oids_input.push('\n');
    }

    let total_loc = count_batch_blob_loc(repo_root, &oids_input, file_count)?;
    Ok((file_count, total_loc))
}

fn load_ratchet_configs(
    repo_root: &Path,
) -> Result<(PythonRatchetConfig, Option<PythonRatchetConfig>)> {
    let head_spec = format!("HEAD:{PYTHON_RATCHET_REL}");
    let head_cfg = match read_optional_git_blob_utf8(repo_root, &head_spec)? {
        Some(raw) => Some(
            parse_python_ratchet_json(&raw)
                .with_context(|| format!("failed to parse {head_spec}"))?,
        ),
        None => None,
    };

    let index_spec = format!(":{PYTHON_RATCHET_REL}");
    let staged_raw = match read_optional_git_blob_utf8(repo_root, &index_spec)? {
        Some(raw) => raw,
        None => {
            if head_cfg.is_some() {
                bail!(
                    "python-ratchet FAILED: {PYTHON_RATCHET_REL} was removed from the git index (self-tamper blocked)"
                );
            }
            let cfg_path = repo_root.join(PYTHON_RATCHET_REL);
            std::fs::read_to_string(&cfg_path)
                .with_context(|| format!("failed to read {}", cfg_path.display()))?
        }
    };
    let staged_cfg = parse_python_ratchet_json(&staged_raw)?;
    Ok((staged_cfg, head_cfg))
}

/// Imperative shell entry point for `cargo xtask python-ratchet`.
pub fn run_python_ratchet(repo_root: &Path) -> Result<()> {
    let (cfg, head_cfg) = load_ratchet_configs(repo_root)?;
    let staged_added = read_git_nul_paths(
        repo_root,
        &[
            "-c",
            "diff.renames=false",
            "diff",
            "--cached",
            "--no-renames",
            "--diff-filter=A",
            "--name-only",
            "-z",
        ],
    )?;

    let effective_banned = effective_banned_extensions(&cfg, head_cfg.as_ref());
    let (current_py_files, current_py_loc) = measure_indexed_python(repo_root, &effective_banned)?;
    let report = evaluate_python_ratchet(
        &cfg,
        head_cfg.as_ref(),
        &staged_added,
        current_py_files,
        current_py_loc,
    );

    if report.is_ok() {
        println!(
            "python-ratchet: PASS (policy={}, py_files={}/{}, py_loc={}/{}, staged_new_py=0)",
            report.policy,
            report.current_py_files,
            report.max_py_files,
            report.current_py_loc,
            report.max_py_loc,
        );
        return Ok(());
    }

    for violation in &report.violations {
        eprintln!("python-ratchet FAILED: {violation}");
    }
    bail!(
        "python-ratchet failed with {} violation(s) (py_files={}/{}, py_loc={}/{})",
        report.violations.len(),
        report.current_py_files,
        report.max_py_files,
        report.current_py_loc,
        report.max_py_loc,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEMP_REPO_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn sample_cfg() -> PythonRatchetConfig {
        PythonRatchetConfig {
            policy: "no_new_python_rust_and_noble_only".to_string(),
            allowed_code_extensions: vec![
                "rs".to_string(),
                "nssa".to_string(),
                "nsrc".to_string(),
                "ncl".to_string(),
                "toml".to_string(),
                "nix".to_string(),
                "md".to_string(),
                "adoc".to_string(),
                "json".to_string(),
                "jsonl".to_string(),
                "sh".to_string(),
            ],
            banned_new_extensions: vec!["py".to_string(), "pyi".to_string(), "ipynb".to_string()],
            max_py_files: 265,
            max_py_loc: 192_547,
        }
    }

    fn format_ratchet_json(max_files: usize, max_loc: usize, banned: &[&str]) -> String {
        let banned_json = banned
            .iter()
            .map(|ext| format!("\"{ext}\""))
            .collect::<Vec<_>>()
            .join(", ");
        format!(
            concat!(
                "{{\n",
                "  \"policy\": \"no_new_python_rust_and_noble_only\",\n",
                "  \"allowed_code_extensions\": [\"rs\", \"nssa\", \"nsrc\", \"ncl\"],\n",
                "  \"banned_new_extensions\": [{banned}],\n",
                "  \"max_py_files\": {max_files},\n",
                "  \"max_py_loc\": {max_loc}\n",
                "}}\n"
            ),
            banned = banned_json,
            max_files = max_files,
            max_loc = max_loc,
        )
    }

    struct TempGitRepo {
        dir: PathBuf,
    }

    impl TempGitRepo {
        fn new(label: &str) -> Self {
            let seq = TEMP_REPO_COUNTER.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "rsi-lab-ratchet-test-{}-{}-{seq}",
                std::process::id(),
                label
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).expect("create temp git dir");
            let repo = Self { dir };
            repo.git(&["init", "-q"]);
            repo.git(&["config", "user.email", "test@example.com"]);
            repo.git(&["config", "user.name", "Ratchet Test"]);
            repo
        }

        fn git(&self, args: &[&str]) {
            let out = Command::new("git")
                .arg("-C")
                .arg(&self.dir)
                .args(args)
                .output()
                .expect("run git in temp repo");
            assert!(
                out.status.success(),
                "git {:?} failed: {}",
                args,
                String::from_utf8_lossy(&out.stderr)
            );
        }

        fn write(&self, rel: &str, content: &str) {
            let full = self.dir.join(rel);
            if let Some(parent) = full.parent() {
                std::fs::create_dir_all(parent).expect("create parent dirs");
            }
            std::fs::write(&full, content).expect("write temp repo file");
        }
    }

    impl Drop for TempGitRepo {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    #[test]
    fn blocks_new_python_files_across_all_banned_extensions() {
        let cfg = sample_cfg();
        let staged = vec![
            "scripts/new_helper.py".to_string(),
            "stubs/types.pyi".to_string(),
            "notebooks/scratch.ipynb".to_string(),
            "scripts/UPPER.PY".to_string(),
        ];
        let report = evaluate_python_ratchet(&cfg, Some(&cfg), &staged, 265, 192_547);
        assert!(!report.is_ok());
        assert_eq!(
            report.violations,
            vec![
                RatchetViolation::NewPythonFileForbidden("scripts/new_helper.py".to_string()),
                RatchetViolation::NewPythonFileForbidden("stubs/types.pyi".to_string()),
                RatchetViolation::NewPythonFileForbidden("notebooks/scratch.ipynb".to_string()),
                RatchetViolation::NewPythonFileForbidden("scripts/UPPER.PY".to_string()),
            ]
        );
    }

    #[test]
    fn explicitly_allows_rust_noble_nssa_nsrc_and_lattice_ncl() {
        let cfg = sample_cfg();
        let staged = vec![
            "crates/xtask/src/python_ratchet.rs".to_string(),
            "crates/rsi-noble-core/kernels/new_gate.nssa".to_string(),
            "crates/rsi-noble-core/kernels/new_gate.nsrc".to_string(),
            "workflows/new_pipeline.ncl".to_string(),
            "python_ratchet.json".to_string(),
            "AGENTS.md".to_string(),
        ];
        let report = evaluate_python_ratchet(&cfg, Some(&cfg), &staged, 265, 192_547);
        assert!(
            report.is_ok(),
            "unexpected violations: {:?}",
            report.violations
        );
    }

    #[test]
    fn blocks_py_file_count_growth() {
        let cfg = sample_cfg();
        let report = evaluate_python_ratchet(&cfg, Some(&cfg), &[], 266, 192_547);
        assert!(!report.is_ok());
        assert_eq!(
            report.violations,
            vec![RatchetViolation::PyFileCountExceeded {
                current: 266,
                max: 265,
            }]
        );
    }

    #[test]
    fn blocks_py_loc_growth() {
        let cfg = sample_cfg();
        let report = evaluate_python_ratchet(&cfg, Some(&cfg), &[], 265, 192_548);
        assert!(!report.is_ok());
        assert_eq!(
            report.violations,
            vec![RatchetViolation::PyLocExceeded {
                current: 192_548,
                max: 192_547,
            }]
        );
    }

    #[test]
    fn allows_monotonic_burndown_below_ceilings() {
        let head = sample_cfg();
        let mut staged_cfg = sample_cfg();
        staged_cfg.max_py_files = 200;
        staged_cfg.max_py_loc = 120_000;
        let staged = vec![
            "crates/rsi-tools/src/native_eval.rs".to_string(),
            "crates/rsi-noble-core/kernels/fast_score.nsrc".to_string(),
            "workflows/eval_native.ncl".to_string(),
        ];
        let report = evaluate_python_ratchet(&staged_cfg, Some(&head), &staged, 200, 120_000);
        assert!(report.is_ok());
        assert_eq!(report.current_py_files, 200);
        assert_eq!(report.current_py_loc, 120_000);
    }

    #[test]
    fn reports_all_combined_violations_together() {
        let cfg = sample_cfg();
        let staged = vec!["tools/rogue.py".to_string()];
        let report = evaluate_python_ratchet(&cfg, Some(&cfg), &staged, 266, 192_900);
        assert_eq!(report.violations.len(), 3);
        assert_eq!(
            report.violations[0],
            RatchetViolation::NewPythonFileForbidden("tools/rogue.py".to_string())
        );
        assert_eq!(
            report.violations[1],
            RatchetViolation::PyFileCountExceeded {
                current: 266,
                max: 265,
            }
        );
        assert_eq!(
            report.violations[2],
            RatchetViolation::PyLocExceeded {
                current: 192_900,
                max: 192_547,
            }
        );
    }

    #[test]
    fn redteam_blocks_raising_ratchet_ceilings_vs_head() {
        let head = sample_cfg();
        let mut tampered = sample_cfg();
        tampered.max_py_files = head.max_py_files + 1;
        tampered.max_py_loc = head.max_py_loc + 500;

        let report = evaluate_python_ratchet(
            &tampered,
            Some(&head),
            &[],
            tampered.max_py_files,
            tampered.max_py_loc,
        );
        assert!(!report.is_ok());
        assert_eq!(
            report.violations,
            vec![
                RatchetViolation::RatchetCeilingRaised {
                    metric: RatchetCeilingMetric::MaxPyFiles,
                    head: head.max_py_files,
                    staged: tampered.max_py_files,
                },
                RatchetViolation::RatchetCeilingRaised {
                    metric: RatchetCeilingMetric::MaxPyLoc,
                    head: head.max_py_loc,
                    staged: tampered.max_py_loc,
                },
            ]
        );
    }

    #[test]
    fn redteam_blocks_removing_py_from_banned_extensions_and_still_blocks_new_py() {
        let head = sample_cfg();
        let mut tampered = sample_cfg();
        tampered.banned_new_extensions = vec!["pyi".to_string(), "ipynb".to_string()];

        let staged = vec!["scripts/sneaky.py".to_string()];
        let report = evaluate_python_ratchet(
            &tampered,
            Some(&head),
            &staged,
            head.max_py_files,
            head.max_py_loc,
        );
        assert!(!report.is_ok());
        assert_eq!(
            report.violations,
            vec![
                RatchetViolation::BannedExtensionRemoved {
                    extension: "py".to_string(),
                },
                RatchetViolation::NewPythonFileForbidden("scripts/sneaky.py".to_string()),
            ]
        );
    }

    #[test]
    fn redteam_counts_case_insensitive_py_pyi_and_ipynb_entries() {
        let cfg = sample_cfg();
        let effective = effective_banned_extensions(&cfg, Some(&cfg));
        let entries = vec![
            IndexedFileEntry {
                mode: "100644".to_string(),
                oid: "1111111111111111111111111111111111111111".to_string(),
                path: "scripts/legacy.py".to_string(),
            },
            IndexedFileEntry {
                mode: "100644".to_string(),
                oid: "2222222222222222222222222222222222222222".to_string(),
                path: "scripts/SNEAKY.PY".to_string(),
            },
            IndexedFileEntry {
                mode: "100644".to_string(),
                oid: "3333333333333333333333333333333333333333".to_string(),
                path: "stubs/types.PYI".to_string(),
            },
            IndexedFileEntry {
                mode: "100644".to_string(),
                oid: "4444444444444444444444444444444444444444".to_string(),
                path: "tools/colab_qwen4_fast_sweep.ipynb".to_string(),
            },
            IndexedFileEntry {
                mode: "100644".to_string(),
                oid: "5555555555555555555555555555555555555555".to_string(),
                path: "crates/xtask/src/python_ratchet.rs".to_string(),
            },
            IndexedFileEntry {
                mode: "160000".to_string(),
                oid: "6666666666666666666666666666666666666666".to_string(),
                path: "vendor/submod.py".to_string(),
            },
        ];

        let matched = filter_tracked_banned_entries(&entries, &effective);
        assert_eq!(matched.len(), 4);
        assert!(matched.contains_key("scripts/legacy.py"));
        assert!(matched.contains_key("scripts/SNEAKY.PY"));
        assert!(matched.contains_key("stubs/types.PYI"));
        assert!(matched.contains_key("tools/colab_qwen4_fast_sweep.ipynb"));
        assert!(!matched.contains_key("crates/xtask/src/python_ratchet.rs"));
        assert!(!matched.contains_key("vendor/submod.py"));
    }

    #[test]
    fn redteam_git_e2e_blocks_rename_staged_blob_bypass_and_self_tamper() {
        let repo = TempGitRepo::new("e2e");
        repo.write("legacy.py", "a = 1\nb = 2\n");
        repo.write("types.PYI", "x: int\n");
        repo.write("nb.ipynb", "{}\n");
        repo.write("notes.txt", "hello world\n");
        // 3 indexed banned files (legacy.py, types.PYI, nb.ipynb), 4 total newlines.
        repo.write(
            PYTHON_RATCHET_REL,
            &format_ratchet_json(3, 4, &["py", "pyi", "ipynb"]),
        );
        repo.git(&["add", "."]);
        repo.git(&["commit", "-q", "-m", "init"]);

        // Baseline passes cleanly.
        run_python_ratchet(&repo.dir).expect("baseline repo must pass python-ratchet");

        // Unstaged WIP edits in legacy.py MUST NOT break pure-Rust staged commits.
        repo.write("legacy.py", "a = 1\nb = 2\nc = 3\nd = 4\ne = 5\n");
        repo.write("lib.rs", "pub fn ok() -> u32 { 1 }\n");
        repo.git(&["add", "lib.rs"]);
        run_python_ratchet(&repo.dir)
            .expect("unstaged working-tree edits in .py must not break pure-Rust commits");

        // Bypass test A: stage +3 LOC in legacy.py, then revert working tree locally.
        // Staged index blob measurement MUST catch it!
        repo.git(&["add", "legacy.py"]);
        repo.write("legacy.py", "a = 1\nb = 2\n");
        let staged_bypass_err = run_python_ratchet(&repo.dir)
            .expect_err("staging +LOC then reverting working tree must fail closed");
        assert!(
            staged_bypass_err
                .to_string()
                .contains("python-ratchet failed"),
            "unexpected error: {staged_bypass_err}"
        );
        repo.git(&["reset", "-q", "HEAD", "--", "legacy.py", "lib.rs"]);

        // Bypass test B: `git mv notes.txt sneaky.PY` must register as A and be blocked!
        repo.git(&["mv", "notes.txt", "sneaky.PY"]);
        let rename_err = run_python_ratchet(&repo.dir)
            .expect_err("git mv into .PY must be blocked with --no-renames");
        assert!(
            rename_err.to_string().contains("python-ratchet failed"),
            "unexpected error: {rename_err}"
        );
        repo.git(&["reset", "-q", "--hard", "HEAD"]);

        // Bypass test C: raising max_py_loc in staged python_ratchet.json vs HEAD must fail!
        repo.write(
            PYTHON_RATCHET_REL,
            &format_ratchet_json(3, 999, &["py", "pyi", "ipynb"]),
        );
        repo.git(&["add", PYTHON_RATCHET_REL]);
        let raise_err =
            run_python_ratchet(&repo.dir).expect_err("raising max_py_loc vs HEAD must fail closed");
        assert!(
            raise_err.to_string().contains("python-ratchet failed"),
            "unexpected error: {raise_err}"
        );
        repo.git(&["reset", "-q", "--hard", "HEAD"]);

        // Bypass test D: removing "py" from staged banned_new_extensions must fail!
        repo.write(
            PYTHON_RATCHET_REL,
            &format_ratchet_json(3, 4, &["pyi", "ipynb"]),
        );
        repo.git(&["add", PYTHON_RATCHET_REL]);
        let remove_ext_err = run_python_ratchet(&repo.dir)
            .expect_err("removing 'py' from banned_new_extensions must fail closed");
        assert!(
            remove_ext_err.to_string().contains("python-ratchet failed"),
            "unexpected error: {remove_ext_err}"
        );
    }

    #[test]
    fn parses_repo_python_ratchet_json_strictly() {
        let root = crate::find_repo_root().expect("repo root must exist");
        let raw = std::fs::read_to_string(root.join(PYTHON_RATCHET_REL))
            .expect("python_ratchet.json must exist at repo root");
        let cfg = parse_python_ratchet_json(&raw).expect("python_ratchet.json must parse");
        assert_eq!(cfg.policy, "no_new_python_rust_and_noble_only");
        assert!(cfg.allowed_code_extensions.contains(&"rs".to_string()));
        assert!(cfg.allowed_code_extensions.contains(&"nssa".to_string()));
        assert!(cfg.allowed_code_extensions.contains(&"nsrc".to_string()));
        assert!(cfg.allowed_code_extensions.contains(&"ncl".to_string()));
        assert!(cfg.banned_new_extensions.contains(&"py".to_string()));
        assert!(cfg.banned_new_extensions.contains(&"pyi".to_string()));
        assert!(cfg.banned_new_extensions.contains(&"ipynb".to_string()));
        assert!(cfg.max_py_files > 0);
        assert!(cfg.max_py_loc > 0);
    }

    #[test]
    fn rejects_invalid_or_incomplete_json() {
        assert!(parse_python_ratchet_json("not json").is_err());
        assert!(parse_python_ratchet_json(r#"{"policy":"x"}"#).is_err());
        assert!(
            parse_python_ratchet_json(
                r#"{"policy":"x","allowed_code_extensions":["rs"],"banned_new_extensions":["py"],"max_py_files":1,"max_py_loc":2} trailing"#
            )
            .is_err()
        );
    }
}
