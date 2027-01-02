use anyhow::{Context, Result, bail};
use std::fmt;
use std::path::Path;
use std::process::Command;

pub const PYTHON_RATCHET_REL: &str = "python_ratchet.json";
const MAX_JSON_DEPTH: usize = 16;
const MAX_JSON_ITEMS: usize = 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PythonRatchetConfig {
    pub policy: String,
    pub allowed_code_extensions: Vec<String>,
    pub banned_new_extensions: Vec<String>,
    pub max_py_files: usize,
    pub max_py_loc: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RatchetViolation {
    NewPythonFileForbidden(String),
    PyFileCountExceeded { current: usize, max: usize },
    PyLocExceeded { current: usize, max: usize },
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
                "PyFileCountExceeded: tracked .py files {current} exceeds ceiling {max}"
            ),
            Self::PyLocExceeded { current, max } => write!(
                f,
                "PyLocExceeded: tracked .py LOC {current} exceeds ceiling {max}"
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

#[must_use]
fn path_extension_lower(path: &str) -> Option<String> {
    Path::new(path)
        .extension()
        .and_then(|ext| ext.to_str())
        .map(str::to_ascii_lowercase)
}

#[must_use]
fn is_banned_extension(ext: &str, banned: &[String]) -> bool {
    banned
        .iter()
        .any(|item| item.trim_start_matches('.').eq_ignore_ascii_case(ext))
}

/// Pure-core evaluator for the No-New-Python monotonic ratchet.
#[must_use]
pub fn evaluate_python_ratchet(
    ratchet_cfg: &PythonRatchetConfig,
    staged_added_paths: &[String],
    current_py_files: usize,
    current_py_loc: usize,
) -> RatchetReport {
    let mut violations = Vec::new();

    for path in staged_added_paths {
        if let Some(ext) = path_extension_lower(path)
            && is_banned_extension(&ext, &ratchet_cfg.banned_new_extensions)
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

#[must_use]
pub fn count_newlines(bytes: &[u8]) -> usize {
    bytes.iter().filter(|&&b| b == b'\n').count()
}

fn measure_tracked_python(repo_root: &Path) -> Result<(usize, usize)> {
    let py_files = read_git_nul_paths(repo_root, &["ls-files", "-z", "--", "*.py"])?;
    let mut total_loc: usize = 0;
    for rel in &py_files {
        let full = repo_root.join(rel);
        if !full.is_file() {
            continue;
        }
        let bytes = std::fs::read(&full)
            .with_context(|| format!("failed to read tracked Python file {}", full.display()))?;
        total_loc = total_loc.saturating_add(count_newlines(&bytes));
    }
    Ok((py_files.len(), total_loc))
}

/// Imperative shell entry point for `cargo xtask python-ratchet`.
pub fn run_python_ratchet(repo_root: &Path) -> Result<()> {
    let cfg_path = repo_root.join(PYTHON_RATCHET_REL);
    let raw = std::fs::read_to_string(&cfg_path)
        .with_context(|| format!("failed to read {}", cfg_path.display()))?;
    let cfg = parse_python_ratchet_json(&raw)?;

    let staged_added = read_git_nul_paths(
        repo_root,
        &["diff", "--cached", "--diff-filter=A", "--name-only", "-z"],
    )?;
    let (current_py_files, current_py_loc) = measure_tracked_python(repo_root)?;

    let report = evaluate_python_ratchet(&cfg, &staged_added, current_py_files, current_py_loc);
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
            max_py_files: 264,
            max_py_loc: 192_192,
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
        let report = evaluate_python_ratchet(&cfg, &staged, 264, 192_192);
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
        let report = evaluate_python_ratchet(&cfg, &staged, 264, 192_192);
        assert!(
            report.is_ok(),
            "unexpected violations: {:?}",
            report.violations
        );
    }

    #[test]
    fn blocks_py_file_count_growth() {
        let cfg = sample_cfg();
        let report = evaluate_python_ratchet(&cfg, &[], 265, 192_192);
        assert!(!report.is_ok());
        assert_eq!(
            report.violations,
            vec![RatchetViolation::PyFileCountExceeded {
                current: 265,
                max: 264,
            }]
        );
    }

    #[test]
    fn blocks_py_loc_growth() {
        let cfg = sample_cfg();
        let report = evaluate_python_ratchet(&cfg, &[], 264, 192_193);
        assert!(!report.is_ok());
        assert_eq!(
            report.violations,
            vec![RatchetViolation::PyLocExceeded {
                current: 192_193,
                max: 192_192,
            }]
        );
    }

    #[test]
    fn allows_monotonic_burndown_below_ceilings() {
        let cfg = sample_cfg();
        let staged = vec![
            "crates/rsi-tools/src/native_eval.rs".to_string(),
            "crates/rsi-noble-core/kernels/fast_score.nsrc".to_string(),
            "workflows/eval_native.ncl".to_string(),
        ];
        let report = evaluate_python_ratchet(&cfg, &staged, 200, 120_000);
        assert!(report.is_ok());
        assert_eq!(report.current_py_files, 200);
        assert_eq!(report.current_py_loc, 120_000);
    }

    #[test]
    fn reports_all_combined_violations_together() {
        let cfg = sample_cfg();
        let staged = vec!["tools/rogue.py".to_string()];
        let report = evaluate_python_ratchet(&cfg, &staged, 265, 192_500);
        assert_eq!(report.violations.len(), 3);
        assert_eq!(
            report.violations[0],
            RatchetViolation::NewPythonFileForbidden("tools/rogue.py".to_string())
        );
        assert_eq!(
            report.violations[1],
            RatchetViolation::PyFileCountExceeded {
                current: 265,
                max: 264,
            }
        );
        assert_eq!(
            report.violations[2],
            RatchetViolation::PyLocExceeded {
                current: 192_500,
                max: 192_192,
            }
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
