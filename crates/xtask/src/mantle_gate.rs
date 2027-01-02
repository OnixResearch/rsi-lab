use anyhow::{Context, Result, bail};
use std::collections::BTreeSet;
use std::ffi::OsStr;
use std::fmt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

pub const REQUIRED_MANTLE_MANIFESTS: [&str; 2] = ["mantle.ncl", "mantle.devshell.ncl"];
pub const MANTLE_EVAL_TARGETS: [&str; 2] = ["mantle.devshell.ncl", "mantle.ncl"];
pub const FORBIDDEN_NIX_FILENAMES: [&str; 3] = ["flake.lock", "devenv.lock", "devenv.yaml"];
pub const GIT_SYMLINK_MODE: &str = "120000";

const MAX_TEMP_DIR_ATTEMPTS: usize = 64;
static EVAL_TEMP_DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MantleViolation {
    NixFileForbidden(String),
    MissingMantleManifest(String),
    ManifestIsSymlink(String),
}

impl fmt::Display for MantleViolation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NixFileForbidden(path) => write!(
                f,
                "NixFileForbidden: {path} (zero-Nix policy: *.nix, flake.lock, devenv.lock, and devenv.yaml are forbidden; use mantle.ncl / mantle.devshell.ncl)"
            ),
            Self::MissingMantleManifest(path) => write!(
                f,
                "MissingMantleManifest: required Mantle manifest '{path}' is missing from the repository index"
            ),
            Self::ManifestIsSymlink(path) => write!(
                f,
                "ManifestIsSymlink: required Mantle manifest '{path}' is a git symlink (mode 120000); regular file required"
            ),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ZeroNixReport {
    pub indexed_count: usize,
    pub staged_added_count: usize,
    pub violations: Vec<MantleViolation>,
}

impl ZeroNixReport {
    #[must_use]
    pub fn is_ok(&self) -> bool {
        self.violations.is_empty()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ManifestEvaluatorKind {
    Mantle,
    Nickel,
}

impl ManifestEvaluatorKind {
    #[must_use]
    pub const fn binary_name(self) -> &'static str {
        match self {
            Self::Mantle => "mantle",
            Self::Nickel => "nickel",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ManifestEvaluator {
    pub kind: ManifestEvaluatorKind,
    pub path: PathBuf,
}

/// Returns `true` if `path` matches any forbidden Nix file (`*.nix`, `flake.lock`,
/// `devenv.lock`, or `devenv.yaml`), case-insensitively at any directory depth.
#[must_use]
pub fn is_forbidden_nix_path(path: &str) -> bool {
    let basename = path.rsplit_once(['/', '\\']).map_or(path, |(_, name)| name);
    let lower = basename.to_ascii_lowercase();
    if lower.ends_with(".nix") {
        return true;
    }
    FORBIDDEN_NIX_FILENAMES.iter().any(|&name| lower == name)
}

/// Pure-core evaluator for the zero-Nix / Mantle-manifest repository policy.
#[must_use]
pub fn evaluate_zero_nix_policy(
    indexed_paths: &[String],
    staged_added_paths: &[String],
) -> ZeroNixReport {
    let mut violations = Vec::new();
    let mut seen_forbidden = BTreeSet::new();
    let mut present_manifests = BTreeSet::new();

    for path in indexed_paths.iter().chain(staged_added_paths.iter()) {
        if is_forbidden_nix_path(path) && seen_forbidden.insert(path.as_str()) {
            violations.push(MantleViolation::NixFileForbidden(path.clone()));
        }
        if REQUIRED_MANTLE_MANIFESTS.contains(&path.as_str()) {
            present_manifests.insert(path.as_str());
        }
    }

    for required in REQUIRED_MANTLE_MANIFESTS {
        if !present_manifests.contains(required) {
            violations.push(MantleViolation::MissingMantleManifest(required.to_string()));
        }
    }

    ZeroNixReport {
        indexed_count: indexed_paths.len(),
        staged_added_count: staged_added_paths.len(),
        violations,
    }
}

/// Parses NUL-delimited `git ls-files --stage -z` records into `(mode, path)` pairs.
pub fn parse_git_stage_modes(raw_stdout: &[u8]) -> Result<Vec<(String, String)>> {
    let mut entries = Vec::new();
    for record in raw_stdout.split(|&b| b == 0) {
        if record.is_empty() {
            continue;
        }
        let text = std::str::from_utf8(record)
            .context("git ls-files --stage returned non-UTF-8 output during mantle-check")?;
        let Some((meta, path)) = text.split_once('\t') else {
            bail!("unexpected git ls-files --stage record (missing tab): {text}");
        };
        let Some(mode) = meta.split_whitespace().next() else {
            bail!("unexpected git ls-files --stage record (missing mode): {text}");
        };
        entries.push((mode.to_string(), path.to_string()));
    }
    Ok(entries)
}

/// Pure-core evaluator rejecting git symlink mode (`120000`) for required Mantle manifests.
#[must_use]
pub fn evaluate_manifest_modes(staged_modes: &[(String, String)]) -> Vec<MantleViolation> {
    let mut violations = Vec::new();
    let mut seen = BTreeSet::new();
    for (mode, path) in staged_modes {
        if REQUIRED_MANTLE_MANIFESTS.contains(&path.as_str())
            && mode == GIT_SYMLINK_MODE
            && seen.insert(path.as_str())
        {
            violations.push(MantleViolation::ManifestIsSymlink(path.clone()));
        }
    }
    violations
}

fn read_git_manifest_modes(repo_root: &Path) -> Result<Vec<(String, String)>> {
    let output = Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .args([
            "-c",
            "core.quotepath=false",
            "ls-files",
            "--stage",
            "-z",
            "--",
        ])
        .args(REQUIRED_MANTLE_MANIFESTS)
        .output()
        .context("failed to execute git ls-files --stage for Mantle manifests")?;
    if !output.status.success() {
        bail!(
            "git ls-files --stage failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }
    parse_git_stage_modes(&output.stdout)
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
            .context("git returned non-UTF-8 path during mantle-check")?;
        paths.push(rel);
    }
    Ok(paths)
}

fn read_git_index_bytes(repo_root: &Path, rel_path: &str) -> Result<Vec<u8>> {
    let spec = format!(":{rel_path}");
    let output = Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .args(["show", &spec])
        .output()
        .with_context(|| format!("failed to execute git show {spec}"))?;
    if !output.status.success() {
        bail!(
            "git show {spec} failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }
    Ok(output.stdout)
}

fn allocate_unique_eval_dir() -> Result<PathBuf> {
    let base = std::env::temp_dir();
    let pid = std::process::id();
    for _ in 0..MAX_TEMP_DIR_ATTEMPTS {
        let seq = EVAL_TEMP_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
        let candidate = base.join(format!("rsi-lab-mantle-eval-{pid}-{seq}"));
        match std::fs::create_dir(&candidate) {
            Ok(()) => return Ok(candidate),
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(err) => {
                return Err(err).with_context(|| {
                    format!(
                        "failed to create staged manifest eval directory {}",
                        candidate.display()
                    )
                });
            }
        }
    }
    bail!(
        "failed to allocate unique staged manifest eval directory after {MAX_TEMP_DIR_ATTEMPTS} attempts"
    );
}

struct StagedManifestDir {
    path: PathBuf,
}

impl StagedManifestDir {
    fn extract_from_index(repo_root: &Path) -> Result<Self> {
        let path = allocate_unique_eval_dir()?;
        let staged = Self { path };
        for rel in MANTLE_EVAL_TARGETS {
            let bytes = read_git_index_bytes(repo_root, rel)?;
            let dest = staged.path.join(rel);
            std::fs::write(&dest, bytes)
                .with_context(|| format!("failed to write staged manifest {}", dest.display()))?;
        }
        Ok(staged)
    }

    #[must_use]
    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for StagedManifestDir {
    fn drop(&mut self) {
        for rel in MANTLE_EVAL_TARGETS {
            let _ = std::fs::remove_file(self.path.join(rel));
        }
        let _ = std::fs::remove_dir(&self.path);
    }
}

fn is_executable_file(path: &Path) -> bool {
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        meta.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

fn find_binary_in_path(path_var: Option<&OsStr>, binary_name: &str) -> Option<PathBuf> {
    let path_var = path_var?;
    for dir in std::env::split_paths(path_var) {
        let candidate = dir.join(binary_name);
        if is_executable_file(&candidate) {
            return Some(candidate);
        }
    }
    None
}

/// Resolves the Nickel manifest evaluator from `PATH`, preferring `mantle` over `nickel`.
#[must_use]
pub fn resolve_manifest_evaluator(path_var: Option<&OsStr>) -> Option<ManifestEvaluator> {
    if let Some(path) = find_binary_in_path(path_var, ManifestEvaluatorKind::Mantle.binary_name()) {
        return Some(ManifestEvaluator {
            kind: ManifestEvaluatorKind::Mantle,
            path,
        });
    }
    if let Some(path) = find_binary_in_path(path_var, ManifestEvaluatorKind::Nickel.binary_name()) {
        return Some(ManifestEvaluator {
            kind: ManifestEvaluatorKind::Nickel,
            path,
        });
    }
    None
}

fn run_manifest_eval(
    evaluator: &ManifestEvaluator,
    eval_dir: &Path,
    manifest_rel: &str,
) -> Result<()> {
    let output = Command::new(&evaluator.path)
        .current_dir(eval_dir)
        .args(["eval", manifest_rel])
        .output()
        .with_context(|| {
            format!(
                "failed to execute {} eval {manifest_rel}",
                evaluator.path.display()
            )
        })?;
    if !output.status.success() {
        let status_desc = match output.status.code() {
            Some(code) => format!("exit code {code}"),
            None => "terminated by signal".to_string(),
        };
        let stderr = String::from_utf8_lossy(&output.stderr);
        bail!(
            "{} eval {manifest_rel} failed ({status_desc}): {}",
            evaluator.kind.binary_name(),
            stderr.trim()
        );
    }
    Ok(())
}

/// Imperative shell entry point for `cargo xtask mantle-check`.
pub fn run_mantle_check(repo_root: &Path) -> Result<()> {
    let path_var = std::env::var_os("PATH");
    run_mantle_check_with_path(repo_root, path_var.as_deref())
}

/// Runs the zero-Nix and staged-index Mantle manifest validation gate with an explicit `PATH`.
pub fn run_mantle_check_with_path(repo_root: &Path, path_var: Option<&OsStr>) -> Result<()> {
    let indexed_paths = read_git_nul_paths(repo_root, &["ls-files", "-z"])?;
    let staged_added_paths = read_git_nul_paths(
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

    let mut report = evaluate_zero_nix_policy(&indexed_paths, &staged_added_paths);
    let manifest_modes = read_git_manifest_modes(repo_root)?;
    report
        .violations
        .extend(evaluate_manifest_modes(&manifest_modes));

    if !report.is_ok() {
        for violation in &report.violations {
            eprintln!("mantle-check FAILED: {violation}");
        }
        let details = report
            .violations
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("; ");
        bail!(
            "mantle-check failed with {} violation(s) (indexed={}, staged_added={}): {details}",
            report.violations.len(),
            report.indexed_count,
            report.staged_added_count,
        );
    }

    let Some(evaluator) = resolve_manifest_evaluator(path_var) else {
        bail!(
            "mantle-check failed: neither `mantle` nor `nickel` is available on PATH; refusing to skip manifest evaluation ({})",
            MANTLE_EVAL_TARGETS.join(", ")
        );
    };

    let staged_dir = StagedManifestDir::extract_from_index(repo_root)?;
    for target in MANTLE_EVAL_TARGETS {
        run_manifest_eval(&evaluator, staged_dir.path(), target)?;
    }

    println!(
        "mantle-check: PASS (indexed={}, staged_added={}, zero_nix=ok, eval={} [staged-index])",
        report.indexed_count,
        report.staged_added_count,
        evaluator.kind.binary_name(),
    );

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    static TEMP_REPO_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TempGitRepo {
        dir: PathBuf,
    }

    impl TempGitRepo {
        fn new(label: &str) -> Self {
            let seq = TEMP_REPO_COUNTER.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "rsi-lab-mantle-gate-test-{}-{}-{seq}",
                std::process::id(),
                label
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).expect("create temp git dir");
            let repo = Self { dir };
            repo.git(&["init", "-q"]);
            repo.git(&["config", "user.email", "test@example.com"]);
            repo.git(&["config", "user.name", "Mantle Gate Test"]);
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
    fn blocks_all_forbidden_nix_files_case_insensitively() {
        let indexed = vec![
            "mantle.ncl".to_string(),
            "mantle.devshell.ncl".to_string(),
            "flake.nix".to_string(),
            "devenv.nix".to_string(),
            "flake.lock".to_string(),
            "devenv.yaml".to_string(),
            "devenv.lock".to_string(),
            "foo/bar.NIX".to_string(),
        ];
        let staged = vec![
            "foo/bar.NIX".to_string(),
            "sub/FLAKE.LOCK".to_string(),
            "nested/DEVENV.YAML".to_string(),
            "nested/Devenv.Lock".to_string(),
        ];
        let report = evaluate_zero_nix_policy(&indexed, &staged);
        assert!(!report.is_ok());
        assert_eq!(
            report.violations,
            vec![
                MantleViolation::NixFileForbidden("flake.nix".to_string()),
                MantleViolation::NixFileForbidden("devenv.nix".to_string()),
                MantleViolation::NixFileForbidden("flake.lock".to_string()),
                MantleViolation::NixFileForbidden("devenv.yaml".to_string()),
                MantleViolation::NixFileForbidden("devenv.lock".to_string()),
                MantleViolation::NixFileForbidden("foo/bar.NIX".to_string()),
                MantleViolation::NixFileForbidden("sub/FLAKE.LOCK".to_string()),
                MantleViolation::NixFileForbidden("nested/DEVENV.YAML".to_string()),
                MantleViolation::NixFileForbidden("nested/Devenv.Lock".to_string()),
            ]
        );
    }

    #[test]
    fn requires_both_mantle_ncl_and_mantle_devshell_ncl() {
        let missing_both = evaluate_zero_nix_policy(&["Cargo.toml".to_string()], &[]);
        assert!(!missing_both.is_ok());
        assert_eq!(
            missing_both.violations,
            vec![
                MantleViolation::MissingMantleManifest("mantle.ncl".to_string()),
                MantleViolation::MissingMantleManifest("mantle.devshell.ncl".to_string()),
            ]
        );

        let missing_devshell = evaluate_zero_nix_policy(&["mantle.ncl".to_string()], &[]);
        assert_eq!(
            missing_devshell.violations,
            vec![MantleViolation::MissingMantleManifest(
                "mantle.devshell.ncl".to_string()
            )]
        );

        let missing_root = evaluate_zero_nix_policy(&["mantle.devshell.ncl".to_string()], &[]);
        assert_eq!(
            missing_root.violations,
            vec![MantleViolation::MissingMantleManifest(
                "mantle.ncl".to_string()
            )]
        );

        let staged_completion = evaluate_zero_nix_policy(
            &["mantle.ncl".to_string()],
            &["mantle.devshell.ncl".to_string()],
        );
        assert!(
            staged_completion.is_ok(),
            "unexpected violations: {:?}",
            staged_completion.violations
        );
    }

    #[test]
    fn allows_rust_noble_nssa_nsrc_and_nickel_files() {
        let indexed = vec![
            "mantle.ncl".to_string(),
            "mantle.devshell.ncl".to_string(),
            "crates/xtask/src/mantle_gate.rs".to_string(),
            "crates/rsi-noble-core/kernels/gate.nssa".to_string(),
            "crates/rsi-noble-core/kernels/gate.nsrc".to_string(),
            "workflows/pre-commit.ncl".to_string(),
            "docs/nix_migration_notes.md".to_string(),
            "crates/phoenix.rs".to_string(),
        ];
        let staged = vec![
            "crates/rsi-tools/src/new_mod.rs".to_string(),
            "crates/rsi-noble-core/kernels/new_kernel.nsrc".to_string(),
            "workflows/new_dag.ncl".to_string(),
        ];
        let report = evaluate_zero_nix_policy(&indexed, &staged);
        assert!(
            report.is_ok(),
            "unexpected violations: {:?}",
            report.violations
        );
        assert_eq!(report.indexed_count, indexed.len());
        assert_eq!(report.staged_added_count, staged.len());
    }

    #[test]
    fn missing_both_mantle_and_nickel_fails_closed() {
        let repo = TempGitRepo::new("no-evaluator");
        repo.write("mantle.ncl", "{ name = \"rsi-lab\" }\n");
        repo.write(
            "mantle.devshell.ncl",
            "{ devShell = { name = \"rsi-lab\" } }\n",
        );
        repo.git(&["add", "."]);
        repo.git(&["commit", "-q", "-m", "init"]);

        let empty_bin = repo.dir.join("empty-bin");
        std::fs::create_dir_all(&empty_bin).expect("create empty bin dir");

        assert_eq!(resolve_manifest_evaluator(None), None);
        assert_eq!(
            resolve_manifest_evaluator(Some(empty_bin.as_os_str())),
            None
        );

        let err_none = run_mantle_check_with_path(&repo.dir, None)
            .expect_err("missing PATH with neither mantle nor nickel must fail closed");
        assert!(
            err_none
                .to_string()
                .contains("neither `mantle` nor `nickel`"),
            "unexpected error: {err_none}"
        );

        let err_empty = run_mantle_check_with_path(&repo.dir, Some(empty_bin.as_os_str()))
            .expect_err("empty PATH without mantle or nickel must fail closed");
        assert!(
            err_empty
                .to_string()
                .contains("neither `mantle` nor `nickel`"),
            "unexpected error: {err_empty}"
        );
    }

    #[test]
    fn staged_broken_mantle_ncl_over_valid_worktree_fails_closed() {
        let path_var = std::env::var_os("PATH");
        assert!(
            resolve_manifest_evaluator(path_var.as_deref()).is_some(),
            "test host must have `mantle` or `nickel` on PATH to verify staged-index eval"
        );

        let repo = TempGitRepo::new("staged-split-brain");
        let valid_devshell = "{ schema = \"mantle.devshell.v1\", name = \"rsi-lab\" }\n";
        let valid_root = "let ds = import \"mantle.devshell.ncl\" in { devShell = ds }\n";
        repo.write("mantle.devshell.ncl", valid_devshell);
        repo.write("mantle.ncl", valid_root);
        repo.git(&["add", "."]);
        repo.git(&["commit", "-q", "-m", "init"]);

        // Stage a broken mantle.ncl, then restore the working tree to a valid file.
        // The gate MUST evaluate the staged index (:mantle.ncl), NOT the working tree.
        repo.write("mantle.ncl", "{ broken = [ }\n");
        repo.git(&["add", "mantle.ncl"]);
        repo.write("mantle.ncl", valid_root);

        let err = run_mantle_check(&repo.dir)
            .expect_err("staging broken mantle.ncl over valid working tree must fail closed");
        assert!(
            err.to_string().contains("eval mantle.ncl failed"),
            "unexpected error: {err}"
        );

        // Reset index, then verify mirror case: broken staged mantle.devshell.ncl
        // imported by valid mantle.ncl over a valid working tree MUST also fail closed.
        repo.git(&["reset", "-q", "--hard", "HEAD"]);
        repo.write("mantle.devshell.ncl", "{ broken = [ }\n");
        repo.git(&["add", "mantle.devshell.ncl"]);
        repo.write("mantle.devshell.ncl", valid_devshell);

        let err_devshell = run_mantle_check(&repo.dir).expect_err(
            "staging broken mantle.devshell.ncl over valid working tree must fail closed",
        );
        assert!(
            err_devshell
                .to_string()
                .contains("eval mantle.devshell.ncl failed"),
            "unexpected error: {err_devshell}"
        );

        // Reset index, then verify converse: valid index with unstaged broken worktree passes.
        repo.git(&["reset", "-q", "--hard", "HEAD"]);
        repo.write("mantle.ncl", "{ unstaged_broken = [ }\n");
        run_mantle_check(&repo.dir)
            .expect("valid staged index must pass even when unstaged worktree is broken");
    }

    #[cfg(unix)]
    #[test]
    fn nickel_fallback_evaluates_staged_manifests_when_mantle_absent() {
        let path_var = std::env::var_os("PATH");
        let Some(nickel_bin) = find_binary_in_path(path_var.as_deref(), "nickel") else {
            return;
        };

        let repo = TempGitRepo::new("nickel-fallback");
        repo.write(
            "mantle.devshell.ncl",
            "{ schema = \"mantle.devshell.v1\" }\n",
        );
        repo.write(
            "mantle.ncl",
            "let ds = import \"mantle.devshell.ncl\" in { devShell = ds }\n",
        );
        repo.git(&["add", "."]);
        repo.git(&["commit", "-q", "-m", "init"]);

        let nickel_only_bin = repo.dir.join("nickel-only-bin");
        std::fs::create_dir_all(&nickel_only_bin).expect("create nickel-only bin dir");
        std::os::unix::fs::symlink(&nickel_bin, nickel_only_bin.join("nickel"))
            .expect("symlink nickel");

        let evaluator = resolve_manifest_evaluator(Some(nickel_only_bin.as_os_str()))
            .expect("nickel fallback must resolve");
        assert_eq!(evaluator.kind, ManifestEvaluatorKind::Nickel);

        run_mantle_check_with_path(&repo.dir, Some(nickel_only_bin.as_os_str()))
            .expect("nickel fallback must pass on valid staged manifests");
    }

    #[test]
    fn e2e_git_repo_enforces_zero_nix_and_mantle_eval() {
        let repo = TempGitRepo::new("e2e");
        repo.write("mantle.ncl", "{ name = \"rsi-lab\" }\n");
        repo.write(
            "mantle.devshell.ncl",
            "{ devShell = { name = \"rsi-lab\" } }\n",
        );
        repo.write("src/lib.rs", "pub fn ok() -> u32 { 1 }\n");
        repo.git(&["add", "."]);
        repo.git(&["commit", "-q", "-m", "init"]);

        run_mantle_check(&repo.dir).expect("clean zero-Nix Mantle repo must pass");

        // Adding a forbidden .NIX file must fail closed.
        repo.write("foo/bar.NIX", "{ }\n");
        repo.git(&["add", "foo/bar.NIX"]);
        let err = run_mantle_check(&repo.dir).expect_err("staging foo/bar.NIX must fail closed");
        assert!(
            err.to_string().contains("mantle-check failed"),
            "unexpected error: {err}"
        );
        repo.git(&["reset", "-q", "--hard", "HEAD"]);
        let _ = std::fs::remove_dir_all(repo.dir.join("foo"));

        // Adding devenv.yaml must fail closed.
        repo.write("devenv.yaml", "inputs: {}\n");
        repo.git(&["add", "devenv.yaml"]);
        let err = run_mantle_check(&repo.dir).expect_err("staging devenv.yaml must fail closed");
        assert!(
            err.to_string().contains("mantle-check failed"),
            "unexpected error: {err}"
        );
        repo.git(&["reset", "-q", "--hard", "HEAD"]);
        let _ = std::fs::remove_file(repo.dir.join("devenv.yaml"));

        // Removing mantle.devshell.ncl must fail closed.
        repo.git(&["rm", "-q", "mantle.devshell.ncl"]);
        let err =
            run_mantle_check(&repo.dir).expect_err("removing mantle.devshell.ncl must fail closed");
        assert!(
            err.to_string().contains("mantle-check failed"),
            "unexpected error: {err}"
        );
        repo.git(&["reset", "-q", "--hard", "HEAD"]);

        // Invalid Nickel syntax staged in mantle.ncl must fail closed.
        repo.write("mantle.ncl", "{ broken = [ }\n");
        repo.git(&["add", "mantle.ncl"]);
        let err = run_mantle_check(&repo.dir)
            .expect_err("invalid staged mantle.ncl must fail closed via manifest eval");
        assert!(
            err.to_string().contains("eval mantle.ncl failed"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn evaluate_manifest_modes_rejects_git_symlinks() {
        let raw = b"120000 1111111111111111111111111111111111111111 0\tmantle.ncl\x00100644 2222222222222222222222222222222222222222 0\tmantle.devshell.ncl\x00";
        let modes = parse_git_stage_modes(raw).expect("parse git ls-files --stage -z");
        let violations = evaluate_manifest_modes(&modes);
        assert_eq!(
            violations,
            vec![MantleViolation::ManifestIsSymlink("mantle.ncl".to_string())]
        );

        let regular = vec![
            ("100644".to_string(), "mantle.ncl".to_string()),
            ("100644".to_string(), "mantle.devshell.ncl".to_string()),
        ];
        assert!(evaluate_manifest_modes(&regular).is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn symlinked_mantle_ncl_fails_closed() {
        let repo = TempGitRepo::new("symlink-manifest");
        repo.write(
            "mantle.devshell.ncl",
            "{ schema = \"mantle.devshell.v1\" }\n",
        );
        repo.write("real_mantle.ncl", "{ name = \"rsi-lab\" }\n");
        std::os::unix::fs::symlink("real_mantle.ncl", repo.dir.join("mantle.ncl"))
            .expect("create symlinked mantle.ncl");
        repo.git(&["add", "."]);
        repo.git(&["commit", "-q", "-m", "init with symlinked mantle.ncl"]);

        let err = run_mantle_check(&repo.dir)
            .expect_err("symlinked mantle.ncl (mode 120000) must fail closed");
        let msg = err.to_string();
        assert!(
            msg.contains("ManifestIsSymlink") && msg.contains("mantle.ncl"),
            "unexpected error: {msg}"
        );
    }
}
