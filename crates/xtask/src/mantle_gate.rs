use anyhow::{Context, Result, bail};
use std::collections::BTreeSet;
use std::fmt;
use std::path::{Path, PathBuf};
use std::process::Command;

pub const REQUIRED_MANTLE_MANIFESTS: [&str; 2] = ["mantle.ncl", "mantle.devshell.ncl"];
pub const MANTLE_EVAL_TARGETS: [&str; 2] = ["mantle.devshell.ncl", "mantle.ncl"];
pub const FORBIDDEN_NIX_FILENAMES: [&str; 3] = ["flake.lock", "devenv.lock", "devenv.yaml"];

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MantleViolation {
    NixFileForbidden(String),
    MissingMantleManifest(String),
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

fn find_binary_on_path(binary_name: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join(binary_name);
        if is_executable_file(&candidate) {
            return Some(candidate);
        }
    }
    None
}

fn run_mantle_eval(mantle_bin: &Path, repo_root: &Path, manifest_rel: &str) -> Result<()> {
    let output = Command::new(mantle_bin)
        .current_dir(repo_root)
        .args(["eval", manifest_rel])
        .output()
        .with_context(|| {
            format!(
                "failed to execute {} eval {manifest_rel}",
                mantle_bin.display()
            )
        })?;
    if !output.status.success() {
        let status_desc = match output.status.code() {
            Some(code) => format!("exit code {code}"),
            None => "terminated by signal".to_string(),
        };
        let stderr = String::from_utf8_lossy(&output.stderr);
        bail!(
            "mantle eval {manifest_rel} failed ({status_desc}): {}",
            stderr.trim()
        );
    }
    Ok(())
}

/// Imperative shell entry point for `cargo xtask mantle-check`.
pub fn run_mantle_check(repo_root: &Path) -> Result<()> {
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

    let report = evaluate_zero_nix_policy(&indexed_paths, &staged_added_paths);
    if !report.is_ok() {
        for violation in &report.violations {
            eprintln!("mantle-check FAILED: {violation}");
        }
        bail!(
            "mantle-check failed with {} violation(s) (indexed={}, staged_added={})",
            report.violations.len(),
            report.indexed_count,
            report.staged_added_count,
        );
    }

    if let Some(mantle_bin) = find_binary_on_path("mantle") {
        for target in MANTLE_EVAL_TARGETS {
            run_mantle_eval(&mantle_bin, repo_root, target)?;
        }
        println!(
            "mantle-check: PASS (indexed={}, staged_added={}, zero_nix=ok, mantle_eval=ok)",
            report.indexed_count, report.staged_added_count,
        );
    } else {
        println!(
            "mantle-check: PASS (indexed={}, staged_added={}, zero_nix=ok, mantle_eval=skipped: mantle not on PATH)",
            report.indexed_count, report.staged_added_count,
        );
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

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

        // Invalid Nickel syntax in mantle.ncl must fail closed when `mantle` is installed.
        if find_binary_on_path("mantle").is_some() {
            repo.write("mantle.ncl", "{ broken = [ }\n");
            let err = run_mantle_check(&repo.dir)
                .expect_err("invalid mantle.ncl must fail closed via mantle eval");
            assert!(
                err.to_string().contains("mantle eval mantle.ncl failed"),
                "unexpected error: {err}"
            );
        }
    }
}
