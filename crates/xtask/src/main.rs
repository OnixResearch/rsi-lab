mod mantle_gate;
mod python_ratchet;

use anyhow::{Context, Result, bail};
use clap::{Args, Parser, Subcommand};
use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Parser, Debug)]
#[command(
    name = "xtask",
    about = "Workflow and build automation tasks for rwkv-clm"
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Commands,
}

#[derive(Subcommand, Debug, PartialEq)]
pub enum Commands {
    /// Run cargo fmt check, clippy with -D warnings, and workspace tests
    Check,
    /// Run cargo fmt across the workspace
    Fmt,
    /// Build release binaries for rsi-tools, rsi-runner, swarm-cli, swarm-cuda, and swarm-server
    BuildRelease,
    /// Run pure-Rust ratchet check (--quick by default, or full with --full)
    Ratchet(RatchetArgs),
    /// Build rsi-tools --release and run pure-Rust golden parity test suites
    Parity,
    /// Build and run swarm-cuda-bench with auto-detected Mantle/CUDA paths
    CudaBench,
    /// Build and run swarm-cuda-ckpt-parity
    CkptParity(CkptParityArgs),
    /// Install (or --check) the Lattice shift-left pre-commit hook backed by workflows/pre-commit.ncl
    InstallHooks(InstallHooksArgs),
    /// Enforce the No-New-Python monotonic ratchet (python_ratchet.json)
    PythonRatchet,
    /// Enforce zero-Nix policy and validate Mantle manifests (mantle.ncl, mantle.devshell.ncl)
    MantleCheck,
}

#[derive(Args, Debug, PartialEq, Default)]
pub struct InstallHooksArgs {
    /// Verify the pre-commit hook is installed and executable without modifying it
    #[arg(long)]
    pub check: bool,
}

#[derive(Args, Debug, PartialEq, Default)]
pub struct RatchetArgs {
    /// Run full ratchet check instead of --quick
    #[arg(long)]
    pub full: bool,
}

#[derive(Args, Debug, PartialEq, Default)]
pub struct CkptParityArgs {
    /// Optional path to Projection.head directory
    #[arg(long)]
    pub projection_dir: Option<PathBuf>,
    /// Optional path to RWKV-7 safetensors model file
    #[arg(long)]
    pub rwkv7_safetensors: Option<PathBuf>,
    /// Additional arguments forwarded to swarm-cuda-ckpt-parity
    #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
    pub extra_args: Vec<String>,
}

/// Locates the repository root by finding Cargo.toml containing `[workspace]`.
pub fn find_repo_root() -> Result<PathBuf> {
    if let Ok(manifest_dir) = env::var("CARGO_MANIFEST_DIR") {
        let path = PathBuf::from(manifest_dir);
        if let Some(root) = find_repo_root_from(&path) {
            return Ok(root);
        }
    }

    let cwd = env::current_dir().context("failed to get current working directory")?;
    if let Some(root) = find_repo_root_from(&cwd) {
        return Ok(root);
    }

    bail!("could not locate repository root (containing Cargo.toml with [workspace])")
}

pub fn find_repo_root_from(start: &Path) -> Option<PathBuf> {
    let mut current = start.to_path_buf();
    loop {
        let cargo_toml = current.join("Cargo.toml");
        if cargo_toml.is_file()
            && std::fs::read_to_string(&cargo_toml)
                .map(|c| c.contains("[workspace]"))
                .unwrap_or(false)
        {
            return Some(current);
        }
        if !current.pop() {
            break;
        }
    }
    None
}

#[derive(Debug, Default)]
pub struct CudaEnv {
    pub cpath: Option<String>,
    pub cublas_lib_path: Option<String>,
    pub ld_library_path_entries: Vec<PathBuf>,
}

const CUDA_LIB_SUBDIRS: [&str; 3] = ["lib", "lib64", "targets/sbsa-linux/lib"];
const CUBLAS_CANDIDATES: [&str; 3] = ["libcublas.so", "libcublas.so.13", "libcublas.so.12"];

fn find_cublas_lib(dir: &Path) -> Option<PathBuf> {
    for candidate in CUBLAS_CANDIDATES {
        let path = dir.join(candidate);
        if path.exists() {
            return Some(path);
        }
    }
    None
}

fn dir_has_libcublas(dir: &Path) -> bool {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    entries.flatten().any(|entry| {
        entry
            .file_name()
            .to_str()
            .is_some_and(|name| name.starts_with("libcublas.so"))
    })
}

fn has_cuda_payload(root: &Path) -> bool {
    if root.join("include/cuda.h").is_file() || root.join("bin/nvcc").is_file() {
        return true;
    }
    CUDA_LIB_SUBDIRS
        .iter()
        .any(|subdir| dir_has_libcublas(&root.join(subdir)))
}

fn populate_cuda_root(root: &Path, cuda_env: &mut CudaEnv) -> bool {
    let mut found_any = false;
    let inc = root.join("include");
    if inc.is_dir() {
        cuda_env.cpath = Some(inc.to_string_lossy().to_string());
        found_any = true;
    }

    for lib_subdir in CUDA_LIB_SUBDIRS {
        let dir = root.join(lib_subdir);
        if !dir.is_dir() {
            continue;
        }
        found_any = true;
        if cuda_env.cublas_lib_path.is_none()
            && let Some(cublas_so) = find_cublas_lib(&dir)
        {
            cuda_env.cublas_lib_path = Some(cublas_so.to_string_lossy().to_string());
        }
        cuda_env.ld_library_path_entries.push(dir);
    }

    found_any
}

fn find_matching_cuda_root(search_dir: &Path, matcher: fn(&str) -> bool) -> Option<PathBuf> {
    let entries = std::fs::read_dir(search_dir).ok()?;
    let mut candidates: Vec<PathBuf> = entries
        .flatten()
        .filter_map(|entry| {
            let file_name = entry.file_name();
            let name_str = file_name.to_string_lossy();
            matcher(&name_str).then(|| entry.path())
        })
        .filter(|path| path.is_dir())
        .collect();
    candidates.sort();
    candidates
        .into_iter()
        .rev()
        .find(|path| has_cuda_payload(path))
}

fn is_store_cuda_entry(name: &str) -> bool {
    if name.ends_with("-doc") || name.ends_with("-man") || name.ends_with("-info") {
        return false;
    }
    name.contains("cuda-merged") || name.contains("cudatoolkit")
}

fn is_dgx_cuda_entry(name: &str) -> bool {
    name.starts_with("cuda-")
}

#[must_use]
pub fn detect_cuda_env_from_roots(
    mantle_store: &Path,
    dgx_usr_local: &Path,
    nix_store: &Path,
    opengl_driver: &Path,
) -> CudaEnv {
    let mut cuda_env = CudaEnv::default();

    // Search `/mantle/store` and `/mnt/dgx-os/usr/local/cuda-*` first before falling back to `/nix/store`.
    let cuda_root = find_matching_cuda_root(mantle_store, is_store_cuda_entry)
        .or_else(|| find_matching_cuda_root(dgx_usr_local, is_dgx_cuda_entry))
        .or_else(|| find_matching_cuda_root(nix_store, is_store_cuda_entry));

    if let Some(root) = cuda_root {
        let _ = populate_cuda_root(&root, &mut cuda_env);
    }

    if opengl_driver.is_dir() {
        cuda_env
            .ld_library_path_entries
            .push(opengl_driver.to_path_buf());
    }

    cuda_env
}

#[must_use]
pub fn detect_cuda_env() -> CudaEnv {
    detect_cuda_env_from_roots(
        Path::new("/mantle/store"),
        Path::new("/mnt/dgx-os/usr/local"),
        Path::new("/nix/store"),
        Path::new("/run/opengl-driver/lib"),
    )
}

pub fn apply_cuda_env(cmd: &mut Command, cuda_env: &CudaEnv) {
    if let Some(ref cpath) = cuda_env.cpath {
        if let Ok(existing) = env::var("CPATH") {
            cmd.env("CPATH", format!("{cpath}:{existing}"));
        } else {
            cmd.env("CPATH", cpath);
        }
    }
    if let Some(ref cublas) = cuda_env.cublas_lib_path {
        cmd.env("CUBLAS_LIB_PATH", cublas);
    }
    if !cuda_env.ld_library_path_entries.is_empty() {
        let added: Vec<String> = cuda_env
            .ld_library_path_entries
            .iter()
            .map(|p| p.to_string_lossy().to_string())
            .collect();
        let added_str = added.join(":");
        if let Ok(existing) = env::var("LD_LIBRARY_PATH") {
            cmd.env("LD_LIBRARY_PATH", format!("{added_str}:{existing}"));
        } else {
            cmd.env("LD_LIBRARY_PATH", added_str);
        }
    }
}

fn run_command(mut cmd: Command, desc: &str) -> Result<()> {
    let status = cmd
        .status()
        .with_context(|| format!("failed to execute {desc}"))?;
    if !status.success() {
        bail!(
            "{desc} failed with exit code: {}",
            status.code().unwrap_or(-1)
        );
    }
    Ok(())
}

pub const LATTICE_HOOK_BEGIN: &str = "# BEGIN LATTICE-PRE-COMMIT-HOOK";
pub const LATTICE_HOOK_END: &str = "# END LATTICE-PRE-COMMIT-HOOK";
pub const PRE_COMMIT_WORKFLOW_REL: &str = "workflows/pre-commit.ncl";

pub fn lattice_hook_block() -> String {
    concat!(
        "# BEGIN LATTICE-PRE-COMMIT-HOOK\n",
        "if command -v lattice >/dev/null 2>&1; then\n",
        "  lattice pre-commit --fix || exit $?\n",
        "else\n",
        "  echo \"pre-commit: lattice not found on PATH (required for workflows/pre-commit.ncl)\" >&2\n",
        "  exit 1\n",
        "fi\n",
        "# END LATTICE-PRE-COMMIT-HOOK",
    )
    .to_string()
}

fn find_hook_insertion_index(lines: &[&str]) -> Option<usize> {
    for (idx, line) in lines.iter().enumerate() {
        let trimmed = line.trim_start();
        if !trimmed.starts_with('#') && trimmed.starts_with("exec ") {
            return Some(idx);
        }
    }
    for idx in (0..lines.len()).rev() {
        let trimmed = lines[idx].trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        return if trimmed == "exit 0" { Some(idx) } else { None };
    }
    None
}

pub fn merge_hook_block(
    existing: Option<&str>,
    begin_marker: &str,
    end_marker: &str,
    block: &str,
) -> String {
    let Some(content) = existing else {
        return format!("#!/bin/sh\nset -eu\n\n{block}\n");
    };
    if content.trim().is_empty() {
        return format!("#!/bin/sh\nset -eu\n\n{block}\n");
    }

    if let Some(start) = content.find(begin_marker)
        && let Some(end_rel) = content[start..].find(end_marker)
    {
        let end = start
            .saturating_add(end_rel)
            .saturating_add(end_marker.len());
        let mut out = String::with_capacity(content.len().saturating_add(block.len()));
        out.push_str(&content[..start]);
        out.push_str(block);
        out.push_str(&content[end..]);
        if !out.ends_with('\n') {
            out.push('\n');
        }
        return out;
    }

    let lines: Vec<&str> = content.lines().collect();
    let mut out =
        String::with_capacity(content.len().saturating_add(block.len()).saturating_add(4));
    match find_hook_insertion_index(&lines) {
        Some(idx) => {
            for line in &lines[..idx] {
                out.push_str(line);
                out.push('\n');
            }
            if !out.ends_with("\n\n") {
                out.push('\n');
            }
            out.push_str(block);
            out.push_str("\n\n");
            for line in &lines[idx..] {
                out.push_str(line);
                out.push('\n');
            }
        }
        None => {
            out.push_str(content);
            if !out.ends_with('\n') {
                out.push('\n');
            }
            if !out.ends_with("\n\n") {
                out.push('\n');
            }
            out.push_str(block);
            out.push('\n');
        }
    }
    out
}

fn resolve_pre_commit_hook_path(repo_root: &Path) -> Result<PathBuf> {
    let cfg = Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .args(["config", "--get", "core.hooksPath"])
        .output()
        .context("failed to query git core.hooksPath")?;
    if cfg.status.success() {
        let configured = String::from_utf8_lossy(&cfg.stdout).trim().to_string();
        if !configured.is_empty() {
            let dir = PathBuf::from(&configured);
            let abs = if dir.is_absolute() {
                dir
            } else {
                repo_root.join(dir)
            };
            return Ok(abs.join("pre-commit"));
        }
    }

    let git_path = Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .args(["rev-parse", "--git-path", "hooks/pre-commit"])
        .output()
        .context("failed to query git hooks/pre-commit path")?;
    if !git_path.status.success() {
        bail!(
            "git rev-parse --git-path hooks/pre-commit failed: {}",
            String::from_utf8_lossy(&git_path.stderr).trim()
        );
    }
    let rel = String::from_utf8_lossy(&git_path.stdout).trim().to_string();
    let path = PathBuf::from(rel);
    Ok(if path.is_absolute() {
        path
    } else {
        repo_root.join(path)
    })
}

fn is_executable_hook(path: &Path) -> bool {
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

fn run_install_hooks(repo_root: &Path, args: &InstallHooksArgs) -> Result<()> {
    let workflow_path = repo_root.join(PRE_COMMIT_WORKFLOW_REL);
    if !workflow_path.is_file() {
        bail!(
            "missing Lattice pre-commit DAG at {}",
            workflow_path.display()
        );
    }

    let hook_path = resolve_pre_commit_hook_path(repo_root)?;
    let existing = match std::fs::read_to_string(&hook_path) {
        Ok(content) => Some(content),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => None,
        Err(err) => {
            return Err(err).with_context(|| {
                format!(
                    "failed to read existing pre-commit hook {}",
                    hook_path.display()
                )
            });
        }
    };

    let desired = merge_hook_block(
        existing.as_deref(),
        LATTICE_HOOK_BEGIN,
        LATTICE_HOOK_END,
        &lattice_hook_block(),
    );

    if args.check {
        if existing.as_deref() != Some(desired.as_str()) || !is_executable_hook(&hook_path) {
            bail!(
                "pre-commit hook at {} is missing, out of date, or not executable; run `cargo xtask install-hooks`",
                hook_path.display()
            );
        }
        println!(
            "install-hooks: OK (Lattice pre-commit hook verified at {} -> {PRE_COMMIT_WORKFLOW_REL})",
            hook_path.display()
        );
        return Ok(());
    }

    if let Some(parent) = hook_path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("failed to create {}", parent.display()))?;
    }
    std::fs::write(&hook_path, &desired)
        .with_context(|| format!("failed to write {}", hook_path.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&hook_path, std::fs::Permissions::from_mode(0o755))
            .with_context(|| format!("failed to chmod +x {}", hook_path.display()))?;
    }
    println!(
        "install-hooks: installed Lattice pre-commit hook at {} -> {PRE_COMMIT_WORKFLOW_REL}",
        hook_path.display()
    );
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let repo_root = find_repo_root()?;

    match cli.command {
        Commands::Check => {
            println!("==> Running cargo fmt --check...");
            let mut fmt_cmd = Command::new("cargo");
            fmt_cmd.current_dir(&repo_root).args(["fmt", "--check"]);
            run_command(fmt_cmd, "cargo fmt --check")?;

            println!("==> Running cargo clippy --workspace --all-targets -- -D warnings...");
            let mut clippy_cmd = Command::new("cargo");
            clippy_cmd.current_dir(&repo_root).args([
                "clippy",
                "--workspace",
                "--all-targets",
                "--",
                "-D",
                "warnings",
            ]);
            run_command(clippy_cmd, "cargo clippy")?;

            println!("==> Running cargo test --workspace...");
            let mut test_cmd = Command::new("cargo");
            test_cmd
                .current_dir(&repo_root)
                .args(["test", "--workspace"]);
            run_command(test_cmd, "cargo test --workspace")?;

            println!("==> Check completed successfully!");
        }
        Commands::Fmt => {
            println!("==> Running cargo fmt --all...");
            let mut cmd = Command::new("cargo");
            cmd.current_dir(&repo_root).args(["fmt", "--all"]);
            run_command(cmd, "cargo fmt --all")?;
        }
        Commands::BuildRelease => {
            println!(
                "==> Building release binaries (rsi-tools, rsi-runner, swarm-cli, swarm-cuda, swarm-server)..."
            );
            let mut cmd = Command::new("cargo");
            cmd.current_dir(&repo_root).args([
                "build",
                "--release",
                "-p",
                "rsi-tools",
                "-p",
                "rsi-runner",
                "-p",
                "swarm-cli",
                "-p",
                "swarm-cuda",
                "-p",
                "swarm-server",
            ]);
            run_command(cmd, "cargo build --release")?;
        }
        Commands::Ratchet(args) => {
            let rsi_tools_bin = repo_root.join("target/release/rsi-tools");
            if rsi_tools_bin.is_file() {
                println!(
                    "==> Running pure-Rust ratchet check via {}...",
                    rsi_tools_bin.display()
                );
                let mut cmd = Command::new(&rsi_tools_bin);
                cmd.current_dir(&repo_root)
                    .args(["ratchet", "check", "--quick"]);
                run_command(cmd, "rsi-tools ratchet check --quick")?;
            } else {
                println!("==> Running pure-Rust ratchet check via cargo run -p rsi-tools...");
                let mut cmd = Command::new("cargo");
                cmd.current_dir(&repo_root).args([
                    "run",
                    "-q",
                    "-p",
                    "rsi-tools",
                    "--",
                    "ratchet",
                    "check",
                    "--quick",
                ]);
                run_command(cmd, "rsi-tools ratchet check --quick")?;
            }
            if args.full {
                println!("==> Running full workspace Rust test gate...");
                let mut test_cmd = Command::new("cargo");
                test_cmd
                    .current_dir(&repo_root)
                    .args(["test", "--workspace"]);
                run_command(test_cmd, "cargo test --workspace")?;
            }
        }
        Commands::Parity => {
            println!("==> Building rsi-tools & rsi-runner --release...");
            let mut build_cmd = Command::new("cargo");
            build_cmd.current_dir(&repo_root).args([
                "build",
                "--release",
                "-p",
                "rsi-tools",
                "-p",
                "rsi-runner",
            ]);
            run_command(
                build_cmd,
                "cargo build --release -p rsi-tools -p rsi-runner",
            )?;

            println!("==> Running pure-Rust golden parity test suites...");
            let mut test_cmd = Command::new("cargo");
            test_cmd.current_dir(&repo_root).args([
                "test",
                "-p",
                "rsi-governance",
                "-p",
                "rsi-sim",
                "-p",
                "rsi-compiler",
                "-p",
                "rsi-runner",
            ]);
            run_command(test_cmd, "pure-Rust golden parity tests")?;
        }
        Commands::CudaBench => {
            let cuda_env = detect_cuda_env();
            println!("==> Building swarm-cuda-bench --release...");
            let mut build_cmd = Command::new("cargo");
            build_cmd.current_dir(&repo_root).args([
                "build",
                "--release",
                "-p",
                "swarm-cuda",
                "--bin",
                "swarm-cuda-bench",
            ]);
            apply_cuda_env(&mut build_cmd, &cuda_env);
            run_command(build_cmd, "cargo build --release swarm-cuda-bench")?;

            println!("==> Running swarm-cuda-bench...");
            let bench_bin = repo_root.join("target/release/swarm-cuda-bench");
            let mut bench_cmd = Command::new(bench_bin);
            bench_cmd.current_dir(&repo_root);
            apply_cuda_env(&mut bench_cmd, &cuda_env);
            run_command(bench_cmd, "swarm-cuda-bench")?;
        }
        Commands::CkptParity(args) => {
            let cuda_env = detect_cuda_env();
            println!("==> Building swarm-cuda-ckpt-parity --release...");
            let mut build_cmd = Command::new("cargo");
            build_cmd.current_dir(&repo_root).args([
                "build",
                "--release",
                "-p",
                "swarm-cuda",
                "--bin",
                "swarm-cuda-ckpt-parity",
            ]);
            apply_cuda_env(&mut build_cmd, &cuda_env);
            run_command(build_cmd, "cargo build --release swarm-cuda-ckpt-parity")?;

            println!("==> Running swarm-cuda-ckpt-parity...");
            let parity_bin = repo_root.join("target/release/swarm-cuda-ckpt-parity");
            let mut parity_cmd = Command::new(parity_bin);
            parity_cmd.current_dir(&repo_root);
            apply_cuda_env(&mut parity_cmd, &cuda_env);

            if let Some(ref proj) = args.projection_dir {
                parity_cmd.arg("--projection-dir").arg(proj);
            }
            if let Some(ref rwkv) = args.rwkv7_safetensors {
                parity_cmd.arg("--rwkv7-safetensors").arg(rwkv);
            }
            if !args.extra_args.is_empty() {
                parity_cmd.args(&args.extra_args);
            }

            run_command(parity_cmd, "swarm-cuda-ckpt-parity")?;
        }
        Commands::InstallHooks(args) => {
            run_install_hooks(&repo_root, &args)?;
        }
        Commands::PythonRatchet => {
            python_ratchet::run_python_ratchet(&repo_root)?;
        }
        Commands::MantleCheck => {
            mantle_gate::run_mantle_check(&repo_root)?;
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_repo_root_discovery() {
        let root = find_repo_root().expect("repo root must be discoverable");
        assert!(root.join("Cargo.toml").exists());
        let content = std::fs::read_to_string(root.join("Cargo.toml")).unwrap();
        assert!(content.contains("[workspace]"));
    }

    #[test]
    fn test_cli_parsing_subcommands() {
        // check
        let cli = Cli::try_parse_from(["xtask", "check"]).unwrap();
        assert_eq!(cli.command, Commands::Check);

        // fmt
        let cli = Cli::try_parse_from(["xtask", "fmt"]).unwrap();
        assert_eq!(cli.command, Commands::Fmt);

        // build-release
        let cli = Cli::try_parse_from(["xtask", "build-release"]).unwrap();
        assert_eq!(cli.command, Commands::BuildRelease);

        // ratchet default
        let cli = Cli::try_parse_from(["xtask", "ratchet"]).unwrap();
        assert_eq!(cli.command, Commands::Ratchet(RatchetArgs { full: false }));

        // ratchet --full
        let cli = Cli::try_parse_from(["xtask", "ratchet", "--full"]).unwrap();
        assert_eq!(cli.command, Commands::Ratchet(RatchetArgs { full: true }));

        // parity
        let cli = Cli::try_parse_from(["xtask", "parity"]).unwrap();
        assert_eq!(cli.command, Commands::Parity);

        // cuda-bench
        let cli = Cli::try_parse_from(["xtask", "cuda-bench"]).unwrap();
        assert_eq!(cli.command, Commands::CudaBench);

        // ckpt-parity default
        let cli = Cli::try_parse_from(["xtask", "ckpt-parity"]).unwrap();
        assert_eq!(cli.command, Commands::CkptParity(CkptParityArgs::default()));

        // ckpt-parity with args
        let cli = Cli::try_parse_from([
            "xtask",
            "ckpt-parity",
            "--projection-dir",
            "/tmp/proj",
            "--rwkv7-safetensors",
            "/tmp/model.safetensors",
            "--",
            "--batch",
            "8",
        ])
        .unwrap();
        assert_eq!(
            cli.command,
            Commands::CkptParity(CkptParityArgs {
                projection_dir: Some(PathBuf::from("/tmp/proj")),
                rwkv7_safetensors: Some(PathBuf::from("/tmp/model.safetensors")),
                extra_args: vec!["--batch".to_string(), "8".to_string()],
            })
        );

        // install-hooks default
        let cli = Cli::try_parse_from(["xtask", "install-hooks"]).unwrap();
        assert_eq!(
            cli.command,
            Commands::InstallHooks(InstallHooksArgs { check: false })
        );

        // install-hooks --check
        let cli = Cli::try_parse_from(["xtask", "install-hooks", "--check"]).unwrap();
        assert_eq!(
            cli.command,
            Commands::InstallHooks(InstallHooksArgs { check: true })
        );

        // python-ratchet
        let cli = Cli::try_parse_from(["xtask", "python-ratchet"]).unwrap();
        assert_eq!(cli.command, Commands::PythonRatchet);

        // mantle-check
        let cli = Cli::try_parse_from(["xtask", "mantle-check"]).unwrap();
        assert_eq!(cli.command, Commands::MantleCheck);
    }

    #[test]
    fn test_merge_hook_block_idempotent() {
        let block = lattice_hook_block();
        let fresh = merge_hook_block(None, LATTICE_HOOK_BEGIN, LATTICE_HOOK_END, &block);
        assert!(fresh.starts_with("#!/bin/sh\nset -eu\n"));
        assert!(fresh.contains("lattice pre-commit --fix || exit $?"));

        let second = merge_hook_block(Some(&fresh), LATTICE_HOOK_BEGIN, LATTICE_HOOK_END, &block);
        assert_eq!(fresh, second);

        let custom = "#!/bin/sh\necho custom\nexit 0\n";
        let merged = merge_hook_block(Some(custom), LATTICE_HOOK_BEGIN, LATTICE_HOOK_END, &block);
        let hook_pos = merged.find(LATTICE_HOOK_BEGIN).unwrap();
        let exit_pos = merged.find("exit 0").unwrap();
        assert!(hook_pos < exit_pos);
    }

    fn remove_tree_no_rda(path: &Path) {
        let Ok(meta) = std::fs::symlink_metadata(path) else {
            return;
        };
        if meta.is_dir() {
            if let Ok(entries) = std::fs::read_dir(path) {
                for entry in entries.flatten() {
                    remove_tree_no_rda(&entry.path());
                }
            }
            let _ = std::fs::remove_dir(path);
        } else {
            let _ = std::fs::remove_file(path);
        }
    }

    #[test]
    fn test_detect_cuda_env_prefers_mantle_then_dgx_then_nix() {
        let base = std::env::temp_dir().join(format!(
            "rsi-lab-xtask-cuda-env-test-{}",
            std::process::id()
        ));
        remove_tree_no_rda(&base);

        let mantle_store = base.join("mantle/store");
        let dgx_usr_local = base.join("mnt/dgx-os/usr/local");
        let nix_store = base.join("nix/store");
        let opengl_driver = base.join("run/opengl-driver/lib");

        let mantle_cuda = mantle_store.join("abc123-cuda-merged-12.8");
        let dgx_cuda = dgx_usr_local.join("cuda-13.0");
        let nix_cuda = nix_store.join("zzz999-cuda-merged-12.4");

        for root in [&mantle_cuda, &dgx_cuda, &nix_cuda] {
            std::fs::create_dir_all(root.join("include")).unwrap();
            std::fs::create_dir_all(root.join("lib64")).unwrap();
            std::fs::write(root.join("lib64/libcublas.so"), b"").unwrap();
        }
        std::fs::create_dir_all(&opengl_driver).unwrap();

        // 1. Prefers /mantle/store over DGX OS and /nix/store.
        let env1 =
            detect_cuda_env_from_roots(&mantle_store, &dgx_usr_local, &nix_store, &opengl_driver);
        assert_eq!(
            env1.cpath.as_deref(),
            Some(mantle_cuda.join("include").to_string_lossy().as_ref())
        );
        assert_eq!(
            env1.cublas_lib_path.as_deref(),
            Some(
                mantle_cuda
                    .join("lib64/libcublas.so")
                    .to_string_lossy()
                    .as_ref()
            )
        );
        assert!(env1.ld_library_path_entries.contains(&opengl_driver));

        // 2. Falls back to /mnt/dgx-os/usr/local/cuda-* before /nix/store.
        let empty_mantle = base.join("empty-mantle");
        std::fs::create_dir_all(&empty_mantle).unwrap();
        let env2 =
            detect_cuda_env_from_roots(&empty_mantle, &dgx_usr_local, &nix_store, &opengl_driver);
        assert_eq!(
            env2.cpath.as_deref(),
            Some(dgx_cuda.join("include").to_string_lossy().as_ref())
        );

        // 3. Falls back to /nix/store when neither Mantle nor DGX OS CUDA exists.
        let empty_dgx = base.join("empty-dgx");
        std::fs::create_dir_all(&empty_dgx).unwrap();
        let env3 =
            detect_cuda_env_from_roots(&empty_mantle, &empty_dgx, &nix_store, &opengl_driver);
        assert_eq!(
            env3.cpath.as_deref(),
            Some(nix_cuda.join("include").to_string_lossy().as_ref())
        );

        remove_tree_no_rda(&base);
    }

    #[test]
    fn test_detect_cuda_env_skips_doc_empty_dirs_and_finds_cublas_13() {
        let base = std::env::temp_dir().join(format!(
            "rsi-lab-xtask-cuda-env-hardened-test-{}",
            std::process::id()
        ));
        remove_tree_no_rda(&base);

        let mantle_store = base.join("mantle/store");
        let empty_dir = base.join("empty");
        let opengl_driver = base.join("run/opengl-driver/lib");
        std::fs::create_dir_all(&empty_dir).unwrap();
        std::fs::create_dir_all(&opengl_driver).unwrap();

        // Higher-sorting -doc / -man / -info outputs must be excluded even with fake payloads.
        for suffix in ["-doc", "-man", "-info"] {
            let excluded = mantle_store.join(format!("zzz999-cudatoolkit-13.1{suffix}"));
            std::fs::create_dir_all(excluded.join("include")).unwrap();
            std::fs::write(excluded.join("include/cuda.h"), b"").unwrap();
        }

        // Higher-sorting empty CUDA directory (no cuda.h, no nvcc, no libcublas.so*) must be skipped.
        let empty_cuda = mantle_store.join("zzy999-cuda-merged-13.0");
        std::fs::create_dir_all(empty_cuda.join("include")).unwrap();
        std::fs::create_dir_all(empty_cuda.join("lib64")).unwrap();

        // Valid lower-sorting CUDA root with versioned libcublas.so.13 under targets/sbsa-linux/lib.
        let real_cuda = mantle_store.join("aaa111-cuda-merged-13.0");
        std::fs::create_dir_all(real_cuda.join("include")).unwrap();
        std::fs::create_dir_all(real_cuda.join("targets/sbsa-linux/lib")).unwrap();
        std::fs::write(
            real_cuda.join("targets/sbsa-linux/lib/libcublas.so.13"),
            b"",
        )
        .unwrap();

        let env = detect_cuda_env_from_roots(&mantle_store, &empty_dir, &empty_dir, &opengl_driver);
        assert_eq!(
            env.cpath.as_deref(),
            Some(real_cuda.join("include").to_string_lossy().as_ref())
        );
        assert_eq!(
            env.cublas_lib_path.as_deref(),
            Some(
                real_cuda
                    .join("targets/sbsa-linux/lib/libcublas.so.13")
                    .to_string_lossy()
                    .as_ref()
            )
        );
        assert!(
            env.ld_library_path_entries
                .contains(&real_cuda.join("targets/sbsa-linux/lib"))
        );

        // Verify libcublas.so.12 fallback when only .so.12 is present.
        let nix_store = base.join("nix/store");
        let cuda12 = nix_store.join("bbb222-cudatoolkit-12.8");
        std::fs::create_dir_all(cuda12.join("lib")).unwrap();
        std::fs::write(cuda12.join("lib/libcublas.so.12"), b"").unwrap();
        let env12 = detect_cuda_env_from_roots(&empty_dir, &empty_dir, &nix_store, &opengl_driver);
        assert_eq!(
            env12.cublas_lib_path.as_deref(),
            Some(
                cuda12
                    .join("lib/libcublas.so.12")
                    .to_string_lossy()
                    .as_ref()
            )
        );

        remove_tree_no_rda(&base);
    }
}
