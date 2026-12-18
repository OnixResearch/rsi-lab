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
    /// Build and run swarm-cuda-bench with auto-detected NixOS/CUDA paths
    CudaBench,
    /// Build and run swarm-cuda-ckpt-parity
    CkptParity(CkptParityArgs),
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

pub fn detect_cuda_env() -> CudaEnv {
    let mut cpath = None;
    let mut cublas_lib_path = None;
    let mut ld_entries = Vec::new();

    // Check /nix/store for cuda-merged
    if let Ok(entries) = std::fs::read_dir("/nix/store") {
        for entry in entries.flatten() {
            let file_name = entry.file_name();
            let name_str = file_name.to_string_lossy();
            if name_str.contains("cuda-merged") {
                let p = entry.path();
                let inc = p.join("include");
                if inc.is_dir() {
                    cpath = Some(inc.to_string_lossy().to_string());
                }
                let lib_dir = p.join("lib");
                if lib_dir.is_dir() {
                    let cublas_so = lib_dir.join("libcublas.so");
                    if cublas_so.exists() {
                        cublas_lib_path = Some(cublas_so.to_string_lossy().to_string());
                    }
                    ld_entries.push(lib_dir);
                }
                let lib64_dir = p.join("lib64");
                if lib64_dir.is_dir() {
                    let cublas_so = lib64_dir.join("libcublas.so");
                    if cublas_lib_path.is_none() && cublas_so.exists() {
                        cublas_lib_path = Some(cublas_so.to_string_lossy().to_string());
                    }
                    ld_entries.push(lib64_dir);
                }
                break;
            }
        }
    }

    let opengl_driver = PathBuf::from("/run/opengl-driver/lib");
    if opengl_driver.is_dir() {
        ld_entries.push(opengl_driver);
    }

    CudaEnv {
        cpath,
        cublas_lib_path,
        ld_library_path_entries: ld_entries,
    }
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
    }
}
