#![forbid(unsafe_code)]
//! Imperative Shell adapter for the native Noble `.nssa` & `.nsrc` verification gate.
//!
//! Isolates all filesystem, subprocess, environment, and monotonic-clock effects outside
//! the pure-core [`rsi_noble_core::nssa_gate`] module:
//! - Portable, fail-closed binary discovery ([`discover_noble_toolchain`],
//!   [`discover_noble_toolchain_with_env`]) honoring `RSI_NOBLE_BIN`, `NOBLE_LOWER_BIN`,
//!   `NOBLE_WITNESS_CHECK_BIN` -> `PATH` -> `$HOME/.local/bin/*` with zero hardcoded
//!   user home paths.
//! - [`LocalNobleGatePort`] implementing [`NobleGatePort`] against live `noble` and
//!   `noble-lower` subprocesses.
//! - High-level live entrypoints: [`verify_nssa_end_to_end`],
//!   [`verify_nsrc_via_playground`], [`run_noble_gate_smoke`], and
//!   [`run_noble_gate_smoke_with_toolchain`].

use std::collections::BTreeMap;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use rsi_noble_core::nssa_gate::{
    LowerMode, LoweredArtifactInput, NOBLE_REPO_SENTINEL, NobleGateError, NobleGatePort,
    NobleGateSmokeReport, NobleToolchainPaths, NsrcPlaygroundOptions, NsrcPlaygroundReceipt,
    NssaGateOptions, NssaGateReceipt, run_noble_gate_smoke_with_port, verify_nsrc_with_port,
    verify_nssa_with_port,
};

static SHELL_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

// ---------------------------------------------------------------------------
// Portable, Fail-Closed Toolchain Discovery
// ---------------------------------------------------------------------------

struct TempWorkDir {
    path: PathBuf,
}

impl TempWorkDir {
    fn create(tag: &str) -> Result<Self, std::io::Error> {
        let seq = SHELL_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("rsi_noble_gate_{tag}_{}_{seq}", std::process::id()));
        fs::create_dir_all(&path)?;
        Ok(Self { path })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempWorkDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn is_executable_file(path: &Path) -> bool {
    match fs::metadata(path) {
        Ok(meta) => meta.is_file() && (meta.permissions().mode() & 0o111 != 0),
        Err(_) => false,
    }
}

fn expand_tilde(raw: &str, home_dir: Option<&Path>) -> PathBuf {
    if let Some(home) = home_dir {
        if raw == "~" {
            return home.to_path_buf();
        }
        if let Some(rest) = raw.strip_prefix("~/") {
            return home.join(rest);
        }
    }
    PathBuf::from(raw)
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum BinaryLookupOutcome {
    Found(PathBuf),
    EnvOverrideMissing { env_var: String, requested: String },
    Missing,
}

fn resolve_binary_in_env(
    binary_name: &str,
    env_var: &str,
    env: &BTreeMap<String, String>,
    home_dir: Option<&Path>,
) -> BinaryLookupOutcome {
    if let Some(raw_override) = env.get(env_var) {
        let trimmed = raw_override.trim();
        if !trimmed.is_empty() {
            let cand = expand_tilde(trimmed, home_dir);
            if is_executable_file(&cand) {
                return BinaryLookupOutcome::Found(fs::canonicalize(&cand).unwrap_or(cand));
            }
            return BinaryLookupOutcome::EnvOverrideMissing {
                env_var: env_var.to_owned(),
                requested: trimmed.to_owned(),
            };
        }
    }

    if let Some(path_var) = env.get("PATH") {
        for dir in std::env::split_paths(path_var) {
            if dir.as_os_str().is_empty() {
                continue;
            }
            let cand = dir.join(binary_name);
            if is_executable_file(&cand) {
                return BinaryLookupOutcome::Found(fs::canonicalize(&cand).unwrap_or(cand));
            }
        }
    }

    if let Some(home) = home_dir {
        let local_cand = home.join(".local").join("bin").join(binary_name);
        if is_executable_file(&local_cand) {
            return BinaryLookupOutcome::Found(fs::canonicalize(&local_cand).unwrap_or(local_cand));
        }
    }

    BinaryLookupOutcome::Missing
}

fn is_valid_lean_bin_dir(dir: &Path) -> bool {
    is_executable_file(&dir.join("lean")) && is_executable_file(&dir.join("leanexport"))
}

fn discover_lean_bin_dir(
    env: &BTreeMap<String, String>,
    home_dir: Option<&Path>,
) -> Option<PathBuf> {
    if let Some(raw) = env.get("NOBLE_LEAN_BIN_DIR") {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            let cand = expand_tilde(trimmed, home_dir);
            return is_valid_lean_bin_dir(&cand).then(|| fs::canonicalize(&cand).unwrap_or(cand));
        }
    }
    if let Some(raw) = env.get("NOBLE_TOOLCHAIN_DIR") {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            let cand = expand_tilde(trimmed, home_dir).join("bin");
            return is_valid_lean_bin_dir(&cand).then(|| fs::canonicalize(&cand).unwrap_or(cand));
        }
    }
    if let Some(path_var) = env.get("PATH") {
        for dir in std::env::split_paths(path_var) {
            if !dir.as_os_str().is_empty() && is_valid_lean_bin_dir(&dir) {
                return Some(fs::canonicalize(&dir).unwrap_or(dir));
            }
        }
    }
    if let Some(home) = home_dir {
        let default_cand = home
            .join(".local")
            .join("share")
            .join("noble-lean-4.35.0")
            .join("bin");
        if is_valid_lean_bin_dir(&default_cand) {
            return Some(fs::canonicalize(&default_cand).unwrap_or(default_cand));
        }
    }
    None
}

fn discover_noble_repo_root(
    env: &BTreeMap<String, String>,
    home_dir: Option<&Path>,
) -> Option<PathBuf> {
    if let Some(raw) = env.get("NOBLE_REPO_ROOT") {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            let cand = expand_tilde(trimmed, home_dir);
            return cand
                .join(NOBLE_REPO_SENTINEL)
                .is_file()
                .then(|| fs::canonicalize(&cand).unwrap_or(cand));
        }
    }
    if let Some(home) = home_dir {
        let candidates = [
            home.join("git").join("noble"),
            home.join("git").join("OnixResearch").join("noble-lang"),
            home.join("git").join("noble-lang"),
        ];
        for cand in candidates {
            if cand.join(NOBLE_REPO_SENTINEL).is_file() {
                return Some(fs::canonicalize(&cand).unwrap_or(cand));
            }
        }
    }
    None
}

/// Discover the native Noble toolchain from an explicit environment map and home directory.
///
/// Resolution order (fail-closed on invalid env overrides; zero hardcoded user paths):
/// - `noble`: `RSI_NOBLE_BIN` -> `PATH` -> `$HOME/.local/bin/noble`
/// - `noble-lower`: `NOBLE_LOWER_BIN` -> `PATH` -> `$HOME/.local/bin/noble-lower`
/// - `noble-witness-check`: `NOBLE_WITNESS_CHECK_BIN` -> `PATH` -> `$HOME/.local/bin/noble-witness-check` (optional)
#[must_use = "toolchain discovery result must be checked"]
pub fn discover_noble_toolchain_with_env(
    env: &BTreeMap<String, String>,
    home_dir: Option<&Path>,
) -> Result<NobleToolchainPaths, NobleGateError> {
    let noble = match resolve_binary_in_env("noble", "RSI_NOBLE_BIN", env, home_dir) {
        BinaryLookupOutcome::Found(p) => p,
        BinaryLookupOutcome::EnvOverrideMissing { env_var, requested } => {
            return Err(NobleGateError::NobleBinaryMissing {
                detail: format!("{env_var}=`{requested}` does not point to an executable file"),
            });
        }
        BinaryLookupOutcome::Missing => {
            return Err(NobleGateError::NobleBinaryMissing {
                detail: "could not locate executable `noble` via RSI_NOBLE_BIN, PATH, or $HOME/.local/bin/noble".to_owned(),
            });
        }
    };

    let noble_lower = match resolve_binary_in_env("noble-lower", "NOBLE_LOWER_BIN", env, home_dir) {
        BinaryLookupOutcome::Found(p) => p,
        BinaryLookupOutcome::EnvOverrideMissing { env_var, requested } => {
            return Err(NobleGateError::NobleLowerMissing {
                detail: format!("{env_var}=`{requested}` does not point to an executable file"),
            });
        }
        BinaryLookupOutcome::Missing => {
            return Err(NobleGateError::NobleLowerMissing {
                detail: "could not locate executable `noble-lower` via NOBLE_LOWER_BIN, PATH, or $HOME/.local/bin/noble-lower".to_owned(),
            });
        }
    };

    let noble_witness_check = match resolve_binary_in_env(
        "noble-witness-check",
        "NOBLE_WITNESS_CHECK_BIN",
        env,
        home_dir,
    ) {
        BinaryLookupOutcome::Found(p) => Some(p),
        BinaryLookupOutcome::EnvOverrideMissing { env_var, requested } => {
            return Err(NobleGateError::NobleBinaryMissing {
                detail: format!("{env_var}=`{requested}` does not point to an executable file"),
            });
        }
        BinaryLookupOutcome::Missing => None,
    };

    Ok(NobleToolchainPaths {
        noble,
        noble_lower,
        noble_witness_check,
        lean_bin_dir: discover_lean_bin_dir(env, home_dir),
        noble_repo_root: discover_noble_repo_root(env, home_dir),
    })
}

/// Discover the native Noble toolchain from the current process environment.
#[must_use = "toolchain discovery result must be checked"]
pub fn discover_noble_toolchain() -> Result<NobleToolchainPaths, NobleGateError> {
    let env: BTreeMap<String, String> = std::env::vars().collect();
    let home_dir = env
        .get("HOME")
        .map(String::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    discover_noble_toolchain_with_env(&env, home_dir.as_deref())
}

// ---------------------------------------------------------------------------
// Subprocess Adapter (`LocalNobleGatePort`)
// ---------------------------------------------------------------------------

fn format_combined_output(stdout: &[u8], stderr: &[u8]) -> String {
    let err = String::from_utf8_lossy(stderr);
    let out = String::from_utf8_lossy(stdout);
    let combined = if err.trim().is_empty() {
        out.trim().to_owned()
    } else if out.trim().is_empty() {
        err.trim().to_owned()
    } else {
        format!("{} | {}", err.trim(), out.trim())
    };
    combined.chars().take(480).collect()
}

fn env_is_nonempty(key: &str) -> bool {
    std::env::var(key)
        .ok()
        .is_some_and(|v| !v.trim().is_empty())
}

/// Live subprocess adapter executing `noble` and `noble-lower` on the local host.
#[derive(Clone, Debug)]
pub struct LocalNobleGatePort {
    toolchain: NobleToolchainPaths,
    origin: Instant,
}

impl LocalNobleGatePort {
    /// Construct a live port bound to resolved [`NobleToolchainPaths`].
    #[must_use]
    pub fn new(toolchain: NobleToolchainPaths) -> Self {
        Self {
            toolchain,
            origin: Instant::now(),
        }
    }

    /// Discover the local Noble toolchain and construct a live port.
    #[must_use = "port discovery result must be checked"]
    pub fn discover() -> Result<Self, NobleGateError> {
        Ok(Self::new(discover_noble_toolchain()?))
    }

    fn run_lower_store_world(
        &self,
        nssa_path: &Path,
        work_dir: &Path,
    ) -> Result<LoweredArtifactInput, NobleGateError> {
        let bin_path = work_dir.join("kernel.bin");
        let json_path = work_dir.join("lower.json");
        let output = Command::new(&self.toolchain.noble_lower)
            .arg("compile-store-world")
            .arg("--ssa")
            .arg(nssa_path)
            .arg("--out-bin")
            .arg(&bin_path)
            .arg("--out-json")
            .arg(&json_path)
            .output()
            .map_err(|source| NobleGateError::LowerFailed {
                detail: format!(
                    "failed to spawn `{}`: {source}",
                    self.toolchain.noble_lower.display()
                ),
            })?;
        if !output.status.success() {
            let code = output.status.code().unwrap_or(-1);
            return Err(NobleGateError::LowerFailed {
                detail: format!(
                    "compile-store-world exited {code}: {}",
                    format_combined_output(&output.stdout, &output.stderr)
                ),
            });
        }
        let envelope_json = fs::read(&json_path).map_err(|err| NobleGateError::LowerFailed {
            detail: format!("failed to read lowering receipt JSON: {err}"),
        })?;
        let bin_bytes = fs::read(&bin_path).map_err(|err| NobleGateError::LowerFailed {
            detail: format!("failed to read lowered .bin artifact: {err}"),
        })?;
        Ok(LoweredArtifactInput::StoreWorld {
            envelope_json,
            bin_bytes,
        })
    }

    fn run_lower_regalloc(
        &self,
        nssa_path: &Path,
        work_dir: &Path,
        fn_name: &str,
    ) -> Result<LoweredArtifactInput, NobleGateError> {
        let bin_path = work_dir.join("kernel_regalloc.bin");
        let elf_path = work_dir.join("kernel_regalloc.so");
        let output = Command::new(&self.toolchain.noble_lower)
            .arg("compile-store-world-regalloc")
            .arg("--ssa")
            .arg(nssa_path)
            .arg("--fn-name")
            .arg(fn_name)
            .arg("--out-bin")
            .arg(&bin_path)
            .arg("--out-elf")
            .arg(&elf_path)
            .arg("--json")
            .output()
            .map_err(|source| NobleGateError::LowerFailed {
                detail: format!(
                    "failed to spawn `{}`: {source}",
                    self.toolchain.noble_lower.display()
                ),
            })?;
        if !output.status.success() {
            let code = output.status.code().unwrap_or(-1);
            return Err(NobleGateError::LowerFailed {
                detail: format!(
                    "compile-store-world-regalloc exited {code}: {}",
                    format_combined_output(&output.stdout, &output.stderr)
                ),
            });
        }
        let bin_bytes = fs::read(&bin_path).map_err(|err| NobleGateError::LowerFailed {
            detail: format!("failed to read regalloc .bin artifact: {err}"),
        })?;
        let elf_bytes = fs::read(&elf_path).map_err(|err| NobleGateError::LowerFailed {
            detail: format!("failed to read regalloc ELF64 .so artifact: {err}"),
        })?;
        Ok(LoweredArtifactInput::StoreWorldRegalloc {
            receipt_json: output.stdout,
            bin_bytes,
            elf_bytes,
        })
    }
}

impl NobleGatePort for LocalNobleGatePort {
    fn toolchain_paths(&self) -> &NobleToolchainPaths {
        &self.toolchain
    }

    fn run_check_json(&self, nssa_source: &str) -> Result<Vec<u8>, NobleGateError> {
        let work = TempWorkDir::create("check").map_err(|err| NobleGateError::CheckFailed {
            detail: format!("failed to create temporary workspace: {err}"),
        })?;
        let nssa_path = work.path().join("kernel.nssa");
        fs::write(&nssa_path, nssa_source.as_bytes()).map_err(|err| {
            NobleGateError::CheckFailed {
                detail: format!("failed to write .nssa input file: {err}"),
            }
        })?;
        let output = Command::new(&self.toolchain.noble)
            .arg("check")
            .arg(&nssa_path)
            .arg("--json")
            .output()
            .map_err(|source| NobleGateError::CheckFailed {
                detail: format!(
                    "failed to spawn `{}`: {source}",
                    self.toolchain.noble.display()
                ),
            })?;
        if !output.status.success() {
            let code = output.status.code().unwrap_or(-1);
            return Err(NobleGateError::CheckFailed {
                detail: format!(
                    "exited with status {code}: {}",
                    format_combined_output(&output.stdout, &output.stderr)
                ),
            });
        }
        Ok(output.stdout)
    }

    fn run_guard_json(&self, nssa_source: &str) -> Result<Vec<u8>, NobleGateError> {
        let work = TempWorkDir::create("guard").map_err(|err| NobleGateError::GuardFailed {
            detail: format!("failed to create temporary workspace: {err}"),
        })?;
        let nssa_path = work.path().join("kernel.nssa");
        fs::write(&nssa_path, nssa_source.as_bytes()).map_err(|err| {
            NobleGateError::GuardFailed {
                detail: format!("failed to write .nssa input file: {err}"),
            }
        })?;
        let output = Command::new(&self.toolchain.noble)
            .arg("guard-nssa")
            .arg(&nssa_path)
            .arg("--fastvc")
            .arg("--json")
            .output()
            .map_err(|source| NobleGateError::GuardFailed {
                detail: format!(
                    "failed to spawn `{}`: {source}",
                    self.toolchain.noble.display()
                ),
            })?;
        let status_code = output.status.code().unwrap_or(-1);
        if status_code != 0 && status_code != 1 {
            return Err(NobleGateError::GuardFailed {
                detail: format!(
                    "exited with status {status_code}: {}",
                    format_combined_output(&output.stdout, &output.stderr)
                ),
            });
        }
        Ok(output.stdout)
    }

    fn run_lower_artifacts(
        &self,
        nssa_source: &str,
        fn_name: &str,
        mode: LowerMode,
    ) -> Result<LoweredArtifactInput, NobleGateError> {
        let work = TempWorkDir::create("lower").map_err(|err| NobleGateError::LowerFailed {
            detail: format!("failed to create temporary workspace: {err}"),
        })?;
        let nssa_path = work.path().join("kernel.nssa");
        fs::write(&nssa_path, nssa_source.as_bytes()).map_err(|err| {
            NobleGateError::LowerFailed {
                detail: format!("failed to write .nssa input file: {err}"),
            }
        })?;
        match mode {
            LowerMode::StoreWorld => self.run_lower_store_world(&nssa_path, work.path()),
            LowerMode::StoreWorldRegalloc => {
                self.run_lower_regalloc(&nssa_path, work.path(), fn_name)
            }
        }
    }

    fn run_playground_json(
        &self,
        nsrc_source: &str,
        args: &[i64],
        use_z3: bool,
    ) -> Result<Vec<u8>, NobleGateError> {
        let work =
            TempWorkDir::create("nsrc").map_err(|err| NobleGateError::NsrcPlaygroundFailed {
                detail: format!("failed to create temporary workspace: {err}"),
            })?;
        let nsrc_path = work.path().join("kernel.nsrc");
        fs::write(&nsrc_path, nsrc_source.as_bytes()).map_err(|err| {
            NobleGateError::NsrcPlaygroundFailed {
                detail: format!("failed to write .nsrc input file: {err}"),
            }
        })?;

        let mut cmd = Command::new(&self.toolchain.noble);
        cmd.arg("playground").arg("--file").arg(&nsrc_path);
        if !args.is_empty() {
            let joined: String = args
                .iter()
                .map(i64::to_string)
                .collect::<Vec<String>>()
                .join(",");
            cmd.arg("--args").arg(joined);
        }
        if use_z3 {
            cmd.arg("--z3");
        }
        cmd.arg("--json");

        let has_base_ndjson = env_is_nonempty("NOBLE_BYTEARRAY_REF_BASE_NDJSON")
            || env_is_nonempty("NOBLE_BASE_NDJSON");
        if !has_base_ndjson {
            if !env_is_nonempty("NOBLE_LEAN_BIN_DIR")
                && !env_is_nonempty("NOBLE_TOOLCHAIN_DIR")
                && let Some(ref lean_dir) = self.toolchain.lean_bin_dir
            {
                cmd.env("NOBLE_LEAN_BIN_DIR", lean_dir);
            }
            if !env_is_nonempty("NOBLE_REPO_ROOT")
                && let Some(ref repo_root) = self.toolchain.noble_repo_root
            {
                cmd.env("NOBLE_REPO_ROOT", repo_root);
            }
        }

        let output = cmd
            .output()
            .map_err(|source| NobleGateError::NsrcPlaygroundFailed {
                detail: format!(
                    "failed to spawn `{}`: {source}",
                    self.toolchain.noble.display()
                ),
            })?;
        if !output.status.success() {
            let code = output.status.code().unwrap_or(-1);
            return Err(NobleGateError::NsrcPlaygroundFailed {
                detail: format!(
                    "exited with status {code}: {}",
                    format_combined_output(&output.stdout, &output.stderr)
                ),
            });
        }
        Ok(output.stdout)
    }

    fn now_ms(&self) -> u64 {
        u64::try_from(self.origin.elapsed().as_millis()).unwrap_or(u64::MAX)
    }
}

// ---------------------------------------------------------------------------
// Live Convenience Entrypoints
// ---------------------------------------------------------------------------

/// Live end-to-end `.nssa` verification via `noble check`, `noble guard-nssa --fastvc`,
/// and `noble-lower`.
#[must_use = "end-to-end .nssa verification result must be checked"]
pub fn verify_nssa_end_to_end(
    toolchain: &NobleToolchainPaths,
    nssa_source: &str,
    options: &NssaGateOptions<'_>,
) -> Result<NssaGateReceipt, NobleGateError> {
    let port = LocalNobleGatePort::new(toolchain.clone());
    verify_nssa_with_port(&port, nssa_source, options)
}

/// Live `.nsrc` verification via `noble playground --file <f.nsrc> [--args ...] [--z3] --json`.
#[must_use = "playground verification result must be checked"]
pub fn verify_nsrc_via_playground(
    toolchain: &NobleToolchainPaths,
    nsrc_source: &str,
    options: &NsrcPlaygroundOptions<'_>,
) -> Result<NsrcPlaygroundReceipt, NobleGateError> {
    let port = LocalNobleGatePort::new(toolchain.clone());
    verify_nsrc_with_port(&port, nsrc_source, options)
}

/// Run the live 4-check Noble gate smoke suite against an already-discovered toolchain.
#[must_use]
pub fn run_noble_gate_smoke_with_toolchain(
    toolchain: &NobleToolchainPaths,
) -> NobleGateSmokeReport {
    let port = LocalNobleGatePort::new(toolchain.clone());
    run_noble_gate_smoke_with_port(&port)
}

/// Discover the live Noble toolchain and execute the 4-check native gate smoke suite.
#[must_use = "smoke report result must be checked"]
pub fn run_noble_gate_smoke() -> Result<NobleGateSmokeReport, NobleGateError> {
    let toolchain = discover_noble_toolchain()?;
    Ok(run_noble_gate_smoke_with_toolchain(&toolchain))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rsi_noble_core::nssa_gate::{
        NOBLE_GATE_SMOKE_SCHEMA_V1, PLAYGROUND_RESPONSE_SCHEMA_V1, PreDirective,
        SMOKE_CT_LEAKY_NSSA, SMOKE_NSRC_ARGS, SMOKE_NSRC_EXPECTED_RETURN, SMOKE_NSRC_SOURCE,
        SMOKE_VALID_CT_NSSA, SMOKE_VALID_CT_NSSA_FN, is_valid_blake3_hex64,
    };

    fn make_fake_exec(path: &Path) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).expect("create fake bin parent");
        }
        fs::write(path, b"#!/bin/sh\nexit 0\n").expect("write fake exec");
        let mut perms = fs::metadata(path).expect("meta").permissions();
        perms.set_mode(0o755);
        fs::set_permissions(path, perms).expect("chmod +x");
    }

    #[test]
    fn discover_noble_toolchain_with_env_honors_priority_and_fails_closed() {
        let tmp = TempWorkDir::create("disc_test").expect("tmp dir");
        let fake_home = tmp.path().join("home");
        let local_bin = fake_home.join(".local/bin");
        let path_bin = tmp.path().join("path_bin");
        let override_bin = tmp.path().join("override_bin");

        let local_noble = local_bin.join("noble");
        let local_lower = local_bin.join("noble-lower");
        let path_noble = path_bin.join("noble");
        let override_noble = override_bin.join("noble");
        let witness_bin = override_bin.join("noble-witness-check");

        make_fake_exec(&local_noble);
        make_fake_exec(&local_lower);
        make_fake_exec(&path_noble);
        make_fake_exec(&override_noble);
        make_fake_exec(&witness_bin);

        let mut env1 = BTreeMap::new();
        env1.insert(
            "RSI_NOBLE_BIN".to_owned(),
            override_noble.to_string_lossy().into_owned(),
        );
        env1.insert(
            "NOBLE_WITNESS_CHECK_BIN".to_owned(),
            witness_bin.to_string_lossy().into_owned(),
        );
        env1.insert("PATH".to_owned(), path_bin.to_string_lossy().into_owned());
        let tc1 = discover_noble_toolchain_with_env(&env1, Some(&fake_home))
            .expect("discovery with env override should succeed");
        assert_eq!(tc1.noble, fs::canonicalize(&override_noble).expect("canon"));
        assert_eq!(
            tc1.noble_lower,
            fs::canonicalize(&local_lower).expect("canon")
        );
        assert_eq!(
            tc1.noble_witness_check,
            Some(fs::canonicalize(&witness_bin).expect("canon"))
        );

        let mut env2 = BTreeMap::new();
        env2.insert("PATH".to_owned(), path_bin.to_string_lossy().into_owned());
        let tc2 = discover_noble_toolchain_with_env(&env2, Some(&fake_home))
            .expect("discovery via PATH should succeed");
        assert_eq!(tc2.noble, fs::canonicalize(&path_noble).expect("canon"));

        let mut env3 = BTreeMap::new();
        env3.insert(
            "RSI_NOBLE_BIN".to_owned(),
            tmp.path()
                .join("does_not_exist")
                .to_string_lossy()
                .into_owned(),
        );
        env3.insert("PATH".to_owned(), path_bin.to_string_lossy().into_owned());
        let err3 = discover_noble_toolchain_with_env(&env3, Some(&fake_home))
            .expect_err("broken RSI_NOBLE_BIN must fail closed");
        assert!(matches!(err3, NobleGateError::NobleBinaryMissing { .. }));

        let mut env4 = BTreeMap::new();
        env4.insert(
            "NOBLE_LOWER_BIN".to_owned(),
            tmp.path()
                .join("missing_lower")
                .to_string_lossy()
                .into_owned(),
        );
        let err4 = discover_noble_toolchain_with_env(&env4, Some(&fake_home))
            .expect_err("broken NOBLE_LOWER_BIN must fail closed");
        assert!(matches!(err4, NobleGateError::NobleLowerMissing { .. }));

        let mut env5 = BTreeMap::new();
        env5.insert(
            "NOBLE_WITNESS_CHECK_BIN".to_owned(),
            tmp.path()
                .join("missing_witness_check")
                .to_string_lossy()
                .into_owned(),
        );
        let err5 = discover_noble_toolchain_with_env(&env5, Some(&fake_home))
            .expect_err("broken NOBLE_WITNESS_CHECK_BIN must fail closed");
        assert!(matches!(err5, NobleGateError::NobleBinaryMissing { .. }));
    }

    fn discover_live_toolchain_or_skip() -> Option<NobleToolchainPaths> {
        match discover_noble_toolchain() {
            Ok(tc) => Some(tc),
            Err(err) => {
                let require_noble = std::env::var("RSI_REQUIRE_NOBLE")
                    .ok()
                    .is_some_and(|v| v.trim() == "1");
                if require_noble {
                    panic!("RSI_REQUIRE_NOBLE=1 but live Noble toolchain discovery failed: {err}");
                }
                eprintln!(
                    "skipping live Noble binary test (set RSI_REQUIRE_NOBLE=1 to enforce): {err}"
                );
                None
            }
        }
    }

    #[test]
    fn live_verify_nssa_end_to_end_passes_store_world_and_regalloc() {
        let Some(tc) = discover_live_toolchain_or_skip() else {
            return;
        };
        let expected_pre = [PreDirective::readable_const(0, 16)];

        let sw_opts = NssaGateOptions {
            expected_fn: Some(SMOKE_VALID_CT_NSSA_FN),
            require_ct_policy: true,
            required_secrets: &["%io"],
            expected_pre_directives: Some(&expected_pre),
            lower_mode: LowerMode::StoreWorld,
        };
        let sw = verify_nssa_end_to_end(&tc, SMOKE_VALID_CT_NSSA, &sw_opts)
            .expect("valid CT .nssa must pass StoreWorld gate");
        assert_eq!(sw.fn_name, SMOKE_VALID_CT_NSSA_FN);
        assert!(sw.noble_check_ok);
        assert!(sw.whole_input_exhausted);
        assert!(sw.definite_assignment_ok);
        assert!(sw.linearity_ok);
        assert!(sw.ct_policy_declared);
        assert_eq!(sw.ct_hazard_count, 0);
        assert!(sw.noble_guard_ok);
        assert_eq!(sw.bounds_error_count, 0);
        assert!(sw.lowering_ok);
        assert!(sw.code_bytes > 0);
        assert!(is_valid_blake3_hex64(&sw.ssa_blake3));
        assert!(is_valid_blake3_hex64(&sw.linked_text_blake3));
        assert_eq!(sw.pre_directives, expected_pre.to_vec());

        let ra_opts = NssaGateOptions {
            lower_mode: LowerMode::StoreWorldRegalloc,
            ..sw_opts
        };
        let ra = verify_nssa_end_to_end(&tc, SMOKE_VALID_CT_NSSA, &ra_opts)
            .expect("valid CT .nssa must pass Regalloc gate");
        assert!(ra.code_bytes > 0);
        assert!(ra.code_bytes <= sw.code_bytes);
        assert!(ra.elf_blake3.as_deref().is_some_and(is_valid_blake3_hex64));
    }

    #[test]
    fn live_verify_nssa_rejects_ct_hazard_missing_policy_and_pre_mismatch() {
        let Some(tc) = discover_live_toolchain_or_skip() else {
            return;
        };

        let leaky_opts = NssaGateOptions {
            expected_fn: Some("leaky_ct_smoke"),
            require_ct_policy: true,
            required_secrets: &["k"],
            expected_pre_directives: None,
            lower_mode: LowerMode::StoreWorld,
        };
        let leaky_err = verify_nssa_end_to_end(&tc, SMOKE_CT_LEAKY_NSSA, &leaky_opts)
            .expect_err("secret-branching kernel MUST be rejected");
        match leaky_err {
            NobleGateError::CtHazardDetected { count, hazards, .. } => {
                assert!(count > 0);
                assert!(
                    hazards.iter().any(|h| h == "H_CT_SECRET_BRANCH"),
                    "expected H_CT_SECRET_BRANCH, got {hazards:?}"
                );
            }
            other => panic!("expected CtHazardDetected, got {other:?}"),
        }

        let no_ct_src =
            SMOKE_VALID_CT_NSSA.replace("// @contract.ct public(%len, %seed) secret(%io)\n", "");
        let no_ct_err = verify_nssa_end_to_end(&tc, &no_ct_src, &NssaGateOptions::default())
            .expect_err("missing CT policy MUST fail closed");
        assert!(matches!(no_ct_err, NobleGateError::CtPolicyMissing { .. }));

        let wrong_pre = [PreDirective::readable_const(0, 32)];
        let pre_opts = NssaGateOptions {
            expected_fn: Some(SMOKE_VALID_CT_NSSA_FN),
            require_ct_policy: true,
            required_secrets: &["%io"],
            expected_pre_directives: Some(&wrong_pre),
            lower_mode: LowerMode::StoreWorld,
        };
        let pre_err = verify_nssa_end_to_end(&tc, SMOKE_VALID_CT_NSSA, &pre_opts)
            .expect_err("mismatched @pre capacity MUST fail closed");
        assert!(matches!(
            pre_err,
            NobleGateError::PreconditionMismatch { .. }
        ));
    }

    #[test]
    fn live_verify_nsrc_via_playground_checks_parity_expected_return_and_z3() {
        let Some(tc) = discover_live_toolchain_or_skip() else {
            return;
        };

        let ok_opts = NsrcPlaygroundOptions {
            args: SMOKE_NSRC_ARGS,
            use_z3: false,
            expected_return: Some(SMOKE_NSRC_EXPECTED_RETURN),
            require_parity: true,
            require_bytearray_ref: true,
        };
        let rcpt = verify_nsrc_via_playground(&tc, SMOKE_NSRC_SOURCE, &ok_opts)
            .expect("live .nsrc playground verification must pass");
        assert_eq!(rcpt.schema, PLAYGROUND_RESPONSE_SCHEMA_V1);
        assert_eq!(rcpt.source_format, "nsrc");
        assert_eq!(rcpt.fn_name, "mix_u64");
        assert_eq!(rcpt.return_value, SMOKE_NSRC_EXPECTED_RETURN);
        assert_eq!(rcpt.flat_eval_return_value, SMOKE_NSRC_EXPECTED_RETURN);
        assert!(rcpt.parity_ok);
        assert!(rcpt.bytearray_ref_verified);
        assert!(!rcpt.execution_admitted);
        assert!(rcpt.wasm_bytes_len > 0);
        assert!(is_valid_blake3_hex64(&rcpt.ssa_blake3));
        assert!(is_valid_blake3_hex64(&rcpt.wasm_blake3));

        let wrong_ret_opts = NsrcPlaygroundOptions {
            expected_return: Some(SMOKE_NSRC_EXPECTED_RETURN + 1),
            ..ok_opts
        };
        assert!(matches!(
            verify_nsrc_via_playground(&tc, SMOKE_NSRC_SOURCE, &wrong_ret_opts),
            Err(NobleGateError::NsrcPlaygroundFailed { .. })
        ));

        let z3_opts = NsrcPlaygroundOptions {
            use_z3: true,
            ..ok_opts
        };
        let z3_err = verify_nsrc_via_playground(&tc, SMOKE_NSRC_SOURCE, &z3_opts)
            .expect_err("unannotated .nsrc with use_z3=true must fail closed");
        match z3_err {
            NobleGateError::NsrcPlaygroundFailed { detail } => {
                assert!(
                    detail.contains("not_annotated") || detail.contains("unsat_hint_only"),
                    "expected fail-closed Z3 status diagnostic, got: {detail}"
                );
            }
            other => panic!("expected NsrcPlaygroundFailed for unannotated --z3, got {other:?}"),
        }
    }

    #[test]
    fn live_run_noble_gate_smoke_passes_all_four_checks() {
        let Some(_tc) = discover_live_toolchain_or_skip() else {
            return;
        };
        let report = run_noble_gate_smoke().expect("live smoke gate must complete");
        assert_eq!(report.schema, NOBLE_GATE_SMOKE_SCHEMA_V1);
        assert_eq!(report.checks.len(), 4);
        assert!(
            report.passed,
            "all 4 live smoke checks must pass: {:?}",
            report.checks
        );
        assert!(
            report.elapsed_ms < 10_000,
            "smoke gate exceeded 10s ceiling: {}ms",
            report.elapsed_ms
        );
    }
}
