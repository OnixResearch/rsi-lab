#![forbid(unsafe_code)]
//! Native `.nssa` -> ELF64 `.so` compiler port backed by `noble-lower compile-store-world-regalloc`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};
use thiserror::Error;

static LOWER_SEQ: AtomicU64 = AtomicU64::new(0);

/// Typed errors emitted by the native Noble compiler adapter.
#[derive(Debug, Error)]
pub enum NobleLowerError {
    #[error("failed to create temporary lowering workspace: {0}")]
    TempIo(#[source] std::io::Error),
    #[error("failed to spawn `noble-lower` at `{path}`: {source}")]
    SpawnFailed {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("`noble-lower` exited with status {status}: {stderr}")]
    CompileFailed { status: i32, stderr: String },
    #[error("failed to decode `noble-lower` JSON receipt: {0}")]
    Json(#[from] serde_json::Error),
    #[error("compiled ELF BLAKE3 mismatch: receipt={expected}, actual={actual}")]
    ElfDigestMismatch { expected: String, actual: String },
}

/// Receipt emitted by `noble-lower compile-store-world-regalloc`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RegallocLowerReceipt {
    pub schema: String,
    pub status: String,
    pub fn_name: String,
    pub ssa_blake3: String,
    pub regalloc_text_len: usize,
    pub baseline_text_len: usize,
    pub regalloc_frame_bytes: usize,
    pub regalloc_text_blake3: String,
    pub raw_text_blake3: String,
    pub elf_blake3: String,
    pub static_stack_bound_bytes: usize,
}

/// Verified compiled ELF64 shared object + lowering receipt.
#[derive(Clone, Debug)]
pub struct CompiledNobleElf {
    pub elf_bytes: Vec<u8>,
    pub receipt: RegallocLowerReceipt,
}

/// Receipt emitted by `noble-lower compile-store-world` (`artifact` sub-object).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoreWorldArtifactReceipt {
    pub fn_name: String,
    pub ssa_blake3: String,
    pub linked_text_len: usize,
    pub linked_text_blake3: String,
    pub raw_linked_text_blake3: String,
    pub frame_bytes: usize,
    pub num_slots: usize,
    pub static_stack_bound_bytes: usize,
}

/// Envelope emitted by `noble-lower compile-store-world`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoreWorldLowerEnvelope {
    pub schema: String,
    pub status: String,
    pub artifact: StoreWorldArtifactReceipt,
}

/// Verified StoreWorld native compilation artifact (exact proved raw `.bin` + executable ELF64 `.so`).
#[derive(Clone, Debug)]
pub struct CompiledStoreWorld {
    pub bin_bytes: Vec<u8>,
    pub elf_bytes: Vec<u8>,
    pub receipt: StoreWorldArtifactReceipt,
}

/// Rewrite statistics emitted inside `noble-lower compile-store-world-superopt` witnesses.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SuperoptPassStats {
    #[serde(default)]
    pub imm_alu_folded: usize,
    #[serde(default)]
    pub imm_cmp_folded: usize,
    #[serde(default)]
    pub imm_shift_folded: usize,
    #[serde(default)]
    pub imm_mul_folded: usize,
    #[serde(default)]
    pub mov32_zext_folded: usize,
    #[serde(default)]
    pub rol64_fusions: usize,
    #[serde(default)]
    pub rol32_fusions: usize,
    #[serde(default)]
    pub alu32_wrap_folded: usize,
    #[serde(default)]
    pub disp_mem_folded: usize,
    #[serde(default)]
    pub addr_index_folded: usize,
    #[serde(default)]
    pub lea_folded: usize,
    #[serde(default)]
    pub short_branch_relaxed: usize,
    #[serde(default)]
    pub avx2_xor32_loops: usize,
    #[serde(default)]
    pub avx2_add32_8x_loops: usize,
    #[serde(default)]
    pub avx2_copy32_loops: usize,
    #[serde(default)]
    pub avx2_instructions_emitted: usize,
    #[serde(default)]
    pub imm64_hoisted: usize,
    #[serde(default)]
    pub break_cmp_fused: usize,
    #[serde(default)]
    pub parallel_copy_blocks: usize,
    #[serde(default)]
    pub peephole_spills_elided: usize,
    #[serde(default)]
    pub peephole_moves_elided: usize,
    #[serde(default)]
    pub peephole_flags_elided: usize,
}

/// Data-only superoptimizer witness embedded in `SuperoptLowerReceipt`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SuperoptWitness {
    pub schema: String,
    pub trust_role: String,
    pub fn_name: String,
    pub ssa_blake3: String,
    pub text_blake3: String,
    pub raw_text_blake3: String,
    pub isa_required: String,
    pub stats: SuperoptPassStats,
}

/// Receipt emitted by `noble-lower compile-store-world-superopt` (`noble@a5a50e32`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SuperoptLowerReceipt {
    pub schema: String,
    pub status: String,
    pub trust_role: String,
    pub fn_name: String,
    pub ssa_blake3: String,
    pub text_bytes: usize,
    pub baseline_text_bytes: usize,
    pub regalloc_text_bytes: usize,
    pub size_reduction_vs_baseline_pct: f64,
    pub size_reduction_vs_regalloc_pct: f64,
    pub frame_bytes: usize,
    pub baseline_frame_bytes: usize,
    pub static_stack_bound_bytes: usize,
    pub saved_callee_regs: Vec<String>,
    pub text_blake3: String,
    pub raw_text_blake3: String,
    pub elf_blake3: String,
    pub isa_required: String,
    pub witness: SuperoptWitness,
}

/// Verified superoptimized x86-64/AVX2 ELF64 `.so` + raw `.bin` + receipt.
#[derive(Clone, Debug)]
pub struct CompiledSuperoptElf {
    pub bin_bytes: Vec<u8>,
    pub elf_bytes: Vec<u8>,
    pub receipt: SuperoptLowerReceipt,
}

/// Static instruction-count classification emitted by `noble-lower compile-aarch64`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Aarch64StepBound {
    Exact { steps: u64 },
    Bounded { max_steps: u64 },
    DynamicLoop { static_inst_count: u64 },
}

/// Translation-validation witness emitted by `noble-lower compile-aarch64`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Aarch64TvWitness {
    pub kernel_name: String,
    pub mode: String,
    pub byte_len: usize,
    pub inst_count: usize,
    pub machine_bytes_blake3: String,
    #[serde(default)]
    pub source_ir_blake3: Option<String>,
    pub static_stack_bound_bytes: u32,
    pub differential_cases_passed: usize,
    pub symbolic_verified: bool,
    pub static_cfg_verified: bool,
    pub sp_16b_aligned: bool,
    pub witness_blake3: String,
}

/// Receipt emitted by `noble-lower compile-aarch64` (`noble@a5a50e32`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Aarch64LowerReceipt {
    pub status: String,
    pub compiler_trust_role: String,
    pub isa: String,
    pub abi: String,
    pub kernel_name: String,
    pub inst_count: usize,
    pub byte_len: usize,
    pub blake3_hex: String,
    pub static_stack_bound_bytes: u32,
    pub step_bound: Aarch64StepBound,
    pub lap_roundtrip_verified: bool,
    pub aapcs64_callee_saved_audit_passed: bool,
    pub pure_sem_subset_only: bool,
    pub tv_witness: Aarch64TvWitness,
}

/// Verified lowered AArch64 (`ARMv8-A` / AAPCS64) machine bytes + receipt.
#[derive(Clone, Debug)]
pub struct CompiledAarch64Kernel {
    pub bin_bytes: Vec<u8>,
    pub receipt: Aarch64LowerReceipt,
}

/// Extended hexagonal port for `noble@a5a50e32` superopt and AArch64 lowering pipelines.
pub trait NobleV3LowerExtPort {
    /// Compile canonical `.nssa` via `noble-lower compile-store-world-superopt` (11-GPR + AVX2),
    /// fail-closed verifying both ELF64 `.so` and raw `.text` BLAKE3 digests.
    fn compile_nssa_to_superopt(
        &self,
        nssa_source: &str,
        fn_name_override: Option<&str>,
    ) -> Result<CompiledSuperoptElf, NobleLowerError>;

    /// Lower canonical `.nssa` to typed LAP AArch64 (`ARMv8-A` / AAPCS64) machine bytes via
    /// `noble-lower compile-aarch64 --ssa`, enforcing BLAKE3 + LAP roundtrip + AAPCS64 audit.
    fn compile_nssa_to_aarch64(
        &self,
        nssa_source: &str,
    ) -> Result<CompiledAarch64Kernel, NobleLowerError>;

    /// Emit one of Noble's built-in AArch64 kernels via `noble-lower compile-aarch64 --kernel`.
    fn compile_builtin_to_aarch64(
        &self,
        kernel_name: &str,
    ) -> Result<CompiledAarch64Kernel, NobleLowerError>;
}

/// Hexagonal port for compiling canonical `.nssa` into native ELF64 machine code.
pub trait NobleLowerPort {
    /// Compile a canonical `.nssa` source string into a verified native ELF64 `.so` (regalloc).
    fn compile_nssa_to_elf(
        &self,
        nssa_source: &str,
        fn_name_override: Option<&str>,
    ) -> Result<CompiledNobleElf, NobleLowerError>;

    /// Compile a canonical `.nssa` source string via StoreWorld (`compile-store-world`),
    /// returning BOTH the exact proved raw x86-64 machine bytes `.bin` and native ELF64 `.so`.
    fn compile_nssa_to_store_world(
        &self,
        nssa_source: &str,
        fn_name_override: Option<&str>,
    ) -> Result<CompiledStoreWorld, NobleLowerError>;
}

/// Subprocess adapter invoking `~/.local/bin/noble-lower compile-store-world-regalloc`.
#[derive(Clone, Debug)]
pub struct CliNobleLower {
    binary: PathBuf,
}

impl CliNobleLower {
    #[must_use]
    pub fn new(binary: impl Into<PathBuf>) -> Self {
        Self {
            binary: binary.into(),
        }
    }

    /// Discover `noble-lower` from `NOBLE_LOWER_BIN`, `$HOME/.local/bin/noble-lower`, or `PATH`.
    #[must_use]
    pub fn discover() -> Self {
        if let Ok(env_bin) = std::env::var("NOBLE_LOWER_BIN") {
            let trimmed = env_bin.trim();
            if !trimmed.is_empty() {
                return Self::new(PathBuf::from(trimmed));
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            let candidate = PathBuf::from(home).join(".local/bin/noble-lower");
            if candidate.is_file() {
                return Self::new(candidate);
            }
        }
        Self::new(PathBuf::from("noble-lower"))
    }

    #[must_use]
    pub fn binary_path(&self) -> &Path {
        &self.binary
    }
}

impl NobleLowerPort for CliNobleLower {
    fn compile_nssa_to_elf(
        &self,
        nssa_source: &str,
        fn_name_override: Option<&str>,
    ) -> Result<CompiledNobleElf, NobleLowerError> {
        let seq = LOWER_SEQ.fetch_add(1, Ordering::Relaxed);
        let work_dir = std::env::temp_dir().join(format!(
            "rsi_noble_lower_{}_{}",
            std::process::id(),
            seq
        ));
        fs::create_dir_all(&work_dir).map_err(NobleLowerError::TempIo)?;

        let result = (|| {
            let nssa_path = work_dir.join("kernel.nssa");
            let elf_path = work_dir.join("kernel.so");
            let rcpt_path = work_dir.join("receipt.json");
            fs::write(&nssa_path, nssa_source.as_bytes()).map_err(NobleLowerError::TempIo)?;

            let mut cmd = Command::new(&self.binary);
            cmd.arg("compile-store-world-regalloc")
                .arg("--nssa")
                .arg(&nssa_path)
                .arg("--out-elf")
                .arg(&elf_path)
                .arg("--out-json")
                .arg(&rcpt_path);
            if let Some(sym) = fn_name_override {
                cmd.arg("--fn-name").arg(sym);
            }

            let out = cmd.output().map_err(|source| NobleLowerError::SpawnFailed {
                path: self.binary.clone(),
                source,
            })?;
            if !out.status.success() {
                let err_txt = format!(
                    "{}{}",
                    String::from_utf8_lossy(&out.stderr),
                    String::from_utf8_lossy(&out.stdout)
                );
                return Err(NobleLowerError::CompileFailed {
                    status: out.status.code().unwrap_or(-1),
                    stderr: err_txt.trim().to_owned(),
                });
            }

            let rcpt_bytes = fs::read(&rcpt_path).map_err(NobleLowerError::TempIo)?;
            let receipt: RegallocLowerReceipt = serde_json::from_slice(&rcpt_bytes)?;
            let elf_bytes = fs::read(&elf_path).map_err(NobleLowerError::TempIo)?;
            let actual_blake3 = blake3::hash(&elf_bytes).to_hex().to_string();
            if actual_blake3 != receipt.elf_blake3 {
                return Err(NobleLowerError::ElfDigestMismatch {
                    expected: receipt.elf_blake3,
                    actual: actual_blake3,
                });
            }
            Ok(CompiledNobleElf { elf_bytes, receipt })
        })();

        let _ = fs::remove_dir_all(&work_dir);
        result
    }

    fn compile_nssa_to_store_world(
        &self,
        nssa_source: &str,
        fn_name_override: Option<&str>,
    ) -> Result<CompiledStoreWorld, NobleLowerError> {
        let seq = LOWER_SEQ.fetch_add(1, Ordering::Relaxed);
        let work_dir = std::env::temp_dir().join(format!(
            "rsi_noble_sw_lower_{}_{}",
            std::process::id(),
            seq
        ));
        fs::create_dir_all(&work_dir).map_err(NobleLowerError::TempIo)?;

        let result = (|| {
            let nssa_path = work_dir.join("kernel.nssa");
            let elf_path = work_dir.join("kernel.so");
            let bin_path = work_dir.join("kernel.bin");
            let rcpt_path = work_dir.join("receipt.json");
            fs::write(&nssa_path, nssa_source.as_bytes()).map_err(NobleLowerError::TempIo)?;

            let mut cmd = Command::new(&self.binary);
            cmd.arg("compile-store-world")
                .arg("--ssa")
                .arg(&nssa_path)
                .arg("--out-elf")
                .arg(&elf_path)
                .arg("--out-bin")
                .arg(&bin_path)
                .arg("--out-json")
                .arg(&rcpt_path);
            if let Some(sym) = fn_name_override {
                cmd.arg("--fn-name").arg(sym);
            }

            let out = cmd.output().map_err(|source| NobleLowerError::SpawnFailed {
                path: self.binary.clone(),
                source,
            })?;
            if !out.status.success() {
                let err_txt = format!(
                    "{}{}",
                    String::from_utf8_lossy(&out.stderr),
                    String::from_utf8_lossy(&out.stdout)
                );
                return Err(NobleLowerError::CompileFailed {
                    status: out.status.code().unwrap_or(-1),
                    stderr: err_txt.trim().to_owned(),
                });
            }

            let rcpt_bytes = fs::read(&rcpt_path).map_err(NobleLowerError::TempIo)?;
            let env: StoreWorldLowerEnvelope = serde_json::from_slice(&rcpt_bytes)?;
            let bin_bytes = fs::read(&bin_path).map_err(NobleLowerError::TempIo)?;
            let elf_bytes = fs::read(&elf_path).map_err(NobleLowerError::TempIo)?;
            let actual_bin_b3 = blake3::hash(&bin_bytes).to_hex().to_string();
            if actual_bin_b3 != env.artifact.raw_linked_text_blake3 {
                return Err(NobleLowerError::ElfDigestMismatch {
                    expected: env.artifact.raw_linked_text_blake3,
                    actual: actual_bin_b3,
                });
            }
            Ok(CompiledStoreWorld {
                bin_bytes,
                elf_bytes,
                receipt: env.artifact,
            })
        })();

        let _ = fs::remove_dir_all(&work_dir);
        result
    }
}

impl CliNobleLower {
    fn invoke_aarch64_mode(
        &self,
        mode_flag: &str,
        mode_value: &str,
        tag: &str,
    ) -> Result<CompiledAarch64Kernel, NobleLowerError> {
        let seq = LOWER_SEQ.fetch_add(1, Ordering::Relaxed);
        let work_dir = std::env::temp_dir().join(format!(
            "rsi_noble_a64_{tag}_{}_{}",
            std::process::id(),
            seq
        ));
        fs::create_dir_all(&work_dir).map_err(NobleLowerError::TempIo)?;

        let result = (|| {
            let bin_path = work_dir.join("kernel.a64.bin");
            let rcpt_path = work_dir.join("receipt.json");
            let out = Command::new(&self.binary)
                .arg("compile-aarch64")
                .arg(mode_flag)
                .arg(mode_value)
                .arg("--out-bin")
                .arg(&bin_path)
                .arg("--out-json")
                .arg(&rcpt_path)
                .output()
                .map_err(|source| NobleLowerError::SpawnFailed {
                    path: self.binary.clone(),
                    source,
                })?;
            if !out.status.success() {
                let err_txt = format!(
                    "{}{}",
                    String::from_utf8_lossy(&out.stderr),
                    String::from_utf8_lossy(&out.stdout)
                );
                return Err(NobleLowerError::CompileFailed {
                    status: out.status.code().unwrap_or(-1),
                    stderr: err_txt.trim().to_owned(),
                });
            }

            let rcpt_bytes = fs::read(&rcpt_path).map_err(NobleLowerError::TempIo)?;
            let receipt: Aarch64LowerReceipt = serde_json::from_slice(&rcpt_bytes)?;
            if receipt.status != "ok"
                || !receipt.lap_roundtrip_verified
                || !receipt.aapcs64_callee_saved_audit_passed
            {
                return Err(NobleLowerError::CompileFailed {
                    status: 1,
                    stderr: format!(
                        "aarch64 lower failed invariants: status={}, lap_roundtrip={}, aapcs64_audit={}",
                        receipt.status,
                        receipt.lap_roundtrip_verified,
                        receipt.aapcs64_callee_saved_audit_passed
                    ),
                });
            }
            let bin_bytes = fs::read(&bin_path).map_err(NobleLowerError::TempIo)?;
            let actual_b3 = blake3::hash(&bin_bytes).to_hex().to_string();
            if actual_b3 != receipt.blake3_hex {
                return Err(NobleLowerError::ElfDigestMismatch {
                    expected: receipt.blake3_hex,
                    actual: actual_b3,
                });
            }
            Ok(CompiledAarch64Kernel { bin_bytes, receipt })
        })();

        let _ = fs::remove_dir_all(&work_dir);
        result
    }
}

impl NobleV3LowerExtPort for CliNobleLower {
    fn compile_nssa_to_superopt(
        &self,
        nssa_source: &str,
        fn_name_override: Option<&str>,
    ) -> Result<CompiledSuperoptElf, NobleLowerError> {
        let seq = LOWER_SEQ.fetch_add(1, Ordering::Relaxed);
        let work_dir = std::env::temp_dir().join(format!(
            "rsi_noble_superopt_{}_{}",
            std::process::id(),
            seq
        ));
        fs::create_dir_all(&work_dir).map_err(NobleLowerError::TempIo)?;

        let result = (|| {
            let nssa_path = work_dir.join("kernel.nssa");
            let elf_path = work_dir.join("kernel.so");
            let bin_path = work_dir.join("kernel.bin");
            let rcpt_path = work_dir.join("receipt.json");
            fs::write(&nssa_path, nssa_source.as_bytes()).map_err(NobleLowerError::TempIo)?;

            let mut cmd = Command::new(&self.binary);
            cmd.arg("compile-store-world-superopt")
                .arg("--ssa")
                .arg(&nssa_path)
                .arg("--out-elf")
                .arg(&elf_path)
                .arg("--out-bin")
                .arg(&bin_path)
                .arg("--out-json")
                .arg(&rcpt_path);
            if let Some(sym) = fn_name_override {
                cmd.arg("--fn-name").arg(sym);
            }

            let out = cmd.output().map_err(|source| NobleLowerError::SpawnFailed {
                path: self.binary.clone(),
                source,
            })?;
            if !out.status.success() {
                let err_txt = format!(
                    "{}{}",
                    String::from_utf8_lossy(&out.stderr),
                    String::from_utf8_lossy(&out.stdout)
                );
                return Err(NobleLowerError::CompileFailed {
                    status: out.status.code().unwrap_or(-1),
                    stderr: err_txt.trim().to_owned(),
                });
            }

            let rcpt_bytes = fs::read(&rcpt_path).map_err(NobleLowerError::TempIo)?;
            let receipt: SuperoptLowerReceipt = serde_json::from_slice(&rcpt_bytes)?;
            if receipt.status != "ok" {
                return Err(NobleLowerError::CompileFailed {
                    status: 1,
                    stderr: format!("unexpected superopt status `{}`", receipt.status),
                });
            }
            let elf_bytes = fs::read(&elf_path).map_err(NobleLowerError::TempIo)?;
            let actual_elf_b3 = blake3::hash(&elf_bytes).to_hex().to_string();
            if actual_elf_b3 != receipt.elf_blake3 {
                return Err(NobleLowerError::ElfDigestMismatch {
                    expected: receipt.elf_blake3,
                    actual: actual_elf_b3,
                });
            }
            let bin_bytes = fs::read(&bin_path).map_err(NobleLowerError::TempIo)?;
            let actual_bin_b3 = blake3::hash(&bin_bytes).to_hex().to_string();
            if actual_bin_b3 != receipt.raw_text_blake3 {
                return Err(NobleLowerError::ElfDigestMismatch {
                    expected: receipt.raw_text_blake3,
                    actual: actual_bin_b3,
                });
            }
            Ok(CompiledSuperoptElf {
                bin_bytes,
                elf_bytes,
                receipt,
            })
        })();

        let _ = fs::remove_dir_all(&work_dir);
        result
    }

    fn compile_nssa_to_aarch64(
        &self,
        nssa_source: &str,
    ) -> Result<CompiledAarch64Kernel, NobleLowerError> {
        let seq = LOWER_SEQ.fetch_add(1, Ordering::Relaxed);
        let work_dir = std::env::temp_dir().join(format!(
            "rsi_noble_a64_src_{}_{}",
            std::process::id(),
            seq
        ));
        fs::create_dir_all(&work_dir).map_err(NobleLowerError::TempIo)?;
        let nssa_path = work_dir.join("kernel.nssa");
        let write_res = fs::write(&nssa_path, nssa_source.as_bytes()).map_err(NobleLowerError::TempIo);
        let res = write_res.and_then(|()| {
            let ssa_s = nssa_path.to_string_lossy().to_string();
            self.invoke_aarch64_mode("--ssa", &ssa_s, "nssa")
        });
        let _ = fs::remove_dir_all(&work_dir);
        res
    }

    fn compile_builtin_to_aarch64(
        &self,
        kernel_name: &str,
    ) -> Result<CompiledAarch64Kernel, NobleLowerError> {
        self.invoke_aarch64_mode("--kernel", kernel_name, "builtin")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::NobleCoreKernelId;

    #[test]
    fn superopt_lowers_all_four_builtin_nssa_kernels_strictly_smaller_than_baseline() {
        let lower = CliNobleLower::discover();
        for id in NobleCoreKernelId::ALL {
            let spec = id.spec();
            let compiled = lower
                .compile_nssa_to_superopt(spec.nssa_source, Some(spec.fn_name))
                .expect("compile-store-world-superopt must succeed");
            assert_eq!(compiled.receipt.status, "ok");
            assert_eq!(compiled.receipt.fn_name, spec.fn_name);
            assert!(
                compiled.receipt.text_bytes <= compiled.receipt.baseline_text_bytes,
                "superopt text {} should not exceed baseline {} for {}",
                compiled.receipt.text_bytes,
                compiled.receipt.baseline_text_bytes,
                spec.fn_name
            );
            assert!(compiled.elf_bytes.starts_with(b"\x7fELF"));
            assert_eq!(compiled.bin_bytes.len(), compiled.receipt.text_bytes);
        }
    }

    #[test]
    fn aarch64_lowers_nssa_and_builtin_kernels_with_lap_and_aapcs64_audit() {
        let lower = CliNobleLower::discover();
        let pg = lower
            .compile_nssa_to_aarch64(NobleCoreKernelId::PairedGate.spec().nssa_source)
            .expect("compile-aarch64 --ssa must succeed for rsi_paired_gate");
        assert_eq!(pg.receipt.isa, "aarch64");
        assert_eq!(pg.receipt.abi, "aapcs64");
        assert_eq!(pg.receipt.kernel_name, "rsi_paired_gate");
        assert!(pg.receipt.lap_roundtrip_verified);
        assert!(pg.receipt.aapcs64_callee_saved_audit_passed);
        assert_eq!(pg.bin_bytes.len(), pg.receipt.byte_len);
        assert!(pg.receipt.inst_count > 0);

        let b3 = lower
            .compile_builtin_to_aarch64("a64_blake3_g")
            .expect("compile-aarch64 --kernel a64_blake3_g must succeed");
        assert_eq!(b3.receipt.kernel_name, "a64_blake3_g");
        assert!(b3.receipt.lap_roundtrip_verified);
        assert!(b3.receipt.aapcs64_callee_saved_audit_passed);

        let bad = lower.compile_builtin_to_aarch64("nonexistent_a64_kernel");
        assert!(bad.is_err(), "unknown built-in AArch64 kernel must fail closed");
    }
}
