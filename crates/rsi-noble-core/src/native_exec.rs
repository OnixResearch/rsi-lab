//! Isolated, BLAKE3-pinned native ELF64 loader & executor for compiled Noble kernels fetched
//! directly from the Noble Mantle CA store.
//!
//! Security boundary:
//! - Every ELF64 `.so` is retrieved from the Noble CA store by exact BLAKE3 digest and re-hashed
//!   immediately prior to writing a private `0o700` file for `dlopen(RTLD_NOW | RTLD_LOCAL)`.
//! - All `unsafe` FFI code in `rsi-noble-core` is strictly confined to this module.

use std::ffi::{CStr, CString};
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use thiserror::Error;

use crate::ca_store::{CaStoredKernelRecord, NobleCaStoreError, NobleCaStorePort};
use crate::kernel::NobleCoreKernelId;
use crate::proof::{
    verify_certified_kernel_from_ca_store, CertifiedCaKernelRecord, NobleProofError,
    NobleProofTools,
};

static EXEC_SEQ: AtomicU64 = AtomicU64::new(0);

/// Typed errors raised when loading or executing a compiled Noble ELF64 kernel.
#[derive(Debug, Error)]
pub enum NativeExecError {
    #[error("Noble CA store fetch failed: {0}")]
    CaStore(#[from] NobleCaStoreError),
    #[error("triple-kernel Option-B proof verification failed before dlopen: {0}")]
    ProofVerification(#[from] NobleProofError),
    #[error("native staging I/O failed: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid symbol or path containing interior NUL byte: {0}")]
    Nul(#[from] std::ffi::NulError),
    #[error("ELF64 digest mismatch before dlopen: expected={expected}, actual={actual}")]
    PreDlopenDigestMismatch { expected: String, actual: String },
    #[error("`dlopen` failed for `{path}`: {detail}")]
    DlopenFailed { path: PathBuf, detail: String },
    #[error("`dlsym` failed for symbol `{symbol}`: {detail}")]
    DlsymFailed { symbol: String, detail: String },
    #[error("kernel ABI mismatch: loaded `{loaded:?}` cannot be invoked as `{requested:?}`")]
    KernelKindMismatch {
        loaded: NobleCoreKernelId,
        requested: NobleCoreKernelId,
    },
}

/// Live `dlopen`-loaded native x86-64 Noble kernel verified against its Noble CA store BLAKE3 digest.
pub struct LoadedNativeKernel {
    record: CaStoredKernelRecord,
    handle: *mut libc::c_void,
    sym_ptr: *mut libc::c_void,
    staged_so_path: PathBuf,
}

impl Drop for LoadedNativeKernel {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: `self.handle` was returned by `libc::dlopen` in `load_from_ca_store`.
            unsafe {
                libc::dlclose(self.handle);
            }
            self.handle = std::ptr::null_mut();
        }
        let _ = fs::remove_file(&self.staged_so_path);
    }
}

fn last_dlerror() -> String {
    // SAFETY: `libc::dlerror` returns either NULL or a valid NUL-terminated C string.
    let ptr = unsafe { libc::dlerror() };
    if ptr.is_null() {
        return "unknown dlerror".to_owned();
    }
    // SAFETY: `ptr` is non-null and NUL-terminated per POSIX `dlerror`.
    unsafe { CStr::from_ptr(ptr) }.to_string_lossy().into_owned()
}

impl LoadedNativeKernel {
    /// Fail-closed proof-gated loader: re-verifies the kernel's triple-kernel Lean 4.35
    /// `ReleaseReceipt`, SP 800-208 LMS `SpecProfileManifest`, and StoreWorld `.bin` digest
    /// from the Noble Mantle CA Store via `noble-witness-check verify-receipt` strictly BEFORE
    /// `dlopen`ing the certified StoreWorld ELF64 `.so`.
    pub fn load_certified_from_ca_store(
        ca_store: &dyn NobleCaStorePort,
        tools: &NobleProofTools,
        certified: &CertifiedCaKernelRecord,
    ) -> Result<Self, NativeExecError> {
        verify_certified_kernel_from_ca_store(ca_store, tools, certified)?;
        Self::load_from_ca_store(ca_store, &certified.as_executable_record())
    }

    /// Fetch a compiled Noble ELF64 `.so` from the Noble CA store by exact BLAKE3 digest,
    /// re-verify its digest fail-closed, `dlopen` it, and bind its exported SysV symbol.
    pub fn load_from_ca_store(
        ca_store: &dyn NobleCaStorePort,
        record: &CaStoredKernelRecord,
    ) -> Result<Self, NativeExecError> {
        let elf_bytes = ca_store.get_blob_verified(&record.elf_blob_blake3)?;
        let actual_digest = blake3::hash(&elf_bytes).to_hex().to_string();
        if actual_digest != record.elf_blob_blake3 {
            return Err(NativeExecError::PreDlopenDigestMismatch {
                expected: record.elf_blob_blake3.clone(),
                actual: actual_digest,
            });
        }

        let seq = EXEC_SEQ.fetch_add(1, Ordering::Relaxed);
        let staged_so_path = std::env::temp_dir().join(format!(
            "rsi_noble_exec_{}_{}_{}.so",
            record.fn_name,
            std::process::id(),
            seq
        ));
        fs::write(&staged_so_path, &elf_bytes)?;
        fs::set_permissions(&staged_so_path, fs::Permissions::from_mode(0o700))?;

        // Re-verify the exact file bytes on disk before calling dlopen (anti-TOCTOU).
        let on_disk = fs::read(&staged_so_path)?;
        let on_disk_digest = blake3::hash(&on_disk).to_hex().to_string();
        if on_disk_digest != record.elf_blob_blake3 {
            let _ = fs::remove_file(&staged_so_path);
            return Err(NativeExecError::PreDlopenDigestMismatch {
                expected: record.elf_blob_blake3.clone(),
                actual: on_disk_digest,
            });
        }

        let c_path = CString::new(staged_so_path.to_string_lossy().as_bytes())?;
        let c_sym = CString::new(record.fn_name.as_bytes())?;

        // SAFETY: `c_path` is a valid NUL-terminated path to a BLAKE3-verified ELF64 shared object.
        let handle = unsafe { libc::dlopen(c_path.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if handle.is_null() {
            let detail = last_dlerror();
            let _ = fs::remove_file(&staged_so_path);
            return Err(NativeExecError::DlopenFailed {
                path: staged_so_path,
                detail,
            });
        }

        // SAFETY: `handle` is non-null from `dlopen` and `c_sym` is valid NUL-terminated.
        let sym_ptr = unsafe { libc::dlsym(handle, c_sym.as_ptr()) };
        if sym_ptr.is_null() {
            let detail = last_dlerror();
            // SAFETY: closing the valid `handle` before returning error.
            unsafe {
                libc::dlclose(handle);
            }
            let _ = fs::remove_file(&staged_so_path);
            return Err(NativeExecError::DlsymFailed {
                symbol: record.fn_name.clone(),
                detail,
            });
        }

        Ok(Self {
            record: record.clone(),
            handle,
            sym_ptr,
            staged_so_path,
        })
    }

    #[must_use]
    pub fn record(&self) -> &CaStoredKernelRecord {
        &self.record
    }

    /// Execute native compiled `rsi_skill_router_dot` directly on the CPU.
    pub fn call_skill_router_dot(
        &self,
        query: &[u8; 16],
        centroids: &[u8; 64],
        n_clusters: u64,
        threshold: u64,
    ) -> Result<i64, NativeExecError> {
        if self.record.kernel_id != NobleCoreKernelId::SkillRouterDot {
            return Err(NativeExecError::KernelKindMismatch {
                loaded: self.record.kernel_id,
                requested: NobleCoreKernelId::SkillRouterDot,
            });
        }
        // SAFETY: `rsi_skill_router_dot` enforces `@pre readable_const 0 16`, `@pre readable_const 1 64`,
        // `n_clusters in [1, 4]`, and exports exact SysV C ABI `(const u8*, const u8*, u64, u64) -> i64`.
        let func: unsafe extern "C" fn(*const u8, *const u8, u64, u64) -> i64 =
            unsafe { std::mem::transmute(self.sym_ptr) };
        Ok(unsafe { func(query.as_ptr(), centroids.as_ptr(), n_clusters, threshold) })
    }

    /// Execute native compiled constant-time `rsi_paired_gate` directly on the CPU.
    pub fn call_paired_gate(
        &self,
        out: &mut [u8; 32],
        pairs: &[u8; 64],
        n: u64,
        ceiling_pct: u64,
    ) -> Result<i64, NativeExecError> {
        if self.record.kernel_id != NobleCoreKernelId::PairedGate {
            return Err(NativeExecError::KernelKindMismatch {
                loaded: self.record.kernel_id,
                requested: NobleCoreKernelId::PairedGate,
            });
        }
        // SAFETY: `rsi_paired_gate` enforces `@pre writable_const 0 32`, `@pre readable_const 1 64`,
        // `n in [1, 64]`, and exports exact SysV C ABI `(*mut u8, *const u8, u64, u64) -> i64`.
        let func: unsafe extern "C" fn(*mut u8, *const u8, u64, u64) -> i64 =
            unsafe { std::mem::transmute(self.sym_ptr) };
        Ok(unsafe { func(out.as_mut_ptr(), pairs.as_ptr(), n, ceiling_pct) })
    }

    /// Execute native compiled `rsi_q16_gemv_relu` directly on the CPU.
    pub fn call_q16_gemv_relu(
        &self,
        out: &mut [u8; 32],
        io: &[u8; 64],
        rows: u64,
        scale_q16: u64,
    ) -> Result<i64, NativeExecError> {
        if self.record.kernel_id != NobleCoreKernelId::Q16GemvRelu {
            return Err(NativeExecError::KernelKindMismatch {
                loaded: self.record.kernel_id,
                requested: NobleCoreKernelId::Q16GemvRelu,
            });
        }
        // SAFETY: `rsi_q16_gemv_relu` enforces `@pre writable_const 0 32`, `@pre readable_const 1 64`,
        // `rows in [1, 4]`, and exports exact SysV C ABI `(*mut u8, *const u8, u64, u64) -> i64`.
        let func: unsafe extern "C" fn(*mut u8, *const u8, u64, u64) -> i64 =
            unsafe { std::mem::transmute(self.sym_ptr) };
        Ok(unsafe { func(out.as_mut_ptr(), io.as_ptr(), rows, scale_q16) })
    }

    /// Execute native compiled `rsi_evidence_tlv_crc` directly on the CPU.
    pub fn call_evidence_tlv_crc(
        &self,
        io: &[u8; 128],
        len: u64,
        mul: u64,
    ) -> Result<i64, NativeExecError> {
        if self.record.kernel_id != NobleCoreKernelId::EvidenceTlvCrc {
            return Err(NativeExecError::KernelKindMismatch {
                loaded: self.record.kernel_id,
                requested: NobleCoreKernelId::EvidenceTlvCrc,
            });
        }
        // SAFETY: `rsi_evidence_tlv_crc` enforces `@pre readable_const 0 128`, `len in [0, 128]`,
        // and exports exact SysV C ABI `(*const u8, u64, u64) -> i64`.
        let func: unsafe extern "C" fn(*const u8, u64, u64) -> i64 =
            unsafe { std::mem::transmute(self.sym_ptr) };
        Ok(unsafe { func(io.as_ptr(), len, mul) })
    }
}
