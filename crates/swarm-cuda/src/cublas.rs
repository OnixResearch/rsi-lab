//! Safe zero-dependency NVIDIA cuBLAS Driver FFI wrapper.
//!
//! Loads `libcublas.so` dynamically via `libc::dlopen`/`dlsym`/`dlclose`.
//! Returns `CudaError::Unavailable` gracefully when running on CPU-only machines.
//! Provides `CublasHandle::sgemm_row_major` for row-major SGEMM using the
//! column-major transpose identity `C^T = B^T * A^T`.

use std::ffi::CString;
use std::os::raw::{c_int, c_void};
use std::sync::{Arc, Mutex, OnceLock};

use crate::driver::{CudaBuf, CudaContext, CudaError};

// cuBLAS status codes
pub const CUBLAS_STATUS_SUCCESS: i32 = 0;
pub const CUBLAS_STATUS_NOT_INITIALIZED: i32 = 1;
pub const CUBLAS_STATUS_ALLOC_FAILED: i32 = 3;
pub const CUBLAS_STATUS_INVALID_VALUE: i32 = 7;
pub const CUBLAS_STATUS_ARCH_MISMATCH: i32 = 8;
pub const CUBLAS_STATUS_MAPPING_ERROR: i32 = 11;
pub const CUBLAS_STATUS_EXECUTION_FAILED: i32 = 13;
pub const CUBLAS_STATUS_INTERNAL_ERROR: i32 = 14;
pub const CUBLAS_STATUS_NOT_SUPPORTED: i32 = 15;
pub const CUBLAS_STATUS_LICENSE_ERROR: i32 = 16;

// cuBLAS operation codes
pub const CUBLAS_OP_N: c_int = 0;
pub const CUBLAS_OP_T: c_int = 1;
pub const CUBLAS_OP_C: c_int = 2;

// CUDA data types (`library_types.h`)
pub const CUDA_R_32F: c_int = 0;
pub const CUDA_R_16F: c_int = 2;
pub const CUDA_R_16BF: c_int = 14;

// cuBLAS compute types (`cublas_api.h`)
pub const CUBLAS_COMPUTE_32F: c_int = 68;
pub const CUBLAS_COMPUTE_32F_FAST_16BF: c_int = 75;
pub const CUBLAS_COMPUTE_32F_FAST_TF32: c_int = 77;
pub const CUBLAS_GEMM_DEFAULT: c_int = -1;

type CublasCreateFn = unsafe extern "C" fn(*mut *mut c_void) -> c_int;
type CublasDestroyFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type CublasSgemmFn = unsafe extern "C" fn(
    *mut c_void, // handle
    c_int,       // transa
    c_int,       // transb
    c_int,       // m
    c_int,       // n
    c_int,       // k
    *const f32,  // alpha
    *const f32,  // A
    c_int,       // lda
    *const f32,  // B
    c_int,       // ldb
    *const f32,  // beta
    *mut f32,    // C
    c_int,       // ldc
) -> c_int;

type CublasSgemmStridedBatchedFn = unsafe extern "C" fn(
    *mut c_void, // handle
    c_int,       // transa
    c_int,       // transb
    c_int,       // m
    c_int,       // n
    c_int,       // k
    *const f32,  // alpha
    *const f32,  // A
    c_int,       // lda
    i64,         // strideA
    *const f32,  // B
    c_int,       // ldb
    i64,         // strideB
    *const f32,  // beta
    *mut f32,    // C
    c_int,       // ldc
    i64,         // strideC
    c_int,       // batchCount
) -> c_int;

type CublasGemmExFn = unsafe extern "C" fn(
    *mut c_void,   // handle
    c_int,         // transa
    c_int,         // transb
    c_int,         // m
    c_int,         // n
    c_int,         // k
    *const f32,    // alpha
    *const c_void, // A
    c_int,         // Atype
    c_int,         // lda
    *const c_void, // B
    c_int,         // Btype
    c_int,         // ldb
    *const f32,    // beta
    *mut c_void,   // C
    c_int,         // Ctype
    c_int,         // ldc
    c_int,         // computeType
    c_int,         // algo
) -> c_int;

/// Dynamically loaded `libcublas.so` symbols.
pub struct CublasLib {
    handle: *mut c_void,
    cublas_create: CublasCreateFn,
    cublas_destroy: CublasDestroyFn,
    cublas_sgemm: CublasSgemmFn,
    cublas_sgemm_strided_batched: CublasSgemmStridedBatchedFn,
    cublas_gemm_ex: Option<CublasGemmExFn>,
}

unsafe impl Send for CublasLib {}
unsafe impl Sync for CublasLib {}

static CUBLAS_LIB: OnceLock<Result<Arc<CublasLib>, String>> = OnceLock::new();

impl CublasLib {
    /// Attempts to dynamically load `libcublas.so` from standard locations or `CUBLAS_LIB_PATH`.
    pub fn load() -> Result<Self, CudaError> {
        let mut candidates = Vec::new();
        if let Ok(env_path) = std::env::var("CUBLAS_LIB_PATH") {
            candidates.push(env_path);
        }
        candidates.extend([
            "libcublas.so".to_string(),
            "libcublas.so.13".to_string(),
            "libcublas.so.12".to_string(),
            "libcublas.so.11".to_string(),
            "/run/opengl-driver/lib/libcublas.so".to_string(),
            "/run/opengl-driver/lib/libcublas.so.13".to_string(),
            "/usr/lib/aarch64-linux-gnu/libcublas.so".to_string(),
            "/usr/lib/aarch64-linux-gnu/libcublas.so.13".to_string(),
            "/usr/lib/aarch64-linux-gnu/libcublas.so.12".to_string(),
            "/usr/lib/x86_64-linux-gnu/libcublas.so".to_string(),
            "/usr/lib/x86_64-linux-gnu/libcublas.so.13".to_string(),
            "/usr/lib/x86_64-linux-gnu/libcublas.so.12".to_string(),
            "/usr/lib/x86_64-linux-gnu/libcublas.so.11".to_string(),
            "/usr/lib64/libcublas.so".to_string(),
            "/usr/local/cuda/lib64/libcublas.so".to_string(),
            "/usr/local/cuda/lib64/libcublas.so.13".to_string(),
            "/usr/local/cuda/lib64/libcublas.so.12".to_string(),
            "/usr/local/cuda/lib64/libcublas.so.11".to_string(),
            "/usr/local/cuda/lib64/stubs/libcublas.so".to_string(),
        ]);

        let mut handle = std::ptr::null_mut();
        let mut last_err = String::new();

        for name in &candidates {
            if let Ok(c_name) = CString::new(name.as_str()) {
                handle = unsafe { libc::dlopen(c_name.as_ptr(), libc::RTLD_NOW) };
                if !handle.is_null() {
                    break;
                } else {
                    let err_ptr = unsafe { libc::dlerror() };
                    if !err_ptr.is_null() {
                        let err_str = unsafe { std::ffi::CStr::from_ptr(err_ptr) };
                        last_err = err_str.to_string_lossy().to_string();
                    }
                }
            }
        }

        if handle.is_null() {
            return Err(CudaError::Unavailable(format!(
                "libcublas.so not found or could not be loaded: {last_err}"
            )));
        }

        unsafe fn load_sym<T>(handle: *mut c_void, name: &str) -> Result<T, CudaError> {
            let c_name = CString::new(name)
                .map_err(|_| CudaError::Unavailable(format!("invalid symbol name: {name}")))?;
            let sym = unsafe { libc::dlsym(handle, c_name.as_ptr()) };
            if sym.is_null() {
                Err(CudaError::Unavailable(format!(
                    "symbol '{name}' not found in libcublas.so"
                )))
            } else {
                Ok(unsafe { std::mem::transmute_copy(&sym) })
            }
        }

        let cublas_create = unsafe {
            load_sym::<CublasCreateFn>(handle, "cublasCreate_v2")
                .or_else(|_| load_sym::<CublasCreateFn>(handle, "cublasCreate"))?
        };
        let cublas_destroy = unsafe {
            load_sym::<CublasDestroyFn>(handle, "cublasDestroy_v2")
                .or_else(|_| load_sym::<CublasDestroyFn>(handle, "cublasDestroy"))?
        };
        let cublas_sgemm = unsafe {
            load_sym::<CublasSgemmFn>(handle, "cublasSgemm_v2")
                .or_else(|_| load_sym::<CublasSgemmFn>(handle, "cublasSgemm"))?
        };
        let cublas_sgemm_strided_batched = unsafe {
            load_sym::<CublasSgemmStridedBatchedFn>(handle, "cublasSgemmStridedBatched")?
        };
        let cublas_gemm_ex = unsafe { load_sym::<CublasGemmExFn>(handle, "cublasGemmEx").ok() };

        Ok(Self {
            handle,
            cublas_create,
            cublas_destroy,
            cublas_sgemm,
            cublas_sgemm_strided_batched,
            cublas_gemm_ex,
        })
    }

    /// Gets or initializes the shared `CublasLib` singleton.
    pub fn get_or_init() -> Result<Arc<Self>, CudaError> {
        let res = CUBLAS_LIB.get_or_init(|| Self::load().map(Arc::new).map_err(|e| format!("{e}")));
        match res {
            Ok(lib) => Ok(Arc::clone(lib)),
            Err(msg) => Err(CudaError::Unavailable(msg.clone())),
        }
    }
}

impl Drop for CublasLib {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                libc::dlclose(self.handle);
            }
        }
    }
}

/// Helper function to check whether cuBLAS is available dynamically.
pub fn is_cublas_available() -> bool {
    CublasLib::get_or_init().is_ok()
}

/// Safe RAII handle for an active cuBLAS context.
pub struct CublasHandle {
    lib: Arc<CublasLib>,
    ctx: Arc<CudaContext>,
    raw: *mut c_void,
    // cuBLAS handles are not thread-safe for concurrent stream mutation
    _lock: Mutex<()>,
}

unsafe impl Send for CublasHandle {}
unsafe impl Sync for CublasHandle {}

impl CublasHandle {
    /// Creates a new cuBLAS handle associated with the given CUDA context.
    pub fn new(ctx: &Arc<CudaContext>) -> Result<Self, CudaError> {
        let lib = CublasLib::get_or_init()?;
        ctx.set_current()?;

        let mut raw = std::ptr::null_mut();
        let status = unsafe { (lib.cublas_create)(&mut raw) };
        if status != CUBLAS_STATUS_SUCCESS {
            return Err(CudaError::Driver(
                status,
                format!("cublasCreate_v2 failed with status code {status}"),
            ));
        }

        Ok(Self {
            lib,
            ctx: Arc::clone(ctx),
            raw,
            _lock: Mutex::new(()),
        })
    }

    /// Computes row-major matrix multiplication:
    /// `C = alpha * (A * B) + beta * C`
    ///
    /// Shapes:
    /// - `A`: `[m, k]` row-major
    /// - `B`: `[k, n]` row-major
    /// - `C`: `[m, n]` row-major
    ///
    /// Implemented using the column-major identity:
    /// `C^T = B^T * A^T`
    /// where `C^T` is `[n, m]`, `B^T` is `[n, k]`, and `A^T` is `[k, m]`.
    #[allow(clippy::too_many_arguments)]
    pub fn sgemm_row_major(
        &self,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &CudaBuf<f32>,
        b: &CudaBuf<f32>,
        beta: f32,
        c: &mut CudaBuf<f32>,
    ) -> Result<(), CudaError> {
        let _guard = self._lock.lock().unwrap();
        self.ctx.ensure_current()?;

        if a.len() < m * k {
            return Err(CudaError::BufferMismatch {
                expected: m * k,
                actual: a.len(),
            });
        }
        if b.len() < k * n {
            return Err(CudaError::BufferMismatch {
                expected: k * n,
                actual: b.len(),
            });
        }
        if c.len() < m * n {
            return Err(CudaError::BufferMismatch {
                expected: m * n,
                actual: c.len(),
            });
        }

        // Standard BLAS column-major call:
        // C_col(n, m) = B_col(n, k) * A_col(k, m)
        let status = unsafe {
            (self.lib.cublas_sgemm)(
                self.raw,
                CUBLAS_OP_N,
                CUBLAS_OP_N,
                n as c_int,
                m as c_int,
                k as c_int,
                &alpha,
                b.as_dptr() as *const f32,
                n as c_int,
                a.as_dptr() as *const f32,
                k as c_int,
                &beta,
                c.as_dptr() as *mut f32,
                n as c_int,
            )
        };

        if status != CUBLAS_STATUS_SUCCESS {
            return Err(CudaError::Driver(
                status,
                format!("cublasSgemm_v2 row-major failed with status code {status}"),
            ));
        }

        Ok(())
    }

    /// Computes row-major matrix multiplication with B transposed:
    /// `C = alpha * (A * B^T) + beta * C`
    ///
    /// Shapes:
    /// - `A`: `[m, k]` row-major
    /// - `B`: `[n, k]` row-major (standard PyTorch `Linear.weight` layout `[out_features, in_features]`)
    /// - `C`: `[m, n]` row-major
    ///
    /// Implemented via column-major identity: `C_col(n, m) = (B_col(k, n))^T * A_col(k, m)`.
    #[allow(clippy::too_many_arguments)]
    pub fn sgemm_nt_row_major(
        &self,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &CudaBuf<f32>,
        b: &CudaBuf<f32>,
        beta: f32,
        c: &mut CudaBuf<f32>,
    ) -> Result<(), CudaError> {
        let _guard = self._lock.lock().unwrap();
        self.ctx.ensure_current()?;

        if a.len() < m * k {
            return Err(CudaError::BufferMismatch {
                expected: m * k,
                actual: a.len(),
            });
        }
        if b.len() < n * k {
            return Err(CudaError::BufferMismatch {
                expected: n * k,
                actual: b.len(),
            });
        }
        if c.len() < m * n {
            return Err(CudaError::BufferMismatch {
                expected: m * n,
                actual: c.len(),
            });
        }

        let status = unsafe {
            (self.lib.cublas_sgemm)(
                self.raw,
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                n as c_int,
                m as c_int,
                k as c_int,
                &alpha,
                b.as_dptr() as *const f32,
                k as c_int,
                a.as_dptr() as *const f32,
                k as c_int,
                &beta,
                c.as_dptr() as *mut f32,
                n as c_int,
            )
        };

        if status != CUBLAS_STATUS_SUCCESS {
            return Err(CudaError::Driver(
                status,
                format!("cublasSgemm_v2 row-major NT failed with status code {status}"),
            ));
        }

        Ok(())
    }

    /// Computes strided batched row-major matrix multiplication:
    /// `C[b] = alpha * (A[b] * B[b]) + beta * C[b]` for `b in 0..batch`.
    #[allow(clippy::too_many_arguments)]
    pub fn sgemm_strided_batched_row_major(
        &self,
        batch: usize,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &CudaBuf<f32>,
        stride_a: usize,
        b: &CudaBuf<f32>,
        stride_b: usize,
        beta: f32,
        c: &mut CudaBuf<f32>,
        stride_c: usize,
    ) -> Result<(), CudaError> {
        let _guard = self._lock.lock().unwrap();
        self.ctx.ensure_current()?;

        let req_a = (batch - 1) * stride_a + m * k;
        let req_b = (batch - 1) * stride_b + k * n;
        let req_c = (batch - 1) * stride_c + m * n;

        if a.len() < req_a || b.len() < req_b || c.len() < req_c {
            return Err(CudaError::BufferMismatch {
                expected: req_c,
                actual: c.len(),
            });
        }

        let status = unsafe {
            (self.lib.cublas_sgemm_strided_batched)(
                self.raw,
                CUBLAS_OP_N,
                CUBLAS_OP_N,
                n as c_int,
                m as c_int,
                k as c_int,
                &alpha,
                b.as_dptr() as *const f32,
                n as c_int,
                stride_b as i64,
                a.as_dptr() as *const f32,
                k as c_int,
                stride_a as i64,
                &beta,
                c.as_dptr() as *mut f32,
                n as c_int,
                stride_c as i64,
                batch as c_int,
            )
        };

        if status != CUBLAS_STATUS_SUCCESS {
            return Err(CudaError::Driver(
                status,
                format!("cublasSgemmStridedBatched failed with status code {status}"),
            ));
        }

        Ok(())
    }

    pub fn supports_gemm_ex(&self) -> bool {
        self.lib.cublas_gemm_ex.is_some()
    }

    /// Computes row-major BF16 x BF16 -> F32 matrix multiplication with B transposed:
    /// `C[m, n] = alpha * (A_bf16[m, k] * B_bf16[n, k]^T) + beta * C[m, n]`
    /// using `cublasGemmEx` (`CUDA_R_16BF`, `CUBLAS_COMPUTE_32F` exact FP32 accumulation).
    #[allow(clippy::too_many_arguments)]
    pub fn bf16_gemm_nt_row_major(
        &self,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &CudaBuf<u16>,
        b: &CudaBuf<u16>,
        beta: f32,
        c: &mut CudaBuf<f32>,
    ) -> Result<(), CudaError> {
        let Some(gemm_ex) = self.lib.cublas_gemm_ex else {
            return Err(CudaError::Unavailable(
                "cublasGemmEx symbol not available".to_string(),
            ));
        };
        let _guard = self._lock.lock().unwrap();
        self.ctx.ensure_current()?;

        if a.len() < m * k {
            return Err(CudaError::BufferMismatch {
                expected: m * k,
                actual: a.len(),
            });
        }
        if b.len() < n * k {
            return Err(CudaError::BufferMismatch {
                expected: n * k,
                actual: b.len(),
            });
        }
        if c.len() < m * n {
            return Err(CudaError::BufferMismatch {
                expected: m * n,
                actual: c.len(),
            });
        }

        let status = unsafe {
            gemm_ex(
                self.raw,
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                n as c_int,
                m as c_int,
                k as c_int,
                &alpha,
                b.as_dptr() as *const c_void,
                CUDA_R_16BF,
                k as c_int,
                a.as_dptr() as *const c_void,
                CUDA_R_16BF,
                k as c_int,
                &beta,
                c.as_dptr() as *mut c_void,
                CUDA_R_32F,
                n as c_int,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT,
            )
        };

        if status != CUBLAS_STATUS_SUCCESS {
            return Err(CudaError::Driver(
                status,
                format!("cublasGemmEx BF16 row-major NT failed with status code {status}"),
            ));
        }

        Ok(())
    }
}

impl Drop for CublasHandle {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            let _ = self.ctx.set_current();
            unsafe {
                (self.lib.cublas_destroy)(self.raw);
            }
            self.raw = std::ptr::null_mut();
        }
    }
}

/// Pure-Rust exact CPU reference row-major SGEMM:
/// `C = alpha * (A * B) + beta * C`
///
/// Shapes:
/// - `a`: `[m, k]` row-major
/// - `b`: `[k, n]` row-major
/// - `c`: `[m, n]` row-major
#[allow(clippy::too_many_arguments)]
pub fn sgemm_row_major_cpu(
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &[f32],
    b: &[f32],
    beta: f32,
    c: &mut [f32],
) {
    assert!(
        a.len() >= m * k,
        "a length {} smaller than m * k {}",
        a.len(),
        m * k
    );
    assert!(
        b.len() >= k * n,
        "b length {} smaller than k * n {}",
        b.len(),
        k * n
    );
    assert!(
        c.len() >= m * n,
        "c length {} smaller than m * n {}",
        c.len(),
        m * n
    );

    for i in 0..m {
        let a_row = &a[i * k..(i + 1) * k];
        let c_row = &mut c[i * n..(i + 1) * n];

        for j in 0..n {
            let mut dot = 0.0f32;
            for p in 0..k {
                dot += a_row[p] * b[p * n + j];
            }
            if beta == 0.0f32 {
                c_row[j] = alpha * dot;
            } else {
                c_row[j] = alpha * dot + beta * c_row[j];
            }
        }
    }
}
