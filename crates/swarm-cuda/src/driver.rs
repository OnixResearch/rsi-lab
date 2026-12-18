//! Safe zero-dependency CUDA Driver API FFI wrapper with runtime PTX compilation.
//!
//! Loads `libcuda.so.1` dynamically via `dlopen`/`dlsym`/`dlclose`.
//! Returns `CudaError::Unavailable` gracefully when running on CPU-only machines.

use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::fmt;
use std::fs;
use std::os::raw::{c_char, c_int, c_uint, c_void};
use std::path::PathBuf;
use std::process::Command;
use std::sync::Arc;

pub const KERNELS_SOURCE: &str = include_str!("../kernels/swarm_kernels.cu");

// CUDA Driver API Constants
pub const CUDA_SUCCESS: i32 = 0;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;

#[derive(Debug)]
pub enum CudaError {
    Unavailable(String),
    Driver(i32, String),
    NvccFailed(String),
    KernelNotFound(String),
    BufferMismatch { expected: usize, actual: usize },
    Io(std::io::Error),
}

impl fmt::Display for CudaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unavailable(msg) => write!(f, "CUDA unavailable: {msg}"),
            Self::Driver(code, msg) => write!(f, "CUDA driver call failed (code {code}): {msg}"),
            Self::NvccFailed(msg) => write!(f, "NVCC compilation failed: {msg}"),
            Self::KernelNotFound(name) => write!(f, "CUDA kernel '{name}' not found in module"),
            Self::BufferMismatch { expected, actual } => {
                write!(
                    f,
                    "buffer length mismatch: expected {expected}, got {actual}"
                )
            }
            Self::Io(err) => write!(f, "IO error: {err}"),
        }
    }
}

impl std::error::Error for CudaError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<std::io::Error> for CudaError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

type CuInitFn = unsafe extern "C" fn(c_uint) -> i32;
type CuDeviceGetCountFn = unsafe extern "C" fn(*mut c_int) -> i32;
type CuDeviceGetFn = unsafe extern "C" fn(*mut i32, c_int) -> i32;
type CuDeviceGetNameFn = unsafe extern "C" fn(*mut c_char, c_int, i32) -> i32;
type CuDeviceGetAttributeFn = unsafe extern "C" fn(*mut c_int, c_int, i32) -> i32;
type CuCtxCreateFn = unsafe extern "C" fn(*mut *mut c_void, c_uint, i32) -> i32;
type CuCtxDestroyFn = unsafe extern "C" fn(*mut c_void) -> i32;
type CuCtxSetCurrentFn = unsafe extern "C" fn(*mut c_void) -> i32;
type CuCtxGetCurrentFn = unsafe extern "C" fn(*mut *mut c_void) -> i32;
type CuCtxSynchronizeFn = unsafe extern "C" fn() -> i32;
type CuMemAllocFn = unsafe extern "C" fn(*mut u64, usize) -> i32;
type CuMemFreeFn = unsafe extern "C" fn(u64) -> i32;
type CuMemcpyHtoDFn = unsafe extern "C" fn(u64, *const c_void, usize) -> i32;
type CuMemcpyDtoHFn = unsafe extern "C" fn(*mut c_void, u64, usize) -> i32;
type CuMemcpyDtoDAsyncFn = unsafe extern "C" fn(u64, u64, usize, *mut c_void) -> i32;
type CuModuleLoadDataFn = unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> i32;
type CuModuleUnloadFn = unsafe extern "C" fn(*mut c_void) -> i32;
type CuModuleGetFunctionFn =
    unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const c_char) -> i32;
type CuLaunchKernelFn = unsafe extern "C" fn(
    *mut c_void,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    *mut c_void,
    *mut *mut c_void,
    *mut *mut c_void,
) -> i32;
type CuGetErrorStringFn = unsafe extern "C" fn(i32, *mut *const c_char) -> i32;

/// Dynamically loaded `libcuda.so.1` functions.
pub struct CudaLib {
    handle: *mut c_void,
    cu_init: CuInitFn,
    cu_device_get_count: CuDeviceGetCountFn,
    cu_device_get: CuDeviceGetFn,
    cu_device_get_name: CuDeviceGetNameFn,
    cu_device_get_attribute: CuDeviceGetAttributeFn,
    cu_ctx_create: CuCtxCreateFn,
    cu_ctx_destroy: CuCtxDestroyFn,
    cu_ctx_set_current: CuCtxSetCurrentFn,
    cu_ctx_get_current: CuCtxGetCurrentFn,
    cu_ctx_synchronize: CuCtxSynchronizeFn,
    cu_mem_alloc: CuMemAllocFn,
    cu_mem_free: CuMemFreeFn,
    cu_memcpy_htod: CuMemcpyHtoDFn,
    cu_memcpy_dtoh: CuMemcpyDtoHFn,
    cu_memcpy_dtod_async: CuMemcpyDtoDAsyncFn,
    cu_module_load_data: CuModuleLoadDataFn,
    cu_module_unload: CuModuleUnloadFn,
    cu_module_get_function: CuModuleGetFunctionFn,
    cu_launch_kernel: CuLaunchKernelFn,
    cu_get_error_string: CuGetErrorStringFn,
}

unsafe impl Send for CudaLib {}
unsafe impl Sync for CudaLib {}

impl CudaLib {
    pub fn load() -> Result<Self, CudaError> {
        let candidates = [
            "libcuda.so.1",
            "libcuda.so",
            "/run/opengl-driver/lib/libcuda.so.1",
            "/usr/lib/aarch64-linux-gnu/libcuda.so.1",
            "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
            "/usr/lib64/libcuda.so.1",
            "/usr/local/cuda/lib64/stubs/libcuda.so",
        ];

        let mut handle = std::ptr::null_mut();
        for &name in &candidates {
            let c_name = CString::new(name)
                .map_err(|_| CudaError::Unavailable(format!("invalid candidate path: {name}")))?;
            handle = unsafe { libc::dlopen(c_name.as_ptr(), libc::RTLD_NOW) };
            if !handle.is_null() {
                break;
            }
        }

        if handle.is_null() {
            return Err(CudaError::Unavailable(
                "libcuda.so.1 could not be loaded via dlopen".to_string(),
            ));
        }

        unsafe fn sym<T>(handle: *mut c_void, name: &str) -> Result<T, CudaError> {
            let c_name = CString::new(name)
                .map_err(|_| CudaError::Unavailable(format!("invalid symbol name: {name}")))?;
            let ptr = unsafe { libc::dlsym(handle, c_name.as_ptr()) };
            if ptr.is_null() {
                return Err(CudaError::Unavailable(format!(
                    "symbol '{name}' not found in libcuda.so"
                )));
            }
            Ok(unsafe { std::mem::transmute_copy(&ptr) })
        }

        unsafe fn sym_v2_or_v1<T>(
            handle: *mut c_void,
            name_v2: &str,
            name_v1: &str,
        ) -> Result<T, CudaError> {
            unsafe { sym(handle, name_v2).or_else(|_| sym(handle, name_v1)) }
        }

        let lib = unsafe {
            Self {
                handle,
                cu_init: sym(handle, "cuInit")?,
                cu_device_get_count: sym(handle, "cuDeviceGetCount")?,
                cu_device_get: sym(handle, "cuDeviceGet")?,
                cu_device_get_name: sym(handle, "cuDeviceGetName")?,
                cu_device_get_attribute: sym(handle, "cuDeviceGetAttribute")?,
                cu_ctx_create: sym_v2_or_v1(handle, "cuCtxCreate_v2", "cuCtxCreate")?,
                cu_ctx_destroy: sym_v2_or_v1(handle, "cuCtxDestroy_v2", "cuCtxDestroy")?,
                cu_ctx_set_current: sym(handle, "cuCtxSetCurrent")?,
                cu_ctx_get_current: sym(handle, "cuCtxGetCurrent")?,
                cu_ctx_synchronize: sym(handle, "cuCtxSynchronize")?,
                cu_mem_alloc: sym_v2_or_v1(handle, "cuMemAlloc_v2", "cuMemAlloc")?,
                cu_mem_free: sym_v2_or_v1(handle, "cuMemFree_v2", "cuMemFree")?,
                cu_memcpy_htod: sym_v2_or_v1(handle, "cuMemcpyHtoD_v2", "cuMemcpyHtoD")?,
                cu_memcpy_dtoh: sym_v2_or_v1(handle, "cuMemcpyDtoH_v2", "cuMemcpyDtoH")?,
                cu_memcpy_dtod_async: sym_v2_or_v1(
                    handle,
                    "cuMemcpyDtoDAsync_v2",
                    "cuMemcpyDtoDAsync",
                )?,
                cu_module_load_data: sym(handle, "cuModuleLoadData")?,
                cu_module_unload: sym(handle, "cuModuleUnload")?,
                cu_module_get_function: sym(handle, "cuModuleGetFunction")?,
                cu_launch_kernel: sym(handle, "cuLaunchKernel")?,
                cu_get_error_string: sym(handle, "cuGetErrorString")?,
            }
        };

        let res = unsafe { (lib.cu_init)(0) };
        if res != CUDA_SUCCESS {
            return Err(CudaError::Unavailable(format!(
                "cuInit failed with status code {res}"
            )));
        }

        Ok(lib)
    }

    /// Sets the current CUDA context for the calling CPU thread.
    ///
    /// # Safety
    ///
    /// `ctx` must be a valid `CUcontext` pointer returned by `cuCtxCreate` or null.
    pub unsafe fn set_current(&self, ctx: *mut c_void) -> Result<(), CudaError> {
        self.check(unsafe { (self.cu_ctx_set_current)(ctx) })
    }

    pub fn error_string(&self, res: i32) -> String {
        let mut ptr: *const c_char = std::ptr::null();
        let ret = unsafe { (self.cu_get_error_string)(res, &mut ptr) };
        if ret == CUDA_SUCCESS && !ptr.is_null() {
            unsafe { CStr::from_ptr(ptr).to_string_lossy().into_owned() }
        } else {
            format!("unknown error {res}")
        }
    }

    pub fn check(&self, res: i32) -> Result<(), CudaError> {
        if res == CUDA_SUCCESS {
            Ok(())
        } else {
            Err(CudaError::Driver(res, self.error_string(res)))
        }
    }
}

impl Drop for CudaLib {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { libc::dlclose(self.handle) };
        }
    }
}

/// Represents an active CUDA Context and loaded module.
pub struct CudaContext {
    lib: Arc<CudaLib>,
    ctx: *mut c_void,
    module: *mut c_void,
    functions: HashMap<String, *mut c_void>,
    pub device_name: String,
    pub compute_capability: (i32, i32),
}

unsafe impl Send for CudaContext {}
unsafe impl Sync for CudaContext {}

impl CudaContext {
    /// Attempts to initialize CUDA, compile PTX with `nvcc`, and load kernels.
    /// Gracefully returns `CudaError::Unavailable` if no GPU / driver / nvcc exists.
    pub fn init() -> Result<Arc<Self>, CudaError> {
        let lib = Arc::new(CudaLib::load()?);

        let mut count: c_int = 0;
        lib.check(unsafe { (lib.cu_device_get_count)(&mut count) })?;
        if count <= 0 {
            return Err(CudaError::Unavailable(
                "no CUDA-capable devices detected".to_string(),
            ));
        }

        let mut dev: i32 = 0;
        lib.check(unsafe { (lib.cu_device_get)(&mut dev, 0) })?;

        let mut name_buf = [0 as c_char; 256];
        lib.check(unsafe { (lib.cu_device_get_name)(name_buf.as_mut_ptr(), 256, dev) })?;
        let device_name = unsafe {
            CStr::from_ptr(name_buf.as_ptr())
                .to_string_lossy()
                .to_string()
        };

        let mut major: c_int = 0;
        let mut minor: c_int = 0;
        lib.check(unsafe {
            (lib.cu_device_get_attribute)(
                &mut major,
                CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                dev,
            )
        })?;
        lib.check(unsafe {
            (lib.cu_device_get_attribute)(
                &mut minor,
                CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                dev,
            )
        })?;

        let mut ctx: *mut c_void = std::ptr::null_mut();
        lib.check(unsafe { (lib.cu_ctx_create)(&mut ctx, 0, dev) })?;

        // Compile or retrieve native cubin (SASS) for sm_{major}{minor}
        let module_bytes = match compile_cubin_kernels(major, minor) {
            Ok(bytes) => bytes,
            Err(e) => {
                unsafe { (lib.cu_ctx_destroy)(ctx) };
                return Err(e);
            }
        };

        let mut module: *mut c_void = std::ptr::null_mut();
        if let Err(e) = lib.check(unsafe {
            (lib.cu_module_load_data)(&mut module, module_bytes.as_ptr() as *const c_void)
        }) {
            unsafe { (lib.cu_ctx_destroy)(ctx) };
            return Err(e);
        }

        let kernel_names = [
            "rwkv7_wkv_step_f32",
            "gdn_state_step_f32",
            "qwen3_rmsnorm_f32",
            "qwen3_swiglu_f32",
            "qwen3_rope_f32",
            "projection_linear_gelu_f32",
            "projection_linear_f32",
            "layernorm_1d_f32",
            "gelu_inplace_f32",
            "l2_normalize_scale_f32",
            "vector_add_f32",
            "squared_relu_f32",
            "sigmoid_gate_f32",
            "bf16_to_f32",
            "add_bias_rows_f32",
            "tanh_inplace_f32",
            "sigmoid_inplace_f32",
            "copy_last_row_f32",
            "rwkv7_token_shift_seq_f32",
            "rwkv7_token_shift_seq_bf16_f32",
            "rwkv7_decay_exp_seq_f32",
            "rwkv7_a_act_seq_f32",
            "rwkv7_v_mix_seq_f32",
            "rwkv7_prep_kk_k_seq_f32",
            "rwkv7_wkv_seq_f32",
            "rwkv7_wkv_seq_hd64_f32",
            "rwkv7_gnorm_bonus_gate_seq_f32",
            "qwen3_rope_neox_f32",
            "qwen3_gqa_attn_f32",
            "rwkv7_neg_mul_f32",
            "rwkv7_pool_last_mean_f32",
            "qwen3_extract_last_rows_f32",
            "embed_lookup_bf16_to_f32",
            "f32_to_bf16_rne_f32",
            "bf16_gemv_nt_f32",
            "qwen3_split_qkv_f32",
            "qwen3_swiglu_packed_f32",
            "fill_zero_f32",
            "copy_f32",
            "argmax_rows_f32",
            "rwkv7_token_shift_batch_f32",
            "rwkv7_token_shift_batch_bf16_f32",
            "rwkv7_wkv_batch_step_f32",
            "rwkv7_wkv_batch_step_hd64_f32",
            "qwen3_kv_cache_write_prefill_f32",
            "qwen3_kv_cache_append_rope_f32",
            "qwen3_attn_kv_decode_f32",
            "rwkv7_gated_residual_add_f32",
            "rwkv7_scaled_residual_add_f32",
            "rwkv7_row_scaled_residual_add_f32",
        ];

        let mut functions = HashMap::new();
        for &kname in &kernel_names {
            let c_kname = CString::new(kname).unwrap();
            let mut func: *mut c_void = std::ptr::null_mut();
            if let Err(e) = lib
                .check(unsafe { (lib.cu_module_get_function)(&mut func, module, c_kname.as_ptr()) })
            {
                unsafe {
                    (lib.cu_module_unload)(module);
                    (lib.cu_ctx_destroy)(ctx);
                }
                return Err(e);
            }
            functions.insert(kname.to_string(), func);
        }

        Ok(Arc::new(Self {
            lib,
            ctx,
            module,
            functions,
            device_name,
            compute_capability: (major, minor),
        }))
    }

    pub fn synchronize(&self) -> Result<(), CudaError> {
        self.ensure_current()?;
        self.lib.check(unsafe { (self.lib.cu_ctx_synchronize)() })
    }

    /// Binds this context as current for the calling thread.
    pub fn set_current(&self) -> Result<(), CudaError> {
        self.lib
            .check(unsafe { (self.lib.cu_ctx_set_current)(self.ctx) })
    }

    /// Ensures this context is current on the calling CPU thread (fast TLS check).
    #[inline]
    pub fn ensure_current(&self) -> Result<(), CudaError> {
        let mut cur: *mut c_void = std::ptr::null_mut();
        self.lib
            .check(unsafe { (self.lib.cu_ctx_get_current)(&mut cur) })?;
        if cur != self.ctx {
            self.set_current()?;
        }
        Ok(())
    }

    pub fn get_function(&self, name: &str) -> Result<*mut c_void, CudaError> {
        self.functions
            .get(name)
            .copied()
            .ok_or_else(|| CudaError::KernelNotFound(name.to_string()))
    }

    /// Launches a loaded CUDA kernel function asynchronously on the default stream.
    ///
    /// # Safety
    ///
    /// The caller must ensure that `args` points to valid kernel parameters matching
    /// the target function's signature and device memory allocations.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_kernel_async(
        &self,
        func_name: &str,
        grid_dim: (u32, u32, u32),
        block_dim: (u32, u32, u32),
        shared_mem: u32,
        args: &mut [*mut c_void],
    ) -> Result<(), CudaError> {
        self.ensure_current()?;
        let func = self.get_function(func_name)?;
        self.lib.check(unsafe {
            (self.lib.cu_launch_kernel)(
                func,
                grid_dim.0,
                grid_dim.1,
                grid_dim.2,
                block_dim.0,
                block_dim.1,
                block_dim.2,
                shared_mem,
                std::ptr::null_mut(),
                args.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    /// Launches a loaded CUDA kernel function with grid/block configurations and raw arguments.
    ///
    /// # Safety
    ///
    /// The caller must ensure that `args` points to valid kernel parameters matching
    /// the target function's signature and device memory allocations.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_kernel(
        &self,
        func_name: &str,
        grid_dim: (u32, u32, u32),
        block_dim: (u32, u32, u32),
        shared_mem: u32,
        args: &mut [*mut c_void],
    ) -> Result<(), CudaError> {
        unsafe {
            self.launch_kernel_async(func_name, grid_dim, block_dim, shared_mem, args)?;
        }
        self.synchronize()
    }
}

impl Drop for CudaContext {
    fn drop(&mut self) {
        if !self.module.is_null() {
            unsafe { (self.lib.cu_module_unload)(self.module) };
        }
        if !self.ctx.is_null() {
            unsafe { (self.lib.cu_ctx_destroy)(self.ctx) };
        }
    }
}

/// Finds the `nvcc` executable on the host system.
fn find_nvcc() -> Option<PathBuf> {
    if let Ok(path) = std::env::var("NVCC_PATH") {
        let p = PathBuf::from(path);
        if p.exists() {
            return Some(p);
        }
    }
    let candidates = [
        "nvcc",
        "/usr/local/cuda/bin/nvcc",
        "/usr/bin/nvcc",
        "/opt/cuda/bin/nvcc",
    ];
    for &cand in &candidates {
        if let Ok(out) = Command::new(cand).arg("--version").output()
            && out.status.success()
        {
            return Some(PathBuf::from(cand));
        }
    }
    None
}

type NvrtcCreateProgramFn = unsafe extern "C" fn(
    *mut *mut c_void,
    *const c_char,
    *const c_char,
    c_int,
    *const *const c_char,
    *const *const c_char,
) -> c_int;
type NvrtcDestroyProgramFn = unsafe extern "C" fn(*mut *mut c_void) -> c_int;
type NvrtcCompileProgramFn =
    unsafe extern "C" fn(*mut c_void, c_int, *const *const c_char) -> c_int;
type NvrtcGetPtxSizeFn = unsafe extern "C" fn(*mut c_void, *mut usize) -> c_int;
type NvrtcGetPtxFn = unsafe extern "C" fn(*mut c_void, *mut c_char) -> c_int;
type NvrtcGetProgramLogSizeFn = unsafe extern "C" fn(*mut c_void, *mut usize) -> c_int;
type NvrtcGetProgramLogFn = unsafe extern "C" fn(*mut c_void, *mut c_char) -> c_int;

/// Compiles `swarm_kernels.cu` to PTX via runtime `dlopen` of `libnvrtc.so` when `nvcc` is absent.
fn compile_ptx_via_nvrtc(major: i32, minor: i32, hash: &str) -> Result<Vec<u8>, CudaError> {
    let ptx_cache_path = std::env::temp_dir().join(format!("swarm_kernels_{hash}.ptx"));
    if let Ok(mut ptx) = fs::read(&ptx_cache_path)
        && !ptx.is_empty()
    {
        if *ptx.last().unwrap_or(&1) != 0 {
            ptx.push(0);
        }
        return Ok(ptx);
    }

    let mut candidates = Vec::new();
    if let Ok(env_path) = std::env::var("NVRTC_LIB_PATH") {
        candidates.push(env_path);
    }
    candidates.extend([
        "libnvrtc.so".to_string(),
        "libnvrtc.so.13".to_string(),
        "libnvrtc.so.12".to_string(),
        "libnvrtc.so.11.2".to_string(),
        "/usr/lib/aarch64-linux-gnu/libnvrtc.so".to_string(),
        "/usr/lib/aarch64-linux-gnu/libnvrtc.so.13".to_string(),
        "/usr/lib/aarch64-linux-gnu/libnvrtc.so.12".to_string(),
        "/usr/lib/x86_64-linux-gnu/libnvrtc.so".to_string(),
        "/usr/lib/x86_64-linux-gnu/libnvrtc.so.13".to_string(),
        "/usr/lib/x86_64-linux-gnu/libnvrtc.so.12".to_string(),
        "/usr/local/cuda/lib64/libnvrtc.so".to_string(),
    ]);

    let mut handle = std::ptr::null_mut();
    for cand in &candidates {
        if let Ok(c_name) = CString::new(cand.as_str()) {
            handle = unsafe { libc::dlopen(c_name.as_ptr(), libc::RTLD_NOW) };
            if !handle.is_null() {
                break;
            }
        }
    }
    if handle.is_null() {
        return Err(CudaError::Unavailable(
            "neither nvcc nor libnvrtc.so found in PATH or library paths".to_string(),
        ));
    }

    struct DlGuard(*mut c_void);
    impl Drop for DlGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe { libc::dlclose(self.0) };
            }
        }
    }
    let _guard = DlGuard(handle);

    unsafe fn nvrtc_sym<T>(handle: *mut c_void, name: &str) -> Result<T, CudaError> {
        let c_name = CString::new(name)
            .map_err(|_| CudaError::Unavailable(format!("invalid symbol: {name}")))?;
        let ptr = unsafe { libc::dlsym(handle, c_name.as_ptr()) };
        if ptr.is_null() {
            return Err(CudaError::Unavailable(format!(
                "symbol '{name}' not found in libnvrtc.so"
            )));
        }
        Ok(unsafe { std::mem::transmute_copy(&ptr) })
    }

    let create_prog: NvrtcCreateProgramFn = unsafe { nvrtc_sym(handle, "nvrtcCreateProgram")? };
    let destroy_prog: NvrtcDestroyProgramFn = unsafe { nvrtc_sym(handle, "nvrtcDestroyProgram")? };
    let compile_prog: NvrtcCompileProgramFn = unsafe { nvrtc_sym(handle, "nvrtcCompileProgram")? };
    let get_ptx_size: NvrtcGetPtxSizeFn = unsafe { nvrtc_sym(handle, "nvrtcGetPTXSize")? };
    let get_ptx: NvrtcGetPtxFn = unsafe { nvrtc_sym(handle, "nvrtcGetPTX")? };
    let get_log_size: NvrtcGetProgramLogSizeFn =
        unsafe { nvrtc_sym(handle, "nvrtcGetProgramLogSize")? };
    let get_log: NvrtcGetProgramLogFn = unsafe { nvrtc_sym(handle, "nvrtcGetProgramLog")? };

    let c_src = CString::new(KERNELS_SOURCE)
        .map_err(|e| CudaError::NvccFailed(format!("kernel source contains NUL byte: {e}")))?;
    let c_name = CString::new("swarm_kernels.cu").unwrap();

    let mut prog: *mut c_void = std::ptr::null_mut();
    let res = unsafe {
        create_prog(
            &mut prog,
            c_src.as_ptr(),
            c_name.as_ptr(),
            0,
            std::ptr::null(),
            std::ptr::null(),
        )
    };
    if res != 0 || prog.is_null() {
        return Err(CudaError::NvccFailed(format!(
            "nvrtcCreateProgram failed with code {res}"
        )));
    }

    let arch_opt = CString::new(format!("--gpu-architecture=compute_{major}{minor}")).unwrap();
    let opts = [arch_opt.as_ptr()];
    let comp_res = unsafe { compile_prog(prog, opts.len() as c_int, opts.as_ptr()) };
    if comp_res != 0 {
        let mut log_size: usize = 0;
        let _ = unsafe { get_log_size(prog, &mut log_size) };
        let mut log_buf = vec![0u8; log_size.max(1)];
        if log_size > 0 {
            let _ = unsafe { get_log(prog, log_buf.as_mut_ptr() as *mut c_char) };
        }
        unsafe { destroy_prog(&mut prog) };
        let log_str = String::from_utf8_lossy(&log_buf);
        return Err(CudaError::NvccFailed(format!(
            "nvrtcCompileProgram failed (code {comp_res}): {log_str}"
        )));
    }

    let mut ptx_size: usize = 0;
    let sz_res = unsafe { get_ptx_size(prog, &mut ptx_size) };
    if sz_res != 0 || ptx_size == 0 {
        unsafe { destroy_prog(&mut prog) };
        return Err(CudaError::NvccFailed(format!(
            "nvrtcGetPTXSize failed (code {sz_res})"
        )));
    }
    let mut ptx = vec![0u8; ptx_size];
    let ptx_res = unsafe { get_ptx(prog, ptx.as_mut_ptr() as *mut c_char) };
    unsafe { destroy_prog(&mut prog) };
    if ptx_res != 0 {
        return Err(CudaError::NvccFailed(format!(
            "nvrtcGetPTX failed (code {ptx_res})"
        )));
    }
    if *ptx.last().unwrap_or(&1) != 0 {
        ptx.push(0);
    }
    let _ = fs::write(&ptx_cache_path, &ptx);
    Ok(ptx)
}

/// Compiles `swarm_kernels.cu` to native SASS cubin targeting `sm_{major}{minor}` via `nvcc`,
/// or falls back to runtime `libnvrtc.so` PTX compilation when `nvcc` is unavailable.
/// Uses a SHA-256 disk cache in `/tmp` to avoid redundant compilation.
pub fn compile_cubin_kernels(major: i32, minor: i32) -> Result<Vec<u8>, CudaError> {
    let mut hasher = Sha256::new();
    hasher.update(KERNELS_SOURCE.as_bytes());
    hasher.update(format!("cubin:arch=sm_{major}{minor}").as_bytes());
    let hash = format!("{:x}", hasher.finalize());

    let cache_path = std::env::temp_dir().join(format!("swarm_kernels_{hash}.cubin"));
    if let Ok(cubin) = fs::read(&cache_path)
        && !cubin.is_empty()
    {
        return Ok(cubin);
    }

    let Some(nvcc) = find_nvcc() else {
        return compile_ptx_via_nvrtc(major, minor, &hash);
    };

    let cu_path = std::env::temp_dir().join(format!("swarm_kernels_{hash}.cu"));
    fs::write(&cu_path, KERNELS_SOURCE)?;

    let arch_arg = format!("sm_{major}{minor}");

    let output = Command::new(nvcc)
        .arg("--cubin")
        .arg("-O3")
        .arg("-arch")
        .arg(&arch_arg)
        .arg("-o")
        .arg(&cache_path)
        .arg(&cu_path)
        .output()
        .map_err(|e| CudaError::NvccFailed(format!("failed to execute nvcc: {e}")))?;

    // Cleanup temp .cu file
    let _ = fs::remove_file(&cu_path);

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        return Err(CudaError::NvccFailed(format!(
            "nvcc exited with status {}: {}\n{}",
            output.status, stderr, stdout
        )));
    }

    let cubin = fs::read(&cache_path)?;
    Ok(cubin)
}

/// A RAII-managed device memory buffer for `f32` elements.
pub struct CudaBuf<T = f32> {
    ctx: Arc<CudaContext>,
    dptr: u64,
    len: usize,
    _marker: std::marker::PhantomData<T>,
}

unsafe impl<T: Send> Send for CudaBuf<T> {}
unsafe impl<T: Sync> Sync for CudaBuf<T> {}

impl<T> CudaBuf<T> {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn as_dptr(&self) -> u64 {
        self.dptr
    }

    /// Asynchronously copies `count` elements from `src` into `self` on the default CUDA stream.
    pub fn copy_from_device_prefix(&self, src: &Self, count: usize) -> Result<(), CudaError> {
        self.copy_from_device_range(0, src, 0, count)
    }

    /// Asynchronously copies `count` elements from `src[src_offset..]` into `self[dst_offset..]`.
    pub fn copy_from_device_range(
        &self,
        dst_offset: usize,
        src: &Self,
        src_offset: usize,
        count: usize,
    ) -> Result<(), CudaError> {
        let dst_end = dst_offset
            .checked_add(count)
            .ok_or(CudaError::BufferMismatch {
                expected: self.len,
                actual: usize::MAX,
            })?;
        let src_end = src_offset
            .checked_add(count)
            .ok_or(CudaError::BufferMismatch {
                expected: src.len,
                actual: usize::MAX,
            })?;
        if dst_end > self.len || src_end > src.len {
            return Err(CudaError::BufferMismatch {
                expected: dst_end.max(src_end),
                actual: self.len.min(src.len),
            });
        }
        if count == 0 {
            return Ok(());
        }
        self.ctx.ensure_current()?;
        let elem_sz = std::mem::size_of::<T>();
        let dst_dptr = self.dptr + ((dst_offset * elem_sz) as u64);
        let src_dptr = src.dptr + ((src_offset * elem_sz) as u64);
        let byte_count = count * elem_sz;
        self.ctx.lib.check(unsafe {
            (self.ctx.lib.cu_memcpy_dtod_async)(
                dst_dptr,
                src_dptr,
                byte_count,
                std::ptr::null_mut(),
            )
        })
    }
}

impl CudaBuf<f32> {
    pub fn alloc(ctx: &Arc<CudaContext>, len: usize) -> Result<Self, CudaError> {
        ctx.ensure_current()?;
        let byte_count =
            len.checked_mul(std::mem::size_of::<f32>())
                .ok_or(CudaError::BufferMismatch {
                    expected: len,
                    actual: usize::MAX,
                })?;

        let mut dptr: u64 = 0;
        ctx.lib
            .check(unsafe { (ctx.lib.cu_mem_alloc)(&mut dptr, byte_count) })?;

        Ok(Self {
            ctx: Arc::clone(ctx),
            dptr,
            len,
            _marker: std::marker::PhantomData,
        })
    }

    pub fn from_slice(ctx: &Arc<CudaContext>, slice: &[f32]) -> Result<Self, CudaError> {
        let buf = Self::alloc(ctx, slice.len())?;
        buf.copy_from_host(slice)?;
        Ok(buf)
    }

    pub fn copy_from_host(&self, slice: &[f32]) -> Result<(), CudaError> {
        if slice.len() != self.len {
            return Err(CudaError::BufferMismatch {
                expected: self.len,
                actual: slice.len(),
            });
        }
        self.ctx.ensure_current()?;
        let byte_count = std::mem::size_of_val(slice);
        self.ctx.lib.check(unsafe {
            (self.ctx.lib.cu_memcpy_htod)(self.dptr, slice.as_ptr() as *const c_void, byte_count)
        })
    }

    pub fn copy_to_host(&self, slice: &mut [f32]) -> Result<(), CudaError> {
        if slice.len() != self.len {
            return Err(CudaError::BufferMismatch {
                expected: self.len,
                actual: slice.len(),
            });
        }
        self.ctx.ensure_current()?;
        let byte_count = std::mem::size_of_val(slice);
        self.ctx.lib.check(unsafe {
            (self.ctx.lib.cu_memcpy_dtoh)(slice.as_mut_ptr() as *mut c_void, self.dptr, byte_count)
        })
    }

    /// Copies `slice` into the prefix `[0..slice.len()]` of this device buffer.
    pub fn copy_from_host_prefix(&self, slice: &[f32]) -> Result<(), CudaError> {
        if slice.len() > self.len {
            return Err(CudaError::BufferMismatch {
                expected: self.len,
                actual: slice.len(),
            });
        }
        if slice.is_empty() {
            return Ok(());
        }
        self.ctx.ensure_current()?;
        let byte_count = std::mem::size_of_val(slice);
        self.ctx.lib.check(unsafe {
            (self.ctx.lib.cu_memcpy_htod)(self.dptr, slice.as_ptr() as *const c_void, byte_count)
        })
    }

    /// Copies the prefix `[0..slice.len()]` from this device buffer into `slice`.
    pub fn copy_to_host_prefix(&self, slice: &mut [f32]) -> Result<(), CudaError> {
        if slice.len() > self.len {
            return Err(CudaError::BufferMismatch {
                expected: self.len,
                actual: slice.len(),
            });
        }
        if slice.is_empty() {
            return Ok(());
        }
        self.ctx.ensure_current()?;
        let byte_count = std::mem::size_of_val(slice);
        self.ctx.lib.check(unsafe {
            (self.ctx.lib.cu_memcpy_dtoh)(slice.as_mut_ptr() as *mut c_void, self.dptr, byte_count)
        })
    }

    /// Copies `slice` into `[offset_elems .. offset_elems + slice.len()]` of this device buffer.
    pub fn copy_from_host_offset(&self, offset_elems: usize, slice: &[f32]) -> Result<(), CudaError> {
        let end = offset_elems
            .checked_add(slice.len())
            .ok_or(CudaError::BufferMismatch {
                expected: self.len,
                actual: usize::MAX,
            })?;
        if end > self.len {
            return Err(CudaError::BufferMismatch {
                expected: self.len,
                actual: end,
            });
        }
        if slice.is_empty() {
            return Ok(());
        }
        self.ctx.ensure_current()?;
        let byte_offset = (offset_elems * std::mem::size_of::<f32>()) as u64;
        let byte_count = std::mem::size_of_val(slice);
        self.ctx.lib.check(unsafe {
            (self.ctx.lib.cu_memcpy_htod)(
                self.dptr + byte_offset,
                slice.as_ptr() as *const c_void,
                byte_count,
            )
        })
    }

    /// Copies `[offset_elems .. offset_elems + slice.len()]` from this device buffer into `slice`.
    pub fn copy_to_host_offset(
        &self,
        offset_elems: usize,
        slice: &mut [f32],
    ) -> Result<(), CudaError> {
        let end = offset_elems
            .checked_add(slice.len())
            .ok_or(CudaError::BufferMismatch {
                expected: self.len,
                actual: usize::MAX,
            })?;
        if end > self.len {
            return Err(CudaError::BufferMismatch {
                expected: self.len,
                actual: end,
            });
        }
        if slice.is_empty() {
            return Ok(());
        }
        self.ctx.ensure_current()?;
        let byte_offset = (offset_elems * std::mem::size_of::<f32>()) as u64;
        let byte_count = std::mem::size_of_val(slice);
        self.ctx.lib.check(unsafe {
            (self.ctx.lib.cu_memcpy_dtoh)(
                slice.as_mut_ptr() as *mut c_void,
                self.dptr + byte_offset,
                byte_count,
            )
        })
    }

    pub fn to_vec(&self) -> Result<Vec<f32>, CudaError> {
        let mut vec = vec![0.0f32; self.len];
        self.copy_to_host(&mut vec)?;
        Ok(vec)
    }
}

impl CudaBuf<u16> {
    pub fn alloc_u16(ctx: &Arc<CudaContext>, len: usize) -> Result<Self, CudaError> {
        ctx.ensure_current()?;
        let byte_count =
            len.checked_mul(std::mem::size_of::<u16>())
                .ok_or(CudaError::BufferMismatch {
                    expected: len,
                    actual: usize::MAX,
                })?;

        let mut dptr: u64 = 0;
        ctx.lib
            .check(unsafe { (ctx.lib.cu_mem_alloc)(&mut dptr, byte_count) })?;

        Ok(Self {
            ctx: Arc::clone(ctx),
            dptr,
            len,
            _marker: std::marker::PhantomData,
        })
    }

    pub fn from_slice_u16(ctx: &Arc<CudaContext>, slice: &[u16]) -> Result<Self, CudaError> {
        let buf = Self::alloc_u16(ctx, slice.len())?;
        let byte_count = std::mem::size_of_val(slice);
        if byte_count > 0 {
            ctx.lib.check(unsafe {
                (ctx.lib.cu_memcpy_htod)(buf.dptr, slice.as_ptr() as *const c_void, byte_count)
            })?;
        }
        Ok(buf)
    }

    /// Copies `slice` into `[offset_elems .. offset_elems + slice.len()]` of this BF16/u16 buffer.
    pub fn copy_from_host_u16_offset(
        &self,
        offset_elems: usize,
        slice: &[u16],
    ) -> Result<(), CudaError> {
        let end = offset_elems
            .checked_add(slice.len())
            .ok_or(CudaError::BufferMismatch {
                expected: self.len,
                actual: usize::MAX,
            })?;
        if end > self.len {
            return Err(CudaError::BufferMismatch {
                expected: self.len,
                actual: end,
            });
        }
        if slice.is_empty() {
            return Ok(());
        }
        self.ctx.ensure_current()?;
        let byte_offset = (offset_elems * std::mem::size_of::<u16>()) as u64;
        let byte_count = std::mem::size_of_val(slice);
        self.ctx.lib.check(unsafe {
            (self.ctx.lib.cu_memcpy_htod)(
                self.dptr + byte_offset,
                slice.as_ptr() as *const c_void,
                byte_count,
            )
        })
    }

    /// Copies `[offset_elems .. offset_elems + slice.len()]` from this BF16/u16 buffer into `slice`.
    pub fn copy_to_host_u16_offset(
        &self,
        offset_elems: usize,
        slice: &mut [u16],
    ) -> Result<(), CudaError> {
        let end = offset_elems
            .checked_add(slice.len())
            .ok_or(CudaError::BufferMismatch {
                expected: self.len,
                actual: usize::MAX,
            })?;
        if end > self.len {
            return Err(CudaError::BufferMismatch {
                expected: self.len,
                actual: end,
            });
        }
        if slice.is_empty() {
            return Ok(());
        }
        self.ctx.ensure_current()?;
        let byte_offset = (offset_elems * std::mem::size_of::<u16>()) as u64;
        let byte_count = std::mem::size_of_val(slice);
        self.ctx.lib.check(unsafe {
            (self.ctx.lib.cu_memcpy_dtoh)(
                slice.as_mut_ptr() as *mut c_void,
                self.dptr + byte_offset,
                byte_count,
            )
        })
    }
}

impl CudaBuf<u32> {
    pub fn alloc_u32(ctx: &Arc<CudaContext>, len: usize) -> Result<Self, CudaError> {
        ctx.ensure_current()?;
        let byte_count =
            len.checked_mul(std::mem::size_of::<u32>())
                .ok_or(CudaError::BufferMismatch {
                    expected: len,
                    actual: usize::MAX,
                })?;

        let mut dptr: u64 = 0;
        ctx.lib
            .check(unsafe { (ctx.lib.cu_mem_alloc)(&mut dptr, byte_count) })?;

        Ok(Self {
            ctx: Arc::clone(ctx),
            dptr,
            len,
            _marker: std::marker::PhantomData,
        })
    }

    pub fn copy_from_host_u32_prefix(&self, slice: &[u32]) -> Result<(), CudaError> {
        if slice.len() > self.len {
            return Err(CudaError::BufferMismatch {
                expected: self.len,
                actual: slice.len(),
            });
        }
        if slice.is_empty() {
            return Ok(());
        }
        self.ctx.ensure_current()?;
        let byte_count = std::mem::size_of_val(slice);
        self.ctx.lib.check(unsafe {
            (self.ctx.lib.cu_memcpy_htod)(self.dptr, slice.as_ptr() as *const c_void, byte_count)
        })
    }

    pub fn copy_to_host_u32_prefix(&self, slice: &mut [u32]) -> Result<(), CudaError> {
        if slice.len() > self.len {
            return Err(CudaError::BufferMismatch {
                expected: self.len,
                actual: slice.len(),
            });
        }
        if slice.is_empty() {
            return Ok(());
        }
        self.ctx.ensure_current()?;
        let byte_count = std::mem::size_of_val(slice);
        self.ctx.lib.check(unsafe {
            (self.ctx.lib.cu_memcpy_dtoh)(
                slice.as_mut_ptr() as *mut c_void,
                self.dptr,
                byte_count,
            )
        })
    }
}

impl CudaBuf<i32> {
    pub fn alloc_i32(ctx: &Arc<CudaContext>, len: usize) -> Result<Self, CudaError> {
        ctx.ensure_current()?;
        let byte_count =
            len.checked_mul(std::mem::size_of::<i32>())
                .ok_or(CudaError::BufferMismatch {
                    expected: len,
                    actual: usize::MAX,
                })?;

        let mut dptr: u64 = 0;
        ctx.lib
            .check(unsafe { (ctx.lib.cu_mem_alloc)(&mut dptr, byte_count) })?;

        Ok(Self {
            ctx: Arc::clone(ctx),
            dptr,
            len,
            _marker: std::marker::PhantomData,
        })
    }

    pub fn from_slice_i32(ctx: &Arc<CudaContext>, slice: &[i32]) -> Result<Self, CudaError> {
        let buf = Self::alloc_i32(ctx, slice.len())?;
        let byte_count = std::mem::size_of_val(slice);
        ctx.lib.check(unsafe {
            (ctx.lib.cu_memcpy_htod)(buf.dptr, slice.as_ptr() as *const c_void, byte_count)
        })?;
        Ok(buf)
    }

    pub fn copy_from_host_i32_prefix(&self, slice: &[i32]) -> Result<(), CudaError> {
        if slice.len() > self.len {
            return Err(CudaError::BufferMismatch {
                expected: self.len,
                actual: slice.len(),
            });
        }
        if slice.is_empty() {
            return Ok(());
        }
        self.ctx.ensure_current()?;
        let byte_count = std::mem::size_of_val(slice);
        self.ctx.lib.check(unsafe {
            (self.ctx.lib.cu_memcpy_htod)(self.dptr, slice.as_ptr() as *const c_void, byte_count)
        })
    }
}

impl<T> Drop for CudaBuf<T> {
    fn drop(&mut self) {
        if self.dptr != 0 {
            unsafe { (self.ctx.lib.cu_mem_free)(self.dptr) };
        }
    }
}

/// Helper to test if CUDA hardware and runtime driver are operational.
pub fn is_cuda_available() -> bool {
    CudaContext::init().is_ok()
}
