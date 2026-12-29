//! `ROCm` scalar reductions through native HIP and HIPRTC (`tetration-rocm`).
//!
//! `libamdhip64` and `libhiprtc` are loaded at run time. Every failure, including a
//! missing library, is returned as an error so the caller can fall back to the CPU.

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::path::PathBuf;
use std::ptr;
use std::sync::{Mutex, OnceLock};

use libloading::Library;

use super::GPU_VRAM_BUFFER_FRACTION;
use super::kernels::{BLOCK_THREADS, KERNEL_SRC};
use crate::query::fold::reduction::{ReductionKind, ScalarReductionResult};

/// Upper bound on blocks per launch; each thread then strides over several elements.
const MAX_BLOCKS: u32 = 1024;
/// Keeps the kernels' `int` loop index from overflowing on the last stride.
const MAX_ELEMENTS: usize = (i32::MAX as usize) - (MAX_BLOCKS * BLOCK_THREADS) as usize;

const HIP_SUCCESS: c_int = 0;
const HIPRTC_SUCCESS: c_int = 0;

type Handle = *mut c_void;

/// Declares a table of C functions resolved from one shared library.
macro_rules! api {
    ($name:ident { $($field:ident = $sym:literal: fn($($arg:ty),*) -> $ret:ty;)* }) => {
        struct $name {
            $($field: unsafe extern "C" fn($($arg),*) -> $ret,)*
            _lib: Library,
        }

        impl $name {
            fn load(lib: Library) -> Result<Self, String> {
                Ok(Self {
                    $($field: {
                        // SAFETY: each signature matches the HIP / HIPRTC C headers, and
                        // `_lib` keeps the library loaded for as long as the table lives.
                        *unsafe { lib.get::<unsafe extern "C" fn($($arg),*) -> $ret>($sym) }
                            .map_err(|e| e.to_string())?
                    },)*
                    _lib: lib,
                })
            }
        }
    };
}

api!(Hip {
    init = c"hipInit": fn(c_uint) -> c_int;
    device_count = c"hipGetDeviceCount": fn(*mut c_int) -> c_int;
    set_device = c"hipSetDevice": fn(c_int) -> c_int;
    mem_info = c"hipMemGetInfo": fn(*mut usize, *mut usize) -> c_int;
    malloc = c"hipMalloc": fn(*mut Handle, usize) -> c_int;
    free = c"hipFree": fn(Handle) -> c_int;
    to_device = c"hipMemcpyHtoD": fn(Handle, *const c_void, usize) -> c_int;
    to_host = c"hipMemcpyDtoH": fn(*mut c_void, Handle, usize) -> c_int;
    load_module = c"hipModuleLoadData": fn(*mut Handle, *const c_void) -> c_int;
    unload_module = c"hipModuleUnload": fn(Handle) -> c_int;
    function = c"hipModuleGetFunction": fn(*mut Handle, Handle, *const c_char) -> c_int;
    launch = c"hipModuleLaunchKernel": fn(
        Handle, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, Handle, *mut Handle,
        *mut Handle
    ) -> c_int;
    synchronize = c"hipDeviceSynchronize": fn() -> c_int;
    error_string = c"hipGetErrorString": fn(c_int) -> *const c_char;
});

api!(Rtc {
    create = c"hiprtcCreateProgram": fn(
        *mut Handle, *const c_char, *const c_char, c_int, *const *const c_char,
        *const *const c_char
    ) -> c_int;
    compile = c"hiprtcCompileProgram": fn(Handle, c_int, *const *const c_char) -> c_int;
    code_size = c"hiprtcGetCodeSize": fn(Handle, *mut usize) -> c_int;
    code = c"hiprtcGetCode": fn(Handle, *mut c_char) -> c_int;
    log_size = c"hiprtcGetProgramLogSize": fn(Handle, *mut usize) -> c_int;
    log = c"hiprtcGetProgramLog": fn(Handle, *mut c_char) -> c_int;
    destroy = c"hiprtcDestroyProgram": fn(*mut Handle) -> c_int;
});

/// Candidate library paths: versioned names first, then the unversioned one, on the
/// loader path and under `$ROCM_PATH` or `/opt/rocm`.
fn library_candidates(stem: &str) -> Vec<PathBuf> {
    let names: Vec<String> = [".so.7", ".so.6", ".so"]
        .iter()
        .map(|suffix| format!("{stem}{suffix}"))
        .collect();
    let root = std::env::var_os("ROCM_PATH").map_or_else(|| "/opt/rocm".into(), PathBuf::from);
    let mut out: Vec<PathBuf> = names.iter().map(PathBuf::from).collect();
    out.extend(names.iter().map(|n| root.join("lib").join(n)));
    out
}

fn open_library(candidates: &[PathBuf]) -> Result<Library, String> {
    let mut last = String::from("no HIP library candidates");
    for path in candidates {
        // SAFETY: loading a HIP shared library runs only its own initializers.
        match unsafe { Library::new(path) } {
            Ok(lib) => return Ok(lib),
            Err(e) => last = e.to_string(),
        }
    }
    Err(last)
}

struct Runtime {
    hip: Hip,
    rtc: Rtc,
    devices: usize,
}

static RUNTIME: OnceLock<Result<Runtime, String>> = OnceLock::new();
static DEVICES: OnceLock<Mutex<HashMap<usize, Device>>> = OnceLock::new();

fn runtime() -> Result<&'static Runtime, String> {
    RUNTIME
        .get_or_init(|| {
            if !cfg!(target_os = "linux") {
                return Err("ROCm backend requires Linux".into());
            }
            Runtime::load(
                &library_candidates("libamdhip64"),
                &library_candidates("libhiprtc"),
            )
        })
        .as_ref()
        .map_err(Clone::clone)
}

impl Runtime {
    fn load(hip: &[PathBuf], rtc: &[PathBuf]) -> Result<Self, String> {
        let hip = Hip::load(open_library(hip)?)?;
        let rtc = Rtc::load(open_library(rtc)?)?;
        let mut count: c_int = 0;
        // SAFETY: `count` is a valid out pointer.
        unsafe {
            hip.check((hip.init)(0))?;
            hip.check((hip.device_count)(&raw mut count))?;
        }
        Ok(Self {
            hip,
            rtc,
            devices: usize::try_from(count).unwrap_or(0),
        })
    }
}

impl Hip {
    fn check(&self, status: c_int) -> Result<(), String> {
        if status == HIP_SUCCESS {
            return Ok(());
        }
        // SAFETY: HIP returns a static NUL-terminated string or null.
        let msg = unsafe {
            let s = (self.error_string)(status);
            if s.is_null() {
                String::new()
            } else {
                CStr::from_ptr(s).to_string_lossy().into_owned()
            }
        };
        Err(format!("HIP error {status}: {msg}"))
    }
}

fn rtc_check(status: c_int) -> Result<(), String> {
    if status == HIPRTC_SUCCESS {
        Ok(())
    } else {
        Err(format!("HIPRTC error {status}"))
    }
}

impl Rtc {
    /// Compile [`KERNEL_SRC`] for the calling thread's current device.
    fn compile_kernels(&self) -> Result<Vec<u8>, String> {
        let src = CString::new(KERNEL_SRC).map_err(|e| e.to_string())?;
        let mut prog: Handle = ptr::null_mut();
        // SAFETY: `src` outlives the program, each output buffer has the size HIPRTC
        // reported, and the program is destroyed exactly once.
        unsafe {
            rtc_check((self.create)(
                &raw mut prog,
                src.as_ptr(),
                c"tetration_reduce.hip".as_ptr(),
                0,
                ptr::null(),
                ptr::null(),
            ))?;
            let fetch = |size: unsafe extern "C" fn(Handle, *mut usize) -> c_int,
                         get: unsafe extern "C" fn(Handle, *mut c_char) -> c_int|
             -> Result<Vec<u8>, String> {
                let mut len = 0usize;
                rtc_check(size(prog, &raw mut len))?;
                let mut buf = vec![0u8; len];
                if len > 0 {
                    rtc_check(get(prog, buf.as_mut_ptr().cast()))?;
                }
                Ok(buf)
            };
            let result = match rtc_check((self.compile)(prog, 0, ptr::null())) {
                Ok(()) => fetch(self.code_size, self.code),
                Err(e) => {
                    let log = fetch(self.log_size, self.log).unwrap_or_default();
                    Err(format!("{e}: {}", String::from_utf8_lossy(&log)))
                }
            };
            (self.destroy)(&raw mut prog);
            result
        }
    }
}

/// Device allocation of `len` floats, freed on drop.
struct Buffer<'a> {
    hip: &'a Hip,
    ptr: Handle,
    len: usize,
}

impl<'a> Buffer<'a> {
    fn new(hip: &'a Hip, len: usize) -> Result<Self, String> {
        let bytes = len
            .checked_mul(size_of::<f32>())
            .ok_or("gpu_length_overflow")?;
        let mut p: Handle = ptr::null_mut();
        // SAFETY: `p` is a valid out pointer.
        hip.check(unsafe { (hip.malloc)(&raw mut p, bytes) })?;
        Ok(Self { hip, ptr: p, len })
    }

    fn upload(hip: &'a Hip, host: &[f32]) -> Result<Self, String> {
        let buf = Self::new(hip, host.len())?;
        // SAFETY: both ranges hold `host.len()` floats.
        hip.check(unsafe { (hip.to_device)(buf.ptr, host.as_ptr().cast(), size_of_val(host)) })?;
        Ok(buf)
    }

    fn first(&self) -> Result<f32, String> {
        let mut v = 0f32;
        // SAFETY: buffers are never empty and `v` is one writable float.
        self.hip.check(unsafe {
            (self.hip.to_host)((&raw mut v).cast(), self.ptr, size_of::<f32>())
        })?;
        Ok(v)
    }
}

impl Drop for Buffer<'_> {
    fn drop(&mut self) {
        // SAFETY: `ptr` came from `hipMalloc` and is freed once.
        unsafe { (self.hip.free)(self.ptr) };
    }
}

struct Device {
    rt: &'static Runtime,
    index: c_int,
    sum: Handle,
    min: Handle,
    max: Handle,
}

// SAFETY: HIP function handles are not tied to a thread. `Device` is only used under
// the `DEVICES` lock, after binding its device to the calling thread.
unsafe impl Send for Device {}

impl Device {
    fn open(rt: &'static Runtime, device_index: usize) -> Result<Self, String> {
        if device_index >= rt.devices {
            return Err(format!("no HIP device {device_index}"));
        }
        let index = c_int::try_from(device_index).map_err(|e| e.to_string())?;
        let hip = &rt.hip;
        // SAFETY: `index` is a valid device.
        hip.check(unsafe { (hip.set_device)(index) })?;
        let code = rt.rtc.compile_kernels()?;
        let mut module: Handle = ptr::null_mut();
        // SAFETY: `code` is a complete code object produced by HIPRTC.
        hip.check(unsafe { (hip.load_module)(&raw mut module, code.as_ptr().cast()) })?;
        let get = |name: &CStr| {
            let mut f: Handle = ptr::null_mut();
            // SAFETY: `module` is loaded and `name` is NUL-terminated.
            hip.check(unsafe { (hip.function)(&raw mut f, module, name.as_ptr()) })?;
            Ok::<_, String>(f)
        };
        let kernels = (|| {
            Ok(Self {
                rt,
                index,
                sum: get(c"block_reduce_sum")?,
                min: get(c"block_reduce_min")?,
                max: get(c"block_reduce_max")?,
            })
        })();
        // A loaded module stays resident for the life of the process.
        if kernels.is_err() {
            // SAFETY: no handle from `module` escapes on this path.
            unsafe { (hip.unload_module)(module) };
        }
        kernels
    }

    fn free_memory(&self) -> Result<usize, String> {
        let (mut free, mut total) = (0usize, 0usize);
        // SAFETY: both out pointers are valid.
        self.rt
            .hip
            .check(unsafe { (self.rt.hip.mem_info)(&raw mut free, &raw mut total) })?;
        Ok(free)
    }

    /// One launch of `kernel` over `input`, producing one partial per block.
    fn pass(&self, kernel: Handle, input: &Buffer<'_>) -> Result<Buffer<'static>, String> {
        let hip = &self.rt.hip;
        let mut n = c_int::try_from(input.len).map_err(|_| "gpu_length_overflow")?;
        let blocks = grid_dim(n.unsigned_abs());
        let out = Buffer::new(hip, blocks as usize)?;
        let (mut src, mut dst) = (input.ptr, out.ptr);
        let mut args: [Handle; 3] = [
            (&raw mut src).cast(),
            (&raw mut dst).cast(),
            (&raw mut n).cast(),
        ];
        // SAFETY: `args` matches `(const float*, float*, int)`, `input` holds `n`
        // floats, and `out` holds one float per block.
        unsafe {
            hip.check((hip.launch)(
                kernel,
                blocks,
                1,
                1,
                BLOCK_THREADS,
                1,
                1,
                0,
                ptr::null_mut(),
                args.as_mut_ptr(),
                ptr::null_mut(),
            ))?;
            hip.check((hip.synchronize)())?;
        }
        Ok(out)
    }

    fn reduce(&self, kernel: Handle, host: &[f32]) -> Result<f64, String> {
        if host.len() > MAX_ELEMENTS {
            return Err("gpu_length_overflow".into());
        }
        let mut current = Buffer::upload(&self.rt.hip, host)?;
        while current.len > 1 {
            current = self.pass(kernel, &current)?;
        }
        current.first().map(f64::from)
    }
}

fn grid_dim(n: u32) -> u32 {
    n.div_ceil(BLOCK_THREADS).clamp(1, MAX_BLOCKS)
}

fn exceeds_budget(logical_bytes: usize, free: usize) -> bool {
    let limit = ((free as f64) * GPU_VRAM_BUFFER_FRACTION) as u64;
    logical_bytes as u64 > limit || logical_bytes / size_of::<f32>() > MAX_ELEMENTS
}

fn with_device<R>(
    device_index: usize,
    f: impl FnOnce(&Device) -> Result<R, String>,
) -> Result<R, String> {
    let rt = runtime()?;
    let mut devices = DEVICES
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .map_err(|_| "gpu_runtime_error".to_string())?;
    if let Entry::Vacant(slot) = devices.entry(device_index) {
        slot.insert(Device::open(rt, device_index)?);
    }
    let device = devices
        .get(&device_index)
        .ok_or_else(|| "gpu_runtime_error".to_string())?;
    // The current HIP device is per thread.
    // SAFETY: `device.index` was validated in `Device::open`.
    rt.hip.check(unsafe { (rt.hip.set_device)(device.index) })?;
    f(device)
}

/// Devices used by `rocm:multi`. Capped at one until multi-GPU sharding is tested on AMD.
#[must_use]
pub(crate) fn visible_device_count() -> usize {
    runtime().map_or(0, |rt| rt.devices.min(1))
}

/// Check that the device is usable and `logical_bytes` fits in its free memory.
pub(crate) fn vram_check(device_index: usize, logical_bytes: usize) -> Result<(), &'static str> {
    let free = with_device(device_index, Device::free_memory).map_err(|_| "gpu_runtime_error")?;
    if exceeds_budget(logical_bytes, free) {
        return Err("gpu_vram_exceeded");
    }
    Ok(())
}

pub(crate) fn reduce_f32_scalar(
    host: &[f32],
    kind: ReductionKind,
    device_index: usize,
) -> Result<ScalarReductionResult, String> {
    let n = host.len();
    let mut out = ScalarReductionResult::default_fields(n);
    if n == 0 {
        return Ok(out);
    }
    match kind {
        ReductionKind::Var | ReductionKind::Std => {
            let var = super::host_f32_population_variance(host);
            out.var_scalar = Some(var);
            out.std_scalar = matches!(kind, ReductionKind::Std).then(|| var.sqrt());
        }
        ReductionKind::Count => with_device(device_index, |_| Ok(()))?,
        ReductionKind::Sum | ReductionKind::Mean => {
            let sum = with_device(device_index, |d| d.reduce(d.sum, host))?;
            out.sum_scalar = Some(sum);
            out.mean_scalar = matches!(kind, ReductionKind::Mean).then(|| sum / n as f64);
        }
        ReductionKind::Min => {
            out.min_scalar = Some(with_device(device_index, |d| d.reduce(d.min, host))?);
        }
        ReductionKind::Max => {
            out.max_scalar = Some(with_device(device_index, |d| d.reduce(d.max, host))?);
        }
        _ => return Err("gpu_unsupported_op".into()),
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_hip_library_is_an_error() {
        let missing = [PathBuf::from("libtetration-no-such-hip.so")];
        assert!(Runtime::load(&missing, &missing).is_err());
    }

    #[test]
    fn budget_uses_free_memory_and_index_limit() {
        assert!(!exceeds_budget(800, 1000));
        assert!(exceeds_budget(900, 1000));
        assert!(exceeds_budget((MAX_ELEMENTS + 1) * 4, usize::MAX));
    }

    #[test]
    fn grid_is_bounded() {
        assert_eq!(grid_dim(1), 1);
        assert_eq!(grid_dim(257), 2);
        assert_eq!(grid_dim(u32::MAX), MAX_BLOCKS);
    }
}
