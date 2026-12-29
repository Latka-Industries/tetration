//! CUDA scalar reductions via NVRTC + block tree reduce (`tetration-gpu`).

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, DriverError, LaunchConfig, PushKernelArg,
};
use cudarc::nvrtc::compile_ptx;

use super::kernels::{BLOCK_THREADS, KERNEL_SRC, MAX_ELEMENTS, exceeds_budget, grid_dim};
use crate::query::fold::reduction::{ReductionKind, ScalarReductionResult};

const MAX_DEVICES: usize = 16;

struct GpuKernels {
    sum: CudaFunction,
    min: CudaFunction,
    max: CudaFunction,
}

struct GpuState {
    ctx: Arc<CudaContext>,
    kernels: GpuKernels,
}

static LIBRARIES: OnceLock<Result<(), &'static str>> = OnceLock::new();
static GPU_STATES: OnceLock<Mutex<HashMap<usize, GpuState>>> = OnceLock::new();
static VISIBLE_DEVICES: OnceLock<usize> = OnceLock::new();

/// Elements each device has reduced successfully, so tests can prove sharding.
#[cfg(test)]
pub(crate) static REDUCED_ELEMS: [std::sync::atomic::AtomicUsize; MAX_DEVICES] =
    [const { std::sync::atomic::AtomicUsize::new(0) }; MAX_DEVICES];

fn err(e: DriverError) -> String {
    e.to_string()
}

/// `cudarc` panics on first use if a library is missing, so check for both up front.
fn libraries() -> Result<(), &'static str> {
    *LIBRARIES.get_or_init(|| {
        // SAFETY: probing only loads and unloads the CUDA libraries.
        let (driver, nvrtc) = unsafe {
            (
                cudarc::driver::sys::is_culib_present(),
                cudarc::nvrtc::sys::is_culib_present(),
            )
        };
        match (driver, nvrtc) {
            (false, _) => Err("libcuda not found"),
            (_, false) => Err("libnvrtc not found"),
            _ => Ok(()),
        }
    })
}

/// Number of visible accelerator devices (cached probe).
#[must_use]
pub(crate) fn visible_device_count() -> usize {
    *VISIBLE_DEVICES.get_or_init(|| {
        libraries()
            .ok()
            .and_then(|()| CudaContext::device_count().ok())
            .and_then(|n| usize::try_from(n).ok())
            .map_or(0, |n| n.min(MAX_DEVICES))
    })
}

fn with_gpu_state<R>(
    device_index: usize,
    f: impl FnOnce(&GpuState) -> Result<R, String>,
) -> Result<R, String> {
    libraries()?;
    let map = GPU_STATES.get_or_init(|| Mutex::new(HashMap::new()));
    // Entries are inserted only once fully built, so the map stays valid after a panic.
    let mut guard = map.lock().unwrap_or_else(PoisonError::into_inner);
    if let Entry::Vacant(slot) = guard.entry(device_index) {
        slot.insert(init_gpu(device_index)?);
    }
    let state = guard
        .get(&device_index)
        .ok_or_else(|| "gpu_runtime_error".to_string())?;
    f(state)
}

fn init_gpu(device_index: usize) -> Result<GpuState, String> {
    let ctx = CudaContext::new(device_index).map_err(err)?;
    let ptx = compile_ptx(KERNEL_SRC).map_err(|e| e.to_string())?;
    let module = ctx.load_module(ptx).map_err(err)?;
    let kernels = GpuKernels {
        sum: module.load_function("block_reduce_sum").map_err(err)?,
        min: module.load_function("block_reduce_min").map_err(err)?,
        max: module.load_function("block_reduce_max").map_err(err)?,
    };
    Ok(GpuState { ctx, kernels })
}

fn free_memory(state: &GpuState) -> Result<usize, String> {
    let (free, _total) = state.ctx.mem_get_info().map_err(err)?;
    Ok(free)
}

/// Check that the device is usable and `logical_bytes` fits in its free memory.
pub(crate) fn vram_check(device_index: usize, logical_bytes: usize) -> Result<(), &'static str> {
    let free = with_gpu_state(device_index, free_memory).map_err(|_| "gpu_runtime_error")?;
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
    let run = |pick: fn(&GpuKernels) -> &CudaFunction| {
        with_gpu_state(device_index, |state| {
            reduce(&state.ctx.default_stream(), pick(&state.kernels), host)
        })
    };
    match kind {
        ReductionKind::Var | ReductionKind::Std => {
            let var = super::host_f32_population_variance(host);
            out.var_scalar = Some(var);
            out.std_scalar = matches!(kind, ReductionKind::Std).then(|| var.sqrt());
            return Ok(out);
        }
        ReductionKind::Count => with_gpu_state(device_index, |_| Ok(()))?,
        ReductionKind::Sum | ReductionKind::Mean => {
            let sum = run(|k| &k.sum)?;
            out.sum_scalar = Some(sum);
            out.mean_scalar = matches!(kind, ReductionKind::Mean).then(|| sum / n as f64);
        }
        ReductionKind::Min => out.min_scalar = Some(run(|k| &k.min)?),
        ReductionKind::Max => out.max_scalar = Some(run(|k| &k.max)?),
        _ => return Err("gpu_unsupported_op".into()),
    }
    #[cfg(test)]
    if let Some(count) = REDUCED_ELEMS.get(device_index) {
        count.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
    }
    Ok(out)
}

/// Upload `host` once and reduce it in successive passes.
fn reduce(stream: &Arc<CudaStream>, kernel: &CudaFunction, host: &[f32]) -> Result<f64, String> {
    if host.len() > MAX_ELEMENTS {
        return Err("gpu_length_overflow".into());
    }
    let mut current = stream.clone_htod(host).map_err(err)?;
    while current.len() > 1 {
        current = pass(stream, kernel, &current)?;
    }
    let first = stream.clone_dtoh(&current).map_err(err)?;
    first
        .first()
        .map(|&v| f64::from(v))
        .ok_or_else(|| "gpu_runtime_error".into())
}

/// One launch of `kernel` over `input`, producing one partial per block.
fn pass(
    stream: &Arc<CudaStream>,
    kernel: &CudaFunction,
    input: &CudaSlice<f32>,
) -> Result<CudaSlice<f32>, String> {
    let n = i32::try_from(input.len()).map_err(|_| "gpu_length_overflow")?;
    let blocks = grid_dim(n.unsigned_abs());
    let mut out = stream.alloc_zeros::<f32>(blocks as usize).map_err(err)?;
    let cfg = LaunchConfig {
        grid_dim: (blocks, 1, 1),
        block_dim: (BLOCK_THREADS, 1, 1),
        shared_mem_bytes: 0,
    };
    // SAFETY: the arguments match `(const float*, float*, int)`, `input` holds `n`
    // floats, and `out` holds one float per block.
    unsafe {
        stream
            .launch_builder(kernel)
            .arg(input)
            .arg(&mut out)
            .arg(&n)
            .launch(cfg)
            .map_err(err)?;
    }
    stream.synchronize().map_err(err)?;
    Ok(out)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn missing_device_is_an_error() {
        assert_eq!(vram_check(4096, 0), Err("gpu_runtime_error"));
        assert!(reduce_f32_scalar(&[1.0, 2.0], ReductionKind::Sum, 4096).is_err());
    }

    /// Run by the CUDA hardware test.
    pub(crate) fn check_memory_limits() {
        let (free, total) = with_gpu_state(0, |s| s.ctx.mem_get_info().map_err(err)).unwrap();
        let stream = with_gpu_state(0, |s| Ok(s.ctx.default_stream())).unwrap();

        // Occupy enough memory that a request which fit before must now be refused.
        let request = (free / 2).min(1 << 30);
        assert_eq!(vram_check(0, request), Ok(()));
        let hog = stream.alloc_zeros::<u8>(free - request).unwrap();
        stream.synchronize().unwrap();
        assert_eq!(vram_check(0, request), Err("gpu_vram_exceeded"));

        // A failed allocation is an error and leaves the device usable.
        let failed = with_gpu_state(0, |s| {
            s.ctx
                .default_stream()
                .alloc_zeros::<u8>(total * 2)
                .map(drop)
                .map_err(err)
        });
        assert!(failed.is_err());
        drop(hog);
        stream.synchronize().unwrap();
        let sum = reduce_f32_scalar(&[1.0, 2.0, 3.0], ReductionKind::Sum, 0).unwrap();
        assert_eq!(sum.sum_scalar, Some(6.0));
    }
}
