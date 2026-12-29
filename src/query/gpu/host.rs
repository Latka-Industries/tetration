//! Shared host-side API for optional GPU scalar reductions.
//!
//! Backends (CUDA / ROCm / Metal) implement [`GpuScalarReduce`]. Streaming and
//! dense scalar folds dispatch through that trait instead of matching on each
//! backend at every call site.

use crate::query::fold::reduction::{ReductionKind, ScalarReductionResult, ValueAccum};

/// Host entry points shared by CUDA, ROCm, and Metal scalar folds.
pub(crate) trait GpuScalarReduce {
    /// Refuse when `logical_bytes` would exceed the device buffer budget.
    fn vram_check(&self, logical_bytes: usize) -> Result<(), &'static str>;

    /// Dense `f32` scalar reduction on device (kind must be GPU-supported).
    fn reduce_f32_scalar(
        &self,
        vals: &[f32],
        kind: ReductionKind,
    ) -> Result<ScalarReductionResult, &'static str>;

    /// [`Self::reduce_f32_scalar`], except that NaN, infinity, and f32 overflow are
    /// reduced on the host, where they follow the CPU rules.
    fn reduce_guarded(
        &self,
        vals: &[f32],
        kind: ReductionKind,
    ) -> Result<ScalarReductionResult, &'static str> {
        if matches!(
            kind,
            ReductionKind::Count | ReductionKind::Var | ReductionKind::Std
        ) {
            return self.reduce_f32_scalar(vals, kind);
        }
        if vals.iter().fold(true, |ok, v| ok & v.is_finite()) {
            let out = self.reduce_f32_scalar(vals, kind)?;
            if out.sum_scalar.is_none_or(f64::is_finite) {
                return Ok(out);
            }
        }
        Ok(host_partial(vals, kind))
    }
}

/// Host reduction in the form [`ScalarReductionResult::merge_partial`] expects.
pub(crate) fn host_partial(vals: &[f32], kind: ReductionKind) -> ScalarReductionResult {
    let mut value = ValueAccum::default();
    let merge_kind = if matches!(kind, ReductionKind::Mean) {
        ReductionKind::Sum
    } else {
        kind
    };
    value.push_f32_le_bytes(bytemuck::cast_slice(vals), merge_kind);
    value.finish_scalar(merge_kind).finalize_merged(kind)
}

/// CUDA or HIP device index (`tetration-gpu` / `tetration-rocm` share the cudarc path).
#[cfg(any(feature = "tetration-gpu", feature = "tetration-rocm"))]
#[derive(Debug, Clone, Copy)]
pub(crate) struct CudaDevice(pub usize);

#[cfg(any(feature = "tetration-gpu", feature = "tetration-rocm"))]
impl GpuScalarReduce for CudaDevice {
    fn vram_check(&self, logical_bytes: usize) -> Result<(), &'static str> {
        super::cuda::vram_check(self.0, logical_bytes)
    }

    fn reduce_f32_scalar(
        &self,
        vals: &[f32],
        kind: ReductionKind,
    ) -> Result<ScalarReductionResult, &'static str> {
        super::cuda::reduce_f32_scalar(vals, kind, self.0).map_err(|_| "gpu_runtime_error")
    }
}

#[cfg(feature = "tetration-rocm")]
#[derive(Debug, Clone, Copy)]
pub(crate) struct RocmDevice(pub usize);

#[cfg(feature = "tetration-rocm")]
impl GpuScalarReduce for RocmDevice {
    fn vram_check(&self, logical_bytes: usize) -> Result<(), &'static str> {
        super::rocm::vram_check(self.0, logical_bytes)
    }

    fn reduce_f32_scalar(
        &self,
        vals: &[f32],
        kind: ReductionKind,
    ) -> Result<ScalarReductionResult, &'static str> {
        super::rocm::reduce_f32_scalar(vals, kind, self.0).map_err(|_| "gpu_runtime_error")
    }
}

#[cfg(all(feature = "tetration-metal", target_os = "macos"))]
#[derive(Debug, Clone, Copy)]
pub(crate) struct MetalDevice;

#[cfg(all(feature = "tetration-metal", target_os = "macos"))]
impl GpuScalarReduce for MetalDevice {
    fn vram_check(&self, logical_bytes: usize) -> Result<(), &'static str> {
        super::metal::vram_check(logical_bytes)
    }

    fn reduce_f32_scalar(
        &self,
        vals: &[f32],
        kind: ReductionKind,
    ) -> Result<ScalarReductionResult, &'static str> {
        super::metal::reduce_f32_scalar(vals, kind).map_err(|_| "gpu_runtime_error")
    }
}
