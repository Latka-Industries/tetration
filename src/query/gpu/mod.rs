//! Phase 10: optional device scalar reductions after host decode.
//!
//! - **10b** `tetration-gpu` — CUDA (`cuda` / `cuda:multi` / `auto` on NVIDIA)
//! - **10c** `tetration-metal` — Metal (`metal` / `auto` on macOS)
//! - **10d** `tetration-rocm` — native HIP (`rocm` on AMD Linux)

#[cfg(all(feature = "tetration-gpu", feature = "tetration-rocm"))]
compile_error!("enable only one of `tetration-gpu` or `tetration-rocm` per build");

mod scalar_fold;

#[cfg(any(
    feature = "tetration-gpu",
    feature = "tetration-rocm",
    feature = "tetration-metal"
))]
mod host;

#[cfg(any(
    feature = "tetration-gpu",
    feature = "tetration-rocm",
    feature = "tetration-metal"
))]
pub(crate) mod streaming_fold;

#[cfg(any(feature = "tetration-gpu", feature = "tetration-rocm"))]
pub(crate) mod multi;

#[cfg(any(feature = "tetration-gpu", feature = "tetration-rocm"))]
mod kernels;

#[cfg(feature = "tetration-gpu")]
pub(crate) mod cuda;

#[cfg(feature = "tetration-rocm")]
mod rocm;

#[cfg(all(feature = "tetration-metal", target_os = "macos"))]
mod metal;

use crate::query::device::DeviceRoute;
use crate::query::fold::FoldPlanOutcome;
use crate::query::fold::reduction::ReductionKind;
use crate::query::types::ReadPlan;
use crate::utils::dtype::ElementDtype;

/// Host decode + device reduce when [`DeviceRoute::gpu_reduce`] is set.
pub(crate) fn try_scalar_gpu_fold(
    mmap: &[u8],
    plan: &ReadPlan,
    max_preview: usize,
    kind: ReductionKind,
    route: DeviceRoute,
    dtype: ElementDtype,
) -> Result<(FoldPlanOutcome, DeviceRoute), &'static str> {
    if !route.gpu_reduce {
        return Err("gpu_not_requested");
    }
    if !crate::query::device::gpu_supports_scalar_kind(kind) {
        return Err("gpu_unsupported_op");
    }
    if !matches!(dtype, ElementDtype::F32 | ElementDtype::F16) {
        return Err("gpu_unsupported_dtype");
    }
    let f16_input = dtype == ElementDtype::F16;
    let (mut out, used) = dispatch(mmap, plan, max_preview, kind, route, f16_input)?;
    if f16_input {
        restore_f16_preview(&mut out);
    }
    Ok((out, used))
}

/// Backends work in `f32`; report `f16` previews in the field the CPU path uses.
pub(crate) fn restore_f16_preview(out: &mut FoldPlanOutcome) {
    out.f16_preview = out.f32_preview.drain(..).map(half::f16::from_f32).collect();
    out.f16_preview_truncated = std::mem::take(&mut out.f32_preview_truncated);
}

fn dispatch(
    mmap: &[u8],
    plan: &ReadPlan,
    max_preview: usize,
    kind: ReductionKind,
    route: DeviceRoute,
    f16_input: bool,
) -> Result<(FoldPlanOutcome, DeviceRoute), &'static str> {
    match route.used {
        #[cfg(all(feature = "tetration-metal", target_os = "macos"))]
        "metal" => {
            return scalar_fold::try_scalar_f32_fold_metal(
                mmap,
                plan,
                max_preview,
                kind,
                route,
                f16_input,
            );
        }
        #[cfg(feature = "tetration-gpu")]
        "cuda" | "cuda:multi" => {
            return scalar_fold::try_scalar_f32_fold_cuda(
                mmap,
                plan,
                max_preview,
                kind,
                route,
                f16_input,
            );
        }
        #[cfg(feature = "tetration-rocm")]
        "rocm" | "rocm:multi" => {
            return scalar_fold::try_scalar_f32_fold_rocm(
                mmap,
                plan,
                max_preview,
                kind,
                route,
                f16_input,
            );
        }
        _ => {}
    }

    let _ = (mmap, plan, max_preview, kind, route, f16_input);
    Err("gpu_feature_disabled")
}

/// Fraction of reported device memory allowed for one H2D buffer (rest for driver + scratch).
#[cfg(any(
    feature = "tetration-gpu",
    feature = "tetration-rocm",
    feature = "tetration-metal"
))]
pub(crate) const GPU_VRAM_BUFFER_FRACTION: f64 = 0.85;
