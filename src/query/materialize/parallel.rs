//! Parallel chunk decode + scatter (Rayon).

use std::sync::atomic::{AtomicU64, Ordering};

use rayon::prelude::*;

use crate::query::types::{ReadPlan, TetError};

use super::int::{
    materialize_read_plan_i16_le_core, materialize_read_plan_i32_le_core,
    materialize_read_plan_i64_le_core, materialize_read_plan_u8_le_core,
    materialize_read_plan_u16_le_core,
};
use super::{
    MaterializeReadPlanF32IntoOutcome, materialize_read_plan_f32_le_core,
    materialize_read_plan_f32_le_into_core, materialize_read_plan_f64_le_core,
    validate_read_plan_geometry,
};
use crate::query::decode::chunk_decode::{scatter_chunk_into, scatter_chunk_into_option};
use crate::query::decode::scatter_sink::{DisjointBuffer, validate_disjoint_chunks};
use crate::query::types::PlannedChunkIo;

/// Decode every planned chunk concurrently into its own cells of `out`.
fn scatter_fill_parallel<T, S>(plan: &ReadPlan, out: &mut [T], scatter: S) -> Result<u64, TetError>
where
    T: Copy + Send,
    S: Fn(&PlannedChunkIo, DisjointBuffer<'_, T>) -> Result<u64, TetError> + Sync,
{
    validate_read_plan_geometry(plan, out.len())?;
    if plan.chunks.is_empty() {
        return Ok(0);
    }
    // SAFETY: each chunk of `plan` is visited once, and `scatter` writes only the
    // indices its chunk visitor yields.
    let out = unsafe { DisjointBuffer::new(plan, out)? };
    let total_bytes = AtomicU64::new(0);
    plan.chunks.par_iter().try_for_each(|c| {
        let n = scatter(c, out)?;
        total_bytes.fetch_add(n, Ordering::Relaxed);
        Ok::<(), TetError>(())
    })?;
    Ok(total_bytes.load(Ordering::Relaxed))
}

pub(crate) fn materialize_scatter_fill_parallel(
    mmap: &[u8],
    plan: &ReadPlan,
    out: &mut [f32],
) -> Result<u64, TetError> {
    scatter_fill_parallel(plan, out, |c, out| {
        scatter_chunk_into::<f32>(mmap, plan, c, out)
    })
}

/// Like [`crate::query::materialize::materialize_read_plan_f32_le`], but decodes planned chunks in parallel.
///
/// # Errors
///
/// Same failure modes as [`crate::query::materialize::materialize_read_plan_f32_le`].
/// Also fails, before decoding, when two planned chunks cover the same cells.
pub fn materialize_read_plan_f32_le_parallel(
    mmap: &[u8],
    plan: &ReadPlan,
    max_elements: Option<usize>,
) -> Result<(Vec<f32>, bool, u64), TetError> {
    materialize_read_plan_f32_le_core(mmap, plan, max_elements, materialize_scatter_fill_parallel)
}

/// Like [`crate::query::materialize::materialize_read_plan_f32_le_into`], but decodes planned chunks in parallel.
///
/// # Errors
///
/// Same failure modes as [`crate::query::materialize::materialize_read_plan_f32_le_into`].
/// Also fails, before writing to `dst`, when two planned chunks cover the same cells.
pub fn materialize_read_plan_f32_le_into_parallel(
    mmap: &[u8],
    plan: &ReadPlan,
    max_elements: Option<usize>,
    dst: &mut [f32],
) -> Result<MaterializeReadPlanF32IntoOutcome, TetError> {
    // The core fills `dst` for filtered plans before it calls the scatter function.
    if plan.is_filtered() && !matches!(max_elements, Some(0)) {
        validate_disjoint_chunks(plan)?;
    }
    materialize_read_plan_f32_le_into_core(
        mmap,
        plan,
        max_elements,
        dst,
        materialize_scatter_fill_parallel,
    )
}

pub(crate) fn materialize_scatter_fill_parallel_f64(
    mmap: &[u8],
    plan: &ReadPlan,
    out: &mut [f64],
) -> Result<u64, TetError> {
    scatter_fill_parallel(plan, out, |c, out| {
        scatter_chunk_into::<f64>(mmap, plan, c, out)
    })
}

/// Like [`crate::query::materialize::materialize_read_plan_f64_le`], but decodes planned chunks in parallel.
pub fn materialize_read_plan_f64_le_parallel(
    mmap: &[u8],
    plan: &ReadPlan,
    max_elements: Option<usize>,
) -> Result<(Vec<f64>, bool, u64), TetError> {
    materialize_read_plan_f64_le_core(
        mmap,
        plan,
        max_elements,
        materialize_scatter_fill_parallel_f64,
    )
}

pub(crate) fn materialize_scatter_fill_parallel_i32(
    mmap: &[u8],
    plan: &ReadPlan,
    out: &mut [Option<i32>],
) -> Result<u64, TetError> {
    scatter_fill_parallel(plan, out, |c, out| {
        scatter_chunk_into_option::<i32>(mmap, plan, c, out)
    })
}

pub(crate) fn materialize_scatter_fill_parallel_i64(
    mmap: &[u8],
    plan: &ReadPlan,
    out: &mut [Option<i64>],
) -> Result<u64, TetError> {
    scatter_fill_parallel(plan, out, |c, out| {
        scatter_chunk_into_option::<i64>(mmap, plan, c, out)
    })
}

/// Like [`crate::query::materialize::materialize_read_plan_i32_le`], but decodes planned chunks in parallel.
///
/// # Errors
///
/// Same failure modes as [`crate::query::materialize::materialize_read_plan_i32_le`].
/// Also fails, before decoding, when two planned chunks cover the same cells.
pub fn materialize_read_plan_i32_le_parallel(
    mmap: &[u8],
    plan: &ReadPlan,
    max_elements: Option<usize>,
) -> Result<(Vec<i32>, bool, u64), TetError> {
    materialize_read_plan_i32_le_core(
        mmap,
        plan,
        max_elements,
        materialize_scatter_fill_parallel_i32,
    )
}

/// Like [`crate::query::materialize::materialize_read_plan_i64_le`], but decodes planned chunks in parallel.
///
/// # Errors
///
/// Same failure modes as [`crate::query::materialize::materialize_read_plan_i64_le`].
/// Also fails, before decoding, when two planned chunks cover the same cells.
pub fn materialize_read_plan_i64_le_parallel(
    mmap: &[u8],
    plan: &ReadPlan,
    max_elements: Option<usize>,
) -> Result<(Vec<i64>, bool, u64), TetError> {
    materialize_read_plan_i64_le_core(
        mmap,
        plan,
        max_elements,
        materialize_scatter_fill_parallel_i64,
    )
}

pub(crate) fn materialize_scatter_fill_parallel_u8(
    mmap: &[u8],
    plan: &ReadPlan,
    out: &mut [Option<u8>],
) -> Result<u64, TetError> {
    scatter_fill_parallel(plan, out, |c, out| {
        scatter_chunk_into_option::<u8>(mmap, plan, c, out)
    })
}

/// Like [`crate::query::materialize::materialize_read_plan_u8_le`], but decodes planned chunks in parallel.
pub fn materialize_read_plan_u8_le_parallel(
    mmap: &[u8],
    plan: &ReadPlan,
    max_elements: Option<usize>,
) -> Result<(Vec<u8>, bool, u64), TetError> {
    materialize_read_plan_u8_le_core(
        mmap,
        plan,
        max_elements,
        materialize_scatter_fill_parallel_u8,
    )
}

pub(crate) fn materialize_scatter_fill_parallel_u16(
    mmap: &[u8],
    plan: &ReadPlan,
    out: &mut [Option<u16>],
) -> Result<u64, TetError> {
    scatter_fill_parallel(plan, out, |c, out| {
        scatter_chunk_into_option::<u16>(mmap, plan, c, out)
    })
}

/// Like [`crate::query::materialize::materialize_read_plan_u16_le`], but decodes planned chunks in parallel.
pub fn materialize_read_plan_u16_le_parallel(
    mmap: &[u8],
    plan: &ReadPlan,
    max_elements: Option<usize>,
) -> Result<(Vec<u16>, bool, u64), TetError> {
    materialize_read_plan_u16_le_core(
        mmap,
        plan,
        max_elements,
        materialize_scatter_fill_parallel_u16,
    )
}

pub(crate) fn materialize_scatter_fill_parallel_i16(
    mmap: &[u8],
    plan: &ReadPlan,
    out: &mut [Option<i16>],
) -> Result<u64, TetError> {
    scatter_fill_parallel(plan, out, |c, out| {
        scatter_chunk_into_option::<i16>(mmap, plan, c, out)
    })
}

/// Like [`crate::query::materialize::materialize_read_plan_i16_le`], but decodes planned chunks in parallel.
pub fn materialize_read_plan_i16_le_parallel(
    mmap: &[u8],
    plan: &ReadPlan,
    max_elements: Option<usize>,
) -> Result<(Vec<i16>, bool, u64), TetError> {
    materialize_read_plan_i16_le_core(
        mmap,
        plan,
        max_elements,
        materialize_scatter_fill_parallel_i16,
    )
}

pub(crate) fn materialize_scatter_fill_parallel_u32(
    mmap: &[u8],
    plan: &ReadPlan,
    out: &mut [Option<u32>],
) -> Result<u64, TetError> {
    scatter_fill_parallel(plan, out, |c, out| {
        scatter_chunk_into_option::<u32>(mmap, plan, c, out)
    })
}

pub fn materialize_read_plan_u32_le_parallel(
    mmap: &[u8],
    plan: &ReadPlan,
    max_elements: Option<usize>,
) -> Result<(Vec<u32>, bool, u64), TetError> {
    crate::query::materialize::int::materialize_read_plan_u32_le_core(
        mmap,
        plan,
        max_elements,
        materialize_scatter_fill_parallel_u32,
    )
}

pub(crate) fn materialize_scatter_fill_parallel_u64(
    mmap: &[u8],
    plan: &ReadPlan,
    out: &mut [Option<u64>],
) -> Result<u64, TetError> {
    scatter_fill_parallel(plan, out, |c, out| {
        scatter_chunk_into_option::<u64>(mmap, plan, c, out)
    })
}

pub fn materialize_read_plan_u64_le_parallel(
    mmap: &[u8],
    plan: &ReadPlan,
    max_elements: Option<usize>,
) -> Result<(Vec<u64>, bool, u64), TetError> {
    crate::query::materialize::int::materialize_read_plan_u64_le_core(
        mmap,
        plan,
        max_elements,
        materialize_scatter_fill_parallel_u64,
    )
}

pub(crate) fn materialize_scatter_fill_parallel_f16(
    mmap: &[u8],
    plan: &ReadPlan,
    out: &mut [half::f16],
) -> Result<u64, TetError> {
    scatter_fill_parallel(plan, out, |c, out| {
        scatter_chunk_into::<half::f16>(mmap, plan, c, out)
    })
}

pub fn materialize_read_plan_f16_le_parallel(
    mmap: &[u8],
    plan: &ReadPlan,
    max_elements: Option<usize>,
) -> Result<(Vec<half::f16>, bool, u64), TetError> {
    super::float::materialize_read_plan_f16_le_core(
        mmap,
        plan,
        max_elements,
        materialize_scatter_fill_parallel_f16,
    )
}
