//! Parallel scalar (full-selection) fold over planned chunks.

use rayon::prelude::*;

use super::merge::{ScalarChunkWork, merge_scalar_chunks, sum_chunk_bytes};
use super::preview::{ParallelPreview, allocate_preview};
use super::workers::with_fold_workers;
use crate::query::decode;
use crate::query::fold::{reduction, shared};
use crate::query::materialize::int::IntVisit;
use crate::query::types::{ReadPlan, TetError, fold_keeps_element};
use crate::utils::dtype::ElementDtype;

#[derive(Copy, Clone)]
enum ScalarFoldVisit {
    F32,
    F64,
    F16,
    Int(IntVisit),
}

struct ScalarFoldChunkCtx<'a> {
    kind: reduction::ReductionKind,
    value: &'a mut reduction::ValueAccum,
    arg: &'a mut reduction::ArgIndexAccum,
    preview: ParallelPreview<'a>,
}

impl ScalarFoldVisit {
    fn fold_chunk(
        self,
        mmap: &[u8],
        plan: &ReadPlan,
        c: &crate::query::types::PlannedChunkIo,
        ctx: &mut ScalarFoldChunkCtx<'_>,
    ) -> Result<u64, TetError> {
        match self {
            Self::F32 => decode::chunk_decode::fold_planned_chunk_elem::<f32>(
                mmap,
                plan,
                c,
                ctx.kind,
                ctx.value,
                ctx.arg,
                ctx.preview.f32_cells(),
            ),
            Self::F64 => decode::chunk_decode::fold_planned_chunk_elem::<f64>(
                mmap,
                plan,
                c,
                ctx.kind,
                ctx.value,
                ctx.arg,
                ctx.preview.f64_cells(),
            ),
            Self::F16 | Self::Int(_) => self.visit_chunk(mmap, plan, c, |li, val| {
                ctx.preview.write(li, val);
                if !fold_keeps_element(plan, li, val) {
                    return Ok(());
                }
                match ctx.kind {
                    reduction::ReductionKind::ArgMin | reduction::ReductionKind::ArgMax => {
                        self.push_arg(ctx.arg, li, val, ctx.kind);
                    }
                    _ => ctx.value.push_kind(val, ctx.kind),
                }
                Ok(())
            }),
        }
    }

    fn visit_chunk<F>(
        self,
        mmap: &[u8],
        plan: &ReadPlan,
        c: &crate::query::types::PlannedChunkIo,
        mut visit: F,
    ) -> Result<u64, TetError>
    where
        F: FnMut(usize, f64) -> Result<(), TetError>,
    {
        match self {
            Self::F32 => decode::chunk_decode::visit_planned_chunk(mmap, plan, c, |li, v| {
                visit(li, f64::from(v))
            }),
            Self::F64 => decode::chunk_decode::visit_planned_chunk_f64(mmap, plan, c, visit),
            Self::F16 => decode::chunk_decode::visit_planned_chunk_f16(mmap, plan, c, |li, v| {
                visit(li, f64::from(v))
            }),
            Self::Int(v) => v.visit_chunk_as_f64(mmap, plan, c, visit),
        }
    }

    fn push_arg(
        self,
        acc: &mut reduction::ArgIndexAccum,
        li: usize,
        v: f64,
        kind: reduction::ReductionKind,
    ) {
        match self {
            Self::F32 => acc.push(li as u64, v as f32, kind),
            Self::F64 | Self::F16 | Self::Int(_) => acc.push_f64(li as u64, v, kind),
        }
    }
}

fn parallel_scalar_fold_chunks(
    mmap: &[u8],
    plan: &ReadPlan,
    kind: reduction::ReductionKind,
    visit: ScalarFoldVisit,
    preview: ParallelPreview<'_>,
    workers: Option<usize>,
) -> Result<Vec<ScalarChunkWork>, TetError> {
    with_fold_workers(workers, || {
        plan.chunks
            .par_iter()
            .map(|c| {
                let mut value = reduction::ValueAccum::default();
                let mut arg = reduction::ArgIndexAccum::default();
                let mut ctx = ScalarFoldChunkCtx {
                    kind,
                    value: &mut value,
                    arg: &mut arg,
                    preview,
                };
                let bytes = visit.fold_chunk(mmap, plan, c, &mut ctx)?;
                Ok(ScalarChunkWork { bytes, value, arg })
            })
            .collect::<Result<Vec<_>, TetError>>()
    })
}

fn fold_read_plan_scalar_parallel(
    mmap: &[u8],
    plan: &ReadPlan,
    max_preview: usize,
    kind: reduction::ReductionKind,
    visit: ScalarFoldVisit,
    dtype: ElementDtype,
    workers: Option<usize>,
) -> Result<shared::FoldPlanOutcome, TetError> {
    let n = plan.logical_element_count;
    let mut preview = allocate_preview(dtype, max_preview.min(n));
    // SAFETY: each chunk of `plan` is visited once, and workers write only the
    // indices its chunk visitor yields.
    let shared_preview = unsafe { ParallelPreview::new(plan, &mut preview)? };
    let parts = parallel_scalar_fold_chunks(mmap, plan, kind, visit, shared_preview, workers)?;
    let total_bytes_read_from_disk = sum_chunk_bytes(parts.iter().map(|p| p.bytes))?;
    let operation = merge_scalar_chunks(
        &parts,
        kind,
        n,
        plan.cell_filter.is_some() || plan.label_eq.is_some(),
    )?;
    Ok(shared::build_fold_plan_outcome_typed(
        preview,
        max_preview,
        n,
        total_bytes_read_from_disk,
        operation,
    ))
}

/// Parallel scalar fold over `f32` planned chunks.
pub(crate) fn fold_read_plan_scalar_operation_parallel(
    mmap: &[u8],
    plan: &ReadPlan,
    max_f32: usize,
    kind: reduction::ReductionKind,
    workers: Option<usize>,
) -> Result<shared::FoldPlanOutcome, TetError> {
    fold_read_plan_scalar_parallel(
        mmap,
        plan,
        max_f32,
        kind,
        ScalarFoldVisit::F32,
        ElementDtype::F32,
        workers,
    )
}

/// Parallel scalar fold over `f64` planned chunks.
pub(crate) fn fold_read_plan_scalar_operation_f64_parallel(
    mmap: &[u8],
    plan: &ReadPlan,
    max_preview: usize,
    kind: reduction::ReductionKind,
    workers: Option<usize>,
) -> Result<shared::FoldPlanOutcome, TetError> {
    fold_read_plan_scalar_parallel(
        mmap,
        plan,
        max_preview,
        kind,
        ScalarFoldVisit::F64,
        ElementDtype::F64,
        workers,
    )
}

/// Parallel scalar fold over `f16` planned chunks.
pub(crate) fn fold_read_plan_scalar_operation_f16_parallel(
    mmap: &[u8],
    plan: &ReadPlan,
    max_preview: usize,
    kind: reduction::ReductionKind,
    workers: Option<usize>,
) -> Result<shared::FoldPlanOutcome, TetError> {
    fold_read_plan_scalar_parallel(
        mmap,
        plan,
        max_preview,
        kind,
        ScalarFoldVisit::F16,
        ElementDtype::F16,
        workers,
    )
}

/// Parallel scalar fold for `i32` / `i64` (promoted to `f64` accumulators).
pub(crate) fn fold_read_plan_scalar_operation_int_parallel(
    mmap: &[u8],
    plan: &ReadPlan,
    max_preview: usize,
    kind: reduction::ReductionKind,
    dtype: ElementDtype,
    workers: Option<usize>,
) -> Result<shared::FoldPlanOutcome, TetError> {
    let visit = match dtype {
        ElementDtype::I32 => ScalarFoldVisit::Int(IntVisit::I32),
        ElementDtype::I64 => ScalarFoldVisit::Int(IntVisit::I64),
        ElementDtype::U8 => ScalarFoldVisit::Int(IntVisit::U8),
        ElementDtype::U16 => ScalarFoldVisit::Int(IntVisit::U16),
        ElementDtype::I16 => ScalarFoldVisit::Int(IntVisit::I16),
        ElementDtype::U32 => ScalarFoldVisit::Int(IntVisit::U32),
        ElementDtype::U64 => ScalarFoldVisit::Int(IntVisit::U64),
        _ => {
            return Err(TetError::Validation(
                "integer fold requires i32, i64, u8, u16, i16, u32, or u64 dtype".into(),
            ));
        }
    };
    fold_read_plan_scalar_parallel(mmap, plan, max_preview, kind, visit, dtype, workers)
}
