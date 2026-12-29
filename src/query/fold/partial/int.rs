//! Sequential partial-axis fold for integer dtypes (promoted to `f64` accumulators).

use super::fields::{partial_arg_fields, partial_fields};
use crate::query::{
    dispatch,
    fold::{
        fold_policy, partial_geometry, reduction,
        shared::{self, FoldPreviewBuffer},
    },
    materialize::int::IntVisit,
    types::{OperationPreviewFields, ReadPlan, TetError, fold_keeps_element},
};
use crate::utils::dtype::ElementDtype;

/// Store `v` in the dataset's native preview buffer (values came from that same type).
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn store_preview(preview: &mut FoldPreviewBuffer, li: usize, v: f64) {
    let _ = match preview {
        FoldPreviewBuffer::I32(buf) => buf.get_mut(li).map(|slot| *slot = v as i32),
        FoldPreviewBuffer::I64(buf) => buf.get_mut(li).map(|slot| *slot = v as i64),
        FoldPreviewBuffer::U8(buf) => buf.get_mut(li).map(|slot| *slot = v as u8),
        FoldPreviewBuffer::U16(buf) => buf.get_mut(li).map(|slot| *slot = v as u16),
        FoldPreviewBuffer::I16(buf) => buf.get_mut(li).map(|slot| *slot = v as i16),
        FoldPreviewBuffer::U32(buf) => buf.get_mut(li).map(|slot| *slot = v as u32),
        FoldPreviewBuffer::U64(buf) => buf.get_mut(li).map(|slot| *slot = v as u64),
        FoldPreviewBuffer::F32(_) | FoldPreviewBuffer::F64(_) | FoldPreviewBuffer::F16(_) => None,
    };
}

struct PromotedPartialRunCtx<'a> {
    mmap: &'a [u8],
    plan: &'a ReadPlan,
    kind: reduction::ReductionKind,
    layout: &'a partial_geometry::PartialAxisLayout,
    shape: &'a [u64],
    n: usize,
    visit: IntVisit,
    preview: &'a mut FoldPreviewBuffer,
    saw_any: &'a mut bool,
    total_bytes: &'a mut u64,
    sequential_io: bool,
}

/// Stream a **partial-axis** reduction (integers promoted to `f64` accumulators).
pub(crate) fn fold_read_plan_partial_operation_int(
    mmap: &[u8],
    plan: &ReadPlan,
    max_preview: usize,
    kind: reduction::ReductionKind,
    axis_labels: &[String],
    dtype: ElementDtype,
    policy: &fold_policy::FoldIoPolicy,
) -> Result<shared::FoldPlanOutcome, TetError> {
    let n = plan.logical_element_count;
    let preview_cap = max_preview.min(n);
    let (visit, mut preview) = match dtype {
        ElementDtype::I32 => (IntVisit::I32, FoldPreviewBuffer::I32(vec![0; preview_cap])),
        ElementDtype::I64 => (IntVisit::I64, FoldPreviewBuffer::I64(vec![0; preview_cap])),
        ElementDtype::U8 => (IntVisit::U8, FoldPreviewBuffer::U8(vec![0; preview_cap])),
        ElementDtype::U16 => (IntVisit::U16, FoldPreviewBuffer::U16(vec![0; preview_cap])),
        ElementDtype::I16 => (IntVisit::I16, FoldPreviewBuffer::I16(vec![0; preview_cap])),
        ElementDtype::U32 => (IntVisit::U32, FoldPreviewBuffer::U32(vec![0; preview_cap])),
        ElementDtype::U64 => (IntVisit::U64, FoldPreviewBuffer::U64(vec![0; preview_cap])),
        ElementDtype::F16 => {
            return Err(TetError::Validation(
                "partial-axis fold on f16 is not supported".into(),
            ));
        }
        _ => {
            return Err(TetError::Validation(
                "integer partial fold requires i32, i64, u8, u16, i16, u32, or u64 dtype".into(),
            ));
        }
    };
    let layout = partial_geometry::partial_axis_layout(plan, axis_labels)?;
    let mut saw_any = plan.is_filtered();
    let mut total_bytes_read_from_disk: u64 = 0;
    let operation = run_partial_promoted(PromotedPartialRunCtx {
        mmap,
        plan,
        kind,
        layout: &layout,
        shape: &plan.logical_selection_shape,
        n,
        visit,
        preview: &mut preview,
        saw_any: &mut saw_any,
        total_bytes: &mut total_bytes_read_from_disk,
        sequential_io: policy.sequential_io,
    })?;
    if !saw_any {
        return Err(TetError::Validation(
            "operation requires at least one decoded value from the read plan".into(),
        ));
    }
    Ok(shared::build_fold_plan_outcome_typed(
        preview,
        max_preview,
        n,
        total_bytes_read_from_disk,
        operation,
    ))
}

fn run_partial_promoted(
    ctx: PromotedPartialRunCtx<'_>,
) -> Result<OperationPreviewFields, TetError> {
    let PromotedPartialRunCtx {
        mmap,
        plan,
        kind,
        layout,
        shape,
        n,
        visit,
        preview,
        saw_any,
        total_bytes,
        sequential_io,
    } = ctx;
    let chunk_order = fold_policy::chunk_indices_for_fold(plan, sequential_io);
    match kind {
        reduction::ReductionKind::ArgMin | reduction::ReductionKind::ArgMax => {
            let mut cells = vec![reduction::ArgIndexAccum::default(); layout.out_len];
            for i in chunk_order {
                let c = &plan.chunks[i];
                let chunk_bytes = visit.visit_chunk_as_f64(mmap, plan, c, |li, v| {
                    *saw_any = true;
                    store_preview(preview, li, v);
                    if !fold_keeps_element(plan, li, v) {
                        return Ok(());
                    }
                    let (oi, fi) = partial_geometry::reduced_cell_index(li, shape, layout)?;
                    cells[oi].push_f64(fi, v, kind);
                    Ok(())
                })?;
                dispatch::accumulate_chunk_read_bytes(total_bytes, chunk_bytes)?;
            }
            Ok(partial_arg_fields(kind, n, &layout.out_shape, &cells))
        }
        _ => {
            let mut cells = vec![reduction::ValueAccum::default(); layout.out_len];
            for i in chunk_order {
                let c = &plan.chunks[i];
                let chunk_bytes = visit.visit_chunk_as_f64(mmap, plan, c, |li, v| {
                    *saw_any = true;
                    store_preview(preview, li, v);
                    if !fold_keeps_element(plan, li, v) {
                        return Ok(());
                    }
                    let (oi, _) = partial_geometry::reduced_cell_index(li, shape, layout)?;
                    cells[oi].push_kind(v, kind);
                    Ok(())
                })?;
                dispatch::accumulate_chunk_read_bytes(total_bytes, chunk_bytes)?;
            }
            let reduced: Vec<f64> = cells.iter().map(|c| c.finish_f64(kind)).collect();
            Ok(partial_fields(kind, n, &layout.out_shape, &reduced, &cells))
        }
    }
}
