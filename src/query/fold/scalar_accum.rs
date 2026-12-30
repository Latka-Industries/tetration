//! Float scalar and partial folds that keep [`ValueAccum`] cells.
//!
//! Transform pass 1 finishes paired statistics from one walk of the selection.

use crate::query::decode::chunk_decode::{
    BufferedChunk, BufferedFold, fold_planned_chunk_f32, fold_planned_chunk_f64,
};
use crate::query::decode::{chunk_decode, indexing};
use crate::query::dispatch::accumulate_chunk_read_bytes;
use crate::query::fold::fold_policy::{self, FoldIoPolicy};
use crate::query::fold::linear_scan;
use crate::query::fold::parallel::{self, use_parallel_fold};
use crate::query::fold::partial_geometry::{self, PartialAxisLayout};
use crate::query::fold::reduction::{ArgIndexAccum, ReductionKind, ValueAccum};
use crate::query::types::{ReadPlan, TetError, fold_keeps_element};
use crate::utils::dtype::ElementDtype;

/// One global accumulator over the planned selection.
pub(crate) fn fold_scalar_float_accum(
    mmap: &[u8],
    plan: &ReadPlan,
    kind: ReductionKind,
    dtype: ElementDtype,
    policy: &FoldIoPolicy,
    tet_path: Option<&std::path::Path>,
) -> Result<(ValueAccum, u64), TetError> {
    if policy.linear_scan {
        return linear_scan::fold_float_linear_accum(mmap, plan, kind, dtype, tet_path);
    }
    let f64_path = matches!(dtype, ElementDtype::F64);
    if use_parallel_fold(plan, policy) {
        return parallel::fold_scalar_float_accum_parallel(
            mmap,
            plan,
            kind,
            f64_path,
            policy.fold_workers,
        );
    }
    fold_scalar_float_accum_sequential(mmap, plan, kind, f64_path, policy.sequential_io)
}

fn fold_scalar_float_accum_sequential(
    mmap: &[u8],
    plan: &ReadPlan,
    kind: ReductionKind,
    f64_path: bool,
    sequential_io: bool,
) -> Result<(ValueAccum, u64), TetError> {
    let mut acc = ValueAccum::default();
    let mut arg = ArgIndexAccum::default();
    let mut reader = BufferedFold::open(mmap, plan, kind);
    let mut preview_f32: [f32; 0] = [];
    let mut preview_f64: [f64; 0] = [];
    let mut total = 0u64;
    for i in fold_policy::chunk_indices_for_fold(plan, sequential_io) {
        let c = &plan.chunks[i];
        let chunk_bytes = if f64_path {
            let buffered = match reader.as_mut() {
                Some(r) => BufferedChunk::new::<f64>(mmap, plan, c)?.map(|b| (r, b)),
                None => None,
            };
            match buffered {
                Some((r, b)) => r.fold::<f64>(b, kind, &mut acc, &mut preview_f64[..])?,
                None => fold_planned_chunk_f64(
                    mmap,
                    plan,
                    c,
                    kind,
                    &mut acc,
                    &mut arg,
                    &mut preview_f64[..],
                )?,
            }
        } else {
            let buffered = match reader.as_mut() {
                Some(r) => BufferedChunk::new::<f32>(mmap, plan, c)?.map(|b| (r, b)),
                None => None,
            };
            match buffered {
                Some((r, b)) => r.fold::<f32>(b, kind, &mut acc, &mut preview_f32[..])?,
                None => fold_planned_chunk_f32(
                    mmap,
                    plan,
                    c,
                    kind,
                    &mut acc,
                    &mut arg,
                    &mut preview_f32[..],
                )?,
            }
        };
        accumulate_chunk_read_bytes(&mut total, chunk_bytes)?;
    }
    if acc.is_empty() && !plan.is_filtered() {
        return Err(TetError::Validation(
            "operation requires at least one decoded value from the read plan".into(),
        ));
    }
    Ok((acc, total))
}

/// One accumulator per reduced cell.
pub(crate) fn fold_partial_float_accums(
    mmap: &[u8],
    plan: &ReadPlan,
    kind: ReductionKind,
    axes: &[String],
    dtype: ElementDtype,
    policy: &FoldIoPolicy,
) -> Result<(Vec<ValueAccum>, u64), TetError> {
    let f64_path = matches!(dtype, ElementDtype::F64);
    if use_parallel_fold(plan, policy) {
        return parallel::fold_partial_float_accums_parallel(
            mmap,
            plan,
            kind,
            axes,
            f64_path,
            policy.fold_workers,
        );
    }
    let layout = partial_geometry::partial_axis_layout(plan, axes)?;
    fold_partial_float_accums_sequential(mmap, plan, kind, &layout, f64_path, policy.sequential_io)
}

fn fold_partial_float_accums_sequential(
    mmap: &[u8],
    plan: &ReadPlan,
    kind: ReductionKind,
    layout: &PartialAxisLayout,
    f64_path: bool,
    sequential_io: bool,
) -> Result<(Vec<ValueAccum>, u64), TetError> {
    let shape = &plan.logical_selection_shape;
    let mut cells = vec![ValueAccum::default(); layout.out_len];
    let mut dummy_arg = ArgIndexAccum::default();
    let mut preview_f32: [f32; 0] = [];
    let mut preview_f64: [f64; 0] = [];
    let mut saw_any = plan.is_filtered();
    let mut total = 0u64;
    for i in fold_policy::chunk_indices_for_fold(plan, sequential_io) {
        let c = &plan.chunks[i];
        if let Some(oi) = partial_geometry::chunk_single_reduced_index(plan, layout, c)? {
            let chunk_bytes = if f64_path {
                fold_planned_chunk_f64(
                    mmap,
                    plan,
                    c,
                    kind,
                    &mut cells[oi],
                    &mut dummy_arg,
                    &mut preview_f64[..],
                )?
            } else {
                fold_planned_chunk_f32(
                    mmap,
                    plan,
                    c,
                    kind,
                    &mut cells[oi],
                    &mut dummy_arg,
                    &mut preview_f32[..],
                )?
            };
            saw_any = true;
            accumulate_chunk_read_bytes(&mut total, chunk_bytes)?;
            continue;
        }
        let chunk_bytes = if f64_path {
            chunk_decode::visit_planned_chunk_f64(mmap, plan, c, |li, v| {
                saw_any = true;
                if !fold_keeps_element(plan, li, v) {
                    return Ok(());
                }
                let coords = indexing::coords_from_linear_row_major(li, shape)?;
                let oi = layout.reduced_index(&coords)?;
                cells[oi].push_kind(v, kind);
                Ok(())
            })?
        } else {
            chunk_decode::visit_planned_chunk(mmap, plan, c, |li, v| {
                saw_any = true;
                let v = f64::from(v);
                if !fold_keeps_element(plan, li, v) {
                    return Ok(());
                }
                let coords = indexing::coords_from_linear_row_major(li, shape)?;
                let oi = layout.reduced_index(&coords)?;
                cells[oi].push_kind(v, kind);
                Ok(())
            })?
        };
        accumulate_chunk_read_bytes(&mut total, chunk_bytes)?;
    }
    if !saw_any {
        return Err(TetError::Validation(
            "operation requires at least one decoded value from the read plan".into(),
        ));
    }
    Ok((cells, total))
}
