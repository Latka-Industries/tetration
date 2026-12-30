//! Parallel partial-axis fold over planned chunks.
//!
//! Each in-flight chunk keeps accumulators only for the output cells it can reach.
//! Chunks run in bounded batches, so that state grows with the worker count and the
//! cells per chunk. Label `group_by` remaps have no such bound per chunk; there each
//! in-flight chunk holds a full array and the batch shrinks to fit a byte budget.

use rayon::prelude::*;

use super::merge::reduced_cell_index;
use super::preview::{ParallelPreview, allocate_preview};
use super::workers::with_fold_workers;
use crate::catalog::MAX_NDIM;
use crate::query::decode;
use crate::query::fold::{partial, partial_geometry, reduction, shared};
use crate::query::types::{
    OperationPreviewFields, PlannedChunkIo, ReadPlan, TetError, fold_keeps_element,
};

#[derive(Copy, Clone)]
enum PartialFoldVisit {
    F32,
    F64,
}

impl PartialFoldVisit {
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
        }
    }

    fn push_arg(
        self,
        cell: &mut reduction::ArgIndexAccum,
        fi: u64,
        v: f64,
        kind: reduction::ReductionKind,
    ) {
        match self {
            Self::F32 => cell.push(fi, v as f32, kind),
            Self::F64 => cell.push_f64(fi, v, kind),
        }
    }
}

struct PartialParallelWork {
    operation: OperationPreviewFields,
    total_bytes: u64,
    saw_any: bool,
}

struct PartialParallelCtx<'a> {
    mmap: &'a [u8],
    plan: &'a ReadPlan,
    visit: PartialFoldVisit,
    kind: reduction::ReductionKind,
    layout: &'a partial_geometry::PartialAxisLayout,
    shape: &'a [u64],
    preview: ParallelPreview<'a>,
    n: usize,
}

/// Upper bound on accumulator state held by in-flight chunks beyond the output itself.
const MAX_PARTIAL_STATE_BYTES: usize = 64 * 1024 * 1024;
/// Chunks per worker in one batch, so uneven chunks rarely idle the pool.
const CHUNKS_PER_WORKER: usize = 4;

trait PartialCell: Default + Clone + Send + Sync {
    fn merge(&mut self, other: &Self, kind: reduction::ReductionKind);
    /// Fold one chunk into this cell's accumulator array.
    fn fold_chunk(
        ctx: &PartialParallelCtx<'_>,
        c: &PlannedChunkIo,
        cells: &mut ChunkCells<Self>,
    ) -> Result<(u64, bool), TetError>;
}

/// The output cells one chunk can reach: a sub-box of the reduced output.
struct SubBox {
    rank: usize,
    /// Row-major stride of each kept axis in the full output.
    stride: [usize; MAX_NDIM],
    lo: [usize; MAX_NDIM],
    len: [usize; MAX_NDIM],
    cells: usize,
}

impl SubBox {
    fn whole(out_len: usize) -> Self {
        let mut b = Self {
            rank: 1,
            stride: [1; MAX_NDIM],
            lo: [0; MAX_NDIM],
            len: [1; MAX_NDIM],
            cells: out_len,
        };
        b.len[0] = out_len;
        b
    }

    /// `None` when the reachable cells are not a sub-box (label remaps, odd geometry).
    fn for_chunk(
        plan: &ReadPlan,
        layout: &partial_geometry::PartialAxisLayout,
        c: &PlannedChunkIo,
    ) -> Option<Self> {
        let ndim = plan.dataset_shape.len();
        if plan.label_group_remap.is_some()
            || ndim > MAX_NDIM
            || c.chunk_index.len() != ndim
            || plan.chunk_shape.len() != ndim
            || plan.selection_box_start.len() != ndim
            || plan.selection_box_stop_exclusive.len() != ndim
            || plan.selection_step.len() != ndim
            || plan.logical_selection_shape.len() != ndim
        {
            return None;
        }
        let mut b = Self::whole(0);
        b.rank = 0;
        b.cells = 1;
        for d in 0..ndim {
            let start = plan.selection_box_start[d];
            let stop = plan.selection_box_stop_exclusive[d];
            let step = plan.selection_step[d];
            if step == 0
                || plan.logical_selection_shape[d] < stop.saturating_sub(start).div_ceil(step)
            {
                return None;
            }
            if layout.axis_set.contains(&d) {
                continue;
            }
            let g0 = c.chunk_index[d].saturating_mul(plan.chunk_shape[d]);
            let g1 = g0
                .saturating_add(plan.chunk_shape[d])
                .min(plan.dataset_shape[d])
                .min(stop);
            let lo = g0.max(start);
            let (first, count) = if lo < g1 {
                let first = (lo - start).div_ceil(step);
                (first, (g1 - start).div_ceil(step) - first)
            } else {
                (0, 0)
            };
            b.lo[b.rank] = usize::try_from(first).ok()?;
            b.len[b.rank] = usize::try_from(count).ok()?;
            b.cells *= b.len[b.rank];
            b.rank += 1;
        }
        let mut stride = 1usize;
        for j in (0..b.rank).rev() {
            b.stride[j] = stride;
            stride = stride.checked_mul(usize::try_from(layout.out_shape[j]).ok()?)?;
        }
        (stride == layout.out_len).then_some(b)
    }

    fn local(&self, mut oi: usize) -> Option<usize> {
        if self.cells == 0 {
            return None;
        }
        let mut idx = 0;
        for j in 0..self.rank {
            let off = (oi / self.stride[j]).checked_sub(self.lo[j])?;
            if off >= self.len[j] {
                return None;
            }
            oi %= self.stride[j];
            idx = idx * self.len[j] + off;
        }
        Some(idx)
    }

    /// Output index of the first cell in local row `row`, and that row's length.
    fn row(&self, mut row: usize) -> (usize, usize) {
        let last = self.rank - 1;
        let mut oi = self.lo[last];
        for j in (0..last).rev() {
            oi += (self.lo[j] + row % self.len[j]) * self.stride[j];
            row /= self.len[j];
        }
        (oi, self.len[last])
    }
}

struct ChunkCells<A> {
    sub: SubBox,
    cells: Vec<A>,
}

impl<A: PartialCell> ChunkCells<A> {
    fn new(sub: SubBox) -> Self {
        Self {
            cells: vec![A::default(); sub.cells],
            sub,
        }
    }

    fn at(&mut self, oi: usize) -> Result<&mut A, TetError> {
        self.sub
            .local(oi)
            .and_then(|i| self.cells.get_mut(i))
            .ok_or_else(|| TetError::Validation("internal: reduced cell outside chunk".into()))
    }

    fn merge_into(&self, out: &mut [A], kind: reduction::ReductionKind) {
        if self.cells.is_empty() {
            return;
        }
        let width = self.sub.len[self.sub.rank - 1];
        for (row, src) in self.cells.chunks_exact(width).enumerate() {
            let (oi, len) = self.sub.row(row);
            for (d, s) in out[oi..oi + len].iter_mut().zip(src) {
                d.merge(s, kind);
            }
        }
    }
}

impl PartialCell for reduction::ArgIndexAccum {
    fn merge(&mut self, other: &Self, kind: reduction::ReductionKind) {
        self.merge_from(other, kind);
    }

    fn fold_chunk(
        ctx: &PartialParallelCtx<'_>,
        c: &PlannedChunkIo,
        cells: &mut ChunkCells<Self>,
    ) -> Result<(u64, bool), TetError> {
        let mut saw_any = false;
        let bytes = ctx.visit.visit_chunk(ctx.mmap, ctx.plan, c, |li, v| {
            saw_any = true;
            ctx.preview.write(li, v);
            if !fold_keeps_element(ctx.plan, li, v) {
                return Ok(());
            }
            let (oi, fi) = reduced_cell_index(li, ctx.shape, ctx.layout)?;
            ctx.visit.push_arg(cells.at(oi)?, fi, v, ctx.kind);
            Ok(())
        })?;
        Ok((bytes, saw_any))
    }
}

impl PartialCell for reduction::ValueAccum {
    fn merge(&mut self, other: &Self, _kind: reduction::ReductionKind) {
        self.merge_from(other);
    }

    fn fold_chunk(
        ctx: &PartialParallelCtx<'_>,
        c: &PlannedChunkIo,
        cells: &mut ChunkCells<Self>,
    ) -> Result<(u64, bool), TetError> {
        if let Some(oi) = partial_geometry::chunk_single_reduced_index(ctx.plan, ctx.layout, c)? {
            // Chunk-aligned group_by: scalar slab fold into one output cell.
            let mut dummy_arg = reduction::ArgIndexAccum::default();
            // An empty tile folds nothing, so it may use a scratch cell.
            let mut scratch = Self::default();
            let cell = if cells.cells.is_empty() {
                &mut scratch
            } else {
                cells.at(oi)?
            };
            let bytes = match ctx.visit {
                PartialFoldVisit::F32 => decode::chunk_decode::fold_planned_chunk_elem::<f32>(
                    ctx.mmap,
                    ctx.plan,
                    c,
                    ctx.kind,
                    cell,
                    &mut dummy_arg,
                    ctx.preview.f32_cells(),
                )?,
                PartialFoldVisit::F64 => decode::chunk_decode::fold_planned_chunk_elem::<f64>(
                    ctx.mmap,
                    ctx.plan,
                    c,
                    ctx.kind,
                    cell,
                    &mut dummy_arg,
                    ctx.preview.f64_cells(),
                )?,
            };
            return Ok((bytes, true));
        }
        let mut saw_any = false;
        let bytes = ctx.visit.visit_chunk(ctx.mmap, ctx.plan, c, |li, v| {
            saw_any = true;
            ctx.preview.write(li, v);
            if !fold_keeps_element(ctx.plan, li, v) {
                return Ok(());
            }
            let (oi, _) = reduced_cell_index(li, ctx.shape, ctx.layout)?;
            cells.at(oi)?.push_kind(v, ctx.kind);
            Ok(())
        })?;
        Ok((bytes, saw_any))
    }
}

/// How many chunks may hold partial state at once, and the most cells one chunk holds.
fn batch_shape(
    plan: &ReadPlan,
    layout: &partial_geometry::PartialAxisLayout,
    cell_bytes: usize,
    workers: usize,
) -> (usize, usize) {
    let widest = plan
        .chunks
        .iter()
        .map(|c| SubBox::for_chunk(plan, layout, c).map_or(layout.out_len, |b| b.cells))
        .max()
        .unwrap_or(0);
    let fit = MAX_PARTIAL_STATE_BYTES / widest.saturating_mul(cell_bytes).max(1);
    let want = workers
        .saturating_mul(CHUNKS_PER_WORKER)
        .min(plan.chunks.len());
    (want.min(fit).max(1), widest)
}

/// Peak number of accumulators held outside the output array by a parallel fold.
#[cfg(test)]
pub(crate) fn partial_state_cells(
    plan: &ReadPlan,
    axis_labels: &[String],
    workers: usize,
) -> Result<usize, TetError> {
    let layout = partial_geometry::partial_axis_layout(plan, axis_labels)?;
    let (batch, widest) = batch_shape(
        plan,
        &layout,
        std::mem::size_of::<reduction::ValueAccum>(),
        workers,
    );
    Ok(if batch == 1 { 0 } else { batch * widest })
}

/// Fold chunks in bounded batches and merge each batch in plan order.
fn fold_partial_cells<A: PartialCell>(
    ctx: &PartialParallelCtx<'_>,
    workers: Option<usize>,
) -> Result<(Vec<A>, u64, bool), TetError> {
    let out_len = ctx.layout.out_len;
    let mut out = ChunkCells::<A>::new(SubBox::whole(out_len));
    let mut saw_any = false;
    let mut total_bytes = 0u64;
    let mut record = |bytes: u64, saw: bool| -> Result<(), TetError> {
        saw_any |= saw;
        crate::query::dispatch::accumulate_chunk_read_bytes(&mut total_bytes, bytes)
    };
    with_fold_workers(workers, || {
        let (batch, _) = batch_shape(
            ctx.plan,
            ctx.layout,
            std::mem::size_of::<A>(),
            rayon::current_num_threads(),
        );
        if batch == 1 {
            for c in &ctx.plan.chunks {
                let (bytes, saw) = A::fold_chunk(ctx, c, &mut out)?;
                record(bytes, saw)?;
            }
            return Ok(());
        }
        for group in ctx.plan.chunks.chunks(batch) {
            let parts = group
                .par_iter()
                .map(|c| {
                    let sub = SubBox::for_chunk(ctx.plan, ctx.layout, c)
                        .unwrap_or_else(|| SubBox::whole(out_len));
                    let mut cells = ChunkCells::<A>::new(sub);
                    let (bytes, saw) = A::fold_chunk(ctx, c, &mut cells)?;
                    Ok((cells, bytes, saw))
                })
                .collect::<Result<Vec<_>, TetError>>()?;
            for (cells, bytes, saw) in parts {
                cells.merge_into(&mut out.cells, ctx.kind);
                record(bytes, saw)?;
            }
        }
        Ok::<(), TetError>(())
    })?;
    Ok((out.cells, total_bytes, saw_any))
}

fn parallel_partial_arg(
    ctx: &PartialParallelCtx<'_>,
    workers: Option<usize>,
) -> Result<PartialParallelWork, TetError> {
    let (merged, total_bytes, saw_any) =
        fold_partial_cells::<reduction::ArgIndexAccum>(ctx, workers)?;
    Ok(PartialParallelWork {
        operation: partial::partial_arg_fields(ctx.kind, ctx.n, &ctx.layout.out_shape, &merged),
        total_bytes,
        saw_any,
    })
}

fn parallel_partial_value(
    ctx: &PartialParallelCtx<'_>,
    workers: Option<usize>,
) -> Result<PartialParallelWork, TetError> {
    let (merged, total_bytes, saw_any) = fold_partial_cells::<reduction::ValueAccum>(ctx, workers)?;
    let reduced: Vec<f64> = merged.iter().map(|c| c.finish_f64(ctx.kind)).collect();
    Ok(PartialParallelWork {
        operation: partial::partial_fields(
            ctx.kind,
            ctx.n,
            &ctx.layout.out_shape,
            &reduced,
            &merged,
        ),
        total_bytes,
        saw_any,
    })
}

fn parallel_partial_axis_fold(
    mmap: &[u8],
    plan: &ReadPlan,
    max_preview: usize,
    kind: reduction::ReductionKind,
    axis_labels: &[String],
    visit: PartialFoldVisit,
    workers: Option<usize>,
) -> Result<shared::FoldPlanOutcome, TetError> {
    let layout = partial_geometry::partial_axis_layout(plan, axis_labels)?;
    let shape = plan.logical_selection_shape.clone();
    let n = plan.logical_element_count;
    let mut preview = allocate_preview(
        match visit {
            PartialFoldVisit::F32 => crate::utils::dtype::ElementDtype::F32,
            PartialFoldVisit::F64 => crate::utils::dtype::ElementDtype::F64,
        },
        max_preview.min(n),
    );
    // SAFETY: each chunk of `plan` is visited once, and workers write only the
    // indices its chunk visitor yields.
    let shared_preview = unsafe { ParallelPreview::new(plan, &mut preview)? };

    let ctx = PartialParallelCtx {
        mmap,
        plan,
        visit,
        kind,
        layout: &layout,
        shape: &shape,
        preview: shared_preview,
        n,
    };
    let work = match kind {
        reduction::ReductionKind::ArgMin | reduction::ReductionKind::ArgMax => {
            parallel_partial_arg(&ctx, workers)?
        }
        _ => parallel_partial_value(&ctx, workers)?,
    };

    shared::require_fold_input(plan.is_filtered() || work.saw_any)?;

    Ok(shared::build_fold_plan_outcome_typed(
        preview,
        max_preview,
        n,
        work.total_bytes,
        work.operation,
    ))
}

/// Parallel partial-axis fold that keeps one accumulator per output cell.
pub(crate) fn fold_partial_float_accums_parallel(
    mmap: &[u8],
    plan: &ReadPlan,
    kind: reduction::ReductionKind,
    axis_labels: &[String],
    f64_path: bool,
    workers: Option<usize>,
) -> Result<(Vec<reduction::ValueAccum>, u64), TetError> {
    let layout = partial_geometry::partial_axis_layout(plan, axis_labels)?;
    let shape = plan.logical_selection_shape.clone();
    let dtype = if f64_path {
        crate::utils::dtype::ElementDtype::F64
    } else {
        crate::utils::dtype::ElementDtype::F32
    };
    let visit = if f64_path {
        PartialFoldVisit::F64
    } else {
        PartialFoldVisit::F32
    };
    let mut preview = allocate_preview(dtype, 0);
    // SAFETY: the preview is empty, so no worker writes preview cells.
    let shared_preview = unsafe { ParallelPreview::new(plan, &mut preview)? };
    let ctx = PartialParallelCtx {
        mmap,
        plan,
        visit,
        kind,
        layout: &layout,
        shape: &shape,
        preview: shared_preview,
        n: plan.logical_element_count,
    };
    let (merged, total_bytes, saw_any) =
        fold_partial_cells::<reduction::ValueAccum>(&ctx, workers)?;
    shared::require_fold_input(plan.is_filtered() || saw_any)?;
    Ok((merged, total_bytes))
}

/// Parallel partial-axis fold (`f32`).
pub(crate) fn fold_read_plan_partial_operation_parallel(
    mmap: &[u8],
    plan: &ReadPlan,
    max_preview: usize,
    kind: reduction::ReductionKind,
    axis_labels: &[String],
    workers: Option<usize>,
) -> Result<shared::FoldPlanOutcome, TetError> {
    parallel_partial_axis_fold(
        mmap,
        plan,
        max_preview,
        kind,
        axis_labels,
        PartialFoldVisit::F32,
        workers,
    )
}

/// Parallel partial-axis fold (`f64`).
pub(crate) fn fold_read_plan_partial_operation_f64_parallel(
    mmap: &[u8],
    plan: &ReadPlan,
    max_preview: usize,
    kind: reduction::ReductionKind,
    axis_labels: &[String],
    workers: Option<usize>,
) -> Result<shared::FoldPlanOutcome, TetError> {
    parallel_partial_axis_fold(
        mmap,
        plan,
        max_preview,
        kind,
        axis_labels,
        PartialFoldVisit::F64,
        workers,
    )
}
