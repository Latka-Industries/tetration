//! Tier-C statistics over a fully materialized logical selection.
//!
//! NaN cells are skipped by `median`, `quantile`, and `histogram`, matching `min` / `max`.
//! Cells rejected by a `filter` or `label_filter` are skipped too.

use std::cmp::Ordering;
use std::path::Path;

use memmap2::MmapMut;

use crate::query::{
    decode::{chunk_decode as cd, indexing::coords_from_linear_row_major},
    engine::spill_policy::{SpillPathAllowlist, TempSpillFile},
    fold::partial_geometry::{PartialAxisLayout, partial_axis_layout},
    types::{Operation, OperationPreviewFields, ReadPlan, TetError, fold_keeps_element},
};
use crate::utils::dtype::ElementDtype;

use super::{
    MaterializedLogical,
    covariance::{StatElem, observation_axis_index, run_covariance_correlation_on},
    logical::temp_spill_of,
    materialized_logical_as_f64,
};

fn is_filtered(plan: &ReadPlan) -> bool {
    plan.cell_filter.is_some() || plan.label_eq.is_some()
}

/// Numeric order for values already cleared of NaN. `-0.0` and `0.0` tie.
fn cmp(a: &f64, b: &f64) -> Ordering {
    a.partial_cmp(b).unwrap_or(Ordering::Equal)
}

fn cmp_elem<T: StatElem>(a: &T, b: &T) -> Ordering {
    cmp(&a.stat(), &b.stat())
}

/// Move NaNs to the tail and return the leading non-NaN values.
fn without_nan<T: StatElem>(values: &mut [T]) -> &mut [T] {
    let mut kept = 0;
    for i in 0..values.len() {
        if !values[i].stat().is_nan() {
            values[kept] = values[i];
            kept += 1;
        }
    }
    &mut values[..kept]
}

fn median_f64<T: StatElem>(values: &mut [T]) -> f64 {
    let values = without_nan(values);
    let n = values.len();
    if n == 0 {
        return f64::NAN;
    }
    let mid = n / 2;
    let (below, &mut hi, _) = values.select_nth_unstable_by(mid, cmp_elem);
    let hi = hi.stat();
    if n.is_multiple_of(2) {
        let lo = below
            .iter()
            .map(|v| v.stat())
            .fold(f64::NEG_INFINITY, f64::max);
        // `midpoint` of two equal infinities is NaN.
        if cmp(&lo, &hi).is_eq() {
            hi
        } else {
            f64::midpoint(lo, hi)
        }
    } else {
        hi
    }
}

#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn quantile_f64<T: StatElem>(values: &mut [T], q: f64) -> f64 {
    let values = without_nan(values);
    if values.is_empty() {
        return f64::NAN;
    }
    let pos = q * (values.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let (_, &mut lower, above) = values.select_nth_unstable_by(lo, cmp_elem);
    let lower = lower.stat();
    let t = pos - lo as f64;
    if t <= 0.0 || above.is_empty() {
        return lower;
    }
    let upper = above.iter().map(|v| v.stat()).fold(f64::INFINITY, f64::min);
    if cmp(&lower, &upper).is_eq() {
        return lower;
    }
    let span = upper - lower;
    if span.is_infinite() && lower.is_finite() && upper.is_finite() {
        return lower * (1.0 - t) + upper * t;
    }
    lower + span * t
}

/// Equal-width histogram over `[min, max]`. Values outside the range are not counted,
/// and neither are NaN or infinite values.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn histogram_f64<T: StatElem>(
    values: &[T],
    bins: u32,
    range_min: Option<f64>,
    range_max: Option<f64>,
) -> Result<(Vec<f64>, Vec<f64>), TetError> {
    let bins = usize::try_from(bins)
        .map_err(|_| TetError::Validation("histogram bins overflow".into()))?;
    let mut counts = vec![0.0; bins];
    let finite = || values.iter().map(|v| v.stat()).filter(|v| v.is_finite());
    let (min, max) = if let (Some(a), Some(b)) = (range_min, range_max) {
        (a, b)
    } else {
        let lo = finite().fold(f64::INFINITY, f64::min);
        let hi = finite().fold(f64::NEG_INFINITY, f64::max);
        if lo > hi {
            return Ok((counts, vec![f64::NAN; bins + 1]));
        }
        (lo, hi)
    };
    if min >= max {
        counts[0] = finite().filter(|v| cmp(v, &min).is_eq()).count() as f64;
        let edges = (0..=bins).map(|i| if i == 0 { min } else { max }).collect();
        return Ok((counts, edges));
    }
    // Halve the endpoints when their difference overflows.
    let scale = if (max - min).is_finite() { 1.0 } else { 0.5 };
    let width = (max * scale - min * scale) / bins as f64;
    let mut edges: Vec<f64> = (0..=bins)
        .map(|i| (min * scale + width * i as f64) / scale)
        .collect();
    edges[0] = min;
    edges[bins] = max;
    for v in finite().filter(|&v| v >= min && v <= max) {
        let idx = ((v * scale - min * scale) / width).floor() as usize;
        counts[idx.min(bins - 1)] += 1.0;
    }
    Ok((counts, edges))
}

fn require_values(plan: &ReadPlan, op: &Operation) -> Result<(), TetError> {
    if plan.logical_element_count > 0 || is_filtered(plan) {
        return Ok(());
    }
    let name = match op {
        Operation::Median { .. } => "median",
        Operation::Quantile { .. } => "quantile",
        _ => "histogram",
    };
    Err(TetError::Validation(format!(
        "{name} requires at least one element"
    )))
}

fn rank_stat<T: StatElem>(values: &mut [T], op: &Operation) -> f64 {
    match op {
        Operation::Quantile { q, .. } => quantile_f64(values, *q),
        _ => median_f64(values),
    }
}

fn rank_fields(op: &Operation, n: usize, value: f64) -> OperationPreviewFields {
    let mut f = OperationPreviewFields {
        element_count: Some(n),
        ..OperationPreviewFields::default()
    };
    if matches!(op, Operation::Quantile { .. }) {
        f.quantile = Some(value);
    } else {
        f.median = Some(value);
    }
    f
}

/// Fibers up to this size are gathered on the heap; larger ones use a scratch mapping.
const HEAP_FIBER_BYTES: usize = 8 * 1024 * 1024;

fn map_spill_mut(path: &Path, grow_to: Option<u64>) -> Result<MmapMut, TetError> {
    let file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .map_err(|e| TetError::Validation(format!("temp spill open failed: {e}")))?;
    map_file_mut(&file, grow_to)
}

fn map_file_mut(file: &std::fs::File, grow_to: Option<u64>) -> Result<MmapMut, TetError> {
    if let Some(len) = grow_to {
        file.set_len(len)
            .map_err(|e| TetError::Validation(format!("temp spill set_len failed: {e}")))?;
    }
    unsafe {
        MmapMut::map_mut(file)
            .map_err(|e| TetError::Validation(format!("temp spill mmap mut failed: {e}")))
    }
}

pub(crate) fn run_tier_c_operation(
    materialized: &MaterializedLogical,
    plan: &ReadPlan,
    op: &Operation,
) -> Result<OperationPreviewFields, TetError> {
    let Some((path, dtype)) = temp_spill_of(materialized) else {
        return run_tier_c_values(materialized_logical_as_f64(materialized)?, plan, op);
    };
    match dtype {
        ElementDtype::F16 => run_tier_c_in_spill::<half::f16>(path, plan, op, HEAP_FIBER_BYTES),
        ElementDtype::F32 => run_tier_c_in_spill::<f32>(path, plan, op, HEAP_FIBER_BYTES),
        ElementDtype::F64 => run_tier_c_in_spill::<f64>(path, plan, op, HEAP_FIBER_BYTES),
        ElementDtype::I16 => run_tier_c_in_spill::<i16>(path, plan, op, HEAP_FIBER_BYTES),
        ElementDtype::I32 => run_tier_c_in_spill::<i32>(path, plan, op, HEAP_FIBER_BYTES),
        ElementDtype::I64 => run_tier_c_in_spill::<i64>(path, plan, op, HEAP_FIBER_BYTES),
        ElementDtype::U8 => run_tier_c_in_spill::<u8>(path, plan, op, HEAP_FIBER_BYTES),
        ElementDtype::U16 => run_tier_c_in_spill::<u16>(path, plan, op, HEAP_FIBER_BYTES),
        ElementDtype::U32 => run_tier_c_in_spill::<u32>(path, plan, op, HEAP_FIBER_BYTES),
        ElementDtype::U64 => run_tier_c_in_spill::<u64>(path, plan, op, HEAP_FIBER_BYTES),
    }
}

/// Run a tier-C op on the stored values inside the spill mapping. Scalar `median` and
/// `quantile` reorder that mapping, so read any preview first.
pub(crate) fn run_tier_c_in_spill<T: StatElem>(
    path: &Path,
    plan: &ReadPlan,
    op: &Operation,
    heap_fiber_bytes: usize,
) -> Result<OperationPreviewFields, TetError> {
    let n = plan.logical_element_count;
    let mut mmap = map_spill_mut(path, None)?;
    let values: &mut [T] = bytemuck::try_cast_slice_mut(mmap.as_mut())
        .ok()
        .and_then(|v: &mut [T]| v.get_mut(..n))
        .ok_or_else(|| TetError::Validation("temp spill shorter than logical selection".into()))?;
    run_tier_c_mapped(values, path, plan, op, heap_fiber_bytes)
}

fn run_tier_c_mapped<T: StatElem>(
    values: &mut [T],
    path: &Path,
    plan: &ReadPlan,
    op: &Operation,
    heap_fiber_bytes: usize,
) -> Result<OperationPreviewFields, TetError> {
    if let Some(done) = run_whole_selection(values, plan, op)? {
        return Ok(done);
    }
    let layout = partial_axis_layout(plan, op.axes())?;
    let fibers = Fibers::new(plan, &layout)?;
    let mut scratch = FiberScratch::<T>::new(fibers.longest, path, heap_fiber_bytes)?;
    reduced_fields(plan.logical_element_count, layout, op, |oi, emit| {
        let cell = scratch.cells();
        let mut len = 0;
        fibers.for_each(oi, |li| {
            cell[len] = values[li];
            len += 1;
        });
        emit(&mut cell[..len])
    })
}

/// [`filtered_values_as_f64`] followed by [`run_tier_c_values`], with the values held
/// in a temp spill file.
pub(crate) fn run_filtered_tier_c_in_spill(
    mmap: &[u8],
    plan: &ReadPlan,
    dtype: ElementDtype,
    op: &Operation,
    allowlist: &SpillPathAllowlist,
) -> Result<(OperationPreviewFields, u64), TetError> {
    let n = plan.logical_element_count;
    if n == 0 {
        let (values, bytes) = filtered_values_as_f64(mmap, plan, dtype)?;
        return Ok((run_tier_c_values(values, plan, op)?, bytes));
    }
    let temp = TempSpillFile::create(allowlist)?;
    let mut spill = map_spill_mut(temp.path(), Some(n as u64 * 8))?;
    let values: &mut [f64] = bytemuck::cast_slice_mut(spill.as_mut());
    values.fill(f64::NAN);
    let bytes = fill_filtered_values(mmap, plan, dtype, values)?;
    let fields = run_tier_c_mapped(values, temp.path(), plan, op, HEAP_FIBER_BYTES)?;
    Ok((fields, bytes))
}

/// Which source coordinates of one axis feed an output cell.
enum FiberAxis {
    /// Every coordinate (a reduced axis).
    All { extent: usize, stride: usize },
    /// The single coordinate named by the output cell.
    One {
        extent: usize,
        stride: usize,
        out_stride: usize,
    },
    /// The coordinates sharing a label group: `offsets[starts[g]..starts[g + 1]]`.
    Grouped {
        offsets: Vec<usize>,
        starts: Vec<usize>,
        out_stride: usize,
    },
}

enum FiberPick<'a> {
    Range { len: usize, stride: usize },
    List(&'a [usize]),
}

impl FiberAxis {
    fn pick(&self, oi: usize) -> (usize, FiberPick<'_>) {
        match *self {
            Self::All { extent, stride } => (
                0,
                FiberPick::Range {
                    len: extent,
                    stride,
                },
            ),
            Self::One {
                extent,
                stride,
                out_stride,
            } => (
                (oi / out_stride) % extent * stride,
                FiberPick::Range { len: 1, stride: 0 },
            ),
            Self::Grouped {
                ref offsets,
                ref starts,
                out_stride,
            } => {
                let g = (oi / out_stride) % (starts.len() - 1);
                (0, FiberPick::List(&offsets[starts[g]..starts[g + 1]]))
            }
        }
    }
}

/// Locates the input cells behind each output cell of a per-axis reduction.
struct Fibers {
    axes: Vec<FiberAxis>,
    longest: usize,
}

impl Fibers {
    fn new(plan: &ReadPlan, layout: &PartialAxisLayout) -> Result<Self, TetError> {
        let to_usize = |v: u64| {
            usize::try_from(v)
                .map_err(|_| TetError::Validation("selection extent does not fit usize".into()))
        };
        let shape = &plan.logical_selection_shape;
        let mut axes = Vec::with_capacity(shape.len());
        let (mut stride, mut out_stride, mut longest) = (1usize, 1usize, 1usize);
        let mut kept = layout.out_shape.len();
        for d in (0..shape.len()).rev() {
            let extent = to_usize(shape[d])?;
            if layout.axis_set.contains(&d) {
                axes.push(FiberAxis::All { extent, stride });
                longest = longest.saturating_mul(extent);
            } else {
                kept -= 1;
                let groups = to_usize(layout.out_shape[kept])?;
                if let Some(remap) = &plan.label_group_remap {
                    let map = &remap.maps[kept];
                    let mut starts = vec![0usize; groups + 1];
                    for &g in map {
                        if g >= groups {
                            return Err(TetError::Validation(
                                "internal: label group out of range".into(),
                            ));
                        }
                        starts[g + 1] += 1;
                    }
                    let widest = starts.iter().copied().max().unwrap_or(0);
                    longest = longest.saturating_mul(widest);
                    for g in 0..groups {
                        starts[g + 1] += starts[g];
                    }
                    let mut next = starts.clone();
                    let mut offsets = vec![0usize; extent];
                    for (c, &g) in map.iter().enumerate() {
                        offsets[next[g]] = c * stride;
                        next[g] += 1;
                    }
                    axes.push(FiberAxis::Grouped {
                        offsets,
                        starts,
                        out_stride,
                    });
                } else {
                    axes.push(FiberAxis::One {
                        extent,
                        stride,
                        out_stride,
                    });
                }
                out_stride = out_stride.saturating_mul(groups);
            }
            stride = stride.saturating_mul(extent);
        }
        axes.reverse();
        Ok(Self { axes, longest })
    }

    /// Visit the input indices of output cell `oi` in ascending order.
    fn for_each(&self, oi: usize, mut visit: impl FnMut(usize)) {
        let mut base = 0;
        let mut picks = Vec::with_capacity(self.axes.len());
        for axis in &self.axes {
            let (offset, pick) = axis.pick(oi);
            base += offset;
            if !matches!(pick, FiberPick::Range { len: 1, .. }) {
                picks.push(pick);
            }
        }
        walk_fibers(&picks, base, &mut visit);
    }
}

fn walk_fibers(picks: &[FiberPick<'_>], base: usize, visit: &mut impl FnMut(usize)) {
    let Some((first, rest)) = picks.split_first() else {
        visit(base);
        return;
    };
    let mut step = |o: usize| {
        if rest.is_empty() {
            visit(base + o);
        } else {
            walk_fibers(rest, base + o, visit);
        }
    };
    match *first {
        FiberPick::Range { len, stride } => (0..len).for_each(|c| step(c * stride)),
        FiberPick::List(offsets) => offsets.iter().for_each(|&o| step(o)),
    }
}

/// Removes a scratch file when dropped.
struct ScratchFile(std::path::PathBuf);

impl Drop for ScratchFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Reusable buffer for the values of one output cell.
enum FiberScratch<T> {
    Heap(Vec<T>),
    // Fields drop in order, so the mapping is gone before the file is removed.
    Mapped { map: MmapMut, _file: ScratchFile },
}

impl<T: StatElem> FiberScratch<T> {
    fn new(len: usize, spill: &Path, heap_bytes: usize) -> Result<Self, TetError> {
        let bytes = len.saturating_mul(std::mem::size_of::<T>());
        if bytes <= heap_bytes || bytes == 0 {
            return Ok(Self::Heap(vec![T::zeroed(); len]));
        }
        let mut name = spill.as_os_str().to_owned();
        name.push(".scratch");
        let path = std::path::PathBuf::from(name);
        let handle = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)
            .map_err(|e| TetError::Validation(format!("temp spill scratch failed: {e}")))?;
        let file = ScratchFile(path);
        let map = map_file_mut(&handle, Some(bytes as u64))?;
        Ok(Self::Mapped { map, _file: file })
    }

    fn cells(&mut self) -> &mut [T] {
        match self {
            Self::Heap(v) => v,
            Self::Mapped { map, .. } => bytemuck::cast_slice_mut(map.as_mut()),
        }
    }
}

/// Decode the cells a filter keeps, without needing a dense mask. Rejected cells and
/// cells in skipped chunks come back as NaN.
pub(crate) fn filtered_values_as_f64(
    mmap: &[u8],
    plan: &ReadPlan,
    dtype: ElementDtype,
) -> Result<(Vec<f64>, u64), TetError> {
    let mut out = vec![f64::NAN; plan.logical_element_count];
    let total = fill_filtered_values(mmap, plan, dtype, &mut out)?;
    Ok((out, total))
}

/// Write kept cells into `out`, leaving the others as they are.
fn fill_filtered_values(
    mmap: &[u8],
    plan: &ReadPlan,
    dtype: ElementDtype,
    out: &mut [f64],
) -> Result<u64, TetError> {
    let mut total = 0u64;
    for c in &plan.chunks {
        let visit = |li: usize, v: f64| {
            if li < out.len() && fold_keeps_element(plan, li, v) {
                out[li] = v;
            }
            Ok(())
        };
        total += match dtype {
            ElementDtype::F16 => cd::visit_planned_chunk_f16_as_f64(mmap, plan, c, visit),
            ElementDtype::F32 | ElementDtype::F64 => {
                cd::visit_planned_chunk_float_as_f64(mmap, plan, c, dtype, visit)
            }
            ElementDtype::I16 => cd::visit_planned_chunk_i16_as_f64(mmap, plan, c, visit),
            ElementDtype::I32 => cd::visit_planned_chunk_i32_as_f64(mmap, plan, c, visit),
            ElementDtype::I64 => cd::visit_planned_chunk_i64_as_f64(mmap, plan, c, visit),
            ElementDtype::U8 => cd::visit_planned_chunk_u8_as_f64(mmap, plan, c, visit),
            ElementDtype::U16 => cd::visit_planned_chunk_u16_as_f64(mmap, plan, c, visit),
            ElementDtype::U32 => cd::visit_planned_chunk_u32_as_f64(mmap, plan, c, visit),
            ElementDtype::U64 => cd::visit_planned_chunk_u64_as_f64(mmap, plan, c, visit),
        }?;
    }
    Ok(total)
}

/// Run a tier-C op over one `f64` per logical cell. Under a filter, rejected cells
/// must already be NaN.
pub(crate) fn run_tier_c_values(
    mut values: Vec<f64>,
    plan: &ReadPlan,
    op: &Operation,
) -> Result<OperationPreviewFields, TetError> {
    if let Some(done) = run_whole_selection(&mut values, plan, op)? {
        return Ok(done);
    }
    let n = plan.logical_element_count;
    let shape = &plan.logical_selection_shape;
    let axes = op.axes();

    let layout = partial_axis_layout(plan, axes)?;
    let mut cells = vec![Vec::new(); layout.out_len];
    for (li, v) in values.into_iter().enumerate() {
        let coords = coords_from_linear_row_major(li, shape)?;
        cells[layout.reduced_index(&coords)?].push(v);
    }
    reduced_fields(n, layout, op, |oi, emit| emit(&mut cells[oi]))
}

/// Run every op that needs no grouping. `None` means `op` reduces along some axes.
fn run_whole_selection<T: StatElem>(
    values: &mut [T],
    plan: &ReadPlan,
    op: &Operation,
) -> Result<Option<OperationPreviewFields>, TetError> {
    let n = plan.logical_element_count;
    let axes = op.axes();
    match op {
        Operation::Covariance { .. } | Operation::Correlation { .. } => {
            let obs_axis = observation_axis_index(axes)?;
            let correlation = matches!(op, Operation::Correlation { .. });
            return run_covariance_correlation_on(
                values,
                &plan.logical_selection_shape,
                obs_axis,
                correlation,
            )
            .map(Some);
        }
        Operation::Median { .. } | Operation::Quantile { .. } | Operation::Histogram { .. } => {}
        _ => {
            return Err(TetError::Validation(format!(
                "unsupported materialize-required operation: {op:?}"
            )));
        }
    }
    require_values(plan, op)?;
    if !axes.is_empty() {
        return Ok(None);
    }
    if let Operation::Histogram { bins, min, max, .. } = op {
        let (counts, edges) = histogram_f64(values, *bins, *min, *max)?;
        return Ok(Some(OperationPreviewFields {
            element_count: Some(n),
            histogram_counts: Some(counts),
            histogram_edges: Some(edges),
            ..OperationPreviewFields::default()
        }));
    }
    Ok(Some(rank_fields(op, n, rank_stat(values, op))))
}

type CellSink<'s, T> = &'s mut dyn FnMut(&mut [T]) -> Result<(), TetError>;

/// Build per-axis results. `with_cell(oi, emit)` hands the values of output cell `oi` to `emit`.
fn reduced_fields<T: StatElem>(
    n: usize,
    layout: PartialAxisLayout,
    op: &Operation,
    mut with_cell: impl FnMut(usize, CellSink<'_, T>) -> Result<(), TetError>,
) -> Result<OperationPreviewFields, TetError> {
    let mut f = OperationPreviewFields {
        element_count: Some(n),
        reduced_shape: Some(layout.out_shape),
        ..OperationPreviewFields::default()
    };
    if let Operation::Histogram { bins, min, max, .. } = op {
        let mut flat = Vec::with_capacity(layout.out_len * *bins as usize);
        for oi in 0..layout.out_len {
            with_cell(oi, &mut |cell| {
                flat.extend(histogram_f64(cell, *bins, *min, *max)?.0);
                Ok(())
            })?;
        }
        f.reduced_histogram_counts = Some(flat);
    } else {
        let mut out = Vec::with_capacity(layout.out_len);
        for oi in 0..layout.out_len {
            with_cell(oi, &mut |cell| {
                out.push(rank_stat(cell, op));
                Ok(())
            })?;
        }
        if matches!(op, Operation::Quantile { .. }) {
            f.reduced_quantile = Some(out);
        } else {
            f.reduced_median = Some(out);
        }
    }
    Ok(f)
}
