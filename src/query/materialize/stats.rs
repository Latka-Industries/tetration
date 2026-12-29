//! Tier-C statistics over a fully materialized logical selection.
//!
//! NaN cells are skipped by `median`, `quantile`, and `histogram`, matching `min` / `max`.
//! Cells rejected by a `filter` or `label_filter` are skipped too.

use std::cmp::Ordering;

use memmap2::MmapMut;

use crate::query::{
    decode::{chunk_decode as cd, indexing::coords_from_linear_row_major},
    fold::partial_geometry::partial_axis_layout,
    types::{Operation, OperationPreviewFields, ReadPlan, TetError, fold_keeps_element},
};
use crate::utils::dtype::ElementDtype;

use super::{
    MaterializedLogical,
    covariance::{observation_axis_index, run_covariance_correlation},
    materialized_logical_as_f64,
    types::LogicalF64Backing,
};

fn is_filtered(plan: &ReadPlan) -> bool {
    plan.cell_filter.is_some() || plan.label_eq.is_some()
}

/// Numeric order for values already cleared of NaN. `-0.0` and `0.0` tie.
fn cmp(a: &f64, b: &f64) -> Ordering {
    a.partial_cmp(b).unwrap_or(Ordering::Equal)
}

/// Move NaNs to the tail and return the leading non-NaN values.
fn without_nan(values: &mut [f64]) -> &mut [f64] {
    let mut kept = 0;
    for i in 0..values.len() {
        if !values[i].is_nan() {
            values[kept] = values[i];
            kept += 1;
        }
    }
    &mut values[..kept]
}

fn median_f64(values: &mut [f64]) -> f64 {
    let values = without_nan(values);
    let n = values.len();
    if n == 0 {
        return f64::NAN;
    }
    let mid = n / 2;
    let (below, &mut hi, _) = values.select_nth_unstable_by(mid, cmp);
    if n.is_multiple_of(2) {
        let lo = below.iter().copied().fold(f64::NEG_INFINITY, f64::max);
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
fn quantile_f64(values: &mut [f64], q: f64) -> f64 {
    let values = without_nan(values);
    if values.is_empty() {
        return f64::NAN;
    }
    let pos = q * (values.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let (_, &mut lower, above) = values.select_nth_unstable_by(lo, cmp);
    let t = pos - lo as f64;
    if t <= 0.0 || above.is_empty() {
        return lower;
    }
    let upper = above.iter().copied().fold(f64::INFINITY, f64::min);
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
fn histogram_f64(
    values: &[f64],
    bins: u32,
    range_min: Option<f64>,
    range_max: Option<f64>,
) -> Result<(Vec<f64>, Vec<f64>), TetError> {
    let bins = usize::try_from(bins)
        .map_err(|_| TetError::Validation("histogram bins overflow".into()))?;
    let mut counts = vec![0.0; bins];
    let finite = || values.iter().copied().filter(|v| v.is_finite());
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

fn rank_stat(values: &mut [f64], op: &Operation) -> f64 {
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

/// Scalar `median` / `quantile` in place on a spilled f64 selection.
fn rank_stat_in_spill(
    path: &std::path::Path,
    n: usize,
    op: &Operation,
) -> Result<OperationPreviewFields, TetError> {
    let file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .map_err(|e| TetError::Validation(format!("temp spill open failed: {e}")))?;
    let mut mmap = unsafe {
        MmapMut::map_mut(&file)
            .map_err(|e| TetError::Validation(format!("temp spill mmap mut failed: {e}")))?
    };
    let slice: &mut [f64] = bytemuck::cast_slice_mut(mmap.as_mut());
    Ok(rank_fields(op, n, rank_stat(&mut slice[..n], op)))
}

pub(crate) fn run_tier_c_operation(
    materialized: &MaterializedLogical,
    plan: &ReadPlan,
    op: &Operation,
) -> Result<OperationPreviewFields, TetError> {
    if let MaterializedLogical::F64 {
        backing: LogicalF64Backing::TempSpill(temp),
        ..
    } = materialized
        && matches!(op, Operation::Median { .. } | Operation::Quantile { .. })
        && op.axes().is_empty()
        && !is_filtered(plan)
    {
        require_values(plan, op)?;
        return rank_stat_in_spill(temp.path(), plan.logical_element_count, op);
    }
    run_tier_c_values(materialized_logical_as_f64(materialized)?, plan, op)
}

/// Decode the cells a filter keeps, without needing a dense mask. Rejected cells and
/// cells in skipped chunks come back as NaN.
pub(crate) fn filtered_values_as_f64(
    mmap: &[u8],
    plan: &ReadPlan,
    dtype: ElementDtype,
) -> Result<(Vec<f64>, u64), TetError> {
    let mut out = vec![f64::NAN; plan.logical_element_count];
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
    Ok((out, total))
}

/// Run a tier-C op over one `f64` per logical cell. Under a filter, rejected cells
/// must already be NaN.
pub(crate) fn run_tier_c_values(
    mut values: Vec<f64>,
    plan: &ReadPlan,
    op: &Operation,
) -> Result<OperationPreviewFields, TetError> {
    let n = plan.logical_element_count;
    let shape = &plan.logical_selection_shape;
    let axes = op.axes();
    match op {
        Operation::Covariance { .. } | Operation::Correlation { .. } => {
            let obs_axis = observation_axis_index(axes)?;
            let correlation = matches!(op, Operation::Correlation { .. });
            return run_covariance_correlation(&values, shape, obs_axis, correlation);
        }
        Operation::Median { .. } | Operation::Quantile { .. } | Operation::Histogram { .. } => {}
        _ => {
            return Err(TetError::Validation(format!(
                "unsupported materialize-required operation: {op:?}"
            )));
        }
    }
    require_values(plan, op)?;

    if axes.is_empty() {
        if let Operation::Histogram { bins, min, max, .. } = op {
            let (counts, edges) = histogram_f64(&values, *bins, *min, *max)?;
            return Ok(OperationPreviewFields {
                element_count: Some(n),
                histogram_counts: Some(counts),
                histogram_edges: Some(edges),
                ..OperationPreviewFields::default()
            });
        }
        return Ok(rank_fields(op, n, rank_stat(&mut values, op)));
    }

    let layout = partial_axis_layout(plan, axes)?;
    let mut cells = vec![Vec::new(); layout.out_len];
    for (li, v) in values.into_iter().enumerate() {
        let coords = coords_from_linear_row_major(li, shape)?;
        cells[layout.reduced_index(&coords)?].push(v);
    }
    let mut f = OperationPreviewFields {
        element_count: Some(n),
        reduced_shape: Some(layout.out_shape),
        ..OperationPreviewFields::default()
    };
    if let Operation::Histogram { bins, min, max, .. } = op {
        let mut flat = Vec::with_capacity(cells.len() * *bins as usize);
        for cell in &cells {
            flat.extend(histogram_f64(cell, *bins, *min, *max)?.0);
        }
        f.reduced_histogram_counts = Some(flat);
    } else {
        let out = cells.iter_mut().map(|c| rank_stat(c, op)).collect();
        if matches!(op, Operation::Quantile { .. }) {
            f.reduced_quantile = Some(out);
        } else {
            f.reduced_median = Some(out);
        }
    }
    Ok(f)
}
