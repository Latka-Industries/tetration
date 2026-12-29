use crate::query::types::{ReadPlan, TetError};

pub(crate) fn validate_read_plan_geometry(plan: &ReadPlan, out_len: usize) -> Result<(), TetError> {
    let ndim = plan.dataset_shape.len();
    if plan.chunk_shape.len() != ndim
        || plan.selection_box_start.len() != ndim
        || plan.selection_box_stop_exclusive.len() != ndim
        || plan.selection_step.len() != ndim
        || plan.logical_selection_shape.len() != ndim
    {
        return Err(TetError::Validation(
            "read_plan geometry fields have inconsistent rank".into(),
        ));
    }
    if out_len > plan.logical_element_count {
        return Err(TetError::Validation(format!(
            "output buffer length {out_len} exceeds read_plan.logical_element_count {}",
            plan.logical_element_count
        )));
    }
    Ok(())
}

pub(crate) fn validate_full_read_plan_buffer(
    plan: &ReadPlan,
    out_len: usize,
) -> Result<(), TetError> {
    validate_read_plan_geometry(plan, out_len)?;
    if out_len != plan.logical_element_count {
        return Err(TetError::Validation(format!(
            "output buffer length {out_len} != read_plan.logical_element_count {}",
            plan.logical_element_count
        )));
    }
    Ok(())
}

/// Require that planned chunks cover every element of the logical selection.
///
/// Coverage comes from tile geometry, so stored NaN values are never mistaken for holes.
pub(crate) fn validate_plan_coverage(plan: &ReadPlan) -> Result<(), TetError> {
    validate_read_plan_geometry(plan, 0)?;
    let ndim = plan.dataset_shape.len();
    let mut seen = std::collections::HashSet::with_capacity(plan.chunks.len());
    let mut covered = 0u64;
    for c in &plan.chunks {
        if c.chunk_index.len() != ndim || !seen.insert(&c.chunk_index[..]) {
            continue;
        }
        let tile = crate::catalog::tile::tile_extent(
            &plan.dataset_shape,
            &plan.chunk_shape,
            &c.chunk_index,
            ndim,
        );
        let mut cells = 1u64;
        for (d, &extent) in tile.iter().enumerate() {
            let start = plan.selection_box_start[d];
            let step = plan.selection_step[d].max(1);
            let g0 = c.chunk_index[d].saturating_mul(plan.chunk_shape[d]);
            let lo = g0.max(start);
            let hi = g0
                .saturating_add(extent)
                .min(plan.selection_box_stop_exclusive[d]);
            let hits = if lo < hi {
                (hi - start).div_ceil(step) - (lo - start).div_ceil(step)
            } else {
                0
            };
            cells = cells.saturating_mul(hits);
        }
        covered = covered.saturating_add(cells);
    }
    if covered < plan.logical_element_count as u64 {
        return Err(TetError::Validation(
            super::shared::UNSET_MATERIALIZED_MSG.into(),
        ));
    }
    Ok(())
}

/// For each of the first `len` logical cells, whether a planned chunk covers it.
pub(crate) fn covered_prefix(plan: &ReadPlan, len: usize) -> Result<Vec<bool>, TetError> {
    validate_read_plan_geometry(plan, len)?;
    let planned: std::collections::HashSet<&[u64]> =
        plan.chunks.iter().map(|c| &c.chunk_index[..]).collect();
    let ndim = plan.dataset_shape.len();
    let mut chunk = vec![0u64; ndim];
    let mut covered = Vec::with_capacity(len);
    for li in 0..len {
        let mut rem = li as u64;
        for d in (0..ndim).rev() {
            let extent = plan.logical_selection_shape[d].max(1);
            let g = plan.selection_box_start[d] + (rem % extent) * plan.selection_step[d].max(1);
            chunk[d] = g / plan.chunk_shape[d].max(1);
            rem /= extent;
        }
        covered.push(planned.contains(&chunk[..]));
    }
    Ok(covered)
}
