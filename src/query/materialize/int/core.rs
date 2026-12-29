//! Shared integer logical materialize and spill helpers.

use std::path::Path;

use memmap2::MmapMut;

use crate::query::decode::chunk_decode::{
    IntScatter, integer_filter_mask_for_plan, scatter_int_chunk_dense,
};
use crate::query::types::{ReadPlan, TetError};

use super::super::shared::scatter_fill_chunks;
use super::super::validate::{validate_full_read_plan_buffer, validate_plan_coverage};

fn check_materialized_complete_option<T>(out: &[Option<T>]) -> Result<(), TetError> {
    if out.iter().any(Option::is_none) {
        return Err(TetError::Validation(
            super::super::shared::UNSET_MATERIALIZED_MSG.into(),
        ));
    }
    Ok(())
}

/// Cells in chunks a filter skipped start as the dataset fill.
fn initial_slot<T: IntScatter>(plan: &ReadPlan) -> Result<Option<T>, TetError> {
    if plan.is_filtered() {
        integer_filter_mask_for_plan(plan).map(Some)
    } else {
        Ok(None)
    }
}

fn finalize_option<T: Copy + Default>(out: Vec<Option<T>>) -> Result<Vec<T>, TetError> {
    check_materialized_complete_option(&out)?;
    Ok(out.into_iter().map(Option::unwrap_or_default).collect())
}

pub(crate) fn materialize_read_plan_int_le_core<T, F>(
    mmap: &[u8],
    plan: &ReadPlan,
    max_elements: Option<usize>,
    scatter_fill: F,
) -> Result<(Vec<T>, bool, u64), TetError>
where
    T: IntScatter + Default,
    F: Fn(&[u8], &ReadPlan, &mut [Option<T>]) -> Result<u64, TetError>,
{
    if matches!(max_elements, Some(0)) {
        return Ok((Vec::new(), false, 0));
    }
    let n = plan.logical_element_count;
    let cap = max_elements.map(|m| m.min(n));
    let (buf_len, truncated) = match cap {
        Some(c) if c < n => (c, true),
        _ => (n, max_elements.is_some_and(|m| m < n)),
    };
    let mut out = vec![initial_slot(plan)?; buf_len];
    let total_bytes_read_from_disk = scatter_fill(mmap, plan, &mut out)?;
    let vec = finalize_option(out)?;
    Ok((vec, truncated, total_bytes_read_from_disk))
}

/// Decode straight into `out`. Coverage comes from tile geometry, so no per-cell
/// bookkeeping is kept on the heap.
fn fill_dense<T: IntScatter + crate::query::decode::chunk_decode::ChunkElem>(
    mmap: &[u8],
    plan: &ReadPlan,
    slot0: Option<T>,
    out: &mut [T],
) -> Result<u64, TetError> {
    if let Some(fill) = slot0 {
        out.fill(fill);
    }
    let total = scatter_fill_chunks(mmap, plan, out, scatter_int_chunk_dense::<T>)?;
    if slot0.is_none() {
        validate_plan_coverage(plan)?;
    }
    Ok(total)
}

pub(crate) fn spill_read_plan_int_le_impl<T>(
    mmap: &[u8],
    plan: &ReadPlan,
    path: &Path,
    byte_len: u64,
) -> Result<u64, TetError>
where
    T: bytemuck::Pod + IntScatter + crate::query::decode::chunk_decode::ChunkElem,
{
    use std::io::Write;

    let slot0 = initial_slot(plan)?;

    let staged = crate::utils::fs_device::StagedOutput::create(path)
        .map_err(|e| TetError::Validation(format!("spill open failed: {e}")))?;
    let mut file = staged.file();
    file.set_len(byte_len)
        .map_err(|e| TetError::Validation(format!("spill set_len failed: {e}")))?;
    file.flush()
        .map_err(|e| TetError::Validation(format!("spill flush failed: {e}")))?;
    let mut out_mmap = unsafe {
        MmapMut::map_mut(file)
            .map_err(|e| TetError::Validation(format!("spill mmap failed: {e}")))?
    };
    let out: &mut [T] = bytemuck::cast_slice_mut(out_mmap.as_mut());
    validate_full_read_plan_buffer(plan, out.len())?;
    let total = fill_dense(mmap, plan, slot0, out)?;
    out_mmap
        .flush()
        .map_err(|e| TetError::Validation(format!("spill mmap flush failed: {e}")))?;
    drop(out_mmap);
    staged
        .commit()
        .map_err(|e| TetError::Validation(format!("spill rename failed: {e}")))?;
    Ok(total)
}
