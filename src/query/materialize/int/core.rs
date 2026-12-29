//! Shared integer logical materialize and spill helpers.

use std::path::Path;

use memmap2::MmapMut;

use crate::query::decode::chunk_decode::{IntScatter, integer_filter_mask_for_plan};
use crate::query::types::{ReadPlan, TetError};

use super::super::validate::validate_full_read_plan_buffer;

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

pub(crate) fn spill_read_plan_int_le_impl<T, F>(
    mmap: &[u8],
    plan: &ReadPlan,
    path: &Path,
    byte_len: u64,
    scatter: F,
) -> Result<u64, TetError>
where
    T: bytemuck::Pod + IntScatter + Default,
    F: Fn(&[u8], &ReadPlan, &mut [Option<T>]) -> Result<u64, TetError>,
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
    let mut slot = vec![slot0; out.len()];
    let total = scatter(mmap, plan, &mut slot)?;
    out.copy_from_slice(bytemuck::cast_slice(&finalize_option(slot)?));
    out_mmap
        .flush()
        .map_err(|e| TetError::Validation(format!("spill mmap flush failed: {e}")))?;
    drop(out_mmap);
    staged
        .commit()
        .map_err(|e| TetError::Validation(format!("spill rename failed: {e}")))?;
    Ok(total)
}
