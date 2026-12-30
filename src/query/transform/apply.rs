//! Pass-2 apply transforms while decoding the logical selection.
//!
//! Each element is rewritten using pass-1 stats ([`TransformStats`]). Non-finite inputs
//! are preserved; invalid divides and negative `sqrt` shifts become **NaN** and append
//! to [`TransformWarnings`]. Multi-chunk plans use Rayon scatter (disjoint logical
//! indices), matching parallel fold I/O. Dense unit-step tiles write a contiguous
//! output slice. Spill of a fully covered dense selection streams those slices to the
//! file instead of mapping the whole output.

use std::cell::RefCell;
use std::path::Path;

use rayon::prelude::*;

use crate::catalog::tile;
use crate::query::decode::chunk_decode::{
    prepare_chunk, visit_planned_chunk, visit_planned_chunk_f64,
};
use crate::query::decode::dense_visit::dense_tile_logical_base;
use crate::query::decode::scatter_sink::DisjointBuffer;
use crate::query::dispatch::accumulate_chunk_read_bytes;
use crate::query::fold::partial_geometry;
use crate::query::materialize::shared::{
    scatter_fill_chunks, spill_byte_len_from_elem_count, spill_read_plan_pod_le_impl,
};
use crate::query::materialize::validate_read_plan_geometry;
use crate::query::types::{ReadPlan, TetError, TransformMethod, fold_keeps_element};
use crate::utils::{f32_le, f64_le};

use super::stats::TransformStats;
use super::warnings::TransformWarnings;

/// Divide when `denom` is finite and non-zero; otherwise record the logical index and return NaN.
fn div_or_nan(numer: f64, denom: f64, li: usize, warnings: &mut TransformWarnings) -> f64 {
    if denom == 0.0 || !denom.is_finite() {
        warnings.record_div_by_zero(li as u64);
        return f64::NAN;
    }
    numer / denom
}

/// Apply `stats.method` to one finite `f64` sample at logical index `li`.
fn transform_f64(
    x: f64,
    li: usize,
    shape: &[u64],
    stats: &TransformStats,
    warnings: &mut TransformWarnings,
) -> Result<f64, TetError> {
    if !x.is_finite() {
        return Ok(x);
    }
    let cell = partial_geometry::reduced_cell_index_or_global(li, shape, stats.layout.as_ref())?;
    Ok(match stats.method {
        TransformMethod::Center => x - stats.mean[cell],
        TransformMethod::Zscore => {
            let mean = stats.mean[cell];
            let std = stats.std[cell];
            div_or_nan(x - mean, std, li, warnings)
        }
        TransformMethod::Scale => div_or_nan(x, stats.std[cell], li, warnings),
        TransformMethod::Minmax => {
            let min = stats.min[cell];
            let range = stats.max[cell] - min;
            div_or_nan(x - min, range, li, warnings)
        }
        TransformMethod::L1 => div_or_nan(x, stats.norm_l1[cell], li, warnings),
        TransformMethod::L2 => div_or_nan(x, stats.norm_l2[cell], li, warnings),
        TransformMethod::Log1p => (x - stats.min[cell]).ln_1p(),
        TransformMethod::Sqrt => {
            let shifted = x - stats.min[cell];
            if shifted < 0.0 {
                warnings.record_div_by_zero(li as u64);
                f64::NAN
            } else {
                shifted.sqrt()
            }
        }
        TransformMethod::Softmax => {
            let max = stats.max[cell];
            let sum_exp = stats.sum_exp[cell];
            if sum_exp == 0.0 || !sum_exp.is_finite() {
                warnings.record_div_by_zero(li as u64);
                f64::NAN
            } else {
                (x - max).exp() / sum_exp
            }
        }
    })
}

fn apply_f32_cell(
    plan: &ReadPlan,
    shape: &[u64],
    stats: &TransformStats,
    li: usize,
    v: f32,
    warnings: &mut TransformWarnings,
) -> Result<f32, TetError> {
    if !fold_keeps_element(plan, li, f64::from(v)) {
        return Ok(f32::NAN);
    }
    Ok(transform_f64(f64::from(v), li, shape, stats, warnings)? as f32)
}

fn apply_f64_cell(
    plan: &ReadPlan,
    shape: &[u64],
    stats: &TransformStats,
    li: usize,
    v: f64,
    warnings: &mut TransformWarnings,
) -> Result<f64, TetError> {
    if !fold_keeps_element(plan, li, v) {
        return Ok(f64::NAN);
    }
    transform_f64(v, li, shape, stats, warnings)
}

fn dense_base(
    plan: &ReadPlan,
    chunk_coord: &[u64],
    tile: &[u64],
) -> Result<Option<usize>, TetError> {
    dense_tile_logical_base(plan, chunk_coord, tile)
}

/// Apply one dense `f32` tile into `dst`, whose length matches the tile.
fn apply_dense_f32(
    raw: &[u8],
    li_base: usize,
    plan: &ReadPlan,
    shape: &[u64],
    stats: &TransformStats,
    dst: &mut [f32],
    warnings: &mut TransformWarnings,
) -> Result<(), TetError> {
    if raw.len() != dst.len().saturating_mul(4) {
        return Err(TetError::Validation(
            "dense transform tile length mismatch".into(),
        ));
    }
    let keep_all = plan.cell_filter.is_none() && plan.label_eq.is_none();
    for (k, bytes) in raw.chunks_exact(4).enumerate() {
        let v = f32::from_le_bytes(bytes.try_into().expect("4-byte chunk"));
        let li = li_base + k;
        dst[k] = if keep_all {
            transform_f64(f64::from(v), li, shape, stats, warnings)? as f32
        } else {
            apply_f32_cell(plan, shape, stats, li, v, warnings)?
        };
    }
    Ok(())
}

/// Apply one dense `f64` tile into `dst`, whose length matches the tile.
fn apply_dense_f64(
    raw: &[u8],
    li_base: usize,
    plan: &ReadPlan,
    shape: &[u64],
    stats: &TransformStats,
    dst: &mut [f64],
    warnings: &mut TransformWarnings,
) -> Result<(), TetError> {
    if raw.len() != dst.len().saturating_mul(8) {
        return Err(TetError::Validation(
            "dense transform tile length mismatch".into(),
        ));
    }
    let keep_all = plan.cell_filter.is_none() && plan.label_eq.is_none();
    for (k, bytes) in raw.chunks_exact(8).enumerate() {
        let v = f64::from_le_bytes(bytes.try_into().expect("8-byte chunk"));
        let li = li_base + k;
        dst[k] = if keep_all {
            transform_f64(v, li, shape, stats, warnings)?
        } else {
            apply_f64_cell(plan, shape, stats, li, v, warnings)?
        };
    }
    Ok(())
}

/// Scatter transform pass-2 into `out`: sequential for one chunk, Rayon otherwise.
///
/// Parallel path gives each chunk a local [`TransformWarnings`] bag and a disjoint
/// view of `out` (planned chunks never share logical indices). Bags merge after join.
fn transform_scatter_fill_f32(
    mmap: &[u8],
    plan: &ReadPlan,
    out: &mut [f32],
    stats: &TransformStats,
    warnings: &mut TransformWarnings,
) -> Result<u64, TetError> {
    let shape = plan.logical_selection_shape.clone();
    if plan.chunks.len() <= 1 {
        return scatter_fill_chunks(mmap, plan, out, |mmap, plan, c, out| {
            let prep = prepare_chunk::<f32>(mmap, plan, c)?;
            if let Some(li_base) = dense_base(plan, &prep.chunk_coord[..prep.ndim], &prep.tile)?
                && let Some(dst) = out.get_mut(li_base..li_base + prep.nelem)
            {
                apply_dense_f32(&prep.raw_bytes, li_base, plan, &shape, stats, dst, warnings)?;
                return Ok(prep.bytes_read);
            }
            visit_planned_chunk(mmap, plan, c, |li, v| {
                if let Some(slot) = out.get_mut(li) {
                    *slot = apply_f32_cell(plan, &shape, stats, li, v, warnings)?;
                }
                Ok(())
            })
        });
    }
    validate_read_plan_geometry(plan, out.len())?;
    // SAFETY: each chunk of `plan` is visited once, and dense tiles write only their own span.
    let shared = unsafe { DisjointBuffer::new(plan, out)? };
    let parts: Vec<(u64, TransformWarnings)> = plan
        .chunks
        .par_iter()
        .map(|c| {
            let mut local = TransformWarnings::default();
            let prep = prepare_chunk::<f32>(mmap, plan, c)?;
            let dense = dense_base(plan, &prep.chunk_coord[..prep.ndim], &prep.tile)?;
            let bytes = if let Some(li_base) = dense {
                // SAFETY: this worker owns the dense tile span for this chunk.
                let dst = unsafe { shared.slice_mut(li_base, prep.nelem) }.ok_or_else(|| {
                    TetError::Validation("dense transform tile exceeds output".into())
                })?;
                apply_dense_f32(
                    &prep.raw_bytes,
                    li_base,
                    plan,
                    &shape,
                    stats,
                    dst,
                    &mut local,
                )?;
                prep.bytes_read
            } else {
                visit_planned_chunk(mmap, plan, c, |li, v| {
                    shared.set(li, apply_f32_cell(plan, &shape, stats, li, v, &mut local)?);
                    Ok(())
                })?
            };
            Ok((bytes, local))
        })
        .collect::<Result<Vec<_>, TetError>>()?;
    let mut total = 0u64;
    for (bytes, local) in parts {
        accumulate_chunk_read_bytes(&mut total, bytes)?;
        warnings.merge_from(&local);
    }
    Ok(total)
}

fn transform_scatter_fill_f64(
    mmap: &[u8],
    plan: &ReadPlan,
    out: &mut [f64],
    stats: &TransformStats,
    warnings: &mut TransformWarnings,
) -> Result<u64, TetError> {
    let shape = plan.logical_selection_shape.clone();
    if plan.chunks.len() <= 1 {
        return scatter_fill_chunks(mmap, plan, out, |mmap, plan, c, out| {
            let prep = prepare_chunk::<f64>(mmap, plan, c)?;
            if let Some(li_base) = dense_base(plan, &prep.chunk_coord[..prep.ndim], &prep.tile)?
                && let Some(dst) = out.get_mut(li_base..li_base + prep.nelem)
            {
                apply_dense_f64(&prep.raw_bytes, li_base, plan, &shape, stats, dst, warnings)?;
                return Ok(prep.bytes_read);
            }
            visit_planned_chunk_f64(mmap, plan, c, |li, v| {
                if let Some(slot) = out.get_mut(li) {
                    *slot = apply_f64_cell(plan, &shape, stats, li, v, warnings)?;
                }
                Ok(())
            })
        });
    }
    validate_read_plan_geometry(plan, out.len())?;
    // SAFETY: each chunk of `plan` is visited once, and dense tiles write only their own span.
    let shared = unsafe { DisjointBuffer::new(plan, out)? };
    let parts: Vec<(u64, TransformWarnings)> = plan
        .chunks
        .par_iter()
        .map(|c| {
            let mut local = TransformWarnings::default();
            let prep = prepare_chunk::<f64>(mmap, plan, c)?;
            let dense = dense_base(plan, &prep.chunk_coord[..prep.ndim], &prep.tile)?;
            let bytes = if let Some(li_base) = dense {
                // SAFETY: this worker owns the dense tile span for this chunk.
                let dst = unsafe { shared.slice_mut(li_base, prep.nelem) }.ok_or_else(|| {
                    TetError::Validation("dense transform tile exceeds output".into())
                })?;
                apply_dense_f64(
                    &prep.raw_bytes,
                    li_base,
                    plan,
                    &shape,
                    stats,
                    dst,
                    &mut local,
                )?;
                prep.bytes_read
            } else {
                visit_planned_chunk_f64(mmap, plan, c, |li, v| {
                    shared.set(li, apply_f64_cell(plan, &shape, stats, li, v, &mut local)?);
                    Ok(())
                })?
            };
            Ok((bytes, local))
        })
        .collect::<Result<Vec<_>, TetError>>()?;
    let mut total = 0u64;
    for (bytes, local) in parts {
        accumulate_chunk_read_bytes(&mut total, bytes)?;
        warnings.merge_from(&local);
    }
    Ok(total)
}

/// Materialize the transformed logical selection into a dense `f32` vector.
///
/// # Errors
///
/// Propagates materialize and geometry failures.
pub(crate) fn transform_read_plan_f32_le_ram(
    mmap: &[u8],
    plan: &ReadPlan,
    stats: &TransformStats,
    warnings: &mut TransformWarnings,
) -> Result<(Vec<f32>, u64), TetError> {
    let n = plan.logical_element_count;
    let mut out = vec![f32::NAN; n];
    let bytes = transform_scatter_fill_f32(mmap, plan, &mut out, stats, warnings)?;
    Ok((out, bytes))
}

/// Materialize the transformed logical selection into a dense `f64` vector.
///
/// # Errors
///
/// Propagates materialize and geometry failures.
pub(crate) fn transform_read_plan_f64_le_ram(
    mmap: &[u8],
    plan: &ReadPlan,
    stats: &TransformStats,
    warnings: &mut TransformWarnings,
) -> Result<(Vec<f64>, u64), TetError> {
    let n = plan.logical_element_count;
    let mut out = vec![f64::NAN; n];
    let bytes = transform_scatter_fill_f64(mmap, plan, &mut out, stats, warnings)?;
    Ok((out, bytes))
}

fn write_all_at(file: &std::fs::File, buf: &[u8], offset: u64) -> Result<(), TetError> {
    #[cfg(unix)]
    {
        std::os::unix::fs::FileExt::write_all_at(file, buf, offset)
            .map_err(|e| TetError::Validation(format!("spill write failed: {e}")))
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut written = 0usize;
        while written < buf.len() {
            match file.seek_write(&buf[written..], offset + written as u64) {
                Ok(0) => {
                    return Err(TetError::Validation(
                        "spill write failed: wrote 0 bytes".into(),
                    ));
                }
                Ok(n) => written += n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(e) => {
                    return Err(TetError::Validation(format!("spill write failed: {e}")));
                }
            }
        }
        Ok(())
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (file, buf, offset);
        Err(TetError::Validation(
            "spill write is unsupported on this platform".into(),
        ))
    }
}

/// Chunk index, logical start, and element count for one dense spill tile.
type DenseSpillSpan = (usize, usize, usize);

/// Dense chunks that together cover the logical selection, in plan order.
///
/// Classification uses catalog geometry only, so spill does not decode every chunk twice.
fn dense_spill_chunks(plan: &ReadPlan) -> Result<Option<Vec<DenseSpillSpan>>, TetError> {
    if plan.cell_filter.is_some() || plan.label_eq.is_some() || plan.chunks.is_empty() {
        return Ok(None);
    }
    let ndim = plan.dataset_shape.len();
    let mut spans = Vec::with_capacity(plan.chunks.len());
    for (i, c) in plan.chunks.iter().enumerate() {
        if c.chunk_index.len() != ndim {
            return Err(TetError::Validation(format!(
                "chunk_index={:?} rank {} != dataset rank {ndim}",
                c.chunk_index,
                c.chunk_index.len()
            )));
        }
        let tile = tile::tile_extent(&plan.dataset_shape, &plan.chunk_shape, &c.chunk_index, ndim);
        let Some(li) = dense_base(plan, &c.chunk_index, &tile)? else {
            return Ok(None);
        };
        let nelem = tile.iter().try_fold(1usize, |acc, &extent| {
            let extent = usize::try_from(extent).map_err(|_| {
                TetError::Validation("tile element count too large for this host".into())
            })?;
            acc.checked_mul(extent)
                .ok_or_else(|| TetError::Validation("tile element count overflow".into()))
        })?;
        spans.push((i, li, nelem));
    }
    spans.sort_by_key(|(_, li, _)| *li);
    let mut next = 0usize;
    for &(_, li, n) in &spans {
        if li != next {
            return Ok(None);
        }
        next = next.saturating_add(n);
    }
    if next != plan.logical_element_count {
        return Ok(None);
    }
    Ok(Some(spans))
}

fn bypass_spill_cache(file: &std::fs::File) -> Result<(), TetError> {
    #[cfg(target_os = "macos")]
    {
        use std::os::fd::AsRawFd;
        let rc = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1) };
        if rc == -1 {
            return Err(TetError::Validation(format!(
                "spill cache bypass failed: {}",
                std::io::Error::last_os_error()
            )));
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = file;
    }
    Ok(())
}

fn drop_spill_cache(file: &std::fs::File, offset: u64, len: usize) -> Result<(), TetError> {
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd;
        let rc = unsafe {
            libc::posix_fadvise(
                file.as_raw_fd(),
                offset as libc::off_t,
                len as libc::off_t,
                libc::POSIX_FADV_DONTNEED,
            )
        };
        if rc != 0 {
            return Err(TetError::Validation(format!(
                "spill cache drop failed: {}",
                std::io::Error::from_raw_os_error(rc)
            )));
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (file, offset, len);
    }
    Ok(())
}

fn spill_dense_f32(
    mmap: &[u8],
    plan: &ReadPlan,
    path: &Path,
    stats: &TransformStats,
    warnings: &mut TransformWarnings,
    spans: &[DenseSpillSpan],
) -> Result<u64, TetError> {
    let byte_len =
        spill_byte_len_from_elem_count(plan.logical_element_count, f32_le::bytes_from_elem_count)?;
    let staged = crate::utils::fs_device::StagedOutput::create(path)
        .map_err(|e| TetError::Validation(format!("spill open failed: {e}")))?;
    let file = staged.file();
    file.set_len(byte_len)
        .map_err(|e| TetError::Validation(format!("spill set_len failed: {e}")))?;
    bypass_spill_cache(file)?;

    let shape = plan.logical_selection_shape.clone();
    #[cfg(windows)]
    let write_lock = std::sync::Mutex::new(());
    let parts: Vec<(u64, TransformWarnings)> = spans
        .par_iter()
        .map(|&(index, li_base, _nelem)| {
            let c = &plan.chunks[index];
            let prep = prepare_chunk::<f32>(mmap, plan, c)?;
            let mut dst = vec![f32::NAN; prep.nelem];
            let mut local = TransformWarnings::default();
            apply_dense_f32(
                &prep.raw_bytes,
                li_base,
                plan,
                &shape,
                stats,
                &mut dst,
                &mut local,
            )?;
            let raw = bytemuck::cast_slice(&dst);
            let offset = (li_base as u64).saturating_mul(4);
            #[cfg(windows)]
            let _guard = write_lock
                .lock()
                .map_err(|_| TetError::Validation("spill write lock poisoned".into()))?;
            write_all_at(file, raw, offset)?;
            drop_spill_cache(file, offset, raw.len())?;
            Ok((prep.bytes_read, local))
        })
        .collect::<Result<Vec<_>, TetError>>()?;
    let mut total = 0u64;
    for (bytes, local) in parts {
        accumulate_chunk_read_bytes(&mut total, bytes)?;
        warnings.merge_from(&local);
    }
    staged
        .commit()
        .map_err(|e| TetError::Validation(format!("spill rename failed: {e}")))?;
    Ok(total)
}

fn spill_dense_f64(
    mmap: &[u8],
    plan: &ReadPlan,
    path: &Path,
    stats: &TransformStats,
    warnings: &mut TransformWarnings,
    spans: &[DenseSpillSpan],
) -> Result<u64, TetError> {
    let byte_len =
        spill_byte_len_from_elem_count(plan.logical_element_count, f64_le::bytes_from_elem_count)?;
    let staged = crate::utils::fs_device::StagedOutput::create(path)
        .map_err(|e| TetError::Validation(format!("spill open failed: {e}")))?;
    let file = staged.file();
    file.set_len(byte_len)
        .map_err(|e| TetError::Validation(format!("spill set_len failed: {e}")))?;
    bypass_spill_cache(file)?;

    let shape = plan.logical_selection_shape.clone();
    #[cfg(windows)]
    let write_lock = std::sync::Mutex::new(());
    let parts: Vec<(u64, TransformWarnings)> = spans
        .par_iter()
        .map(|&(index, li_base, _nelem)| {
            let c = &plan.chunks[index];
            let prep = prepare_chunk::<f64>(mmap, plan, c)?;
            let mut dst = vec![f64::NAN; prep.nelem];
            let mut local = TransformWarnings::default();
            apply_dense_f64(
                &prep.raw_bytes,
                li_base,
                plan,
                &shape,
                stats,
                &mut dst,
                &mut local,
            )?;
            let raw = bytemuck::cast_slice(&dst);
            let offset = (li_base as u64).saturating_mul(8);
            #[cfg(windows)]
            let _guard = write_lock
                .lock()
                .map_err(|_| TetError::Validation("spill write lock poisoned".into()))?;
            write_all_at(file, raw, offset)?;
            drop_spill_cache(file, offset, raw.len())?;
            Ok((prep.bytes_read, local))
        })
        .collect::<Result<Vec<_>, TetError>>()?;
    let mut total = 0u64;
    for (bytes, local) in parts {
        accumulate_chunk_read_bytes(&mut total, bytes)?;
        warnings.merge_from(&local);
    }
    staged
        .commit()
        .map_err(|e| TetError::Validation(format!("spill rename failed: {e}")))?;
    Ok(total)
}

/// Spill transformed POD via [`spill_read_plan_pod_le_impl`].
///
/// That helper takes `Fn` (not `FnMut`), so warnings ride in a [`RefCell`] for the closure.
fn spill_transformed<T, F>(
    mmap: &[u8],
    plan: &ReadPlan,
    path: &Path,
    byte_len: u64,
    warnings: &mut TransformWarnings,
    scatter: F,
) -> Result<u64, TetError>
where
    T: bytemuck::Pod + crate::query::decode::chunk_decode::FloatScatter,
    F: Fn(&[u8], &ReadPlan, &mut [T], &mut TransformWarnings) -> Result<u64, TetError>,
{
    let bag = RefCell::new(std::mem::take(warnings));
    let bytes = spill_read_plan_pod_le_impl(
        mmap,
        plan,
        path,
        byte_len,
        |mmap, plan, out| scatter(mmap, plan, out, &mut bag.borrow_mut()),
        false,
    )?;
    *warnings = bag.into_inner();
    Ok(bytes)
}

/// Spill the transformed logical selection as row-major little-endian POD to `path`.
///
/// # Errors
///
/// Propagates materialize and I/O failures.
pub(crate) fn transform_spill_f32_le(
    mmap: &[u8],
    plan: &ReadPlan,
    path: &Path,
    stats: &TransformStats,
    warnings: &mut TransformWarnings,
) -> Result<u64, TetError> {
    if let Some(spans) = dense_spill_chunks(plan)? {
        return spill_dense_f32(mmap, plan, path, stats, warnings, &spans);
    }
    let byte_len =
        spill_byte_len_from_elem_count(plan.logical_element_count, f32_le::bytes_from_elem_count)?;
    spill_transformed(
        mmap,
        plan,
        path,
        byte_len,
        warnings,
        |mmap, plan, out, warnings| transform_scatter_fill_f32(mmap, plan, out, stats, warnings),
    )
}

/// Spill the transformed logical selection as row-major `f64` LE to `path`.
///
/// # Errors
///
/// Propagates materialize and I/O failures.
pub(crate) fn transform_spill_f64_le(
    mmap: &[u8],
    plan: &ReadPlan,
    path: &Path,
    stats: &TransformStats,
    warnings: &mut TransformWarnings,
) -> Result<u64, TetError> {
    if let Some(spans) = dense_spill_chunks(plan)? {
        return spill_dense_f64(mmap, plan, path, stats, warnings, &spans);
    }
    let byte_len =
        spill_byte_len_from_elem_count(plan.logical_element_count, f64_le::bytes_from_elem_count)?;
    spill_transformed(
        mmap,
        plan,
        path,
        byte_len,
        warnings,
        |mmap, plan, out, warnings| transform_scatter_fill_f64(mmap, plan, out, stats, warnings),
    )
}
