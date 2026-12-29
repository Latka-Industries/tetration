//! Per-chunk host decode + device reduce (no full-selection `vec![f32; n]`).
//!
//! When `chunk_count > 1`, decode runs on a worker thread while the main thread
//! reduces the previous chunk on GPU (overlap / async pipeline).
//!
//! This module is only compiled when a GPU feature is enabled (`gpu/mod.rs`).

use std::sync::mpsc;
use std::thread;

use crate::query::decode::chunk_decode::{visit_planned_chunk, visit_planned_chunk_f16};
use crate::query::device::DeviceRoute;
use crate::query::fold::reduction::{ReductionKind, ScalarReductionResult, ValueAccum};
use crate::query::fold::{self, FoldPlanOutcome};
use crate::query::types::{PlannedChunkIo, ReadPlan, TetError};

#[cfg(feature = "tetration-gpu")]
use super::host::CudaDevice;
#[cfg(all(feature = "tetration-metal", target_os = "macos"))]
use super::host::MetalDevice;
#[cfg(feature = "tetration-rocm")]
use super::host::RocmDevice;
use super::host::{GpuScalarReduce, host_partial};

pub(crate) enum StreamingGpuBackend {
    #[cfg(feature = "tetration-gpu")]
    Cuda(usize),
    #[cfg(feature = "tetration-rocm")]
    Rocm(usize),
    #[cfg(all(feature = "tetration-metal", target_os = "macos"))]
    Metal,
    /// Test stand-in: chunks larger than `max_elems` take the CPU fallback.
    #[cfg(test)]
    Fake { max_elems: usize },
    /// Test stand-in that counts the elements it reduces, or fails when `fail` is set.
    #[cfg(all(test, any(feature = "tetration-gpu", feature = "tetration-rocm")))]
    Counted {
        elems: std::sync::Arc<std::sync::atomic::AtomicUsize>,
        fail: bool,
    },
}

impl StreamingGpuBackend {
    pub(crate) fn vram_check_chunk(&self, bytes: usize) -> Result<(), &'static str> {
        match self {
            #[cfg(feature = "tetration-gpu")]
            Self::Cuda(idx) => CudaDevice(*idx).vram_check(bytes),
            #[cfg(feature = "tetration-rocm")]
            Self::Rocm(idx) => RocmDevice(*idx).vram_check(bytes),
            #[cfg(all(feature = "tetration-metal", target_os = "macos"))]
            Self::Metal => MetalDevice.vram_check(bytes),
            #[cfg(test)]
            Self::Fake { max_elems } if bytes / 4 > *max_elems => Err("gpu_vram_exceeded"),
            #[cfg(test)]
            Self::Fake { .. } => Ok(()),
            #[cfg(all(test, any(feature = "tetration-gpu", feature = "tetration-rocm")))]
            Self::Counted { .. } => Ok(()),
        }
    }

    fn reduce_chunk(
        &self,
        vals: &[f32],
        kind: ReductionKind,
    ) -> Result<ScalarReductionResult, &'static str> {
        match self {
            #[cfg(feature = "tetration-gpu")]
            Self::Cuda(idx) => CudaDevice(*idx).reduce_guarded(vals, kind),
            #[cfg(feature = "tetration-rocm")]
            Self::Rocm(idx) => RocmDevice(*idx).reduce_guarded(vals, kind),
            #[cfg(all(feature = "tetration-metal", target_os = "macos"))]
            Self::Metal => MetalDevice.reduce_guarded(vals, kind),
            #[cfg(test)]
            Self::Fake { .. } => Ok(host_partial(vals, kind)),
            #[cfg(all(test, any(feature = "tetration-gpu", feature = "tetration-rocm")))]
            Self::Counted { fail: true, .. } => Err("gpu_runtime_error"),
            #[cfg(all(test, any(feature = "tetration-gpu", feature = "tetration-rocm")))]
            Self::Counted { elems, .. } => {
                elems.fetch_add(vals.len(), std::sync::atomic::Ordering::Relaxed);
                Ok(host_partial(vals, kind))
            }
        }
    }
}

pub(crate) struct StreamingFoldRequest<'a> {
    pub backend: StreamingGpuBackend,
    pub used: &'static str,
    pub cuda_device: Option<usize>,
    pub mmap: &'a [u8],
    pub plan: &'a ReadPlan,
    pub max_preview: usize,
    pub kind: ReductionKind,
    pub route: DeviceRoute,
    pub f16_input: bool,
}

pub(crate) struct StreamingFoldSubsetRequest<'a> {
    pub fold: StreamingFoldRequest<'a>,
    pub chunk_indices: Option<&'a [usize]>,
    pub pipeline: bool,
}

pub(crate) fn try_streaming_f32_fold(
    fold: StreamingFoldRequest<'_>,
) -> Result<(FoldPlanOutcome, DeviceRoute), &'static str> {
    let pipeline = fold.plan.chunks.len() > 1;
    streaming_fold_chunk_subset(StreamingFoldSubsetRequest {
        fold,
        chunk_indices: None,
        pipeline,
    })
}

/// Fold a subset of planned chunks (or all when `chunk_indices` is `None`).
pub(crate) fn streaming_fold_chunk_subset(
    req: StreamingFoldSubsetRequest<'_>,
) -> Result<(FoldPlanOutcome, DeviceRoute), &'static str> {
    let StreamingFoldSubsetRequest {
        fold:
            StreamingFoldRequest {
                backend,
                used,
                cuda_device,
                mmap,
                plan,
                max_preview,
                kind,
                route,
                f16_input,
            },
        chunk_indices,
        pipeline,
    } = req;

    if matches!(kind, ReductionKind::Var | ReductionKind::Std) {
        return streaming_cpu_value_fold(
            &StreamingFoldRequest {
                backend,
                used,
                cuda_device,
                mmap,
                plan,
                max_preview,
                kind,
                route,
                f16_input,
            },
            chunk_indices,
        );
    }

    let indices: Vec<usize> = match chunk_indices {
        Some(ix) => ix.to_vec(),
        None => (0..plan.chunks.len()).collect(),
    };

    let n = plan.logical_element_count;
    let preview_cap = max_preview.min(n);
    let mut preview = vec![0.0_f32; preview_cap];
    let mut gpu_acc = ScalarReductionResult::default_fields(0);
    let mut total_bytes_read_from_disk = 0u64;

    let mut pass = ChunkFoldPass {
        io: ChunkFoldIo {
            mmap,
            plan,
            indices: &indices,
            preview_cap,
            preview: &mut preview,
            kind,
            backend: &backend,
            f16_input,
        },
        accum: ChunkFoldAccum {
            gpu_acc: &mut gpu_acc,
            total_bytes: &mut total_bytes_read_from_disk,
        },
    };

    let use_pipeline = pipeline && indices.len() > 1;
    if use_pipeline {
        fold_chunks_pipelined(&mut pass)?;
    } else {
        fold_chunks_sequential(&mut pass)?;
    }

    if gpu_acc.element_count == 0 {
        return Err("gpu_empty_selection");
    }

    let operation = gpu_acc.finalize_merged(kind).into();

    fold::shared::require_fold_input(n > 0).map_err(|_| "gpu_empty_selection")?;

    let outcome = fold::shared::build_fold_plan_outcome(
        preview,
        max_preview,
        n,
        total_bytes_read_from_disk,
        operation,
    );
    let ok_route = DeviceRoute {
        requested: route.requested,
        used,
        fallback_reason: None,
        gpu_reduce: true,
        gpu_pipeline: use_pipeline,
        gpu_multi: route.gpu_multi,
        cuda_device,
    };
    Ok((outcome, ok_route))
}

struct ChunkPayload {
    bytes: u64,
    vals: Vec<f32>,
    /// `(logical index, value)` pairs that fall inside the preview.
    preview: Vec<(usize, f32)>,
}

struct ChunkFoldIo<'a> {
    mmap: &'a [u8],
    plan: &'a ReadPlan,
    indices: &'a [usize],
    preview_cap: usize,
    preview: &'a mut [f32],
    kind: ReductionKind,
    backend: &'a StreamingGpuBackend,
    f16_input: bool,
}

struct ChunkFoldAccum<'a> {
    gpu_acc: &'a mut ScalarReductionResult,
    total_bytes: &'a mut u64,
}

struct ChunkFoldPass<'a, 'b> {
    io: ChunkFoldIo<'a>,
    accum: ChunkFoldAccum<'b>,
}

struct ReadPlanGeom {
    dataset_shape: Vec<u64>,
    chunk_shape: Vec<u64>,
    selection_box_start: Vec<u64>,
    selection_box_stop_exclusive: Vec<u64>,
    selection_step: Vec<u64>,
    logical_selection_shape: Vec<u64>,
    logical_element_count: usize,
    chunk_touch_policy: crate::query::types::ChunkTouchPolicy,
}

impl ReadPlanGeom {
    fn from_plan(plan: &ReadPlan) -> Self {
        Self {
            dataset_shape: plan.dataset_shape.clone(),
            chunk_shape: plan.chunk_shape.clone(),
            selection_box_start: plan.selection_box_start.clone(),
            selection_box_stop_exclusive: plan.selection_box_stop_exclusive.clone(),
            selection_step: plan.selection_step.clone(),
            logical_selection_shape: plan.logical_selection_shape.clone(),
            logical_element_count: plan.logical_element_count,
            chunk_touch_policy: plan.chunk_touch_policy,
        }
    }
}

fn fold_chunks_sequential(pass: &mut ChunkFoldPass<'_, '_>) -> Result<(), &'static str> {
    let ChunkFoldPass { io, accum } = pass;
    for &i in io.indices {
        let c = &io.plan.chunks[i];
        let (chunk_bytes, vals) = collect_planned_chunk_values(
            io.mmap,
            io.plan,
            c,
            io.preview_cap,
            io.preview,
            io.f16_input,
        )
        .map_err(|_| "gpu_host_decode_failed")?;
        *accum.total_bytes = accum
            .total_bytes
            .checked_add(chunk_bytes)
            .ok_or("gpu_host_decode_failed")?;
        reduce_chunk_payload(&vals, chunk_bytes, io.kind, io.backend, accum.gpu_acc)?;
    }
    Ok(())
}

fn fold_chunks_pipelined(pass: &mut ChunkFoldPass<'_, '_>) -> Result<(), &'static str> {
    let ChunkFoldPass { io, accum } = pass;
    let (work_tx, work_rx) = mpsc::sync_channel::<Result<ChunkPayload, TetError>>(2);
    let plan_chunks = io.plan.chunks.clone();
    let plan_geom = ReadPlanGeom::from_plan(io.plan);
    let preview_cap = io.preview_cap;
    let f16_input = io.f16_input;

    let decode_indices = io.indices.to_vec();
    let mmap_vec = io.mmap.to_vec();
    let decode_handle = thread::spawn(move || {
        let plan = rebuild_plan_for_decode(&plan_chunks, plan_geom);
        for &i in &decode_indices {
            let c = plan.chunks[i].clone();
            let mut preview = Vec::new();
            let payload = collect_chunk_with(&mmap_vec, &plan, &c, f16_input, |li, v| {
                if li < preview_cap {
                    preview.push((li, v));
                }
            })
            .map(|(bytes, vals)| ChunkPayload {
                bytes,
                vals,
                preview,
            });
            if work_tx.send(payload).is_err() {
                break;
            }
        }
    });

    for payload in work_rx {
        let ChunkPayload {
            bytes,
            vals,
            preview,
        } = payload.map_err(|_| "gpu_host_decode_failed")?;
        for (li, v) in preview {
            io.preview[li] = v;
        }
        *accum.total_bytes = accum
            .total_bytes
            .checked_add(bytes)
            .ok_or("gpu_host_decode_failed")?;
        reduce_chunk_payload(&vals, bytes, io.kind, io.backend, accum.gpu_acc)?;
    }
    decode_handle.join().map_err(|_| "gpu_runtime_error")?;
    Ok(())
}

fn rebuild_plan_for_decode(chunks: &[PlannedChunkIo], geom: ReadPlanGeom) -> ReadPlan {
    ReadPlan {
        chunk_touch_policy: geom.chunk_touch_policy,
        chunk_count: chunks.len(),
        zone_filter_skipped_chunks: 0,
        index_filter_skipped_chunks: 0,
        total_stored_bytes: chunks.iter().map(|c| c.stored_byte_len).sum(),
        chunks: chunks.to_vec(),
        dataset_shape: geom.dataset_shape,
        chunk_shape: geom.chunk_shape,
        selection_box_start: geom.selection_box_start,
        selection_box_stop_exclusive: geom.selection_box_stop_exclusive,
        selection_step: geom.selection_step,
        logical_selection_shape: geom.logical_selection_shape,
        logical_element_count: geom.logical_element_count,
        cell_filter: None,
        label_eq: None,
        label_group_remap: None,
        dataset_fill: None,
    }
}

fn reduce_chunk_payload(
    vals: &[f32],
    _chunk_bytes: u64,
    kind: ReductionKind,
    backend: &StreamingGpuBackend,
    gpu_acc: &mut ScalarReductionResult,
) -> Result<(), &'static str> {
    if vals.is_empty() {
        return Ok(());
    }
    let chunk_bytes_usize = vals
        .len()
        .checked_mul(4)
        .ok_or("gpu_logical_bytes_overflow")?;
    let part = if backend.vram_check_chunk(chunk_bytes_usize).is_ok() {
        backend.reduce_chunk(vals, kind)?
    } else {
        host_partial(vals, kind)
    };
    gpu_acc.merge_partial(&part, kind);
    Ok(())
}

fn streaming_cpu_value_fold(
    fold: &StreamingFoldRequest<'_>,
    chunk_indices: Option<&[usize]>,
) -> Result<(FoldPlanOutcome, DeviceRoute), &'static str> {
    let used = fold.used;
    let cuda_device = fold.cuda_device;
    let mmap = fold.mmap;
    let plan = fold.plan;
    let max_preview = fold.max_preview;
    let kind = fold.kind;
    let route = &fold.route;
    let f16_input = fold.f16_input;

    let indices: Vec<usize> = match chunk_indices {
        Some(ix) => ix.to_vec(),
        None => (0..plan.chunks.len()).collect(),
    };
    let n = plan.logical_element_count;
    let preview_cap = max_preview.min(n);
    let mut preview = vec![0.0_f32; preview_cap];
    let mut value = ValueAccum::default();
    let mut total_bytes_read_from_disk = 0u64;

    for &i in &indices {
        let c = &plan.chunks[i];
        let (chunk_bytes, vals) = collect_planned_chunk_values(
            mmap,
            plan,
            c,
            preview_cap,
            preview.as_mut_slice(),
            f16_input,
        )
        .map_err(|_| "gpu_host_decode_failed")?;
        total_bytes_read_from_disk = total_bytes_read_from_disk
            .checked_add(chunk_bytes)
            .ok_or("gpu_host_decode_failed")?;
        if matches!(kind, ReductionKind::Var | ReductionKind::Std) {
            value.push_f32_le_bytes(bytemuck::cast_slice(&vals), ReductionKind::Var);
        } else {
            fold_values_into_cpu_accum(&vals, kind, &mut value);
        }
    }

    if value.is_empty() {
        return Err("gpu_empty_selection");
    }

    fold::shared::require_fold_input(n > 0).map_err(|_| "gpu_empty_selection")?;

    let operation = value.finish_scalar(kind).into();
    let outcome = fold::shared::build_fold_plan_outcome(
        preview,
        max_preview,
        n,
        total_bytes_read_from_disk,
        operation,
    );
    let ok_route = DeviceRoute {
        requested: route.requested,
        used,
        fallback_reason: None,
        gpu_reduce: true,
        gpu_pipeline: false,
        gpu_multi: route.gpu_multi,
        cuda_device,
    };
    Ok((outcome, ok_route))
}

pub(crate) fn collect_planned_chunk_values(
    mmap: &[u8],
    plan: &ReadPlan,
    c: &PlannedChunkIo,
    preview_cap: usize,
    preview: &mut [f32],
    f16_input: bool,
) -> Result<(u64, Vec<f32>), TetError> {
    collect_chunk_with(mmap, plan, c, f16_input, |li, v| {
        if li < preview_cap {
            preview[li] = v;
        }
    })
}

pub(crate) fn collect_chunk_with(
    mmap: &[u8],
    plan: &ReadPlan,
    c: &PlannedChunkIo,
    f16_input: bool,
    mut on_value: impl FnMut(usize, f32),
) -> Result<(u64, Vec<f32>), TetError> {
    let mut vals = Vec::new();
    let mut push = |li: usize, v: f32| {
        on_value(li, v);
        vals.push(v);
        Ok(())
    };
    let bytes = if f16_input {
        visit_planned_chunk_f16(mmap, plan, c, |li, v| push(li, f32::from(v)))?
    } else {
        visit_planned_chunk(mmap, plan, c, push)?
    };
    Ok((bytes, vals))
}

fn fold_values_into_cpu_accum(vals: &[f32], kind: ReductionKind, value: &mut ValueAccum) {
    for &v in vals {
        match kind {
            ReductionKind::ArgMin | ReductionKind::ArgMax => {
                unreachable!("gpu streaming does not support argmin/argmax")
            }
            _ => value.push_kind(f64::from(v), kind),
        }
    }
}

/// Partial fold over a chunk index subset (no preview), for multi-GPU merge.
#[cfg(any(feature = "tetration-gpu", feature = "tetration-rocm"))]
pub(crate) fn streaming_fold_partial_driver(
    backend: &StreamingGpuBackend,
    mmap: &[u8],
    plan: &ReadPlan,
    kind: ReductionKind,
    f16_input: bool,
    chunk_indices: &[usize],
) -> Result<(ScalarReductionResult, u64), &'static str> {
    let mut gpu_acc = ScalarReductionResult::default_fields(0);
    let mut total = 0u64;
    let preview: &mut [f32] = &mut [];
    let mut pass = ChunkFoldPass {
        io: ChunkFoldIo {
            mmap,
            plan,
            indices: chunk_indices,
            preview_cap: 0,
            preview,
            kind,
            backend,
            f16_input,
        },
        accum: ChunkFoldAccum {
            gpu_acc: &mut gpu_acc,
            total_bytes: &mut total,
        },
    };
    fold_chunks_sequential(&mut pass)?;
    if gpu_acc.element_count == 0 {
        return Ok((ScalarReductionResult::default_fields(0), total));
    }
    Ok((gpu_acc.finalize_merged(kind), total))
}
