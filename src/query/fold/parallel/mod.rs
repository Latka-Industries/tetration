//! Parallel chunk-streaming scalar, partial-axis, and windowed folds (Rayon).
//!
//! Workers visit planned chunks concurrently. Preview buffers are shared through
//! `preview::ParallelPreview`, which rejects plans whose chunks could overlap and
//! writes each cell without forming a reference to the whole buffer.

mod merge;
mod partial;
mod preview;
mod scalar;
mod window;
mod workers;

#[cfg(test)]
pub(crate) use partial::partial_state_cells;
pub(crate) use partial::{
    fold_partial_float_accums_parallel, fold_read_plan_partial_operation_f64_parallel,
    fold_read_plan_partial_operation_parallel,
};
pub(crate) use scalar::{
    fold_read_plan_scalar_operation_f16_parallel, fold_read_plan_scalar_operation_f64_parallel,
    fold_read_plan_scalar_operation_int_parallel, fold_read_plan_scalar_operation_parallel,
    fold_scalar_float_accum_parallel,
};
pub(crate) use window::{parallel_window_memory_ok, scan_window_cells_parallel};
pub(crate) use workers::{use_parallel_fold, with_fold_workers};
