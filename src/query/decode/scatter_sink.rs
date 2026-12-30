//! Write targets for scattering decoded cells into a logical buffer.

use std::marker::PhantomData;

use crate::catalog::MAX_NDIM;
use crate::query::types::{ReadPlan, TetError};

/// Destination for decoded cells, indexed by logical row-major index.
pub(crate) trait ScatterSink<T: Copy> {
    fn len(&self) -> usize;
    /// Store `v` at `li`. Indices past the end are ignored.
    fn write(&mut self, li: usize, v: T);
}

impl<T: Copy> ScatterSink<T> for &mut [T] {
    #[inline]
    fn len(&self) -> usize {
        <[T]>::len(self)
    }

    #[inline]
    fn write(&mut self, li: usize, v: T) {
        if let Some(slot) = self.get_mut(li) {
            *slot = v;
        }
    }
}

/// Check that no two planned chunks can write the same logical index.
///
/// Chunks sit on one fixed grid, so distinct indices give disjoint global cells. The
/// dense visit path checks only a tile's first coordinate, so each logical extent must
/// also hold every selected coordinate on its axis.
pub(crate) fn validate_disjoint_chunks(plan: &ReadPlan) -> Result<(), TetError> {
    if plan.chunks.len() < 2 {
        return Ok(());
    }
    let ndim = plan.dataset_shape.len();
    if ndim > MAX_NDIM
        || plan.chunk_shape.len() != ndim
        || plan.selection_box_start.len() != ndim
        || plan.selection_box_stop_exclusive.len() != ndim
        || plan.selection_step.len() != ndim
        || plan.logical_selection_shape.len() != ndim
    {
        return Err(TetError::Validation(
            "read_plan geometry fields have inconsistent or unsupported rank".into(),
        ));
    }
    for d in 0..ndim {
        let step = plan.selection_step[d];
        if step == 0 {
            return Err(TetError::Validation(format!(
                "selection step on axis {d} must be at least 1"
            )));
        }
        let span = plan.selection_box_stop_exclusive[d].saturating_sub(plan.selection_box_start[d]);
        let selected = span.div_ceil(step);
        if plan.logical_selection_shape[d] < selected {
            return Err(TetError::Validation(format!(
                "logical extent {} on axis {d} is smaller than the {selected} selected cells; chunks could overlap",
                plan.logical_selection_shape[d]
            )));
        }
    }
    if let Some(c) = plan.chunks.iter().find(|c| c.chunk_index.len() != ndim) {
        return Err(TetError::Validation(format!(
            "chunk_index={:?} rank {} != dataset rank {}",
            c.chunk_index,
            c.chunk_index.len(),
            ndim
        )));
    }
    let overlap = |index: &[u64]| {
        TetError::Validation(format!(
            "read_plan chunks overlap: chunk_index={index:?} appears more than once"
        ))
    };
    // Plans built by the engine are normally in ascending order and need no allocation.
    if plan
        .chunks
        .windows(2)
        .all(|w| w[0].chunk_index < w[1].chunk_index)
    {
        return Ok(());
    }
    let mut indices: Vec<&[u64]> = plan.chunks.iter().map(|c| &c.chunk_index[..]).collect();
    indices.sort_unstable();
    match indices.windows(2).find(|w| w[0] == w[1]) {
        Some(w) => Err(overlap(w[0])),
        None => Ok(()),
    }
}

/// Shared handle that lets chunk workers write their own cells of one buffer.
///
/// Writes go through a raw pointer one cell at a time, so no reference to the
/// buffer exists while workers run.
pub(crate) struct DisjointBuffer<'a, T> {
    ptr: *mut T,
    len: usize,
    _borrow: PhantomData<&'a mut [T]>,
}

impl<T> Clone for DisjointBuffer<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for DisjointBuffer<'_, T> {}

// SAFETY: the constructor's contract keeps concurrent writes on distinct cells.
unsafe impl<T: Send> Send for DisjointBuffer<'_, T> {}
// SAFETY: as above.
unsafe impl<T: Send> Sync for DisjointBuffer<'_, T> {}

impl<'a, T: Copy + Send> DisjointBuffer<'a, T> {
    /// Borrow `out` for concurrent writes by the chunks of `plan`.
    ///
    /// # Safety
    ///
    /// Each chunk of `plan` may be visited by at most one worker at a time, and that
    /// worker may write only the logical indices the chunk visitors yield for it.
    pub(crate) unsafe fn new(plan: &ReadPlan, out: &'a mut [T]) -> Result<Self, TetError> {
        validate_disjoint_chunks(plan)?;
        Ok(Self {
            ptr: out.as_mut_ptr(),
            len: out.len(),
            _borrow: PhantomData,
        })
    }

    /// A buffer with no cells; every write is ignored.
    pub(crate) fn empty() -> Self {
        Self {
            ptr: std::ptr::NonNull::dangling().as_ptr(),
            len: 0,
            _borrow: PhantomData,
        }
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub(crate) fn set(&self, li: usize, v: T) {
        if li < self.len {
            // SAFETY: `li` is in bounds of the exclusively borrowed buffer, and the
            // contract of `new` rules out another thread touching this cell.
            unsafe { self.ptr.add(li).write(v) };
        }
    }

    /// Exclusive slice of `len` cells starting at `start`.
    ///
    /// # Safety
    ///
    /// The caller must be the only writer of `start .. start + len` while the slice lives.
    #[allow(clippy::mut_from_ref)]
    pub(crate) unsafe fn slice_mut(&self, start: usize, len: usize) -> Option<&mut [T]> {
        let end = start.checked_add(len)?;
        if end > self.len {
            return None;
        }
        // SAFETY: `start + len` is in bounds, and the caller holds exclusive write access
        // to this range for the lifetime of the returned slice.
        Some(unsafe { std::slice::from_raw_parts_mut(self.ptr.add(start), len) })
    }
}

impl<T: Copy + Send> ScatterSink<T> for DisjointBuffer<'_, T> {
    #[inline]
    fn len(&self) -> usize {
        self.len
    }

    #[inline]
    fn write(&mut self, li: usize, v: T) {
        self.set(li, v);
    }
}
