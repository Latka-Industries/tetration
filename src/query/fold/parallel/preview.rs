//! Shared preview buffer for parallel folds.

use crate::query::decode::scatter_sink::DisjointBuffer;
use crate::query::fold::shared::FoldPreviewBuffer;
use crate::query::types::{ReadPlan, TetError};
use crate::utils::dtype::ElementDtype;

/// Typed handle through which chunk workers fill a fold preview.
#[derive(Clone, Copy)]
pub(crate) enum ParallelPreview<'a> {
    Off,
    F32(DisjointBuffer<'a, f32>),
    F64(DisjointBuffer<'a, f64>),
    F16(DisjointBuffer<'a, half::f16>),
    I32(DisjointBuffer<'a, i32>),
    I64(DisjointBuffer<'a, i64>),
    U8(DisjointBuffer<'a, u8>),
    U16(DisjointBuffer<'a, u16>),
    I16(DisjointBuffer<'a, i16>),
    U32(DisjointBuffer<'a, u32>),
    U64(DisjointBuffer<'a, u64>),
}

/// # Safety
///
/// Same contract as [`DisjointBuffer::new`].
unsafe fn share<'a, T: Copy + Send>(
    plan: &ReadPlan,
    out: &'a mut [T],
    wrap: fn(DisjointBuffer<'a, T>) -> ParallelPreview<'a>,
) -> Result<ParallelPreview<'a>, TetError> {
    if out.is_empty() {
        return Ok(ParallelPreview::Off);
    }
    // SAFETY: forwarded from the caller.
    Ok(wrap(unsafe { DisjointBuffer::new(plan, out)? }))
}

impl<'a> ParallelPreview<'a> {
    /// Share `preview` between the chunk workers of `plan`.
    ///
    /// # Safety
    ///
    /// Same contract as [`DisjointBuffer::new`].
    pub(crate) unsafe fn new(
        plan: &ReadPlan,
        preview: &'a mut FoldPreviewBuffer,
    ) -> Result<Self, TetError> {
        // SAFETY: forwarded from the caller.
        unsafe {
            match preview {
                FoldPreviewBuffer::F32(v) => share(plan, v, Self::F32),
                FoldPreviewBuffer::F64(v) => share(plan, v, Self::F64),
                FoldPreviewBuffer::F16(v) => share(plan, v, Self::F16),
                FoldPreviewBuffer::I32(v) => share(plan, v, Self::I32),
                FoldPreviewBuffer::I64(v) => share(plan, v, Self::I64),
                FoldPreviewBuffer::U8(v) => share(plan, v, Self::U8),
                FoldPreviewBuffer::U16(v) => share(plan, v, Self::U16),
                FoldPreviewBuffer::I16(v) => share(plan, v, Self::I16),
                FoldPreviewBuffer::U32(v) => share(plan, v, Self::U32),
                FoldPreviewBuffer::U64(v) => share(plan, v, Self::U64),
            }
        }
    }

    /// The `f32` cells, or an empty buffer when this preview holds another type.
    pub(crate) fn f32_cells(self) -> DisjointBuffer<'a, f32> {
        match self {
            Self::F32(b) => b,
            _ => DisjointBuffer::empty(),
        }
    }

    /// The `f64` cells, or an empty buffer when this preview holds another type.
    pub(crate) fn f64_cells(self) -> DisjointBuffer<'a, f64> {
        match self {
            Self::F64(b) => b,
            _ => DisjointBuffer::empty(),
        }
    }

    /// Store `v` at `li`, converted to the preview's type.
    #[inline]
    pub(crate) fn write(self, li: usize, v: f64) {
        match self {
            Self::Off => {}
            Self::F32(b) => b.set(li, v as f32),
            Self::F64(b) => b.set(li, v),
            Self::F16(b) => {
                if li < b.len() {
                    b.set(li, half::f16::from_f64(v));
                }
            }
            Self::I32(b) => b.set(li, v as i32),
            Self::I64(b) => b.set(li, v as i64),
            Self::U8(b) => b.set(li, v.clamp(0., 255.) as u8),
            Self::U16(b) => b.set(li, v.clamp(0., 65535.) as u16),
            Self::I16(b) => b.set(li, v.clamp(f64::from(i16::MIN), f64::from(i16::MAX)) as i16),
            Self::U32(b) => b.set(li, v.clamp(0., f64::from(u32::MAX)) as u32),
            Self::U64(b) => b.set(li, v.max(0.) as u64),
        }
    }
}

/// Allocate a preview of `cap` cells: NaN for floats, 0 for integers.
pub(crate) fn allocate_preview(dtype: ElementDtype, cap: usize) -> FoldPreviewBuffer {
    match dtype {
        ElementDtype::F32 => FoldPreviewBuffer::F32(vec![f32::NAN; cap]),
        ElementDtype::F64 => FoldPreviewBuffer::F64(vec![f64::NAN; cap]),
        ElementDtype::F16 => FoldPreviewBuffer::F16(vec![half::f16::NAN; cap]),
        ElementDtype::I32 => FoldPreviewBuffer::I32(vec![0; cap]),
        ElementDtype::I64 => FoldPreviewBuffer::I64(vec![0; cap]),
        ElementDtype::U8 => FoldPreviewBuffer::U8(vec![0; cap]),
        ElementDtype::U16 => FoldPreviewBuffer::U16(vec![0; cap]),
        ElementDtype::I16 => FoldPreviewBuffer::I16(vec![0; cap]),
        ElementDtype::U32 => FoldPreviewBuffer::U32(vec![0; cap]),
        ElementDtype::U64 => FoldPreviewBuffer::U64(vec![0; cap]),
    }
}
