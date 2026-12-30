//! Scalar folds over raw chunks through positional reads.
//!
//! Reading into a small reused buffer avoids the page faults of a freshly mapped file,
//! which dominate large scans and contend across parallel workers.

use std::fs::File;
use std::sync::Arc;

use crate::catalog::CHUNK_PAYLOAD_CODEC_V1;
use crate::catalog::mapped_files::{mapped_file, read_exact_at};
use crate::query::decode::dense_visit::dense_tile_logical_base;
use crate::query::decode::scatter_sink::ScatterSink;
use crate::query::fold::reduction::{ReductionKind, ValueAccum};
use crate::query::types::{PlannedChunkIo, ReadPlan, TetError};

use super::elem::FoldChunkElem;
use super::prepare::prepare_chunk;

const READ_BYTES: usize = 256 * 1024;

/// Smaller chunks stay on the mapping, where a syscall per chunk costs more than it saves.
const MIN_CHUNK_BYTES: u64 = 256 * 1024;

/// A validated raw chunk that lies fully inside the selection.
#[derive(Clone, Copy)]
pub(crate) struct BufferedChunk {
    offset: u64,
    len: usize,
    li_base: usize,
}

impl BufferedChunk {
    /// `None` when the chunk needs the general fold path.
    pub(crate) fn new<E: FoldChunkElem>(
        mmap: &[u8],
        plan: &ReadPlan,
        c: &PlannedChunkIo,
    ) -> Result<Option<Self>, TetError> {
        if c.raw_byte_len < MIN_CHUNK_BYTES || !CHUNK_PAYLOAD_CODEC_V1.is_raw(c.codec) {
            return Ok(None);
        }
        // Validates bounds and shape without reading the payload.
        let prep = prepare_chunk::<E>(mmap, plan, c)?;
        let base = dense_tile_logical_base(plan, &prep.chunk_coord[..prep.ndim], &prep.tile)?;
        Ok(base.map(|li_base| Self {
            offset: c.payload_offset,
            len: prep.raw_bytes.len(),
            li_base,
        }))
    }

    /// Split into pieces of at most `max` bytes (`max` must be a multiple of 8).
    pub(crate) fn pieces<E: FoldChunkElem>(self, max: usize) -> impl Iterator<Item = Self> {
        (0..self.len).step_by(max).map(move |start| Self {
            offset: self.offset + start as u64,
            len: max.min(self.len - start),
            li_base: self.li_base + start / E::ELEM_SIZE,
        })
    }
}

/// File handle behind a mapping plus a reusable read buffer.
pub(crate) struct BufferedFold {
    file: Arc<File>,
    buf: Vec<u64>,
}

impl BufferedFold {
    /// `None` when `mmap` has no retained handle or the fold cannot use bulk reads.
    pub(crate) fn open(mmap: &[u8], plan: &ReadPlan, kind: ReductionKind) -> Option<Self> {
        if plan.cell_filter.is_some()
            || plan.label_eq.is_some()
            || matches!(
                kind,
                ReductionKind::Count | ReductionKind::ArgMin | ReductionKind::ArgMax
            )
        {
            return None;
        }
        mapped_file(mmap).map(|file| Self {
            file,
            buf: Vec::new(),
        })
    }

    /// Another reader over the same handle, for a separate worker.
    pub(crate) fn fork(&self) -> Self {
        Self {
            file: Arc::clone(&self.file),
            buf: Vec::new(),
        }
    }

    pub(crate) fn fold<E: FoldChunkElem>(
        &mut self,
        chunk: BufferedChunk,
        kind: ReductionKind,
        value: &mut ValueAccum,
        mut preview: impl ScatterSink<E>,
    ) -> Result<u64, TetError> {
        let cap = READ_BYTES.min(chunk.len);
        if self.buf.len() < cap.div_ceil(8) {
            self.buf.resize(cap.div_ceil(8), 0);
        }
        let bytes = bytemuck::cast_slice_mut::<u64, u8>(&mut self.buf);
        let mut done = 0;
        while done < chunk.len {
            let rest_shown = preview.len() > chunk.li_base + done / E::ELEM_SIZE;
            if !rest_shown && value.skip_if_decided((chunk.len - done) / E::ELEM_SIZE, kind) {
                break;
            }
            let window = &mut bytes[..cap.min(chunk.len - done)];
            read_exact_at(&self.file, window, chunk.offset + done as u64)
                .map_err(|e| TetError::Validation(format!("chunk read failed: {e}")))?;
            E::push_le_bytes(value, window, kind);
            let li = chunk.li_base + done / E::ELEM_SIZE;
            let shown = preview
                .len()
                .saturating_sub(li)
                .min(window.len() / E::ELEM_SIZE);
            for k in 0..shown {
                preview.write(li + k, E::read_at(window, k));
            }
            done += window.len();
        }
        Ok(chunk.len as u64)
    }
}
