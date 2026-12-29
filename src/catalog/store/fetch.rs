//! Range-read planner for sealed `packed.tet` objects (THI-470).

use crate::catalog::history::{HistoryFooterWireV1, footer_json_and_tail_len, footer_metadata_ref};
use crate::catalog::{
    CatalogError, MetadataLimitsV1, ReadAt, TetFileSummaryV1, read_tet_summary_v1,
};
use crate::layout::{SUPERBLOCK_FLAG_HISTORY_FOOTER, SUPERBLOCK_V1_LEN, SuperblockV1};

/// One half-open byte range `[offset, offset+len)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ByteRange {
    pub offset: u64,
    pub len: u64,
}

impl ByteRange {
    #[must_use]
    pub const fn new(offset: u64, len: u64) -> Self {
        Self { offset, len }
    }
}

/// Planned ranges against one store object.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ObjectFetchPlan {
    pub object_key: String,
    pub object_len: u64,
    /// Sorted, merged, non-overlapping ranges.
    pub ranges: Vec<ByteRange>,
}

/// Merge overlapping / adjacent ranges (sort by offset).
#[must_use]
pub fn merge_byte_ranges(ranges: impl IntoIterator<Item = ByteRange>) -> Vec<ByteRange> {
    let mut v: Vec<ByteRange> = ranges.into_iter().filter(|r| r.len > 0).collect();
    if v.is_empty() {
        return v;
    }
    v.sort_by_key(|r| r.offset);
    let mut out = Vec::with_capacity(v.len());
    let mut cur = v[0];
    for r in v.into_iter().skip(1) {
        let cur_end = cur.offset.saturating_add(cur.len);
        if r.offset <= cur_end {
            let r_end = r.offset.saturating_add(r.len);
            cur.len = r_end.saturating_sub(cur.offset).max(cur.len);
        } else {
            out.push(cur);
            cur = r;
        }
    }
    out.push(cur);
    out
}

/// Catalog bootstrap ranges: superblock + dataset directory + full TIDX, then optional EOF footer.
///
/// The footer probe covers only the last 64 KiB. Spilled metadata can start earlier, so use
/// [`read_tet_summary_at_store`] to read a complete catalog.
///
/// # Errors
///
/// Index region past `object_len`.
pub fn plan_catalog_fetch(
    object_len: u64,
    sb: &SuperblockV1,
) -> Result<ObjectFetchPlan, CatalogError> {
    let header_end = sb
        .chunk_index_offset
        .checked_add(sb.chunk_index_length)
        .ok_or(CatalogError::Package("chunk index end overflow"))?;
    if header_end > object_len {
        return Err(CatalogError::TooShort {
            need: usize::try_from(header_end).unwrap_or(usize::MAX),
            got: usize::try_from(object_len).unwrap_or(usize::MAX),
        });
    }
    let mut ranges = vec![ByteRange::new(0, header_end)];
    if sb.flags & SUPERBLOCK_FLAG_HISTORY_FOOTER != 0 && object_len > 0 {
        let probe = object_len.min(64 * 1024);
        ranges.push(ByteRange::new(object_len - probe, probe));
    }
    Ok(ObjectFetchPlan {
        object_key: String::new(),
        object_len,
        ranges: merge_byte_ranges(ranges),
    })
}

/// Fetch `ranges` via [`ReadAt::read_at`] (never `read_all`).
///
/// # Errors
///
/// Store I/O or missing object.
pub fn fetch_ranges(
    store: &dyn ReadAt,
    key: &str,
    ranges: &[ByteRange],
) -> Result<Vec<(ByteRange, Vec<u8>)>, CatalogError> {
    let mut out = Vec::with_capacity(ranges.len());
    for r in ranges {
        let bytes = store.read_at(key, r.offset, r.len)?;
        out.push((*r, bytes));
    }
    Ok(out)
}

/// Read the superblock with a 32-byte range get.
///
/// # Errors
///
/// Layout or store errors.
pub fn read_superblock_at(
    store: &dyn ReadAt,
    key: &str,
    object_len: u64,
) -> Result<SuperblockV1, CatalogError> {
    if object_len < SUPERBLOCK_V1_LEN as u64 {
        return Err(CatalogError::TooShort {
            need: SUPERBLOCK_V1_LEN,
            got: usize::try_from(object_len).unwrap_or(0),
        });
    }
    let bytes = store.read_at(key, 0, SUPERBLOCK_V1_LEN as u64)?;
    let mut arr = [0u8; SUPERBLOCK_V1_LEN];
    arr.copy_from_slice(&bytes);
    // Do not use `read_superblock_v1` here: it validates the index against `data.len()`.
    Ok(SuperblockV1::from_bytes(&arr)?)
}

/// Maximum assembled object size for sparse materialize in this release (MiB).
pub const MAX_ASSEMBLE_OBJECT_MIB: u64 = 64;

/// Materialize `ranges` into a buffer of length `object_len` (unset bytes are zero).
///
/// Used so existing mmap query code can run against store-backed fixtures. Caps at
/// [`MAX_ASSEMBLE_OBJECT_MIB`] — larger objects need a non-assembling execute path later.
///
/// # Errors
///
/// Object too large, store I/O, or range past end.
pub fn assemble_object_from_ranges(
    store: &dyn ReadAt,
    key: &str,
    object_len: u64,
    ranges: &[ByteRange],
) -> Result<Vec<u8>, CatalogError> {
    let max_bytes = MAX_ASSEMBLE_OBJECT_MIB.saturating_mul(1024 * 1024);
    if object_len > max_bytes {
        return Err(CatalogError::Package(
            "packed.tet larger than assemble limit for store-backed query",
        ));
    }
    let len = usize::try_from(object_len).map_err(|_| CatalogError::TooLargeForPlatform {
        field: "object_len",
        value: object_len,
    })?;
    let mut buf = vec![0u8; len];
    fill_ranges(store, key, &mut buf, ranges)?;
    Ok(buf)
}

fn fill_ranges(
    store: &dyn ReadAt,
    key: &str,
    buf: &mut [u8],
    ranges: &[ByteRange],
) -> Result<(), CatalogError> {
    for (range, bytes) in fetch_ranges(store, key, ranges)? {
        let start =
            usize::try_from(range.offset).map_err(|_| CatalogError::TooLargeForPlatform {
                field: "range_offset",
                value: range.offset,
            })?;
        let end = start
            .checked_add(bytes.len())
            .filter(|&e| e <= buf.len())
            .ok_or(CatalogError::Package("assembled range past object_len"))?;
        buf[start..end].copy_from_slice(&bytes);
    }
    Ok(())
}

/// Parts of `want` that `have` (sorted, merged) does not cover.
fn missing_ranges(want: ByteRange, have: &[ByteRange]) -> Vec<ByteRange> {
    let end = want.offset + want.len;
    let mut cur = want.offset;
    let mut out = Vec::new();
    for r in have {
        if cur >= end {
            break;
        }
        if r.offset > cur {
            out.push(ByteRange::new(cur, r.offset.min(end) - cur));
        }
        cur = cur.max(r.offset.saturating_add(r.len));
    }
    if cur < end {
        out.push(ByteRange::new(cur, end - cur));
    }
    out
}

/// [`assemble_object_from_ranges`] plus any footer JSON and spilled metadata that `ranges` miss.
///
/// `ranges` must include the output of [`plan_catalog_fetch`]. Extra reads are capped by
/// [`MetadataLimitsV1`]. A malformed footer is left for the summary parser to report.
pub(crate) fn assemble_query_image(
    store: &dyn ReadAt,
    key: &str,
    object_len: u64,
    sb: &SuperblockV1,
    ranges: &[ByteRange],
) -> Result<Vec<u8>, CatalogError> {
    let mut buf = assemble_object_from_ranges(store, key, object_len, ranges)?;
    if sb.flags & SUPERBLOCK_FLAG_HISTORY_FOOTER == 0 {
        return Ok(buf);
    }
    let Ok(Some(footer_len)) = footer_json_and_tail_len(&buf) else {
        return Ok(buf);
    };
    let limits = MetadataLimitsV1::DEFAULT;
    let mut have = merge_byte_ranges(ranges.iter().copied());

    let footer = ByteRange::new(object_len - footer_len as u64, footer_len as u64);
    let missing = missing_ranges(footer, &have);
    if !missing.is_empty() {
        if footer_len - HistoryFooterWireV1::DEFAULT.tail_len > limits.footer_json_bytes {
            return Err(CatalogError::InvalidWriteSpec(
                "footer JSON exceeds footer_json_bytes limit",
            ));
        }
        fill_ranges(store, key, &mut buf, &missing)?;
        have.push(footer);
        have = merge_byte_ranges(have);
    }

    let Ok(Some(spill)) = footer_metadata_ref(&buf) else {
        return Ok(buf);
    };
    if spill.len > limits.metadata_blob_bytes as u64 {
        return Err(CatalogError::InvalidWriteSpec(
            "metadata spill exceeds metadata_blob_bytes limit",
        ));
    }
    if spill
        .offset
        .checked_add(spill.len)
        .is_some_and(|end| end <= object_len)
    {
        let missing = missing_ranges(ByteRange::new(spill.offset, spill.len), &have);
        fill_ranges(store, key, &mut buf, &missing)?;
    }
    Ok(buf)
}

/// Fetch catalog ranges, including spilled metadata, and parse [`TetFileSummaryV1`] without a
/// full-object `read_all`.
///
/// # Errors
///
/// Layout, assemble limit, oversized metadata spill, or store I/O.
pub fn read_tet_summary_at_store(
    store: &dyn ReadAt,
    key: &str,
    object_len: u64,
) -> Result<TetFileSummaryV1, CatalogError> {
    let sb = read_superblock_at(store, key, object_len)?;
    let plan = plan_catalog_fetch(object_len, &sb)?;
    let buf = assemble_query_image(store, key, object_len, &sb, &plan.ranges)?;
    read_tet_summary_v1(&buf)
}
