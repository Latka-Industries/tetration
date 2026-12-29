//! Export a `.tet` file to a Zarr v3 directory store.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use serde_json::json;

use crate::catalog::{
    CHUNK_PAYLOAD_CODEC_V1, CatalogError, ChunkIndexEntryV1, DatasetRecordV1, TetFileSummaryV1,
    tile,
};
use crate::utils::dtype::ElementDtype;
use crate::utils::zarr_dtype::element_dtype_zarr_v3_name;

use super::common::{
    ExportError, ExportProgress, ExportReport, chunks_for_dataset, dataset_footer_attrs,
    element_dtype, element_dtype_wire_label, finish_report, open_summary, shape_as_usize,
};

/// Export a mapped `.tet` to a Zarr v3 directory store.
///
/// Full chunks are copied as stored. Partial edge chunks are padded with the fill value (0)
/// to the full chunk shape, and recompressed when the dataset uses zstd. A chunk axis longer
/// than the array is trimmed to the array length.
///
/// # Errors
///
/// Returns [`ExportError`] when the file cannot be read, `output` is non-empty, or a dataset dtype
/// is unsupported for Zarr v3.
pub fn export_tet_to_zarr(input: &Path, output: &Path) -> Result<ExportReport, ExportError> {
    export_tet_to_zarr_with_progress(input, output, None::<fn(ExportProgress)>)
}

/// Like [`export_tet_to_zarr`], invoking `progress` after each chunk file is written.
///
/// # Errors
///
/// Same as [`export_tet_to_zarr`].
pub fn export_tet_to_zarr_with_progress(
    input: &Path,
    output: &Path,
    mut progress: Option<impl FnMut(ExportProgress)>,
) -> Result<ExportReport, ExportError> {
    let started = Instant::now();
    ensure_empty_output_dir(output)?;
    let (mmap, summary) = open_summary(input)?;
    write_root_group(output)?;
    let chunks_total = summary.chunks.len() as u64;

    let mut chunks_done = 0u64;
    for (ds_id, ds) in summary.datasets.iter().enumerate() {
        let wire_id = u64::try_from(ds_id).map_err(|_| {
            ExportError::Catalog(CatalogError::TooLargeForPlatform {
                field: "dataset_id",
                value: ds_id as u64,
            })
        })?;
        let chunks = chunks_for_dataset(&summary, wire_id);
        export_dataset(&mmap, output, ds, &chunks, &summary)?;
        for _ in &chunks {
            chunks_done += 1;
            if let Some(ref mut cb) = progress {
                cb(ExportProgress {
                    chunks_done,
                    chunks_total,
                    dataset: ds.name.clone(),
                });
            }
        }
    }

    Ok(finish_report(input, output, &summary, chunks_done, started))
}

fn ensure_empty_output_dir(path: &Path) -> Result<(), ExportError> {
    if path.exists() {
        let mut entries = fs::read_dir(path)?;
        if entries.next().is_some() {
            return Err(ExportError::OutputNotEmpty {
                path: path.display().to_string(),
            });
        }
    } else {
        fs::create_dir_all(path)?;
    }
    Ok(())
}

fn write_root_group(store: &Path) -> Result<(), ExportError> {
    let meta = json!({
        "zarr_format": 3,
        "node_type": "group",
        "attributes": {
            "tetration_export": env!("CARGO_PKG_VERSION"),
        }
    });
    write_json_file(&store.join("zarr.json"), &meta)
}

fn export_dataset(
    mmap: &[u8],
    store: &Path,
    ds: &DatasetRecordV1,
    chunks: &[&ChunkIndexEntryV1],
    summary: &TetFileSummaryV1,
) -> Result<(), ExportError> {
    let elem = element_dtype(ds)?;
    ensure_group_chain(store, &ds.name)?;
    let array_dir = array_dir_for_name(store, &ds.name);
    fs::create_dir_all(&array_dir)?;

    let zstd = chunks
        .first()
        .is_some_and(|c| CHUNK_PAYLOAD_CODEC_V1.is_zstd(c.codec));
    if chunks
        .iter()
        .any(|c| CHUNK_PAYLOAD_CODEC_V1.is_zstd(c.codec) != zstd)
    {
        return Err(ExportError::Zarr(format!(
            "dataset `{}` mixes raw and zstd chunk codecs; re-export with one codec",
            ds.name
        )));
    }

    let attrs = dataset_export_attrs(summary, &ds.name, elem);
    // An axis longer than the array still holds one chunk. Trimming it keeps the grid,
    // avoids padding that axis, and matches the grid the importer expects.
    let chunk_shape: Vec<u64> = ds
        .chunk_shape
        .iter()
        .zip(&ds.shape)
        .map(|(&c, &n)| c.min(n))
        .collect();
    let meta = array_zarr_json(ds, &chunk_shape, elem, zstd, &attrs);
    write_json_file(&array_dir.join("zarr.json"), &meta)?;

    for entry in chunks {
        write_chunk_file(mmap, &array_dir, ds, &chunk_shape, elem, entry)?;
    }
    Ok(())
}

fn dataset_export_attrs(
    summary: &TetFileSummaryV1,
    name: &str,
    elem: ElementDtype,
) -> BTreeMap<String, serde_json::Value> {
    let mut attrs = BTreeMap::new();
    attrs.insert(
        "tetration_dtype".into(),
        json!(element_dtype_wire_label(elem)),
    );
    for (k, v) in dataset_footer_attrs(summary, name) {
        attrs.insert(k, json!(v));
    }
    attrs
}

fn array_zarr_json(
    ds: &DatasetRecordV1,
    chunk_shape: &[u64],
    elem: ElementDtype,
    zstd: bool,
    attributes: &BTreeMap<String, serde_json::Value>,
) -> serde_json::Value {
    let data_type = element_dtype_zarr_v3_name(elem);
    let fill_value: serde_json::Value = if elem.is_integer() {
        json!(0)
    } else {
        json!(0.0)
    };
    let mut codecs = vec![json!({
        "name": "bytes",
        "configuration": { "endian": "little" }
    })];
    if zstd {
        codecs.push(json!({
            "name": "zstd",
            "configuration": { "level": 0, "checksum": false }
        }));
    }
    json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": ds.shape,
        "data_type": data_type,
        "chunk_grid": {
            "name": "regular",
            "configuration": { "chunk_shape": chunk_shape }
        },
        "chunk_key_encoding": {
            "name": "default",
            "configuration": { "separator": "/" }
        },
        "fill_value": fill_value,
        "codecs": codecs,
        "attributes": attributes,
        "storage_transformers": []
    })
}

fn write_chunk_file(
    mmap: &[u8],
    array_dir: &Path,
    ds: &DatasetRecordV1,
    chunk_shape: &[u64],
    elem: ElementDtype,
    entry: &ChunkIndexEntryV1,
) -> Result<(), ExportError> {
    let ndim = ds.shape.len();
    let start = usize_from_u64("payload_offset", entry.payload_offset)?;
    let end = start
        .checked_add(usize_from_u64("stored_byte_len", entry.stored_byte_len)?)
        .ok_or_else(|| ExportError::Zarr("chunk payload span overflow".into()))?;
    if end > mmap.len() {
        return Err(ExportError::Catalog(CatalogError::PayloadOutOfBounds {
            file_len: mmap.len() as u64,
            start: entry.payload_offset,
            end: end as u64,
        }));
    }
    let payload = &mmap[start..end];
    if !CHUNK_PAYLOAD_CODEC_V1.is_supported(entry.codec) {
        return Err(ExportError::Catalog(CatalogError::UnsupportedCodec {
            codec: entry.codec,
        }));
    }

    let extent = tile::tile_extent(&ds.shape, &ds.chunk_shape, &entry.chunk_index[..ndim], ndim);
    let payload = if extent == chunk_shape {
        Cow::Borrowed(payload)
    } else {
        let raw = CHUNK_PAYLOAD_CODEC_V1.decode_tile_payload(
            payload,
            entry.raw_byte_len,
            entry.stored_byte_len,
            entry.codec,
        )?;
        let padded = pad_tile(&raw, &extent, chunk_shape, elem)?;
        Cow::Owned(CHUNK_PAYLOAD_CODEC_V1.encode_tile_payload(entry.codec, padded)?)
    };

    let mut path = array_dir.join("c");
    for d in 0..ndim {
        path.push(entry.chunk_index[d].to_string());
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&path, payload)?;
    Ok(())
}

/// Place a row-major partial tile at the origin of a full-size chunk.
///
/// Cells outside the tile stay zero, which is the `fill_value` written to `zarr.json`.
fn pad_tile(
    raw: &[u8],
    extent: &[u64],
    chunk_shape: &[u64],
    elem: ElementDtype,
) -> Result<Vec<u8>, ExportError> {
    let byte_len = |shape: &[u64]| {
        elem.tensor_bytes_for_shape(shape)
            .ok_or(CatalogError::InvalidWriteSpec("chunk byte length overflow"))
    };
    let expect = byte_len(extent)?;
    if raw.len() as u64 != expect {
        return Err(ExportError::Catalog(CatalogError::DecodedLengthMismatch {
            decoded: raw.len(),
            raw: expect,
        }));
    }
    let full_len = usize_from_u64("chunk_bytes", byte_len(chunk_shape)?)?;
    let mut full = vec![0u8; full_len];

    let extent = shape_as_usize(extent)?;
    let chunk = shape_as_usize(chunk_shape)?;
    let (Some((&row, outer)), Some((&full_row, _))) = (extent.split_last(), chunk.split_last())
    else {
        return Ok(full);
    };
    let row_bytes = row * elem.elem_size();
    let stride = full_row * elem.elem_size();
    if row_bytes == 0 {
        return Ok(full);
    }
    let mut at = vec![0usize; outer.len()];
    for src in raw.chunks_exact(row_bytes) {
        let dst = at.iter().zip(&chunk).fold(0, |acc, (&i, &n)| acc * n + i) * stride;
        full[dst..dst + row_bytes].copy_from_slice(src);
        for (i, &n) in at.iter_mut().zip(outer).rev() {
            *i += 1;
            if *i < n {
                break;
            }
            *i = 0;
        }
    }
    Ok(full)
}

fn ensure_group_chain(store: &Path, catalog_name: &str) -> Result<(), ExportError> {
    let parts: Vec<&str> = catalog_name.split('/').collect();
    if parts.len() <= 1 {
        return Ok(());
    }
    for i in 0..parts.len() - 1 {
        let rel = parts[..=i].join("/");
        let dir = array_dir_for_name(store, &rel);
        if dir.join("zarr.json").is_file() {
            continue;
        }
        fs::create_dir_all(&dir)?;
        let meta = json!({
            "zarr_format": 3,
            "node_type": "group",
        });
        write_json_file(&dir.join("zarr.json"), &meta)?;
    }
    Ok(())
}

fn array_dir_for_name(store: &Path, catalog_name: &str) -> PathBuf {
    if catalog_name.is_empty() {
        store.to_path_buf()
    } else {
        store.join(catalog_name)
    }
}

fn write_json_file(path: &Path, value: &serde_json::Value) -> Result<(), ExportError> {
    let raw = serde_json::to_string_pretty(value).map_err(|e| ExportError::Zarr(e.to_string()))?;
    fs::write(path, raw)?;
    Ok(())
}

fn usize_from_u64(field: &'static str, v: u64) -> Result<usize, ExportError> {
    usize::try_from(v)
        .map_err(|_| ExportError::Catalog(CatalogError::TooLargeForPlatform { field, value: v }))
}
