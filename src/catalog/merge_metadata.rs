//! Combine footer `metadata` from several `.tet` sources during a multi-file merge.
//!
//! Rules: [`docs/writer_protocol_v2.md`](../../docs/writer_protocol_v2.md#merged-metadata).

use std::collections::BTreeMap;
use std::collections::btree_map::Entry;
use std::fmt;

use super::history::FooterBlobV1;
use super::metadata::{
    DatasetMetadataV1, FileMetadataV1, TetMetadataV1, validate_metadata_blob_len,
};
use super::{CatalogError, DatasetRecordV1};

/// Fill attribute names in lookup order (same as zone maps and queries).
const FILL_ATTRS: [&str; 3] = ["_FillValue", "missing_value", "fill_value"];

/// Two merge sources describe the same dataset with different metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MetadataConflict {
    pub dataset: String,
    /// Conflicting field, such as `attrs.units`, `dim_names`, or `coords.time`.
    pub field: String,
    /// Earlier source (part id during publish, file path for a plain merge).
    pub source_a: String,
    /// Later source that disagrees with `source_a`.
    pub source_b: String,
}

impl fmt::Display for MetadataConflict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "conflicting dataset metadata across merge sources: dataset={} field={} sources={} + {}",
            self.dataset, self.field, self.source_a, self.source_b
        )
    }
}

/// Metadata contributed so far for one dataset.
struct DatasetContributions {
    merged: DatasetMetadataV1,
    sources: Vec<(String, DatasetMetadataV1)>,
}

/// Accumulates metadata from merge sources in order.
#[derive(Default)]
pub(crate) struct MetadataMerge {
    started: bool,
    file: Option<FileMetadataV1>,
    datasets: BTreeMap<String, DatasetContributions>,
}

impl MetadataMerge {
    /// Add one source. Entries for names missing from that source's catalog are ignored.
    pub(crate) fn add(
        &mut self,
        source: &str,
        catalog: &[DatasetRecordV1],
        mut meta: TetMetadataV1,
    ) -> Result<(), CatalogError> {
        let file = meta.file.take();
        self.file = if self.started {
            shared_file_metadata(self.file.take(), file)
        } else {
            file
        };
        self.started = true;

        for ds in catalog {
            let Some(incoming) = meta.datasets.remove(&ds.name) else {
                continue;
            };
            match self.datasets.entry(ds.name.clone()) {
                Entry::Vacant(slot) => {
                    slot.insert(DatasetContributions {
                        merged: incoming.clone(),
                        sources: vec![(source.to_owned(), incoming)],
                    });
                }
                Entry::Occupied(mut slot) => {
                    let entry = slot.get_mut();
                    let merged = combine(entry, &incoming, &ds.shape).map_err(|(i, field)| {
                        CatalogError::MetadataConflict(Box::new(MetadataConflict {
                            dataset: ds.name.clone(),
                            field,
                            source_a: entry.sources[i].0.clone(),
                            source_b: source.to_owned(),
                        }))
                    })?;
                    entry.merged = merged;
                    entry.sources.push((source.to_owned(), incoming));
                }
            }
        }
        Ok(())
    }

    /// Check limits and return the footer to write (empty when there is no metadata).
    pub(crate) fn finish(self) -> Result<FooterBlobV1, CatalogError> {
        let meta = TetMetadataV1 {
            file: self.file.filter(|f| *f != FileMetadataV1::default()),
            datasets: self
                .datasets
                .into_iter()
                .map(|(name, entry)| (name, entry.merged))
                .collect(),
        };
        if meta == TetMetadataV1::default() {
            return Ok(FooterBlobV1::default());
        }
        meta.validate()?;
        let json = serde_json::to_vec(&meta)
            .map_err(|_| CatalogError::InvalidWriteSpec("metadata JSON"))?;
        validate_metadata_blob_len(&json)?;
        Ok(FooterBlobV1 {
            history: Vec::new(),
            metadata: Some(meta),
            metadata_ref: None,
        })
    }
}

/// Keep only the file-level fields both sides share.
fn shared_file_metadata(
    a: Option<FileMetadataV1>,
    b: Option<FileMetadataV1>,
) -> Option<FileMetadataV1> {
    let (a, b) = (a?, b?);
    let keep = |x: Option<String>, y: Option<String>| if x == y { x } else { None };
    Some(FileMetadataV1 {
        tool: keep(a.tool, b.tool),
        library_version: keep(a.library_version, b.library_version),
        created_at: keep(a.created_at, b.created_at),
    })
}

fn effective_fill(meta: &DatasetMetadataV1) -> Option<(&'static str, &String)> {
    FILL_ATTRS
        .iter()
        .find_map(|key| meta.attrs.get(*key).map(|v| (*key, v)))
}

/// Union `incoming` into `entry`. On conflict, return the earlier source index and the field.
fn combine(
    entry: &DatasetContributions,
    incoming: &DatasetMetadataV1,
    shape: &[u64],
) -> Result<DatasetMetadataV1, (usize, String)> {
    let conflict = |field: String, has: &dyn Fn(&DatasetMetadataV1) -> bool| {
        let i = entry.sources.iter().position(|(_, m)| has(m)).unwrap_or(0);
        (i, field)
    };
    let mut merged = entry.merged.clone();

    for (key, value) in &incoming.attrs {
        if let Some(prior) = merged.attrs.get(key) {
            if prior != value {
                return Err(conflict(format!("attrs.{key}"), &|m| {
                    m.attrs.contains_key(key)
                }));
            }
        } else {
            merged.attrs.insert(key.clone(), value.clone());
        }
    }

    if let Some(names) = &incoming.dim_names {
        match &merged.dim_names {
            Some(prior) if prior != names => {
                return Err(conflict("dim_names".to_owned(), &|m| m.dim_names.is_some()));
            }
            Some(_) => {}
            None => merged.dim_names = Some(names.clone()),
        }
    }

    if let Some(coords) = &incoming.coords {
        let out = merged.coords.get_or_insert_with(BTreeMap::new);
        for (axis, labels) in coords {
            if let Some(prior) = out.get(axis) {
                if prior != labels {
                    return Err(conflict(format!("coords.{axis}"), &|m| {
                        m.coords.as_ref().is_some_and(|c| c.contains_key(axis))
                    }));
                }
            } else {
                out.insert(axis.clone(), labels.clone());
            }
        }
    }

    if merged == entry.merged && merged == *incoming {
        return Ok(merged);
    }
    // Different keys can still describe the same thing (fill aliases, or one axis keyed by
    // both name and index). The union must not change what any source resolved to.
    let contributors = entry
        .sources
        .iter()
        .map(|(_, m)| m)
        .chain(std::iter::once(incoming));
    for (i, source) in contributors.enumerate() {
        let earlier = |has: &dyn Fn(&DatasetMetadataV1) -> bool| {
            if i < entry.sources.len() {
                i
            } else {
                entry.sources.iter().position(|(_, m)| has(m)).unwrap_or(0)
            }
        };
        if let Some((key, fill)) = effective_fill(source)
            && effective_fill(&merged).map(|(_, v)| v) != Some(fill)
        {
            let i = earlier(&|m| effective_fill(m).is_some());
            return Err((i, format!("attrs.{key}")));
        }
        for (d, &extent) in shape.iter().enumerate() {
            if let Some(axis) = source.coord_axis(d, extent)
                && merged.coord_axis(d, extent) != Some(axis)
            {
                let i = earlier(&|m| m.coords.is_some() || m.dim_names.is_some());
                return Err((i, format!("coords[axis {d}]")));
            }
        }
    }
    Ok(merged)
}
