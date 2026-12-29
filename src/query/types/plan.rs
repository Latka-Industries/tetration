//! Chunk read plan types produced after resolving a query selection against a catalog.

use serde::{Deserialize, Serialize};

use super::CellPredicate;
use crate::catalog::ChunkZoneStat;

/// Per-chunk file regions needed to satisfy the current plan (on-disk payload bytes; may be zstd-compressed).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct PlannedChunkIo {
    pub chunk_index: Vec<u64>,
    pub payload_offset: u64,
    pub stored_byte_len: u64,
    pub raw_byte_len: u64,
    pub codec: u32,
    /// Min/max/null from the sealed generation's zone map, when the open file has one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub zone: Option<ChunkZoneStat>,
}

/// How `selection` maps to chunk coordinates ([`ReadPlan::chunk_touch_policy`]).
///
/// Wire strings stay the long historical tokens for JSON compatibility.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChunkTouchPolicy {
    /// Half-open intervals with effective step 1 on every axis (JSON `step` omitted or 1).
    DenseHalfOpenUnitStep,
    /// Per-axis JSON `step` applied when deciding which chunks are touched.
    StridedHalfOpen,
}

impl ChunkTouchPolicy {
    /// Stable JSON / plan wire token.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DenseHalfOpenUnitStep => {
                "dense_half_open_intervals_per_axis_json_step_ignored_for_chunk_touch_list"
            }
            Self::StridedHalfOpen => {
                "strided_half_open_per_axis_json_step_applied_to_chunk_touch_list"
            }
        }
    }

    /// Parse a plan wire token.
    ///
    /// # Errors
    ///
    /// Unknown token string.
    pub fn parse(s: &str) -> Result<Self, String> {
        if s == Self::DenseHalfOpenUnitStep.as_str() {
            Ok(Self::DenseHalfOpenUnitStep)
        } else if s == Self::StridedHalfOpen.as_str() {
            Ok(Self::StridedHalfOpen)
        } else {
            Err(format!("unknown chunk_touch_policy {s:?}"))
        }
    }
}

impl Serialize for ChunkTouchPolicy {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for ChunkTouchPolicy {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let s = String::deserialize(deserializer)?;
        Self::parse(&s).map_err(serde::de::Error::custom)
    }
}

/// Chunk-level read plan: which tiles touch the resolved global selection box.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "snake_case")]
pub struct ReadPlan {
    /// How `selection` maps to chunk coordinates in this build.
    pub chunk_touch_policy: ChunkTouchPolicy,
    pub chunk_count: usize,
    /// Chunks dropped by value-filter zone pushdown (0 when no `filter` or no zone stats).
    ///
    /// Geometric touch count is `chunk_count + zone_filter_skipped_chunks + index_filter_skipped_chunks`.
    #[serde(default)]
    pub zone_filter_skipped_chunks: usize,
    /// Chunks dropped by an equality posting list after zone-map pushdown.
    ///
    /// Stays 0 when the index is missing, unusable, or does not apply. Those drops are
    /// not included in [`Self::zone_filter_skipped_chunks`].
    #[serde(default)]
    pub index_filter_skipped_chunks: usize,
    pub total_stored_bytes: u64,
    pub chunks: Vec<PlannedChunkIo>,
    /// Dataset global shape (same rank as selection).
    pub dataset_shape: Vec<u64>,
    pub chunk_shape: Vec<u64>,
    /// Half-open global index box used for chunk intersection (`stop` exclusive).
    pub selection_box_start: Vec<u64>,
    pub selection_box_stop_exclusive: Vec<u64>,
    /// Per-axis step (≥ 1) for strided selection.
    pub selection_step: Vec<u64>,
    /// Extents of the strided selection grid (row-major order matches materialized `f32`).
    pub logical_selection_shape: Vec<u64>,
    /// Element count of the logical row-major selection. Every dtype, not only `f32` (0.4.0).
    ///
    /// JSON accepts `logical_f32_element_count` for this release only.
    pub logical_element_count: usize,
    /// Execute-path cell filter. Not part of the JSON plan wire (`serde` skips it).
    ///
    /// Zone skip still uses `filter` while planning. Folds read this copy so a kept
    /// chunk can drop non-matching cells without a second wire key.
    #[serde(skip)]
    pub(crate) cell_filter: Option<CellPredicate>,
    /// Execute-path footer label equality. Not part of the JSON plan wire.
    ///
    /// Built from `label_filter` + footer coords. Folds/materialize drop cells whose
    /// global index on [`LabelEqPred::axis`] is not marked matching.
    #[serde(skip)]
    pub(crate) label_eq: Option<LabelEqPred>,
    /// Label-value `group_by` remap for kept axes. Not part of the JSON plan wire.
    ///
    /// When set, partial-fold output extents are distinct label counts (not axis extents).
    #[serde(skip)]
    pub(crate) label_group_remap: Option<LabelGroupRemap>,
    /// Dataset fill (`_FillValue` / `missing_value` / `fill_value`) for `window.pad` = `fill`.
    #[serde(skip)]
    pub(crate) dataset_fill: Option<f64>,
}

impl ReadPlan {
    /// True when a `filter` or `label_filter` may reject cells or skip whole chunks.
    pub(crate) fn is_filtered(&self) -> bool {
        self.cell_filter.is_some() || self.label_eq.is_some()
    }
}

/// Per-axis footer label equality predicate attached to a [`ReadPlan`].
#[derive(Debug, Clone)]
pub(crate) struct LabelEqPred {
    /// Dataset axis whose footer labels are tested.
    pub axis: usize,
    /// `matching[g]` is true when global index `g` on [`Self::axis`] equals the eq label.
    pub matching: Vec<bool>,
}

/// Selection-local index → group id for each kept axis under label-value `group_by`.
///
/// Maps are ordered by ascending kept-axis dimension index (same order as reduced `out_shape`).
#[derive(Debug, Clone)]
pub(crate) struct LabelGroupRemap {
    /// `maps[i][coord]` → group id for the `i`-th kept axis; length equals selection extent.
    pub maps: Vec<Vec<usize>>,
    /// Distinct group count per kept axis (defines reduced `out_shape` extents).
    pub extents: Vec<u64>,
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
struct ReadPlanWire {
    chunk_touch_policy: ChunkTouchPolicy,
    chunk_count: usize,
    #[serde(default)]
    zone_filter_skipped_chunks: usize,
    #[serde(default)]
    index_filter_skipped_chunks: usize,
    total_stored_bytes: u64,
    chunks: Vec<PlannedChunkIo>,
    dataset_shape: Vec<u64>,
    chunk_shape: Vec<u64>,
    selection_box_start: Vec<u64>,
    selection_box_stop_exclusive: Vec<u64>,
    selection_step: Vec<u64>,
    logical_selection_shape: Vec<u64>,
    #[serde(alias = "logical_f32_element_count")]
    logical_element_count: usize,
}

impl<'de> Deserialize<'de> for ReadPlan {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let wire = ReadPlanWire::deserialize(deserializer)?;
        Ok(Self {
            chunk_touch_policy: wire.chunk_touch_policy,
            chunk_count: wire.chunk_count,
            zone_filter_skipped_chunks: wire.zone_filter_skipped_chunks,
            index_filter_skipped_chunks: wire.index_filter_skipped_chunks,
            total_stored_bytes: wire.total_stored_bytes,
            chunks: wire.chunks,
            dataset_shape: wire.dataset_shape,
            chunk_shape: wire.chunk_shape,
            selection_box_start: wire.selection_box_start,
            selection_box_stop_exclusive: wire.selection_box_stop_exclusive,
            selection_step: wire.selection_step,
            logical_selection_shape: wire.logical_selection_shape,
            logical_element_count: wire.logical_element_count,
            cell_filter: None,
            label_eq: None,
            label_group_remap: None,
            dataset_fill: None,
        })
    }
}
