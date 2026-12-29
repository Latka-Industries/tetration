//! JSON query document wire types (`QueryDocument`, selection slices, operations).
//!
//! Parsed by [`crate::query::parse_query_json`] and validated by [`crate::query::validate_query`].
//! See `docs/query_engine.md` for the full schema.

use serde::{Deserialize, Serialize};

use super::error::TetError;
use super::simple_op::SimpleOp;

// `QueryDocument` JSON wire format: see `document_wire.rs` (flat op keys, `mean: 0`, `spill: "…"`, …).

/// Pre-resolve axis token: decimal index (`"0"`) or footer dimension name (`"time"`).
///
/// Kept as [`String`] on the wire/document for now; plan-time resolve rewrites names to indices.
pub type AxisToken = String;

/// Per-axis slice: `start` inclusive, `stop` exclusive, `step` ≥ 1 when present.
///
/// Coordinate labels (`start_label` / `stop_label`) resolve to indices at plan time when footer
/// `coords` exist (axis key = `dim_names[d]` or decimal `"d"`).
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct AxisSlice {
    pub start: Option<u64>,
    pub stop: Option<u64>,
    pub step: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub start_label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_label: Option<String>,
}

/// Reduction or aggregate over the logical selection.
///
/// Each variant carries `axes`: decimal dimension indices (`"0"`, `"1"`, …) to reduce along.
/// An empty `axes` list reduces all elements to a scalar. Tier-A/B ops stream over chunks;
/// tier-C ops (`median`, `quantile`, `histogram`) may materialize the full logical tensor.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Operation {
    Sum {
        axes: Vec<String>,
    },
    Mean {
        axes: Vec<String>,
    },
    Min {
        axes: Vec<String>,
    },
    Max {
        axes: Vec<String>,
    },
    Count {
        axes: Vec<String>,
    },
    Var {
        axes: Vec<String>,
    },
    Std {
        axes: Vec<String>,
    },
    Product {
        axes: Vec<String>,
    },
    NormL1 {
        axes: Vec<String>,
    },
    NormL2 {
        axes: Vec<String>,
    },
    AllFinite {
        axes: Vec<String>,
    },
    AnyNan {
        axes: Vec<String>,
    },
    /// True when any element is ±infinity (float/`f16`; integers contribute false).
    AnyInf {
        axes: Vec<String>,
    },
    ArgMin {
        axes: Vec<String>,
    },
    ArgMax {
        axes: Vec<String>,
    },
    Median {
        axes: Vec<String>,
    },
    Quantile {
        axes: Vec<String>,
        q: f64,
    },
    Histogram {
        axes: Vec<String>,
        bins: u32,
        /// When both set, bin edges span `[min, max]`; otherwise data min/max.
        min: Option<f64>,
        max: Option<f64>,
    },
    /// Count of NaN elements (float/`f16` wire tags; integers contribute 0).
    NanCount {
        axes: Vec<String>,
    },
    /// Count of ±infinity elements (float/`f16`; integers contribute 0).
    InfCount {
        axes: Vec<String>,
    },
    /// Count of elements equal to `fill` (resolved from query or dataset attrs at plan time).
    NullCount {
        axes: Vec<String>,
        fill: Option<f64>,
    },
    /// Population covariance matrix (variables × variables) with samples along `axes[0]`.
    Covariance {
        axes: Vec<String>,
    },
    /// Pearson correlation matrix with samples along `axes[0]`. Entries involving a
    /// constant variable are NaN.
    Correlation {
        axes: Vec<String>,
    },
    /// Mean over finite elements (NaN-skipping), same axis semantics as [`Self::Mean`].
    NanMean {
        axes: Vec<String>,
    },
    /// Population std over finite elements (NaN-skipping), `ddof = 0`.
    NanStd {
        axes: Vec<String>,
    },
    /// Two-pass shape-preserving transform (`transform` wire key); see [`TransformMethod`].
    /// Empty `axes` applies one global stat set; non-empty `axes` fold per reduced cell.
    Transform {
        method: TransformMethod,
        axes: Vec<String>,
    },
}

use super::transform_method::TransformMethod;

macro_rules! operation_axes_match {
    ($op:expr) => {
        match $op {
            Operation::Sum { axes }
            | Operation::Mean { axes }
            | Operation::Min { axes }
            | Operation::Max { axes }
            | Operation::Count { axes }
            | Operation::Var { axes }
            | Operation::Std { axes }
            | Operation::Product { axes }
            | Operation::NormL1 { axes }
            | Operation::NormL2 { axes }
            | Operation::AllFinite { axes }
            | Operation::AnyNan { axes }
            | Operation::AnyInf { axes }
            | Operation::ArgMin { axes }
            | Operation::ArgMax { axes }
            | Operation::Median { axes }
            | Operation::Quantile { axes, .. }
            | Operation::Histogram { axes, .. }
            | Operation::NanCount { axes }
            | Operation::InfCount { axes }
            | Operation::NullCount { axes, .. }
            | Operation::Covariance { axes }
            | Operation::Correlation { axes }
            | Operation::NanMean { axes }
            | Operation::NanStd { axes }
            | Operation::Transform { axes, .. } => axes,
        }
    };
}

impl Operation {
    /// Every accepted top-level reduction / transform wire key (parse + serialize).
    ///
    /// [`SimpleOp::WIRE_KEYS`] plus parametric keys (`quantile` / `histogram` / `null_count` /
    /// `transform`).
    pub const WIRE_KEYS: &'static [&'static str] = &[
        "sum",
        "mean",
        "min",
        "max",
        "count",
        "var",
        "std",
        "product",
        "norm_l1",
        "norm_l2",
        "all_finite",
        "any_nan",
        "any_inf",
        "arg_min",
        "arg_max",
        "median",
        "quantile",
        "histogram",
        "nan_count",
        "inf_count",
        "null_count",
        "covariance",
        "correlation",
        "nan_mean",
        "nan_std",
        "transform",
    ];

    /// Per-axis decimal dimension indices for this operation.
    #[must_use]
    pub fn axes(&self) -> &[AxisToken] {
        operation_axes_match!(self)
    }

    /// Mutable axis list for plan-time name → index resolution.
    pub(crate) fn axes_mut(&mut self) -> &mut Vec<AxisToken> {
        operation_axes_match!(self)
    }

    /// Top-level JSON wire key (`"mean"`, `"arg_min"`, …).
    #[must_use]
    pub fn wire_key(&self) -> &'static str {
        if let Some(simple) = self.simple_op() {
            return simple.as_str();
        }
        match self {
            Self::NullCount { .. } => "null_count",
            Self::Quantile { .. } => "quantile",
            Self::Histogram { .. } => "histogram",
            Self::Transform { .. } => "transform",
            _ => unreachable!("simple_op covers axes-only variants"),
        }
    }

    /// Axes-only kind when this is not a parametric op.
    #[must_use]
    pub fn simple_op(&self) -> Option<SimpleOp> {
        Some(match self {
            Self::Sum { .. } => SimpleOp::Sum,
            Self::Mean { .. } => SimpleOp::Mean,
            Self::Min { .. } => SimpleOp::Min,
            Self::Max { .. } => SimpleOp::Max,
            Self::Count { .. } => SimpleOp::Count,
            Self::Var { .. } => SimpleOp::Var,
            Self::Std { .. } => SimpleOp::Std,
            Self::Product { .. } => SimpleOp::Product,
            Self::NormL1 { .. } => SimpleOp::NormL1,
            Self::NormL2 { .. } => SimpleOp::NormL2,
            Self::AllFinite { .. } => SimpleOp::AllFinite,
            Self::AnyNan { .. } => SimpleOp::AnyNan,
            Self::AnyInf { .. } => SimpleOp::AnyInf,
            Self::ArgMin { .. } => SimpleOp::ArgMin,
            Self::ArgMax { .. } => SimpleOp::ArgMax,
            Self::Median { .. } => SimpleOp::Median,
            Self::NanCount { .. } => SimpleOp::NanCount,
            Self::InfCount { .. } => SimpleOp::InfCount,
            Self::Covariance { .. } => SimpleOp::Covariance,
            Self::Correlation { .. } => SimpleOp::Correlation,
            Self::NanMean { .. } => SimpleOp::NanMean,
            Self::NanStd { .. } => SimpleOp::NanStd,
            Self::Quantile { .. }
            | Self::Histogram { .. }
            | Self::NullCount { .. }
            | Self::Transform { .. } => return None,
        })
    }

    /// Axes-only ops from a flat wire key. Parametric keys return [`None`].
    #[must_use]
    pub(crate) fn from_axes_key(name: &str, axes: Vec<AxisToken>) -> Option<Self> {
        SimpleOp::parse(name).map(|op| op.with_axes(axes))
    }

    /// Tier-C ops that require a full logical materialize (not streaming fold).
    #[must_use]
    pub fn requires_materialize(&self) -> bool {
        matches!(
            self,
            Self::Median { .. }
                | Self::Quantile { .. }
                | Self::Histogram { .. }
                | Self::Covariance { .. }
                | Self::Correlation { .. }
        )
    }

    /// Two-pass element-wise transforms (pass-1 fold stats, pass-2 rewrite).
    #[must_use]
    pub fn requires_transform(&self) -> bool {
        matches!(self, Self::Transform { .. })
    }

    /// Transform method when [`Self::requires_transform`] is true.
    #[must_use]
    pub fn transform_method(&self) -> Option<TransformMethod> {
        match self {
            Self::Transform { method, .. } => Some(*method),
            _ => None,
        }
    }
}

/// Where a transform operation should write its dense output tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WriteTarget {
    /// RAM when the selection fits the memory budget; otherwise a cache spill file.
    #[default]
    Switch,
    /// Always spill to `path` or an engine temp file under platform cache.
    Spill,
    /// Publish a `.tet` sidecar beside the source file (explicit only).
    Sidecar,
    /// Dense in-process buffer (errors when the selection exceeds the memory budget).
    Ram,
}

impl WriteTarget {
    /// Stable wire token for JSON `write` fields.
    #[must_use]
    pub const fn as_wire_str(self) -> &'static str {
        match self {
            Self::Switch => "switch",
            Self::Spill => "spill",
            Self::Sidecar => "sidecar",
            Self::Ram => "ram",
        }
    }
}

/// Output routing for [`Operation::Transform`] (`write` wire key).
#[derive(Debug, Clone, Default)]
pub struct WriteHints {
    pub target: WriteTarget,
    /// Override spill/sidecar path (relative to `.tet` parent when relative).
    pub path: Option<String>,
    /// For [`WriteTarget::Sidecar`] auto filenames: append UTC timestamp (default **true**).
    pub timestamp: Option<bool>,
}

/// Caller preference for where large query results should land.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum OutputHint {
    /// Keep results inline in the JSON response.
    InlineJson,
    /// Spill a dense array to a caller-managed file identified by `handle`.
    SpillArray { handle: String },
}

/// Optional output routing hints on a query document.
///
/// Wire key is top-level `"spill": "path"` (export), not transform [`WriteHints`] (`"write"`).
#[derive(Debug, Clone, Deserialize, Serialize, Default)]
#[serde(deny_unknown_fields)]
pub struct OutputHints {
    #[serde(default)]
    pub preferred: Option<OutputHint>,
}

impl OutputHints {
    /// Path from `"spill": "…"` when preferred is [`OutputHint::SpillArray`].
    #[must_use]
    pub fn spill_handle(&self) -> Option<&str> {
        match self.preferred.as_ref() {
            Some(OutputHint::SpillArray { handle }) => Some(handle.as_str()),
            _ => None,
        }
    }
}

/// Comparison operator for a numeric cell-value predicate (`filter` wire key).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValueCompareOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

impl ValueCompareOp {
    /// Stable wire key (`eq`, `gt`, …).
    #[must_use]
    pub const fn as_wire_str(self) -> &'static str {
        match self {
            Self::Eq => "eq",
            Self::Ne => "ne",
            Self::Lt => "lt",
            Self::Le => "le",
            Self::Gt => "gt",
            Self::Ge => "ge",
        }
    }
}

/// One atomic value predicate on cells of the queried dataset.
///
/// Closed set only — no arbitrary expressions or SQL. Zone-map pushdown (later)
/// uses these against per-chunk min/max/null stats.
#[derive(Debug, Clone, PartialEq)]
pub enum ValuePredicate {
    /// Compare every cell (and chunk bounds) to a finite numeric literal.
    Compare { op: ValueCompareOp, value: f64 },
    /// Match fill/NaN nulls (`ZONE.json` `null_count`).
    IsNull,
    /// Match non-null cells.
    IsNotNull,
}

/// Conjunction of [`ValuePredicate`]s (`filter` wire key). AND semantics.
///
/// Wire shape is a single object of closed keys, e.g. `{ "ge": 0, "lt": 40 }` or
/// `{ "is_null": true }`. Slice-by-label stays on `selection`; this filters **cell values**.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ValueFilter {
    pub predicates: Vec<ValuePredicate>,
}

/// Footer coordinate-label equality (`label_filter` wire key, 0.6.6 / THI-614).
///
/// Pandas-style `axis_labels == eq` (all matching positions, not a contiguous slice).
/// AND-composed with cell [`ValueFilter`]. Closed keys: `axis`, `eq`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LabelFilterSpec {
    /// Dimension name or decimal index (resolved to a decimal index at plan time).
    pub axis: String,
    /// Exact footer label string to match.
    pub eq: String,
}

/// Bins or rolling window along one named axis (`window` wire key).
///
/// A window is a reduction over a span of one axis — not a new dataset, join, or SQL `OVER`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WindowSpec {
    /// Dimension name or decimal index (resolved to a decimal index at plan time).
    pub axis: String,
    /// Positive window length in logical indices along [`Self::axis`].
    pub size: u64,
    /// How consecutive windows are placed along the axis.
    pub mode: WindowMode,
    /// Edge fill for short bins / overhanging rolling windows (default [`WindowPad::None`]).
    pub pad: WindowPad,
    /// Rolling stride. `None` means step 1. Present with [`WindowMode::Bins`] is rejected.
    pub step: Option<u64>,
    /// Short-bin side ([`WindowAlign::Start`] = short last) or rolling overhang side under pad.
    pub align: WindowAlign,
    /// Minimum real (non-pad) cells required; fewer → NaN for that window, or `None`
    /// for `all_finite`, `any_nan`, `any_inf`, `arg_min`, and `arg_max` (default 1).
    pub min_count: u64,
}

impl WindowSpec {
    /// Effective rolling stride (`step` omitted → 1).
    #[must_use]
    pub fn effective_step(&self) -> u64 {
        self.step.unwrap_or(1)
    }

    /// Cross-field wire invariants that do not need a [`ReadPlan`] or query limits.
    ///
    /// Shared by document parse / validate and window geometry so error strings stay one place.
    /// `max_window_size` stays in [`Self::validate_size_limit`]; plan-only checks stay in layout.
    ///
    /// # Errors
    ///
    /// [`TetError::Validation`] when `size` / `step` / `min_count` or rolling/`align`/`pad` combos are invalid.
    pub fn validate_cross_fields(&self) -> Result<(), TetError> {
        if self.size == 0 {
            return Err(TetError::Validation("`window.size` must be >= 1".into()));
        }
        if let Some(step) = self.step {
            if step == 0 {
                return Err(TetError::Validation("`window.step` must be >= 1".into()));
            }
            if self.mode == WindowMode::Bins {
                return Err(TetError::Validation(
                    "`window.step` is only valid with mode \"rolling\"".into(),
                ));
            }
        }
        if self.min_count == 0 {
            return Err(TetError::Validation(
                "`window.min_count` must be >= 1".into(),
            ));
        }
        if self.min_count > self.size {
            return Err(TetError::Validation(format!(
                "`window.min_count` ({}) exceeds window.size ({})",
                self.min_count, self.size
            )));
        }
        if self.mode == WindowMode::Rolling
            && self.pad == WindowPad::None
            && self.align == WindowAlign::End
        {
            return Err(TetError::Validation(
                "`window.align` \"end\" with mode \"rolling\" requires pad other than \"none\""
                    .into(),
            ));
        }
        Ok(())
    }

    /// Reject `size` above the active max-window limit.
    ///
    /// # Errors
    ///
    /// [`TetError::Validation`] when `size` exceeds `max_window_size`.
    pub fn validate_size_limit(&self, max_window_size: u64) -> Result<(), TetError> {
        if self.size > max_window_size {
            return Err(TetError::Validation(format!(
                "`window.size` exceeds maximum ({} > {max_window_size})",
                self.size
            )));
        }
        Ok(())
    }
}

/// Window placement along the windowed axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindowMode {
    /// Non-overlapping chunks of `size` (last window may be shorter when extent is not divisible).
    Bins,
    /// Overlapping spans of length `size` advancing by [`WindowSpec::effective_step`].
    Rolling,
}

impl WindowMode {
    /// Stable wire token (`bins` / `rolling`).
    #[must_use]
    pub const fn as_wire_str(self) -> &'static str {
        match self {
            Self::Bins => "bins",
            Self::Rolling => "rolling",
        }
    }

    /// Parse a closed mode token.
    ///
    /// # Errors
    ///
    /// [`TetError::Validation`] when the token is not `bins` or `rolling`.
    /// Legacy `tumbling` / `sliding` are rejected with a migration hint.
    pub fn parse(token: &str) -> Result<Self, TetError> {
        match token {
            "bins" => Ok(Self::Bins),
            "rolling" => Ok(Self::Rolling),
            "tumbling" => Err(TetError::Validation(
                "unknown window mode `tumbling` (renamed to `bins` in 0.6.1; use mode \"bins\")"
                    .into(),
            )),
            "sliding" => Err(TetError::Validation(
                "unknown window mode `sliding` (renamed to `rolling` in 0.6.1; use mode \"rolling\")"
                    .into(),
            )),
            _ => Err(TetError::Validation(format!(
                "unknown window mode `{token}` (expected bins or rolling)"
            ))),
        }
    }
}

/// Edge fill policy for [`WindowSpec::pad`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WindowPad {
    /// No edge fill (default). Short bins stay short; rolling does not overhang.
    #[default]
    None,
    /// Literal `0.0` for out-of-bounds / short-bin slots.
    Zero,
    /// `NaN` for out-of-bounds / short-bin slots (float dtypes only).
    Nan,
    /// Dataset `_FillValue` / `missing_value` / `fill_value` (refused when missing).
    Fill,
}

impl WindowPad {
    /// Stable wire token.
    #[must_use]
    pub const fn as_wire_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Zero => "0",
            Self::Nan => "nan",
            Self::Fill => "fill",
        }
    }

    /// Parse a closed pad token.
    ///
    /// # Errors
    ///
    /// [`TetError::Validation`] when the token is not `none` / `0` / `nan` / `fill`.
    pub fn parse(token: &str) -> Result<Self, TetError> {
        match token {
            "none" => Ok(Self::None),
            "0" => Ok(Self::Zero),
            "nan" => Ok(Self::Nan),
            "fill" => Ok(Self::Fill),
            _ => Err(TetError::Validation(format!(
                "unknown window pad `{token}` (expected none, 0, nan, or fill)"
            ))),
        }
    }
}

/// Placement of a short last/first bin, or rolling overhang side under pad.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WindowAlign {
    /// Short remainder at the end of the axis (bins); left overhang under rolling pad.
    #[default]
    Start,
    /// Short remainder at the start of the axis (bins); right overhang under rolling pad.
    End,
}

impl WindowAlign {
    /// Stable wire token (`start` / `end`).
    #[must_use]
    pub const fn as_wire_str(self) -> &'static str {
        match self {
            Self::Start => "start",
            Self::End => "end",
        }
    }

    /// Parse a closed align token.
    ///
    /// # Errors
    ///
    /// [`TetError::Validation`] when the token is not `start` or `end`.
    pub fn parse(token: &str) -> Result<Self, TetError> {
        match token {
            "start" => Ok(Self::Start),
            "end" => Ok(Self::End),
            _ => Err(TetError::Validation(format!(
                "unknown window align `{token}` (expected start or end)"
            ))),
        }
    }
}

/// Multi-dataset alignment check (`align` wire key).
///
/// Compares named axes (extents, dimension names, coordinate labels) between [`QueryDocument::dataset`]
/// and [`Self::with`]. Does not join, broadcast, or produce a new array.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AlignSpec {
    /// Second catalog dataset name in the same sealed package.
    pub with: String,
    /// Axes to compare (dimension names or decimal indices); must be non-empty.
    pub axes: Vec<String>,
}

/// How [`QueryDocument::group_by`] partitions a reduction.
///
/// Wire: a string array (axis index / dim-name groups, 0.4.2) or
/// `{ "by": "labels", "axes": [...] }` (collapse repeated coordinate labels, 0.6.2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GroupBySpec {
    /// One group per index along each listed axis (`["col"]` / `["0"]`).
    Axes(Vec<String>),
    /// One group per distinct coordinate-label value on each listed axis.
    Labels {
        /// Dimension names or decimal indices (same tokens as [`Self::Axes`]).
        axes: Vec<String>,
    },
}

impl GroupBySpec {
    /// Axis tokens (dimension names or decimal indices).
    #[must_use]
    pub fn axes(&self) -> &[String] {
        match self {
            Self::Axes(keys) | Self::Labels { axes: keys } => keys,
        }
    }

    /// Mutable axis tokens (for name → index resolution).
    pub fn axes_mut(&mut self) -> &mut Vec<String> {
        match self {
            Self::Axes(keys) | Self::Labels { axes: keys } => keys,
        }
    }

    /// True when grouping collapses repeated footer coordinate labels.
    #[must_use]
    pub const fn by_labels(&self) -> bool {
        matches!(self, Self::Labels { .. })
    }
}

/// Top-level JSON query document accepted by the engine and `tet query`.
#[derive(Debug, Clone)]
pub struct QueryDocument {
    /// Optional layout version hint (currently informational).
    pub layout_version: Option<u32>,
    /// Dataset name as stored in the `.tet` catalog.
    pub dataset: String,
    /// Per-axis half-open slices; omitted means the full dataset extent on each axis.
    pub selection: Option<Vec<AxisSlice>>,
    /// Optional cell-value filter (`filter` wire key); see [`ValueFilter`].
    pub filter: Option<ValueFilter>,
    /// Optional footer label equality (`label_filter` wire key); see [`LabelFilterSpec`].
    pub label_filter: Option<LabelFilterSpec>,
    /// Dimensions that identify each group (`group_by` wire key); see [`GroupBySpec`].
    ///
    /// Array form partitions by axis index. Object form `{ "by": "labels", "axes": [...] }`
    /// collapses repeated footer coordinate labels. The reduction runs inside each group
    /// (streaming fold for tier-A/B). Together with the reduction axes they must partition rank.
    pub group_by: Option<GroupBySpec>,
    /// Optional windowed reduction along one axis (`window` wire key); see [`WindowSpec`].
    ///
    /// Mutually exclusive with [`Self::group_by`]. Empty reduction axes mean reduce only within
    /// each window along the windowed axis (other axes are kept).
    pub window: Option<WindowSpec>,
    /// Optional multi-dataset alignment check (`align` wire key); see [`AlignSpec`].
    ///
    /// Mutually exclusive with selection / filter / `group_by` / window / reduction / pipeline /
    /// spill / write. Metadata-only; does not read cell payloads.
    pub align: Option<AlignSpec>,
    /// Optional reduction over the logical selection.
    pub operation: Option<Operation>,
    /// Optional export spill (`spill` wire key); not valid with a reduction or transform.
    pub output: Option<OutputHints>,
    /// Transform output routing (`write` wire key); see [`WriteHints`] and [`TransformMethod`].
    pub write: Option<WriteHints>,
    /// Host-side memory budget overrides for execution.
    pub execution: Option<ExecutionHints>,
    /// Ordered steps when the document was written as a `pipeline`.
    ///
    /// Lowered into `selection`, `filter`, `group_by`, `window`, `operation`, `spill`, and `write`
    /// at parse time. Absent on flat documents.
    pub pipeline: Option<Vec<PipelineStep>>,
}

impl QueryDocument {
    /// True when top-level `spill` requests an export array file.
    ///
    /// Distinct from transform [`Self::write`] routing — the two must not both be set.
    #[must_use]
    pub fn requests_export_spill(&self) -> bool {
        matches!(
            self.output.as_ref().and_then(|o| o.preferred.as_ref()),
            Some(OutputHint::SpillArray { .. })
        )
    }

    /// Export spill path from top-level `spill`, when present.
    #[must_use]
    pub fn export_spill_handle(&self) -> Option<&str> {
        self.output.as_ref().and_then(OutputHints::spill_handle)
    }

    /// Empty document used when serializing an analytics fragment (pipeline step / tests).
    #[must_use]
    pub(crate) fn analytics_scratch() -> Self {
        Self {
            layout_version: None,
            dataset: String::new(),
            selection: None,
            filter: None,
            label_filter: None,
            group_by: None,
            window: None,
            align: None,
            operation: None,
            output: None,
            write: None,
            execution: None,
            pipeline: None,
        }
    }

    /// Transform output routing (`write` wire key).
    #[must_use]
    pub fn write_hints(&self) -> Option<&WriteHints> {
        self.write.as_ref()
    }

    /// Transform [`WriteTarget`], when `write` is set.
    #[must_use]
    pub fn write_target(&self) -> Option<WriteTarget> {
        self.write.as_ref().map(|w| w.target)
    }
}

/// One closed stage in a query `pipeline`.
///
/// Order is fixed: `select`, then `filter`, then one reduction (`group_by` or `window` optional),
/// then `spill` or `write`. Repeats and unknown stages are rejected.
#[derive(Debug, Clone)]
pub enum PipelineStep {
    /// Axis slices (`select` wire key).
    Select(Vec<AxisSlice>),
    /// Cell-value filter (`filter` wire key).
    Filter(ValueFilter),
    /// One reduction, optionally partitioned by `group_by` or windowed along one axis.
    Reduce {
        group_by: Option<GroupBySpec>,
        window: Option<WindowSpec>,
        operation: Operation,
    },
    /// Export spill path (`spill` wire key).
    Spill(String),
    /// Transform output routing (`write` wire key).
    Write(WriteHints),
}

/// Host-side execution limits (JSON query document).
#[derive(Debug, Clone, Deserialize, Serialize, Default)]
#[serde(deny_unknown_fields)]
pub struct ExecutionHints {
    /// Max anonymous RAM for a dense in-memory logical `f32` buffer; overrides `.tet` header and percent defaults.
    #[serde(default)]
    pub memory_budget_bytes: Option<u64>,
    /// Share of host available RAM in basis points (10000 = 100%); overrides `.tet` header percent when no fixed bytes.
    #[serde(default)]
    pub memory_budget_percent_bps: Option<u16>,
    /// When `Some(true)`, force parallel streaming fold; `Some(false)` force sequential; `None` = auto from RAM vs selection size.
    #[serde(default)]
    pub fold_parallel: Option<bool>,
    /// Device routing for tier-A/B reductions: `cpu`, `auto`, `cuda`, or `cuda:N` (Phase 10; wire via [`crate::query::document_wire`]).
    #[serde(default, skip)]
    pub device: Option<ExecutionDeviceHint>,
}

/// Parsed `execution.device` or CLI `--device` token.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionDeviceHint {
    Cpu,
    Auto,
    Metal,
    Cuda(usize),
    CudaMulti,
    Rocm(usize),
    RocmMulti,
}

impl ExecutionDeviceHint {
    /// Parse `cpu`, `auto`, `metal`, `cuda`, or `cuda:N`.
    ///
    /// # Errors
    ///
    /// Returns [`TetError::Validation`] when the token is unknown or malformed.
    pub fn parse(token: &str) -> Result<Self, TetError> {
        let t = token.trim();
        if t.is_empty() {
            return Err(TetError::Validation(
                "device token must not be empty".into(),
            ));
        }
        if t.eq_ignore_ascii_case("cpu") {
            return Ok(Self::Cpu);
        }
        if t.eq_ignore_ascii_case("auto") {
            return Ok(Self::Auto);
        }
        if t.eq_ignore_ascii_case("metal") {
            return Ok(Self::Metal);
        }
        if t.eq_ignore_ascii_case("cuda") {
            return Ok(Self::Cuda(0));
        }
        if t.eq_ignore_ascii_case("cuda:multi") {
            return Ok(Self::CudaMulti);
        }
        if let Some(rest) = t.strip_prefix("cuda:") {
            let idx = rest.parse::<usize>().map_err(|_| {
                TetError::Validation(format!(
                    "invalid device `{token}` (expected cuda:N with non-negative N)"
                ))
            })?;
            return Ok(Self::Cuda(idx));
        }
        if t.eq_ignore_ascii_case("rocm") {
            return Ok(Self::Rocm(0));
        }
        if t.eq_ignore_ascii_case("rocm:multi") {
            return Ok(Self::RocmMulti);
        }
        if let Some(rest) = t.strip_prefix("rocm:") {
            let idx = rest.parse::<usize>().map_err(|_| {
                TetError::Validation(format!(
                    "invalid device `{token}` (expected rocm:N with non-negative N)"
                ))
            })?;
            return Ok(Self::Rocm(idx));
        }
        Err(TetError::Validation(format!(
            "unknown device `{token}` (expected cpu, auto, metal, cuda[:N| :multi], or rocm[:N| :multi])"
        )))
    }

    /// `&'static str` wire token when no ordinal index must be formatted.
    ///
    /// Returns `None` for `cuda:N` / `rocm:N` with `N != 0` — use [`Self::to_token`].
    #[must_use]
    pub const fn as_static_str(self) -> Option<&'static str> {
        match self {
            Self::Cpu => Some("cpu"),
            Self::Auto => Some("auto"),
            Self::Metal => Some("metal"),
            Self::Cuda(0) => Some("cuda"),
            Self::CudaMulti => Some("cuda:multi"),
            Self::Rocm(0) => Some("rocm"),
            Self::RocmMulti => Some("rocm:multi"),
            Self::Cuda(_) | Self::Rocm(_) => None,
        }
    }

    /// Wire/JSON token (includes index for `cuda:N` / `rocm:N`). Prefer this for logs and JSON.
    #[must_use]
    pub fn to_token(self) -> String {
        match self.as_static_str() {
            Some(s) => s.to_owned(),
            None => match self {
                Self::Cuda(n) => format!("cuda:{n}"),
                Self::Rocm(n) => format!("rocm:{n}"),
                // Covered by `as_static_str`.
                Self::Cpu | Self::Auto | Self::Metal | Self::CudaMulti | Self::RocmMulti => {
                    unreachable!("as_static_str covers index-free devices")
                }
            },
        }
    }
}

#[cfg(test)]
mod operation_wire_tests {
    use super::super::SimpleOp;
    use super::{Operation, TransformMethod};

    #[test]
    fn wire_keys_match_wire_key_and_from_axes() {
        let samples: &[Operation] = &[
            Operation::Sum { axes: vec![] },
            Operation::Mean { axes: vec![] },
            Operation::Min { axes: vec![] },
            Operation::Max { axes: vec![] },
            Operation::Count { axes: vec![] },
            Operation::Var { axes: vec![] },
            Operation::Std { axes: vec![] },
            Operation::Product { axes: vec![] },
            Operation::NormL1 { axes: vec![] },
            Operation::NormL2 { axes: vec![] },
            Operation::AllFinite { axes: vec![] },
            Operation::AnyNan { axes: vec![] },
            Operation::AnyInf { axes: vec![] },
            Operation::ArgMin { axes: vec![] },
            Operation::ArgMax { axes: vec![] },
            Operation::Median { axes: vec![] },
            Operation::Quantile {
                axes: vec![],
                q: 0.5,
            },
            Operation::Histogram {
                axes: vec![],
                bins: 1,
                min: None,
                max: None,
            },
            Operation::NanCount { axes: vec![] },
            Operation::InfCount { axes: vec![] },
            Operation::NullCount {
                axes: vec![],
                fill: None,
            },
            Operation::Covariance { axes: vec![] },
            Operation::Correlation { axes: vec![] },
            Operation::NanMean { axes: vec![] },
            Operation::NanStd { axes: vec![] },
            Operation::Transform {
                method: TransformMethod::Zscore,
                axes: vec![],
            },
        ];
        assert_eq!(samples.len(), Operation::WIRE_KEYS.len());
        assert_eq!(
            SimpleOp::WIRE_KEYS.len() + SimpleOp::PARAMETRIC_WIRE_KEYS.len(),
            Operation::WIRE_KEYS.len()
        );
        for op in samples {
            let key = op.wire_key();
            assert!(
                Operation::WIRE_KEYS.contains(&key),
                "wire_key {key:?} missing from WIRE_KEYS"
            );
            if let Some(simple) = op.simple_op() {
                assert_eq!(simple.as_str(), key);
                let rebuilt = Operation::from_axes_key(key, vec![]).expect(key);
                assert_eq!(rebuilt.wire_key(), key);
                assert_eq!(rebuilt.simple_op(), Some(simple));
            } else {
                assert!(Operation::from_axes_key(key, vec![]).is_none());
                assert!(SimpleOp::PARAMETRIC_WIRE_KEYS.contains(&key));
            }
        }
    }
}
