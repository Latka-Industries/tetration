//! Generated queries checked against a simple reference and across execution variants
//! (THI-919).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::too_many_lines
)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use serde_json::{Map, Value, json};

use super::generated_support::*;
use super::reduction_matrix::ext::{BINS, ref_hist, ref_quantile};
use super::reduction_matrix::{OPS, actual, axis_expect, op_json, reference};
use crate::catalog::{
    ArrayWriteMeta, CHUNK_PAYLOAD_CODEC_V1, CatalogError, CoordAxisV1, DatasetMetadataV1,
    EMBEDDED_STANDALONE_GENERATION, FooterBlobV1, GenerationZoneMaps, OneChunkRawWrite,
    RawArrayWrite, STANDALONE_PACKED_SHA256_PLACEHOLDER, StreamTileJob, TetDatasetStreamSpec,
    TetDatasetWrite, TetMetadataV1, TetPackage, TetShardWriter, TetWriterSession,
    append_multi_mixed, append_multi_raw_array_file, append_multi_raw_array_streaming,
    clear_embedded_indexes, embed_indexes_in_tet, embed_indexes_in_tet_with_zones, merge_tet_files,
    publish_parts, read_embedded_zone_maps_bytes, read_tet_summary_v1, write_footer_blob,
    write_multi_raw_array_file, write_multi_raw_array_streaming, write_one_chunk_raw_file,
    write_raw_array_file, zone_maps_for_packed,
};
use crate::query::QueryExecutionPreview;
use crate::query::fold::fold_policy::with_out_of_core;
use crate::query::fold::reduction::ReductionKind as K;
use crate::query::types::OperationPreviewFields;
use crate::utils::dtype::ElementDtype as D;

const DIMS: [&str; 3] = ["time", "lat", "lon"];
const FILL_KEYS: [&str; 3] = ["_FillValue", "missing_value", "fill_value"];

#[derive(Debug, Clone)]
struct Dataset {
    dt: D,
    shape: Vec<usize>,
    vals: Vec<f64>,
    fill: Option<(&'static str, f64)>,
    named: bool,
    /// Coordinate labels per axis; `None` leaves the axis unlabeled.
    labels: Vec<Option<Vec<String>>>,
}

impl Dataset {
    fn generate(g: &mut Gen) -> Self {
        let dt = DTYPES[g.index % DTYPES.len()];
        let shape: Vec<usize> = match g.index % 3 {
            0 => vec![g.range(6, 24)],
            1 => vec![g.range(3, 8), g.range(3, 8)],
            _ => (0..3).map(|_| g.range(2, 5)).collect(),
        };
        let signed = !matches!(dt, D::U8 | D::U16 | D::U32 | D::U64);
        let lo = if signed { -4.0 } else { 0.0 };
        let fill = g
            .chance(75)
            .then(|| (g.pick(&FILL_KEYS), lo + g.below(12) as f64));
        let with_nan = !dt.is_integer() && g.chance(40);
        let rising = g.chance(50);
        let n: usize = shape.iter().product();
        let vals = (0..n)
            .map(|i| {
                if with_nan && g.chance(12) {
                    return f64::NAN;
                }
                // Rising values let zone maps skip whole chunks.
                let k = if rising {
                    (i * 10 / n + g.below(3)).min(11)
                } else {
                    g.below(12)
                };
                lo + k as f64
            })
            .collect();
        let named = g.chance(80);
        let labels = shape
            .iter()
            .enumerate()
            .map(|(d, &len)| {
                (d == 0 || g.chance(50)).then(|| {
                    let distinct = if g.chance(50) { len } else { 2 };
                    (0..len)
                        .map(|i| format!("d{d}l{:02}", i % distinct))
                        .collect()
                })
            })
            .collect();
        Self {
            dt,
            shape,
            vals,
            fill,
            named,
            labels,
        }
    }

    fn fill_value(&self) -> Option<f64> {
        self.fill.map(|f| f.1)
    }

    fn metadata(&self) -> DatasetMetadataV1 {
        let coords: BTreeMap<String, CoordAxisV1> = self
            .labels
            .iter()
            .enumerate()
            .filter_map(|(d, l)| {
                let key = if self.named {
                    DIMS[d].to_owned()
                } else {
                    d.to_string()
                };
                Some((key, CoordAxisV1 { labels: l.clone()? }))
            })
            .collect();
        DatasetMetadataV1 {
            attrs: self
                .fill
                .iter()
                .map(|(k, v)| ((*k).to_owned(), v.to_string()))
                .collect(),
            dim_names: self.named.then(|| {
                DIMS[..self.shape.len()]
                    .iter()
                    .map(|s| (*s).to_owned())
                    .collect()
            }),
            coords: (!coords.is_empty()).then_some(coords),
        }
    }

    fn write(&self, name: &str, chunk: &[usize], codec: u32) -> TetDatasetWrite {
        let mut w = TetDatasetWrite::row_major(
            name,
            self.dt.wire_tag(),
            &wide(&self.shape),
            &wide(chunk),
            encode_all(self.dt, &self.vals),
        )
        .unwrap();
        let m = self.metadata();
        w.chunk_codec = codec;
        w.attrs = m.attrs;
        w.dim_names = m.dim_names;
        w.coords = m.coords;
        w
    }

    /// Axis token: the dimension name when there is one and `by_name`, else the index.
    fn axis(&self, d: usize, by_name: bool) -> Value {
        if self.named && by_name {
            json!(DIMS[d])
        } else {
            json!(d)
        }
    }

    fn axis_str(&self, d: usize) -> String {
        if self.named {
            DIMS[d].to_owned()
        } else {
            d.to_string()
        }
    }
}

fn random_chunks(g: &mut Gen, shape: &[usize]) -> Vec<usize> {
    let mut chunk: Vec<usize> = shape.iter().map(|&n| g.range(1, n)).collect();
    if chunk == shape {
        chunk[0] = 1;
    }
    chunk
}

fn codec(g: &mut Gen) -> u32 {
    g.pick(&[CHUNK_PAYLOAD_CODEC_V1.raw, CHUNK_PAYLOAD_CODEC_V1.zstd])
}

#[derive(Debug, Clone, Copy)]
enum Filter {
    Cmp(&'static str, f64),
    Null(bool),
}

impl Filter {
    fn generate(g: &mut Gen, ds: &Dataset) -> Self {
        let finite: Vec<f64> = ds.vals.iter().copied().filter(|v| !v.is_nan()).collect();
        match g.below(8) {
            0 => Self::Null(true),
            1 => Self::Null(false),
            _ => {
                let x = if finite.is_empty() {
                    0.0
                } else {
                    g.pick(&finite)
                };
                Self::Cmp(g.pick(&["eq", "ne", "lt", "le", "gt", "ge"]), x)
            }
        }
    }

    fn json(self) -> Value {
        match self {
            Self::Cmp(op, x) => json!({ op: x }),
            Self::Null(true) => json!({ "is_null": true }),
            Self::Null(false) => json!({ "is_not_null": true }),
        }
    }

    /// Null cells (NaN or the fill) match only `ne` and `is_null`.
    fn keeps(self, v: f64, fill: Option<f64>) -> bool {
        let null = v.is_nan() || fill == Some(v);
        match self {
            Self::Null(want) => null == want,
            Self::Cmp(op, _) if null => op == "ne",
            Self::Cmp(op, x) => match op {
                "eq" => v == x,
                "ne" => v != x,
                "lt" => v < x,
                "le" => v <= x,
                "gt" => v > x,
                _ => v >= x,
            },
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum Op {
    Fold(K),
    Median,
    Quantile(f64),
    Hist(Option<(f64, f64)>),
}

impl Op {
    fn eval(self, cells: &[(usize, f64)]) -> Vec<f64> {
        let v: Vec<f64> = cells.iter().map(|c| c.1).collect();
        match self {
            Self::Fold(k) => vec![reference(k, cells)],
            Self::Median => vec![ref_quantile(&v, 0.5)],
            Self::Quantile(q) => vec![ref_quantile(&v, q)],
            Self::Hist(r) => ref_hist(&v, r).0,
        }
    }

    fn insert(self, q: &mut Map<String, Value>, axes: &[Value], ds: &Dataset) {
        let with_axes = |mut o: Value| {
            if !axes.is_empty() {
                o["axes"] = json!(axes);
            }
            o
        };
        let (key, arg) = match self {
            Self::Fold(K::NullCount { fill }) if ds.fill_value() == Some(fill) => {
                ("null_count".to_owned(), json!(axes))
            }
            Self::Fold(K::NullCount { fill }) => {
                ("null_count".to_owned(), with_axes(json!({ "fill": fill })))
            }
            Self::Fold(k) => (op_json(k).0, json!(axes)),
            Self::Median => ("median".to_owned(), json!(axes)),
            Self::Quantile(p) => ("quantile".to_owned(), with_axes(json!({ "q": p }))),
            Self::Hist(None) => ("histogram".to_owned(), with_axes(json!({ "bins": BINS }))),
            Self::Hist(Some((lo, hi))) => (
                "histogram".to_owned(),
                with_axes(json!({ "bins": BINS, "min": lo, "max": hi })),
            ),
        };
        q.insert(key, arg);
    }

    fn read(self, ex: &QueryExecutionPreview, scalar: bool) -> Option<Vec<f64>> {
        match self {
            Self::Fold(k) => actual(k, &fields(ex), scalar),
            Self::Median if scalar => ex.operation_median.map(|v| vec![v]),
            Self::Median => ex.operation_reduced_median.clone(),
            Self::Quantile(_) if scalar => ex.operation_quantile.map(|v| vec![v]),
            Self::Quantile(_) => ex.operation_reduced_quantile.clone(),
            Self::Hist(_) if scalar => ex.operation_histogram_counts.clone(),
            Self::Hist(_) => ex.operation_reduced_histogram_counts.clone(),
        }
    }
}

fn fields(ex: &QueryExecutionPreview) -> OperationPreviewFields {
    macro_rules! copy {
        ($($f:ident = $e:ident),* $(,)?) => {
            OperationPreviewFields { $($f: ex.$e.clone(),)* ..Default::default() }
        };
    }
    copy!(
        element_count = operation_element_count,
        sum = operation_sum,
        mean = operation_mean,
        min = operation_min,
        max = operation_max,
        var = operation_var,
        std = operation_std,
        product = operation_product,
        norm_l1 = operation_norm_l1,
        norm_l2 = operation_norm_l2,
        nan_mean = operation_nan_mean,
        nan_std = operation_nan_std,
        all_finite = operation_all_finite,
        any_nan = operation_any_nan,
        any_inf = operation_any_inf,
        nan_count = operation_nan_count,
        inf_count = operation_inf_count,
        null_count = operation_null_count,
        argmin_index = operation_argmin_index,
        argmax_index = operation_argmax_index,
        reduced_sum = operation_reduced_sum,
        reduced_mean = operation_reduced_mean,
        reduced_min = operation_reduced_min,
        reduced_max = operation_reduced_max,
        reduced_count = operation_reduced_count,
        reduced_var = operation_reduced_var,
        reduced_std = operation_reduced_std,
        reduced_product = operation_reduced_product,
        reduced_norm_l1 = operation_reduced_norm_l1,
        reduced_norm_l2 = operation_reduced_norm_l2,
        reduced_nan_mean = operation_reduced_nan_mean,
        reduced_nan_std = operation_reduced_nan_std,
        reduced_all_finite = operation_reduced_all_finite,
        reduced_any_nan = operation_reduced_any_nan,
        reduced_any_inf = operation_reduced_any_inf,
        reduced_nan_count = operation_reduced_nan_count,
        reduced_inf_count = operation_reduced_inf_count,
        reduced_null_count = operation_reduced_null_count,
        reduced_argmin = operation_reduced_argmin,
        reduced_argmax = operation_reduced_argmax,
    )
}

fn fold_op(g: &mut Gen, ds: &Dataset, nth: usize) -> K {
    match OPS[nth % OPS.len()] {
        K::NullCount { .. } => K::NullCount {
            fill: ds.fill_value().unwrap_or_else(|| g.below(6) as f64),
        },
        k => k,
    }
}

fn stat_op(g: &mut Gen) -> Op {
    match g.index % 4 {
        0 => Op::Median,
        1 => Op::Quantile(g.pick(&[0.0, 0.25, 0.7, 1.0])),
        2 => Op::Hist(None),
        _ => Op::Hist(Some((0.0, 8.0))),
    }
}

/// One query and the result the reference expects.
#[derive(Debug, Clone)]
struct Query {
    json: Value,
    /// `None` for a plain read, where `want` holds the selected values.
    op: Option<Op>,
    shape: Option<Vec<u64>>,
    want: Vec<f64>,
    /// Masked selection expected in the preview, when the engine defines one.
    preview: Option<Vec<f64>>,
}

/// Output shape and the `(index, value)` cells behind each output position.
type Groups = (Option<Vec<u64>>, Vec<Vec<(usize, f64)>>);

/// Selected cells plus the query keys that produced them.
struct Selection {
    q: Map<String, Value>,
    idx: Vec<Vec<usize>>,
    shape: Vec<usize>,
    vals: Vec<f64>,
    keep: Vec<bool>,
    filtered: bool,
}

fn select(g: &mut Gen, ds: &Dataset, slice: bool, filter: bool) -> Selection {
    let mut q = Map::new();
    q.insert("dataset".into(), json!("a"));
    let mut idx: Vec<Vec<usize>> = ds.shape.iter().map(|&n| (0..n).collect()).collect();
    if slice {
        let mut sel = Vec::new();
        for (d, &n) in ds.shape.iter().enumerate() {
            let start = g.below(n.div_ceil(2));
            let stop = g.range(start + 1, n);
            let step = g.pick(&[1, 1, 2]);
            let mut s = json!({ "start": start, "stop": stop, "step": step });
            if let Some(l) = &ds.labels[d] {
                let unique = l.iter().enumerate().all(|(i, x)| !l[..i].contains(x));
                if unique && g.chance(60) {
                    s = json!({ "start_label": l[start], "step": step });
                    if stop < n {
                        s["stop_label"] = json!(l[stop]);
                    }
                }
            }
            idx[d] = (start..stop).step_by(step).collect();
            sel.push(s);
        }
        q.insert("selection".into(), json!(sel));
    }
    let shape: Vec<usize> = idx.iter().map(Vec::len).collect();
    let source: Vec<Vec<usize>> = (0..shape.iter().product())
        .map(|li| {
            coords(li, &shape)
                .iter()
                .zip(&idx)
                .map(|(&c, i)| i[c])
                .collect()
        })
        .collect();
    let vals: Vec<f64> = source
        .iter()
        .map(|c| ds.vals[linear(c, &ds.shape)])
        .collect();
    let mut keep = vec![true; vals.len()];
    if filter {
        let f = Filter::generate(g, ds);
        q.insert("filter".into(), f.json());
        for (k, &v) in keep.iter_mut().zip(&vals) {
            *k = f.keeps(v, ds.fill_value());
        }
    }
    Selection {
        q,
        idx,
        shape,
        vals,
        keep,
        filtered: filter,
    }
}

impl Selection {
    fn label_filter(&mut self, g: &mut Gen, ds: &Dataset) {
        let axes: Vec<usize> = (0..ds.shape.len())
            .filter(|&d| ds.labels[d].is_some())
            .collect();
        let d = g.pick(&axes);
        let labels = ds.labels[d].as_ref().unwrap();
        let want = &labels[g.below(labels.len())];
        self.q.insert(
            "label_filter".into(),
            json!({ "axis": ds.axis_str(d), "eq": want }),
        );
        self.filtered = true;
        for (li, k) in self.keep.iter_mut().enumerate() {
            *k &= labels[self.idx[d][coords(li, &self.shape)[d]]] == *want;
        }
    }

    fn masked(&self, ds: &Dataset) -> Option<Vec<f64>> {
        let mask = if !self.filtered {
            0.0
        } else if ds.dt.is_integer() {
            ds.fill_value()?
        } else {
            f64::NAN
        };
        Some(
            self.vals
                .iter()
                .zip(&self.keep)
                .map(|(&v, &k)| if k { v } else { mask })
                .collect(),
        )
    }

    /// Cells per output position when reducing `axes` (empty reduces everything).
    fn groups(&self, axes: &[usize]) -> Groups {
        let mut marked = self.vals.clone();
        for (v, &k) in marked.iter_mut().zip(&self.keep) {
            if !k {
                *v = f64::INFINITY;
            }
        }
        if axes.is_empty() {
            let cells = marked
                .into_iter()
                .enumerate()
                .filter(|c| c.1 != f64::INFINITY)
                .collect();
            return (None, vec![cells]);
        }
        let e = axis_expect(&marked, &self.shape, axes, &|v| v != f64::INFINITY);
        (e.shape, e.cells)
    }

    fn finish(
        self,
        ds: &Dataset,
        op: Option<Op>,
        shape: Option<Vec<u64>>,
        want: Vec<f64>,
    ) -> Query {
        let preview = self.masked(ds);
        Query {
            json: Value::Object(self.q),
            op,
            shape,
            want,
            preview,
        }
    }
}

fn reduce(mut s: Selection, ds: &Dataset, op: Op, axes: &[usize], by_name: bool) -> Query {
    let tokens: Vec<Value> = axes.iter().map(|&d| ds.axis(d, by_name)).collect();
    op.insert(&mut s.q, &tokens, ds);
    let (shape, groups) = s.groups(axes);
    let want = groups.iter().flat_map(|c| op.eval(c)).collect();
    s.finish(ds, Some(op), shape, want)
}

fn read_query(g: &mut Gen, ds: &Dataset) -> Query {
    let slice = g.chance(60);
    let filter = (!ds.dt.is_integer() || ds.fill.is_some()) && g.chance(50);
    let s = select(g, ds, slice, filter);
    let want = s.masked(ds).unwrap();
    s.finish(ds, None, None, want)
}

fn reduce_query(g: &mut Gen, ds: &Dataset, op: Op) -> Query {
    let (slice, filter) = (g.chance(50), g.chance(50));
    let s = select(g, ds, slice, filter);
    let rank = ds.shape.len();
    let per_axis = rank > 1 && (ds.dt != D::F16 || !matches!(op, Op::Fold(_))) && g.chance(50);
    let mut axes = Vec::new();
    if per_axis {
        axes.push(g.below(rank));
        if rank == 3 && g.chance(50) {
            axes.push((axes[0] + 1) % 3);
            axes.sort_unstable();
        }
    }
    reduce(s, ds, op, &axes, g.chance(70))
}

/// `label_filter`, index `group_by`, and label `group_by`.
fn metadata_query(g: &mut Gen, ds: &Dataset, nth: usize) -> Query {
    let (slice, filter) = (g.chance(40), g.chance(30));
    let mut s = select(g, ds, slice, filter);
    let rank = ds.shape.len();
    let op = Op::Fold(g.pick(&[K::Sum, K::Mean, K::Count, K::Min, K::Max]));
    let kind = if rank == 1 || ds.dt == D::F16 {
        0
    } else {
        (g.index + nth) % 3
    };
    match kind {
        0 => {
            s.label_filter(g, ds);
            reduce(s, ds, op, &[], false)
        }
        1 => {
            let keep = g.below(rank);
            let axes: Vec<usize> = (0..rank).filter(|&d| d != keep).collect();
            s.q.insert("group_by".into(), json!([ds.axis_str(keep)]));
            op.insert(&mut s.q, &[], ds);
            let (shape, groups) = s.groups(&axes);
            let want = groups.iter().flat_map(|c| op.eval(c)).collect();
            s.finish(ds, Some(op), shape, want)
        }
        _ => {
            let labeled: Vec<usize> = (0..rank).filter(|&d| ds.labels[d].is_some()).collect();
            let keep = g.pick(&labeled);
            s.q.insert(
                "group_by".into(),
                json!({ "by": "labels", "axes": [ds.axis_str(keep)] }),
            );
            op.insert(&mut s.q, &[], ds);
            let labels = ds.labels[keep].as_ref().unwrap();
            // Groups appear in order of first occurrence.
            let mut order: Vec<&String> = Vec::new();
            let slot: Vec<usize> = s.idx[keep]
                .iter()
                .map(|&i| {
                    order
                        .iter()
                        .position(|l| **l == labels[i])
                        .unwrap_or_else(|| {
                            order.push(&labels[i]);
                            order.len() - 1
                        })
                })
                .collect();
            let mut groups = vec![Vec::new(); order.len()];
            for (li, &v) in s.vals.iter().enumerate() {
                if s.keep[li] {
                    groups[slot[coords(li, &s.shape)[keep]]].push((li, v));
                }
            }
            let want = groups.iter().flat_map(|c| op.eval(c)).collect();
            s.finish(ds, Some(op), Some(vec![order.len() as u64]), want)
        }
    }
}

/// Valid `(mode, align, pad)` combinations for `ds`.
fn window_combos(ds: &Dataset) -> Vec<(&'static str, &'static str, &'static str)> {
    let mut out = Vec::new();
    for mode in ["bins", "rolling"] {
        for align in ["start", "end"] {
            for pad in ["none", "0", "nan", "fill"] {
                let invalid = (mode == "rolling" && align == "end" && pad == "none")
                    || (pad == "nan" && ds.dt.is_integer())
                    || (pad == "fill" && ds.fill.is_none());
                if !invalid {
                    out.push((mode, align, pad));
                }
            }
        }
    }
    out
}

/// Window starts along an axis of length `n`.
fn window_starts(
    mode: &str,
    align: &str,
    padded: bool,
    size: isize,
    step: usize,
    n: isize,
) -> Vec<isize> {
    let end = align == "end";
    if mode == "bins" {
        let count = (n + size - 1) / size;
        let first = if end { n - count * size } else { 0 };
        return (0..count).map(|w| first + w * size).collect();
    }
    let (first, last) = match (padded, end) {
        (false, _) => (0, n - size),
        (true, false) => (1 - size, n - size),
        (true, true) => (0, n - 1),
    };
    (first..=last).step_by(step).collect()
}

fn window_query(g: &mut Gen, ds: &Dataset, nth: usize) -> Query {
    let combos = window_combos(ds);
    let (mode, align, pad) = combos[(g.index * 4 + nth) % combos.len()];
    let pad_value = match pad {
        "none" => None,
        "0" => Some(0.0),
        "nan" => Some(f64::NAN),
        _ => ds.fill_value(),
    };
    let mut k = fold_op(g, ds, g.index * 4 + nth + 7);
    let slice = g.chance(30);
    let filter = g.chance(25);
    let mut s = select(g, ds, slice, filter);
    let rank = s.shape.len();
    let axis = g.below(rank);
    let n = s.shape[axis];
    let size = g.range(1, n.min(5));
    let step = if mode == "rolling" { g.range(1, 3) } else { 1 };
    let min_count = if g.chance(30) { g.range(1, size) } else { 1 };
    // Excluded: boolean window results ignore `min_count` and return a plain bool
    // where the docs promise NaN.
    if matches!(k, K::AllFinite | K::AnyNan | K::AnyInf) && (filter || min_count > 1) {
        k = K::NanCount;
    }
    let by_name = g.chance(70);
    let mut w = json!({
        "axis": ds.axis(axis, by_name),
        "size": size,
        "mode": mode,
        "align": align,
        "pad": pad,
    });
    if mode == "rolling" && step > 1 {
        w["step"] = json!(step);
    }
    if min_count > 1 {
        w["min_count"] = json!(min_count);
    }
    s.q.insert("window".into(), w);

    let mut reduced = vec![axis];
    if rank > 1 && g.chance(30) {
        reduced.push((axis + g.range(1, rank - 1)) % rank);
        reduced.sort_unstable();
    }
    let tokens: Vec<Value> = if reduced.len() == 1 && g.chance(70) {
        Vec::new()
    } else {
        reduced.iter().map(|&d| ds.axis(d, by_name)).collect()
    };
    let op = Op::Fold(k);
    op.insert(&mut s.q, &tokens, ds);

    let starts = window_starts(
        mode,
        align,
        pad_value.is_some(),
        size as isize,
        step,
        n as isize,
    );
    let kept: Vec<usize> = (0..rank)
        .filter(|d| *d == axis || !reduced.contains(d))
        .collect();
    let out: Vec<usize> = kept
        .iter()
        .map(|&d| if d == axis { starts.len() } else { s.shape[d] })
        .collect();
    let fibers: usize = reduced
        .iter()
        .filter(|&&d| d != axis)
        .map(|&d| s.shape[d])
        .product();
    let mut cells = vec![Vec::new(); out.iter().product()];
    let mut real = vec![0usize; cells.len()];
    for (w, &start) in starts.iter().enumerate() {
        // Unpadded short bins count slots from their first real cell.
        let base = if pad_value.is_some() {
            start
        } else {
            start.max(0)
        };
        for (li, &v) in s.vals.iter().enumerate() {
            let mut c = coords(li, &s.shape);
            let a = c[axis] as isize;
            if !s.keep[li] || a < start || a >= start + size as isize {
                continue;
            }
            c[axis] = w;
            let o = linear(&kept.iter().map(|&d| c[d]).collect::<Vec<_>>(), &out);
            cells[o].push(((a - base) as usize, v));
            real[o] += 1;
        }
        if let Some(p) = pad_value {
            for slot in 0..size {
                if (0..n as isize).contains(&(start + slot as isize)) {
                    continue;
                }
                for (o, cell) in cells.iter_mut().enumerate() {
                    let dim = kept.iter().position(|&d| d == axis).unwrap();
                    if coords(o, &out)[dim] == w {
                        cell.extend(std::iter::repeat_n((slot, p), fibers));
                    }
                }
            }
        }
    }
    let want = cells
        .iter()
        .zip(&real)
        .map(|(c, &r)| match k {
            _ if r >= min_count => reference(k, c),
            K::ArgMin | K::ArgMax => 0.0,
            _ => f64::NAN,
        })
        .collect();
    s.finish(ds, Some(op), Some(wide(&out)), want)
}

struct Stored {
    label: String,
    path: PathBuf,
    bytes: Vec<u8>,
    zones: bool,
}

fn store(dir: &Path, ds: &Dataset, name: &str, chunk: &[usize], codec: u32) -> [Stored; 2] {
    let on = dir.join(format!("{name}-on.tet"));
    let mut session = TetWriterSession::create(&on);
    session.push_dataset(ds.write("a", chunk, codec)).unwrap();
    session.commit().unwrap();
    let off = dir.join(format!("{name}-off.tet"));
    std::fs::copy(&on, &off).unwrap();
    clear_embedded_indexes(&off).unwrap();
    [(on, true), (off, false)].map(|(path, zones)| Stored {
        label: format!("chunks={chunk:?} codec={codec} zones={zones}"),
        bytes: std::fs::read(&path).unwrap(),
        path,
        zones,
    })
}

#[derive(Clone, Copy, Debug)]
struct Exec {
    parallel: bool,
    budget: u64,
    out_of_core: bool,
}

const ROOMY: u64 = 1 << 30;
const TIGHT: u64 = 1;

/// Evidence that the variants reached different engine paths.
#[derive(Default)]
struct Seen {
    skipped: AtomicUsize,
    parallel: AtomicUsize,
    spilled: AtomicUsize,
    linear: AtomicUsize,
}

fn bump(c: &AtomicUsize, hit: bool) {
    c.fetch_add(usize::from(hit), Ordering::Relaxed);
}

fn execute(f: &Stored, q: &Query, e: Exec, ds: &Dataset, seen: &Seen) -> Vec<f64> {
    let mut json = q.json.clone();
    json["execution"] = json!({
        "device": "cpu",
        "fold_parallel": e.parallel,
        "memory_budget_bytes": e.budget,
    });
    let ctx = || format!("{} {e:?} {json}", f.label);
    let run = || run_query(&f.path, &f.bytes, &json, ds.vals.len());
    let resp = if e.out_of_core {
        with_out_of_core(run)
    } else {
        run()
    }
    .unwrap_or_else(|err| panic!("{}: {err}", ctx()));
    let plan = resp.read_plan.as_ref().expect("read plan");
    let skipped = plan.zone_filter_skipped_chunks + plan.index_filter_skipped_chunks;
    assert!(f.zones || skipped == 0, "{}: skipped without zones", ctx());
    let ex = resp.execution.as_ref().expect("execution");
    assert_eq!(ex.memory_budget_bytes, Some(e.budget), "{}", ctx());
    if !e.parallel {
        assert_ne!(ex.fold_parallel, Some(true), "{}", ctx());
    }
    bump(&seen.skipped, skipped > 0);
    bump(&seen.parallel, ex.fold_parallel == Some(true));
    bump(
        &seen.spilled,
        ex.memory_strategy == Some("temp_spill_materialize"),
    );
    bump(&seen.linear, ex.fold_linear_scan == Some(true));

    let preview = exec_preview(ds.dt, ex);
    let Some(op) = q.op else {
        assert!(
            same(&preview, &q.want, 0.0),
            "{}: got {preview:?}, want {:?}",
            ctx(),
            q.want
        );
        return preview;
    };
    let got = op
        .read(ex, q.shape.is_none())
        .unwrap_or_else(|| panic!("{}: no result in {ex:?}", ctx()));
    assert!(
        same(&got, &q.want, 1e-9),
        "{}: got {got:?}, want {:?}",
        ctx(),
        q.want
    );
    assert_eq!(ex.operation_reduced_shape, q.shape, "{}", ctx());
    if let Some(want) = &q.preview {
        assert!(
            same(&preview, want, 0.0),
            "{}: preview {preview:?}, want {want:?}",
            ctx()
        );
    }
    got
}

#[derive(Debug)]
struct Case {
    index: usize,
    ds: Dataset,
    layouts: [(Vec<usize>, u32); 2],
    queries: Vec<Query>,
}

fn build_case(g: &mut Gen) -> Case {
    let ds = Dataset::generate(g);
    // The first layout is one chunk or row slabs; the second is tiled.
    let mut a = ds.shape.clone();
    if g.chance(50) {
        a[0] = g.range(1, a[0] - 1);
    }
    let layouts = [
        (a, CHUNK_PAYLOAD_CODEC_V1.raw),
        (random_chunks(g, &ds.shape), codec(g)),
    ];
    let mut queries = vec![
        read_query(g, &ds),
        // An unfiltered full-array fold can take the out-of-core linear scan.
        reduce(
            select(g, &ds, false, false),
            &ds,
            Op::Fold(K::Sum),
            &[],
            false,
        ),
    ];
    // Two per case, so ten cases cover every fold op.
    for nth in 0..2 {
        let op = Op::Fold(fold_op(g, &ds, g.index * 2 + nth));
        queries.push(reduce_query(g, &ds, op));
    }
    let op = stat_op(g);
    queries.push(reduce_query(g, &ds, op));
    for nth in 0..2 {
        queries.push(metadata_query(g, &ds, nth));
    }
    for nth in 0..4 {
        queries.push(window_query(g, &ds, nth));
    }
    Case {
        index: g.index,
        ds,
        layouts,
        queries,
    }
}

#[test]
fn generated_queries_match_reference_on_every_path() {
    let seen = Seen::default();
    let cases = 10;
    for_each_case(0x0919_0001, cases, build_case, |case| {
        let dir = tempfile::tempdir().unwrap();
        let [a_on, a_off] = store(
            dir.path(),
            &case.ds,
            "a",
            &case.layouts[0].0,
            case.layouts[0].1,
        );
        let [b_on, b_off] = store(
            dir.path(),
            &case.ds,
            "b",
            &case.layouts[1].0,
            case.layouts[1].1,
        );
        let ex = |parallel, budget| Exec {
            parallel,
            budget,
            out_of_core: false,
        };
        for (i, q) in case.queries.iter().enumerate() {
            let base = execute(&a_off, q, ex(false, ROOMY), &case.ds, &seen);
            // The second run flips every variable at once. The third rotates through
            // mixed settings to keep the number of executions small.
            let turn = case.index + i;
            let mixed = [&a_on, &b_off, &b_on, &a_off][turn % 4];
            let mixed_exec = if i == 1 {
                Exec {
                    parallel: false,
                    budget: TIGHT,
                    out_of_core: true,
                }
            } else {
                ex(turn % 2 == 0, if turn % 8 < 4 { TIGHT } else { ROOMY })
            };
            let mut runs = vec![(&b_on, ex(true, TIGHT)), (mixed, mixed_exec)];
            if i == 1 {
                // One query per case changes a single variable at a time. Parallelism
                // is compared on the tiled layout, which always has several chunks.
                runs.extend([
                    (&a_on, ex(false, ROOMY)),
                    (&a_off, ex(false, TIGHT)),
                    (&b_off, ex(false, ROOMY)),
                    (&b_off, ex(true, ROOMY)),
                ]);
            }
            for (f, e) in runs {
                let got = execute(f, q, e, &case.ds, &seen);
                assert!(same(&got, &base, 1e-9), "{}: {got:?} != {base:?}", q.json);
            }
        }
    });
    for (what, c) in [
        ("chunk skipping", &seen.skipped),
        ("parallel folds", &seen.parallel),
        ("spilled statistics", &seen.spilled),
        ("linear scans", &seen.linear),
    ] {
        assert!(
            c.load(Ordering::Relaxed) > 0,
            "no generated query reached {what}"
        );
    }
}

fn raw_spec(w: &TetDatasetWrite) -> RawArrayWrite<'_> {
    RawArrayWrite::from_tensor(
        &w.name,
        w.dtype,
        &w.shape,
        &w.chunk_shape,
        w.chunk_codec,
        &w.data,
        None,
    )
}

fn stream_meta(w: &TetDatasetWrite) -> ArrayWriteMeta<'_> {
    ArrayWriteMeta::row_major(&w.name, w.dtype, &w.shape, &w.chunk_shape, None)
}

fn stream_spec(w: &TetDatasetWrite) -> TetDatasetStreamSpec {
    let mut s =
        TetDatasetStreamSpec::row_major(&w.name, w.dtype, &w.shape, &w.chunk_shape).unwrap();
    s.attrs.clone_from(&w.attrs);
    s.dim_names.clone_from(&w.dim_names);
    s.coords.clone_from(&w.coords);
    s
}

fn fill_tile(
    all: &[&TetDatasetWrite],
    job: &StreamTileJob<'_>,
    buf: &mut [u8],
) -> Result<(), CatalogError> {
    let w = all.iter().find(|w| w.name == job.dataset_name).unwrap();
    let narrow = |s: &[u64]| s.iter().map(|&x| x as usize).collect::<Vec<_>>();
    let elem = D::try_from_wire_tag(w.dtype).unwrap().elem_size();
    buf.copy_from_slice(&tile_bytes(
        &w.data,
        elem,
        &narrow(&w.shape),
        &narrow(&w.chunk_shape),
        &job.chunk_coord,
    ));
    Ok(())
}

fn commit(path: &Path, all: &[&TetDatasetWrite]) {
    let mut s = TetWriterSession::create(path);
    for w in all {
        s.push_dataset((*w).clone()).unwrap();
    }
    s.commit().unwrap();
}

/// Give a low-level writer's output the same metadata and indexes a session writes.
fn attach_metadata(path: &Path, all: &[&TetDatasetWrite]) {
    let mut m = TetMetadataV1::default();
    for w in all {
        m.dataset_mut(&w.name)
            .apply_import(&w.attrs, w.dim_names.as_ref(), w.coords.as_ref());
    }
    write_footer_blob(
        path,
        &FooterBlobV1 {
            history: Vec::new(),
            metadata: Some(m),
            metadata_ref: None,
        },
    )
    .unwrap();
    embed_indexes_in_tet(path, EMBEDDED_STANDALONE_GENERATION).unwrap();
}

#[derive(Debug, Clone, Copy)]
enum Writer {
    Session,
    SessionFill(usize),
    SessionMixed,
    SessionAppend,
    SessionAppendFill,
    Raw,
    MultiRaw,
    OneChunk,
    Streaming(usize),
    AppendRaw,
    AppendStreaming,
    AppendMixed,
    Merge,
    Shard,
}

/// Write `a` and, where the writer takes several datasets, `b`. Returns the file and
/// whether `b` is in it.
fn write_with(
    writer: Writer,
    dir: &Path,
    a: &TetDatasetWrite,
    b: &TetDatasetWrite,
) -> (PathBuf, bool) {
    let path = dir.join(format!("{writer:?}.tet").replace(['(', ')'], ""));
    let both = [a, b];
    let fill = |job: &StreamTileJob<'_>, buf: &mut [u8]| fill_tile(&both, job, buf);
    let mut many = true;
    match writer {
        Writer::Session => commit(&path, &both),
        Writer::SessionFill(jobs) => {
            let mut s = TetWriterSession::create(&path);
            s.push_dataset_streaming(stream_spec(a)).unwrap();
            s.push_dataset_streaming(stream_spec(b)).unwrap();
            s.commit_with_fill(jobs, fill).unwrap();
        }
        Writer::SessionMixed => {
            let mut s = TetWriterSession::create(&path);
            s.push_dataset(b.clone()).unwrap();
            s.push_dataset_streaming(stream_spec(a)).unwrap();
            s.commit_with_fill(2, fill).unwrap();
        }
        Writer::SessionAppend => {
            commit(&path, &[b]);
            let mut s = TetWriterSession::open_append(&path).unwrap();
            s.push_dataset(a.clone()).unwrap();
            s.commit().unwrap();
        }
        Writer::SessionAppendFill => {
            commit(&path, &[b]);
            let mut s = TetWriterSession::open_append(&path).unwrap();
            s.push_dataset_streaming(stream_spec(a)).unwrap();
            s.commit_with_fill(2, fill).unwrap();
        }
        Writer::Raw => {
            write_raw_array_file(&path, &raw_spec(a)).unwrap();
            attach_metadata(&path, &[a]);
            many = false;
        }
        Writer::MultiRaw => {
            write_multi_raw_array_file(&path, &[raw_spec(a), raw_spec(b)]).unwrap();
            attach_metadata(&path, &both);
        }
        Writer::OneChunk => {
            let spec = OneChunkRawWrite {
                name: &a.name,
                dtype: a.dtype,
                shape: &a.shape,
                chunk_shape: &a.shape,
                payload: &a.data,
            };
            write_one_chunk_raw_file(&path, &spec).unwrap();
            attach_metadata(&path, &[a]);
            many = false;
        }
        Writer::Streaming(jobs) => {
            let fills: Vec<Option<Vec<u8>>> = both
                .iter()
                .map(|w| crate::catalog::zone::fill_le_bytes(w.dtype, Some(&w.attrs)))
                .collect();
            let acc = write_multi_raw_array_streaming(
                &path,
                &[stream_meta(a), stream_meta(b)],
                jobs,
                fill,
                None,
                Some(&fills),
            )
            .unwrap();
            attach_metadata(&path, &both);
            embed_indexes_in_tet_with_zones(
                &path,
                EMBEDDED_STANDALONE_GENERATION,
                Some(acc.into_zones()),
                None,
            )
            .unwrap();
        }
        Writer::AppendRaw | Writer::AppendStreaming => {
            write_raw_array_file(&path, &raw_spec(b)).unwrap();
            if matches!(writer, Writer::AppendRaw) {
                append_multi_raw_array_file(&path, &[raw_spec(a)])
            } else {
                append_multi_raw_array_streaming(&path, &[stream_meta(a)], fill)
            }
            .unwrap();
            attach_metadata(&path, &both);
        }
        Writer::AppendMixed => {
            let mut c = b.clone();
            c.name = "c".into();
            write_raw_array_file(&path, &raw_spec(&c)).unwrap();
            append_multi_mixed(&path, &[raw_spec(b)], &[stream_meta(a)], fill).unwrap();
            attach_metadata(&path, &both);
        }
        Writer::Merge => {
            let (pa, pb) = (dir.join("ma.tet"), dir.join("mb.tet"));
            commit(&pa, &[a]);
            commit(&pb, &[b]);
            merge_tet_files(&path, &[&pa, &pb]).unwrap();
            embed_indexes_in_tet(&path, EMBEDDED_STANDALONE_GENERATION).unwrap();
        }
        Writer::Shard => {
            let pkg = TetPackage::create(dir.join("p.tet.d")).unwrap();
            let mut shard = TetShardWriter::create(&pkg, "s", "only").unwrap();
            shard.push_dataset(a.clone()).unwrap();
            shard.push_dataset(b.clone()).unwrap();
            shard.seal().unwrap();
            publish_parts(&pkg, 1, &["only".to_owned()]).unwrap();
            return (pkg.packed_tet_path(1), true);
        }
    }
    (path, many)
}

fn check_stored(path: &Path, bytes: &[u8], name: &str, ds: &Dataset, writer: Writer) {
    let summary = read_tet_summary_v1(bytes).unwrap();
    let rec = summary.datasets.iter().find(|r| r.name == name).unwrap();
    assert_eq!(
        (rec.dtype, &rec.shape),
        (ds.dt.wire_tag(), &wide(&ds.shape)),
        "{writer:?}"
    );
    assert_eq!(
        summary.metadata.datasets.get(name),
        Some(&ds.metadata()),
        "{writer:?}"
    );
    let got = read_values(path, bytes, name, ds.dt, ds.vals.len());
    assert!(same(&got, &ds.vals, 0.0), "{writer:?} {name}: got {got:?}");
}

#[test]
fn every_writer_stores_the_same_dataset() {
    let build = |g: &mut Gen| {
        // Spread the three cases over f32, i32, and u16.
        g.index = [1, 4, 7][g.index];
        let mut ds = Dataset::generate(g);
        // A fill on every case exercises fill-aware zone maps in each writer.
        ds.fill = Some((FILL_KEYS[g.index % 3], 2.0));
        ds.vals[0] = 2.0;
        g.index += 1;
        let other = Dataset::generate(g);
        let mut queries = vec![
            reduce(
                select(g, &ds, false, false),
                &ds,
                Op::Fold(K::NullCount { fill: 2.0 }),
                &[],
                false,
            ),
            reduce(
                select(g, &ds, true, true),
                &ds,
                Op::Fold(K::Sum),
                &[],
                false,
            ),
            metadata_query(g, &ds, 1),
            window_query(g, &ds, 3),
        ];
        let mut s = select(g, &ds, false, false);
        s.q.insert("filter".into(), Filter::Null(true).json());
        s.filtered = true;
        s.keep = s
            .vals
            .iter()
            .map(|&v| Filter::Null(true).keeps(v, Some(2.0)))
            .collect();
        queries.push(reduce(s, &ds, Op::Fold(K::Count), &[], false));
        let chunk = random_chunks(g, &ds.shape);
        (ds, other, chunk, codec(g), queries)
    };
    let writers = [
        Writer::Session,
        Writer::SessionFill(1),
        Writer::SessionFill(3),
        Writer::SessionMixed,
        Writer::SessionAppend,
        Writer::SessionAppendFill,
        Writer::Raw,
        Writer::MultiRaw,
        Writer::OneChunk,
        Writer::Streaming(2),
        Writer::AppendRaw,
        Writer::AppendStreaming,
        Writer::AppendMixed,
        Writer::Merge,
        Writer::Shard,
    ];
    let seen = Seen::default();
    for_each_case(
        0x0919_0002,
        3,
        build,
        |(ds, other, chunk, codec, queries)| {
            let dir = tempfile::tempdir().unwrap();
            let a = ds.write("a", chunk, *codec);
            let b = other.write("b", &other.shape, CHUNK_PAYLOAD_CODEC_V1.raw);
            for writer in writers {
                let (path, many) = write_with(writer, dir.path(), &a, &b);
                let bytes = std::fs::read(&path).unwrap();
                check_stored(&path, &bytes, "a", ds, writer);
                if many {
                    check_stored(&path, &bytes, "b", other, writer);
                }
                let flags = read_tet_summary_v1(&bytes).unwrap().superblock.flags;
                if let Some(raw) = read_embedded_zone_maps_bytes(&bytes, flags).unwrap() {
                    let stored: GenerationZoneMaps = serde_json::from_slice(&raw).unwrap();
                    let fresh = zone_maps_for_packed(
                        &bytes,
                        stored.generation,
                        STANDALONE_PACKED_SHA256_PLACEHOLDER,
                    )
                    .unwrap();
                    assert_eq!(stored.chunks, fresh.chunks, "{writer:?}: zone maps");
                } else {
                    assert!(matches!(writer, Writer::Shard), "{writer:?}: no zone maps");
                }
                let f = Stored {
                    label: format!("{writer:?}"),
                    path,
                    bytes,
                    zones: true,
                };
                for q in queries {
                    execute(
                        &f,
                        q,
                        Exec {
                            parallel: true,
                            budget: ROOMY,
                            out_of_core: false,
                        },
                        ds,
                        &seen,
                    );
                }
            }
        },
    );
}
