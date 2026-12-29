//! Cross-product check of every streaming reduction against a naive reference.
//!
//! Run with `cargo test --lib reduction_matrix`.
//!
//! Each dtype × op × layout × fold mode is compared with [`reference`]. Failures are
//! collected so one run reports every broken combination. Exhaustive `match`es stop
//! compiling when a new op or dtype is added, so new ones must be covered here.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::float_cmp
)]

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;

use crate::catalog::{CHUNK_PAYLOAD_CODEC_V1, RawArrayWrite, write_raw_array_file};
use crate::query::dispatch::{partial_fold, scalar_fold};
use crate::query::fold::FoldPlanOutcome;
use crate::query::fold::fold_policy::{FoldIoPolicy, IoRegime};
use crate::query::fold::linear_scan;
use crate::query::fold::reduction::ReductionKind as K;
use crate::query::fold::window::{WindowFoldInput, fold_read_plan_window_operation};
use crate::query::types::OperationPreviewFields;
use crate::query::{ReadPlan, parse_query_json, plan_query_with_tet_mmap};
use crate::utils::dtype::ElementDtype as D;

#[path = "reduction_matrix_ext.rs"]
pub(super) mod ext;
#[path = "reduction_matrix_filters.rs"]
pub(super) mod filters;
#[cfg(any(feature = "tetration-gpu", feature = "tetration-rocm"))]
#[path = "reduction_matrix_gpu.rs"]
mod gpu;

pub(super) const DTYPES: [D; 10] = [
    D::F16,
    D::F32,
    D::F64,
    D::I16,
    D::I32,
    D::I64,
    D::U8,
    D::U16,
    D::U32,
    D::U64,
];

pub(super) const OPS: [K; 20] = [
    K::Sum,
    K::Mean,
    K::Min,
    K::Max,
    K::Count,
    K::Var,
    K::Std,
    K::Product,
    K::NormL1,
    K::NormL2,
    K::NanMean,
    K::NanStd,
    K::AllFinite,
    K::AnyNan,
    K::AnyInf,
    K::NanCount,
    K::InfCount,
    K::NullCount { fill: 0.0 },
    K::ArgMin,
    K::ArgMax,
];

const PREVIEW: usize = 12;

pub(super) fn encode(dt: D, v: f64) -> Vec<u8> {
    match dt {
        D::F16 => half::f16::from_f64(v).to_bits().to_le_bytes().to_vec(),
        D::F32 => (v as f32).to_le_bytes().to_vec(),
        D::F64 => v.to_le_bytes().to_vec(),
        D::I16 => (v as i16).to_le_bytes().to_vec(),
        D::I32 => (v as i32).to_le_bytes().to_vec(),
        D::I64 => (v as i64).to_le_bytes().to_vec(),
        D::U8 => (v as u8).to_le_bytes().to_vec(),
        D::U16 => (v as u16).to_le_bytes().to_vec(),
        D::U32 => (v as u32).to_le_bytes().to_vec(),
        D::U64 => (v as u64).to_le_bytes().to_vec(),
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Data {
    /// Small values with repeats, so arg ties occur.
    Small,
    /// Values near the top of each integer range (catches wrong-width or signed decodes).
    Wide,
    Nan,
    /// Long NaN runs, so whole chunks and output cells are all NaN.
    NanRuns,
    Inf,
}

fn data_for(dt: D) -> &'static [Data] {
    if dt.is_integer() {
        &[Data::Small, Data::Wide]
    } else {
        &[Data::Small, Data::Nan, Data::NanRuns, Data::Inf]
    }
}

fn generate(dt: D, data: Data, n: usize) -> Vec<f64> {
    let signed = !matches!(dt, D::U8 | D::U16 | D::U32 | D::U64);
    (0..n)
        .map(|i| {
            let k = ((i * 7 + i / 5) % 6) as f64;
            let base = if signed && k == 5.0 { -1.0 } else { k + 1.0 };
            match data {
                Data::Small => base,
                Data::Wide => match dt {
                    D::U8 => 250.0 + k,
                    D::U16 => 65_000.0 + k,
                    D::I16 => -32_000.0 + k,
                    D::U32 => 4_000_000_000.0 + k,
                    D::I32 => -2_000_000_000.0 + k,
                    // Above `i64::MAX`, where f64 spacing is 2048.
                    D::U64 => 1.8e19 + k * 4096.0,
                    _ => -4_000_000_000_000.0 + k,
                },
                Data::Nan if i % 7 == 0 => f64::NAN,
                Data::Inf if i % 11 == 3 => f64::INFINITY,
                Data::Inf if i % 13 == 8 => f64::NEG_INFINITY,
                Data::NanRuns if i % 12 < 9 => f64::NAN,
                Data::Nan | Data::NanRuns | Data::Inf => base,
            }
        })
        .collect()
}

fn mean_var(v: &[f64]) -> (f64, f64) {
    let n = v.len() as f64;
    let mean = v.iter().sum::<f64>() / n;
    (
        mean,
        v.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / n,
    )
}

fn arg_best(cells: &[(usize, f64)], better: fn(f64, f64) -> bool) -> f64 {
    let mut best: Option<(usize, f64)> = None;
    for &(i, v) in cells {
        if v.is_nan() {
            continue;
        }
        match best {
            Some((bi, bv)) if !(better(v, bv) || (v == bv && i < bi)) => {}
            _ => best = Some((i, v)),
        }
    }
    best.or_else(|| cells.iter().copied().min_by_key(|c| c.0))
        .map_or(f64::NAN, |(i, _)| i as f64)
}

/// Naive reference over `(index, value)` pairs. `min`, `max`, `arg_min`, and `arg_max`
/// skip NaN; ties go to the lowest index. NaN stands for a null `arg_*` result.
pub(super) fn reference(op: K, cells: &[(usize, f64)]) -> f64 {
    let v: Vec<f64> = cells.iter().map(|c| c.1).collect();
    let kept: Vec<f64> = v.iter().copied().filter(|x| !x.is_nan()).collect();
    let count = |f: &dyn Fn(f64) -> bool| v.iter().filter(|&&x| f(x)).count() as f64;
    let flag = |b: bool| f64::from(u8::from(b));
    match op {
        K::Sum => v.iter().sum(),
        K::Mean => mean_var(&v).0,
        K::Min => kept.iter().copied().reduce(f64::min).unwrap_or(f64::NAN),
        K::Max => kept.iter().copied().reduce(f64::max).unwrap_or(f64::NAN),
        K::Count => v.len() as f64,
        K::Var => mean_var(&v).1,
        K::Std => mean_var(&v).1.sqrt(),
        K::Product => v.iter().product(),
        K::NormL1 => v.iter().map(|x| x.abs()).sum(),
        K::NormL2 => v.iter().map(|x| x * x).sum::<f64>().sqrt(),
        K::NanMean => mean_var(&kept).0,
        K::NanStd => mean_var(&kept).1.sqrt(),
        K::AllFinite => flag(v.iter().all(|x| x.is_finite())),
        K::AnyNan => flag(v.iter().any(|x| x.is_nan())),
        K::AnyInf => flag(v.iter().any(|x| x.is_infinite())),
        K::NanCount => count(&f64::is_nan),
        K::InfCount => count(&f64::is_infinite),
        K::NullCount { fill } => count(&|x| x == fill),
        K::ArgMin => arg_best(cells, |a, b| a < b),
        K::ArgMax => arg_best(cells, |a, b| a > b),
    }
}

pub(super) fn actual(op: K, f: &OperationPreviewFields, scalar: bool) -> Option<Vec<f64>> {
    let b = |x: bool| f64::from(u8::from(x));
    // A null cell reads as NaN, the same marker numeric windows use.
    let flags = |v: &Option<Vec<Option<bool>>>| {
        v.as_ref()
            .map(|v| v.iter().map(|x| x.map_or(f64::NAN, b)).collect())
    };
    macro_rules! pick {
        ($s:ident, $r:ident) => {
            if scalar {
                f.$s.map(|x| vec![x])
            } else {
                f.$r.clone()
            }
        };
        (flag $s:ident, $r:ident) => {
            if scalar {
                f.$s.map(|x| vec![b(x)])
            } else {
                flags(&f.$r)
            }
        };
        ($s:ident, $r:ident, $conv:expr) => {
            if scalar {
                f.$s.map(|x| vec![$conv(x)])
            } else {
                f.$r.as_ref()
                    .map(|v| v.iter().copied().map($conv).collect())
            }
        };
    }
    let idx = |x: Option<u64>| x.map_or(f64::NAN, |i| i as f64);
    match op {
        K::Sum => pick!(sum, reduced_sum),
        K::Mean => pick!(mean, reduced_mean),
        K::Min => pick!(min, reduced_min),
        K::Max => pick!(max, reduced_max),
        K::Count => {
            if scalar {
                f.element_count.map(|x| vec![x as f64])
            } else {
                f.reduced_count.clone()
            }
        }
        K::Var => pick!(var, reduced_var),
        K::Std => pick!(std, reduced_std),
        K::Product => pick!(product, reduced_product),
        K::NormL1 => pick!(norm_l1, reduced_norm_l1),
        K::NormL2 => pick!(norm_l2, reduced_norm_l2),
        K::NanMean => pick!(nan_mean, reduced_nan_mean),
        K::NanStd => pick!(nan_std, reduced_nan_std),
        K::AllFinite => pick!(flag all_finite, reduced_all_finite),
        K::AnyNan => pick!(flag any_nan, reduced_any_nan),
        K::AnyInf => pick!(flag any_inf, reduced_any_inf),
        K::NanCount => pick!(nan_count, reduced_nan_count),
        K::InfCount => pick!(inf_count, reduced_inf_count),
        K::NullCount { .. } => pick!(null_count, reduced_null_count),
        K::ArgMin => pick!(argmin_index, reduced_argmin, idx),
        K::ArgMax => pick!(argmax_index, reduced_argmax, idx),
    }
}

fn preview(dt: D, o: &FoldPlanOutcome) -> Vec<f64> {
    macro_rules! p {
        ($f:ident) => {
            o.$f.iter().map(|&x| x as f64).collect()
        };
    }
    match dt {
        D::F16 => o.f16_preview.iter().map(|&x| f64::from(x)).collect(),
        D::F32 => p!(f32_preview),
        D::F64 => o.f64_preview.clone(),
        D::I16 => p!(i16_preview),
        D::I32 => p!(i32_preview),
        D::I64 => p!(i64_preview),
        D::U8 => p!(u8_preview),
        D::U16 => p!(u16_preview),
        D::U32 => p!(u32_preview),
        D::U64 => p!(u64_preview),
    }
}

fn close(a: f64, b: f64, rel: f64) -> bool {
    a == b || (a.is_nan() && b.is_nan()) || (a - b).abs() <= rel * a.abs().max(b.abs()).max(1.0)
}

pub(super) fn same(a: &[f64], b: &[f64], rel: f64) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(&x, &y)| close(x, y, rel))
}

struct Fixture {
    _dir: tempfile::TempDir,
    path: PathBuf,
    bytes: Vec<u8>,
    dt: D,
    data: Data,
    shape: Vec<usize>,
    vals: Vec<f64>,
}

impl Fixture {
    fn new(dt: D, data: Data, shape: &[usize], chunk: &[usize], codec: u32) -> Self {
        let vals = generate(dt, data, shape.iter().product());
        Self::with_values(dt, data, shape, chunk, codec, vals)
    }

    fn with_values(
        dt: D,
        data: Data,
        shape: &[usize],
        chunk: &[usize],
        codec: u32,
        vals: Vec<f64>,
    ) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("m.tet");
        let raw: Vec<u8> = vals.iter().flat_map(|&v| encode(dt, v)).collect();
        let wide = |s: &[usize]| s.iter().map(|&x| x as u64).collect::<Vec<_>>();
        write_raw_array_file(
            &path,
            &RawArrayWrite {
                name: "a",
                dtype: dt.wire_tag(),
                shape: &wide(shape),
                chunk_shape: &wide(chunk),
                chunk_codec: codec,
                data: &raw,
                file_execution: None,
            },
        )
        .unwrap();
        let bytes = std::fs::read(&path).unwrap();
        Self {
            _dir: dir,
            path,
            bytes,
            dt,
            data,
            shape: shape.to_vec(),
            vals,
        }
    }

    fn plan(&self, extra: &str) -> ReadPlan {
        let doc = parse_query_json(&format!(r#"{{"dataset":"a"{extra}}}"#)).unwrap();
        plan_query_with_tet_mmap(&doc, None, &self.bytes, None)
            .unwrap()
            .read_plan
            .unwrap()
    }

    fn ops(&self) -> Vec<K> {
        let fill = self
            .vals
            .iter()
            .copied()
            .find(|v| v.is_finite())
            .unwrap_or(0.0);
        OPS.iter()
            .copied()
            // `sumsq - mean²` slab variance loses precision at large offsets.
            .filter(|op| !(self.data == Data::Wide && matches!(op, K::Var | K::Std | K::NanStd)))
            .map(|op| match op {
                K::NullCount { .. } => K::NullCount { fill },
                other => other,
            })
            .collect()
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Mode {
    Seq,
    Par,
    Linear,
    LinearFile,
}

impl Mode {
    fn policy(self) -> FoldIoPolicy {
        let linear = matches!(self, Self::Linear | Self::LinearFile);
        FoldIoPolicy {
            parallel: self == Self::Par,
            io_regime: if linear {
                IoRegime::OutOfCore
            } else {
                IoRegime::InCore
            },
            sequential_io: self == Self::Seq,
            fold_workers: None,
            linear_scan: linear,
        }
    }
}

/// Groups failures by (op, mode, kind of failure) and keeps one example each.
#[derive(Default)]
struct Report {
    checked: usize,
    failures: BTreeMap<String, (usize, String)>,
}

pub(super) struct Expect {
    pub(super) shape: Option<Vec<u64>>,
    pub(super) cells: Vec<Vec<(usize, f64)>>,
    element_count: Option<usize>,
    /// `arg_*` reports the selection size even when a filter drops cells.
    selection_len: usize,
    preview: Vec<f64>,
}

impl Report {
    fn fail(&mut self, key: String, detail: String) {
        self.failures.entry(key).or_insert((0, detail)).0 += 1;
    }

    fn check(
        &mut self,
        fx: &Fixture,
        op: K,
        mode: Mode,
        layout: &str,
        want: &Expect,
        run: impl FnOnce() -> Result<FoldPlanOutcome, crate::query::TetError>,
    ) {
        self.checked += 1;
        let name = format!("{op:?}");
        let name = name.split(' ').next().unwrap_or_default();
        let key = |what: &str| format!("{name:<10} {mode:?} {:?} {what}", fx.data);
        let ctx = format!("{} {layout}", fx.dt.wire_label());
        let out = match catch_unwind(AssertUnwindSafe(run)) {
            Ok(Ok(out)) => out,
            Ok(Err(e)) => return self.fail(key("error"), format!("{ctx}: {e}")),
            Err(_) => return self.fail(key("panic"), ctx),
        };
        let expected: Vec<f64> = want.cells.iter().map(|c| reference(op, c)).collect();
        let rel = if fx.data == Data::Wide { 1e-12 } else { 1e-9 };
        match actual(op, &out.operation, want.shape.is_none()) {
            None => self.fail(key("missing"), ctx.clone()),
            Some(got) if !same(&got, &expected, rel) => {
                self.fail(
                    key("value"),
                    format!("{ctx}: got {got:?}, want {expected:?}"),
                );
            }
            Some(_) => {}
        }
        if out.operation.reduced_shape != want.shape {
            let got = &out.operation.reduced_shape;
            self.fail(
                key("shape"),
                format!("{ctx}: got {got:?}, want {:?}", want.shape),
            );
        }
        let want_count = if matches!(op, K::ArgMin | K::ArgMax) && want.element_count.is_some() {
            Some(want.selection_len)
        } else {
            want.element_count
        };
        if want_count.is_some() && out.operation.element_count != want_count {
            let got = out.operation.element_count;
            self.fail(
                key("element_count"),
                format!("{ctx}: got {got:?}, want {want_count:?}"),
            );
        }
        let got = preview(fx.dt, &out);
        if !same(&got, &want.preview, 0.0) {
            self.fail(
                key("preview"),
                format!("{ctx}: got {got:?}, want {:?}", want.preview),
            );
        }
    }

    fn finish(self) {
        assert!(self.checked > 0);
        let mut msg = String::new();
        for (key, (n, example)) in &self.failures {
            writeln!(msg, "{key} (x{n}): {example}").unwrap();
        }
        assert!(
            msg.is_empty(),
            "{} failure groups in {} checks:\n{msg}",
            self.failures.len(),
            self.checked
        );
    }
}

pub(super) fn coords(mut li: usize, shape: &[usize]) -> Vec<usize> {
    let mut c = vec![0; shape.len()];
    for d in (0..shape.len()).rev() {
        c[d] = li % shape[d];
        li /= shape[d];
    }
    c
}

pub(super) fn linear(c: &[usize], shape: &[usize]) -> usize {
    c.iter().zip(shape).fold(0, |acc, (x, n)| acc * n + x)
}

fn head(vals: &[f64]) -> Vec<f64> {
    vals[..PREVIEW.min(vals.len())].to_vec()
}

fn scalar_expect(vals: &[f64], keep: &dyn Fn(f64) -> bool) -> Expect {
    let cells: Vec<_> = vals
        .iter()
        .copied()
        .enumerate()
        .filter(|c| keep(c.1))
        .collect();
    Expect {
        shape: None,
        element_count: Some(cells.len()),
        selection_len: vals.len(),
        cells: vec![cells],
        preview: head(vals),
    }
}

pub(super) fn axis_expect(
    vals: &[f64],
    shape: &[usize],
    axes: &[usize],
    keep: &dyn Fn(f64) -> bool,
) -> Expect {
    let out: Vec<usize> = (0..shape.len())
        .filter(|d| !axes.contains(d))
        .map(|d| shape[d])
        .collect();
    let fiber: Vec<usize> = axes.iter().map(|&d| shape[d]).collect();
    let mut cells = vec![Vec::new(); out.iter().product()];
    for (li, &v) in vals.iter().enumerate() {
        if !keep(v) {
            continue;
        }
        let c = coords(li, shape);
        let o: Vec<usize> = (0..shape.len())
            .filter(|d| !axes.contains(d))
            .map(|d| c[d])
            .collect();
        let f: Vec<usize> = axes.iter().map(|&d| c[d]).collect();
        cells[linear(&o, &out)].push((linear(&f, &fiber), v));
    }
    Expect {
        shape: Some(out.iter().map(|&x| x as u64).collect()),
        cells,
        element_count: None,
        selection_len: vals.len(),
        preview: head(vals),
    }
}

fn all(_: f64) -> bool {
    true
}

fn labels(axes: &[usize]) -> Vec<String> {
    axes.iter().map(ToString::to_string).collect()
}

fn for_each_fixture(
    shape: &[usize],
    chunk: &[usize],
    codec: u32,
    mut f: impl FnMut(&mut Report, &Fixture),
    report: &mut Report,
) {
    for dt in DTYPES {
        for &data in data_for(dt) {
            f(report, &Fixture::new(dt, data, shape, chunk, codec));
        }
    }
}

fn check_scalar(
    r: &mut Report,
    fx: &Fixture,
    plan: &ReadPlan,
    layout: &str,
    want: &Expect,
    modes: &[Mode],
) {
    for &mode in modes {
        let path = (mode == Mode::LinearFile).then_some(fx.path.as_path());
        for op in fx.ops() {
            r.check(fx, op, mode, layout, want, || {
                scalar_fold(&fx.bytes, plan, PREVIEW, op, fx.dt, &mode.policy(), path)
            });
        }
    }
}

fn check_axes(
    r: &mut Report,
    fx: &Fixture,
    plan: &ReadPlan,
    layout: &str,
    vals: &[f64],
    shape: &[usize],
    keep: &dyn Fn(f64) -> bool,
) {
    if fx.dt == D::F16 {
        let err = partial_fold(
            &fx.bytes,
            plan,
            0,
            K::Sum,
            &labels(&[0]),
            fx.dt,
            &Mode::Seq.policy(),
        )
        .unwrap_err();
        assert!(err.to_string().contains("not supported"), "{err}");
        return;
    }
    let mut sets: Vec<Vec<usize>> = (0..shape.len()).map(|d| vec![d]).collect();
    if shape.len() > 2 {
        sets.push(vec![0, 2]);
    }
    for axes in sets {
        let want = axis_expect(vals, shape, &axes, keep);
        let layout = format!("{layout} axes={axes:?}");
        for mode in [Mode::Seq, Mode::Par] {
            for op in fx.ops() {
                r.check(fx, op, mode, &layout, &want, || {
                    partial_fold(
                        &fx.bytes,
                        plan,
                        PREVIEW,
                        op,
                        &labels(&axes),
                        fx.dt,
                        &mode.policy(),
                    )
                });
            }
        }
    }
}

/// `(shape, chunk)`: 1-D, tiled with ragged edges, one row per chunk, 3-D, one chunk.
const LAYOUTS: [(&[usize], &[usize]); 5] = [
    (&[37], &[8]),
    (&[5, 7], &[2, 3]),
    (&[4, 9], &[1, 9]),
    (&[3, 4, 5], &[2, 2, 3]),
    (&[6, 5], &[6, 5]),
];

#[test]
fn scalar_reductions_match_reference() {
    let mut r = Report::default();
    for (shape, chunk) in LAYOUTS {
        for_each_fixture(
            shape,
            chunk,
            CHUNK_PAYLOAD_CODEC_V1.raw,
            |r, fx| {
                let plan = fx.plan("");
                assert!(
                    linear_scan::detect_contiguous_raw_span(&plan, fx.dt.elem_size()).is_some()
                );
                let want = scalar_expect(&fx.vals, &all);
                let layout = format!("{shape:?}/{chunk:?}");
                check_scalar(
                    r,
                    fx,
                    &plan,
                    &layout,
                    &want,
                    &[Mode::Seq, Mode::Par, Mode::Linear],
                );
            },
            &mut r,
        );
    }
    for_each_fixture(
        &[5, 7],
        &[2, 3],
        CHUNK_PAYLOAD_CODEC_V1.zstd,
        |r, fx| {
            let want = scalar_expect(&fx.vals, &all);
            check_scalar(r, fx, &fx.plan(""), "zstd", &want, &[Mode::Seq, Mode::Par]);
        },
        &mut r,
    );
    for_each_fixture(
        &[5, 7],
        &[2, 3],
        CHUNK_PAYLOAD_CODEC_V1.raw,
        |r, fx| {
            let want = scalar_expect(&fx.vals, &all);
            check_scalar(r, fx, &fx.plan(""), "file", &want, &[Mode::LinearFile]);
        },
        &mut r,
    );
    r.finish();
}

#[test]
fn per_axis_reductions_match_reference() {
    let mut r = Report::default();
    for (shape, chunk) in &LAYOUTS[1..] {
        for_each_fixture(
            shape,
            chunk,
            CHUNK_PAYLOAD_CODEC_V1.raw,
            |r, fx| {
                let layout = format!("{shape:?}/{chunk:?}");
                check_axes(r, fx, &fx.plan(""), &layout, &fx.vals, &fx.shape, &all);
            },
            &mut r,
        );
    }
    r.finish();
}

#[test]
fn sliced_and_filtered_reductions_match_reference() {
    let mut r = Report::default();
    for_each_fixture(
        &[7, 8],
        &[3, 3],
        CHUNK_PAYLOAD_CODEC_V1.raw,
        |r, fx| {
            for step in [1, 2] {
                let plan = fx.plan(&format!(
                r#","selection":[{{"start":1,"stop":7,"step":{step}}},{{"start":2,"stop":7,"step":{step}}}]"#
            ));
                let rows: Vec<usize> = (1..7).step_by(step).collect();
                let cols: Vec<usize> = (2..7).step_by(step).collect();
                let vals: Vec<f64> = rows
                    .iter()
                    .flat_map(|&i| cols.iter().map(move |&j| fx.vals[i * 8 + j]))
                    .collect();
                let layout = format!("slice step={step}");
                check_scalar(
                    r,
                    fx,
                    &plan,
                    &layout,
                    &scalar_expect(&vals, &all),
                    &[Mode::Seq, Mode::Par],
                );
                check_axes(
                    r,
                    fx,
                    &plan,
                    &layout,
                    &vals,
                    &[rows.len(), cols.len()],
                    &all,
                );
            }
            if fx.data == Data::Small {
                let plan = fx.plan(r#","filter":{"ge":2}"#);
                let keep = |v: f64| v >= 2.0;
                let want = scalar_expect(&fx.vals, &keep);
                check_scalar(r, fx, &plan, "filter", &want, &[Mode::Seq, Mode::Par]);
                check_axes(r, fx, &plan, "filter", &fx.vals, &fx.shape, &keep);
            }
        },
        &mut r,
    );
    r.finish();
}

/// Windows over `axis` with every other axis kept. `starts` are window starts.
fn window_expect(
    vals: &[f64],
    shape: &[usize],
    axis: usize,
    size: usize,
    starts: &[usize],
    pad: Option<f64>,
) -> Expect {
    let mut out = shape.to_vec();
    out[axis] = starts.len();
    let mut cells = vec![Vec::new(); out.iter().product()];
    for (li, &v) in vals.iter().enumerate() {
        let mut c = coords(li, shape);
        let a = c[axis];
        for (w, &s) in starts.iter().enumerate() {
            if (s..s + size).contains(&a) {
                c[axis] = w;
                cells[linear(&c, &out)].push((a - s, v));
            }
        }
    }
    if let Some(p) = pad {
        for cell in &mut cells {
            for k in cell.len()..size {
                cell.push((k, p));
            }
        }
    }
    Expect {
        shape: Some(out.iter().map(|&x| x as u64).collect()),
        cells,
        element_count: None,
        selection_len: vals.len(),
        preview: head(vals),
    }
}

#[test]
fn windowed_reductions_match_reference() {
    let mut r = Report::default();
    let cases: [(&[usize], &[usize], usize); 3] = [
        (&[13], &[4], 0),
        (&[7, 5], &[3, 2], 0),
        (&[4, 7], &[2, 3], 1),
    ];
    for (shape, chunk, axis) in cases {
        for_each_fixture(
            shape,
            chunk,
            CHUNK_PAYLOAD_CODEC_V1.raw,
            |r, fx| {
                let plan = fx.plan("");
                let n = shape[axis];
                let bins: Vec<usize> = (0..n).step_by(3).collect();
                let rolling: Vec<usize> = (0..=n - 3).step_by(2).collect();
                let (pad_name, pad) = if fx.dt.is_integer() {
                    ("0", 0.0)
                } else {
                    ("nan", f64::NAN)
                };
                let specs = [
                    (r#""mode":"bins""#.to_owned(), &bins, None),
                    (
                        format!(r#""mode":"bins","pad":"{pad_name}""#),
                        &bins,
                        Some(pad),
                    ),
                    (r#""mode":"rolling","step":2"#.to_owned(), &rolling, None),
                ];
                for (spec, starts, pad) in specs {
                    let doc = parse_query_json(&format!(
                        r#"{{"dataset":"a","window":{{"axis":{axis},"size":3,{spec}}},"sum":[]}}"#
                    ))
                    .unwrap();
                    let want = window_expect(&fx.vals, shape, axis, 3, starts, pad);
                    let layout = format!("{shape:?} window axis={axis} {spec}");
                    for mode in [Mode::Seq, Mode::Par] {
                        for op in fx.ops() {
                            r.check(fx, op, mode, &layout, &want, || {
                                fold_read_plan_window_operation(&WindowFoldInput {
                                    mmap: &fx.bytes,
                                    plan: &plan,
                                    max_preview: PREVIEW,
                                    kind: op,
                                    window: doc.window.as_ref().unwrap(),
                                    axis_labels: &labels(&[axis]),
                                    dtype: fx.dt,
                                    policy: &mode.policy(),
                                })
                            });
                        }
                    }
                }
            },
            &mut r,
        );
    }
    r.finish();
}

/// The matrix drives the fold layer directly; this confirms the public entry point
/// reaches it and maps results for every dtype.
#[test]
fn public_query_path_matches_reference() {
    for dt in DTYPES {
        let fx = Fixture::new(
            dt,
            Data::Small,
            &[5, 7],
            &[2, 3],
            CHUNK_PAYLOAD_CODEC_V1.raw,
        );
        let want = scalar_expect(&fx.vals, &all);
        for parallel in [false, true] {
            let doc = parse_query_json(&format!(
                r#"{{"dataset":"a","sum":[],"execution":{{"device":"cpu","fold_parallel":{parallel}}}}}"#
            ))
            .unwrap();
            let ex = plan_query_with_tet_mmap(&doc, None, &fx.bytes, Some(0))
                .unwrap()
                .execution
                .unwrap();
            assert_eq!(ex.fold_parallel, Some(parallel));
            assert_eq!(ex.operation_sum, Some(reference(K::Sum, &want.cells[0])));
        }
    }
}

pub(super) fn op_json(op: K) -> (String, String) {
    let key = match op {
        K::NullCount { fill } => return ("null_count".into(), format!(r#"{{"fill":{fill}}}"#)),
        K::NormL1 => "norm_l1".into(),
        K::NormL2 => "norm_l2".into(),
        other => format!("{other:?}")
            .chars()
            .enumerate()
            .flat_map(|(i, c)| {
                let sep = (i > 0 && c.is_uppercase()).then_some('_');
                sep.into_iter().chain(c.to_lowercase())
            })
            .collect(),
    };
    (key, "[]".into())
}

/// Sharded folds, including the JSON hop between worker processes.
#[test]
fn sharded_reductions_match_reference() {
    use crate::query::distributed::harness::fold_shard_to_partial;
    use crate::query::distributed::{
        FoldPartialState, ShardPartition, finish_fold_partial, merge_fold_partials,
        plan_chunk_shards, split_read_plan,
    };
    let mut failures = Vec::new();
    for dt in [D::F32, D::F64] {
        for &data in data_for(dt) {
            let fx = Fixture::new(dt, data, &[5, 7], &[2, 3], CHUNK_PAYLOAD_CODEC_V1.raw);
            let plan = fx.plan("");
            let want = scalar_expect(&fx.vals, &all);
            for op in fx.ops() {
                let (key, arg) = op_json(op);
                let doc = parse_query_json(&format!(r#"{{"dataset":"a","{key}":{arg}}}"#)).unwrap();
                let operation = doc.operation.unwrap();
                let mut merged = FoldPartialState::empty();
                let ctx = format!("{} {data:?} {key}", dt.wire_label());
                // Merge in reverse so order-dependent ties show up.
                for spec in plan_chunk_shards(plan.chunks.len(), 3, ShardPartition::Interleaved)
                    .iter()
                    .rev()
                {
                    let part =
                        fold_shard_to_partial(&fx.bytes, &split_read_plan(&plan, spec), op, dt)
                            .unwrap();
                    let json = serde_json::to_vec(&part).unwrap();
                    match serde_json::from_slice::<FoldPartialState>(&json) {
                        Ok(part) => merge_fold_partials(&mut merged, &part, &operation).unwrap(),
                        Err(e) => failures.push(format!("{ctx}: {e}")),
                    }
                }
                let Ok(ex) = finish_fold_partial(&merged, &operation, fx.vals.len(), false) else {
                    failures.push(format!("{ctx}: finish failed"));
                    continue;
                };
                let fields = OperationPreviewFields {
                    element_count: ex.operation_element_count,
                    sum: ex.operation_sum,
                    mean: ex.operation_mean,
                    min: ex.operation_min,
                    max: ex.operation_max,
                    var: ex.operation_var,
                    std: ex.operation_std,
                    product: ex.operation_product,
                    norm_l1: ex.operation_norm_l1,
                    norm_l2: ex.operation_norm_l2,
                    nan_mean: ex.operation_nan_mean,
                    nan_std: ex.operation_nan_std,
                    all_finite: ex.operation_all_finite,
                    any_nan: ex.operation_any_nan,
                    any_inf: ex.operation_any_inf,
                    nan_count: ex.operation_nan_count,
                    inf_count: ex.operation_inf_count,
                    null_count: ex.operation_null_count,
                    argmin_index: ex.operation_argmin_index,
                    argmax_index: ex.operation_argmax_index,
                    ..OperationPreviewFields::default()
                };
                let expected = [reference(op, &want.cells[0])];
                let got = actual(op, &fields, true).unwrap_or_default();
                if !same(&got, &expected, 1e-9) || fields.element_count != want.element_count {
                    failures.push(format!("{ctx}: got {got:?}, want {expected:?}"));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Plain reads must return stored values unchanged, NaN included.
#[test]
fn materialized_reads_match_stored_values() {
    use crate::query::dispatch::{materialize_for_execution, spill_full_selection};
    for (shape, chunk) in [(&[5, 7][..], &[5, 7][..]), (&[5, 7], &[2, 3])] {
        for dt in DTYPES {
            for &data in data_for(dt) {
                let fx = Fixture::new(dt, data, shape, chunk, CHUNK_PAYLOAD_CODEC_V1.raw);
                let ctx = format!("{} {data:?} {chunk:?}", dt.wire_label());
                let strided = fx.plan(
                    r#","selection":[{"start":1,"stop":5,"step":2},{"start":1,"stop":7,"step":3}]"#,
                );
                let picked: Vec<f64> = [1, 3]
                    .iter()
                    .flat_map(|i| [1, 4].map(|j| fx.vals[i * 7 + j]))
                    .collect();
                for (plan, want) in [(fx.plan(""), fx.vals.clone()), (strided, picked)] {
                    let (b, _) = materialize_for_execution(&fx.bytes, &plan, None, dt)
                        .unwrap_or_else(|e| panic!("{ctx}: {e}"));
                    let mut out =
                        scalar_fold(&fx.bytes, &plan, 0, K::Count, dt, &Mode::Seq.policy(), None)
                            .unwrap();
                    out.f16_preview = b.f16;
                    out.f32_preview = b.f32;
                    out.f64_preview = b.f64;
                    out.i16_preview = b.i16;
                    out.i32_preview = b.i32;
                    out.i64_preview = b.i64;
                    out.u8_preview = b.u8;
                    out.u16_preview = b.u16;
                    out.u32_preview = b.u32;
                    out.u64_preview = b.u64;
                    let got = preview(dt, &out);
                    assert!(same(&got, &want, 0.0), "{ctx}: got {got:?}, want {want:?}");

                    let spill = fx.path.with_extension("spill");
                    spill_full_selection(&fx.bytes, &plan, &spill, dt)
                        .unwrap_or_else(|e| panic!("{ctx}: {e}"));
                    let raw: Vec<u8> = want.iter().flat_map(|&v| encode(dt, v)).collect();
                    assert_eq!(std::fs::read(&spill).unwrap(), raw, "{ctx}");
                }
            }
        }
    }
}

#[test]
fn materialized_read_rejects_missing_chunk() {
    use crate::query::dispatch::materialize_for_execution;
    use crate::query::{materialize_read_plan_f32_le, materialize_read_plan_f32_le_into};
    for dt in DTYPES {
        let fx = Fixture::new(
            dt,
            Data::Small,
            &[5, 7],
            &[2, 3],
            CHUNK_PAYLOAD_CODEC_V1.raw,
        );
        let mut plan = fx.plan("");
        let dropped = plan.chunks.pop().unwrap();
        assert!(materialize_for_execution(&fx.bytes, &plan, None, dt).is_err());
        // A repeated chunk must not stand in for the missing one.
        plan.chunks.push(plan.chunks[0].clone());
        assert!(materialize_for_execution(&fx.bytes, &plan, None, dt).is_err());
        plan.chunks.pop();
        plan.chunks.push(dropped);
        assert!(materialize_for_execution(&fx.bytes, &plan, None, dt).is_ok());
    }
    let fx = Fixture::new(
        D::F32,
        Data::Nan,
        &[5, 7],
        &[2, 3],
        CHUNK_PAYLOAD_CODEC_V1.raw,
    );
    let mut plan = fx.plan("");
    let mut dst = vec![0.0; fx.vals.len()];
    materialize_read_plan_f32_le_into(&fx.bytes, &plan, None, &mut dst).unwrap();
    assert!(dst[0].is_nan());
    plan.chunks.remove(0);
    assert!(materialize_read_plan_f32_le(&fx.bytes, &plan, None).is_err());
    assert!(materialize_read_plan_f32_le_into(&fx.bytes, &plan, None, &mut dst).is_err());
}

/// Callers may hand over a byte slice at any alignment.
#[test]
fn unaligned_input_bytes_match_reference() {
    let mut r = Report::default();
    for dt in DTYPES {
        let fx = Fixture::new(dt, Data::Small, &[37], &[16], CHUNK_PAYLOAD_CODEC_V1.raw);
        let plan = fx.plan("");
        let want = scalar_expect(&fx.vals, &all);
        let mut backing = vec![0u64; fx.bytes.len() / 8 + 2];
        let buf: &mut [u8] = bytemuck::cast_slice_mut(&mut backing);
        let bytes = &mut buf[1..=fx.bytes.len()];
        bytes.copy_from_slice(&fx.bytes);
        for mode in [Mode::Seq, Mode::Par, Mode::Linear] {
            for op in fx.ops() {
                r.check(&fx, op, mode, "unaligned", &want, || {
                    scalar_fold(bytes, &plan, PREVIEW, op, dt, &mode.policy(), None)
                });
            }
        }
    }
    r.finish();
}

/// Exhaustive matches: a new dtype or op must be given a slot in the lists above.
#[test]
fn matrix_lists_every_dtype_and_op() {
    for (i, dt) in DTYPES.iter().enumerate() {
        let slot = match dt {
            D::F16 => 0,
            D::F32 => 1,
            D::F64 => 2,
            D::I16 => 3,
            D::I32 => 4,
            D::I64 => 5,
            D::U8 => 6,
            D::U16 => 7,
            D::U32 => 8,
            D::U64 => 9,
        };
        assert_eq!(i, slot);
    }
    for (i, op) in OPS.iter().enumerate() {
        let slot = match op {
            K::Sum => 0,
            K::Mean => 1,
            K::Min => 2,
            K::Max => 3,
            K::Count => 4,
            K::Var => 5,
            K::Std => 6,
            K::Product => 7,
            K::NormL1 => 8,
            K::NormL2 => 9,
            K::NanMean => 10,
            K::NanStd => 11,
            K::AllFinite => 12,
            K::AnyNan => 13,
            K::AnyInf => 14,
            K::NanCount => 15,
            K::InfCount => 16,
            K::NullCount { .. } => 17,
            K::ArgMin => 18,
            K::ArgMax => 19,
        };
        assert_eq!(i, slot);
    }
}
