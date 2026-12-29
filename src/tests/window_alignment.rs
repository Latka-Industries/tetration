//! Every window mode × align × pad combination against a brute-force reference (THI-905).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::float_cmp
)]

use crate::catalog::{TetDatasetWrite, TetWriterSession};
use crate::query::fold::fold_policy::{FoldIoPolicy, IoRegime};
use crate::query::fold::reduction::ReductionKind as K;
use crate::query::fold::window::{WindowFoldInput, fold_read_plan_window_operation};
use crate::query::types::{WindowAlign, WindowMode, WindowPad, WindowSpec};
use crate::query::{ReadPlan, parse_query_json, plan_query_with_tet_mmap};
use crate::utils::dtype::ElementDtype as D;

const FILL: f64 = 3.0;

struct Fixture {
    _dir: tempfile::TempDir,
    bytes: Vec<u8>,
    dt: D,
    shape: Vec<usize>,
    vals: Vec<f64>,
}

impl Fixture {
    fn new(dt: D, shape: &[usize], chunk: &[usize], vals: &[f64]) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("w.tet");
        let raw = vals
            .iter()
            .flat_map(|&v| match dt {
                D::I32 => (v as i32).to_le_bytes(),
                _ => (v as f32).to_le_bytes(),
            })
            .collect();
        let wide = |s: &[usize]| s.iter().map(|&x| x as u64).collect::<Vec<_>>();
        let w = TetDatasetWrite::row_major("a", dt.wire_tag(), &wide(shape), &wide(chunk), raw)
            .unwrap()
            .with_attr("_FillValue", "3");
        let mut session = TetWriterSession::create(&path);
        session.push_dataset(w).unwrap();
        session.commit().unwrap();
        Self {
            bytes: std::fs::read(&path).unwrap(),
            _dir: dir,
            dt,
            shape: shape.to_vec(),
            vals: vals.to_vec(),
        }
    }

    fn plan(&self) -> ReadPlan {
        let doc = parse_query_json(r#"{"dataset":"a","sum":[]}"#).unwrap();
        plan_query_with_tet_mmap(&doc, None, &self.bytes, Some(0))
            .unwrap()
            .read_plan
            .unwrap()
    }

    fn query(&self, body: &str, parallel: bool) -> Vec<f64> {
        let doc = parse_query_json(&format!(
            r#"{{"dataset":"a",{body},"execution":{{"device":"cpu","fold_parallel":{parallel}}}}}"#
        ))
        .unwrap();
        let ex = plan_query_with_tet_mmap(&doc, None, &self.bytes, Some(0))
            .unwrap()
            .execution
            .unwrap();
        assert_eq!(ex.fold_parallel, Some(parallel));
        let idx = |v: Vec<Option<u64>>| {
            v.into_iter()
                .map(|i| i.map_or(f64::NAN, |i| i as f64))
                .collect()
        };
        ex.operation_reduced_mean
            .or(ex.operation_reduced_argmin.map(idx))
            .or(ex.operation_reduced_argmax.map(idx))
            .unwrap()
    }

    fn fold(
        &self,
        plan: &ReadPlan,
        spec: &WindowSpec,
        reduce: &[usize],
        op: K,
        parallel: bool,
    ) -> Result<Vec<f64>, String> {
        let labels: Vec<String> = reduce.iter().map(ToString::to_string).collect();
        let policy = FoldIoPolicy {
            parallel,
            io_regime: IoRegime::InCore,
            sequential_io: !parallel,
            fold_workers: None,
            linear_scan: false,
        };
        let f = fold_read_plan_window_operation(&WindowFoldInput {
            mmap: &self.bytes,
            plan,
            max_preview: 0,
            kind: op,
            window: spec,
            axis_labels: &labels,
            dtype: self.dt,
            policy: &policy,
        })
        .map_err(|e| e.to_string())?
        .operation;
        let idx = |v: Vec<Option<u64>>| {
            v.into_iter()
                .map(|i| i.map_or(f64::NAN, |i| i as f64))
                .collect()
        };
        let flags = |v: Vec<Option<bool>>| {
            v.into_iter()
                .map(|b| b.map_or(f64::NAN, |b| f64::from(u8::from(b))))
                .collect()
        };
        Ok(match op {
            K::AllFinite => f.reduced_all_finite.map(flags),
            K::AnyNan => f.reduced_any_nan.map(flags),
            K::AnyInf => f.reduced_any_inf.map(flags),
            K::Sum => f.reduced_sum,
            K::Mean => f.reduced_mean,
            K::Count => f.reduced_count,
            K::Min => f.reduced_min,
            K::Max => f.reduced_max,
            K::ArgMin => f.reduced_argmin.map(idx),
            K::ArgMax => f.reduced_argmax.map(idx),
            _ => unreachable!(),
        }
        .unwrap())
    }
}

fn pad_value(pad: WindowPad) -> Option<f64> {
    match pad {
        WindowPad::None => None,
        WindowPad::Zero => Some(0.0),
        WindowPad::Nan => Some(f64::NAN),
        WindowPad::Fill => Some(FILL),
    }
}

/// Each window as a list of slots: `Some(axis coord)` or `None` for a pad slot.
fn reference_windows(spec: &WindowSpec, n: usize) -> Vec<Vec<Option<usize>>> {
    let size = spec.size as isize;
    let n = n as isize;
    let padded = spec.pad != WindowPad::None;
    let left = WindowAlign::Start;
    let right = WindowAlign::End;
    let mut starts = Vec::new();
    match spec.mode {
        WindowMode::Bins if spec.align == left => {
            starts.extend((0..n).step_by(size as usize));
        }
        WindowMode::Bins => {
            // Walk back from the end of the axis.
            let mut end = n;
            while end > 0 {
                starts.insert(0, end - size);
                end -= size;
            }
        }
        WindowMode::Rolling => {
            let step = spec.effective_step() as usize;
            let range = match (padded, spec.align == right) {
                (false, _) => 0..=n - size,
                (true, false) => 1 - size..=n - size,
                (true, true) => 0..=n - 1,
            };
            starts.extend(range.step_by(step));
        }
    }
    starts
        .into_iter()
        .map(|s| {
            (s..s + size)
                .filter_map(|c| {
                    if (0..n).contains(&c) {
                        Some(Some(c as usize))
                    } else if padded {
                        Some(None)
                    } else {
                        None
                    }
                })
                .collect()
        })
        .collect()
}

fn reference_op(op: K, cells: &[(usize, f64)]) -> f64 {
    let v: Vec<f64> = cells.iter().map(|c| c.1).collect();
    let kept = || v.iter().copied().filter(|x| !x.is_nan());
    let arg = |sign: f64| {
        let mut best: Option<(usize, f64)> = None;
        for &(i, x) in cells {
            if x.is_nan() {
                continue;
            }
            if best.is_none_or(|(bi, bx)| sign * x > sign * bx || (x == bx && i < bi)) {
                best = Some((i, x));
            }
        }
        best.map_or(0.0, |(i, _)| i as f64)
    };
    match op {
        K::Sum => v.iter().sum(),
        K::Mean => v.iter().sum::<f64>() / v.len() as f64,
        K::Count => v.len() as f64,
        K::Min => kept().reduce(f64::min).unwrap(),
        K::Max => kept().reduce(f64::max).unwrap(),
        K::ArgMin => arg(-1.0),
        K::ArgMax => arg(1.0),
        K::AllFinite => f64::from(u8::from(v.iter().all(|x| x.is_finite()))),
        K::AnyNan => f64::from(u8::from(v.iter().any(|x| x.is_nan()))),
        K::AnyInf => f64::from(u8::from(v.iter().any(|x| x.is_infinite()))),
        _ => unreachable!(),
    }
}

fn reference(fx: &Fixture, spec: &WindowSpec, reduce: &[usize], op: K) -> Vec<f64> {
    let axis: usize = spec.axis.parse().unwrap();
    let windows = reference_windows(spec, fx.shape[axis]);
    let pad = pad_value(spec.pad).unwrap_or(f64::NAN);
    // Fibers along `axis`, grouped by the kept coordinates in row-major order.
    let outer: usize = fx.shape[..axis].iter().product();
    let inner: usize = fx.shape[axis + 1..].iter().product();
    let n = fx.shape[axis];
    let at = |o: usize, c: usize, i: usize| fx.vals[(o * n + c) * inner + i];
    let mut out = Vec::new();
    let fold_all = reduce.len() > 1;
    let groups: Vec<Vec<(usize, usize)>> = if fold_all {
        vec![
            (0..outer)
                .flat_map(|o| (0..inner).map(move |i| (o, i)))
                .collect(),
        ]
    } else {
        (0..outer)
            .flat_map(|o| (0..inner).map(move |i| vec![(o, i)]))
            .collect()
    };
    let mut emit = |g: &[(usize, usize)], w: &[Option<usize>]| {
        let real = w.iter().flatten().count() * g.len();
        if (real as u64) < spec.min_count {
            out.push(f64::NAN);
            return;
        }
        let mut cells = Vec::new();
        for (slot, c) in w.iter().enumerate() {
            for &(o, i) in g {
                cells.push((slot, c.map_or(pad, |c| at(o, c, i))));
            }
        }
        out.push(reference_op(op, &cells));
    };
    if fold_all {
        for w in &windows {
            emit(&groups[0], w);
        }
    } else {
        for o in 0..outer {
            for w in &windows {
                for i in 0..inner {
                    emit(&groups[o * inner + i], w);
                }
            }
        }
    }
    out
}

fn same(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| x == y || (x.is_nan() && y.is_nan()) || (x - y).abs() < 1e-9)
}

fn specs(axis: usize) -> Vec<WindowSpec> {
    let mut out = Vec::new();
    for mode in [WindowMode::Bins, WindowMode::Rolling] {
        for align in [WindowAlign::Start, WindowAlign::End] {
            for pad in [
                WindowPad::None,
                WindowPad::Zero,
                WindowPad::Nan,
                WindowPad::Fill,
            ] {
                let steps: &[Option<u64>] = if mode == WindowMode::Bins {
                    &[None]
                } else {
                    &[None, Some(2)]
                };
                for &step in steps {
                    for (size, min_count) in [(1, 1), (3, 1), (4, 1), (4, 3), (6, 1)] {
                        out.push(WindowSpec {
                            axis: axis.to_string(),
                            size,
                            mode,
                            pad,
                            step,
                            align,
                            min_count,
                        });
                    }
                }
            }
        }
    }
    out
}

#[test]
fn reported_window_cases() {
    let grid = Fixture::new(D::F32, &[2, 3], &[1, 2], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let line = Fixture::new(D::F32, &[5], &[2], &[5.0, 4.0, 3.0, 2.0, 1.0]);
    for par in [false, true] {
        assert_eq!(
            grid.query(
                r#""window":{"axis":1,"size":2,"mode":"bins","align":"end","pad":"0"},"mean":[]"#,
                par
            ),
            [0.5, 2.5, 2.0, 5.5]
        );
        assert_eq!(
            grid.query(
                r#""window":{"axis":0,"size":1,"mode":"bins","align":"end"},"arg_max":[]"#,
                par
            ),
            [0.0; 6]
        );
        assert_eq!(
            line.query(
                r#""window":{"axis":0,"size":3,"mode":"rolling","pad":"0","align":"start"},"arg_min":[]"#,
                par
            ),
            [0.0, 0.0, 2.0, 2.0, 2.0]
        );
    }
}

#[test]
fn every_window_combination_matches_brute_force() {
    // Values straddle both 0 and the fill, with ties.
    let vals: Vec<f64> = (0..24)
        .map(|i| f64::from((i * 5 + i / 4) % 9 - 2))
        .collect();
    let cases: [(D, &[usize], &[usize], usize, &[usize]); 5] = [
        (D::F32, &[12], &[5], 0, &[0]),
        (D::F32, &[11], &[4], 0, &[0]),
        (D::F32, &[11, 2], &[4, 1], 0, &[0]),
        (D::I32, &[2, 12], &[1, 5], 1, &[1]),
        (D::F32, &[2, 10], &[2, 3], 1, &[0, 1]),
    ];
    let ops = [
        K::Sum,
        K::Mean,
        K::Count,
        K::Min,
        K::Max,
        K::ArgMin,
        K::ArgMax,
        K::AllFinite,
        K::AnyNan,
        K::AnyInf,
    ];
    let mut failures = Vec::new();
    for (dt, shape, chunk, axis, reduce) in cases {
        let n: usize = shape.iter().product();
        let fx = Fixture::new(dt, shape, chunk, &vals[..n]);
        let plan = fx.plan();
        for spec in specs(axis) {
            let rejected = (spec.mode == WindowMode::Rolling
                && spec.align == WindowAlign::End
                && spec.pad == WindowPad::None)
                || (dt.is_integer() && spec.pad == WindowPad::Nan);
            for par in [false, true] {
                if rejected {
                    assert!(fx.fold(&plan, &spec, reduce, K::Sum, par).is_err());
                    continue;
                }
                for op in ops {
                    let got = fx.fold(&plan, &spec, reduce, op, par).unwrap();
                    let want = reference(&fx, &spec, reduce, op);
                    if !same(&got, &want) {
                        failures.push(format!(
                            "{shape:?} {spec:?} {op:?} par={par}: got {got:?} want {want:?}"
                        ));
                    }
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} failures, first: {:#?}",
        failures.len(),
        &failures[..failures.len().min(5)]
    );
}
