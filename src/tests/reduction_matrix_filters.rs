//! Filters against real packages, where zone maps and indexes skip chunks.

use super::*;
use crate::catalog::{CoordAxisV1, TetDatasetWrite, TetPackage, TetShardWriter, publish_parts};
use crate::query::QueryResponse;

struct Pkg {
    _dir: tempfile::TempDir,
    path: PathBuf,
    bytes: Vec<u8>,
}

impl Pkg {
    fn new(dt: D, shape: &[u64], chunk: &[u64], vals: &[f64], fill: Option<&str>) -> Self {
        let data = vals.iter().flat_map(|&v| encode(dt, v)).collect();
        let mut w = TetDatasetWrite::row_major("a", dt.wire_tag(), shape, chunk, data).unwrap();
        if let Some(fill) = fill {
            w.attrs.insert("_FillValue".into(), fill.into());
        }
        Self::publish(w)
    }

    fn publish(w: TetDatasetWrite) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let pkg = TetPackage::create(dir.path().join("p.tet.d")).unwrap();
        let mut shard = TetShardWriter::create(&pkg, "s", "only").unwrap();
        shard.push_dataset(w).unwrap();
        shard.seal().unwrap();
        publish_parts(&pkg, 1, &["only".to_owned()]).unwrap();
        let path = pkg.packed_tet_path(1);
        let bytes = std::fs::read(&path).unwrap();
        Self {
            _dir: dir,
            path,
            bytes,
        }
    }

    fn run(&self, extra: &str, preview: usize) -> QueryResponse {
        let doc = parse_query_json(&format!(r#"{{"dataset":"a"{extra}}}"#)).unwrap();
        plan_query_with_tet_mmap(&doc, self.path.to_str(), &self.bytes, Some(preview))
            .unwrap_or_else(|e| panic!("{extra}: {e}"))
    }

    fn count(&self, filter: &str) -> usize {
        let r = self.run(&format!(r#","filter":{{{filter}}},"count":[]"#), 0);
        r.execution.unwrap().operation_element_count.unwrap()
    }
}

#[test]
fn filters_survive_skipped_chunks_on_every_path() {
    // The first row's chunks are skipped by `ge: 10`.
    let vals: Vec<f64> = (0..16).map(|i| f64::from(i) * 2.0).collect();
    for dt in DTYPES {
        let p = Pkg::new(dt, &[4, 4], &[1, 2], &vals, None);
        for parallel in [false, true] {
            let exec = format!(r#","execution":{{"device":"cpu","fold_parallel":{parallel}}}"#);
            for filter in [r#""ge":10"#, r#""ge":1000"#] {
                for op in [
                    r#""sum":[]"#,
                    r#""arg_min":[]"#,
                    r#""window":{"axis":0,"size":2,"mode":"bins"},"sum":[]"#,
                    r#""sum":[1]"#,
                    r#""arg_max":[1]"#,
                ] {
                    if dt == D::F16 && op.ends_with("[1]") {
                        continue;
                    }
                    let r = p.run(&format!(r#","filter":{{{filter}}},{op}{exec}"#), 2);
                    assert!(r.read_plan.unwrap().zone_filter_skipped_chunks > 0);
                    let ex = r.execution.unwrap();
                    if filter == r#""ge":1000"# {
                        if op == r#""arg_min":[]"# {
                            assert_eq!(ex.operation_argmin_index, Some(None));
                        } else if op == r#""arg_max":[1]"# {
                            assert_eq!(ex.operation_reduced_argmax, Some(vec![None; 4]));
                        }
                    }
                }
            }
        }
        p.run(r#","filter":{"ge":10},"median":[]"#, 2);
        assert_eq!(p.count(r#""ge":10"#), 11);
    }
}

#[test]
fn label_filter_outside_selection_is_empty() {
    for dt in DTYPES {
        let data = [1.0, 2.0, 3.0, 4.0]
            .iter()
            .flat_map(|&v| encode(dt, v))
            .collect();
        let mut w = TetDatasetWrite::row_major("a", dt.wire_tag(), &[4], &[2], data).unwrap();
        w.dim_names = Some(vec!["t".into()]);
        let labels = ["w", "x", "y", "z"].map(String::from).to_vec();
        w.coords = Some(BTreeMap::from([("t".to_owned(), CoordAxisV1 { labels })]));
        let p = Pkg::publish(w);
        let r = p.run(
            r#","selection":[{"start":0,"stop":2}],"label_filter":{"axis":"t","eq":"z"},"count":[]"#,
            2,
        );
        assert_eq!(r.execution.unwrap().operation_element_count, Some(0));
    }
}

#[test]
fn fill_and_equality_match_stored_precision() {
    for (dt, fill, text) in [
        (D::F32, 0.1, "0.1"),
        (D::F16, 0.1, "0.1"),
        (D::F64, 0.1, "0.1"),
        (D::I32, 99.0, "99.0"),
        (D::U8, 99.0, "99.0"),
        (D::I64, 99.0, "99"),
    ] {
        let p = Pkg::new(dt, &[4], &[2], &[fill, 2.0, 3.0, fill], Some(text));
        assert_eq!(p.count(r#""is_null":true"#), 2, "{text}");
        assert_eq!(p.count(r#""is_not_null":true"#), 2, "{text}");
        assert_eq!(p.count(&format!(r#""eq":{text}"#)), 0, "{text}");
        assert_eq!(p.count(r#""ne":2"#), 3, "{text}");
        for q in [
            r#","null_count":[]"#.to_owned(),
            format!(r#","null_count":{{"fill":{text}}}"#),
        ] {
            let ex = p.run(&q, 0).execution.unwrap();
            assert_eq!(ex.operation_null_count, Some(2.0), "{q}");
        }
        let p = Pkg::new(dt, &[4], &[2], &[fill, 2.0, 3.0, fill], None);
        assert_eq!(p.count(&format!(r#""eq":{text}"#)), 2, "{text}");
        assert_eq!(p.count(&format!(r#""ne":{text}"#)), 2, "{text}");
    }
}

#[test]
fn equality_handles_signed_zero_and_wide_integers() {
    for dt in [D::F16, D::F32, D::F64] {
        let p = Pkg::new(dt, &[4], &[2], &[-0.0, 5.0, 0.0, 6.0], None);
        assert_eq!(p.count(r#""eq":0"#), 2);
        assert_eq!(p.count(r#""ne":0"#), 2);
        let p = Pkg::new(dt, &[4], &[2], &[-0.0, -0.0, 0.0, 6.0], Some("0"));
        assert_eq!(p.count(r#""is_null":true"#), 3);
        let ex = p.run(r#","null_count":[]"#, 0).execution.unwrap();
        assert_eq!(ex.operation_null_count, Some(3.0));
    }
    let b = 1u64 << 53;
    for dt in [D::I64, D::U64] {
        let data = [b, 0, b + 1, 0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let w = TetDatasetWrite::row_major("a", dt.wire_tag(), &[4], &[2], data).unwrap();
        assert_eq!(Pkg::publish(w).count(&format!(r#""eq":{b}"#)), 2);
    }
}

fn ref_transform(method: &str, v: &[f64], x: f64) -> f64 {
    let (mean, var) = mean_var(v);
    let min = v.iter().copied().fold(f64::INFINITY, f64::min);
    let max = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let sum = |f: &dyn Fn(f64) -> f64| v.iter().map(|&y| f(y)).sum::<f64>();
    match method {
        "zscore" => (x - mean) / var.sqrt(),
        "center" => x - mean,
        "scale" => x / var.sqrt(),
        "minmax" => (x - min) / (max - min),
        "l1" => x / sum(&f64::abs),
        "l2" => x / sum(&|y| y * y).sqrt(),
        "log1p" => (x - min).ln_1p(),
        "sqrt" => (x - min).sqrt(),
        _ => (x - max).exp() / sum(&|y| (y - max).exp()),
    }
}

#[test]
fn transforms_use_only_kept_finite_cells() {
    let mut vals: Vec<f64> = (0..24).map(|i| f64::from((i * 7) % 11) - 3.0).collect();
    // Row 0 is dropped whole by the filter; later cells mix NaN and infinities.
    for (i, v) in vals[..6].iter_mut().enumerate() {
        *v = -50.0 - i as f64;
    }
    vals[8] = f64::NAN;
    vals[13] = f64::INFINITY;
    vals[20] = f64::NEG_INFINITY;
    for dt in [D::F32, D::F64] {
        let p = Pkg::new(dt, &[4, 6], &[1, 3], &vals, None);
        for method in [
            "zscore", "center", "scale", "minmax", "l1", "l2", "log1p", "sqrt", "softmax",
        ] {
            for (filter, floor) in [("", f64::NEG_INFINITY), (r#","filter":{"ge":-1}"#, -1.0)] {
                for axis in [None, Some(1)] {
                    for (target, parallel) in [("ram", false), ("spill", true)] {
                        let ax = axis.map_or(String::new(), |a| format!(r#","axis":{a}"#));
                        let q = format!(
                            r#"{filter},"transform":{{"method":"{method}"{ax}}},"write":"{target}","execution":{{"fold_parallel":{parallel}}}"#
                        );
                        let ex = p.run(&q, 24).execution.unwrap();
                        let got: Vec<f64> = if dt == D::F32 {
                            ex.f32_preview.iter().map(|&v| f64::from(v)).collect()
                        } else {
                            ex.f64_preview
                        };
                        let kept = |v: f64| v.is_finite() && v >= floor;
                        let want: Vec<f64> = vals
                            .iter()
                            .enumerate()
                            .map(|(i, &x)| {
                                if !filter.is_empty() && (x.is_nan() || x < floor) {
                                    return f64::NAN;
                                }
                                if !x.is_finite() {
                                    return x;
                                }
                                let group = if axis.is_some() {
                                    &vals[i / 6 * 6..i / 6 * 6 + 6]
                                } else {
                                    &vals[..]
                                };
                                let group: Vec<f64> =
                                    group.iter().copied().filter(|&v| kept(v)).collect();
                                ref_transform(method, &group, x)
                            })
                            .collect();
                        assert!(same(&got, &want, 1e-5), "{q}: got {got:?}, want {want:?}");
                    }
                }
            }
        }
    }
}

/// Chunk skipping must never change which cells a filter keeps.
#[test]
fn skipped_chunks_agree_with_brute_force() {
    // Blocks of equal and rising values, so zone maps can skip and indexes apply.
    let mut base: Vec<f64> = (0..48)
        .map(|i| f64::from((i / 6) * 3 + (i % 6) / 3))
        .collect();
    base[12..18].fill(7.0);
    for dt in DTYPES {
        let mut vals = base.clone();
        if !dt.is_integer() {
            vals[3] = f64::NAN;
            vals[30..36].fill(f64::NAN);
            vals[40] = f64::INFINITY;
        }
        for fill in [None, Some(7.0)] {
            let text = fill.map(|_| "7");
            let p = Pkg::new(dt, &[48], &[3], &vals, text);
            let null = |v: f64| v.is_nan() || Some(v) == fill;
            let expect = |f: &dyn Fn(f64) -> bool| vals.iter().filter(|&&v| f(v)).count();
            assert_eq!(p.count(r#""is_null":true"#), expect(&null));
            assert_eq!(p.count(r#""is_not_null":true"#), expect(&|v| !null(v)));
            for x in [0.0, 7.0, 13.5, 30.0] {
                let ops: [(&str, fn(f64, f64) -> bool); 6] = [
                    ("eq", |a, b| a == b),
                    ("ne", |a, b| a != b),
                    ("lt", |a, b| a < b),
                    ("le", |a, b| a <= b),
                    ("gt", |a, b| a > b),
                    ("ge", |a, b| a >= b),
                ];
                for (name, cmp) in ops {
                    let want = expect(&|v| if null(v) { name == "ne" } else { cmp(v, x) });
                    let got = p.count(&format!(r#""{name}":{x}"#));
                    assert_eq!(got, want, "{} {name} {x} fill={fill:?}", dt.wire_label());
                }
            }
        }
    }
}

#[test]
fn label_groups_match_reference() {
    let names = ["b", "a", "b", "c", "a", "b"];
    let vals: Vec<f64> = (0..24).map(|i| f64::from((i * 5) % 9)).collect();
    for dt in DTYPES.into_iter().filter(|&d| d != D::F16) {
        for chunk in [[1, 4], [4, 2], [6, 4]] {
            let data = vals.iter().flat_map(|&v| encode(dt, v)).collect();
            let mut w =
                TetDatasetWrite::row_major("a", dt.wire_tag(), &[6, 4], &chunk, data).unwrap();
            w.dim_names = Some(vec!["t".into(), "x".into()]);
            let labels = names.map(String::from).to_vec();
            w.coords = Some(BTreeMap::from([("t".to_owned(), CoordAxisV1 { labels })]));
            let p = Pkg::publish(w);
            for (start, step) in [(0, 1), (1, 2)] {
                let mut groups: Vec<(&str, f64)> = Vec::new();
                for i in (start..6).step_by(step) {
                    let s: f64 = vals[i * 4..i * 4 + 4].iter().sum();
                    match groups.iter_mut().find(|g| g.0 == names[i]) {
                        Some(g) => g.1 += s,
                        None => groups.push((names[i], s)),
                    }
                }
                let want: Vec<f64> = groups.iter().map(|g| g.1).collect();
                for parallel in [false, true] {
                    let q = format!(
                        r#","selection":[{{"start":{start},"stop":6,"step":{step}}},{{"start":0,"stop":4}}],"group_by":{{"by":"labels","axes":["t"]}},"sum":[],"execution":{{"fold_parallel":{parallel}}}"#
                    );
                    let ex = p.run(&q, 0).execution.unwrap();
                    assert_eq!(ex.operation_reduced_sum.as_ref(), Some(&want), "{q}");
                }
            }
        }
    }
}

#[test]
fn empty_filtered_statistics_are_nan() {
    // Rows hold [1, 3], [5, 7], [9, 11], [13, 15].
    let vals: Vec<f64> = (0..8).map(|i| f64::from(i) * 2.0 + 1.0).collect();
    let doc = |q: &str| parse_query_json(&format!(r#"{{"dataset":"a"{q}}}"#)).unwrap();
    for dt in DTYPES {
        let p = Pkg::new(dt, &[4, 2], &[1, 2], &vals, None);
        for (op, row3) in [
            ("mean", 14.0),
            ("min", 13.0),
            ("max", 15.0),
            ("var", 1.0),
            ("std", 1.0),
        ] {
            let pick = |ex: crate::query::QueryExecutionPreview| match op {
                "mean" => ex
                    .operation_mean
                    .map(|v| vec![v])
                    .or(ex.operation_reduced_mean),
                "min" => ex
                    .operation_min
                    .map(|v| vec![v])
                    .or(ex.operation_reduced_min),
                "max" => ex
                    .operation_max
                    .map(|v| vec![v])
                    .or(ex.operation_reduced_max),
                "var" => ex
                    .operation_var
                    .map(|v| vec![v])
                    .or(ex.operation_reduced_var),
                _ => ex
                    .operation_std
                    .map(|v| vec![v])
                    .or(ex.operation_reduced_std),
            };
            let none = r#","filter":{"ge":100}"#;
            let last = r#","filter":{"ge":12}"#;
            let rows = [f64::NAN, f64::NAN, f64::NAN, row3];
            for parallel in [false, true] {
                let mut cases = vec![(format!(r#"{none},"{op}":[]"#), vec![f64::NAN])];
                if dt != D::F16 {
                    cases.push((format!(r#"{last},"{op}":[1]"#), rows.to_vec()));
                    cases.push((
                        format!(
                            r#"{last},"window":{{"axis":0,"size":1,"mode":"bins"}},"{op}":[0,1]"#
                        ),
                        rows.to_vec(),
                    ));
                }
                for (q, want) in cases {
                    let q = format!(r#"{q},"execution":{{"fold_parallel":{parallel}}}"#);
                    let got = pick(p.run(&q, 0).execution.unwrap()).unwrap();
                    assert!(same(&got, &want, 1e-9), "{} {q}: {got:?}", dt.wire_label());
                }
            }
            if matches!(dt, D::F32 | D::F64) {
                use crate::query::distributed::{
                    ShardPartition, execute_sharded_scalar_fold_local,
                };
                let d = doc(&format!(r#"{none},"{op}":[]"#));
                let plan = crate::query::plan_read_for_document(&d, &p.bytes)
                    .unwrap()
                    .read_plan;
                let ex = execute_sharded_scalar_fold_local(
                    &p.bytes,
                    &plan,
                    d.operation.as_ref().unwrap(),
                    dt,
                    2,
                    ShardPartition::Interleaved,
                    None,
                )
                .unwrap();
                assert!(pick(ex).unwrap()[0].is_nan(), "{op}");
            }
        }
        let ex = p
            .run(r#","filter":{"ge":100},"sum":[]"#, 0)
            .execution
            .unwrap();
        assert_eq!(ex.operation_sum, Some(0.0));
    }
}

/// A 2×2 `f32` dataset with dims `t`, `x` and labels only under `key`.
fn labeled(dims: bool, key: &str) -> Pkg {
    let data = [1.0, 3.0, 10.0, 30.0]
        .iter()
        .flat_map(|&v| encode(D::F32, v))
        .collect();
    let mut w = TetDatasetWrite::row_major("a", D::F32.wire_tag(), &[2, 2], &[1, 1], data).unwrap();
    if dims {
        w.dim_names = Some(vec!["t".into(), "x".into()]);
    }
    let labels = vec!["100".to_owned(), "200".to_owned()];
    w.coords = Some(BTreeMap::from([(key.to_owned(), CoordAxisV1 { labels })]));
    Pkg::publish(w)
}

fn try_run(p: &Pkg, extra: &str) -> Result<QueryResponse, crate::query::TetError> {
    let doc = parse_query_json(&format!(r#"{{"dataset":"a"{extra}}}"#)).unwrap();
    plan_query_with_tet_mmap(&doc, p.path.to_str(), &p.bytes, Some(0))
}

#[test]
fn labeled_selection_with_wrong_rank_is_an_error() {
    let p = labeled(true, "t");
    let lab = r#"{"start_label":"200"}"#;
    for sel in [format!("{{}},{{}},{lab}"), lab.to_owned()] {
        let err = try_run(&p, &format!(r#","selection":[{sel}]"#)).unwrap_err();
        assert!(err.to_string().contains("exactly 2 axes"), "{err}");
    }
}

#[test]
fn axes_do_not_borrow_another_axis_labels() {
    let queries = |axis: usize| {
        let lab = r#"{"start_label":"200"}"#;
        let sel = if axis == 0 {
            format!("{lab},{{}}")
        } else {
            format!("{{}},{lab}")
        };
        [
            format!(r#","selection":[{sel}],"sum":[]"#),
            format!(r#","label_filter":{{"axis":{axis},"eq":"200"}},"sum":[]"#),
            format!(r#","group_by":{{"by":"labels","axes":["{axis}"]}},"sum":[]"#),
        ]
    };
    for (dims, key) in [(true, "t"), (false, "0")] {
        let p = labeled(dims, key);
        for q in queries(0) {
            try_run(&p, &q).unwrap();
        }
        for q in queries(1) {
            assert!(try_run(&p, &q).is_err(), "{key} {q}");
        }
        // A plain slice on the unlabeled axis still reads every matching cell.
        let ex = p
            .run(r#","selection":[{},{"start":1,"stop":2}],"sum":[]"#, 0)
            .execution
            .unwrap();
        assert_eq!(ex.operation_sum, Some(33.0));
    }
    // Unclaimed coords still match by length, as HDF5 CF imports need.
    for dims in [false, true] {
        let p = labeled(dims, "time");
        for q in queries(1) {
            try_run(&p, &q).unwrap();
        }
    }
}

#[test]
fn embedded_and_sharded_paths_resolve_axis_names() {
    use crate::query::distributed::{MultiprocessDenseOpts, ShardPartition};
    let p = labeled(true, "t");
    let doc = |q: &str| parse_query_json(&format!(r#"{{"dataset":"a"{q}}}"#)).unwrap();
    let d = doc(r#","transform":{"method":"center","axis":"x"},"write":"ram""#);
    let out = crate::query::materialize_query_transform_ram(&d, &p.bytes, &p.path, None).unwrap();
    let crate::query::DenseBuffer::F32(v) = out.buffer else {
        panic!("expected f32");
    };
    assert_eq!(v, [-1.0, 1.0, -10.0, 10.0]);

    // Resolution happens before any worker starts, so an unknown name proves it ran.
    let d = doc(r#","median":["nope"]"#);
    let plan = p.run("", 1).read_plan.unwrap();
    let err = crate::query::distributed::execute_sharded_tier_c_multiprocess(
        MultiprocessDenseOpts {
            tet_path: &p.path,
            plan: &plan,
            doc: &d,
            n_shards: 2,
            partition: ShardPartition::Interleaved,
            write: None,
            worker_bin: &p.path,
        },
        d.operation.as_ref().unwrap(),
    )
    .unwrap_err();
    assert!(err.to_string().contains("unknown dimension name"), "{err}");
}

pub(in crate::tests) fn exec_preview(dt: D, ex: &crate::query::QueryExecutionPreview) -> Vec<f64> {
    macro_rules! p {
        ($f:ident) => {
            ex.$f.iter().map(|&x| x as f64).collect()
        };
    }
    match dt {
        D::F16 => ex.f16_preview.iter().map(|&x| f64::from(x)).collect(),
        D::F32 => p!(f32_preview),
        D::F64 => ex.f64_preview.clone(),
        D::I16 => p!(i16_preview),
        D::I32 => p!(i32_preview),
        D::I64 => p!(i64_preview),
        D::U8 => p!(u8_preview),
        D::U16 => p!(u16_preview),
        D::U32 => p!(u32_preview),
        D::U64 => p!(u64_preview),
    }
}

#[test]
fn rejected_cells_are_masked_on_every_path() {
    // `le 20` would accept 0, so a zero placeholder in a skipped chunk is caught.
    let vals = [
        30., 31., 32., 33., 2., 40., 4., 6., 8., 10., 12., 14., 50., 16., 18., 20.,
    ];
    for dt in DTYPES {
        let mask = if dt.is_integer() { 99.0 } else { f64::NAN };
        let want: Vec<f64> = vals
            .iter()
            .map(|&v| if v <= 20.0 { v } else { mask })
            .collect();
        let bytes: Vec<u8> = want.iter().flat_map(|&v| encode(dt, v)).collect();
        for chunk in [[1, 4], [2, 2], [4, 4]] {
            let p = Pkg::new(dt, &[4, 4], &chunk, &vals, Some("99"));
            let mut ops = vec![
                "",
                r#","spill":"o.bin""#,
                r#","sum":[]"#,
                r#","arg_min":[],"execution":{"fold_parallel":true}"#,
                r#","sum":[],"execution":{"fold_parallel":false}"#,
                r#","median":[]"#,
                r#","median":[],"execution":{"memory_budget_bytes":8}"#,
                r#","window":{"axis":0,"size":2,"mode":"bins"},"sum":[]"#,
                r#","window":{"axis":0,"size":2,"mode":"bins"},"sum":[],"execution":{"fold_parallel":true}"#,
            ];
            if dt != D::F16 {
                ops.push(r#","sum":[1],"execution":{"fold_parallel":false}"#);
                ops.push(r#","sum":[1],"execution":{"fold_parallel":true}"#);
            }
            for op in ops {
                let q = format!(r#","filter":{{"le":20}}{op}"#);
                let r = p.run(&q, 16);
                if chunk == [1, 4] {
                    assert!(r.read_plan.unwrap().zone_filter_skipped_chunks > 0);
                }
                let ex = r.execution.unwrap();
                let got = exec_preview(dt, &ex);
                assert!(
                    same(&got, &want, 0.0),
                    "{} {chunk:?} {q}: {got:?}",
                    dt.wire_label()
                );
                if op.contains("median") {
                    assert_eq!(ex.operation_median, Some(11.0), "{q}");
                }
                if op.contains("budget") && !dt.is_integer() {
                    assert_eq!(ex.memory_strategy, Some("temp_spill_materialize"));
                }
                if op.contains("spill") && dt.is_integer() {
                    assert_eq!(
                        std::fs::read(ex.spill_f32_path.as_deref().unwrap()).unwrap(),
                        bytes
                    );
                }
            }
            let strided = r#","selection":[{"start":1,"stop":4,"step":2},{"start":1,"stop":4,"step":2}],"filter":{"le":20},"sum":[]"#;
            let got = exec_preview(dt, &p.run(strided, 3).execution.unwrap());
            assert!(same(&got, &[mask, 6.0, 16.0], 0.0), "{got:?}");
            let all = exec_preview(
                dt,
                &p.run(r#","filter":{"gt":1000}"#, 16).execution.unwrap(),
            );
            assert!(same(&all, &[mask; 16], 0.0), "{all:?}");
        }
    }
    let p = Pkg::new(D::I32, &[4, 4], &[1, 4], &vals, None);
    let err = try_run(&p, r#","filter":{"gt":1000},"spill":"o.bin""#).unwrap_err();
    assert!(err.to_string().contains("requires a dataset fill"), "{err}");

    let p = Pkg::new(D::F32, &[4, 4], &[1, 4], &vals, None);
    let plan = p.run(r#","filter":{"le":20}"#, 1).read_plan.unwrap();
    let mut dst = [7.0f32; 16];
    crate::query::materialize_read_plan_f32_le_into(&p.bytes, &plan, None, &mut dst).unwrap();
    assert!(dst[..4].iter().all(|v| v.is_nan()));
}

#[test]
fn median_of_equal_infinities_is_infinite() {
    for v in [f64::INFINITY, f64::NEG_INFINITY] {
        let p = Pkg::new(D::F64, &[2], &[2], &[v, v], None);
        for q in [
            r#","median":[]"#,
            r#","median":[],"execution":{"memory_budget_bytes":8}"#,
        ] {
            assert_eq!(p.run(q, 0).execution.unwrap().operation_median, Some(v));
        }
    }
}
