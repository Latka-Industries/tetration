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
