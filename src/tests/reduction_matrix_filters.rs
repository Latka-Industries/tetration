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
