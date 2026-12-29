//! Null reduction results in the engine, JSON, CLI formats, and job output.

use std::path::{Path, PathBuf};

use serde_json::{Value, json};

use crate::catalog::{TetDatasetWrite, TetWriterSession, clear_embedded_indexes};
use crate::job::{JobFormat, RunJobOptions, parse_job, run_job};
use crate::query::cli::{QueryOutputFormat as Fmt, format_query_response};
use crate::query::types::QueryResponse;
use crate::query::{parse_query_json, plan_query_with_tet_mmap, validate_query};

struct Fixture {
    _dir: tempfile::TempDir,
    path: PathBuf,
    bytes: Vec<u8>,
}

impl Fixture {
    /// Multi-chunk `f32` dataset `a`. Zone maps are dropped so filters keep every chunk
    /// and parallel folds stay parallel.
    fn new(shape: &[u64], chunk: &[u64], vals: &[f32]) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("n.tet");
        let data = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut session = TetWriterSession::create(&path);
        session
            .push_dataset(TetDatasetWrite::f32_row_major("a", shape, chunk, data).unwrap())
            .unwrap();
        session.commit().unwrap();
        clear_embedded_indexes(&path).unwrap();
        Self {
            bytes: std::fs::read(&path).unwrap(),
            _dir: dir,
            path,
        }
    }

    fn run(&self, query: &Value, parallel: bool) -> QueryResponse {
        let mut query = query.clone();
        query["dataset"] = json!("a");
        query["execution"] = json!({"device": "cpu", "fold_parallel": parallel});
        let doc = parse_query_json(&query.to_string()).unwrap();
        validate_query(&doc).unwrap();
        let resp = plan_query_with_tet_mmap(&doc, self.path.to_str(), &self.bytes, Some(0))
            .unwrap_or_else(|e| panic!("{query}: {e}"));
        assert_eq!(
            resp.execution.as_ref().unwrap().fold_parallel,
            Some(parallel)
        );
        resp
    }
}

fn render(resp: &QueryResponse, format: Fmt) -> String {
    format_query_response(resp, format).unwrap_or_else(|e| panic!("{format:?}: {e}"))
}

fn execution_json(resp: &QueryResponse, format: Fmt) -> Value {
    serde_json::from_str::<Value>(&render(resp, format)).unwrap()["execution"].take()
}

/// Default (quiet) stdout and structured data of one executed job step.
fn job_step(path: &Path, query: &Value) -> (String, Value) {
    let mut query = query.clone();
    query["dataset"] = json!("a");
    let job = json!({
        "schema_version": 1,
        "steps": [{"op": "query", "tet": "n.tet", "execute": true, "query": query}],
    });
    let job = parse_job(&job.to_string(), JobFormat::Json).unwrap();
    let opts = RunJobOptions {
        root: Some(path.parent().unwrap().to_path_buf()),
        ..RunJobOptions::default()
    };
    let step = run_job(&job, &opts).unwrap().steps.remove(0);
    (step.stdout.unwrap(), step.data.unwrap()["execution"].take())
}

fn assert_kv(line: &str, key: &str, value: &str) {
    let pairs = crate::cli_pretty::parse_kv_line(line);
    assert!(
        pairs.iter().any(|(k, v)| k == key && v == value),
        "missing {key}={value} in {line}"
    );
}

fn assert_table_row(resp: &QueryResponse, key: &str, value: &str) {
    for format in [Fmt::Table, Fmt::TableVerbose] {
        let text = render(resp, format);
        assert!(
            text.lines().any(|l| {
                let cells: Vec<&str> = l
                    .split(|c: char| c.is_whitespace() || c == '┆' || c == '│')
                    .filter(|c| !c.is_empty())
                    .collect();
                cells.windows(2).any(|w| w == [key, value])
            }),
            "missing row {key} {value} in {text}"
        );
    }
}

/// Check one result field in every JSON-shaped output.
fn assert_json(resp: &QueryResponse, job_data: &Value, field: &str, want: &Value) {
    for format in [Fmt::Full, Fmt::Json, Fmt::Stats] {
        assert_eq!(
            execution_json(resp, format).get(field),
            Some(want),
            "{format:?} {field}"
        );
    }
    assert_eq!(job_data.get(field), Some(want), "job {field}");
}

#[test]
fn boolean_windows_below_min_count_are_null() {
    // Bins of three: all finite, NaN and infinity, then a short bin.
    let fx = Fixture::new(
        &[7],
        &[2],
        &[1.0, 2.0, 3.0, f32::NAN, f32::INFINITY, 4.0, 5.0],
    );
    for (op, want, text) in [
        (
            "all_finite",
            json!([true, false, null]),
            "[true,false,null]",
        ),
        ("any_nan", json!([false, true, null]), "[false,true,null]"),
        ("any_inf", json!([false, true, null]), "[false,true,null]"),
    ] {
        let field = format!("operation_reduced_{op}");
        for pad in ["none", "0", "nan"] {
            let q = json!({
                "window": {"axis": 0, "size": 3, "mode": "bins", "min_count": 2, "pad": pad},
                op: [],
            });
            let (line, data) = job_step(&fx.path, &q);
            assert_kv(&line, "values", text);
            for parallel in [false, true] {
                let resp = fx.run(&q, parallel);
                assert_json(&resp, &data, &field, &want);
                assert_kv(&render(&resp, Fmt::Quiet), "values", text);
                assert_table_row(&resp, "0", &want[0].to_string());
                assert_table_row(&resp, "2", "null");
            }
        }
    }
}

#[test]
fn filtered_out_boolean_window_is_null_but_per_axis_stays_bool() {
    let fx = Fixture::new(&[2, 2], &[1, 2], &[1.0, 2.0, 8.0, 9.0]);
    for parallel in [false, true] {
        let windowed = json!({
            "filter": {"gt": 5},
            "window": {"axis": 0, "size": 1, "mode": "bins"},
            "all_finite": [],
        });
        let ex = fx.run(&windowed, parallel).execution.unwrap();
        assert_eq!(
            ex.operation_reduced_all_finite,
            Some(vec![None, None, Some(true), Some(true)])
        );

        let per_axis = json!({"filter": {"gt": 5}, "all_finite": [1]});
        let ex = fx.run(&per_axis, parallel).execution.unwrap();
        assert_eq!(
            ex.operation_reduced_all_finite,
            Some(vec![Some(true), Some(true)])
        );

        let scalar = json!({"filter": {"gt": 100}, "all_finite": []});
        let ex = fx.run(&scalar, parallel).execution.unwrap();
        assert_eq!(ex.operation_all_finite, Some(true));
    }
}

/// `(wire key, field stem)` for both index reductions.
const ARG_OPS: [(&str, &str); 2] = [("arg_min", "argmin"), ("arg_max", "argmax")];

/// Run `query` on the sequential, parallel, and out-of-core paths.
fn every_path(fx: &Fixture, query: &Value) -> Vec<QueryResponse> {
    use crate::query::fold::fold_policy::with_out_of_core;
    let mut out = vec![fx.run(query, false), fx.run(query, true)];
    let ooc = with_out_of_core(|| fx.run(query, false));
    assert_eq!(
        ooc.execution.as_ref().unwrap().io_regime,
        Some("out_of_core")
    );
    out.push(ooc);
    out
}

#[test]
fn scalar_arg_index_distinguishes_null_from_absent() {
    let fx = Fixture::new(&[2, 3], &[1, 2], &[4.0, 5.0, 6.0, 1.0, 2.0, 3.0]);
    for (op, stem) in ARG_OPS {
        let field = format!("operation_{stem}_index");
        let key = format!("{stem}_index");
        let other = if stem == "argmin" {
            "operation_argmax_index"
        } else {
            "operation_argmin_index"
        };

        let q = json!({"filter": {"gt": 100}, op: []});
        let (line, data) = job_step(&fx.path, &q);
        assert_kv(&line, &key, "null");
        assert!(data.get(other).is_none());
        for resp in every_path(&fx, &q) {
            let ex = resp.execution.as_ref().unwrap();
            assert_eq!(
                ex.operation_argmin_index.or(ex.operation_argmax_index),
                Some(None)
            );
            assert_json(&resp, &data, &field, &Value::Null);
            for format in [Fmt::Json, Fmt::Stats] {
                assert!(execution_json(&resp, format).get(other).is_none());
            }
            assert_kv(&render(&resp, Fmt::Quiet), &key, "null");
            assert_table_row(&resp, &key, "null");
        }

        let q = json!({op: []});
        let want = if op == "arg_min" { 3 } else { 2 };
        let (line, data) = job_step(&fx.path, &q);
        assert_kv(&line, &key, &want.to_string());
        for resp in every_path(&fx, &q) {
            assert_json(&resp, &data, &field, &json!(want));
        }
    }

    // A missing field is still an error for text output.
    let mut resp = fx.run(&json!({"arg_min": []}), false);
    resp.execution.as_mut().unwrap().operation_argmin_index = None;
    assert!(format_query_response(&resp, Fmt::Quiet).is_err());
}

#[test]
fn nan_cells_still_yield_an_arg_index() {
    let fx = Fixture::new(&[4], &[2], &[0.0, f32::NAN, f32::NAN, f32::NAN]);
    for (op, stem) in ARG_OPS {
        for resp in every_path(&fx, &json!({"filter": {"is_null": true}, op: []})) {
            assert_eq!(
                execution_json(&resp, Fmt::Json)[format!("operation_{stem}_index")],
                json!(1)
            );
        }
    }
}

#[test]
fn reduced_arg_index_without_cells_is_null() {
    // The first row is filtered out; both cells of the second row are equal, so
    // `arg_min` and `arg_max` agree.
    let fx = Fixture::new(&[2, 2], &[1, 1], &[1.0, 1.0, 9.0, 9.0]);
    for (op, stem) in ARG_OPS {
        let field = format!("operation_reduced_{stem}");
        for q in [
            json!({"filter": {"gt": 5}, op: [1]}),
            json!({"filter": {"gt": 5}, "group_by": ["0"], op: []}),
            json!({
                "filter": {"gt": 5},
                "window": {"axis": 1, "size": 2, "mode": "bins", "pad": "0"},
                op: [],
            }),
        ] {
            let (line, data) = job_step(&fx.path, &q);
            assert_kv(&line, "values", "[null,0]");
            for resp in every_path(&fx, &q) {
                assert_json(&resp, &data, &field, &json!([null, 0]));
                assert_kv(&render(&resp, Fmt::Quiet), "values", "[null,0]");
                assert_table_row(&resp, "0", "null");
                assert_table_row(&resp, "1", "0");
            }
        }
    }
}

#[test]
fn label_group_arg_index_without_cells_is_null() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("n.tet");
    super::fixture::write_group_by_labels_fixture(&path);
    let fx = Fixture {
        bytes: std::fs::read(&path).unwrap(),
        _dir: dir,
        path,
    };
    for (op, stem) in ARG_OPS {
        // Columns are labeled east, east, west; only the west column holds 3 or 6.
        let q = json!({
            "filter": {"eq": 3},
            "group_by": {"by": "labels", "axes": ["col"]},
            op: [],
        });
        for parallel in [false, true] {
            let ex = execution_json(&fx.run(&q, parallel), Fmt::Json);
            let cells = ex[format!("operation_reduced_{stem}")].as_array().unwrap();
            assert_eq!(cells.len(), 2);
            assert!(cells[0].is_null() && cells[1].is_u64(), "{cells:?}");
        }
    }
}

#[test]
fn sharded_arg_index_without_cells_is_null() {
    use crate::query::distributed::{ShardPartition, execute_sharded_scalar_fold_local};
    use crate::utils::dtype::ElementDtype;
    let fx = Fixture::new(&[2, 3], &[1, 2], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    for (op, _) in ARG_OPS {
        for (limit, want) in [(100, None), (5, Some(5))] {
            let q = json!({"dataset": "a", "filter": {"gt": limit}, op: []});
            let doc = parse_query_json(&q.to_string()).unwrap();
            let plan = plan_query_with_tet_mmap(&doc, None, &fx.bytes, Some(0))
                .unwrap()
                .read_plan
                .unwrap();
            let ex = execute_sharded_scalar_fold_local(
                &fx.bytes,
                &plan,
                doc.operation.as_ref().unwrap(),
                ElementDtype::F32,
                3,
                ShardPartition::Interleaved,
                None,
            )
            .unwrap();
            assert_eq!(
                ex.operation_argmin_index.or(ex.operation_argmax_index),
                Some(want)
            );
        }
    }
}
