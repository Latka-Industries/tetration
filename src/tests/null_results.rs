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
