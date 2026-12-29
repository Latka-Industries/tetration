//! Quiet, table, and default job output for matrix, preview, transform, and `align` results.

use std::path::Path;

use serde_json::{Value, json};

use super::fixture;
use crate::catalog::{TetDatasetWrite, TetWriterSession};
use crate::job::{JobFormat, RunJobOptions, parse_job, run_job};
use crate::layout::mmap_file_read;
use crate::query::cli::{QueryOutputFormat, format_query_response};
use crate::query::types::QueryResponse;
use crate::query::{parse_query_json, plan_query_with_tet_mmap, validate_query};

const TABLES: [QueryOutputFormat; 2] = [QueryOutputFormat::Table, QueryOutputFormat::TableVerbose];

fn execute(path: &Path, query: &Value, preview: usize) -> QueryResponse {
    let doc = parse_query_json(&query.to_string()).unwrap();
    validate_query(&doc).unwrap();
    let mmap = mmap_file_read(path).unwrap();
    plan_query_with_tet_mmap(&doc, path.to_str(), &mmap, Some(preview)).unwrap()
}

fn render(response: &QueryResponse, format: QueryOutputFormat) -> String {
    format_query_response(response, format).unwrap_or_else(|e| panic!("{format:?}: {e}"))
}

/// Run one executed query step with the job's default (quiet) output.
fn job_step(path: &Path, query: &Value, preview: usize) -> (String, Value) {
    let job = json!({
        "schema_version": 1,
        "steps": [{
            "op": "query",
            "tet": path.file_name().unwrap().to_str().unwrap(),
            "execute": true,
            "preview": preview,
            "query": query,
        }],
    });
    let job = parse_job(&job.to_string(), JobFormat::Json).unwrap();
    let opts = RunJobOptions {
        root: Some(path.parent().unwrap().to_path_buf()),
        ..RunJobOptions::default()
    };
    let step = run_job(&job, &opts).unwrap().steps.remove(0);
    (step.stdout.unwrap(), step.data.unwrap())
}

/// Assert a `key=value` pair survives the job runner's whitespace split.
fn assert_kv(line: &str, key: &str, value: &str) {
    let pairs = crate::cli_pretty::parse_kv_line(line);
    assert!(
        pairs.iter().any(|(k, v)| k == key && v == value),
        "missing {key}={value} in {line}"
    );
}

fn assert_row(text: &str, key: &str, value: &str) {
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

fn write_f32_datasets(path: &Path, datasets: &[(&str, [u64; 2])]) {
    let mut session = TetWriterSession::create(path);
    for (name, shape) in datasets {
        let n = shape[0] * shape[1];
        let data = (0..n)
            .flat_map(|i| f32::from(u16::try_from(i).unwrap()).to_le_bytes())
            .collect();
        session
            .push_dataset(TetDatasetWrite::f32_row_major(*name, shape, shape, data).unwrap())
            .unwrap();
    }
    session.commit().unwrap();
}

#[test]
fn covariance_and_correlation_render_in_every_format() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("cov.tet");
    fixture::write_multichunk_2x3_tiles(&path, "a");
    for (op, matrix) in [
        (
            "covariance",
            "[2.25,2.25,2.25,2.25,2.25,2.25,2.25,2.25,2.25]",
        ),
        ("correlation", "[1,1,1,1,1,1,1,1,1]"),
    ] {
        let query = json!({"dataset": "a", op: [0]});
        let response = execute(&path, &query, 0);
        let (job_line, _) = job_step(&path, &query, 0);
        for line in [render(&response, QueryOutputFormat::Quiet), job_line] {
            assert_kv(&line, "op", op);
            assert_kv(&line, "axes", "[0]");
            assert_kv(&line, "order", "3");
            assert_kv(&line, "matrix", matrix);
        }
        for format in TABLES {
            let text = render(&response, format);
            assert!(text.contains("order=3"), "{text}");
            assert!(text.contains("c2") && text.contains("r2"), "{text}");
        }
    }
}

#[test]
fn undefined_correlation_renders_in_every_format() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("const.tet");
    let data = [1.0f32, 5.0, 2.0, 5.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let mut session = TetWriterSession::create(&path);
    session
        .push_dataset(TetDatasetWrite::f32_row_major("a", &[2, 2], &[2, 2], data).unwrap())
        .unwrap();
    session.commit().unwrap();

    let query = json!({"dataset": "a", "correlation": [0]});
    let response = execute(&path, &query, 0);
    let (job_line, job_data) = job_step(&path, &query, 0);
    for line in [render(&response, QueryOutputFormat::Quiet), job_line] {
        assert_kv(&line, "matrix", "[1,NaN,NaN,NaN]");
    }
    for format in TABLES {
        let text = render(&response, format);
        assert_eq!(text.matches("NaN").count(), 3, "{text}");
    }
    let want = json!([1.0, null, null, null]);
    for format in [QueryOutputFormat::Full, QueryOutputFormat::Json] {
        let v: Value = serde_json::from_str(&render(&response, format)).unwrap();
        assert_eq!(v["execution"]["operation_correlation"], want);
    }
    let stats: Value = serde_json::from_str(&render(&response, QueryOutputFormat::Stats)).unwrap();
    for v in [stats, job_data] {
        assert!(
            v.to_string()
                .contains(r#""operation_correlation":[1.0,null,null,null]"#),
            "{v}"
        );
    }
}

#[test]
fn large_matrix_table_is_bounded() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("wide.tet");
    write_f32_datasets(&path, &[("a", [2, 40])]);
    let response = execute(&path, &json!({"dataset": "a", "covariance": [0]}), 0);
    let text = render(&response, QueryOutputFormat::Table);
    assert!(text.contains("order=40"), "{text}");
    assert!(text.contains("c15") && text.contains("r15"), "{text}");
    assert!(!text.contains("c16") && !text.contains("r16"), "{text}");
    assert!(text.contains("--format stats"), "{text}");
}

#[test]
fn table_preview_grid_is_bounded_by_shown_values() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("grid.tet");
    fixture::write_verify_large_f32(&path, "a");
    let query = json!({"dataset": "a"});

    let response = execute(&path, &query, 100);
    for format in TABLES {
        let text = render(&response, format);
        assert!(text.contains("shape=34×64"), "{text}");
        assert!(text.contains("c15") && text.contains("r0"), "{text}");
        assert!(!text.contains("c16") && !text.contains("r1 "), "{text}");
        assert!(!text.contains("r33"), "{text}");
        assert!(text.contains("continues beyond preview cap"), "{text}");
    }

    let (line, _) = job_step(&path, &query, 16);
    for line in [render(&response, QueryOutputFormat::Quiet), line] {
        assert_kv(&line, "sample", "[0,1,2,3,4,5]");
    }

    // A partial last row keeps its placeholders; later rows are not built.
    let narrow = dir.path().join("narrow.tet");
    write_f32_datasets(&narrow, &[("a", [50, 6])]);
    let text = render(&execute(&narrow, &query, 16), QueryOutputFormat::Table);
    assert!(text.contains("c5") && text.contains("r2"), "{text}");
    assert!(!text.contains("r3"), "{text}");
    assert_eq!(text.matches('—').count(), 2, "{text}");
}

#[test]
fn transform_output_path_is_shown_in_every_format() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("data.tet");
    fixture::write_multichunk_2x3_tiles(&path, "a");
    for transform in [
        json!({"method": "zscore"}),
        json!({"method": "zscore", "axis": 0}),
    ] {
        for write in [
            json!({"target": "spill", "path": "out.bin"}),
            json!({"target": "sidecar", "timestamp": false}),
        ] {
            let query = json!({"dataset": "a", "transform": transform, "write": write});
            let response = execute(&path, &query, 0);
            let ex = response.execution.as_ref().unwrap();
            let written = ex.spill_f32_path.as_deref().unwrap();
            let bytes = ex.spill_f32_bytes.unwrap().to_string();

            let line = render(&response, QueryOutputFormat::Quiet);
            assert!(line.contains(&format!("spill={written} ")), "{line}");
            assert_kv(&line, "spill_bytes", &bytes);

            let (job_line, data) = job_step(&path, &query, 0);
            let job_written = data["execution"]["spill_f32_path"].as_str().unwrap();
            assert!(
                job_line.contains(&format!("spill={job_written} ")),
                "{job_line}"
            );

            for format in TABLES {
                let text = render(&response, format);
                assert!(text.contains(written), "{text}");
                assert_row(&text, "spill_bytes", &bytes);
            }
        }
    }
}

#[test]
fn align_result_is_shown_in_every_format() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("align.tet");
    write_f32_datasets(&path, &[("a", [2, 3]), ("b", [2, 3]), ("c", [2, 4])]);

    for (with, aligned) in [("b", "true"), ("c", "false")] {
        let query = json!({"dataset": "a", "align": {"with": with, "axes": [0, 1]}});
        let response = execute(&path, &query, 0);
        let (job_line, _) = job_step(&path, &query, 0);
        for line in [render(&response, QueryOutputFormat::Quiet), job_line] {
            assert_kv(&line, "op", "align");
            assert_kv(&line, "with", with);
            assert_kv(&line, "axes", "[0,1]");
            assert_kv(&line, "aligned", aligned);
            assert!(!line.contains("preview="), "{line}");
            if aligned == "false" {
                assert_kv(&line, "mismatched", "[1]");
            } else {
                assert!(!line.contains("mismatched"), "{line}");
            }
        }
        for format in TABLES {
            let text = render(&response, format);
            assert_row(&text, "aligned", aligned);
            assert_row(&text, "with", with);
            assert_eq!(
                text.contains("extent mismatch (3 vs 4)"),
                aligned == "false",
                "{text}"
            );
        }
    }
}
