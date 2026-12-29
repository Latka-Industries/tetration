//! Executed queries accept a bare `.tet` filename (THI-910).

use std::fs;
use std::path::{Path, PathBuf};

use serde_json::json;

use super::fixture::write_multichunk_2x3_tiles;

fn source() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    write_multichunk_2x3_tiles(&dir.path().join("data.tet"), "a");
    dir
}

const CHILD_ENV: &str = "TET_TEST_BARE_PATH_CHILD";
const SUM: &str = r#"{"dataset":"a","sum":[]}"#;
const SPILL: &str = r#"{"dataset":"a","spill":"out.bin"}"#;

fn both_spellings() -> [PathBuf; 2] {
    [PathBuf::from("data.tet"), Path::new(".").join("data.tet")]
}

/// Runs the checks below in a child process whose working directory holds `data.tet`,
/// because lib tests must not change the shared process cwd.
#[test]
fn bare_filename_matches_dot_relative_path() {
    let dir = source();
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "tests::bare_tet_path::bare_filename_child"])
        .env(CHILD_ENV, "1")
        .current_dir(dir.path())
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success() && stdout.contains("1 passed"),
        "{stdout}\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn bare_filename_child() {
    use crate::catalog::TetFile;
    use crate::job::{JobFormat, RunJobOptions, parse_job, run_job};
    use crate::query::{ExecuteQueryOptions, execute_query_json};

    if std::env::var_os(CHILD_ENV).is_none() {
        return;
    }
    let expected_spill = fs::canonicalize(".").unwrap().join("out.bin");
    for tet in both_spellings() {
        let file = TetFile::open(&tet).unwrap();
        let opts = ExecuteQueryOptions::execute_no_preview();
        let resp = execute_query_json(SUM, file.path(), file.mmap(), opts, None).unwrap();
        assert_eq!(resp.execution.unwrap().operation_sum, Some(21.0));
        let resp = execute_query_json(SPILL, file.path(), file.mmap(), opts, None).unwrap();
        assert_eq!(
            PathBuf::from(resp.execution.unwrap().spill_f32_path.unwrap()),
            expected_spill
        );

        // An empty job root leaves the path bare.
        let job = json!({"schema_version": 1, "steps": [
            {"op": "query", "tet": tet, "execute": true,
             "query": {"dataset": "a", "spill": "out.bin"}}
        ]});
        let job = parse_job(&job.to_string(), JobFormat::Json).unwrap();
        let report = run_job(
            &job,
            &RunJobOptions {
                root: Some(PathBuf::new()),
                ..RunJobOptions::default()
            },
        )
        .unwrap();
        let data = report.steps[0].data.as_ref().unwrap();
        let spilled = data["execution"]["spill_f32_path"].as_str().unwrap();
        assert_eq!(Path::new(spilled), expected_spill);

        #[cfg(feature = "tetration-ffi")]
        unsafe {
            use crate::ffi::{
                tet_close, tet_last_error, tet_open, tet_query_json, tet_string_free,
            };
            use std::ffi::{CStr, CString};
            let path = CString::new(tet.to_str().unwrap()).unwrap();
            let query = CString::new(SUM).unwrap();
            let handle = tet_open(path.as_ptr());
            assert!(!handle.is_null());
            let out = tet_query_json(handle, query.as_ptr());
            assert!(
                !out.is_null(),
                "{}",
                CStr::from_ptr(tet_last_error()).to_string_lossy()
            );
            assert!(
                CStr::from_ptr(out)
                    .to_str()
                    .unwrap()
                    .contains("operation_sum")
            );
            tet_string_free(out);
            tet_close(handle);
        }
    }
}

#[cfg(feature = "tetration-cli")]
#[test]
fn cli_executes_with_bare_filename() {
    use std::process::Command;

    let manifest = Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
    // Build through cargo so a stale binary is never used.
    let status = Command::new(env!("CARGO"))
        .args(["build", "--quiet", "--bin", "tet", "--manifest-path"])
        .arg(&manifest)
        .status()
        .unwrap();
    assert!(status.success());
    let exe = std::env::current_exe().unwrap();
    let target = exe.parent().unwrap().parent().unwrap().parent().unwrap();
    let bin = target
        .join("debug")
        .join(format!("tet{}", std::env::consts::EXE_SUFFIX));

    let dir = source();
    let query = |tet: &Path, q: &str| {
        let out = Command::new(&bin)
            .args(["query", q, "-t"])
            .arg(tet)
            .args(["-x", "--format", "json"])
            .env("TET_NO_QUERY_HISTORY", "1")
            .current_dir(dir.path())
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        serde_json::from_slice::<serde_json::Value>(&out.stdout).unwrap()["execution"].clone()
    };
    let [bare, dotted] = both_spellings();
    assert_eq!(query(&bare, SUM)["operation_sum"], json!(21.0));
    assert_eq!(
        query(&bare, SPILL)["spill_f32_path"],
        query(&dotted, SPILL)["spill_f32_path"]
    );
}

#[test]
fn paths_without_parent_are_still_rejected() {
    for path in ["", "/"] {
        let err = crate::query::SpillPathAllowlist::default_for_tet(Path::new(path), [])
            .unwrap_err()
            .to_string();
        assert!(err.contains("cannot derive spill relative base"), "{err}");
    }
}
