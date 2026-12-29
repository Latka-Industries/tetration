//! Query output path safety (THI-898).

use std::fs;
use std::path::{Path, PathBuf};

use serde_json::json;

use crate::catalog::TetPackage;
use crate::query::{
    QueryResponse, SpillPathAllowlist, TetError, parse_query_json, plan_query_with_tet_mmap_ex,
    validate_query,
};

use super::fixture::{
    le_row_major_2x3_f32_one_to_six, write_multichunk_2x3_i32_tiles, write_multichunk_2x3_tiles,
};

/// Every query shape that writes to a user-chosen path.
fn output_queries(path: &str) -> [String; 3] {
    [
        json!({"dataset": "a", "spill": path}),
        json!({"dataset": "a", "transform": {"method": "zscore"},
               "write": {"target": "spill", "path": path}}),
        json!({"dataset": "a", "transform": {"method": "zscore"},
               "write": {"target": "sidecar", "path": path}}),
    ]
    .map(|q| q.to_string())
}

const AUTO_SIDECAR: &str = r#"{"dataset":"a","transform":{"method":"zscore"},"write":{"target":"sidecar","timestamp":false}}"#;

fn run(
    query: &str,
    tet: Option<&Path>,
    bytes: &[u8],
    policy: Option<&SpillPathAllowlist>,
) -> Result<QueryResponse, TetError> {
    let doc = parse_query_json(query).unwrap();
    validate_query(&doc).unwrap();
    plan_query_with_tet_mmap_ex(
        &doc,
        tet.map(|p| p.to_str().unwrap()),
        bytes,
        Some(0),
        policy,
    )
}

fn written(resp: QueryResponse) -> PathBuf {
    PathBuf::from(resp.execution.unwrap().spill_f32_path.unwrap())
}

fn source() -> (tempfile::TempDir, PathBuf, Vec<u8>) {
    let dir = tempfile::tempdir().unwrap();
    let tet = dir.path().join("data.tet");
    write_multichunk_2x3_tiles(&tet, "a");
    let bytes = fs::read(&tet).unwrap();
    (dir, tet, bytes)
}

fn assert_rejected(query: &str, tet: &Path, bytes: &[u8], needle: &str) {
    let Err(err) = run(query, Some(tet), bytes, None) else {
        panic!("accepted {query}");
    };
    let err = err.to_string();
    assert!(err.contains(needle), "{query}: {err}");
}

fn package(dir: &Path, name: &str) -> TetPackage {
    let src = dir.join("seed.tet");
    write_multichunk_2x3_tiles(&src, "a");
    let pkg = TetPackage::create(dir.join(name)).unwrap();
    for g in [1, 2] {
        pkg.begin_publish(g).unwrap();
        pkg.seal_generation(g, &src, vec!["part".into()]).unwrap();
    }
    fs::remove_file(src).unwrap();
    pkg
}

fn listing(dir: &Path) -> Vec<(PathBuf, Vec<u8>)> {
    let mut out: Vec<_> = fs::read_dir(dir)
        .unwrap()
        .map(|e| {
            let p = e.unwrap().path();
            let b = fs::read(&p).unwrap_or_default();
            (p, b)
        })
        .collect();
    out.sort();
    out
}

#[test]
fn output_cannot_overwrite_source() {
    let (dir, tet, bytes) = source();
    fs::create_dir(dir.path().join("sub")).unwrap();
    let absolute = tet.to_str().unwrap();
    for target in ["data.tet", "./data.tet", "sub/../data.tet", absolute] {
        for q in output_queries(target) {
            assert_rejected(&q, &tet, &bytes, "source");
        }
    }
    assert_eq!(fs::read(&tet).unwrap(), bytes);
}

#[test]
fn output_cannot_overwrite_source_with_explicit_allowlist() {
    let (dir, tet, bytes) = source();
    let custom =
        SpillPathAllowlist::from_roots(dir.path().to_path_buf(), [dir.path().to_path_buf()]);
    let default = SpillPathAllowlist::default_for_tet(&tet, []).unwrap();
    assert!(default.validate(Path::new("data.tet")).is_err());
    for q in output_queries("data.tet") {
        assert!(run(&q, Some(&tet), &bytes, Some(&custom)).is_err(), "{q}");
    }
    let [spill, ..] = output_queries("data.tet");
    assert!(run(&spill, None, &bytes, Some(&default)).is_err());
    assert_eq!(fs::read(&tet).unwrap(), bytes);
}

#[test]
fn output_cannot_overwrite_hard_link_to_source() {
    let (dir, tet, bytes) = source();
    fs::hard_link(&tet, dir.path().join("alias.bin")).unwrap();
    for q in output_queries("alias.bin") {
        assert_rejected(&q, &tet, &bytes, "source");
    }
    assert_eq!(fs::read(&tet).unwrap(), bytes);
    assert_eq!(fs::read(dir.path().join("alias.bin")).unwrap(), bytes);
}

#[test]
fn unrelated_existing_output_is_replaced() {
    let (dir, tet, bytes) = source();
    let out = dir.path().join("out.bin");
    for q in output_queries("out.bin") {
        fs::write(&out, [0xAB; 4096]).unwrap();
        written(run(&q, Some(&tet), &bytes, None).unwrap());
        let got = fs::read(&out).unwrap();
        assert!(got.len() < 4096 && got != [0xAB; 4096], "{q}");
    }
    // No staging files are left behind.
    assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 2);
}

#[test]
fn rejected_output_creates_no_directories() {
    let (_dir, tet, bytes) = source();
    let outside = tempfile::tempdir().unwrap();
    let target = outside.path().join("new").join("deeper").join("x.bin");
    for q in output_queries(target.to_str().unwrap()) {
        assert_rejected(&q, &tet, &bytes, "allowed root");
    }
    assert!(!outside.path().join("new").exists());
}

#[test]
fn accepted_output_creates_missing_directories() {
    let (dir, tet, bytes) = source();
    let [spill, ..] = output_queries("new/deeper/x.bin");
    written(run(&spill, Some(&tet), &bytes, None).unwrap());
    let out = dir.path().join("new").join("deeper").join("x.bin");
    assert_eq!(fs::read(out).unwrap(), le_row_major_2x3_f32_one_to_six());
}

#[test]
fn parent_steps_after_missing_directory_stay_inside_root() {
    let (dir, tet, bytes) = source();
    let policy = SpillPathAllowlist::default_for_tet(&tet, []).unwrap();
    let name = dir.path().file_name().unwrap().to_str().unwrap();
    let escape = format!("missing/../../{name}-escape/x.bin");
    assert!(policy.validate(Path::new(&escape)).is_err());
    assert!(!dir.path().join("missing").exists());
    assert!(!dir.path().with_file_name(format!("{name}-escape")).exists());

    for q in output_queries("missing/../data.tet") {
        assert_rejected(&q, &tet, &bytes, "source");
    }
    assert!(!dir.path().join("missing").exists());
}

#[test]
fn package_default_outputs_land_beside_package() {
    let dir = tempfile::tempdir().unwrap();
    let pkg = package(dir.path(), "demo.tet.d");
    let packed = pkg.packed_tet_path(2);
    let before = listing(&pkg.generation_dir(2));
    let bytes = fs::read(&packed).unwrap();
    let home = fs::canonicalize(dir.path()).unwrap();

    let sidecar = written(run(AUTO_SIDECAR, Some(&packed), &bytes, None).unwrap());
    assert_eq!(sidecar, home.join("demo.zscore.tet"));
    let [spill, ..] = output_queries("out.bin");
    assert_eq!(
        written(run(&spill, Some(&packed), &bytes, None).unwrap()),
        home.join("out.bin")
    );
    // Embedders may pass the package root itself.
    assert_eq!(
        written(run(&spill, Some(pkg.root()), &bytes, None).unwrap()),
        home.join("out.bin")
    );
    assert_eq!(listing(&pkg.generation_dir(2)), before);
}

#[test]
fn output_cannot_land_in_sealed_generation() {
    let dir = tempfile::tempdir().unwrap();
    let pkg = package(dir.path(), "demo.tet.d");
    let other = package(dir.path(), "other.tet.d");
    let packed = pkg.packed_tet_path(2);
    let bytes = fs::read(&packed).unwrap();
    let targets = [
        packed.clone(),
        pkg.manifest_path(2),
        pkg.generation_dir(2).join("new.bin"),
        pkg.generation_dir(2).join("sub").join("new.bin"),
        pkg.packed_tet_path(1),
        pkg.root().join("CURRENT"),
        other.packed_tet_path(2),
    ];
    let before = [
        listing(&pkg.generation_dir(2)),
        listing(&other.generation_dir(2)),
    ];
    for target in &targets {
        for q in output_queries(target.to_str().unwrap()) {
            assert!(run(&q, Some(&packed), &bytes, None).is_err(), "{q}");
            assert!(run(&q, Some(pkg.root()), &bytes, None).is_err(), "{q}");
        }
    }
    // A custom allowlist rooted in the generation does not unlock it.
    let gen_dir = pkg.generation_dir(2);
    let custom = SpillPathAllowlist::from_roots(gen_dir.clone(), [gen_dir]);
    assert!(run(AUTO_SIDECAR, Some(&packed), &bytes, Some(&custom)).is_err());
    assert_eq!(
        [
            listing(&pkg.generation_dir(2)),
            listing(&other.generation_dir(2))
        ],
        before
    );
}

#[cfg(unix)]
mod symlinks {
    use std::os::unix::fs::symlink;

    use super::*;

    #[test]
    fn symlinked_target_is_rejected() {
        let (dir, tet, bytes) = source();
        let outside = tempfile::tempdir().unwrap();
        let victim = outside.path().join("notes.txt");
        fs::write(&victim, b"keep").unwrap();
        let missing = outside.path().join("created.txt");
        symlink(&victim, dir.path().join("link.bin")).unwrap();
        symlink(&missing, dir.path().join("dangling.bin")).unwrap();
        for target in ["link.bin", "dangling.bin"] {
            for q in output_queries(target) {
                assert_rejected(&q, &tet, &bytes, "symlink");
            }
        }
        assert_eq!(fs::read(&victim).unwrap(), b"keep");
        assert!(!missing.exists());
    }

    #[test]
    fn symlinked_parent_cannot_escape() {
        let (dir, tet, _) = source();
        let outside = tempfile::tempdir().unwrap();
        symlink(outside.path(), dir.path().join("link")).unwrap();
        symlink(outside.path().join("gone"), dir.path().join("dangling")).unwrap();
        let policy = SpillPathAllowlist::default_for_tet(&tet, []).unwrap();
        for target in [
            "link/new/x.bin",
            "missing/../link/new/x.bin",
            "dangling/x.bin",
        ] {
            assert!(policy.validate(Path::new(target)).is_err(), "{target}");
        }
        assert_eq!(fs::read_dir(outside.path()).unwrap().count(), 0);
        assert!(!dir.path().join("missing").exists());
    }

    #[test]
    fn symlinked_source_is_protected() {
        let (dir, tet, bytes) = source();
        let link = dir.path().join("link.tet");
        symlink(&tet, &link).unwrap();
        for target in ["link.tet", "data.tet"] {
            for q in output_queries(target) {
                assert!(run(&q, Some(&link), &bytes, None).is_err(), "{q}");
            }
        }
        assert_eq!(fs::read(&tet).unwrap(), bytes);
        assert!(fs::symlink_metadata(&link).unwrap().is_symlink());
    }

    #[test]
    fn writers_refuse_symlink_swapped_in_after_validation() {
        use crate::query::dispatch::spill_full_selection;
        use crate::query::engine::spill_policy::publish_output_file;
        use crate::query::plan_read_for_document;
        use crate::utils::dtype::ElementDtype;

        let (dir, _tet, bytes) = source();
        let victim = dir.path().join("victim");
        fs::write(&victim, b"keep").unwrap();
        let link = dir.path().join("link.bin");
        symlink(&victim, &link).unwrap();
        let doc = parse_query_json(r#"{"dataset":"a"}"#).unwrap();

        let plan = plan_read_for_document(&doc, &bytes).unwrap().read_plan;
        assert!(spill_full_selection(&bytes, &plan, &link, ElementDtype::F32).is_err());

        let int_tet = dir.path().join("int.tet");
        write_multichunk_2x3_i32_tiles(&int_tet, "a");
        let int_bytes = fs::read(int_tet).unwrap();
        let plan = plan_read_for_document(&doc, &int_bytes).unwrap().read_plan;
        assert!(spill_full_selection(&int_bytes, &plan, &link, ElementDtype::I32).is_err());

        let draft = dir.path().join("draft");
        fs::write(&draft, b"draft").unwrap();
        assert!(publish_output_file(&draft, &link).is_err());
        assert_eq!(fs::read(&victim).unwrap(), b"keep");
    }
}

#[test]
fn integer_spill_replaces_existing_output() {
    let dir = tempfile::tempdir().unwrap();
    let tet = dir.path().join("int.tet");
    write_multichunk_2x3_i32_tiles(&tet, "a");
    let bytes = fs::read(&tet).unwrap();
    let out = dir.path().join("out.bin");
    fs::write(&out, [0xAB; 100]).unwrap();
    let [spill, ..] = output_queries("out.bin");
    written(run(&spill, Some(&tet), &bytes, None).unwrap());
    assert_eq!(fs::read(out).unwrap().len(), 24);
}
