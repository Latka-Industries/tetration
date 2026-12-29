//! Coordinate labels in sidecars, `align`, and label selection (THI-906).

use std::collections::BTreeMap;
use std::path::Path;

use crate::catalog::{
    CoordAxisV1, DatasetMetadataV1, TetDatasetWrite, TetWriterSession, read_tet_summary_v1,
};
use crate::query::types::AlignmentResult;
use crate::query::{
    QueryResponse, SpillPathAllowlist, TetError, parse_query_json, plan_query_with_tet_mmap,
    plan_query_with_tet_mmap_ex,
};

type Coords<'a> = &'a [(&'a str, &'a [&'a str])];

fn dataset(name: &str, shape: &[u64], dims: Option<&[&str]>, coords: Coords) -> TetDatasetWrite {
    let n: u64 = shape.iter().product();
    let data = (0..n).flat_map(|i| (i as f32).to_le_bytes()).collect();
    let mut w = TetDatasetWrite::f32_row_major(name, shape, shape, data).unwrap();
    w.dim_names = dims.map(|d| d.iter().map(|&s| s.to_owned()).collect());
    if !coords.is_empty() {
        w.coords = Some(
            coords
                .iter()
                .map(|(k, labels)| {
                    let labels = labels.iter().map(|&s| s.to_owned()).collect();
                    ((*k).to_owned(), CoordAxisV1 { labels })
                })
                .collect(),
        );
    }
    w
}

fn write(path: &Path, sets: Vec<TetDatasetWrite>) {
    let mut s = TetWriterSession::create(path);
    for w in sets {
        s.push_dataset(w).unwrap();
    }
    s.commit().unwrap();
}

fn run(path: &Path, json: &str) -> Result<QueryResponse, TetError> {
    let bytes = std::fs::read(path).unwrap();
    plan_query_with_tet_mmap(&parse_query_json(json).unwrap(), None, &bytes, Some(0))
}

fn sidecar(dir: &Path, w: TetDatasetWrite, selection: &str) -> DatasetMetadataV1 {
    let path = dir.join("in.tet");
    write(&path, vec![w]);
    let doc = parse_query_json(&format!(
        r#"{{"dataset":"a","selection":{selection},"transform":{{"method":"zscore"}},"write":{{"target":"sidecar","path":"out.tet"}}}}"#
    ))
    .unwrap();
    let policy = SpillPathAllowlist::from_roots(dir.to_path_buf(), [dir.to_path_buf()]);
    let bytes = std::fs::read(&path).unwrap();
    plan_query_with_tet_mmap_ex(&doc, path.to_str(), &bytes, Some(0), Some(&policy)).unwrap();
    let out = std::fs::read(dir.join("out.tet")).unwrap();
    read_tet_summary_v1(&out).unwrap().metadata.datasets["a-zscore"].clone()
}

fn labels(meta: &DatasetMetadataV1) -> BTreeMap<String, Vec<String>> {
    meta.coords
        .iter()
        .flatten()
        .map(|(k, c)| (k.clone(), c.labels.clone()))
        .collect()
}

fn expect(coords: Coords) -> BTreeMap<String, Vec<String>> {
    labels(&DatasetMetadataV1 {
        coords: dataset("x", &[1], None, coords).coords,
        ..Default::default()
    })
}

#[test]
fn sidecar_coords_follow_selection() {
    let dir = tempfile::tempdir().unwrap();
    let w = dataset(
        "a",
        &[2, 3],
        Some(&["row", "col"]),
        &[("row", &["r0", "r1"]), ("col", &["x", "y", "z"])],
    );
    let meta = sidecar(dir.path(), w, r#"[{},{"start":1,"stop":3}]"#);
    assert_eq!(
        labels(&meta),
        expect(&[("row", &["r0", "r1"]), ("col", &["y", "z"])])
    );
    let r = run(
        &dir.path().join("out.tet"),
        r#"{"dataset":"a-zscore","selection":[{},{"start_label":"y"}],"count":[]}"#,
    )
    .unwrap();
    assert_eq!(r.execution.unwrap().operation_element_count, Some(4));
}

#[test]
fn sidecar_coords_follow_steps() {
    let dir = tempfile::tempdir().unwrap();
    let w = dataset("a", &[6], None, &[("0", &["a", "b", "c", "d", "e", "f"])]);
    let meta = sidecar(dir.path(), w, r#"[{"start":1,"stop":6,"step":2}]"#);
    assert_eq!(labels(&meta), expect(&[("0", &["b", "d", "f"])]));
}

#[test]
fn sidecar_keeps_length_matched_coords_on_their_axis() {
    let dir = tempfile::tempdir().unwrap();
    let coords: Coords = &[("lat", &["a", "b"]), ("lon", &["w", "x", "y", "z"])];
    let w = dataset("a", &[2, 4], None, coords);
    let meta = sidecar(dir.path(), w.clone(), r#"[{},{"start":1}]"#);
    assert_eq!(
        labels(&meta),
        expect(&[("lat", &["a", "b"]), ("lon", &["x", "y", "z"])])
    );

    // Both axes now have length 2, so names alone would be ambiguous.
    let meta = sidecar(dir.path(), w.clone(), r#"[{},{"stop":2}]"#);
    assert_eq!(meta.coord_axis(0, 2).unwrap().labels, ["a", "b"]);
    assert_eq!(meta.coord_axis(1, 2).unwrap().labels, ["w", "x"]);

    let meta = sidecar(dir.path(), w, r#"[{},{}]"#);
    assert_eq!(labels(&meta), expect(coords));
}

#[test]
fn sliced_sidecar_drops_unmappable_coords() {
    let dir = tempfile::tempdir().unwrap();
    let w = dataset(
        "a",
        &[4, 3],
        None,
        &[("0", &["a", "b"]), ("stray", &["p", "q"])],
    );
    let meta = sidecar(dir.path(), w, r#"[{},{"stop":2}]"#);
    assert!(labels(&meta).is_empty());
}

fn align(a: TetDatasetWrite, b: TetDatasetWrite, axis: &str) -> AlignmentResult {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("al.tet");
    write(&path, vec![a, b]);
    run(
        &path,
        &format!(r#"{{"dataset":"a","align":{{"with":"b","axes":[{axis}]}}}}"#),
    )
    .unwrap()
    .execution
    .unwrap()
    .alignment
    .unwrap()
}

#[test]
fn align_finds_the_same_coords_as_selection() {
    let cases: [(Option<&[&str]>, &str, &str); 3] = [
        (None, "time", "0"),
        (Some(&["time"]), "0", r#""time""#),
        (None, "0", r#""00""#),
    ];
    for (dims, key, axis) in cases {
        let a = dataset("a", &[3], dims, &[(key, &["0", "1", "2"])]);
        let b = dataset("b", &[3], dims, &[(key, &["10", "11", "12"])]);
        let r = align(a.clone(), b, axis);
        assert!(!r.aligned && !r.axes[0].labels_ok, "{key} {axis}");
        let same = dataset("b", &[3], dims, &[(key, &["0", "1", "2"])]);
        assert!(align(a, same, axis).aligned);
    }
}

#[test]
fn label_selection_rejects_mismatched_lengths() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("m.tet");
    write(
        &path,
        vec![dataset("a", &[2], None, &[("0", &["x", "y", "z"])])],
    );
    let err = run(
        &path,
        r#"{"dataset":"a","selection":[{"start_label":"y"}],"count":[]}"#,
    )
    .unwrap_err();
    assert!(err.to_string().contains("length 3, expected 2"), "{err}");
    run(
        &path,
        r#"{"dataset":"a","selection":[{"start":1}],"count":[]}"#,
    )
    .unwrap();
}
