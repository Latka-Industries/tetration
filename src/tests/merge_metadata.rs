//! Footer metadata survives multi-part merge and publish (THI-901).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use crate::catalog::{
    CatalogError, CoordAxisV1, DATASET_DTYPE_TAG_V1, DatasetMetadataV1, FileMetadataV1,
    FooterBlobV1, MemoryStore, MetadataLimitsV1, RawArrayWrite, ReadAt, SECONDARY_INDEX_FILE,
    TetFileSummaryV1, TetMetadataV1, TetPackage, ZONE_MAPS_FILE, append_convert_history,
    coord_label_postings, dry_run_publish_parts, embed_indexes_in_tet, ingest_tet_file,
    merge_tet_files, packed_tet_key, publish_parts, publish_staged_parts,
    read_secondary_index_file, read_tet_summary_v1, read_zone_maps_file, sorted_axis_ranges,
    stage_part, write_footer_blob, write_multi_raw_array_file,
};
use crate::query::{ExecuteQueryOptions, execute_query_document, parse_query_json};

fn attrs(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
    pairs
        .iter()
        .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
        .collect()
}

fn coords(axis: &str, labels: &[&str]) -> BTreeMap<String, CoordAxisV1> {
    let labels = labels.iter().map(|l| (*l).to_owned()).collect();
    BTreeMap::from([(axis.to_owned(), CoordAxisV1 { labels })])
}

fn with_attr(key: &str, value: &str) -> DatasetMetadataV1 {
    DatasetMetadataV1 {
        attrs: attrs(&[(key, value)]),
        ..DatasetMetadataV1::default()
    }
}

fn one(name: &str, meta: DatasetMetadataV1) -> TetMetadataV1 {
    TetMetadataV1 {
        file: None,
        datasets: BTreeMap::from([(name.to_owned(), meta)]),
    }
}

fn set_metadata(path: &Path, meta: TetMetadataV1) {
    write_footer_blob(
        path,
        &FooterBlobV1 {
            history: Vec::new(),
            metadata: Some(meta),
            metadata_ref: None,
        },
    )
    .unwrap();
}

/// Write `f32` datasets `[5, 4]` named in `names`, plus `meta`.
fn write_file(dir: &Path, file: &str, names: &[&str], meta: TetMetadataV1) -> PathBuf {
    let path = dir.join(file);
    let data: Vec<u8> = [5.0f32, 4.0].iter().flat_map(|v| v.to_le_bytes()).collect();
    let specs: Vec<RawArrayWrite<'_>> = names
        .iter()
        .map(|name| {
            RawArrayWrite::from_tensor(name, DATASET_DTYPE_TAG_V1.f32, &[2], &[2], 0, &data, None)
        })
        .collect();
    write_multi_raw_array_file(&path, &specs).unwrap();
    set_metadata(&path, meta);
    path
}

fn summary(path: &Path) -> TetFileSummaryV1 {
    read_tet_summary_v1(&fs::read(path).unwrap()).unwrap()
}

fn stage(dir: &Path, files: &[&Path]) -> (TetPackage, Vec<String>) {
    let pkg = TetPackage::create(dir.join("p.tet.d")).unwrap();
    let ids: Vec<String> = (0..files.len()).map(|i| format!("p{i}")).collect();
    for (file, id) in files.iter().zip(&ids) {
        ingest_tet_file(&pkg, file, id.as_str(), id.as_str()).unwrap();
    }
    (pkg, ids)
}

fn described() -> DatasetMetadataV1 {
    DatasetMetadataV1 {
        attrs: attrs(&[("_FillValue", "5"), ("units", "K")]),
        dim_names: Some(vec!["t".to_owned()]),
        coords: Some(coords("t", &["10", "20"])),
    }
}

#[test]
fn multi_part_publish_keeps_metadata_for_queries_and_indexes() {
    let dir = tempfile::tempdir().unwrap();
    let csv = dir.path().join("a.csv");
    fs::write(&csv, "group\ncontrol\ntreated\n").unwrap();
    let a = dir.path().join("a.tet");
    crate::convert::convert_to_tet(&csv, &a).unwrap();
    let b = write_file(dir.path(), "b.tet", &["temp"], one("temp", described()));

    let (pkg, ids) = stage(dir.path(), &[&a, &b]);
    publish_parts(&pkg, 1, &ids).unwrap();
    let packed = pkg.packed_tet_path(1);
    let merged = summary(&packed);

    let categories = &summary(&a).metadata.datasets["group"];
    assert!(categories.attrs.contains_key("tetration_categories"));
    assert_eq!(merged.metadata.datasets.get("group"), Some(categories));
    assert_eq!(merged.metadata.datasets.get("temp"), Some(&described()));

    let generation = pkg.generation_dir(1);
    let zones = read_zone_maps_file(&generation.join(ZONE_MAPS_FILE)).unwrap();
    let temp_zone = zones.chunks.iter().find(|c| c.dataset_id == 1).unwrap();
    assert_eq!(temp_zone.null_count, 1);
    let index = read_secondary_index_file(&generation.join(SECONDARY_INDEX_FILE)).unwrap();
    assert_eq!(sorted_axis_ranges(&index).len(), 1);
    assert_eq!(coord_label_postings(&index).len(), 1);

    let doc = parse_query_json(r#"{"dataset":"temp","filter":{"ge":0},"sum":[]}"#).unwrap();
    let resp = execute_query_document(
        &doc,
        &packed,
        &fs::read(&packed).unwrap(),
        ExecuteQueryOptions::execute_no_preview(),
        None,
    )
    .unwrap();
    assert_eq!(resp.execution.unwrap().operation_sum, Some(4.0));
}

fn merge(dir: &Path, files: &[&Path]) -> Result<TetFileSummaryV1, CatalogError> {
    let dest = dir.join("merged.tet");
    merge_tet_files(&dest, files)?;
    Ok(summary(&dest))
}

fn conflict_field(err: CatalogError) -> String {
    match err {
        CatalogError::MetadataConflict(c) => c.field,
        other => panic!("expected MetadataConflict, got {other:?}"),
    }
}

#[test]
fn shared_dataset_unions_compatible_metadata() {
    let dir = tempfile::tempdir().unwrap();
    let d = dir.path();
    let mut partial = with_attr("units", "K");
    partial.dim_names = Some(vec!["t".to_owned()]);
    let bare = write_file(d, "bare.tet", &["temp"], TetMetadataV1::default());
    let a = write_file(d, "a.tet", &["temp"], one("temp", partial));
    let b = write_file(d, "b.tet", &["temp"], one("temp", described()));
    for order in [[&bare, &a, &b], [&b, &a, &bare]] {
        let order: Vec<&Path> = order.iter().map(|p| p.as_path()).collect();
        assert_eq!(merge(d, &order).unwrap().metadata, one("temp", described()));
    }
}

#[test]
fn conflicting_metadata_fails_dry_run_and_publish() {
    let dir = tempfile::tempdir().unwrap();
    let d = dir.path();
    let a = write_file(d, "a.tet", &["temp"], one("temp", with_attr("units", "K")));
    let b = write_file(d, "b.tet", &["temp"], one("temp", with_attr("units", "C")));
    let (pkg, ids) = stage(d, &[&a, &b]);

    let dry = dry_run_publish_parts(&pkg, 1, &ids).unwrap_err();
    let real = publish_parts(&pkg, 1, &ids).unwrap_err();
    assert_eq!(dry.to_string(), real.to_string());
    let CatalogError::MetadataConflict(c) = real else {
        panic!("expected MetadataConflict, got {real:?}");
    };
    assert_eq!(c.dataset, "temp");
    assert_eq!(c.field, "attrs.units");
    assert_eq!((c.source_a.as_str(), c.source_b.as_str()), ("p0", "p1"));
    assert_eq!(pkg.current().unwrap(), None);
}

#[test]
fn conflicting_axes_and_aliases_are_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let d = dir.path();
    let a = write_file(d, "a.tet", &["temp"], one("temp", described()));
    let mut other_dims = described();
    other_dims.dim_names = Some(vec!["x".to_owned()]);
    let mut other_coords = described();
    other_coords.coords = Some(coords("t", &["1", "2"]));
    let indexed = DatasetMetadataV1 {
        coords: Some(coords("0", &["1", "2"])),
        ..DatasetMetadataV1::default()
    };
    let cases = [
        (other_dims, "dim_names"),
        (other_coords, "coords.t"),
        (indexed, "coords[axis 0]"),
        (with_attr("missing_value", "9"), "attrs.missing_value"),
    ];
    for (meta, field) in cases {
        let b = write_file(d, "b.tet", &["temp"], one("temp", meta));
        assert_eq!(conflict_field(merge(d, &[&a, &b]).unwrap_err()), field);
        assert_eq!(conflict_field(merge(d, &[&b, &a]).unwrap_err()), field);
    }
    assert!(!d.join("merged.tet").exists());
}

#[test]
fn file_metadata_keeps_only_shared_fields() {
    let dir = tempfile::tempdir().unwrap();
    let d = dir.path();
    let file = |created: &str| FileMetadataV1 {
        tool: Some("tet convert".to_owned()),
        library_version: Some("1.0".to_owned()),
        created_at: Some(created.to_owned()),
    };
    let meta = |created: &str| TetMetadataV1 {
        file: Some(file(created)),
        datasets: BTreeMap::new(),
    };
    let a = write_file(d, "a.tet", &["a"], meta("100"));
    let b = write_file(d, "b.tet", &["b"], meta("100"));
    let c = write_file(d, "c.tet", &["c"], meta("200"));
    append_convert_history(&a, "csv").unwrap();

    let same = merge(d, &[&a, &b]).unwrap();
    assert_eq!(same.metadata.file, Some(file("100")));
    assert!(same.history.is_empty());

    let mixed = merge(d, &[&a, &c]).unwrap().metadata.file.unwrap();
    assert_eq!(mixed.tool.as_deref(), Some("tet convert"));
    assert_eq!(mixed.library_version.as_deref(), Some("1.0"));
    assert_eq!(mixed.created_at, None);

    // A stray entry must not attach to another source's dataset.
    let e = write_file(d, "e.tet", &["e"], one("a", with_attr("units", "K")));
    assert_eq!(
        merge(d, &[&a, &e]).unwrap().metadata,
        TetMetadataV1::default()
    );
}

/// `count` attrs of `len` bytes each.
fn bulky(count: usize, len: usize) -> DatasetMetadataV1 {
    DatasetMetadataV1 {
        attrs: (0..count)
            .map(|i| (format!("k{i:02}"), "v".repeat(len)))
            .collect(),
        ..DatasetMetadataV1::default()
    }
}

fn is_spilled(path: &Path) -> bool {
    fs::read(path)
        .unwrap()
        .windows(14)
        .any(|w| w == b"\"metadata_ref\"")
}

#[test]
fn merged_metadata_spills_and_survives_publish() {
    let dir = tempfile::tempdir().unwrap();
    let d = dir.path();
    let a = write_file(d, "a.tet", &["a"], one("a", bulky(40, 1000)));
    let b = write_file(d, "b.tet", &["b"], one("b", bulky(40, 1000)));
    assert!(!is_spilled(&a));
    let (pkg, ids) = stage(d, &[&a, &b]);
    publish_parts(&pkg, 1, &ids).unwrap();
    let packed = pkg.packed_tet_path(1);
    assert!(is_spilled(&packed));
    assert!(crate::verify::verify_tet_package(pkg.root()).unwrap().ok);

    // Spilled input alongside embedded indexes is read back too.
    let c = write_file(d, "c.tet", &["c"], one("c", with_attr("units", "K")));
    let again = merge(d, &[&packed, &c]).unwrap().metadata;
    assert_eq!(again.datasets.len(), 3);
    assert_eq!(again.datasets["b"], bulky(40, 1000));
}

#[test]
fn metadata_just_under_footer_limit_spills_when_indexing() {
    let dir = tempfile::tempdir().unwrap();
    let mut meta = one("a", bulky(64, 1000));
    let inline_len = |m: &TetMetadataV1| {
        serde_json::to_vec(&FooterBlobV1 {
            history: Vec::new(),
            metadata: Some(m.clone()),
            metadata_ref: None,
        })
        .unwrap()
        .len()
    };
    let target = MetadataLimitsV1::DEFAULT.footer_json_bytes - 10;
    let grow = target - inline_len(&meta);
    meta.dataset_mut("a").dim_names = Some(vec!["d".repeat(grow - r#","dim_names":[""]"#.len())]);
    assert_eq!(inline_len(&meta), target);

    let path = write_file(dir.path(), "edge.tet", &["a"], meta.clone());
    assert!(!is_spilled(&path));
    embed_indexes_in_tet(&path, 1).unwrap();
    assert!(is_spilled(&path));
    assert_eq!(summary(&path).metadata, meta);
}

#[test]
fn merged_metadata_over_limit_is_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let d = dir.path();
    let half = |prefix: &str| {
        let names: Vec<String> = (0..129).map(|i| format!("{prefix}{i}")).collect();
        let meta = TetMetadataV1 {
            file: None,
            datasets: names
                .iter()
                .map(|n| (n.clone(), with_attr("units", "K")))
                .collect(),
        };
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        write_file(d, &format!("{prefix}.tet"), &refs, meta)
    };
    let (a, b) = (half("a"), half("b"));
    let err = merge(d, &[&a, &b]).unwrap_err();
    assert!(err.to_string().contains("metadata_datasets"), "{err}");
    assert!(!d.join("merged.tet").exists());

    let (pkg, ids) = stage(d, &[&a, &b]);
    let dry = dry_run_publish_parts(&pkg, 1, &ids).unwrap_err();
    assert_eq!(dry.to_string(), err.to_string());
}

#[test]
fn store_publish_keeps_metadata_and_names_conflicting_parts() {
    let dir = tempfile::tempdir().unwrap();
    let d = dir.path();
    let store = MemoryStore::new();
    let parts = [
        ("left", "a", "K"),
        ("right", "b", "Pa"),
        ("clash", "a", "C"),
    ];
    for (id, name, units) in parts {
        let path = write_file(d, id, &[name], one(name, with_attr("units", units)));
        stage_part(&store, id, id, &fs::read(path).unwrap()).unwrap();
    }
    let err = publish_staged_parts(&store, 1, &["left".into(), "clash".into()]).unwrap_err();
    assert!(err.to_string().contains("sources=left + clash"), "{err}");

    publish_staged_parts(&store, 1, &["left".into(), "right".into()]).unwrap();
    let packed = read_tet_summary_v1(&store.read_all(&packed_tet_key(1)).unwrap()).unwrap();
    assert_eq!(packed.metadata.datasets["a"], with_attr("units", "K"));
    assert_eq!(packed.metadata.datasets["b"], with_attr("units", "Pa"));
}
