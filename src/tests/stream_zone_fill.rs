//! Streaming session writes must count fill cells as nulls in zone maps (THI-904).

use std::path::Path;

use crate::catalog::{
    DATASET_DTYPE_TAG_V1, EMBEDDED_STANDALONE_GENERATION, GenerationZoneMaps,
    STANDALONE_PACKED_SHA256_PLACEHOLDER, TetDatasetStreamSpec, TetDatasetWrite, TetWriterSession,
    embed_indexes_in_tet, embed_indexes_in_tet_with_zones, read_embedded_zone_maps_bytes,
    zone_maps_for_packed,
};
use crate::layout::{SUPERBLOCK_V1_LEN, SuperblockV1};
use crate::query::{parse_query_json, plan_query_with_tet_mmap};

const VALUES: [f32; 6] = [-999.0, 5.0, 6.0, 7.0, -999.0, -999.0];

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn write_streamed(path: &Path, jobs: usize) {
    let mut session = TetWriterSession::create(path);
    let mut spec = TetDatasetStreamSpec::f32_row_major("temp", &[6], &[2]).unwrap();
    spec.attrs.insert("_FillValue".into(), "-999".into());
    session.push_dataset_streaming(spec).unwrap();
    // An in-memory dataset in the same commit goes through the same writer.
    let ints: Vec<u8> = [9i32, 1, 2, 3]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let mem = TetDatasetWrite::row_major("ints", DATASET_DTYPE_TAG_V1.i32, &[4], &[2], ints)
        .unwrap()
        .with_attr("missing_value", "9");
    session.push_dataset(mem).unwrap();
    session
        .commit_with_fill(jobs, |job, buf| {
            let at = job.chunk_coord[0] as usize * 2;
            buf.copy_from_slice(&f32_bytes(&VALUES[at..at + 2]));
            Ok(())
        })
        .unwrap();
}

fn embedded(bytes: &[u8]) -> GenerationZoneMaps {
    let sb = SuperblockV1::from_bytes(bytes[..SUPERBLOCK_V1_LEN].try_into().unwrap()).unwrap();
    let json = read_embedded_zone_maps_bytes(bytes, sb.flags)
        .unwrap()
        .expect("zone spill");
    serde_json::from_slice(&json).unwrap()
}

fn count(path: &Path, dataset: &str, filter: &str) -> usize {
    let bytes = std::fs::read(path).unwrap();
    let doc = parse_query_json(&format!(
        r#"{{"dataset":"{dataset}","filter":{{{filter}}},"count":[]}}"#
    ))
    .unwrap();
    let resp = plan_query_with_tet_mmap(&doc, path.to_str(), &bytes, Some(0)).unwrap();
    resp.execution.unwrap().operation_element_count.unwrap()
}

#[test]
fn streamed_zones_honor_fill_values() {
    for jobs in [1, 3] {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("s.tet");
        write_streamed(&path, jobs);
        assert_eq!(count(&path, "temp", r#""is_null":true"#), 3);
        assert_eq!(count(&path, "temp", r#""ne":-999"#), 6);
        assert_eq!(count(&path, "ints", r#""is_null":true"#), 1);

        let bytes = std::fs::read(&path).unwrap();
        let fresh = zone_maps_for_packed(
            &bytes,
            EMBEDDED_STANDALONE_GENERATION,
            STANDALONE_PACKED_SHA256_PLACEHOLDER,
        )
        .unwrap();
        assert_eq!(embedded(&bytes), fresh);
    }
}

#[test]
fn reindexing_repairs_zones_written_without_fill() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("old.tet");
    write_streamed(&path, 1);
    let bytes = std::fs::read(&path).unwrap();
    // Simulate the old writer: the first chunk has no nulls and the fill as its minimum.
    let mut stale = embedded(&bytes).chunks;
    let first = stale
        .iter_mut()
        .find(|z| z.dataset_id == 0 && z.chunk_index == [0])
        .unwrap();
    first.null_count = 0;
    first.min_le = Some(crate::catalog::zone::hex_le(&(-999.0f32).to_le_bytes()));
    embed_indexes_in_tet_with_zones(&path, EMBEDDED_STANDALONE_GENERATION, Some(stale), None)
        .unwrap();
    assert_eq!(count(&path, "temp", r#""is_null":true"#), 2);

    embed_indexes_in_tet(&path, EMBEDDED_STANDALONE_GENERATION).unwrap();
    assert_eq!(count(&path, "temp", r#""is_null":true"#), 3);
}
