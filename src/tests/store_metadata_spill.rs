//! Store-backed reads of footers and metadata spills larger than the 64 KiB tail probe.

use std::sync::Mutex;

use crate::catalog::store::{
    GenerationPin, MemoryStore, ObjectMeta, PublishGeneration, ReadAt, WritePart, packed_tet_key,
    pin_packed_tet, read_tet_summary_at_store,
};
use crate::catalog::{
    CatalogError, DatasetMetadataV1, FooterBlobV1, HistoryEvent, MetadataLimitsV1, TetDatasetWrite,
    TetMetadataV1, TetWriterSession, payload_file_len, read_tet_summary_v1, write_footer_blob,
};
use crate::layout::read_superblock_v1;
use crate::query::{
    ExecuteQueryOptions, execute_query_on_store_pin, parse_query_json, plan_query_with_store,
    plan_query_with_tet_mmap, validate_query,
};

/// Records every range read.
struct RecordingStore {
    inner: MemoryStore,
    reads: Mutex<Vec<(u64, u64)>>,
}

impl ReadAt for RecordingStore {
    fn read_at(&self, key: &str, offset: u64, len: u64) -> Result<Vec<u8>, CatalogError> {
        self.reads.lock().unwrap().push((offset, len));
        self.inner.read_at(key, offset, len)
    }
    fn read_all(&self, key: &str) -> Result<Vec<u8>, CatalogError> {
        self.inner.read_all(key)
    }
    fn object_meta(&self, key: &str) -> Result<Option<ObjectMeta>, CatalogError> {
        self.inner.object_meta(key)
    }
    fn list_prefix(&self, prefix: &str) -> Result<Vec<String>, CatalogError> {
        self.inner.list_prefix(prefix)
    }
}

/// `a` and `b` are small; `pad` keeps a gap between the index and the footer.
fn tet_with_footer(blob: &FooterBlobV1) -> Vec<u8> {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("m.tet");
    let mut session = TetWriterSession::create(&path);
    let small: Vec<u8> = [1.0_f32, 2.0, 3.0, 4.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    for (name, shape, data) in [
        ("a", [2_u64, 2], small.clone()),
        ("pad", [128, 256], vec![0xAB; 32_768 * 4]),
        ("b", [2, 2], small),
    ] {
        session
            .push_dataset(TetDatasetWrite::f32_row_major(name, &shape, &shape, data).unwrap())
            .unwrap();
    }
    session.commit().unwrap();
    write_footer_blob(&path, blob).unwrap();
    std::fs::read(&path).unwrap()
}

fn spilled_blob() -> FooterBlobV1 {
    let meta = DatasetMetadataV1 {
        dim_names: Some(vec!["t".into(), "x".into()]),
        attrs: (0..40)
            .map(|i| (format!("k{i}"), "x".repeat(1000)))
            .collect(),
        ..Default::default()
    };
    FooterBlobV1 {
        history: Vec::new(),
        metadata: Some(TetMetadataV1 {
            datasets: [("a".to_owned(), meta.clone()), ("b".to_owned(), meta)]
                .into_iter()
                .collect(),
            ..Default::default()
        }),
        metadata_ref: None,
    }
}

fn store_with(packed: &[u8]) -> MemoryStore {
    let store = MemoryStore::new();
    store.write_part(&packed_tet_key(1), packed).unwrap();
    store.publish_generation(1, None).unwrap();
    store
}

/// Replace the footer JSON of `packed`, keeping the bytes before `keep`.
fn with_footer_json(packed: &[u8], keep: usize, json: &[u8]) -> Vec<u8> {
    let mut out = packed[..keep].to_vec();
    out.extend_from_slice(json);
    out.extend_from_slice(&(json.len() as u64).to_le_bytes());
    out.extend_from_slice(&1_u32.to_le_bytes());
    out.extend_from_slice(b"THST");
    out
}

#[test]
fn spilled_metadata_matches_local_reads() {
    let packed = tet_with_footer(&spilled_blob());
    assert!(packed.windows(12).any(|w| w == b"metadata_ref"));
    let local = read_tet_summary_v1(&packed).unwrap();
    let store = store_with(&packed);
    let pin = pin_packed_tet(&store, GenerationPin::Current).unwrap();

    let via = read_tet_summary_at_store(&store, &pin.object_key, pin.object_len).unwrap();
    assert_eq!(via.metadata, local.metadata);

    // The named axis resolves only when the spilled metadata was loaded.
    let plan_doc = parse_query_json(r#"{"dataset":"a"}"#).unwrap();
    let planned = plan_query_with_store(&plan_doc, &store, &pin, None).unwrap();
    assert_eq!(planned.read_plan.unwrap().chunk_count, 1);

    let doc = parse_query_json(r#"{"dataset":"a","sum":["t"]}"#).unwrap();
    validate_query(&doc).unwrap();
    let want = plan_query_with_tet_mmap(&doc, None, &packed, Some(0)).unwrap();
    let got = execute_query_on_store_pin(
        &doc,
        &store,
        GenerationPin::Current,
        ExecuteQueryOptions::execute_no_preview(),
    )
    .unwrap();
    let sums = got.execution.unwrap().operation_reduced_sum;
    assert_eq!(sums, Some(vec![4.0, 6.0]));
    assert_eq!(sums, want.execution.unwrap().operation_reduced_sum);
}

#[test]
fn spill_fetch_skips_payload_bytes() {
    let packed = tet_with_footer(&spilled_blob());
    let flags = read_superblock_v1(&packed).unwrap().flags;
    let spill_start = payload_file_len(&packed, flags).unwrap();
    let store = RecordingStore {
        inner: store_with(&packed),
        reads: Mutex::default(),
    };
    read_tet_summary_at_store(&store, &packed_tet_key(1), packed.len() as u64).unwrap();
    let reads = store.reads.lock().unwrap();
    assert!(reads.iter().any(|&(offset, _)| offset == spill_start));
    assert!(reads.iter().all(|&(o, _)| o == 0 || o >= spill_start));
}

#[test]
fn full_size_inline_footer_is_fetched() {
    let mut blob = FooterBlobV1 {
        history: (0..64)
            .map(|_| HistoryEvent::new("op", "s".repeat(900)))
            .collect(),
        ..Default::default()
    };
    blob.history.push(HistoryEvent::new("op", ""));
    let missing =
        MetadataLimitsV1::DEFAULT.footer_json_bytes - serde_json::to_vec(&blob).unwrap().len();
    // Spread the remainder so no single string exceeds its limit.
    let per = missing / 64;
    for ev in &mut blob.history[..64] {
        ev.op.push_str(&"o".repeat(per));
    }
    blob.history[64].source = "s".repeat(missing - per * 64);
    assert_eq!(serde_json::to_vec(&blob).unwrap().len(), 65_536);

    let packed = tet_with_footer(&blob);
    let store = store_with(&packed);
    let via = read_tet_summary_at_store(&store, &packed_tet_key(1), packed.len() as u64).unwrap();
    assert_eq!(via.history, blob.history);
}

#[test]
fn oversized_spill_is_rejected_before_fetching() {
    let packed = tet_with_footer(&spilled_blob());
    let flags = read_superblock_v1(&packed).unwrap().flags;
    let start = usize::try_from(payload_file_len(&packed, flags).unwrap()).unwrap();
    let len = MetadataLimitsV1::DEFAULT.metadata_blob_bytes + 1;
    let mut padded = packed[..start].to_vec();
    padded.resize(start + len, b' ');
    let json = format!(r#"{{"history":[],"metadata_ref":{{"offset":{start},"len":{len}}}}}"#);
    let bad = with_footer_json(&padded, padded.len(), json.as_bytes());

    let store = RecordingStore {
        inner: store_with(&bad),
        reads: Mutex::default(),
    };
    let err = read_tet_summary_at_store(&store, &packed_tet_key(1), bad.len() as u64).unwrap_err();
    assert!(err.to_string().contains("metadata_blob_bytes"), "{err}");
    assert!(
        store
            .reads
            .lock()
            .unwrap()
            .iter()
            .all(|&(_, n)| n <= 65_536)
    );
}
