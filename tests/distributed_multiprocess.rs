//! Localhost N-process distributed fold + dense materialize (THI-618 / THI-617).

use std::path::PathBuf;

use tetration::catalog::{CoordAxisV1, TetDatasetWrite, TetWriterSession};
use tetration::layout::mmap_file_read;
use tetration::query::distributed::{
    MultiprocessDenseOpts, MultiprocessFoldOpts, ShardPartition,
    execute_sharded_scalar_fold_multiprocess, execute_sharded_tier_c_multiprocess,
};
use tetration::query::{
    SpillPathAllowlist, parse_query_json, plan_query_with_tet_mmap_ex, plan_read_for_document,
    validate_query,
};

fn tet_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_tet"))
}

fn write_tiny_f32(path: &std::path::Path) {
    let shape = [2u64, 3];
    let chunk = [2u64, 2];
    let mut data = vec![0u8; 24];
    for (slot, n) in data.as_chunks_mut::<4>().0.iter_mut().zip(1_u8..=6) {
        slot.copy_from_slice(&f32::from(n).to_le_bytes());
    }
    let mut session = TetWriterSession::create(path);
    session
        .push_dataset(TetDatasetWrite::f32_row_major("a", &shape, &chunk, data).expect("dataset"))
        .expect("push");
    session.commit().expect("commit");
}

#[test]
fn multiprocess_sum_matches_monolithic() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("mp_sum.tet");
    write_tiny_f32(&path);

    let doc = parse_query_json(r#"{"dataset":"a","sum":[]}"#).unwrap();
    validate_query(&doc).unwrap();
    let mmap = mmap_file_read(&path).unwrap();
    let mono = plan_query_with_tet_mmap_ex(&doc, None, &mmap, Some(0), None).unwrap();
    let mono_sum = mono.execution.as_ref().unwrap().operation_sum.unwrap();
    let plan = mono.read_plan.as_ref().unwrap();
    let op = doc.operation.as_ref().unwrap();
    let worker_bin = tet_bin();

    let mp = execute_sharded_scalar_fold_multiprocess(MultiprocessFoldOpts {
        tet_path: &path,
        plan,
        doc: &doc,
        op,
        n_shards: 3,
        partition: ShardPartition::ContiguousRanges,
        write: None,
        worker_bin: &worker_bin,
    })
    .unwrap();
    assert!(
        (mp.operation_sum.unwrap() - mono_sum).abs() < 1e-9,
        "multiprocess sum {} != mono {}",
        mp.operation_sum.unwrap(),
        mono_sum
    );
}

#[test]
fn multiprocess_median_matches_monolithic() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("mp_median.tet");
    write_tiny_f32(&path);

    let doc = parse_query_json(r#"{"dataset":"a","median":[]}"#).unwrap();
    validate_query(&doc).unwrap();
    let mmap = mmap_file_read(&path).unwrap();
    let policy = SpillPathAllowlist::default_for_tet(&path, std::iter::empty::<PathBuf>()).unwrap();
    let tet = path.to_str().unwrap();
    let mono = plan_query_with_tet_mmap_ex(&doc, Some(tet), &mmap, Some(0), Some(&policy)).unwrap();
    let want = mono.execution.as_ref().unwrap().operation_median.unwrap();
    let plan = mono.read_plan.as_ref().unwrap();
    let op = doc.operation.as_ref().unwrap();
    let worker_bin = tet_bin();

    let mp = execute_sharded_tier_c_multiprocess(
        MultiprocessDenseOpts {
            tet_path: &path,
            plan,
            doc: &doc,
            n_shards: 3,
            partition: ShardPartition::ContiguousRanges,
            write: None,
            worker_bin: &worker_bin,
        },
        op,
    )
    .unwrap();
    assert!(
        (mp.operation_median.unwrap() - want).abs() < 1e-9,
        "multiprocess median {} != mono {want}",
        mp.operation_median.unwrap()
    );
}

#[test]
fn multiprocess_tier_c_honors_group_by() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("mp_group.tet");
    let data = [1.0f32, 3.0, 10.0, 20.0, 5.0, 7.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let mut w = TetDatasetWrite::f32_row_major("a", &[3, 2], &[1, 2], data).unwrap();
    w.dim_names = Some(vec!["row".into(), "col".into()]);
    let labels = ["x", "y", "x"].map(String::from).to_vec();
    w.coords = Some([("row".to_owned(), CoordAxisV1 { labels })].into());
    let mut session = TetWriterSession::create(&path);
    session.push_dataset(w).unwrap();
    session.commit().unwrap();

    let mmap = mmap_file_read(&path).unwrap();
    let policy = SpillPathAllowlist::default_for_tet(&path, std::iter::empty::<PathBuf>()).unwrap();
    let worker_bin = tet_bin();
    for (body, groups) in [
        (r#""median":[],"group_by":["0"]"#, 3),
        (r#""median":[],"group_by":["col"]"#, 2),
        (r#""quantile":{"q":0.25},"group_by":["row"]"#, 3),
        (
            r#""median":[],"group_by":{"by":"labels","axes":["row"]}"#,
            2,
        ),
    ] {
        let doc = parse_query_json(&format!(r#"{{"dataset":"a",{body}}}"#)).unwrap();
        validate_query(&doc).unwrap();
        let mono = plan_query_with_tet_mmap_ex(&doc, path.to_str(), &mmap, Some(0), Some(&policy))
            .unwrap();
        let want = mono.execution.as_ref().unwrap();
        assert_eq!(want.group_count, Some(groups), "{body}");
        // A plan built without the label remap must still group correctly.
        let planned = plan_read_for_document(&doc, &mmap).unwrap();
        let mp = execute_sharded_tier_c_multiprocess(
            MultiprocessDenseOpts {
                tet_path: &path,
                plan: &planned.read_plan,
                doc: &doc,
                n_shards: 2,
                partition: ShardPartition::ContiguousRanges,
                write: None,
                worker_bin: &worker_bin,
            },
            doc.operation.as_ref().unwrap(),
        )
        .unwrap();
        assert_eq!(mp.operation_median, None, "{body}");
        assert_eq!(
            mp.operation_reduced_shape, want.operation_reduced_shape,
            "{body}"
        );
        assert_eq!(
            mp.operation_reduced_median, want.operation_reduced_median,
            "{body}"
        );
        assert_eq!(
            mp.operation_reduced_quantile, want.operation_reduced_quantile,
            "{body}"
        );
        assert_eq!(mp.group_count, want.group_count, "{body}");
    }
}

#[test]
fn multiprocess_arg_index_without_cells_is_null() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("mp_arg.tet");
    write_tiny_f32(&path);
    let mmap = mmap_file_read(&path).unwrap();
    let worker_bin = tet_bin();
    for op_key in ["arg_min", "arg_max"] {
        let doc = parse_query_json(&format!(
            r#"{{"dataset":"a","filter":{{"gt":100}},"{op_key}":[]}}"#
        ))
        .unwrap();
        validate_query(&doc).unwrap();
        let mono = plan_query_with_tet_mmap_ex(&doc, None, &mmap, Some(0), None).unwrap();
        let mp = execute_sharded_scalar_fold_multiprocess(MultiprocessFoldOpts {
            tet_path: &path,
            plan: mono.read_plan.as_ref().unwrap(),
            doc: &doc,
            op: doc.operation.as_ref().unwrap(),
            n_shards: 3,
            partition: ShardPartition::ContiguousRanges,
            write: None,
            worker_bin: &worker_bin,
        })
        .unwrap();
        let want = mono.execution.unwrap();
        assert_eq!(mp.operation_argmin_index, want.operation_argmin_index);
        assert_eq!(mp.operation_argmax_index, want.operation_argmax_index);
        let got = mp.operation_argmin_index.or(mp.operation_argmax_index);
        assert_eq!(got, Some(None), "{op_key}");
    }
}
