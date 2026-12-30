//! Out-of-core linear scans read the bytes behind the mapping they were given.

use std::path::Path;

use crate::catalog::{TetDatasetWrite, TetFile, TetPackage, TetWriterSession};
use crate::layout::mmap_file_read;
use crate::query::fold::fold_policy::with_out_of_core;
use crate::query::{parse_query_json, plan_query_with_tet_mmap};

fn write_filled(path: &Path, value: f32) {
    let data = value.to_le_bytes().repeat(64);
    let mut session = TetWriterSession::create(path);
    session
        .push_dataset(TetDatasetWrite::f32_row_major("a", &[64], &[16], data).unwrap())
        .unwrap();
    session.commit().unwrap();
}

/// Mean through the out-of-core linear scan.
fn scan_mean(tet_path: &Path, bytes: &[u8]) -> f64 {
    let doc =
        parse_query_json(r#"{"dataset":"a","mean":[],"execution":{"device":"cpu"}}"#).unwrap();
    let response =
        with_out_of_core(|| plan_query_with_tet_mmap(&doc, tet_path.to_str(), bytes, Some(0)))
            .unwrap();
    let ex = response.execution.unwrap();
    assert_eq!(ex.fold_linear_scan, Some(true));
    ex.operation_mean.unwrap()
}

#[test]
fn scan_ignores_a_different_file_at_tet_path() {
    let dir = tempfile::tempdir().unwrap();
    let (one, two) = (dir.path().join("one.tet"), dir.path().join("two.tet"));
    write_filled(&one, 1.0);
    write_filled(&two, 2.0);

    let file = TetFile::open(&one).unwrap();
    assert_eq!(scan_mean(&two, file.mmap()), 1.0);
    // Bytes with no retained handle are scanned directly.
    assert_eq!(scan_mean(&two, &mmap_file_read(&one).unwrap()), 1.0);
    assert_eq!(scan_mean(&two, &std::fs::read(&one).unwrap()), 1.0);
    assert_eq!(scan_mean(&dir.path().join("gone.tet"), file.mmap()), 1.0);
}

// Windows may refuse to replace a mapped file.
#[cfg(unix)]
#[test]
fn scan_survives_rename_over_path() {
    let dir = tempfile::tempdir().unwrap();
    let (path, other) = (dir.path().join("a.tet"), dir.path().join("b.tet"));
    write_filled(&path, 1.0);
    write_filled(&other, 2.0);
    let file = TetFile::open(&path).unwrap();
    std::fs::rename(&other, &path).unwrap();
    assert_eq!(scan_mean(&path, file.mmap()), 1.0);
    assert_eq!(scan_mean(&path, TetFile::open(&path).unwrap().mmap()), 2.0);
}

#[test]
fn scan_accepts_package_directory() {
    let dir = tempfile::tempdir().unwrap();
    let pkg = TetPackage::create(dir.path().join("p.tet.d")).unwrap();
    let src = dir.path().join("src.tet");
    write_filled(&src, 1.0);
    pkg.begin_publish(1).unwrap();
    pkg.seal_generation(1, &src, vec!["p1".into()]).unwrap();
    let pinned = pkg.open_current().unwrap();
    assert_eq!(scan_mean(pkg.root(), pinned.mmap()), 1.0);

    // A newer generation must not retarget the pinned mapping.
    write_filled(&src, 2.0);
    pkg.begin_publish(2).unwrap();
    pkg.seal_generation(2, &src, vec!["p2".into()]).unwrap();
    assert_eq!(scan_mean(pkg.root(), pinned.mmap()), 1.0);
    assert_eq!(scan_mean(pkg.root(), &Vec::from(pinned.mmap())), 1.0);
}

#[test]
fn tet_file_retains_its_handle_for_streaming() {
    use crate::catalog::mapped_files::{mapped_file, read_exact_at};

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("a.tet");
    write_filled(&path, 1.0);
    let file = TetFile::open(&path).unwrap();

    let handle = mapped_file(file.mmap()).expect("retained handle");
    let mut head = [0_u8; 32];
    read_exact_at(&handle, &mut head, 8).unwrap();
    assert_eq!(head, file.mmap()[8..40]);
    assert!(mapped_file(&file.mmap()[..32]).is_none());
    assert!(mapped_file(&mmap_file_read(&path).unwrap()).is_none());

    // Concurrent scans share the handle without disturbing each other.
    std::thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| assert_eq!(scan_mean(&path, file.mmap()), 1.0));
        }
    });
    assert_eq!(std::sync::Arc::strong_count(&handle), 2);
    drop(file);
    assert_eq!(std::sync::Arc::strong_count(&handle), 1);
}

/// Large raw chunks fold through positional reads and must match the mapped path.
#[test]
fn buffered_chunk_fold_matches_mapped_fold() {
    use crate::catalog::{CHUNK_PAYLOAD_CODEC_V1, RawArrayWrite, write_raw_array_file};
    use crate::query::decode::chunk_decode::{BufferedChunk, BufferedFold};
    use crate::query::dispatch::scalar_fold;
    use crate::query::fold::fold_policy::{FoldIoPolicy, IoRegime};
    use crate::query::fold::reduction::ReductionKind as K;
    use crate::utils::dtype::ElementDtype as D;

    // 9 MiB chunks span several parallel pieces; the last chunk is a short remainder.
    let (n, chunk) = (4_800_000_u32, 2_359_296_u64);
    let vals: Vec<f32> = (0..n).map(|i| f32::from((i % 13) as u8)).collect();
    for dt in [D::F32, D::F64] {
        let raw: Vec<u8> = if dt == D::F32 {
            vals.iter().flat_map(|v| v.to_le_bytes()).collect()
        } else {
            vals.iter()
                .flat_map(|&v| f64::from(v).to_le_bytes())
                .collect()
        };
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("big.tet");
        write_raw_array_file(
            &path,
            &RawArrayWrite {
                name: "a",
                dtype: dt.wire_tag(),
                shape: &[u64::from(n)],
                chunk_shape: &[chunk],
                chunk_codec: CHUNK_PAYLOAD_CODEC_V1.raw,
                data: &raw,
                file_execution: None,
            },
        )
        .unwrap();
        let file = TetFile::open(&path).unwrap();
        let plain = std::fs::read(&path).unwrap();
        let doc = parse_query_json(r#"{"dataset":"a"}"#).unwrap();
        let plan = plan_query_with_tet_mmap(&doc, None, &plain, None)
            .unwrap()
            .read_plan
            .unwrap();
        assert!(BufferedFold::open(file.mmap(), &plan, K::Sum).is_some());
        assert!(BufferedFold::open(&plain, &plan, K::Sum).is_none());
        assert!(BufferedFold::open(file.mmap(), &plan, K::Count).is_none());
        let eligible = if dt == D::F32 {
            BufferedChunk::new::<f32>(file.mmap(), &plan, &plan.chunks[2])
        } else {
            BufferedChunk::new::<f64>(file.mmap(), &plan, &plan.chunks[2])
        };
        assert!(eligible.unwrap().is_some());

        for (parallel, linear_scan) in [(false, false), (true, false), (false, true)] {
            if dt == D::F64 && !parallel && !linear_scan {
                continue; // Sequential `f64` folds visit elements one at a time.
            }
            let policy = FoldIoPolicy {
                parallel,
                io_regime: IoRegime::InCore,
                sequential_io: !parallel && !linear_scan,
                fold_workers: None,
                linear_scan,
            };
            for op in [K::Sum, K::Min, K::Max, K::Count, K::NanMean, K::AnyInf] {
                // The preview crosses a read-window boundary.
                let run = |bytes: &[u8]| {
                    let out = scalar_fold(bytes, &plan, 70_000, op, dt, &policy, Some(&path));
                    format!("{:?}", out.unwrap())
                };
                assert!(run(file.mmap()) == run(&plain), "{dt:?} {op:?} {policy:?}");
            }
        }
    }
}

/// Predicates stop reading once decided but still fill the preview and count elements.
#[test]
fn decided_predicates_skip_reads_and_keep_preview() {
    use crate::query::dispatch::scalar_fold;
    use crate::query::fold::fold_policy::{FoldIoPolicy, IoRegime};
    use crate::query::fold::reduction::ReductionKind as K;
    use crate::utils::dtype::ElementDtype as D;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("p.tet");
    let mut vals = vec![1.5f32; 600_000];
    vals[10] = f32::INFINITY;
    vals[20] = f32::NAN;
    let data = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut session = TetWriterSession::create(&path);
    session
        .push_dataset(TetDatasetWrite::f32_row_major("a", &[600_000], &[200_000], data).unwrap())
        .unwrap();
    session.commit().unwrap();
    let file = TetFile::open(&path).unwrap();
    let plain = std::fs::read(&path).unwrap();
    let doc = parse_query_json(r#"{"dataset":"a"}"#).unwrap();
    let plan = plan_query_with_tet_mmap(&doc, None, &plain, None)
        .unwrap()
        .read_plan
        .unwrap();
    for (parallel, linear_scan) in [(false, false), (true, false), (false, true)] {
        let policy = FoldIoPolicy {
            parallel,
            io_regime: IoRegime::InCore,
            sequential_io: !parallel && !linear_scan,
            fold_workers: None,
            linear_scan,
        };
        for op in [K::AnyInf, K::AnyNan, K::AllFinite, K::NanStd] {
            for preview in [0, 300_000] {
                let run = |bytes: &[u8]| {
                    let out = scalar_fold(bytes, &plan, preview, op, D::F32, &policy, Some(&path));
                    format!("{:?}", out.unwrap())
                };
                assert!(run(file.mmap()) == run(&plain), "{op:?} {policy:?}");
            }
        }
    }
}
