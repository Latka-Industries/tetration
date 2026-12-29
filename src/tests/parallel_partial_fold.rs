//! Parallel per-axis folds keep bounded partial state and agree with the sequential fold.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::float_cmp
)]

use crate::catalog::{CHUNK_PAYLOAD_CODEC_V1, RawArrayWrite, write_raw_array_file};
use crate::query::dispatch::partial_fold;
use crate::query::fold::fold_policy::{FoldIoPolicy, IoRegime};
use crate::query::fold::parallel::partial_state_cells;
use crate::query::fold::reduction::ReductionKind as K;
use crate::query::types::LabelGroupRemap;
use crate::query::{ReadPlan, parse_query_json, plan_query_with_tet_mmap};
use crate::utils::dtype::ElementDtype as D;

const OPS: [K; 12] = [
    K::Sum,
    K::Mean,
    K::Min,
    K::Max,
    K::Count,
    K::Var,
    K::Std,
    K::NanMean,
    K::NanCount,
    K::NullCount { fill: 1.5 },
    K::ArgMin,
    K::ArgMax,
];

fn policy(parallel: bool) -> FoldIoPolicy {
    FoldIoPolicy {
        parallel,
        io_regime: IoRegime::InCore,
        sequential_io: false,
        fold_workers: Some(3),
        linear_scan: false,
    }
}

fn fixture(dt: D, shape: &[u64], chunk: &[u64]) -> Vec<u8> {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("f.tet");
    let n: u64 = shape.iter().product();
    let raw: Vec<u8> = (0..n)
        .flat_map(|i| {
            let v = if i % 17 == 5 {
                f64::NAN
            } else {
                ((i * 7 + i / 3) % 11) as f64 * 0.5
            };
            if dt == D::F32 {
                (v as f32).to_le_bytes().to_vec()
            } else {
                v.to_le_bytes().to_vec()
            }
        })
        .collect();
    write_raw_array_file(
        &path,
        &RawArrayWrite {
            name: "a",
            dtype: dt.wire_tag(),
            shape,
            chunk_shape: chunk,
            chunk_codec: CHUNK_PAYLOAD_CODEC_V1.raw,
            data: &raw,
            file_execution: None,
        },
    )
    .unwrap();
    std::fs::read(&path).unwrap()
}

fn plan(bytes: &[u8], extra: &str) -> ReadPlan {
    let doc = parse_query_json(&format!(r#"{{"dataset":"a"{extra}}}"#)).unwrap();
    plan_query_with_tet_mmap(&doc, None, bytes, None)
        .unwrap()
        .read_plan
        .unwrap()
}

fn axes(a: &[&str]) -> Vec<String> {
    a.iter().map(|s| (*s).to_string()).collect()
}

fn assert_matches_sequential(bytes: &[u8], plan: &ReadPlan, dt: D, ax: &[&str]) {
    let ax = axes(ax);
    for op in OPS {
        let seq = partial_fold(bytes, plan, 16, op, &ax, dt, &policy(false)).unwrap();
        let par = partial_fold(bytes, plan, 16, op, &ax, dt, &policy(true)).unwrap();
        assert_eq!(
            seq.total_bytes_read_from_disk,
            par.total_bytes_read_from_disk
        );
        // Debug output compares every field and treats NaN as equal to NaN.
        assert_eq!(
            format!("{:?}", seq.f32_preview),
            format!("{:?}", par.f32_preview)
        );
        assert_eq!(
            format!("{:?}", seq.f64_preview),
            format!("{:?}", par.f64_preview)
        );
        let (s, p) = (&seq.operation, &par.operation);
        let approx = match op {
            K::Var => Some((&s.reduced_var, &p.reduced_var)),
            K::Std => Some((&s.reduced_std, &p.reduced_std)),
            K::Mean => Some((&s.reduced_mean, &p.reduced_mean)),
            K::NanMean => Some((&s.reduced_nan_mean, &p.reduced_nan_mean)),
            _ => None,
        };
        if let Some((Some(a), Some(b))) = approx {
            assert_eq!(a.len(), b.len());
            for (x, y) in a.iter().zip(b) {
                assert!(
                    (x.is_nan() && y.is_nan()) || (x - y).abs() <= 1e-9 * x.abs().max(1.0),
                    "{op:?} {ax:?}: {x} != {y}"
                );
            }
        } else {
            assert_eq!(format!("{s:?}"), format!("{p:?}"), "{op:?} {ax:?}");
        }
    }
}

#[test]
fn partial_state_follows_touched_cells_and_workers() {
    let bytes = fixture(D::F32, &[2048, 4], &[16, 4]);
    let p = plan(&bytes, "");
    assert_eq!(p.chunks.len(), 128);
    let two = partial_state_cells(&p, &axes(&["1"]), 2).unwrap();
    let four = partial_state_cells(&p, &axes(&["1"]), 4).unwrap();
    // Each chunk reaches 16 of the 2048 output cells.
    assert!(two > 0 && two <= 2 * 4 * 16, "{two}");
    assert_eq!(four, 2 * two);
}

#[test]
fn parallel_partial_fold_matches_sequential() {
    for dt in [D::F32, D::F64] {
        let bytes = fixture(dt, &[9, 10, 7], &[2, 3, 4]);
        let full = plan(&bytes, "");
        let strided = plan(
            &bytes,
            r#","selection":[{"start":1,"stop":9,"step":2},{"start":2,"stop":9},{"start":1,"stop":7,"step":3}]"#,
        );
        let filtered = plan(&bytes, r#","filter":{"gt":1.0}"#);
        for p in [&full, &strided, &filtered] {
            assert_matches_sequential(&bytes, p, dt, &["2"]);
            assert_matches_sequential(&bytes, p, dt, &["0"]);
            assert_matches_sequential(&bytes, p, dt, &["0", "2"]);
        }
        // One output cell per chunk takes the slab path.
        let rows = fixture(dt, &[40, 6], &[1, 3]);
        assert_matches_sequential(&rows, &plan(&rows, ""), dt, &["1"]);
    }
}

#[test]
fn parallel_partial_fold_matches_sequential_with_label_groups() {
    let bytes = fixture(D::F64, &[30, 6], &[4, 3]);
    let mut p = plan(&bytes, "");
    p.label_group_remap = Some(LabelGroupRemap {
        maps: vec![(0..30).map(|i| i % 5).collect()],
        extents: vec![5],
    });
    assert_matches_sequential(&bytes, &p, D::F64, &["1"]);
}
