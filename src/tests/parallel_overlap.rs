//! Parallel scatter and fold paths reject plans whose chunks would share output cells.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::float_cmp
)]

use crate::catalog::{CHUNK_PAYLOAD_CODEC_V1, RawArrayWrite, write_raw_array_file};
use crate::query::dispatch::{materialize_for_execution, partial_fold, scalar_fold};
use crate::query::fold::fold_policy::{FoldIoPolicy, IoRegime};
use crate::query::fold::reduction::ReductionKind as K;
use crate::query::materialize::parallel::{
    materialize_read_plan_f32_le_into_parallel, materialize_read_plan_f32_le_parallel,
};
use crate::query::types::{CellPredicate, ValueCompareOp, ValueFilter, ValuePredicate};
use crate::query::{ReadPlan, parse_query_json, plan_query_with_tet_mmap};
use crate::utils::dtype::ElementDtype as D;

const DTYPES: [D; 10] = [
    D::F16,
    D::F32,
    D::F64,
    D::I16,
    D::I32,
    D::I64,
    D::U8,
    D::U16,
    D::U32,
    D::U64,
];

const PARALLEL: FoldIoPolicy = FoldIoPolicy {
    parallel: true,
    io_regime: IoRegime::InCore,
    sequential_io: false,
    fold_workers: Some(4),
    linear_scan: false,
};

fn encode(dt: D, v: u8) -> Vec<u8> {
    match dt {
        D::F16 => half::f16::from_f32(f32::from(v))
            .to_bits()
            .to_le_bytes()
            .to_vec(),
        D::F32 => f32::from(v).to_le_bytes().to_vec(),
        D::F64 => f64::from(v).to_le_bytes().to_vec(),
        D::I16 => i16::from(v).to_le_bytes().to_vec(),
        D::I32 => i32::from(v).to_le_bytes().to_vec(),
        D::I64 => i64::from(v).to_le_bytes().to_vec(),
        D::U8 => vec![v],
        D::U16 => u16::from(v).to_le_bytes().to_vec(),
        D::U32 => u32::from(v).to_le_bytes().to_vec(),
        D::U64 => u64::from(v).to_le_bytes().to_vec(),
    }
}

fn fixture(dt: D, shape: &[u64], chunk: &[u64]) -> (Vec<u8>, ReadPlan) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("p.tet");
    let n: u64 = shape.iter().product();
    let raw: Vec<u8> = (0..n)
        .flat_map(|i| encode(dt, (i % 100) as u8 + 1))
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
    let bytes = std::fs::read(&path).unwrap();
    let doc = parse_query_json(r#"{"dataset":"a"}"#).unwrap();
    let plan = plan_query_with_tet_mmap(&doc, None, &bytes, None)
        .unwrap()
        .read_plan
        .unwrap();
    (bytes, plan)
}

fn with_duplicate(plan: &ReadPlan) -> ReadPlan {
    let mut dup = plan.clone();
    dup.chunks.push(plan.chunks[0].clone());
    dup
}

fn assert_overlap<T>(res: Result<T, crate::query::TetError>) {
    let err = res.err().expect("overlapping chunks must be rejected");
    assert!(err.to_string().contains("overlap"), "{err}");
}

#[test]
fn parallel_materialize_rejects_duplicate_chunks_for_every_dtype() {
    for dt in DTYPES {
        let (bytes, plan) = fixture(dt, &[6, 6], &[2, 3]);
        assert!(materialize_for_execution(&bytes, &plan, None, dt).is_ok());
        assert_overlap(materialize_for_execution(
            &bytes,
            &with_duplicate(&plan),
            None,
            dt,
        ));
    }
}

#[test]
fn duplicate_is_found_when_chunks_are_out_of_order() {
    let (bytes, mut plan) = fixture(D::F32, &[6, 6], &[2, 3]);
    plan.chunks.reverse();
    let (out, _, _) = materialize_read_plan_f32_le_parallel(&bytes, &plan, None).unwrap();
    assert_eq!(out, (1..=36).map(|i| i as f32).collect::<Vec<_>>());
    plan.chunks.insert(3, plan.chunks[0].clone());
    assert_overlap(materialize_read_plan_f32_le_parallel(&bytes, &plan, None));
}

#[test]
fn rejected_plan_leaves_destination_untouched() {
    let (bytes, plan) = fixture(D::F32, &[6, 6], &[2, 3]);
    let mut dup = with_duplicate(&plan);
    let mut dst = vec![-7.0f32; 36];
    assert_overlap(materialize_read_plan_f32_le_into_parallel(
        &bytes, &dup, None, &mut dst,
    ));
    assert!(dst.iter().all(|&v| v == -7.0));

    let filter = ValueFilter {
        predicates: vec![ValuePredicate::Compare {
            op: ValueCompareOp::Gt,
            value: 0.0,
        }],
    };
    dup.cell_filter = Some(CellPredicate::from_filter(&filter, None));
    assert_overlap(materialize_read_plan_f32_le_into_parallel(
        &bytes, &dup, None, &mut dst,
    ));
    assert!(dst.iter().all(|&v| v == -7.0));
}

#[test]
fn parallel_materialize_rejects_undersized_logical_shape() {
    // Distinct tiles, but the dense path would run each tile past its logical row.
    let (bytes, mut plan) = fixture(D::F32, &[2, 4], &[1, 4]);
    plan.logical_selection_shape = vec![2, 2];
    assert!(materialize_read_plan_f32_le_parallel(&bytes, &plan, None).is_err());
}

#[test]
fn parallel_fold_previews_reject_duplicate_chunks() {
    for dt in DTYPES {
        let (bytes, plan) = fixture(dt, &[6, 6], &[2, 3]);
        let dup = with_duplicate(&plan);
        for op in [K::Sum, K::ArgMax] {
            assert!(scalar_fold(&bytes, &plan, 20, op, dt, &PARALLEL, None).is_ok());
            assert_overlap(scalar_fold(&bytes, &dup, 20, op, dt, &PARALLEL, None));
            if matches!(dt, D::F32 | D::F64) {
                let axes = ["1".to_string()];
                assert_overlap(partial_fold(&bytes, &dup, 20, op, &axes, dt, &PARALLEL));
            }
        }
    }
}
