//! Integer spill export and spilled tier-C statistics work inside the mapping.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]

use std::path::PathBuf;

use crate::catalog::{CHUNK_PAYLOAD_CODEC_V1, RawArrayWrite, write_raw_array_file};
use crate::query::dispatch::spill_full_selection;
use crate::query::engine::budget::ExecutionBudget;
use crate::query::materialize::int::LogicalI32Backing;
use crate::query::materialize::stats::{run_tier_c_in_spill, run_tier_c_operation};
use crate::query::materialize::{MaterializedLogical, materialize_logical_selection};
use crate::query::types::{CellPredicate, LabelGroupRemap, OperationPreviewFields};
use crate::query::{
    Operation, QueryDocument, ReadPlan, SpillPathAllowlist, parse_query_json,
    plan_query_with_tet_mmap,
};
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

fn value(i: u64) -> u8 {
    // Descending with jitter, so a selection reorders the data.
    (100 - (i * 3) % 90 + i % 4) as u8
}

struct Fixture {
    dir: tempfile::TempDir,
    path: PathBuf,
    bytes: Vec<u8>,
    raw: Vec<u8>,
    dt: D,
}

fn doc(extra: &str) -> QueryDocument {
    parse_query_json(&format!(r#"{{"dataset":"a"{extra}}}"#)).unwrap()
}

fn op(extra: &str) -> Operation {
    doc(extra).operation.unwrap()
}

fn budget(bytes: u64) -> ExecutionBudget {
    ExecutionBudget {
        memory_budget_bytes: bytes,
        host_available_ram_bytes: None,
        memory_budget_percent_bps: 0,
    }
}

fn show(f: &OperationPreviewFields) -> String {
    format!("{f:?}")
}

impl Fixture {
    fn new(dt: D) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("s.tet");
        let raw: Vec<u8> = (0..24).flat_map(|i| encode(dt, value(i))).collect();
        write_raw_array_file(
            &path,
            &RawArrayWrite {
                name: "a",
                dtype: dt.wire_tag(),
                shape: &[6, 4],
                chunk_shape: &[4, 3],
                chunk_codec: CHUNK_PAYLOAD_CODEC_V1.raw,
                data: &raw,
                file_execution: None,
            },
        )
        .unwrap();
        let bytes = std::fs::read(&path).unwrap();
        Self {
            dir,
            path,
            bytes,
            raw,
            dt,
        }
    }

    fn plan(&self, extra: &str) -> ReadPlan {
        plan_query_with_tet_mmap(&doc(extra), None, &self.bytes, None)
            .unwrap()
            .read_plan
            .unwrap()
    }

    fn allow(&self) -> SpillPathAllowlist {
        let dir = self.dir.path().to_path_buf();
        SpillPathAllowlist::from_roots(dir.clone(), [dir])
    }

    fn run(&self, plan: &ReadPlan, op: &Operation, spill: bool) -> String {
        let b = budget(if spill { 1 } else { 1 << 30 });
        let m =
            materialize_logical_selection(&self.bytes, plan, &b, &self.allow(), self.dt).unwrap();
        show(&run_tier_c_operation(&m, plan, op).unwrap())
    }
}

const OPS: [&str; 8] = [
    r#","median":[]"#,
    r#","quantile":{"q":0.3}"#,
    r#","histogram":{"bins":5}"#,
    r#","median":[0]"#,
    r#","quantile":{"q":0.7,"axis":1}"#,
    r#","histogram":{"bins":3,"axis":0}"#,
    r#","covariance":0"#,
    r#","correlation":1"#,
];

#[test]
fn integer_spill_writes_row_major_values() {
    for dt in DTYPES.into_iter().filter(|d| d.is_integer()) {
        let fx = Fixture::new(dt);
        let out = fx.dir.path().join("out.bin");
        let plan = fx.plan("");
        spill_full_selection(&fx.bytes, &plan, &out, dt).unwrap();
        assert_eq!(std::fs::read(&out).unwrap(), fx.raw);

        let mut missing = plan.clone();
        missing.chunks.pop();
        let err = spill_full_selection(&fx.bytes, &missing, &out, dt).unwrap_err();
        assert!(err.to_string().contains("unset elements"), "{err}");

        let filter = doc(r#","filter":{"ge":50}"#).filter.unwrap();
        let mut filtered = missing;
        filtered.cell_filter = Some(CellPredicate::from_filter(&filter, Some(7.0)));
        spill_full_selection(&fx.bytes, &filtered, &out, dt).unwrap();
        let want: Vec<u8> = (0..24u64)
            .flat_map(|i| {
                let dropped = i / 4 >= 4 && i % 4 == 3;
                let v = value(i);
                encode(dt, if dropped || v < 50 { 7 } else { v })
            })
            .collect();
        assert_eq!(std::fs::read(&out).unwrap(), want);
    }
}

#[test]
fn spilled_statistics_match_in_memory() {
    for dt in DTYPES {
        let fx = Fixture::new(dt);
        let plan = fx.plan("");
        for o in OPS {
            let o = op(o);
            assert_eq!(
                fx.run(&plan, &o, true),
                fx.run(&plan, &o, false),
                "{dt:?} {o:?}"
            );
        }
        let mut grouped = plan.clone();
        grouped.label_group_remap = Some(LabelGroupRemap {
            maps: vec![vec![1, 0, 1, 2, 1, 0]],
            extents: vec![3],
        });
        for o in [r#","median":[1]"#, r#","histogram":{"bins":3,"axis":1}"#] {
            let o = op(o);
            assert_eq!(fx.run(&grouped, &o, true), fx.run(&grouped, &o, false));
        }
        if !dt.is_integer() {
            let filtered = fx.plan(r#","filter":{"ge":50}"#);
            for o in &OPS[..6] {
                let o = op(o);
                assert_eq!(fx.run(&filtered, &o, true), fx.run(&filtered, &o, false));
            }
        }
    }
}

#[test]
fn spilled_median_selects_inside_the_mapping() {
    let fx = Fixture::new(D::I32);
    let plan = fx.plan("");
    let m =
        materialize_logical_selection(&fx.bytes, &plan, &budget(1), &fx.allow(), D::I32).unwrap();
    let MaterializedLogical::I32 {
        backing: LogicalI32Backing::TempSpill(temp),
        ..
    } = &m
    else {
        panic!("expected a spilled i32 selection");
    };
    run_tier_c_operation(&m, &plan, &op(r#","median":[]"#)).unwrap();
    assert_ne!(std::fs::read(temp.path()).unwrap(), fx.raw);
}

#[test]
fn large_fibers_use_a_scratch_file_and_remove_it() {
    let fx = Fixture::new(D::U16);
    let plan = fx.plan("");
    let spill = fx.dir.path().join("cells.bin");
    std::fs::write(&spill, &fx.raw).unwrap();
    for o in &OPS[3..6] {
        let o = op(o);
        let got = run_tier_c_in_spill::<u16>(&spill, &plan, &o, 0).unwrap();
        assert_eq!(show(&got), fx.run(&plan, &o, false));
    }
    assert!(!fx.dir.path().join("cells.bin.scratch").exists());
}

#[test]
fn filtered_integer_statistics_spill_over_budget() {
    let fx = Fixture::new(D::I64);
    let exec = |extra: &str| {
        plan_query_with_tet_mmap(&doc(extra), fx.path.to_str(), &fx.bytes, Some(8))
            .unwrap()
            .execution
            .unwrap()
    };
    for o in &OPS[..6] {
        let q = format!(r#","filter":{{"ge":50}}{o}"#);
        let ram = exec(&q);
        let spilled = exec(&format!(r#"{q},"execution":{{"memory_budget_bytes":8}}"#));
        assert_eq!(ram.memory_strategy, Some("in_memory_materialize"));
        assert_eq!(spilled.memory_strategy, Some("temp_spill_materialize"));
        let pick = |e: &crate::query::QueryExecutionPreview| {
            let v = serde_json::to_value(e).unwrap();
            v.as_object()
                .unwrap()
                .iter()
                .filter(|(k, _)| k.starts_with("operation_") || k.contains("preview"))
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect::<Vec<_>>()
        };
        assert!(!pick(&ram).is_empty());
        assert_eq!(pick(&ram), pick(&spilled));
    }
}
