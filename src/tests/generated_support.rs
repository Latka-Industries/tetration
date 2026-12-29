//! Fixed-seed proptest harness and small helpers shared by the generated checks.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]

use std::cell::{Cell, RefCell};
use std::fmt::Debug;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::sync::Mutex;

use proptest::prelude::*;
use proptest::test_runner::{Config, RngSeed, TestRunner};
use serde_json::{Value, json};

pub(super) use super::reduction_matrix::filters::exec_preview;
pub(super) use super::reduction_matrix::{DTYPES, coords, encode, linear, same};
use crate::query::{QueryResponse, parse_query_json, plan_query_with_tet_mmap};
use crate::utils::dtype::ElementDtype as D;

/// Choices drawn from a proptest-generated tape. Builders turn the tape into a valid,
/// readable case, so dependent fields (shape, chunks, selection) always agree.
pub(super) struct Gen {
    /// Index of this case in the run, for rotating through a fixed list of variants.
    pub(super) index: usize,
    tape: Vec<u32>,
    at: usize,
}

impl Gen {
    fn word(&mut self) -> u32 {
        let round = (self.at / self.tape.len()) as u32;
        let w = self.tape[self.at % self.tape.len()];
        self.at += 1;
        w.wrapping_add(round.wrapping_mul(0x9e37_79b9))
    }

    /// Uniform-ish value in `0..n`.
    pub(super) fn below(&mut self, n: usize) -> usize {
        (self.word() >> 8) as usize % n
    }

    /// Value in `lo..=hi`.
    pub(super) fn range(&mut self, lo: usize, hi: usize) -> usize {
        lo + self.below(hi - lo + 1)
    }

    pub(super) fn chance(&mut self, percent: usize) -> bool {
        self.below(100) < percent
    }

    pub(super) fn pick<T: Copy>(&mut self, items: &[T]) -> T {
        items[self.below(items.len())]
    }
}

/// Run `check` on `cases` cases built from a fixed `seed`. Any failure, including a
/// panic, reports the seed, the case index, and the case.
///
/// Cases run on a few threads because each public query probes host memory, which
/// spawns `sysctl` on macOS.
pub(super) fn for_each_case<T: Debug + Send>(
    seed: u64,
    cases: u32,
    build: impl Fn(&mut Gen) -> T,
    check: impl Fn(&T) + Sync,
) {
    let config = Config {
        cases,
        rng_seed: RngSeed::Fixed(seed),
        failure_persistence: None,
        max_shrink_iters: 0,
        ..Config::default()
    };
    let next = Cell::new(0usize);
    let strategy = proptest::collection::vec(any::<u32>(), 256)
        .prop_map(|tape| {
            let index = next.get();
            next.set(index + 1);
            (index, build(&mut Gen { index, tape, at: 0 }))
        })
        .no_shrink();
    let all = RefCell::new(Vec::new());
    TestRunner::new(config)
        .run(&strategy, |case| {
            all.borrow_mut().push(case);
            Ok(())
        })
        .unwrap();
    let all = all.into_inner();
    let queue = Mutex::new(all.into_iter());
    let failures = Mutex::new(Vec::new());
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(6));
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                loop {
                    let Some((index, case)) = queue.lock().unwrap().next() else {
                        break;
                    };
                    if let Err(panic) = catch_unwind(AssertUnwindSafe(|| check(&case))) {
                        let msg = panic
                            .downcast_ref::<String>()
                            .map(String::as_str)
                            .or_else(|| panic.downcast_ref::<&str>().copied())
                            .unwrap_or("non-string panic");
                        let report = format!("seed={seed:#x} case #{index}: {msg}\ncase: {case:?}");
                        failures.lock().unwrap().push((index, report));
                    }
                }
            });
        }
    });
    let mut failures = failures.into_inner().unwrap();
    failures.sort();
    if let Some((_, first)) = failures.first() {
        panic!(
            "{} of {cases} generated cases failed\n{first}",
            failures.len()
        );
    }
}

pub(super) fn wide(s: &[usize]) -> Vec<u64> {
    s.iter().map(|&x| x as u64).collect()
}

pub(super) fn encode_all(dt: D, vals: &[f64]) -> Vec<u8> {
    vals.iter().flat_map(|&v| encode(dt, v)).collect()
}

pub(super) fn decode_all(dt: D, bytes: &[u8]) -> Vec<f64> {
    bytes
        .chunks_exact(dt.elem_size())
        .map(|b| {
            let mut le = [0u8; 8];
            le[..b.len()].copy_from_slice(b);
            let u = u64::from_le_bytes(le);
            match dt {
                D::F16 => half::f16::from_bits(u as u16).to_f64(),
                D::F32 => f64::from(f32::from_bits(u as u32)),
                D::F64 => f64::from_bits(u),
                D::I16 => f64::from(u as i16),
                D::I32 => f64::from(u as i32),
                D::I64 => u as i64 as f64,
                D::U8 | D::U16 | D::U32 | D::U64 => u as f64,
            }
        })
        .collect()
}

/// Row-major bytes of the tile at `coord`, clipped at the tensor edge.
pub(super) fn tile_bytes(
    data: &[u8],
    elem: usize,
    shape: &[usize],
    chunk: &[usize],
    coord: &[u64],
) -> Vec<u8> {
    let start: Vec<usize> = (0..shape.len())
        .map(|d| coord[d] as usize * chunk[d])
        .collect();
    let ext: Vec<usize> = (0..shape.len())
        .map(|d| chunk[d].min(shape[d] - start[d]))
        .collect();
    let mut out = Vec::new();
    for li in 0..ext.iter().product() {
        let g: Vec<usize> = coords(li, &ext)
            .iter()
            .zip(&start)
            .map(|(c, s)| c + s)
            .collect();
        let at = linear(&g, shape) * elem;
        out.extend_from_slice(&data[at..at + elem]);
    }
    out
}

pub(super) fn run_query(
    path: &Path,
    bytes: &[u8],
    query: &Value,
    preview: usize,
) -> Result<QueryResponse, String> {
    let doc = parse_query_json(&query.to_string()).map_err(|e| format!("parse {query}: {e}"))?;
    plan_query_with_tet_mmap(&doc, path.to_str(), bytes, Some(preview))
        .map_err(|e| format!("{query}: {e}"))
}

/// Every stored value of `dataset`, read through a plain query.
pub(super) fn read_values(path: &Path, bytes: &[u8], dataset: &str, dt: D, n: usize) -> Vec<f64> {
    let resp = run_query(path, bytes, &json!({ "dataset": dataset }), n.max(1))
        .unwrap_or_else(|e| panic!("{e}"));
    exec_preview(dt, &resp.execution.expect("execution"))
}

#[test]
fn failures_name_seed_and_case() {
    let err = catch_unwind(|| {
        for_each_case(
            0xabc,
            3,
            |g| ("marker", g.index),
            |c| {
                assert!(c.1 < 1, "boom");
            },
        );
    })
    .unwrap_err();
    let msg = err.downcast_ref::<String>().unwrap();
    assert!(msg.contains("seed=0xabc case #1: boom"), "{msg}");
    assert!(msg.contains("marker"), "{msg}");
}
