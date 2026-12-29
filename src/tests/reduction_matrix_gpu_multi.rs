//! Multi-GPU sharding checks. The same cases run on fake devices in CI and on
//! two or more real NVIDIA GPUs with
//! `cargo test --lib --features tetration-gpu cuda_multi_reductions -- --ignored`.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::*;
use crate::query::gpu::multi::sharded_fold;
use crate::query::gpu::streaming_fold::collect_planned_chunk_values;

const SHARDED_OPS: [K; 5] = [K::Sum, K::Mean, K::Min, K::Max, K::Count];

type Folded = Result<(FoldPlanOutcome, DeviceRoute), &'static str>;

struct Case {
    label: String,
    fx: Fixture,
    plan: ReadPlan,
    vals: Vec<f64>,
}

fn case(label: &str, fx: Fixture) -> Case {
    Case {
        label: label.into(),
        plan: fx.plan(""),
        vals: fx.vals.clone(),
        fx,
    }
}

/// Values that differ from chunk to chunk, so a dropped, repeated, or misplaced
/// shard changes the result. Quarters keep f32 sums exact.
fn distinct(n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| ((i * 37) % 251) as f64 * 0.25 - 20.0 + (i / 97) as f64)
        .collect()
}

/// 48 values in eight chunks of 6; `edit(chunk, offset, value)` adjusts each one.
fn chunks(dt: D, label: &str, edit: impl Fn(usize, usize, f64) -> f64) -> Case {
    let vals: Vec<f64> = distinct(48)
        .into_iter()
        .enumerate()
        .map(|(i, v)| edit(i / 6, i % 6, v))
        .collect();
    case(label, fixture(dt, &[48], &[6], &vals))
}

fn cases(dt: D) -> Vec<Case> {
    let (inf, nan) = (f64::INFINITY, f64::NAN);
    let big = if dt == D::F16 { 60000.0 } else { 3e38 };
    let mut out = vec![
        chunks(dt, "distinct", |_, _, v| v),
        chunks(dt, "extremes on shard 1", |c, o, v| match (c, o) {
            (1, 2) => -500.0,
            (3, 4) => 500.0,
            _ => v,
        }),
        chunks(
            dt,
            "nan on shard 1",
            |c, o, v| {
                if (c, o) == (1, 3) { nan } else { v }
            },
        ),
        chunks(
            dt,
            "shard 0 all nan",
            |c, _, v| {
                if c % 2 == 0 { nan } else { v }
            },
        ),
        chunks(
            dt,
            "shard 1 all nan",
            |c, _, v| {
                if c % 2 == 1 { nan } else { v }
            },
        ),
        chunks(dt, "all nan", |_, _, _| nan),
        chunks(dt, "all +inf", |_, _, _| inf),
        chunks(dt, "all -inf", |_, _, _| -inf),
        chunks(
            dt,
            "inf on shard 1",
            |c, o, v| {
                if (c, o) == (1, 0) { inf } else { v }
            },
        ),
        chunks(dt, "opposite inf across shards", |c, o, v| match (c, o) {
            (0, 0) => inf,
            (1, 0) => -inf,
            _ => v,
        }),
        chunks(
            dt,
            "overflow inside a chunk",
            |c, _, v| {
                if c == 1 { big } else { v }
            },
        ),
        chunks(dt, "overflow across shards", |c, o, v| {
            if c < 2 && o == 0 { big } else { v }
        }),
        case("one chunk", fixture(dt, &[9], &[9], &distinct(9))),
        case("single value", fixture(dt, &[1], &[1], &[-7.5])),
        case("one value per chunk", fixture(dt, &[5], &[1], &distinct(5))),
        case(
            "uneven 2d",
            fixture(dt, &[23, 31], &[5, 8], &distinct(23 * 31)),
        ),
        case(
            "uneven 3d",
            fixture(dt, &[7, 9, 11], &[3, 4, 5], &distinct(7 * 9 * 11)),
        ),
        case(
            "zstd",
            Fixture::with_values(
                dt,
                Data::Small,
                &[40, 50],
                &[7, 16],
                CHUNK_PAYLOAD_CODEC_V1.zstd,
                distinct(2000),
            ),
        ),
    ];
    for (label, rows, cols) in [
        ("sliced", (3, 21, 1), (2, 29, 1)),
        ("strided", (1, 22, 2), (3, 30, 3)),
    ] {
        let fx = fixture(dt, &[23, 31], &[5, 8], &distinct(23 * 31));
        let axis =
            |(a, b, s): (usize, usize, usize)| format!(r#"{{"start":{a},"stop":{b},"step":{s}}}"#);
        let plan = fx.plan(&format!(r#","selection":[{},{}]"#, axis(rows), axis(cols)));
        let vals = (rows.0..rows.1)
            .step_by(rows.2)
            .flat_map(|r| (cols.0..cols.1).step_by(cols.2).map(move |c| r * 31 + c))
            .map(|i| fx.vals[i])
            .collect();
        out.push(Case {
            label: label.into(),
            fx,
            plan,
            vals,
        });
    }
    out
}

fn multi_route() -> DeviceRoute {
    #[cfg(feature = "tetration-gpu")]
    let hint = ExecutionDeviceHint::CudaMulti;
    #[cfg(feature = "tetration-rocm")]
    let hint = ExecutionDeviceHint::RocmMulti;
    DeviceRoute {
        requested: Some(hint),
        used: DEVICE_MULTI,
        gpu_reduce: true,
        gpu_multi: true,
        ..DeviceRoute::cpu_only()
    }
}

/// Elements each shard should reduce. With `finite_only`, chunks holding NaN or
/// infinity are left out because real devices hand those to the host.
fn expected_share(c: &Case, shards: usize, finite_only: bool) -> Vec<usize> {
    let mut share = vec![0; shards];
    for (i, chunk) in c.plan.chunks.iter().enumerate() {
        let (_, vals) = collect_planned_chunk_values(
            &c.fx.bytes,
            &c.plan,
            chunk,
            0,
            &mut [],
            c.fx.dt == D::F16,
        )
        .unwrap();
        if !finite_only || vals.iter().all(|v| v.is_finite()) {
            share[i % shards] += vals.len();
        }
    }
    share
}

fn verify(
    r: &mut Report,
    c: &Case,
    kind: K,
    res: Folded,
    got_share: &[usize],
    want_share: &[usize],
) {
    let ctx = format!("{} {} {kind:?}", c.fx.dt.wire_label(), c.label);
    r.checked += 1;
    let (out, used) = match res {
        Ok(pair) => pair,
        Err(e) => return r.fail(format!("{ctx} error"), e.into()),
    };
    if used.used != DEVICE_MULTI
        || !used.gpu_multi
        || !used.gpu_reduce
        || used.fallback_reason.is_some()
        || used.cuda_device.is_some()
    {
        r.fail(format!("{ctx} route"), format!("{used:?}"));
    }
    let want = scalar_expect(&c.vals, &all);
    let expected = [reference(kind, &want.cells[0])];
    let got = actual(kind, &out.operation, true).unwrap_or_default();
    if !same(&got, &expected, 1e-5) {
        r.fail(format!("{ctx} value"), format!("{got:?} != {expected:?}"));
    }
    if out.operation.element_count != Some(c.vals.len()) {
        let n = out.operation.element_count;
        r.fail(format!("{ctx} count"), format!("{n:?} != {}", c.vals.len()));
    }
    if !same(&preview(D::F32, &out), &want.preview, 0.0) {
        r.fail(format!("{ctx} preview"), format!("{:?}", out.f32_preview));
    }
    if got_share != want_share {
        r.fail(
            format!("{ctx} share"),
            format!("devices reduced {got_share:?}, want {want_share:?}"),
        );
    }
}

fn counted(n: usize, failing: Option<usize>) -> (Vec<StreamingGpuBackend>, Vec<Arc<AtomicUsize>>) {
    let counts: Vec<_> = (0..n).map(|_| Arc::new(AtomicUsize::new(0))).collect();
    let backends = counts
        .iter()
        .enumerate()
        .map(|(i, elems)| StreamingGpuBackend::Counted {
            elems: Arc::clone(elems),
            fail: failing == Some(i),
        })
        .collect();
    (backends, counts)
}

fn fake_fold(c: &Case, backends: &[StreamingGpuBackend], kind: K) -> Folded {
    sharded_fold(
        backends,
        DEVICE_MULTI,
        &c.fx.bytes,
        &c.plan,
        PREVIEW,
        kind,
        multi_route(),
        c.fx.dt == D::F16,
    )
}

#[test]
fn gpu_sharding_matches_reference() {
    let mut r = Report::default();
    for dt in [D::F32, D::F16] {
        for c in cases(dt) {
            for shards in [2, 3, 4] {
                let want = expected_share(&c, shards, false);
                for kind in SHARDED_OPS {
                    let (backends, counts) = counted(shards, None);
                    let res = fake_fold(&c, &backends, kind);
                    let got: Vec<_> = counts.iter().map(|n| n.load(Ordering::Relaxed)).collect();
                    verify(&mut r, &c, kind, res, &got, &want);
                }
            }
            // One device out of memory: its chunks fall back to the host.
            let mixed = [
                StreamingGpuBackend::Fake { max_elems: 1000 },
                StreamingGpuBackend::Fake { max_elems: 0 },
            ];
            for kind in SHARDED_OPS {
                verify(&mut r, &c, kind, fake_fold(&c, &mixed, kind), &[], &[]);
            }
        }
    }
    r.finish();
}

#[test]
fn gpu_sharding_reports_a_failed_device() {
    let c = chunks(D::F32, "distinct", |_, _, v| v);
    for failing in 0..3 {
        let (backends, _) = counted(3, Some(failing));
        let res = fake_fold(&c, &backends, K::Sum);
        assert_eq!(res.err(), Some("gpu_runtime_error"), "device {failing}");
    }
}

#[cfg(feature = "tetration-gpu")]
mod hardware {
    use super::*;
    use crate::query::gpu::cuda::REDUCED_ELEMS;
    use crate::query::gpu::multi::visible_driver_device_count;

    fn reduced(n: usize) -> Vec<usize> {
        REDUCED_ELEMS[..n]
            .iter()
            .map(|c| c.load(Ordering::Relaxed))
            .collect()
    }

    fn delta(before: &[usize]) -> Vec<usize> {
        let after = reduced(before.len());
        after.iter().zip(before).map(|(a, b)| a - b).collect()
    }

    fn public_value(kind: K, ex: &QueryExecutionPreview) -> f64 {
        match kind {
            K::Sum => ex.operation_sum,
            K::Mean => ex.operation_mean,
            K::Min => ex.operation_min,
            K::Max => ex.operation_max,
            K::Var => ex.operation_var,
            K::Std => ex.operation_std,
            _ => ex.operation_element_count.map(|n| n as f64),
        }
        .unwrap()
    }

    #[test]
    #[ignore = "needs two or more NVIDIA GPUs with CUDA"]
    fn cuda_multi_reductions_match_reference() {
        let _guard = HARDWARE.lock().unwrap_or_else(|e| e.into_inner());
        let n = visible_driver_device_count();
        assert!(n >= 2, "needs at least 2 CUDA devices, found {n}");
        for i in 0..n {
            assert_eq!(Backend(i).vram_check_chunk(1 << 24), Ok(()), "device {i}");
        }
        let fold = |c: &Case, kind| {
            try_scalar_gpu_fold(&c.fx.bytes, &c.plan, PREVIEW, kind, multi_route(), c.fx.dt)
        };

        let mut r = Report::default();
        for dt in [D::F32, D::F16] {
            let mut all_cases = cases(dt);
            // Each chunk spans several thread blocks and reduction passes.
            let big = generate(dt, Data::Small, 1200 * 1000);
            all_cases.push(case(
                "large grid",
                fixture(dt, &[1200, 1000], &[150, 600], &big),
            ));
            for c in &all_cases {
                for kind in SHARDED_OPS {
                    let want = expected_share(c, n, kind != K::Count);
                    let before = reduced(n);
                    let res = fold(c, kind);
                    verify(&mut r, c, kind, res, &delta(&before), &want);
                }
            }

            // The public query path, including var/std, which stay on the host.
            let c = &all_cases[0];
            let want = scalar_expect(&c.vals, &all);
            for (kind, name) in GPU_OPS {
                let before = reduced(n);
                let ex = query(&c.fx, name, DEVICE_MULTI);
                assert_eq!(ex.device_fallback_reason, None, "{name}");
                assert_eq!(ex.device_used, Some(DEVICE_MULTI), "{name}");
                assert_eq!(ex.device_gpu_multi, Some(true), "{name}");
                let share = if SHARDED_OPS.contains(&kind) {
                    expected_share(c, n, true)
                } else {
                    vec![0; n]
                };
                assert_eq!(delta(&before), share, "{name}");
                let expected = reference(kind, &want.cells[0]);
                assert!(close(public_value(kind, &ex), expected, 1e-5), "{name}");
            }

            // Every device also works alone through `cuda:N`.
            for i in 0..n {
                let before = reduced(n);
                let ex = query(&c.fx, "sum", &format!("cuda:{i}"));
                assert_eq!(
                    ex.device_used,
                    Some(DEVICE),
                    "{:?}",
                    ex.device_fallback_reason
                );
                let mut share = vec![0; n];
                share[i] = c.vals.len();
                assert_eq!(delta(&before), share, "cuda:{i}");
                assert_eq!(ex.operation_sum, query(&c.fx, "sum", "cpu").operation_sum);
            }

            // Concurrent queries share the per-device contexts.
            let c = all_cases.iter().find(|c| c.label == "uneven 3d").unwrap();
            let want = expected_share(c, n, true);
            let before = reduced(n);
            let results: Vec<_> = std::thread::scope(|s| {
                let workers: Vec<_> = (0..8)
                    .map(|i| {
                        let kind = SHARDED_OPS[i % SHARDED_OPS.len()];
                        let fold = &fold;
                        (kind, s.spawn(move || fold(c, kind)))
                    })
                    .collect();
                workers
                    .into_iter()
                    .map(|(kind, w)| (kind, w.join().unwrap()))
                    .collect()
            });
            let total: Vec<_> = want.iter().map(|w| w * 8).collect();
            assert_eq!(delta(&before), total, "concurrent");
            for (kind, res) in results {
                verify(&mut r, c, kind, res, &[], &[]);
            }
        }
        eprintln!(
            "checked {} sharded reductions on {n} CUDA devices",
            r.checked
        );
        r.finish();
    }
}

/// An error mid-pipeline must stop the decode worker and reach the caller.
#[test]
fn gpu_pipeline_reports_a_failed_device() {
    let c = chunks(D::F32, "distinct", |_, _, v| v);
    let (mut backends, _) = counted(1, Some(0));
    let res = streaming_fold_chunk_subset(StreamingFoldSubsetRequest {
        fold: StreamingFoldRequest {
            backend: backends.remove(0),
            used: DEVICE,
            cuda_device: Some(0),
            mmap: &c.fx.bytes,
            plan: &c.plan,
            max_preview: PREVIEW,
            kind: K::Sum,
            route: route(0),
            f16_input: false,
        },
        chunk_indices: None,
        pipeline: true,
    });
    assert_eq!(res.err(), Some("gpu_runtime_error"));
}
