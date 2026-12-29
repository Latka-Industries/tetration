//! Materialized statistics, GPU streaming, and worker-protocol checks built on the
//! same fixtures as [`super`].

use super::*;
use crate::query::distributed::{
    FoldPartialState, ShardPartition, WORKER_PROTOCOL_V1, WorkerJobV1, WorkerPartialV1,
    WorkerPinV1, assemble_dense_f32, execute_sharded_scalar_fold_local,
    execute_sharded_tier_c_local, execute_worker_job_v1, finish_fold_partial, merge_fold_partials,
    plan_chunk_shards, split_read_plan,
};
use crate::query::engine::budget::ExecutionBudget;
use crate::query::materialize::materialize_logical_selection;
use crate::query::materialize::stats::run_tier_c_operation;
use crate::query::{Operation, QueryDocument, QueryExecutionPreview, SpillPathAllowlist, TetError};

fn doc(extra: &str) -> QueryDocument {
    parse_query_json(&format!(r#"{{"dataset":"a"{extra}}}"#)).unwrap()
}

fn op(extra: &str) -> Operation {
    doc(extra).operation.unwrap()
}

fn raw(dt: D, shape: &[usize], chunk: &[usize], vals: &[f64]) -> Fixture {
    Fixture::with_values(
        dt,
        Data::Small,
        shape,
        chunk,
        CHUNK_PAYLOAD_CODEC_V1.raw,
        vals.to_vec(),
    )
}

fn tier_c(
    fx: &Fixture,
    plan: &ReadPlan,
    op: &Operation,
    spill: bool,
) -> Result<OperationPreviewFields, TetError> {
    let budget = ExecutionBudget {
        memory_budget_bytes: if spill { 1 } else { 1 << 30 },
        host_available_ram_bytes: None,
        memory_budget_percent_bps: 0,
    };
    let dir = fx._dir.path().to_path_buf();
    let allow = SpillPathAllowlist::from_roots(dir.clone(), [dir]);
    let m = materialize_logical_selection(&fx.bytes, plan, &budget, &allow, fx.dt)?;
    run_tier_c_operation(&m, plan, op)
}

fn public(fx: &Fixture, extra: &str) -> QueryExecutionPreview {
    plan_query_with_tet_mmap(&doc(extra), fx.path.to_str(), &fx.bytes, Some(PREVIEW))
        .unwrap_or_else(|e| panic!("{} {extra}: {e}", fx.dt.wire_label()))
        .execution
        .unwrap()
}

pub(in crate::tests) fn ref_quantile(v: &[f64], q: f64) -> f64 {
    let mut s: Vec<f64> = v.iter().copied().filter(|x| !x.is_nan()).collect();
    if s.is_empty() {
        return f64::NAN;
    }
    s.sort_by(f64::total_cmp);
    let pos = q * (s.len() - 1) as f64;
    let (a, b) = (s[pos.floor() as usize], s[pos.ceil() as usize]);
    if a == b { a } else { a + (b - a) * pos.fract() }
}

pub(in crate::tests) const BINS: usize = 4;

pub(in crate::tests) fn ref_hist(v: &[f64], range: Option<(f64, f64)>) -> (Vec<f64>, Vec<f64>) {
    let s: Vec<f64> = v.iter().copied().filter(|x| x.is_finite()).collect();
    let mut counts = vec![0.0; BINS];
    let (lo, hi) = match range {
        Some(r) => r,
        None if s.is_empty() => return (counts, vec![f64::NAN; BINS + 1]),
        None => (
            s.iter().copied().fold(f64::INFINITY, f64::min),
            s.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        ),
    };
    if lo == hi {
        counts[0] = s.len() as f64;
        return (counts, vec![lo; BINS + 1]);
    }
    let edges: Vec<f64> = (0..=BINS)
        .map(|i| lo + (hi - lo) * i as f64 / BINS as f64)
        .collect();
    for x in s.into_iter().filter(|x| (lo..=hi).contains(x)) {
        counts[edges[1..BINS].iter().filter(|&&e| x >= e).count()] += 1.0;
    }
    (counts, edges)
}

fn expect(r: &mut Report, key: String, ctx: &str, got: Option<Vec<f64>>, want: &[f64]) {
    r.checked += 1;
    match got {
        None => r.fail(format!("{key} missing"), ctx.to_owned()),
        Some(got) if !same(&got, want, 1e-9) => {
            r.fail(key, format!("{ctx}: got {got:?}, want {want:?}"));
        }
        Some(_) => {}
    }
}

#[test]
fn materialized_stats_match_reference() {
    let mut r = Report::default();
    for_each_fixture(
        &[5, 6],
        &[2, 4],
        CHUNK_PAYLOAD_CODEC_V1.raw,
        |r, fx| {
            let plan = fx.plan("");
            for spill in [false, true] {
                let ctx = format!("{} spill={spill}", fx.dt.wire_label());
                let key = |what: &str| format!("{what} {:?}", fx.data);
                let run = |r: &mut Report, q: &str| match tier_c(fx, &plan, &op(q), spill) {
                    Ok(f) => f,
                    Err(e) => {
                        r.fail(key("error"), format!("{ctx} {q}: {e}"));
                        OperationPreviewFields::default()
                    }
                };
                let v = &fx.vals;
                let f = run(r, r#","median":[]"#);
                let want = [ref_quantile(v, 0.5)];
                expect(r, key("median"), &ctx, f.median.map(|x| vec![x]), &want);
                let f = run(r, r#","quantile":{"q":0.3}"#);
                let want = [ref_quantile(v, 0.3)];
                expect(r, key("quantile"), &ctx, f.quantile.map(|x| vec![x]), &want);

                let (counts, edges) = ref_hist(v, None);
                let f = run(r, r#","histogram":{"bins":4}"#);
                expect(r, key("histogram"), &ctx, f.histogram_counts, &counts);
                expect(r, key("edges"), &ctx, f.histogram_edges, &edges);
                let (counts, _) = ref_hist(v, Some((2.0, 4.0)));
                let f = run(r, r#","histogram":{"bins":4,"min":2,"max":4}"#);
                expect(
                    r,
                    key("ranged histogram"),
                    &ctx,
                    f.histogram_counts,
                    &counts,
                );

                for axis in [0, 1] {
                    let cells: Vec<Vec<f64>> = axis_expect(v, &fx.shape, &[axis], &all)
                        .cells
                        .iter()
                        .map(|c| c.iter().map(|x| x.1).collect())
                        .collect();
                    let per = |q| cells.iter().map(|c| ref_quantile(c, q)).collect::<Vec<_>>();
                    let f = run(r, &format!(r#","median":[{axis}]"#));
                    expect(r, key("axis median"), &ctx, f.reduced_median, &per(0.5));
                    let f = run(r, &format!(r#","quantile":{{"q":0.8,"axis":{axis}}}"#));
                    expect(r, key("axis quantile"), &ctx, f.reduced_quantile, &per(0.8));
                    let want: Vec<f64> = cells.iter().flat_map(|c| ref_hist(c, None).0).collect();
                    let f = run(r, &format!(r#","histogram":{{"bins":4,"axis":{axis}}}"#));
                    let got = f.reduced_histogram_counts;
                    expect(r, key("axis histogram"), &ctx, got, &want);

                    if fx.data == Data::Small {
                        let (cov, corr) = ref_cov(v, &fx.shape, axis);
                        let f = run(r, &format!(r#","covariance":{axis}"#));
                        expect(r, key("covariance"), &ctx, f.covariance, &cov);
                        let f = run(r, &format!(r#","correlation":{axis}"#));
                        expect(r, key("correlation"), &ctx, f.correlation, &corr);
                    }
                }
            }
        },
        &mut r,
    );
    r.finish();
}

fn ref_cov(v: &[f64], shape: &[usize], axis: usize) -> (Vec<f64>, Vec<f64>) {
    let vars: Vec<Vec<f64>> = (0..shape[1 - axis])
        .map(|j| {
            (0..shape[axis])
                .map(|i| {
                    if axis == 0 {
                        v[i * shape[1] + j]
                    } else {
                        v[j * shape[1] + i]
                    }
                })
                .collect()
        })
        .collect();
    let n = shape[axis] as f64;
    let (mut cov, mut corr) = (Vec::new(), Vec::new());
    for a in &vars {
        for b in &vars {
            let ((ma, va), (mb, vb)) = (mean_var(a), mean_var(b));
            let c = a
                .iter()
                .zip(b)
                .map(|(x, y)| (x - ma) * (y - mb))
                .sum::<f64>()
                / n;
            cov.push(c);
            corr.push(if va == 0.0 || vb == 0.0 {
                f64::NAN
            } else {
                c / (va * vb).sqrt()
            });
        }
    }
    (cov, corr)
}

#[test]
fn constant_variables_correlate_as_nan_on_every_path() {
    // Four observations of three variables; the middle one is constant.
    let vals = [1.0, 7.0, 9.0, 2.0, 7.0, 8.0, 3.0, 7.0, 7.0, 4.0, 7.0, 6.0];
    let n = f64::NAN;
    let want = [1.0, n, -1.0, n, n, n, -1.0, n, 1.0];
    let q = r#","correlation":0"#;
    let check = |got: Option<Vec<f64>>, ctx: &str| {
        let got = got.unwrap();
        assert!(same(&got, &want, 1e-9), "{ctx}: {got:?}");
    };
    for dt in DTYPES {
        let fx = raw(dt, &[4, 3], &[2, 2], &vals);
        assert!(same(&ref_cov(&vals, &fx.shape, 0).1, &want, 1e-9));
        for (budget, strategy) in [
            (1 << 30, "in_memory_materialize"),
            (1, "temp_spill_materialize"),
        ] {
            let ex = public(
                &fx,
                &format!(r#"{q},"execution":{{"memory_budget_bytes":{budget}}}"#),
            );
            assert_eq!(ex.memory_strategy, Some(strategy));
            let json = serde_json::to_value(&ex).unwrap();
            assert!(json["operation_correlation"][4].is_null());
            check(ex.operation_correlation, dt.wire_label());
        }
    }

    let fx = raw(D::F32, &[4, 3], &[2, 2], &vals);
    let ex = execute_sharded_tier_c_local(
        &fx.bytes,
        &fx.plan(""),
        &op(q),
        D::F32,
        3,
        ShardPartition::Interleaved,
        None,
    )
    .unwrap();
    check(ex.operation_correlation, "sharded");

    // Workers return input cells over JSON; the coordinator computes the matrix.
    let (d, plan, parts) = via_workers(&fx, "", q);
    let dense: Vec<_> = parts.into_iter().map(|p| p.dense.unwrap()).collect();
    let (cells, _) = assemble_dense_f32(&dense, plan.logical_element_count, false).unwrap();
    let cells: Vec<f64> = cells.into_iter().map(f64::from).collect();
    let f = crate::query::materialize::stats::run_tier_c_values(
        cells,
        &plan,
        d.operation.as_ref().unwrap(),
    )
    .unwrap();
    check(f.correlation, "worker protocol");
}

#[test]
fn materialized_stats_edge_cases() {
    let one = |vals: &[f64], q: &str| {
        let fx = raw(D::F64, &[vals.len()], &[vals.len()], vals);
        tier_c(&fx, &fx.plan(""), &op(q), false).unwrap()
    };
    // A negative NaN sorts below every number under `total_cmp`.
    let neg_nan = -f64::NAN;
    let vals = [5.0, neg_nan, 1.0, f64::NAN, 3.0, 9.0, neg_nan, 7.0];
    assert_eq!(one(&vals, r#","median":[]"#).median, Some(5.0));
    let q = one(&vals, r#","quantile":{"q":0}"#).quantile;
    assert_eq!(q, Some(1.0));
    let inf = [f64::INFINITY; 3];
    let q = one(&inf, r#","quantile":{"q":0.25}"#).quantile;
    assert_eq!(q, Some(f64::INFINITY));
    let huge = [-1.5e308, 1.5e308];
    let q = one(&huge, r#","quantile":{"q":0.5}"#).quantile.unwrap();
    assert!(q.abs() < 1e293, "{q}");
    let f = one(&huge, r#","histogram":{"bins":2}"#);
    assert_eq!(f.histogram_counts.unwrap(), [1.0, 1.0]);
    assert_eq!(f.histogram_edges.unwrap()[2], 1.5e308);

    // Tiny but distinct values still spread across bins.
    let tiny = [1e-20, 2e-20, 3e-20, 4e-20, 5e-20];
    let f = one(&tiny, r#","histogram":{"bins":4}"#);
    assert_eq!(f.histogram_counts.unwrap(), [1.0, 1.0, 1.0, 2.0]);
    let f = one(&[7.0; 3], r#","histogram":{"bins":2}"#);
    assert_eq!(f.histogram_counts.unwrap(), [3.0, 0.0]);
    let f = one(
        &[-5.0, 0.0, 5.0, 10.0, 50.0],
        r#","histogram":{"bins":2,"min":0,"max":10}"#,
    );
    assert_eq!(f.histogram_counts.unwrap(), [1.0, 2.0]);
}

#[test]
fn filtered_stats_use_only_kept_cells() {
    for dt in DTYPES {
        let fx = Fixture::new(
            dt,
            Data::Small,
            &[4, 5],
            &[2, 3],
            CHUNK_PAYLOAD_CODEC_V1.raw,
        );
        let kept: Vec<f64> = fx.vals.iter().copied().filter(|&v| v >= 3.0).collect();
        let ex = public(&fx, r#","filter":{"ge":3},"median":[]"#);
        assert_eq!(ex.operation_median, Some(ref_quantile(&kept, 0.5)));
        let ex = public(&fx, r#","filter":{"ge":3},"histogram":{"bins":4}"#);
        assert_eq!(
            ex.operation_histogram_counts.unwrap(),
            ref_hist(&kept, None).0
        );
        let ex = public(&fx, r#","filter":{"ge":100},"median":[]"#);
        assert!(ex.operation_median.unwrap().is_nan());
    }
}

/// Integer datasets with a fill value, and chunks dropped by zone maps.
#[test]
fn filtered_integer_stats_with_fill_and_skipped_chunks() {
    use crate::catalog::{TetDatasetWrite, TetPackage, TetShardWriter, publish_parts};
    let dir = tempfile::tempdir().unwrap();
    let pkg = TetPackage::create(dir.path().join("p.tet.d")).unwrap();
    let vals = [10i32, 99, 20, 1, 2, 3];
    let data = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut w = TetDatasetWrite::row_major("a", D::I32.wire_tag(), &[6], &[3], data).unwrap();
    w.attrs.insert("_FillValue".into(), "99".into());
    let mut shard = TetShardWriter::create(&pkg, "s", "only").unwrap();
    shard.push_dataset(w).unwrap();
    shard.seal().unwrap();
    publish_parts(&pkg, 1, &["only".to_owned()]).unwrap();
    let path = pkg.packed_tet_path(1);
    let bytes = std::fs::read(&path).unwrap();
    let run = |q: &str| {
        plan_query_with_tet_mmap(&doc(q), path.to_str(), &bytes, Some(0))
            .unwrap()
            .execution
            .unwrap()
    };
    let ex = run(r#","filter":{"ge":5},"median":[]"#);
    assert_eq!(ex.operation_median, Some(15.0));
    let ex = run(r#","filter":{"is_null":true},"median":[]"#);
    assert_eq!(ex.operation_median, Some(99.0));
}

/// Send each shard through the JSON worker protocol.
fn via_workers(
    fx: &Fixture,
    filter: &str,
    q: &str,
) -> (QueryDocument, ReadPlan, Vec<WorkerPartialV1>) {
    let (document, plan) = (doc(&format!("{filter}{q}")), fx.plan(filter));
    let parts = plan_chunk_shards(plan.chunks.len(), 3, ShardPartition::Interleaved)
        .iter()
        .map(|spec| {
            let job = WorkerJobV1 {
                protocol: WORKER_PROTOCOL_V1,
                job_id: "j".into(),
                shard_id: spec.shard_id,
                n_shards: 3,
                pin: WorkerPinV1 {
                    generation: 0,
                    object_key: String::new(),
                    object_len: fx.bytes.len() as u64,
                    package_uri: fx.path.display().to_string(),
                },
                document: document.clone(),
                chunk_indices: spec.chunk_indices.clone(),
                plan: split_read_plan(&plan, spec),
                preview_max: 0,
            };
            let job = serde_json::from_slice(&serde_json::to_vec(&job).unwrap()).unwrap();
            let part = execute_worker_job_v1(&job).unwrap();
            serde_json::from_slice(&serde_json::to_vec(&part).unwrap()).unwrap()
        })
        .collect();
    (document, plan, parts)
}

#[test]
fn worker_protocol_keeps_nan_and_filters() {
    for &data in data_for(D::F32) {
        let fx = Fixture::new(D::F32, data, &[5, 7], &[2, 3], CHUNK_PAYLOAD_CODEC_V1.raw);
        for (filter, keep) in [
            ("", &all as &dyn Fn(f64) -> bool),
            (r#","filter":{"ge":2}"#, &|v| v >= 2.0),
        ] {
            let (_, plan, parts) = via_workers(&fx, filter, "");
            let dense: Vec<_> = parts.into_iter().map(|p| p.dense.unwrap()).collect();
            let (got, _) = assemble_dense_f32(&dense, plan.logical_element_count, false).unwrap();
            let got: Vec<f64> = got.into_iter().map(f64::from).collect();
            let want: Vec<f64> = fx
                .vals
                .iter()
                .map(|&v| if keep(v) { v } else { f64::NAN })
                .collect();
            assert!(same(&got, &want, 0.0), "{data:?}{filter}: {got:?}");

            let (d, plan, parts) = via_workers(&fx, filter, r#","count":[]"#);
            let o = d.operation.unwrap();
            let mut merged = FoldPartialState::empty();
            for p in &parts {
                merge_fold_partials(&mut merged, &p.partial, &o).unwrap();
            }
            let ex = finish_fold_partial(&merged, &o, plan.logical_element_count, true).unwrap();
            let kept = fx.vals.iter().filter(|&&v| keep(v)).count();
            assert_eq!(ex.operation_element_count, Some(kept), "{data:?}{filter}");
        }
        let ex = execute_sharded_tier_c_local(
            &fx.bytes,
            &fx.plan(""),
            &op(r#","median":[]"#),
            D::F32,
            3,
            ShardPartition::Interleaved,
            None,
        )
        .unwrap();
        assert_eq!(ex.operation_median, Some(ref_quantile(&fx.vals, 0.5)));
    }
}

#[test]
fn sharded_folds_refuse_what_they_cannot_compute() {
    let fx = Fixture::new(
        D::F32,
        Data::Small,
        &[4, 4],
        &[2, 2],
        CHUNK_PAYLOAD_CODEC_V1.raw,
    );
    for q in [r#","sum":[0]"#, r#","null_count":[]"#] {
        let res = execute_sharded_scalar_fold_local(
            &fx.bytes,
            &fx.plan(""),
            &op(q),
            D::F32,
            2,
            ShardPartition::Interleaved,
            None,
        );
        assert!(res.is_err(), "{q}");
    }
}

#[test]
fn device_hint_does_not_break_transforms() {
    let fx = Fixture::new(D::F32, Data::Small, &[8], &[4], CHUNK_PAYLOAD_CODEC_V1.raw);
    let ex = public(
        &fx,
        r#","transform":{"method":"zscore"},"write":"ram","execution":{"device":"auto"}"#,
    );
    assert_eq!(ex.device_used, Some("cpu"));
}

#[cfg(any(
    feature = "tetration-gpu",
    feature = "tetration-rocm",
    all(feature = "tetration-metal", target_os = "macos")
))]
#[test]
fn gpu_streaming_matches_reference() {
    use crate::query::DeviceRoute;
    use crate::query::gpu::streaming_fold::{
        StreamingFoldRequest, StreamingFoldSubsetRequest, StreamingGpuBackend,
        streaming_fold_chunk_subset,
    };
    let mut r = Report::default();
    for dt in [D::F32, D::F16] {
        // 3x4 tiles over 5x7 give chunks of 12, 9, 8, and 6 cells.
        let fx = Fixture::new(
            dt,
            Data::Small,
            &[5, 7],
            &[3, 4],
            CHUNK_PAYLOAD_CODEC_V1.raw,
        );
        let plan = fx.plan("");
        let want = scalar_expect(&fx.vals, &all);
        for op in [K::Sum, K::Mean, K::Min, K::Max] {
            for max_elems in [0, 9, 100] {
                for pipeline in [false, true] {
                    let layout = format!("gpu max={max_elems} pipeline={pipeline}");
                    r.check(&fx, op, Mode::Seq, &layout, &want, || {
                        streaming_fold_chunk_subset(StreamingFoldSubsetRequest {
                            fold: StreamingFoldRequest {
                                backend: StreamingGpuBackend::Fake { max_elems },
                                used: "fake",
                                cuda_device: None,
                                mmap: &fx.bytes,
                                plan: &plan,
                                max_preview: PREVIEW,
                                kind: op,
                                route: DeviceRoute::cpu_only(),
                                f16_input: dt == D::F16,
                            },
                            chunk_indices: None,
                            pipeline,
                        })
                        .map(|(mut out, _)| {
                            if dt == D::F16 {
                                crate::query::gpu::restore_f16_preview(&mut out);
                            }
                            out
                        })
                        .map_err(|e| TetError::Validation(e.into()))
                    });
                }
            }
        }
    }
    r.finish();
}

/// Real Metal kernels, including NaN and infinity. Skipped on hosts without a device.
#[cfg(all(feature = "tetration-metal", target_os = "macos"))]
#[test]
fn metal_reductions_match_reference() {
    use crate::query::gpu::streaming_fold::{
        StreamingFoldRequest, StreamingGpuBackend, try_streaming_f32_fold,
    };
    let (inf, nan) = (f64::INFINITY, f64::NAN);
    let cases: [&[f64]; 8] = [
        &[1.0, -2.0, 3.5, 8.0, 0.5],
        &[1.0, nan, 3.0, 2.0, 4.0],
        &[nan; 5],
        &[inf; 5],
        &[-inf; 5],
        &[1.0, inf, 2.0, 3.0, 4.0],
        &[inf, -inf, 2.0, 3.0, 4.0],
        &[3e38, 3e38, 3e38, 1.0, 2.0],
    ];
    for vals in cases {
        let vals: Vec<f64> = vals.iter().map(|&v| f64::from(v as f32)).collect();
        let fx = raw(D::F32, &[5], &[5], &vals);
        let plan = fx.plan("");
        let want = scalar_expect(&vals, &all);
        for kind in [K::Sum, K::Mean, K::Min, K::Max] {
            let res = try_streaming_f32_fold(StreamingFoldRequest {
                backend: StreamingGpuBackend::Metal,
                used: "metal",
                cuda_device: None,
                mmap: &fx.bytes,
                plan: &plan,
                max_preview: 0,
                kind,
                route: crate::query::DeviceRoute::cpu_only(),
                f16_input: false,
            });
            let Ok((out, _)) = res else { return };
            let got = actual(kind, &out.operation, true).unwrap();
            let expected = [reference(kind, &want.cells[0])];
            assert!(
                same(&got, &expected, 1e-5),
                "{vals:?} {kind:?}: {got:?} != {expected:?}"
            );
        }
    }
    for dt in [D::F32, D::F16] {
        let fx = Fixture::new(
            dt,
            Data::Small,
            &[5, 7],
            &[3, 4],
            CHUNK_PAYLOAD_CODEC_V1.raw,
        );
        let ex = public(&fx, r#","sum":[],"execution":{"device":"metal"}"#);
        assert_eq!(ex.device_used, Some("metal"));
        assert_eq!(ex.operation_sum, Some(fx.vals.iter().sum()));
        let got: Vec<f64> = if dt == D::F16 {
            assert!(ex.f32_preview.is_empty());
            ex.f16_preview.iter().map(|&v| f64::from(v)).collect()
        } else {
            ex.f32_preview.iter().map(|&v| f64::from(v)).collect()
        };
        assert_eq!(got, head(&fx.vals));
    }
}

/// Seeded random shapes, chunks, and strided slices.
#[test]
fn random_layouts_match_reference() {
    let mut seed = 0x2545_f491_4f6c_dd1d_u64;
    let mut pick = |n: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % n as u64) as usize
    };
    let mut r = Report::default();
    for case in 0..60 {
        let dt = DTYPES[case % DTYPES.len()];
        let datas = data_for(dt);
        let data = datas[pick(datas.len())];
        let rank = 1 + pick(4);
        let shape: Vec<usize> = (0..rank)
            .map(|_| 1 + pick(if rank > 2 { 5 } else { 12 }))
            .collect();
        let chunk: Vec<usize> = shape.iter().map(|&n| 1 + pick(n)).collect();
        let codec = if pick(4) == 0 {
            CHUNK_PAYLOAD_CODEC_V1.zstd
        } else {
            CHUNK_PAYLOAD_CODEC_V1.raw
        };
        let fx = Fixture::new(dt, data, &shape, &chunk, codec);
        let layout = format!("{shape:?}/{chunk:?}");
        let full = fx.plan("");
        let mut modes = vec![Mode::Seq, Mode::Par];
        if linear_scan::detect_contiguous_raw_span(&full, dt.elem_size()).is_some() {
            modes.push(Mode::Linear);
        }
        check_scalar(
            &mut r,
            &fx,
            &full,
            &layout,
            &scalar_expect(&fx.vals, &all),
            &modes,
        );

        let mut sel = Vec::new();
        let mut idx = Vec::new();
        for &n in &shape {
            let start = pick(n);
            let stop = start + 1 + pick(n - start);
            let step = 1 + pick(3);
            sel.push(format!(
                r#"{{"start":{start},"stop":{stop},"step":{step}}}"#
            ));
            idx.push((start..stop).step_by(step).collect::<Vec<_>>());
        }
        let out: Vec<usize> = idx.iter().map(Vec::len).collect();
        let vals: Vec<f64> = (0..out.iter().product())
            .map(|li| {
                let g: Vec<usize> = coords(li, &out)
                    .iter()
                    .zip(&idx)
                    .map(|(&c, i)| i[c])
                    .collect();
                fx.vals[linear(&g, &shape)]
            })
            .collect();
        let q = format!(r#","selection":[{}]"#, sel.join(","));
        let plan = fx.plan(&q);
        let layout = format!("{layout}{q}");
        let want = scalar_expect(&vals, &all);
        check_scalar(&mut r, &fx, &plan, &layout, &want, &[Mode::Seq, Mode::Par]);
        if rank > 1 {
            check_axes(&mut r, &fx, &plan, &layout, &vals, &out, &all);
        }
    }
    r.finish();
}
