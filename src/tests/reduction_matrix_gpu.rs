//! Shared CUDA and ROCm backend checks. The hardware tests are opt-in:
//! `cargo test --lib --features tetration-gpu cuda_reductions -- --ignored`
//! `cargo test --lib --features tetration-rocm rocm_reductions -- --ignored`.

use super::*;
use crate::query::gpu::streaming_fold::{
    StreamingFoldRequest, StreamingFoldSubsetRequest, StreamingGpuBackend,
    streaming_fold_chunk_subset,
};
use crate::query::gpu::try_scalar_gpu_fold;
use crate::query::{DeviceRoute, ExecutionDeviceHint, QueryExecutionPreview};

#[cfg(feature = "tetration-gpu")]
const DEVICE: &str = "cuda";
#[cfg(feature = "tetration-gpu")]
const DEVICE_MULTI: &str = "cuda:multi";
#[cfg(feature = "tetration-gpu")]
use {ExecutionDeviceHint::Cuda as Hint, StreamingGpuBackend::Cuda as Backend};

#[cfg(feature = "tetration-rocm")]
const DEVICE: &str = "rocm";
#[cfg(feature = "tetration-rocm")]
const DEVICE_MULTI: &str = "rocm:multi";
#[cfg(feature = "tetration-rocm")]
use {ExecutionDeviceHint::Rocm as Hint, StreamingGpuBackend::Rocm as Backend};

#[path = "reduction_matrix_gpu_multi.rs"]
mod multi;

/// Serializes hardware tests so per-device work counters stay exact.
#[cfg(feature = "tetration-gpu")]
static HARDWARE: std::sync::Mutex<()> = std::sync::Mutex::new(());

const GPU_OPS: [(K, &str); 4] = [
    (K::Sum, "sum"),
    (K::Mean, "mean"),
    (K::Min, "min"),
    (K::Max, "max"),
];

fn fixture(dt: D, shape: &[usize], chunk: &[usize], vals: &[f64]) -> Fixture {
    let vals = vals
        .iter()
        .map(|&v| match dt {
            D::F16 => f64::from(half::f16::from_f64(v)),
            _ => f64::from(v as f32),
        })
        .collect();
    Fixture::with_values(
        dt,
        Data::Small,
        shape,
        chunk,
        CHUNK_PAYLOAD_CODEC_V1.raw,
        vals,
    )
}

fn query(fx: &Fixture, op: &str, device: &str) -> QueryExecutionPreview {
    let q = format!(r#"{{"dataset":"a","{op}":[],"execution":{{"device":"{device}"}}}}"#);
    let doc = parse_query_json(&q).unwrap();
    plan_query_with_tet_mmap(&doc, fx.path.to_str(), &fx.bytes, Some(PREVIEW))
        .unwrap()
        .execution
        .unwrap()
}

fn route(index: usize) -> DeviceRoute {
    DeviceRoute {
        requested: Some(Hint(index)),
        used: DEVICE,
        gpu_reduce: true,
        cuda_device: Some(index),
        ..DeviceRoute::cpu_only()
    }
}

/// Without a GPU runtime (as in CI) every route falls back. With one, an invalid index does.
#[test]
fn gpu_falls_back_to_cpu_without_a_device() {
    let fx = fixture(
        D::F32,
        &[8],
        &[4],
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
    );
    let plan = fx.plan("");
    let missing = try_scalar_gpu_fold(&fx.bytes, &plan, 0, K::Sum, route(0), D::F32).is_err();
    let invalid = format!("{DEVICE}:4096");
    let mut devices = vec![invalid.as_str()];
    if missing {
        devices.extend([DEVICE, DEVICE_MULTI]);
    }
    for device in devices {
        for op in ["sum", "min", "max"] {
            let ex = query(&fx, op, device);
            assert_eq!(ex.device_used, Some("cpu"), "{device} {op}");
            assert_eq!(
                ex.device_fallback_reason.as_deref(),
                Some("gpu_runtime_error"),
                "{device} {op}"
            );
            assert_eq!(ex.device_gpu_reduce, Some(false));
            if op == "sum" {
                assert_eq!(ex.operation_sum, Some(36.0));
            }
        }
    }
}

fn check(fx: &Fixture, label: &str) {
    let plan = fx.plan("");
    // Streaming reduces a chunk on the host, still reporting the GPU, if this fails.
    assert_eq!(
        Backend(0).vram_check_chunk(fx.vals.len() * 4),
        Ok(()),
        "{label}: device cannot hold this input"
    );
    let want = scalar_expect(&fx.vals, &all);
    for (kind, name) in GPU_OPS {
        let expected = [reference(kind, &want.cells[0])];
        let dense = try_scalar_gpu_fold(&fx.bytes, &plan, PREVIEW, kind, route(0), fx.dt);
        let stream = |pipeline| {
            streaming_fold_chunk_subset(StreamingFoldSubsetRequest {
                fold: StreamingFoldRequest {
                    backend: Backend(0),
                    used: DEVICE,
                    cuda_device: Some(0),
                    mmap: &fx.bytes,
                    plan: &plan,
                    max_preview: PREVIEW,
                    kind,
                    route: route(0),
                    f16_input: fx.dt == D::F16,
                },
                chunk_indices: None,
                pipeline,
            })
        };
        for (path, res) in [
            ("dense", dense),
            ("stream", stream(false)),
            ("pipelined", stream(true)),
        ] {
            let ctx = format!("{} {label} {name} {path}", fx.dt.wire_label());
            let (out, used) = res.unwrap_or_else(|e| panic!("{ctx}: {e}"));
            assert_eq!(used.used, DEVICE, "{ctx}");
            let got = actual(kind, &out.operation, true).unwrap();
            assert!(
                same(&got, &expected, 1e-5),
                "{ctx}: {got:?} != {expected:?}"
            );
            // Only the public entry point restores f16 previews.
            let dt = if path == "dense" { fx.dt } else { D::F32 };
            assert!(same(&preview(dt, &out), &head(&fx.vals), 0.0), "{ctx}");
        }
    }
}

#[cfg(feature = "tetration-gpu")]
#[test]
#[ignore = "needs an NVIDIA GPU with CUDA"]
fn cuda_reductions_match_reference() {
    let _guard = HARDWARE.lock().unwrap_or_else(|e| e.into_inner());
    reductions_match_reference();
    crate::query::gpu::cuda::tests::check_memory_limits();
}

#[cfg(feature = "tetration-rocm")]
#[test]
#[ignore = "needs an AMD GPU with ROCm"]
fn rocm_reductions_match_reference() {
    reductions_match_reference();
}

fn reductions_match_reference() {
    let (inf, nan) = (f64::INFINITY, f64::NAN);
    let cases: [(&str, [f64; 6]); 8] = [
        ("finite", [1.0, -2.0, 3.5, 8.0, 0.5, 4.0]),
        ("mixed nan", [1.0, nan, 3.0, 2.0, 4.0, 6.0]),
        ("all nan", [nan; 6]),
        ("all +inf", [inf; 6]),
        ("all -inf", [-inf; 6]),
        ("mixed inf", [1.0, inf, 2.0, 3.0, 4.0, 5.0]),
        ("opposite inf", [inf, -inf, 2.0, 3.0, 4.0, 5.0]),
        ("large", [3e38, 3e38, 3e38, 1.0, 2.0, 3.0]),
    ];
    for dt in [D::F32, D::F16] {
        for (label, vals) in &cases {
            let mut vals = *vals;
            // Keep the overflow case finite in f16; it cannot overflow f32.
            if dt == D::F16 && *label == "large" {
                vals[..3].fill(60000.0);
            }
            for chunk in [6, 2, 4] {
                check(&fixture(dt, &[6], &[chunk], &vals), label);
            }
        }
        check(&fixture(dt, &[1], &[1], &[-7.5]), "single");

        // More than 256 blocks' worth of elements forces several passes (and striding on ROCm).
        let big = generate(dt, Data::Small, 600 * 500);
        for chunk in [[600, 500], [256, 192]] {
            check(&fixture(dt, &[600, 500], &chunk, &big), "large grid");
        }

        let fx = fixture(dt, &[5, 7], &[3, 4], &generate(dt, Data::Small, 35));
        for device in [DEVICE, DEVICE_MULTI] {
            let ex = query(&fx, "sum", device);
            assert_eq!(
                ex.device_used,
                Some(device),
                "{:?}",
                ex.device_fallback_reason
            );
            assert_eq!(ex.device_fallback_reason, None);
            assert_eq!(ex.device_gpu_reduce, Some(true));
            assert_eq!(ex.operation_sum, query(&fx, "sum", "cpu").operation_sum);
        }
    }
}

/// Ops without a GPU kernel take the CPU path and say so.
#[test]
fn gpu_host_only_ops_run_on_cpu() {
    let fx = fixture(D::F32, &[4], &[2], &[1.0, 2.0, 3.0, 4.0]);
    for device in [DEVICE, DEVICE_MULTI, "auto"] {
        for op in ["count", "var", "std"] {
            let ex = query(&fx, op, device);
            assert_eq!(ex.device_used, Some("cpu"), "{device} {op}");
            assert_eq!(
                ex.device_fallback_reason.as_deref(),
                Some("gpu_unsupported_op"),
                "{device} {op}"
            );
            assert_eq!(ex.device_gpu_reduce, Some(false));
        }
    }
}
