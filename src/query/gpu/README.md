# `query/gpu` — optional device reductions (Phase 10)

Experimental GPU path for **tier-A/B scalar `f32`** (and **`f16`** on device) when `execution.device` requests CUDA, ROCm, or Metal. CPU streaming fold remains the default for large selections.

## Cargo features (mutually exclusive NVIDIA vs AMD)

| Feature           | Backend                                       |
| ----------------- | --------------------------------------------- |
| `tetration-gpu`   | CUDA (`cuda`, `cuda:multi`, `auto` on NVIDIA) |
| `tetration-rocm`  | Native HIP (`rocm`, `auto` on AMD Linux)      |
| `tetration-metal` | Metal on macOS (`metal`, `auto`)              |

Do **not** enable `tetration-gpu` and `tetration-rocm` together.

## Files

| File                | Role                                              |
| ------------------- | ------------------------------------------------- |
| `host.rs`           | Shared `GpuScalarReduce` trait for CUDA / ROCm / Metal |
| `scalar_fold.rs`    | Dense buffer → device kernel → scalar result      |
| `streaming_fold.rs` | Chunk stream to device when host RAM insufficient |
| `multi.rs`          | Shard chunks across multiple GPUs                 |
| `cuda.rs`           | NVIDIA driver / NVRTC                             |
| `rocm.rs`           | AMD HIP runtime / HIPRTC                          |
| `kernels.rs`        | Kernel source shared by CUDA and ROCm             |
| `metal.rs`          | Apple GPU                                         |

## CUDA

`cuda.rs` loads `libcuda` and `libnvrtc` at run time. If either library or the requested device is missing, or a device allocation fails, queries fall back to the CPU with `gpu_runtime_error`.

On a machine with an NVIDIA GPU, `libcuda`, and `libnvrtc`, run the hardware test. It shares its cases with the ROCm test in `src/tests/reduction_matrix_gpu.rs`.

```bash
cargo test --lib --features tetration-gpu cuda_reductions -- --ignored
```

Without an NVIDIA GPU, run the same test on one [Modal](https://modal.com) T4. Sign in once with `uvx modal setup`, then:

```bash
mise cuda-modal  # or: uv run scripts/modal_cuda_test.py
```

The script uploads the working tree, including uncommitted edits, and compiles the test on CPU while Modal builds a CUDA 12.8 image. Only the test itself runs on the GPU. It prints the GPU model and driver version, and exits non-zero if the GPU or either library is missing, a case falls back to the CPU, or the test does not run.

### Multi-GPU

`cuda_multi_reductions_match_reference` in `src/tests/reduction_matrix_gpu_multi.rs` needs at least two NVIDIA GPUs and fails with fewer. It runs `sum`, `mean`, `min`, and `max` through `cuda:multi` for `f32` and `f16`, covering uneven, sliced, strided, and compressed chunks, NaN, infinity, and overflow on one or both shards, fewer chunks than GPUs, large inputs, and concurrent queries. For each case it checks that every GPU reduced exactly its share of the elements.

```bash
mise cuda-modal-multi  # two T4s, or: uv run scripts/modal_cuda_test.py --multi
cargo test --lib --features tetration-gpu cuda_multi_reductions -- --ignored  # local GPUs
```

The same cases run in CI on two to four fake devices (`gpu_sharding_*`), which also check that one failed device fails the whole reduction. `rocm:multi` uses one device, so ROCm has no multi-GPU hardware test.

## ROCm

`rocm.rs` loads `libamdhip64` and `libhiprtc` at run time, so building needs no ROCm install. If either library or the requested device is missing, queries fall back to the CPU with `gpu_runtime_error`. Only one device is used: `rocm:multi` runs the streaming path on device 0.

CI builds this backend and tests the fallback. On a machine with an AMD GPU, run the hardware test:

```bash
cargo test --lib --features tetration-rocm rocm_reductions -- --ignored
```

## Routing

Only `sum`, `mean`, `min`, and `max` have GPU kernels. Other ops, including `count`, `var`, and `std`, run on the CPU with `gpu_unsupported_op`.

`query/device.rs` resolves `ExecutionDeviceHint` → `DeviceRoute`, checks backend availability, and decides host materialize vs streaming based on `GPU_HOST_MATERIALIZE_RAM_FRACTION`.

## Related

- Host decode still uses `decode/` + `catalog` codecs
- Multi-GPU: same chunk-parallel shape as CPU `fold/parallel`
- Docs: [`docs/query_engine.md`](../../docs/query_engine.md) Phase 10 section
