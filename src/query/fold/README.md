# `query/fold` — reductions and partial aggregates

Chunk-local and merged **scalar reductions** (mean, sum, min, max, variance, nan\_\* variants) and **partial-axis** folds without materializing the full tensor when possible.

## Submodule map

| Path                  | Role                                                      |
| --------------------- | --------------------------------------------------------- |
| `fold_policy.rs`      | `FoldIoPolicy` — in-core parallel vs linear scan vs spill |
| `linear_scan.rs`      | Out-of-core: one chunk at a time on CPU                   |
| `parallel/`           | Rayon workers, per-chunk partials, merge                  |
| `partial/`            | Partial reductions along subset of axes                   |
| `partial_geometry.rs` | Geometry for partial-axis fold layouts                    |
| `reduction/`          | `ReductionKind`, Welford variance, scalar accumulators    |
| `shared.rs`           | `FoldPlanOutcome` and shared helpers                      |
| `scalar_accum.rs`     | Float scalar and partial folds that keep `ValueAccum` cells; transform pass 1 finishes paired stats from one walk |
| `variance_simd/`      | SIMD fast paths for float/integer variance                |
| `window.rs`           | Windowed folds; injects pad slots and applies `min_count` |
| `window_geometry.rs`  | Window spans, pad sides, and in-window arg indices        |

`linear_scan.rs` streams from the handle retained by the `TetFile` that owns the mapping (`catalog/mapped_files.rs`). It never reopens `tet_path`; slices without a retained handle are scanned in place.

`window.rs` finishes sequential and parallel scans in one place. A window below `min_count` is NaN, or `None` for boolean and `arg_*` reductions. `ArgIndexAccum::index` returns `None` when the accumulator holds no candidate, which covers every scalar, per-axis, grouped, and windowed path.

## `reduction/` detail

| File             | Role                                |
| ---------------- | ----------------------------------- |
| `scalar.rs`      | min/max/sum/mean-style scalar folds |
| `welford.rs`     | Online variance / std               |
| `value_accum.rs` | Generic accumulators                |

## `parallel/` detail

| File         | Role                                      |
| ------------ | ----------------------------------------- |
| `workers.rs` | Thread pool chunk assignment              |
| `partial.rs` | Bounded per-chunk state for per-axis folds |
| `merge.rs`   | Combine partials (associative reductions) |
| `scalar.rs`  | Parallel scalar fold driver               |
| `preview.rs` | Shared preview buffer for chunk workers   |
| `window.rs`  | Parallel windowed fold                    |

`parallel/partial.rs` folds chunks in batches of a few chunks per worker. Each chunk stores accumulators only for the output cells it reaches, and batches merge into one output array in plan order. Label `group_by` chunks store a full array, so batches shrink to keep that state near 64 MiB.

## Execution tiers (informal)

- **Tier A/B:** scalar reductions over selection (this module)
- **Tier C:** higher-order stats (`materialize/stats.rs`)
- **Partial:** collapse some axes, keep others (`partial/`)

## Related

- Dtype dispatch: `query/dispatch.rs`
- GPU scalar fold when device selected: `gpu/scalar_fold.rs`
- Transform pass-1 stats reuse fold machinery: `transform/stats.rs`
