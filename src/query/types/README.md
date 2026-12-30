# `query/types` — query wire types

Serde models for the **flat** query document and execution response. No I/O here — parsing lives in `document*.rs`, planning in `plan/`, execution in `engine/`.

## Files

| File                  | Main types                                                                |
| --------------------- | ------------------------------------------------------------------------- |
| `document.rs`         | `QueryDocument`, `Operation`, `AxisSlice`, `AxisToken`, spill vs `write` helpers |
| `simple_op.rs`        | `SimpleOp` — axes-only reduction kinds (`sum`…`nan_std`)                  |
| `plan.rs`             | `ReadPlan`, `PlannedChunkIo`, `ChunkTouchPolicy` (enum + wire tokens)     |
| `response.rs`         | `QueryResponse`, `QueryExecutionPreview`, `DatasetResolution`             |
| `error.rs`            | `TetError`                                                                |
| `transform_method.rs` | `TransformMethod` enum (`zscore`, `minmax`, `softmax`, …)                 |
| `cell_filter.rs`      | Execute-path cell predicate for tier-A/B folds                            |

## `QueryDocument` shape

Flat keys at the top level (no nested `"operation"` objects):

```json
{ "dataset": "temperature", "mean": [], "selection": { … } }
```

Operations are mutually exclusive per document (one reduction or transform family). Operation objects reject unknown options and mistyped values, and `spill` cannot be combined with an operation. A parsed document serializes to JSON that parses back to the same document.

## `ReadPlan`

Output of planning: logical selection shape, dtype, ordered chunk I/O descriptors (mmap offset, stored length, codec, in-chunk slice). Consumed by `decode` and `materialize`.

## `QueryResponse`

Combines validation result, optional `read_plan`, catalog snapshot, and `execution` block (stats, preview samples, spill paths, warnings).

`operation_reduced_all_finite`, `operation_reduced_any_nan`, and `operation_reduced_any_inf` hold `Vec<Option<bool>>`. `None` serializes as JSON `null` and marks a window below `min_count`.

`operation_argmin_index` and `operation_argmax_index` are `Option<Option<u64>>`: `None` omits the field, and `Some(None)` serializes as `null` when no cells remained. `operation_reduced_argmin` and `operation_reduced_argmax` hold `Vec<Option<u64>>`.
