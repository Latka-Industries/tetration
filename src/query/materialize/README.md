# `query/materialize` — logical dense buffers

Decode planned chunks into **row-major logical tensors** (or spill files) for reductions, previews, transforms, and covariance.

## Entry points

Per-dtype materialize + spill:

- `materialize_read_plan_f32_le` (+ `_into`, `_parallel` variants)
- `f64`, `f16`, and integer paths via `int/`

The `_parallel` variants check before any write that planned chunks cover distinct cells. A repeated `chunk_index`, or a logical shape smaller than the selection, is an error. Workers then write single cells through `decode/scatter_sink.rs`.

## Files

| File / dir                   | Role                                                  |
| ---------------------------- | ----------------------------------------------------- |
| `f32.rs`, `float.rs`         | `f32` decode + scatter; shared `f16` / `f64` path     |
| `int/`                       | `u8`–`i64` materialize and integer folds              |
| `logical.rs`                 | `MaterializedLogical` — type-erased backing for stats |
| `selection.rs`               | Build logical view from materialized or spill file    |
| `parallel.rs`                | Rayon chunk workers; rejects overlapping chunks first |
| `shared.rs`                  | Common decode loop helpers                            |
| `validate.rs`                | Geometry checks before allocate                       |
| `stats.rs`                   | Tier-C statistics, in RAM or inside a spill mapping   |
| `covariance.rs`              | Pairwise covariance / correlation matrices (constant variables correlate as NaN) |
| `types.rs`                   | `DecodePreviewBundle`, backing enums                  |

Spill export decodes every dtype directly into the output mapping. Spilled tier-C statistics run on the stored dtype inside the mapping. Per-axis statistics gather one output cell's values at a time, using a scratch file above 8 MiB.

## Outcomes

- **In-core:** `MaterializeReadPlanF32IntoOutcome` with preview samples
- **Spill:** `spill_read_plan_*` writes raw logical bytes to `WriteHints` path through a staged file in the same directory, then renames it into place. Symlink targets are refused.
- **Fold without full dense RAM:** delegates to `fold/` via `dispatch.rs`

## Related

- Budget choice: `engine/budget.rs`
- After materialize: `fold/reduction`, `transform/apply`
