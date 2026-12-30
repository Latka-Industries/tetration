# `query/engine` — plan + execute orchestration

Glue between planning, materialization, folding, transforms, and spill export. Public planning functions are re-exported at the `query` crate root.

## Files

| File              | Role                                                                       |
| ----------------- | -------------------------------------------------------------------------- |
| `run.rs`          | `plan_query_with_tet_mmap_ex`, `plan_read_for_document`, main execute path |
| `operations.rs`   | Match `Operation` variant → fold / materialize / transform / covariance    |
| `budget.rs`       | `ExecutionBudget`, `MemoryStrategy` (in-core vs spill vs streaming)        |
| `spill_policy.rs` | Temp spill files, sidecar draft paths, path allowlist (`--spill-allow`)    |
| `store.rs`        | Plan and execute against a pinned store-backed `packed.tet`                |

`spill_policy.rs` rejects output paths outside the allowed roots, the source `.tet` (hard links included), anything inside a `.tet.d` package, and symlinks. It creates missing parent directories only after those checks. For a source inside a package, the default root and relative base are the directory holding the package. A bare `.tet` filename resolves against the current directory. `run.rs` adds `tet_path` as a protected source to caller-supplied allowlists.

## Memory strategies

| Strategy                                                  | When                             |
| --------------------------------------------------------- | -------------------------------- |
| `streaming_fold`                                          | Tier-A/B `operation`. Unfiltered scalar `count` uses the plan length, reads payload bytes only for a preview, and skips zone-map / secondary-index loads. |
| `in_memory_materialize` / `temp_spill_materialize`        | Tier-C ops                       |
| `mmap_spill`                                              | Top-level `spill` export         |
| `transform_ram` / `transform_spill` / `transform_sidecar` | `transform` with `write` routing |
| `capped_in_memory`                                        | Preview-only execute             |

`temp_spill_materialize` covers every tier-C op over budget, including filtered integer queries, and computes from the spill mapping.

See [`docs/query_engine.md`](../../../docs/query_engine.md#memory-budget-and-execution-strategies).

## Key exports

- `plan_query_empty`, `plan_query_with_tet_mmap`, `plan_query_with_tet_mmap_ex`, `plan_read_for_document`
- `materialize_read_plan_*` (re-exported from `materialize`)
- `SpillPathAllowlist`, `ExecutionBudget`, `DEFAULT_MEMORY_BUDGET_BYTES`

## Callers

- `execute.rs` — embedder API
- `bin/tet/query.rs` — CLI `-x`
- `ffi` — `tet_query_json`
