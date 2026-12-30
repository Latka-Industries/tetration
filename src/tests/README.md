# `tests/` — integration tests

`#[cfg(test)]` module from [`lib.rs`](../lib.rs). Exercises end-to-end behavior across catalog, query, convert, verify, and CLI — not part of the public API.

## Layout

| File                                                       | Focus                                   |
| ---------------------------------------------------------- | --------------------------------------- |
| `fixture.rs`, `query_fixtures.rs`, `small_tet_fixtures.rs` | Shared `.tet` bytes and query documents |
| `catalog.rs`, `session.rs`, `metadata.rs`                  | Writers, readers, footer metadata       |
| `publish_carry.rs`                                         | Publish carries `CURRENT` forward, with or without GC |
| `merge_metadata.rs`                                        | Metadata kept across multi-part merge   |
| `query.rs`, `fold.rs`, `reduction.rs`, `covariance.rs`     | Query execution and aggregates          |
| `query_wire.rs`, `generated_query.rs`                      | Query wire round trips, validation, and generated query oracles |
| `reduction_matrix*.rs`                                     | Every reduction × dtype × fold path, including GPU hardware cases |
| `null_results.rs`                                          | Null reduction results and their output |
| `output_paths.rs`, `bare_tet_path.rs`, `spill_in_place.rs` | Output path safety, bare filenames, and in-place spill refusal |
| `resolve_axes.rs`, `resolve_selection.rs`, `coord_labels.rs` | Selection resolution and coordinate labels |
| `convert.rs`, `convert_regression.rs`, `export.rs`, `generated_roundtrip.rs` | Foreign format round trips |
| `verify.rs`, `verify_fixtures.rs`, `repair.rs`, `reject_corpus.rs` | Health checks, repair, and reject corpus |
| `cli_output.rs`, `cli_output_results.rs`, `cli_info.rs`, `cli_history.rs`, `cli_convert.rs`, `cli_package.rs`, `cli_run.rs`, `cli_semantics.rs` | CLI formatters and commands |
| `package.rs`, `package_verify.rs`, `publish.rs`, `gc.rs`, `shard.rs`, `store*.rs` | Packages, publish, GC, and store backends |
| `job.rs`, `semantics.rs`, `zone.rs`, `secondary_index.rs`, `stream_zone_fill.rs` | Jobs, declared semantics, zone maps, and indexes |
| `distributed.rs`, `linear_scan_source.rs`, `parallel_overlap.rs`, `parallel_partial_fold.rs` | Distributed folds, retained file handles, and parallel plan checks |
| `concurrent_query.rs`, `device.rs`, `fs_device.rs`         | Concurrency and device routing          |
| `ffi.rs`                                                   | C ABI smoke (feature-gated)             |
| `layout_roundtrip.rs`, `utils.rs`, `variance_simd.rs`, `write_invariants.rs`, `conformance.rs` | Layout, SIMD, write invariants, and the conformance pack |

## Running

```bash
cargo test
cargo test query::          # query module tests
cargo test --lib reduction_matrix  # every reduction across dtypes and fold paths
cargo test --lib --features tetration-gpu cuda_reductions -- --ignored  # needs an NVIDIA GPU
cargo test --lib --features tetration-gpu cuda_multi_reductions -- --ignored  # needs 2+ NVIDIA GPUs
cargo test --lib --features tetration-rocm rocm_reductions -- --ignored  # needs an AMD GPU
cargo test --features tetration-ffi ffi  # FFI tests
```

Fixtures also live under repo [`fixtures/`](../../fixtures/).
