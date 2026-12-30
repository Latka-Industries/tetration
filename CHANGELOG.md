# Changelog

## [Unreleased]

### Changed

- Bench chart page edits publish to GitHub Pages on `main` without rerunning Bench smoke.

## [0.9.0] - 2026-12-30

### Added

- `tet publish --drop DATASET` leaves a published dataset out of the next generation. Jobs accept a matching `drop` list (THI-903).
- `bench-large --nan-frac` and `--inf-frac` inject seeded NaN and ±inf values into the benchmark data.
- `bench-large` times scalar and QC ops single-threaded and in parallel for both the source and `.tet`. `--no-four-way` restores one run per side.
- Opt-in CUDA hardware test sharing its cases with the ROCm test, and `mise cuda-modal` (`scripts/modal_cuda_test.py`) to run it on a Modal T4 (THI-926).
- Multi-GPU sharding tests: `mise cuda-modal-multi` runs `cuda:multi` on two Modal T4s and checks each GPU's share of the work, and CI runs the same cases on fake devices.
- Bench smoke timing history on GitHub Pages via `github-action-benchmark`; `bench-large` now also writes `chart.json` next to `report.json` (THI-896).
- Manual CI bench smoke workflow (`.github/workflows/bench-smoke.yml`, `workflow_dispatch` only): Ubuntu small-tier CPU `bench-large` via `.github/scripts/bench-smoke.sh`, with downloadable `report.md` / `report.json` (THI-895). Large/extra benches stay local.
- The `parse_query_json` fuzz target now checks that every accepted query survives serialization, with new seeds for named axes and pipeline `write` steps. The test suite runs the same check over fixtures and fuzz seeds (THI-918).
- Generated query tests compare windowed, filtered, and metadata-aware queries with a simple reference for every writer. They also check that chunk layout, zone maps, memory budget, and parallelism leave results unchanged (THI-919).
- Generated round-trip tests check that values and metadata survive Parquet, HDF5, and Zarr imports and multi-part package publishes, and that unsupported input is rejected (THI-920).
- `tet query --serve` keeps a `.tet` open and runs one JSON query per stdin line. Each reply includes the in-process elapsed time.

### Changed

- Bench smoke charts record single-threaded and parallel `.tet` and source times for each default op, and the README links the charts from a top badge (THI-934).
- `bench-large` times `.tet` queries through `tet query --serve`, so the reported time excludes process start.
- Transform pass 2 writes dense tiles as contiguous slices. A fully covered dense spill streams those tiles to the file instead of mapping the whole output, and each worker writes its own slice.
- `minmax` and `zscore` collect their paired pass-1 statistics in one scan.
- Unfiltered `count` returns the selection length from the plan. Payload bytes are read only when a preview is requested, and the query skips zone-map and secondary-index loads.
- The benchmark `transform_l2` peer accumulates squares in `f64`.
- `nan_mean`, `nan_std`, `nan_count`, and `inf_count` are faster on data that contains NaN or inf. `any_inf`, `any_nan`, and `all_finite` stop reading once their answer is decided.
- Faster CPU scalar reductions on `f32` and `f64` data. Sums, variances, `nan_mean`, `nan_std`, `any_inf`, `nan_count`, and `inf_count` use vectorized kernels, large raw chunks are read in buffered pieces, and `count` no longer reads payload bytes in out-of-core scans.
- `all_finite`, `any_nan`, and `any_inf` windows with fewer cells than `min_count` return `null`. In Rust these reduced fields are now `Vec<Option<bool>>` (THI-928).
- `arg_min` and `arg_max` return `null` when no cells remain or a window is below `min_count`. They returned 0. A scalar result keeps its key with a `null` value, and the Rust fields now hold `Option<u64>` values (THI-932).
- `correlation` returns NaN for every entry involving a constant variable, including its diagonal. It returned 0, and 1 on the diagonal (THI-931).
- CI moves formatting, FFI header, and Python smoke checks into one quick job, runs FFI tests in the main suite, builds the C example in debug mode, folds the MSRV check into the Linux job, uses `rust-cache`, cancels outdated PR runs, keeps only the newest queued run on `main`, and also triggers on fixture, conformance, header, and script changes.

### Fixed

- The macOS available-memory estimate counts reclaimable file cache, so queries no longer switch to out-of-core mode early. It also reads the kernel directly without spawning `sysctl`.
- Publishing keeps the datasets and metadata already in the package, so appending gives the same result whether or not `tet gc` ran. Overwriting an existing dataset now takes `--replace` (THI-903).
- Zarr export pads partial edge chunks to the full chunk shape, so the importer accepts stores whose chunk size doesn't divide the shape (THI-929).
- HDF5 export writes attributes as strings, which re-import reads back. They were stored as bytes and dropped (THI-930).
- `count`, `var`, and `std` with a GPU `device` now run on the CPU path and report `device_used: cpu` with `gpu_unsupported_op`. They were computed on the host but reported as GPU reductions.
- GPU reductions on `f16` data return previews in `f16_preview`, matching the CPU path.
- Pipelined GPU streaming no longer copies the whole file into memory (THI-915).
- The CUDA memory check now uses free device memory. It used total memory.
- CUDA reductions upload their input once. A failed device allocation or missing CUDA libraries now fall back to the CPU, where they used to panic.

- `spill` output and statistics computed over the memory budget now mark chunks a filter skipped as NaN. They held 0, which changed `median`, `quantile`, and `histogram` results.
- `spill` and transform output can no longer overwrite the source `.tet`, write inside a `.tet.d` package, or write through a symlink. Rejected paths no longer create directories. Default output for a package now goes beside the package (THI-898).
- Executed queries accept a bare `.tet` filename such as `-t data.tet -x` in the CLI, jobs, and the C API (THI-910).
- Filtered integer reads and spills fill skipped chunks with the dataset fill. They used to fail with "unset elements".
- Previews attached to filtered reductions mask every rejected cell like a plain read does, so they no longer depend on chunk layout. Integer previews without a usable fill are unchanged.
- `median` of an even number of equal infinities returns that infinity.
- Streaming session writes now count fill values as nulls in zone maps, so `is_null` and `ne` filters find those cells. Run `tet index` on files written this way by earlier versions (THI-904).
- End-aligned `window` bins now apply padding and report correct `arg_min` and `arg_max` indices. Left-padded rolling windows also report the right index when a pad slot wins (THI-905).
- Transform sidecars keep only the coordinate labels covered by the selection, `align` finds the same coordinates as the rest of the engine, and label `selection` rejects label lists that don't match the axis length (THI-906).
- Multiprocess `median` and other tier-C operations now honor `group_by` and return the same groups as local execution (THI-908).
- `mean`, `min`, `max`, `var`, and `std` return NaN when a filter keeps no cells. They previously returned 0.
- A `selection` with labels and more axes than the dataset now returns an error. It used to panic.
- `selection` labels, `label_filter`, label `group_by`, and secondary indexes no longer borrow coordinate labels that belong to another axis of the same length.
- `materialize_query_transform_ram` and `execute_sharded_tier_c_multiprocess` accept axis names such as `"t"`.
- Transform statistics now use only finite cells, so one NaN or infinity no longer wipes out `zscore`, `center`, `scale`, `l1`, or `l2` output.
- Parquet import converts `int64` and `uint64` values that follow a null to `f64`. Their raw bits used to be stored as `f64` (THI-899).
- Zarr v3 import reads big-endian data correctly and skips arrays with unsupported codecs such as `transpose`, which used to import misplaced values (THI-899).
- HDF5 and NetCDF import stores signed 8-bit data as `i16`, so negative values are kept. They used to be imported as `u8` (THI-899).
- After CF decoding, HDF5 and NetCDF import moves `_FillValue`, `missing_value`, and `fill_value` to inactive `tetration_source_*` attrs, so filters no longer drop valid cells. `missing_value` and `fill_value` cells now decode to NaN too. Use `nan_count` on these datasets (THI-900).
- HDF5 import keeps the full precision of numeric attributes, which used to be rounded to `f32` (THI-900).
- Filtered `softmax` no longer counts rejected cells, and spilled transforms write NaN for chunks a filter skipped.
- `covariance` and `correlation` results now print in quiet, table, and default job output (THI-911).
- `--format table` previews of 2D data build only the rows and columns that hold shown values (THI-911).
- Quiet, table, and default job output now show where a transform wrote its spill or sidecar file (THI-911).
- Quiet, table, and default job output now report whether `align` found the datasets aligned (THI-911).
- Store-backed and `s3://` queries now work when a file's metadata is large enough to be spilled (THI-913).
- Out-of-core scans now read the file that was opened, even after it is replaced on disk, and work when given a `.tet.d` package directory (THI-909).
- Filtered reductions no longer fail when a filter skips the leading chunks or every chunk.
- Fill values, `eq`, and `ne` on `f32` / `f16` now match at the stored precision, so `0.1` finds `0.1`. Equality also treats `-0.0` as `0`.
- Zone maps no longer skip matching chunks when an integer fill is written like `"99.0"`, and indexes no longer drop `eq` matches for 64-bit integers at or above 2^53.
- Per-axis reductions on `u8`, `u16`, `i16`, `u32`, and `u64` now decode the stored type (they were read as `i32`) and return a preview of that type.
- Reads, spills, and reductions with a preview no longer fail with "unset elements" when float data contains NaN. Missing chunks are detected from tile geometry.
- `arg_min` / `arg_max` return the lowest index on ties regardless of chunk layout or parallelism, and skip NaN.
- Publishing several parts together keeps each dataset's attributes, dimension names, coordinates, and category labels. Conflicting metadata for the same dataset now fails the publish and `--dry-run` (THI-901).
- Concurrent publishes of the same local generation can no longer mix up each other's data. A failed publish also releases its lock, so it can be retried right away (THI-902).
- `min` / `max` skip NaN on every CPU path and return NaN when all values are NaN. SIMD paths previously depended on the CPU architecture.
- Out-of-core `count` on `u8`, `u16`, and `i16` no longer undercounts or panics, and out-of-core previews follow row-major order for tiled chunks.
- `i32` sums on ARM64 keep full precision above 2^24, and `u64` sums on x86-64 handle values above `i64::MAX`.
- Parallel reads, fold previews, and transforms now reject read plans with overlapping chunks before writing, and no longer create overlapping mutable references to their output (THI-917).
- Parallel per-axis reductions keep accumulators only for the output cells each active chunk touches. They used to hold a full copy of the output for every chunk, which could exhaust memory (THI-914).
- Integer `spill` export writes directly to the output file without building full copies in memory (THI-916).
- `median`, `quantile`, `histogram`, `covariance`, and `correlation` over the memory budget now compute from the spill file for every dtype. Most of them used to load the whole selection back into memory. Filtered integer queries over budget now spill too and report `temp_spill_materialize` (THI-916).
- `any_nan` / `any_inf` report the full `operation_element_count`, and `var` / `std` / `nan_std` of a single NaN or infinite value return NaN on every path.
- Multiprocess distributed folds no longer fail when a worker's partial result holds NaN or infinity.
- Reductions accept input byte slices at any alignment.
- `median` and `quantile` skip NaN, which previously made their results unpredictable, and `quantile` interpolates correctly between infinite or very large values.
- Queries with named axes or a standalone pipeline `write` step can now be serialized and saved to CLI history. History skips unreadable lines when listing and saving (THI-912).
- Queries now reject unknown or mistyped operation options, such as a misspelled `axes` or a string `histogram.min`, and reject `spill` combined with a reduction. These were silently ignored before (THI-907).
- `histogram` no longer counts NaN or values outside `min`/`max`, and no longer puts every value in the first bin when the range is smaller than about 2e-16.
- `median`, `quantile`, and `histogram` use only the cells a filter keeps, including on integer datasets without a fill value.
- `median`, `quantile`, `histogram`, `covariance`, and `correlation` now work on `f16`, `u32`, and `u64`.
- GPU reductions include chunks that fell back to the CPU, follow the CPU rules for NaN and infinity, and return previews in row-major order. Multi-GPU `var` / `std` no longer panic.
- `tetration-rocm` now runs on AMD GPUs through native HIP. It used to look for NVIDIA's CUDA libraries and crash. Without ROCm, queries fall back to the CPU. `rocm:multi` uses a single device for now (THI-925).
- `transform` with an `execution.device` hint no longer panics.
- Multiprocess distributed reads keep NaN and infinite values and apply `filter` / `label_filter`. Sharded folds refuse per-axis, `group_by`, and `window` reductions, which they had computed as one scalar, and resolve `null_count` fill from the dataset.
- `nan_mean`, `nan_std`, `nan_count`, `inf_count`, and `null_count` now return correct results on the per-axis and windowed fold paths, and on the `f64`, `f16`, and integer scalar fold paths that previously returned NaN or 0.
- `bench-large` source timings now compute only the requested op, so comparisons with `.tet` no longer charge Python for every statistic.

### Notes

- Semver minor from 0.8.3 for the post-0.8.3 audit, CPU, and bench cut (THI-935). Layout / package / C ABI / conformance pack milestone unchanged (**0.7.0**). Breaking query and publish answers: empty `arg_*` and sub-`min_count` boolean windows return `null`; a constant variable `correlation` is NaN; overwriting a published dataset takes `--replace`. Pin **tet-py** and the docs site after crates.io publish.

## [0.8.3] - 2026-10-25

### Added

- cargo-fuzz target `parse_job` (TOML/JSON parse + static validate only; seeds from `fixtures/jobs` + reject stubs); `mise fuzz-job` / `fuzz-job-smoke`; `fuzz-smoke` CI job (THI-651 / THI-650 / #197).
- Crate trust-boundary checklist in `docs/query_engine.md` § JSON security and verify-first / host-owns-paths notes in `docs/job.md` (THI-652 / #197).

### Fixed

- Parallel `cargo test` no longer flakes on HDF5/NetCDF fixture opens (`errno 11` / NetCDF `-101`): `.cargo/config.toml` sets `HDF5_USE_FILE_LOCKING=FALSE` for this repo (#197).

### Notes

- `parse_query_json` corpus: post-0.6 shapes (window, `group_by` labels, align, filter, label-range / `label_filter`) covered via conformance + named stubs; documented in `fuzz/README.md` / fuzz-reseed (no separate pipeline/transform seed ocean this cut).
- Semver patch on the 0.8 line. Layout / package / C ABI / conformance pack milestone unchanged (**0.7.0**). Pin **tet-py** and docs-site **Trust boundaries** guide after crates.io (THI-654 / THI-656).

## [0.8.2] - 2026-10-25

### Added

- `tet run <job.toml|json>` (`--dry-run`, `--root DIR`): run an ordered list of stock `tet` steps from a job file, fail-fast (THI-645 / THI-646 / #191–#194). Closed v1 op set: `info`, `verify`, `repair`, `query` (`doc` or inline `query`), `convert`, `export`, `index`, `semantics.apply` / `scaffold` / `set` / `wizard` / `lint` / `package-write`, `ingest`, `publish`, `compact`, `pack`, `gc`. Not a scheduler or query-pipeline ETL; guide in `docs/job.md`.
- Library `tetration::job` (`parse_job`, `run_job`, `run_job_path`): same executor, quiet and structured, calling the same public APIs as the CLI. Query history is off in jobs; `semantics.wizard` needs `allow_interactive`.
- `tet run --json`: print the full `JobReport` as pretty JSON on stdout; progress, notes, and multi-line step dumps stay on stderr. Works with `--dry-run`. On a step failure the exit code is still 1; stdout carries completed steps plus an `error` object only when at least one step finished (`error.index` is 0-based). Nothing on stdout for first-step / parse / pre-flight errors.
- `StepReport::data` is now filled for every executed step (was convert / export / verify / query only): `info` (the `tet info --json` envelope), `repair`, `index`, `ingest`, `publish` / `compact`, `pack`, `gc`, and `semantics.*` (apply / scaffold / set / wizard / lint / package-write). Library report types are serialized as-is; shapes in `docs/job.md`.
- `Serialize` on `GcPlan`, `PublishValidation`, `PruneReport` (+ `PruneRefusal` / `PruneTarget` / `PruneRefuseReason`), `SemanticsApplyReport` / `StampedDataset`, `SemanticsLintReport` / `SemanticsLintFinding` / `SemanticsLintSeverity` / `SemanticsLintCode`, `WizardResult`, and `ScaffoldFormat`; new `query::cli::info_json_value` (the value behind `format_info_json`).

### Changed

- `tet run` / `tetration::job` UX polish (THI-646): **`info` / `verify` / `query` steps default to quiet** when `quiet` is omitted (`quiet = false` restores full text; `json` / explicit `format` still win; `quiet = true` + `json` / `format` still conflicts). Other ops keep `quiet = false`. `quiet` on those three steps is now `Option<bool>`.
- `tet run` prints `[N/TOTAL] <step>  ok  0.12s` / `plan` (status at end; styled via `cli_pretty` when stderr is a terminal). Quiet one-line results nest as a light vertical kv table on stderr (`UTF8_NO_BORDERS`); multi-line dumps stay on stdout. Plan lines use job-relative paths and clearer query labels (`query dataset=… @ path -x`).
- `JobError::Step` gains `path: Option<PathBuf>`; failing file operations append the resolved absolute path (`step 2 (verify) failed: No such file or directory (os error 2): /abs/path`).
- `tet convert` and `tet run` share one progress-bar template (`cli_pretty::chunk_progress_style`); `QUERY_PREVIEW_DEFAULT` is now one public const in `query::cli`.
- DRY: job + CLI share `convert::resolve_parallel_jobs`, `catalog::open_or_create_package`, and `catalog::resolve_tet_read_path` (new public helpers); `semantics.scaffold` `format` is deserialized straight into `ScaffoldFormat`.

### Fixed

- `open_or_create_package` had a dead `create` branch and a stale `--create` help text: a missing package is always created, an existing non-package path always fails. `--create` / `create = …` are documented as no-ops (behavior unchanged).

### Notes

- Semver patch on the 0.8 line. Layout / package / C ABI / conformance pack milestone unchanged (**0.7.0**). No new Python API yet — pin **tet-py** (`run_job`) and docs site after crates.io publish (THI-648 / THI-649). Docs-site pins (THI-637) stay a follow-up.

## [0.8.1] - 2026-10-24

### Added

- Interactive semantics metadata wizard: `tet semantics wizard` (dialoguer selects, comfy-table UI, scratch mise loop) — empty keeps last selection without inventing defaults (THI-638 / #184).
- Align + label `group_by` bench harness (dual-dataset H5; fair ST/parallel timing) and chunk-aligned `group_by` fast path: kept-axis tile-extent-1 folds reuse scalar slab SIMD so large `group_by` matches scalar sum (#189).
- Human `tet info` / `tet query` tables via `comfy-table` (#185).

### Changed

- Query wire polish: shared op keys / device tokens, `ChunkTouchPolicy` enum, `SimpleOp`, spill/write helpers, serialize DRY (#188).
- Semantics / CLI design tighten: shared helpers, typed lint codes, `DeclareFacts`, id-based wizard select (#186 / #187).

### Notes

- Semver patch on the 0.8 line. Layout / package / C ABI / conformance pack milestone unchanged (**0.7.0**). No new Python API — pin **tet-py** and docs site after crates.io publish. Docs-site pins (THI-637) stay a follow-up.

## [0.8.0] - 2026-10-23

### Added

- `tet semantics apply <path.tet> --from tet-semantics.toml` stamps `dim_names` and string attrs (including `semantics_profile`) into a mutable `.tet` footer. Profile formulas and `[units.*]` stay in the TOML. `coords` is rejected. Sealed `.tet.d` generations are not rewritten in place (THI-633).
- `tet semantics scaffold` emits the combined one-file shape (declare + policy). `scaffold -o` and `apply --annotate` fill live values and comment missing recommended keys. `--from` is never rewritten (THI-639).
- Package `SEMANTICS.json` copies footer `dim_names` (still version 1, ignore-unknown). A dataset with only axis names is included. Fold answers are unchanged (THI-636).

### Changed

- Semantics profile ids are `name.vN`: `media.v1`, `timeseries.v1`, `cf_lite.v1`, `prov_log.v1`. Aliases `media_v1` / `v1.media` (same pattern for the others; `climate_v1` and `cf_lite_v1` → `cf_lite.v1`) still normalize. Open minting is unchanged (THI-634).
- Documented profiles are a `ProfileContract` palette in `catalog::semantics::profiles` (ids, aliases, recommended keys, rate attr, infer hints). Lint / scaffold read the palette; unknown ids stay open-mint (#182).

### Notes

- Semver minor on the 0.7 line for the one-file TOML apply cut (THI-632). Layout / package / C ABI / conformance pack milestone unchanged (**0.7.0**). No new Python API — pin **tet-py** and docs site after crates.io publish. Wizard (THI-638) and docs-site pins (THI-637) stay follow-ups.

## [0.7.3] - 2026-10-23

### Added

- Semantics **profile registry** docs ([`docs/semantics_profiles.md`](docs/semantics_profiles.md)): contracts for `media_v1`, `timeseries_v1`, `cf_lite_v1`, `prov_log_v1` (legacy `climate_v1` → `cf_lite_v1`); open id minting; fold-inert reminder (THI-623 / THI-612)
- Optional declare-only package **`SEMANTICS.json`** beside sealed generations (`PackageSemanticsV1`, MANIFEST `semantics` / `semantics_sha256`, verify, `tet semantics package-write` / `package-show`); ignore-unknown; not read by query (THI-620 / THI-612)
- Semantics **policy linter** (`lint_declared_semantics` / `tet semantics lint`) + reference snippets under [`docs/semantics_snippets/`](docs/semantics_snippets/) (THI-621 / THI-612)
- Richer PROV-shaped history: optional `HistoryEvent` fields `agent` / `activity` / `entity`, `with_prov` helper, ignore-unknown history keys (THI-624 / THI-612)

### Changed

- Refactor: `catalog::semantics` module (`declare` / `profiles` / `lint`) — profile recommended-key tables live in `profiles.rs` for later registry PRs (#175)

### Notes

- Semver patch on the 0.7 line. Layout / package / C ABI / conformance pack milestone unchanged (**0.7.0**). No new Python API — pin **tet-py** after crates.io publish. One-file TOML `apply` (dims + attrs) deferred to **0.8.0**.

## [0.7.2] - 2026-10-23

### Added

- Distributed dense materialize / tier-C / transform on the thin protocol (THI-617): sparse [`DenseShardPartial`](src/query/distributed/dense.rs) assemble; in-process `execute_sharded_materialize_local` / `execute_sharded_tier_c_local` / `execute_sharded_transform_ram_local`; multiprocess materialize + tier-C via `tet worker`. Spill/sidecar/switch stay refused (`write: ram` only). RFC: [`docs/distributed_boundary.md`](docs/distributed_boundary.md).

### Notes

- Semver patch on the 0.7 line. Layout / package / C ABI / conformance pack milestone unchanged (**0.7.0**). No new Python API — pin **tet-py** after crates.io publish. Multiprocess transform stats broadcast and distributed spill remain deferred.

## [0.7.1] - 2026-10-22

### Added

- Distributed product boundary RFC ([`docs/distributed_boundary.md`](docs/distributed_boundary.md)): stay format + thin protocol; spill/sidecar/switch remain refuse-only on the distributed path (THI-615 / THI-616).
- Localhost N-process harness: `tet worker` runs one `WorkerJobV1` → `WorkerPartialV1`; `execute_sharded_scalar_fold_multiprocess` / `MultiprocessFoldOpts` spawn N workers and merge partials (THI-618). Integration test `tests/distributed_multiprocess.rs`; `mise distributed:smoke`.

### Fixed

- Out-of-core **window** folds no longer select `linear_scan` (which has no window path and forced single-threaded sequential scatter). Multi-chunk OOC windows keep Rayon parallel chunk fold, matching in-core behavior on hosts where the selection exceeds RAM headroom (THI-628).

### Notes

- Semver patch on the 0.7 line. Layout / package / C ABI / conformance pack milestone unchanged (**0.7.0**). No new Python API — pin **tet-py** after crates.io publish.

## [0.7.0] - 2026-10-22

### Added

- Embed zone maps + secondary indexes **inside** the sealed `.tet` as THST footer spills (`history_version = 2`): `zone_maps_ref` / `secondary_index_ref` point at UTF-8 `ZONE.json` / `INDEX.json` blobs in the image ([`docs/embedded_indexes.md`](docs/embedded_indexes.md), THI-627).
- `embed_indexes_in_tet` writer API; package + store seal embed into `packed.tet` and keep generation sidecars as transitional mirrors.
- Convert and writer commit auto-embed ZONE/INDEX into standalone `.tet` output (write-time zone stats; no second payload scan for zones).
- Query discovery prefers embedded spills, then sidecars — standalone `.tet` / `tet pack` output can pushdown without a `.tet.d` package.
- `tet index` / `tet index --clear` to (re)embed or drop spills on an existing file.
- Conformance pack milestone **0.7.0** (`embedded_zone.tet` verify + filtered sum).
- Fuzz target `secondary_index_seal` (`mise fuzz-index-seal`) builds a tiny packed `.tet` from mutated tiles and runs seal-time INDEX / embed.

### Changed

- Standalone embed (convert / writer / `tet index`) no longer SHA-256s the full `.tet` for `packed_sha256`; writes an all-zero placeholder. Package seal still hashes the pre-spill image for MANIFEST / sidecar binding.
- Value-postings seal streams elements and aborts at the cardinality cap instead of collecting every distinct value in a chunk first (multi-GiB float converts no longer thrash on the first tile). Zone stats during parallel streaming write run in the fill workers.

### Notes

- Semver **minor**: layout theme (footer framing). `layout_version` stays **1**; `history_version = 2` when embeds are present (v1-only readers refuse). Package / C ABI unchanged. Pin **tet-py** separately after crates.io publish.

## [0.6.6] - 2026-10-21

### Added

- Optional `coord_label_postings` kind in `INDEX.json` + closed `label_filter: { axis, eq }` wire: pandas-style footer label equality with chunk allow-list skip; AND with cell `filter`; missing index falls back to footer scan (THI-614). See [`docs/secondary_indexes.md`](docs/secondary_indexes.md).
- `mise bench:index*` label-eq present/missing case on the sorted-axis fixture; fuzz seeds for `coord_label_postings` and `label_filter`.

### Fixed

- Query against a `.tet.d` package root now loads generation `ZONE.json` / `INDEX.json` sidecars (same as `packed.tet`). CLI `-t pkg.tet.d` was planning without index pushdown; answers were correct but read every chunk. Standalone `.tet` and store pins unchanged.
- Query no longer SHA-256s the entire sealed `packed.tet` just to accept `INDEX.json` (manifest hash of the sidecar + matching `packed_sha256` strings is enough). That full-file hash was dominating every indexed query on multi-GiB packages; deep verify still recomputes the index from the image.
- Out-of-core folds with `label_filter` or cell `filter` no longer take the contiguous byte-stream (`linear_scan`) path, which ignored per-element predicates and could return wrong sums when INDEX was absent.

### Notes

- Semver patch on the 0.6 line. Layout / package / C ABI / conformance pack milestone unchanged (**0.6.3**). PyPI **tet-py 0.6.6** pins this crate.

## [0.6.5] - 2026-10-21

### Added

- Optional `sorted_axis_range` kind in `INDEX.json`: monotonic numeric footer coords → chunk allow-list for axis range selection; missing index falls back to geometry only (THI-613). See [`docs/secondary_indexes.md`](docs/secondary_indexes.md).
- `mise bench:index` (small ≈16 MiB select + large ≈0.4 GiB) vs HDF5+NumPy for sealed range sum accuracy/speed.
- Fuzz: `secondary_index_json` target + label-range query seeds; `fuzz-clean` / `fuzz-reseed` live in `fuzz/scripts/` (mise calls them).

### Changed

- Fold: sum-only SIMD for Sum/Mean; dense multi-dim contiguous slab path for row-chunked tiles; default Rayon fold off below 32 MiB logical selection (explicit `fold_parallel: true` still wins).

### Notes

- Semver patch on the 0.6 line. Layout / package / C ABI / conformance pack milestone unchanged (**0.6.3**). PyPI **tet-py 0.6.5** pins this crate.

## [0.6.4] - 2026-10-21

### Changed

- Hygiene after the 0.6.0–0.6.3 window / align / label `group_by` / pad wave (THI-607): DRY query / window / fold module boundaries, clippy pedantic cleanups, and fuzz growth for `window` `pad` / `step` / `align` / `min_count` parse + geometry edges.
- Fixture / `mise bench:*` matrix covers scalar + QC, windows, and transforms with fair source peers; `bench:scalar`, `bench:transforms`, `bench:windows`, and `bench:full` (≥1 hour) (THI-608).
- `write: switch` over budget uses an ephemeral cache spill (`TempSpillFile`) that is deleted when the query ends — same contract as materialize temp spills; durable export still requires `write: spill` or an explicit path (THI-608).

### Notes

- Semver patch: hygiene + benches + spill cleanup only. Layout / query wire / conformance pack milestone unchanged (**0.6.3**). **tet-py 0.6.4** pins this crate.

## [0.6.3] - 2026-10-21

### Added

- Query wire **`window`** edge controls: closed optional `pad` (`none` / `0` / `nan` / `fill`), `step` (rolling stride; refuse on bins), `align` (`start` / `end`), and `min_count` (THI-606). Windowed tier-A/B folds accept all wire dtypes (drops the 0.6.0 f32-only gate). Conformance pack milestone **0.6.3**.

### Notes

- Semver patch on the 0.6 line. PyPI **tet-py 0.6.3** pins this crate.

## [0.6.2] - 2026-10-21

### Added

- Query wire **`group_by` labels form**: `{ "by": "labels", "axes": [...] }` collapses repeated footer coordinate labels into one group per distinct value (THI-596). Array form (one group per axis index) is unchanged. Missing coords fail closed. Conformance pack milestone **0.6.2**.

### Notes

- Semver patch on the 0.6 line. PyPI **tet-py 0.6.2** pins this crate.

## [0.6.1] - 2026-10-21

### Added

- Query wire **`align`**: closed `{ with, axes }` comparing two catalog datasets in one sealed package for axis extent / dim-name / coordinate-label agreement (THI-594). Mismatch is a structured `execution.alignment` result (not a silent read). Not a join or new array. Mutually exclusive with selection / filter / group_by / window / reduction / pipeline / spill / write.

### Changed

- `window.mode` wire tokens renamed to **`bins`** (non-overlapping chunks of `size`) and **`rolling`** (length-`size`, step 1). Legacy `tumbling` / `sliding` are **reject-closed** with a migration hint (THI-594). Conformance pack milestone **0.6.1**.

### Notes

- Semver patch on the 0.6 line. PyPI **tet-py 0.6.1** pins this crate.

## [0.6.0] - 2026-10-21

### Added

- Query wire **`window`**: closed `{ axis, size, mode }` (`tumbling` | `sliding`) for windowed tier-A/B reductions along one named axis on a sealed generation (THI-595). Empty reduction axes reduce only within each window; `execution.window_count` reports the window axis length. Not valid with `group_by`, transform, covariance/correlation, or materialize-required ops. Pipeline reduce steps may carry `window`. Conformance pack milestone **0.6.0** adds accept + reject fixtures.

### Notes

- Semver minor: first query-wire change since the 0.5.2 SPEC freeze. PyPI **tet-py 0.6.0** pins this crate.

## [0.5.4] - 2026-10-20

### Changed

- Hygiene (THI-604 / THI-599): drop several `clippy::allow`s (wildcard SSE imports, float_cmp, int_plus_one); centralize `usize→f64` fold casts; `ExportError::Io` is transparent `std::io::Error`; HDF5/NetCDF convert/export map library errors via `From`; optional **`tetration-cli`** feature gates `clap` / `indicatif` (still in default; required for the `tet` binary).
- Fuzz: new `parse_query_json` target + corpus seeds from fixtures / conformance reject queries (`mise fuzz-query`).

### Notes

- Semver patch: crate hygiene + fuzz coverage only. Layout / query ABI / conformance pack milestone unchanged (**0.5.3**). PyPI **tet-py 0.5.4** pins this crate.

## [0.5.3] - 2026-10-20

### Changed

- Conformance pack `spec_milestone` **0.5.3**: more accept cases (u32/f16 mean+var, sample strided mean, large verify, element_count), full legacy reject_verify set, and expanded closed-wire reject_query fixtures (THI-605).

### Notes

- Semver patch: conformance coverage grow only. Layout / query ABI unchanged. PyPI **tet-py 0.5.3** pins this crate.

## [0.5.2] - 2026-10-20

### Added

- Normative SPEC draft at [`SPEC/README.md`](SPEC/README.md): layout v1, writer protocol v2, query JSON/TOML wire (closed keys / limits / tiers), and C ABI versioning, with a one-paragraph “compatible reader” definition. Detailed tables remain in `docs/` (THI-586).
- Compatibility / capability-flag policy at [`SPEC/COMPATIBILITY.md`](SPEC/COMPATIBILITY.md): frozen vs evolvable bits, refuse vs may-ignore, independent version axes (layout / query / package / ABI), and 2046-reader examples (THI-587).
- Conformance pack [`conformance/`](conformance/README.md) (`manifest.v1.json` accept + reject_verify + reject_query) with CI gate `cargo test --lib conformance` (THI-592).
- Optional Python stdlib smoke reader [`conformance/smoke/read_catalog_chunk.py`](conformance/smoke/read_catalog_chunk.py) — catalog + one raw `f32` chunk without the Rust crate (THI-589).

### Changed

- `tet semantics scaffold` (empty attrs) emits a single docs URL — `https://docs.tetration.sh/guides/semantics/` — matching the site guide that now includes worked examples. Removed `SEMANTICS_EXAMPLES_URL` (THI-600).
- Scaffold policy stubs use bare keys (`[profiles.media_v1]`, JSON map keyed the same way) instead of `[profiles."dotted.key"]` or a spare `id` field. Recommended profile ids are `media_v1` / `timeseries_v1` / `climate_v1` (THI-601).

### Notes

- Semver patch: SPEC + conformance milestone. Query engine answers unchanged. PyPI **tet-py** stays on **0.5.1** until THI-591 (pin after crates.io shows 0.5.2).

## [0.5.1] - 2026-10-20

### Added

- Declared science/media attrs helpers (`tetration::catalog::{set_dataset_attrs, scaffold_policy, …}`), `tet semantics scaffold` / `set`, and recording fixture `fixtures/small/tet/recording.tet`. Attrs do not change fold/query answers by themselves; interpretation stays in caller policy (`docs/semantics.md`) (THI-583).
- Docs for declared vs caller policy: crate [`docs/semantics.md`](docs/semantics.md) examples, roadmap Phase 16 ship note, site guides at `docs.tetration.sh/guides/semantics/` (THI-582).

### Notes

- Semver patch: additive metadata/CLI; query engine unchanged when semantics are missing. PyPI **tet-py** stays on **0.5.0** until THI-585.

## [0.5.0] - 2026-10-20

### Added

- Distributed fold library path (`tetration::query::distributed`): split a `ReadPlan` into contiguous or interleaved chunk shards, JSON worker job/partial types (`WorkerJobV1`, protocol v1), merge associative tier-A/B `FoldPartialState` (same combine laws as parallel/GPU host merge), and an in-process multi-shard harness. Workers must share one pinned generation. Spill/sidecar/switch write targets are refused on this path (RAM partials only) (THI-576, THI-575, THI-577).

### Notes

- No RPC cluster runtime. Tier-C ops (median/quantile/histogram/…) and transforms stay single-process. Semver minor: additive API; crate version was 0.4.5.

## [0.4.5] - 2026-10-20

### Added

- Optional value-posting index at compact/publish (`generations/<G>/INDEX.json`) for an exact `filter.eq` on a dataset with at most 64 distinct non-null values. A missing or unusable index falls back to zone maps and does not change answers. Drops are `ReadPlan.index_filter_skipped_chunks`; `zone_filter_skipped_chunks` stays zone-map-only. Verify warns when the manifest omits the field, and errors when a claimed blob is missing, hashed wrong, or (`--deep`) stale (THI-568, THI-571, THI-570).

## [0.4.4] - 2026-10-19

### Added

- Element-wise `filter` on cells inside chunks the zone map kept. Chunk skip from 0.4.1 is unchanged (`ReadPlan.zone_filter_skipped_chunks`). Tier-A/B folds ignore non-matching cells. Materialize and transform keep the selection shape: non-matches are NaN for `f16`/`f32`/`f64`, or the dataset fill for integers. Integer materialize under `filter` without `_FillValue`, `missing_value`, or `fill_value` is refused (THI-563–THI-565).

## [0.4.3] - 2026-10-19

### Added

- `prune_store` / `CachingStore::prune`: dry-run by default. Apply drops leftover staging and sealed generations older than `CURRENT` / `CURRENT-1`. Open pins and a live `publishing/<G>` claim are refused. Does not write `CURRENT` (THI-557).
- `tet gc s3://bucket/prefix` (feature `tetration-s3`, credentials `TETRATION_S3_*`): same retention. `--protect-generation G` or `?generation=G` keeps a `packed.tet` an open pin in another process still needs. Local `.tet.d` `tet gc` is unchanged (THI-559).

## [0.4.2] - 2026-10-19

### Added

- Closed `group_by` on a query document: dimension names or indices that partition rank with one reduction. Tier-A/B folds stream per group (`memory_strategy = streaming_fold`); tier-C still materializes. `execution.group_count` is the product of the group axes' logical extents (THI-552).
- Optional `pipeline` array that lowers onto the same document: `select`, then `filter`, then one reduction, then `spill` or `write`. Unknown steps, repeats, and out-of-order stages are rejected. At most eight steps (THI-553).

## [0.4.1] - 2026-10-19

### Added

- Query value filter (`filter` wire key): closed compare / null predicates on cell values (`eq`/`ne`/`lt`/`le`/`gt`/`ge`, `is_null`/`is_not_null`). Planner conservatively skips chunks whose zone min/max/null cannot match; missing `ZONE.json` means no skip. `ReadPlan.zone_filter_skipped_chunks` reports drops on plan and execute (THI-543–THI-547).

## [0.4.0] - 2026-10-18

### Added

- Per-chunk min/max/null zone maps at compact/publish. Stats are written to `generations/<G>/ZONE.json` for the sealed image and recomputed for the next generation. Staging parts are left unchanged. `tet verify` treats `MANIFEST.zone_maps = "required"` as an error when the file is missing, hashed wrong, or (with `--deep`) stale, and warns when an older generation has no zone maps (THI-473).

### Changed

- **Breaking (0.4.0):** `ReadPlan.logical_f32_element_count` is `logical_element_count` (public field and JSON key). The count is every dtype. This release still accepts the old JSON key on input. `materialize_read_plan_f32_le` is unchanged (THI-540).
- **Breaking (0.4.0):** removed the `tetration::query` re-exports of CLI history, `tet info` text, and `format_query_response` / `format_query_stderr_hints` that 0.3.8 deprecated. The formatters remain on `tetration::query::cli` for the `tet` binary. Embedders use `prelude` and `execute_query_*` (THI-541).

## [0.3.8] - 2026-10-18

### Changed

- `f16` and `f64` materialize, spill, fold, and preview share one macro. Behavior is unchanged (THI-537).
- Matchable package failures (`CURRENT` missing, bad session or part id, unsealed part, ingest source missing or empty) are `CatalogError` variants. Display text is unchanged (THI-538).
- `tetration::query` history, info, and response formatters are deprecated. They still compile. `prelude` and `execute_query_*` are the embed path. Removal is 0.4.0 (THI-539).

## [0.3.7] - 2026-10-18

### Added

- Clearer publish overlap rejects: `CatalogError::ClaimOverlap` reports part ids, dataset name, and chunk ranges (THI-526)
- `tet publish --dry-run` / `dry_run_publish_parts`: claim and schema checks only; no seal or `CURRENT` flip (THI-527)
- Identical-byte claim overlaps allowed at publish (idempotent retry via `part_sha256` or matching chunk bytes); differing bytes still reject (THI-528)
- Opt-in `tet publish --replace DATASET` / `PublishPartsOptions::replace` for dtype/shape change vs sealed `CURRENT` on G+1; default remains reject; sealed G untouched (THI-529)
- Disjoint shard claims: `DatasetClaim::ranges`, `TetShardWriter::push_dataset_with_claim`; merge unions complementary same-name tiles (THI-532)

### Changed

- Writer protocol decision E: identical-overlap OK; opt-in replace for schema change (never mutate sealed G)
- Crate authors email → `tensor@tetration.sh`

## [0.3.6] - 2026-10-18

### Added

- `tet pack --remove-package` / `TetPackage::pack_generation_with`: after a verified copy to a standalone `.tet`, optionally delete the source `.tet.d` (THI-518)
- `tet gc` / `TetPackage::gc`: dry-run by default; `--apply` drops leftover staging and sealed generations older than `CURRENT` / `CURRENT-1` (THI-521)
- `tet publish --abort --generation G`: drop a stuck `publishing/<G>/` lock; refuses `CURRENT` (THI-522)

## [0.3.5] - 2026-10-17

### Added

- `tet convert` reads a Zarr v2 or v3 prefix on `s3://` one chunk at a time. The `.tet` matches a local-directory convert of the same store. A single-file `s3://bucket/file.ext` still downloads the whole object (`tetration-s3`, `TETRATION_S3_ENDPOINT`) (THI-516)

## [0.3.4] - 2026-10-17

### Added

- `open_s3_package` and `tet query -t s3://bucket/prefix` pin one generation and read it through the existing range planner (`tetration-s3`, `TETRATION_S3_ENDPOINT`, optional `?generation=N`). The query fetches the catalog and the chunks it touches (THI-517)

## [0.3.3] - 2026-10-17

### Added

- Optional `BlockCache` / `CachingStore`: remember packed.tet range reads by `(generation_id, offset)`; cache is off unless wrapped; a new pin does not reuse another generation’s blocks (THI-501)
- `tet convert s3://bucket/object.ext` downloads one foreign file and runs the existing importer (`tetration-s3`, `TETRATION_S3_ENDPOINT`). Zarr prefixes are rejected (THI-502)

## [0.3.2] - 2026-10-17

### Added

- Cross-host exclusive claim on `publishing/<G>` for `PackageStore`: heartbeat, stale window, and force-only takeover so a second host cannot flip `CURRENT` (THI-500)

## [0.3.1] - 2026-10-17

### Added

- Optional `tetration-s3` feature: `S3Store` / `S3Config` speak `PackageStore` against an S3-compatible bucket (path-style, ETag conditional put). Tests use local MinIO and skip unless `TETRATION_S3_ENDPOINT` is set (THI-499)
- `stage_part`, `seal_staged_generation`, and `publish_staged_parts`: N writers upload parts, one CAS publish. A lost precondition leaves the previous `CURRENT` and its `packed.tet` (THI-471)

### Changed

- A query keeps the generation it opened. A newer `CURRENT` is invisible until the next open. Replacing the pinned `packed.tet` is not a new generation (roadmap, layout, query docs, `tet query` help, and the pin rustdoc; THI-472)

## [0.3.0] - 2026-10-17

### Added

- `PackageStore` trait (`ReadAt` / `WritePart` / `PublishGeneration`) with `LocalStore` (`.tet.d`) and `MemoryStore` (THI-469)
- URI parse + range-read planner: `parse_tet_uri`, `pin_packed_tet`, catalog/chunk `read_at` plans, store-backed query execute (THI-470)
- `TetPackagePin` / `pin_current` / `pin_generation` so readers keep one sealed generation for the life of a handle (THI-498)

### Changed

- Pedantic clippy: `NetCDF` doc backticks; case-insensitive `.tet` / `.tet.d` URI suffixes (left `cast_*` alone)

## [0.2.3] - 2026-10-16

### Added

- `tet export` writes HDF5 and NetCDF-4 beside Zarr v3 (`export_tet`, feature-gated like convert; THI-491)

## [0.2.2] - 2026-10-16

### Added

- `tet convert` reports skipped datasets (`ConvertReport.skipped`, stderr lines) and `--strict` fails before writing when any array was skipped (THI-485)
- `tet convert` imports NumPy `.npy` and multi-member `.npz` (THI-486)
- `tet convert` imports CSV and TSV, with text columns stored as integer category codes (THI-488, THI-492)
- `tet convert` imports Zarr v2 stores beside v3 (THI-490)
- `tet convert` imports Parquet behind the `tetration-parquet` feature (THI-489)
- `tet convert --chunk-mib N` retile imports to about N MiB along the leading axis (THI-487)

### Changed

- Convert rustdoc now matches those importers: Zarr v2, multi-member `.npz`, CSV categories, and Parquet

## [0.2.1] - 2026-10-15

### Added

- Package verify rejects a missing `CURRENT` when sealed `generations/` exist; finding-code tables in CLI / writer-protocol docs (THI-480)
- Mid-publish crash tests: torn `publishing/` and rename-before-`set_current` keep the prior generation readable
- cargo-fuzz target `verify_tet_package` (`mise fuzz-package` / `fuzz-package-smoke`; THI-481)

### Changed

- Split long verify, recommendation, and CLI dispatch functions (`clippy::too_many_lines`)

## [0.2.0] - 2026-10-15

### Added

- **Writer protocol v2** (local packages): `.tet.d` with `PROTOCOL` / `CURRENT` / `staging` / `generations` / `publishing` ([`docs/writer_protocol_v2.md`](docs/writer_protocol_v2.md); THI-462 / THI-468)
- [`TetPackage`](src/catalog/package.rs) — create/open, publish locks, seal generation, `pack_generation`, `next_generation`
- [`TetShardWriter`](src/catalog/shard.rs) / `PartMeta` — concurrent staging parts (THI-463)
- [`publish_parts`](src/catalog/shard.rs) / `merge_tet_files` — freeze part ids → packed layout-v1 → flip `CURRENT` (THI-464)
- [`ingest_tet_file`](src/catalog/shard.rs) — stage an existing `.tet` as a sealed part
- [`verify_tet_package`](src/verify/package.rs) — PROTOCOL / CURRENT / MANIFEST / packed SHA + layout checks; stale publish quarantine (THI-466)
- CLI: `tet ingest` / `tet publish` / `tet compact` (publish alias) / `tet pack`; `tet info` / `tet query -t` / `tet verify` accept `.tet.d` (THI-467)
- Repair code `quarantine_publish` for stale `publishing/<G>/` locks
- Package reject / proptest coverage (`src/tests/package_verify.rs`); CLI smoke ingest → publish → query → pack

### Changed

- Pedantic clippy nits outside `cast_*` (duration units, heap SHA buffer, SIMD `pointer::cast` / wildcard allows)

## [0.1.12] - 2026-10-15

### Added

- Selection-size preflight on `materialize_query_selection` (same `ExecutionBudget` resolution as transform `write: ram`) plus `estimate_query_selection_bytes` (THI-16 / [#19](https://github.com/Latka-Industries/tetration/issues/19))
- `DenseBuffer` variants **`F16` / `U32` / `U64`** on embedder materialize (THI-15 / [#20](https://github.com/Latka-Industries/tetration/issues/20))
- Transform `write: sidecar` persists the draft through [`TetWriterSession`](src/catalog/session.rs) (THI-61); `TetWriterSession::push_history` for full history rows

### Changed

- Pedantic clippy cleanups outside `cast_*` (GPU streaming fold args, catalog summary split, CUDA docs/`is_ok_and`)

## [0.1.11] - 2026-10-15

### Added

- **cargo-fuzz** harness over `verify_tet_bytes` (`fuzz/`, `mise fuzz` / `mise fuzz-smoke`)
- Structured **write → plan/decode** offset invariants (`proptest` in `src/tests/write_invariants.rs`)
- Conformance **reject** corpus for TIDX / payload faults (`fixtures/small/tet/reject/`, `src/tests/reject_corpus.rs`)
- Manual CI fuzz smoke workflow (`.github/workflows/fuzz-smoke.yml`, `workflow_dispatch` only)

### Changed

- Dropped redundant release **Build** job from the PR CI matrix (Test Suite + MSRV only)
- CI `paths-ignore` for markdown / LICENSE / `.gitignore` so doc-only pushes skip the matrix
- Docs: fuzz README, verify module README, changelog / README version pins

## [0.1.10] - 2026-10-13

### Added

- Catalog session writers: `TetDatasetWrite::f64_row_major` / `row_major(dtype, …)` and matching `TetDatasetStreamSpec` helpers for any supported wire dtype
- Session tests for `f64`, `i32`, streaming `f64`, and bad-dtype rejection
- `CHANGELOG.md`; homepage / docs links → [docs.tetration.sh](https://docs.tetration.sh)

### Changed

- GitHub Release workflow publishes non-draft releases (`draft: false`)
- `hdf5-metno-sys` / lockfile refresh for Homebrew HDF5 **2.2**
- Clippy cleanups (`as_chunks_mut` in CF decode, pedantic nits in embed materialize / fold)
- README to-do list; tet-py references in `README.md`, `docs/ffi.md`, and `docs/query_engine.md`

## [0.1.9] - 2026-05-29

### Added

- Transform **`write: sidecar`** — publish a derived one-chunk `.tet` beside the source file
- Embedder dense export: `materialize_query_selection`, `materialize_query_transform_ram`, `DenseMaterializeOutcome` / `DenseBuffer` ([`embed_materialize.rs`](src/query/embed_materialize.rs))

### Changed

- Docs for sidecar transform and embedder dense export paths

## [0.1.8] - 2026-05-29

### Fixed

- `nan_mean` / `nan_std` on strided chunks now use the NaN-skipping fold path

## [0.1.7] - 2026-05-29

### Added

- Unified **`transform`** wire (`zscore`, `minmax`, `l1`/`l2`, `center`, `scale`, `log1p`, `sqrt`, `softmax`) with `write` routing (`ram`, `spill`, `switch`)
- `nan_mean`, `nan_std`, and div-by-zero index warnings on transforms
- `any_inf` tier-A/B reduction
- [`docs/cli.md`](docs/cli.md) — CLI reference split out of README
- Per-module READMEs under `src/`

### Fixed

- `nan_mean` / `nan_std` empty-selection fold edge case; Windows `extern` block

## [0.1.6] - 2026-05-27

### Added

- **C ABI** (`tetration-ffi`): `tet_open`, `tet_query_json`, `tet_summary_json`, `tet_verify_json` — [`include/tetration.h`](include/tetration.h), [`docs/ffi.md`](docs/ffi.md)
- Release archives: per-platform `tetration-ffi` tarballs on tag push

## [0.1.5] - 2026-05-27

### Added

- **Phase 10 GPU (experimental):** `execution.device` / `tet query --device` — Metal (`tetration-metal`), CUDA (`tetration-gpu`), streaming fold, multi-GPU sharding when host RAM is tight

## [0.1.4] - 2026-05-27

### Added

- **TOML query profiles** — `parse_query_toml`, CLI auto-detect, paired fixtures in [`fixtures/queries/`](fixtures/queries/)
- `tet query --format table` for ASCII table output

## [0.1.3] - 2026-05-26

### Added

- **Phase 9 ops:** `nan_count`, `inf_count`, `null_count`, `covariance`, `correlation`, histogram caller `min`/`max`
- Named axes (`dim_names`), coord label slicing (`start_label` / `stop_label`)
- **`tet export`** — `.tet` → Zarr v3 directory store

## [0.1.2] - 2026-05-26

### Added

- Wire dtypes **`u8`**, **`u16`**, **`i16`**, **`u32`**, **`f16`**, **`u64`** end-to-end (convert, fold, materialize)
- **`tet verify`** / **`tet repair`**; `tet verify --deep` full chunk decode
- THST footer metadata, dataset attrs, streaming `TetWriterSession::commit_with_fill`
- Bulk SIMD folds for all wire dtypes; tracked [`fixtures/small/tet/`](fixtures/small/tet/)

## [0.1.1] - 2026-05-25

### Added

- [crates.io](https://crates.io/crates/tetration) publish and Homebrew tap on `v*` tag
- Out-of-core linear scan + SIMD bulk fold for large dense raw selections
- Flat JSON query wire; `tet qhist`, plan/stats/table output modes

## [0.1.0] - 2026-04-02

### Added

- Initial public release: layout v1 `.tet`, mmap read planning, JSON query engine, `tet convert` (HDF5 / NetCDF / Zarr v3), `tet info` / `tet query`
