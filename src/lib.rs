//! **tetration** — Rust library for the Tetration mmap-oriented chunked tensor format.
//!
//! Public API: [`catalog`], [`convert`], [`export`], [`job`], [`layout`], [`query`], [`verify`],
//! [`repair`], and [`prelude`] for common embedder imports. [`convert`] imports HDF5, `NetCDF`, Zarr v2/v3,
//! `NumPy`, CSV, and Parquet into one `.tet`. [`export`] writes Zarr v3, HDF5, and `NetCDF` from an
//! existing `.tet`. The companion CLI is **`tet`** (`src/bin/tet.rs`, `src/bin/tet/`).
//!
//! Package reads pin one sealed generation and do not follow a newer `CURRENT` mid-query.
//! `S3Store` (feature `tetration-s3`) is an optional S3-compatible backend for that same store.
//! Cross-host publish uses an exclusive `publishing/<G>` claim ([`PublishOptions`](catalog::PublishOptions)).
//! Optional [`CachingStore`](catalog::CachingStore) remembers packed ranges by generation + offset.
//! [`convert_s3_object_to_tet`](convert::convert_s3_object_to_tet) downloads one `s3://` file, or
//! reads a Zarr prefix one chunk at a time. `open_s3_package` pins an `s3://bucket/prefix` package
//! and queries it with range reads.
//!
//! **Current line (0.9.0):** query wire includes closed `filter`, `group_by`, `window`, `align`,
//! `pipeline`, and `label_filter`. Zone maps + secondary indexes (`value_postings`,
//! `sorted_axis_range`, `coord_label_postings`) live as **embedded footer spills**
//! (`history_version = 2`; convert / writer auto-embed) and/or generation sidecars.
//! Semantics: one-file `tet-semantics.toml` + `tet semantics apply` / `wizard` (stamp
//! `dim_names` and attrs; policy stays in TOML), `ProfileContract` palette (`media.v1` / …),
//! package `SEMANTICS.json` with `dim_names`, and advisory lint — all declare-only
//! (fold-inert). Chunk-aligned label `group_by` reuses scalar slab folds when the kept axis
//! has tile extent 1. **`tet run` / [`job`]** sequences stock CLI ops from a TOML/JSON job
//! file (fail-fast; `--json` / `StepReport.data`); `parse_job` is cargo-fuzzed. Trust
//! boundaries: verify-first on external bytes, host-owned paths, spill allowlist — see
//! [`docs/query_engine.md`](../docs/query_engine.md#json-security-input-and-output) /
//! [`docs/job.md`](../docs/job.md#trust-boundaries-jobs). Distributed query stays a thin
//! protocol ([`docs/distributed_boundary.md`](../docs/distributed_boundary.md)): associative
//! scalar folds plus dense materialize / tier-C / transform (`write: ram`) with an optional
//! localhost N-process harness (`tet worker`). Publish carries `CURRENT` forward; overwrite
//! takes `--replace`, and `tet publish --drop` leaves a dataset out. Empty `arg_*` and
//! sub-`min_count` boolean windows return `null`. `tet query --serve` keeps a `.tet` open.
//! `layout_version` stays **1**; package / C ABI unchanged; conformance pack milestone
//! **0.7.0**. Per-release notes: [`CHANGELOG.md`](../CHANGELOG.md). Embed contract:
//! [`docs/embedded_indexes.md`](../docs/embedded_indexes.md). Roadmap:
//! [`docs/roadmap.md`](../docs/roadmap.md).
//!
//! **Embedder walkthrough:** `cargo run --example session_write` (or `create_and_query`,
//! `inspect_catalog`; file health: `tet verify` / [`verify`](verify)).

#[doc(hidden)]
pub mod cli_pretty;
pub(crate) mod utils;

pub mod catalog;
pub mod convert;
pub mod export;
pub mod job;
pub mod layout;
pub mod query;
pub mod repair;
pub mod verify;

#[cfg(feature = "tetration-ffi")]
pub mod ffi;

/// Common embedder imports: query document types, parse/validate/plan, mmap open.
pub mod prelude {
    pub use crate::catalog::{
        FileMetadataDraft, StreamTileJob, TetDatasetStreamSpec, TetDatasetWrite, TetFile,
        TetWriterSession, read_tet_summary_v1,
    };
    pub use crate::layout::{MAGIC, mmap_file_read};
    pub use crate::query::{
        ExecuteQueryOptions, QueryDocument, QueryResponse, ReadPlan, execute_query_document,
        execute_query_json, parse_query_json, plan_query_with_tet_mmap_ex, validate_query,
    };
    pub use crate::verify::{TetVerifyReport, verify_tet_file};
}

#[cfg(test)]
mod tests;
