# Query engine

**Normative query wire for third-party readers:** also indexed from [`SPEC/README.md`](../SPEC/README.md) §3.

The **query engine** (`src/query/`) turns a validated [`QueryDocument`](../src/query/types/document.rs) into a [`QueryResponse`](../src/query/types/response.rs): catalog resolution, a chunk-level **read plan**, and optionally mmap-backed decode plus **`operation`** aggregates.

**Input:** flat **JSON** or **TOML** profiles (`parse_query_json`, [`parse_query_toml`](../src/query/document_toml.rs), [`parse_query_text`](../src/query/document.rs) with auto-detect). TOML is converted to a JSON value tree, then the same wire parser runs. The canonical wire shape is defined in **`document_wire.rs`**; size/depth limits and **`validate_query`** live in **`document.rs`**. Wire types live in **`types/`** (`document`, `plan`, `response`, `error`). Planning and decode live in **`plan/`** and **`decode/`**; materialize, fold, and dtype routing in **`materialize/`**, **`fold/`**, and **`dispatch.rs`**; orchestration in **`engine/`** (`run`, `operations`, `budget`, `spill_policy`). The engine assumes a parsed, validated document and a mmap’d `.tet` byte slice when planning against a file.

See [JSON security (input and output)](#json-security-input-and-output) for trust boundaries and hardening notes (apply to TOML input as well).

## End-to-end flow

```mermaid
flowchart TD
    subgraph control["Control plane outside engine"]
        In["Query JSON or TOML"]
        Parse["parse_query_text / parse_query_json / parse_query_toml"]
        Validate["validate_query"]
        In --> Parse --> Validate
    end

    subgraph entry["engine run.rs"]
        PQ["plan_query_empty"]
        PQM["plan_query_with_tet_mmap"]
        Validate --> PQ
        Validate --> PQM
    end

    subgraph catalog_mmap["catalog mmap"]
        Summary["read_tet_summary_v1"]
        Match{"dataset in catalog?"}
        Chunks["chunk_coords_intersecting_strided"]
    end

    subgraph planning["plan/"]
        Sel["selection resolved_dense_global_box"]
        RP["read_plan build_read_plan"]
        PQM --> Summary --> Match
        Match -->|no| Unmatched["DatasetResolution unmatched"]
        Match -->|yes| Sel --> Chunks --> RP
    end

    subgraph exec["Optional execution"]
        Gate{"preview limit set?"}
        BEP["build_execution_preview"]
        RP --> Gate
        Gate -->|no| RespPlan["QueryResponse read_plan only"]
        Gate -->|yes| BEP
    end

    subgraph out["Response"]
        RespFull["QueryResponse full"]
        Unmatched --> RespFull
        RespPlan --> RespFull
        BEP --> RespFull
        PQ --> Echo["QueryResponse plan-only echo"]
    end
```

**CLI mapping:** `tet query [QUERY]` reads **`.json` / `.toml`**, inline JSON/TOML, or stdin (`-` or omit). Format: file extension **`.json` / `.toml`**, else leading **`{`** → JSON, otherwise TOML ([`detect_query_input_format`](../src/query/document.rs)). Then `validate_query` and `plan_query_empty` or `plan_query_with_tet_mmap_ex`. **`-t PATH`** supplies the mmap; **`-x` / `--execute`** runs `build_execution_preview` and sets `raw_f32_preview_max` from **`--preview`** (alias **`--preview-f32`**): default **64** for **`--format full|json`**, **0** for **`stats|quiet|table|plan`** when omitted; explicit **`0`** with an **`operation`** skips preview arrays but still aggregates; explicit **`0`** with top-level **`"spill"`** (no reduction key) still runs **`mmap_spill`** export. **`--device`** overrides `execution.device` (needs **`-x`**). **`tet qhist`** still stores query JSON in the platform cache, not TOML. Unreadable history lines are skipped when listing and dropped on the next save.

Success stdout is formatted by [`format_query_response`](../src/query/cli/output/mod.rs) (presentation only — the in-memory [`QueryResponse`](../src/query/types/response.rs) is unchanged for embedders).

| `--format`       | Short | stdout                                                                                                                                         |
| ---------------- | ----- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| `full` (default) | —     | Pretty JSON, full `QueryResponse`                                                                                                              |
| `json`           | —     | Compact one-line JSON, full envelope                                                                                                           |
| `stats`          | —     | Slim JSON: status, catalog/read_plan summary, `execution` aggregates — no `read_plan.chunks[]`, no preview arrays                              |
| `plan`           | —     | Slim JSON: catalog + `read_plan` summary only (no `chunks[]`, no `execution`; **`-x`** still runs decode — use without **`-x`** for plan-only) |
| `quiet`          | `-q`  | One line: `dataset=… status=… op=…` + primary aggregate (best after **`-x`** with `operation`)                                                 |
| `table`          | —     | ASCII tables: query summary, `read_plan`, execution I/O, scalar/partial **result**, optional **preview** sample (like `tet info`)              |

**Phase 10 (device routing):** optional `execution.device` or `tet query … --device` — see [Phase 10 — optional GPU](#phase-10--optional-gpu-experimental).

Errors always go to **stderr** with non-zero exit. See [CLI query output](#cli-query-output).

## Store-backed reads (0.3.0 / Phase 12 foundation)

**Current crate:** **0.9.0** (conformance pack milestone **0.7.0**). Store/package foundation shipped in **0.3.0**+; zone maps **0.4.0**, cell `filter` **0.4.1**/**0.4.4**, value postings **0.4.5**, distributed fold library **0.5.0**, windows / align / label `group_by` **0.6.0–0.6.3**, `sorted_axis_range` **0.6.5**, `coord_label_postings` + `label_filter` **0.6.6**, **embedded ZONE/INDEX** in sealed `.tet` (**0.7.0**), distributed boundary + localhost N-process harness (**0.7.1**), distributed materialize / transform / tier-C (**0.7.2**, THI-617), semantics profiles / package `SEMANTICS.json` / lint (**0.7.3**, THI-612), one-file TOML apply / scaffold annotate / `SEMANTICS.json` `dim_names` (**0.8.0**, THI-632), metadata wizard + chunk-aligned `group_by` fast path (**0.8.1**, THI-638 / #189), `tet run` / `tetration::job` job-file sequencer (**0.8.2**, THI-645 / #191–#194), trust-boundary docs + `parse_job` fuzz (**0.8.3**, THI-650 / #197), query/publish audit fixes, CPU reductions, and bench smoke (**0.9.0**, THI-935). Per-cut detail: [`CHANGELOG.md`](../CHANGELOG.md).

Embedders can plan and execute against a pinned package object using [`PackageStore`](../src/catalog/store/mod.rs) range gets:

```text
parse_tet_uri → pin_packed_tet (CURRENT once or explicit G)
  → plan_catalog_fetch (superblock + TIDX [+ footer probe])
  → fetch any footer JSON or spilled metadata the probe missed
  → build_read_plan
  → plan_query_fetch (catalog ranges ∪ touched chunk payloads)
  → assemble_object_from_ranges → existing mmap query engine
```

Entry points: `pin_packed_tet`, `execute_query_with_store`, `execute_query_on_store_pin`, `parse_tet_uri` (`file://`, paths, `memory://`, `s3://`), `parse_s3_package_uri`, and `open_s3_package` / `query_opened_s3_package` (feature `tetration-s3`).

### Pin / consistency

Normative for every package query, local or store-backed (THI-498 / THI-472).

1. **The query keeps the version it opened.** Resolve `CURRENT` once, or take an explicit generation id, and pin `generations/{G}/packed.tet` for the life of that handle. Do not read `CURRENT` again until the caller opens a new handle.
2. **A newer publish is invisible mid-query.** If `CURRENT` advances to `G+1` while the query runs, the open handle still reads `G`. The next open is what follows the new pointer.
3. **Replacing the pinned object is not a new generation.** `packed.tet` for `G` is immutable. Writers publish `G+1` as a different key; they do not rewrite `G`. If the bytes under the pinned key change anyway:
   - Local mmap keeps the inode opened at pin time. A same-directory rename of a new file into that path does not retarget the open map, and out-of-core linear scans follow the same map.
   - A later range read on an object store can observe the replacement, because each `read_at` is a new GET. That is a verify failure on `G`, not a follow of `CURRENT`. The planner does not switch keys mid-query.

Public package API: [`TetPackage::pin_current`](../src/catalog/package.rs) / `pin_generation` → [`TetPackagePin`](../src/catalog/package.rs). `open_current` pins then opens once; keep the pin for multi-query loops. Store entry point: `pin_packed_tet`.

### Store prune

[`prune_store`](../src/catalog/store/prune.rs) is local `tet gc` on a [`PackageStore`](../src/catalog/store/mod.rs), including `S3Store` (feature `tetration-s3`, path-style, `TETRATION_S3_*`). Dry-run unless `PruneOptions::apply` (CLI: `tet gc s3://bucket/prefix`, `--apply` to delete). It removes leftover `staging/<session>` prefixes and sealed generations older than `CURRENT` / `CURRENT-1`. It does not write `CURRENT`. A sealed generation newer than `CURRENT` is kept. Pruning does not affect later publishes, which [carry forward](writer_protocol_v2.md#carry-forward) the datasets in `CURRENT`.

**Pin safety:** the store has no process-wide pin registry. Pass open generations via `pinned_generations`, `with_package_pins`, or `with_store_pins`. [`CachingStore::prune`](../src/catalog/store/cache.rs) always protects that wrapper's pin. `tet gc` on `s3://` cannot see pins held by other processes; name them with `--protect-generation G` or `?generation=G`. A live `publishing/<G>` claim (heartbeat not stale) withholds every staging session and that generation. `CURRENT` and `CURRENT-1` are never candidates.

### Latency assumptions

- Catalog bootstrap is typically **one or two** `read_at` calls (header through TIDX; optional EOF footer probe when the history flag is set). When the footer JSON or a metadata spill extends past the 64 KiB probe, the missing bytes are fetched too. These reads are capped by `MetadataLimitsV1` (64 KiB footer JSON, 16 MiB spilled metadata), and a larger spill is rejected. `plan_catalog_fetch` and `plan_query_fetch` alone do not list those extra ranges.
- Each planned chunk is one `read_at` unless ranges merge. Optional [`CachingStore`](../src/catalog/store/cache.rs) / [`BlockCache`](../src/catalog/store/cache.rs) remember packed ranges by `(generation_id, offset)` so a repeat on the same pin does not refetch; a new pin never reuses another generation’s entries (THI-501). Omit the wrapper to leave caching off.
- `assemble_object_from_ranges` builds a sparse in-memory image (zero-filled gaps) capped at 64 MiB so the existing mmap engine can run. Larger objects need a non-assembling execute path later.

See also [`docs/roadmap.md`](roadmap.md) Phase 12 and [`docs/writer_protocol_v2.md`](writer_protocol_v2.md) (decision **K**, reader pin).

## Phase 10 — optional GPU (experimental)

**Status:** merged on `main` ([PR #12](https://github.com/Latka-Industries/tetration/pull/12)). Routing, CUDA/Metal/ROCm kernels, **streaming per-chunk GPU fold**, decode∥GPU pipeline, and multi-GPU sharding ship behind optional crate features. **CPU streaming fold remains the fast, correct default** for large and extra-large selections on typical Apple Silicon benches.

### What it does today

1. **Host decode** — mmap + chunk decode unchanged (raw **0** / zstd **1**).
2. **GPU path (when routed)** — tier-A/B **`f32`** or **`f16`** (promoted to **`f32`** per chunk on device):
   - **Dense:** host **`f32`** materialize when the host-RAM gate allows, then block-reduce on device for **`sum`**, **`mean`**, **`min`**, **`max`** (`tetration-metal` / `tetration-gpu` / `tetration-rocm`).
   - **Streaming:** per-chunk decode + device partials + host merge ([`streaming_fold.rs`](../src/query/gpu/streaming_fold.rs)) when a full dense buffer does not fit; optional decode∥GPU pipeline when `chunk_count > 1`.
   - **Multi-GPU:** `cuda:multi` shards chunks across visible devices ([`multi.rs`](../src/query/gpu/multi.rs)). `rocm:multi` currently runs the streaming path on device 0.
   - **CPU only:** `count`, `var`, and `std` have no GPU kernel, so they run on the CPU and report `gpu_unsupported_op`.
3. **CPU streaming** — parallel chunk fold or out-of-core linear scan when GPU is not selected or falls back.

Preview JSON / **`stats`**: `device_requested`, `device_used`, `device_fallback_reason`, `device_gpu_reduce`, `device_gpu_pipeline`, `device_gpu_multi`.

### `execution.device` / `--device`

| Token             | Behavior                                                                                                                                                |
| ----------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `cpu`             | Always host streaming fold.                                                                                                                             |
| `auto`            | Metal on macOS when `tetration-metal` enabled, else CUDA or ROCm device 0 when enabled, else CPU. Skips GPU below **64 MiB** logical selection. |
| `metal`           | Apple GPU when feature enabled; else CPU + `gpu_feature_disabled`.                                                                                      |
| `cuda` / `cuda:N` | NVIDIA GPU when feature enabled; else CPU + `gpu_feature_disabled`.                                                                                     |
| `rocm` / `rocm:N` | AMD GPU _N_ through native HIP when `tetration-rocm` is enabled; CPU + `gpu_runtime_error` if ROCm or the device is missing.                                                                                       |

CLI **`--device`** overrides query JSON `execution.device` (needs **`-x`**).

### Host-RAM gate (before materialize)

GPU scalar paths need a dense host buffer of size `logical_f32_bytes`. Routing refuses device when:

- logical bytes **>** **85%** of probed host RAM (`MemAvailable` / macOS free+inactive), or
- logical bytes **>** **8 GiB** when RAM cannot be probed.

When the selection exceeds the host materialize budget, the engine uses **per-chunk streaming GPU fold** (decode one tile → device reduce → merge) instead of a dense `vec![f32; n]`. If GPU is disabled or fails at runtime, execution falls back to CPU streaming fold (`gpu_host_materialize_exceeded` is no longer a route-time refusal when GPU features are enabled).

Constants: [`GPU_HOST_MATERIALIZE_RAM_FRACTION`](../src/query/device.rs), [`GPU_HOST_MATERIALIZE_UNKNOWN_HOST_CAP_BYTES`](../src/query/device.rs).

### Other fallback reasons

| `device_fallback_reason`        | Meaning                                                                                                                                       |
| ------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------- |
| `gpu_feature_disabled`          | Requested GPU but crate not built with `tetration-metal` / `tetration-gpu` / `tetration-rocm`.                                                                   |
| `gpu_host_materialize_exceeded` | Dense host buffer over budget; engine may still use **streaming GPU fold** when GPU features are enabled (not an automatic CPU-only refusal). |
| `auto_below_size_threshold`     | `auto` and logical selection &lt; 64 MiB.                                                                                                     |
| `gpu_unsupported_dtype`         | Not **`f32`** or **`f16`**.                                                                                                                          |
| `gpu_unsupported_op`            | Partial-axis op, or a scalar op other than `sum`, `mean`, `min`, `max`.                                                                                                |
| `tier_c_materialize`            | `median` / `quantile` / `histogram` need full materialize path.                                                                               |
| `preview_or_spill_only`         | No `operation` in query.                                                                                                                      |

Runtime GPU failures (VRAM, decode, kernel) fall back to CPU with reasons such as `gpu_vram_exceeded`, `gpu_runtime_error`, `gpu_host_decode_failed` (see [`scalar_fold.rs`](../src/query/gpu/scalar_fold.rs)).

### Build features

```bash
cargo build --release --features tetration-metal   # macOS only (Metal dep is target-gated)
cargo build --release --features tetration-gpu     # Linux/Windows + NVIDIA
cargo build --release --features tetration-rocm    # Linux + AMD; mutually exclusive with tetration-gpu
```

`tetration-rocm` builds without ROCm installed. At run time it loads `libamdhip64` and `libhiprtc` from the library path, `$ROCM_PATH/lib`, or `/opt/rocm/lib`, and compiles the same kernels CUDA uses.

Default crate features do **not** link GPU backends. CI uses platform feature sets (not `--all-features` on Linux/Windows) — see [`.github/workflows/ci.yml`](../.github/workflows/ci.yml).

### Bench expectations ([`fixtures/README.md`](../fixtures/README.md))

| Tier                 | Typical `device` (auto / metal on M4 Max)  | Notes                                                                                        |
| -------------------- | ------------------------------------------ | -------------------------------------------------------------------------------------------- |
| **large** (~6.7 GiB) | `metal` when RAM allows                    | sum/mean/min/max on GPU; var/std on CPU.                                                     |
| **extra** (~20 GiB)  | `cpu` or streaming GPU when built + routed | Dense path refused by host-RAM gate on most laptops; streaming GPU or CPU streaming ~2 s/op. |

Use **`mise run bench:cpu`** for apples-to-apples CPU timing; **`bench:metal`** / **`bench:gpu`** to exercise device routing.

### Device tokens (Phase 10)

| Token                            | Meaning                                                                      |
| -------------------------------- | ---------------------------------------------------------------------------- |
| `cpu`                            | Host streaming fold only.                                                    |
| `auto`                           | Metal (macOS), CUDA, or ROCm device 0 when features enabled; skips GPU &lt; 64 MiB. |
| `metal`                          | Apple GPU.                                                                   |
| `cuda` / `cuda:N`                | NVIDIA GPU _N_.                                                              |
| `cuda:multi`                     | Shard chunks across all visible CUDA devices (Rayon + merge).                |
| `rocm` / `rocm:N` / `rocm:multi` | AMD GPU _N_ through HIP; `rocm:multi` uses device 0 for now.               |

Execution preview: `device_gpu_pipeline`, `device_gpu_multi`.

### Not implemented (Phase 10)

- Sharding across several AMD GPUs.
- GPU tier-C ops, dtypes other than **`f32`** / **`f16`** (promoted to `f32` on device).
- Meaningful speedup over CPU streaming on unified-memory Macs for full-tensor tier-A/B ops (current architecture).

## Scalability: read-many and Phase 10

**Deployment model (v1):** [README — Concurrency and scale](../README.md#concurrency-and-scale), [layout v1 — Concurrency](layout_v1.md#concurrency-informative).

```text
Write (once)  →  seal .tet  →  N readers (mmap, independent queries)
                                    │
                    CPU: parallel chunk fold / linear scan (today)
                    GPU: dense or streaming per-chunk partials
                         cuda:multi shards across devices
```

| Milestone                  | What                                                                                           | Unlocks                                                         |
| -------------------------- | ---------------------------------------------------------------------------------------------- | --------------------------------------------------------------- |
| **A — read-many contract** | Document + test sealed-file concurrent readers                                                 | Many CPU workers / hosts on one `.tet` without format changes   |
| **B — streaming GPU fold** | Per-chunk decode + device partials ([`streaming_fold.rs`](../src/query/gpu/streaming_fold.rs)) | Large `f32` tier-A/B without full-RAM `vec![f32; n]` — **done** |
| **C — overlap I/O**        | Decode ∥ GPU pipeline in [`streaming_fold.rs`](../src/query/gpu/streaming_fold.rs)             | Throughput — **done**                                           |
| **D — multi-GPU**          | `cuda:multi` chunk shards ([`multi.rs`](../src/query/gpu/multi.rs))             | Machine-scale throughput — **done**                             |

**A** does not require GPU. **B–D** reuse the CPU fold merge algebra on the host.

Integration test: [`src/tests/concurrent_query.rs`](../src/tests/concurrent_query.rs) (library threads + optional `tet query` process smoke).

## Module map

| Submodule                                         | Files                                                                                                                            | Responsibility                                                                                                                                                                                             |
| ------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **`plan/`**                                       | `selection.rs`, `read_plan.rs`                                                                                                   | JSON `selection` → global box + step; `ReadPlan` chunk I/O rows and logical geometry.                                                                                                                      |
| **`decode/`**                                     | `chunk_decode.rs`, `indexing.rs`                                                                                                 | Mmap slice bounds, codec decode (raw **0**, zstd **1**), scatter; row-major index ↔ coords.                                                                                                                |
| **`materialize/`**                                | `mod.rs`, `parallel.rs`, `f32.rs`, `f64.rs`, `f16.rs`, `int/`, `stats.rs`, `covariance.rs`, …                                    | Full/capped materialize (all wire dtypes), export spill, parallel fill, tier-C stats.                                                                                                                      |
| **`fold/`**                                       | `fold_policy.rs`, `linear_scan.rs`, `shared.rs`, `reduction/`, `variance_simd/` (`float`, `integer`), `parallel/`, `partial/`, … | `FoldIoPolicy` / I/O regime; out-of-core **linear scan**; `FoldPlanOutcome`, `ReductionKind`; SIMD bulk sum/var/min-max on tier-A/B slabs (float + integer tags); parallel + partial-axis streaming folds. |
| **`transform/`**                                  | `mod.rs`, `stats.rs`, `apply.rs`, `target.rs`, `sidecar.rs`, `warnings.rs`, …                                                    | Shape-preserving transforms (`zscore`, `softmax`, …); pass-1 fold stats + pass-2 rewrite; `transform_ram` / `transform_spill` / `transform_sidecar` routing.                                               |
| **`embed_materialize.rs`**                        | —                                                                                                                                | Public dense export for embedders: `materialize_query_selection`, `materialize_query_transform_ram` (no JSON preview cap).                                                                                 |
| **`gpu/`**                                        | `streaming_fold.rs`, `scalar_fold.rs`, `multi.rs`, …                                                                             | Optional CUDA/Metal/ROCm tier-A/B paths; per-chunk device partials + host merge; multi-GPU sharding.                                                                                                       |
| **`device.rs`**                                   | —                                                                                                                                | `ExecutionDeviceHint`, host-RAM gate, `resolve_device_route`.                                                                                                                                              |
| **`dispatch.rs`**                                 | —                                                                                                                                | Dtype routing for materialize, spill, scalar/partial fold.                                                                                                                                                 |
| **`engine/`**                                     | `run.rs`, `operations.rs`, `budget.rs`, `spill_policy.rs`, …                                                                     | `plan_query_*`, `build_execution_preview`, budget and spill policy.                                                                                                                                        |
| **`execute.rs`**                                  | —                                                                                                                                | `execute_query_json` / `execute_query_document` embedder entry (parse + plan + optional execute).                                                                                                          |
| **`resolve_axes.rs`**, **`resolve_selection.rs`** | —                                                                                                                                | Footer `dim_names` → axis index; `coords` labels → selection bounds.                                                                                                                                       |
| **`document_wire.rs`**, **`document_toml.rs`**    | —                                                                                                                                | Wire JSON parse; TOML → JSON conversion.                                                                                                                                                                   |
| **`cli/`**                                        | `history.rs`, `info.rs`, `output/` (`mod.rs`, `plan.rs`, `quiet.rs`, `stats.rs`, …)                                              | Platform query history JSONL; `tet info` formatters; `QueryOutputFormat`, `format_query_response`.                                                                                                         |

Public re-exports are wired in [`engine/mod.rs`](../src/query/engine/mod.rs) and [`query/mod.rs`](../src/query/mod.rs) (`tetration::query::plan_query_empty`, `execute_query_json`, `materialize_read_plan_f32_le`, `materialize_query_selection`, `materialize_query_transform_ram`, `plan_read_for_document`, `ExecutionBudget`, `spill_read_plan_f32_le`, …). Response formatting for `tet` is [`query::cli`](../src/query/cli/mod.rs), not a root re-export. Crate root exposes modules plus [`prelude`](../src/lib.rs).

## CLI query output

`tet` stdout: **`query::cli::format_query_response(&QueryResponse, QueryOutputFormat)`** — builds strings without mutating the response. Embedders use `execute_query_*`.

- **`full` / `json`** — serialize the full envelope (pretty vs compact). Use for debugging, golden tests, and tools that need `read_plan.chunks[]`.
- **`stats`** — [`stats.rs`](../src/query/cli/output/stats.rs) projects catalog/read*plan summaries and execution I/O + `operation*\*` fields; omits chunk rows and preview arrays.
- **`quiet`** — [`quiet.rs`](../src/query/cli/output/quiet.rs) prints a single `key=value` line; partial-axis reductions include reduced shape + sample values. Plan-only and unmatched-dataset cases still emit a short line.
- **`table`** — [`table.rs`](../src/query/cli/output/table.rs) prints a query summary, the result, and up to 16 preview values. A 2D preview grid holds only the rows and columns those values reach.

Shared by `quiet` (also the default for job `query` steps) and `table`:

- `covariance` / `correlation`: quiet prints `order=N matrix=[…]` in row-major order. Table draws the grid, limited to its top-left 16×16 corner. Undefined `correlation` entries print as `NaN`.
- Spill and transform output files: quiet prints `spill=PATH spill_bytes=N`. Table prints the full path as `spill_path`.
- `align`: quiet prints `op=align with=… axes=[…] aligned=true|false`, plus `mismatched=[…]` for failed axes. Table adds each axis's extents and mismatch reason.
- `all_finite` / `any_nan` / `any_inf` over axes or windows: quiet prints `values=[true,null]` and table lists one cell per row. `null` marks a window below `min_count`.
- `arg_min` / `arg_max`: quiet prints `argmin_index=null` or `values=[1,null]`, and table shows the same `null` cells.

Implement new presentation in **`src/query/cli/output/`**; keep planning/execution in **`engine/`**.

## Planning detail

From `QueryDocument` + catalog metadata:

1. **`plan/selection.rs`** — resolve per-axis box → `g0`, `g1_exclusive`, `step`.
2. **Chunk-touch policy** — if any `step ≠ 1`, use `strided_half_open`; else `dense_half_open_unit_step`.
3. **`catalog`** — `chunk_coords_intersecting_strided` → chunk coord list.
4. **`plan/read_plan.rs`** — `build_read_plan` → `ReadPlan` (chunk I/O rows + `logical_selection_shape`).

Each `ReadPlan.chunks` entry names one on-disk tile that intersects the selection. Chunk iteration order follows the catalog writer (last axis fastest); **decoded values** are **not** in chunk order—they are scattered into logical row-major selection order during materialization.

## Embedder dense export

For [**tet-py**](https://github.com/Latka-Industries/tet-py) and other hosts that need a **full logical tensor** (not capped `*_preview` arrays), use the helpers in [`embed_materialize.rs`](../src/query/embed_materialize.rs) (exposed in Python as `read_numpy`, `transform.to_numpy`, etc.):

| API                                                                    | Query shape                         | Returns                                                                                    |
| ---------------------------------------------------------------------- | ----------------------------------- | ------------------------------------------------------------------------------------------ |
| [`plan_read_for_document`](../src/query/engine/run.rs)                 | Any valid document                  | `PlannedRead` (`read_plan` + wire `dtype`) — planning only, no decode                      |
| [`estimate_query_selection_bytes`](../src/query/embed_materialize.rs)  | Selection-only (no `operation` key) | `u64` logical dense size (`elem_size × count`) — planning only                             |
| [`materialize_query_selection`](../src/query/embed_materialize.rs)     | Selection-only (no `operation` key) | [`DenseMaterializeOutcome`](../src/query/embed_materialize.rs) — all supported wire dtypes |
| [`materialize_query_transform_ram`](../src/query/embed_materialize.rs) | `transform` + **`write: ram`**      | Transformed dense buffer (`f32` / `f64` only)                                              |

`DenseMaterializeOutcome` carries `dtype`, `logical_selection_shape`, and a [`DenseBuffer`](../src/query/embed_materialize.rs) enum (`F32`, `F64`, `F16`, `I32`, `I64`, `U8`, `U16`, `U32`, `U64`, `I16`). These paths bypass the JSON preview cap; they still require a buffer sized to the logical selection (same RAM contract as `transform_ram`). Transform `write: ram` remains **`f32` / `f64` only**.

**Budget preflight:** [`materialize_query_selection`](../src/query/embed_materialize.rs) resolves [`ExecutionBudget`](../src/query/engine/budget.rs) the same way as transform `write: ram` / CLI (query `execution.memory_budget_*` → TIDX header → percent of host RAM). If the logical selection exceeds the budget it returns [`TetError::Validation`](../src/query/types/error.rs) **before** decode (tet-py `read_numpy` inherits this). Use [`estimate_query_selection_bytes`](../src/query/embed_materialize.rs) when you only need the size.

**Transform sidecar** (`write.target: sidecar`) is **not** exposed through `materialize_query_transform_ram` — use `execute_query_json` / `tet query -x` so the engine can draft a `.tet` in platform cache and publish beside the source. Requires a source `.tet` path (`-t` / `tet_path`) and an allowlisted destination (default: beside the source file). Sidecar pass-2 materializes the full transformed selection in RAM, then persists the draft through [`TetWriterSession`](../src/catalog/session.rs) (same writer stack as embedder create/commit) before [`publish_output_file`](../src/query/engine/spill_policy.rs) (no streaming sidecar yet). Routing/lineage live in [`transform/sidecar.rs`](../src/query/transform/sidecar.rs); the writer owns on-disk layout + footer. Coordinate labels in the sidecar follow the selection, including steps. When the selection is a subset, labels that cannot be matched to a source axis are left out, and labels found only by length move to an explicit axis key if keeping their name would make the match ambiguous.

Tests: [`src/tests/embed_materialize.rs`](../src/tests/embed_materialize.rs).

## Memory budget and execution strategies

Before decode, **`ExecutionBudget::resolve`** picks how much anonymous RAM the engine may use for dense in-memory paths. Precedence (highest wins):

1. Query JSON **`execution.memory_budget_bytes`**
2. Per-file **TIDX header** `memory_budget_bytes` ([`FileExecutionSettingsV1`](../src/catalog/execution.rs); see [`layout_v1.md`](layout_v1.md#chunk-index-header-32-bytes))
3. Query JSON **`execution.memory_budget_percent_bps`** (basis points; **10000 = 100%**, e.g. **2500 = 25%**)
4. Per-file TIDX **`memory_budget_percent_bps`** (**0** = engine default **25%**)
5. **256 MiB** fallback when host RAM cannot be probed

Host RAM is read best-effort via **`utils::host_memory`** (Linux `MemAvailable`, macOS free plus file-backed pages). Resolved budget and probe results appear on **`execution.memory_budget_bytes`**, **`execution.host_available_ram_bytes`**, **`execution.logical_selection_bytes`**, and (for **`f32`** datasets) **`execution.logical_selection_f32_bytes`** in the response.

**`build_execution_preview`** then picks a **`MemoryStrategy`** (exposed as **`execution.memory_strategy`**):

| Strategy                     | When chosen                                                                   | Behavior                                                                                                                                                                                 |
| ---------------------------- | ----------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **`streaming_fold`**         | Tier-A/B **`operation`** (sum, mean, min, …)                                  | Single-pass fold (scalar or partial axes); no full logical `Vec`. I/O path is chosen by [`FoldIoPolicy`](../src/query/fold/fold_policy.rs) — see [Adaptive fold I/O](#adaptive-fold-io). |
| **`in_memory_materialize`**  | Tier-C **`operation`** when logical size ≤ budget                             | Full logical decode into RAM; op runs on buffer; preview from same buffer.                                                                                                               |
| **`temp_spill_materialize`** | Tier-C **`operation`** when logical size > budget                             | Full decode to engine temp file under cache allowlist; op via mmap; file deleted when execution finishes.                                                                                |
| **`mmap_spill`**             | Top-level **`"spill": "path"`** and no reduction key                          | Full logical selection written row-major **dtype-native LE** to caller path; preview read from spilled file (one decode).                                                                |
| **`transform_ram`**          | **`transform`** with **`write`**: `ram` or `switch` when selection ≤ budget   | Pass-1 fold stats, pass-2 element-wise transform; dense output in RAM; preview from transformed buffer.                                                                                  |
| **`transform_spill`**        | Same transforms with **`write`**: `spill` or `switch` when selection > budget | Pass-1 stats in RAM, pass-2 writes transformed tensor to caller path or cache temp; preview mmap’d from spill file. **`switch` without `path`** is ephemeral ([`TempSpillFile`](../src/query/engine/spill_policy.rs)): deleted when the query ends, so `spill_f32_path` stays unset. Explicit `spill` / `path` remains a durable export. |
| **`transform_sidecar`**      | **`write`**: `sidecar`                                                        | Pass-1 stats in RAM; pass-2 writes draft `.tet` in cache, publishes beside source via [`fs_device`](../src/utils/fs_device.rs);    preview from transformed buffer.                      |
| **`capped_in_memory`**       | Preview-only (no `operation`, no spill) when logical size ≤ budget            | Capped materialize into dtype-matched preview arrays (`f32_preview`, `u8_preview`, …).                                                                                                   |

When logical selection exceeds the budget and neither **`operation`** nor spill is requested, execution fails with a validation error suggesting a higher budget, an **`operation`**, or spill output.

Capped preview allocates only `min(cap, logical)` elements in the dtype-appropriate preview field (not the full logical tensor). Full materialize (`max_elements: None`) still requires a buffer sized to the logical selection.

**Spilled statistics** read the stored values straight from the temp file's mapping for every dtype, with no full `f64` copy in RAM. Scalar `median` and `quantile` reorder values inside that mapping. `histogram`, `covariance`, and `correlation` only read it. Per-axis ops gather the values for one output cell at a time; when that exceeds 8 MiB they use a second temp file beside the first. Filtered integer statistics over budget store their kept cells as `f64` in a temp file. Only the result, and for label `group_by` an index along each grouped axis, stays in RAM. `spill` export likewise writes every dtype, integers included, directly into the output mapping.

### Spill path allowlist

Spill targets come from query JSON (`"spill": "…"`). **Relative paths** resolve against the **`.tet` file’s directory** (not shell cwd). A bare filename such as `-t data.tet` is treated like `./data.tet`, so that directory is the current one.

Default allowed roots (via [`SpillPathAllowlist::default_for_tet`](../src/query/engine/spill_policy.rs), applied automatically with `--tet` + `--execute`):

1. **Canonical `.tet` parent directory** — any resolved spill path **under that directory tree** is allowed (e.g. `data.tet` in `/tmp` → `/tmp/other/out.bin` is valid; use a subdirectory like `/tmp/tet_home/data.tet` if you need a narrower root).
2. **Platform cache/scratch** (best-effort, each as `…/tetration/`):
   - `$XDG_CACHE_HOME/tetration` or `~/.cache/tetration` (Linux and other Unix)
   - `~/.local/cache/tetration` (macOS default when `XDG_CACHE_HOME` unset; also on Linux)
   - Windows: `%LOCALAPPDATA%\\tetration`
   - `$TMPDIR` / `$TEMP` / `$TMP` / `tetration` subdirs when creatable

**`--spill-allow DIR`** (repeatable) **adds** extra roots to that default set.

Example relative spill beside the dataset: `"spill": "slice.bin"` → next to `data.tet`. Example cache spill: `"spill": "/home/you/.cache/tetration/job-42.bin"` (or any path under an allowed root).

**Transform `write.path`** (for `spill` or `sidecar`) uses the same allowlist and relative-to-`.tet`-parent resolution. **Sidecar drafts** are allocated under platform cache (`sidecar-draft-{pid}-{nanos}-{n}.tet`) before publish to the final path.

**`.tet.d` packages:** when the source is a sealed `packed.tet` inside a package (the CLI and jobs resolve `-t demo.tet.d` to one), the directory **holding the package** replaces the `.tet` parent as both the default root and the base for relative paths. The automatic sidecar name uses the package name, so `demo.tet.d` gives `demo.zscore.tet` beside it.

**Protected targets.** Even inside an allowed root, an output path is rejected when it:

- is the source `.tet`, including another spelling of its path or a hard link to it;
- lies anywhere inside a `.tet.d` package, which covers sealed generations, `CURRENT`, and `PROTOCOL`;
- is a symlink, wherever that symlink points.

Missing parent directories are created only for accepted paths. An unrelated existing file can still be replaced. Output is written to a new file in the same directory and renamed into place, so a failed write leaves the previous file intact.

### Adaptive fold I/O

Before tier-A/B fold runs, [`FoldIoPolicy::resolve`](../src/query/fold/fold_policy.rs) compares **logical selection bytes** to **~85% of probed host available RAM** (`IN_CORE_IO_HEADROOM_BPS` = 8500). The result drives chunk visit order and whether fold uses **parallel chunks**, **sequential chunks**, or **linear scan**.

```mermaid
flowchart TD
    Resolve["FoldIoPolicy::resolve"]
    Resolve --> Regime{"logical bytes > 85% available RAM?"}
    Regime -->|no| InCore["io_regime: in_core"]
    Regime -->|yes| OutCore["io_regime: out_of_core"]
    InCore --> Par{"chunk_count > 1?"}
    Par -->|yes| Rayon["parallel chunk fold (Rayon)"]
    Par -->|no| Seq1["sequential chunk fold"]
    OutCore --> Dense{"full dense raw scan + contiguous payloads?"}
    Dense -->|yes| Linear["linear_scan: byte stream"]
    Dense -->|no| Seq2["sequential or parallel chunks"]
    Linear --> Read{"path set and TetFile handle retained?"}
    Read -->|yes| FileRead["positional reads from that handle"]
    Read -->|no| MmapSpan["mmap contiguous span"]
```

| Mode                      | When                                                                                                      | I/O pattern                                                                                                                 |
| ------------------------- | --------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------- |
| **Parallel chunk fold**   | In-core, `chunk_count > 1`, not linear scan                                                               | Rayon over chunks; mmap/decode per chunk; bulk SIMD per slab when geometry allows                                           |
| **Sequential chunk fold** | In-core single chunk, or out-of-core without linear-scan eligibility, or `execution.fold_parallel: false` | Chunks in catalog order or ascending `payload_offset` when `sequential_io`                                                  |
| **Linear scan**           | Out-of-core + full dense unit-step selection + raw codec + adjacent payloads summing to logical size      | One contiguous byte span; 256 KiB reads from a file handle or 64 MiB windows in memory; [`push_f32_le_bytes`](../src/query/fold/reduction/value_accum.rs) SIMD per window |

**Linear scan eligibility:** [`detect_contiguous_raw_span`](../src/query/fold/linear_scan.rs) requires every touched chunk to use **raw codec 0**, payloads **abutting in plan order**, and total raw bytes = logical selection size. Converted multi-chunk **`f32`** grids from `write_raw_array_file` typically satisfy this; zstd chunks or strided partial selections do not. **Window folds** never select linear scan (`allows_linear_scan = false`): there is no byte-stream scatter path, so out-of-core windows keep **parallel chunk fold** instead of falling back to single-threaded sequential scatter.

**Linear scan source:** the scan never reopens `tet_path`. When the bytes are [`TetFile::mmap`](../src/catalog/session.rs), as they are for the CLI, jobs, and the C API, it streams from the handle that `TetFile` opened. Replacing the file at that path, or passing a `.tet.d` directory as `tet_path`, does not change which bytes are read. Any other slice, including one from `mmap_file_read`, is scanned in place. `count` skips the reads and uses payload lengths.

**Buffered chunk reads:** scalar folds over `TetFile::mmap` bytes also read from that handle, in 256 KiB pieces, for unfiltered raw chunks of at least 256 KiB that lie fully inside the selection. This covers parallel `f32` and `f64` folds, which split chunks into pieces of up to 8 MiB, and sequential `f32` folds. `count`, `arg_min`, `arg_max`, and all other chunks use the mapping. In both read paths, `any_inf`, `any_nan`, and `all_finite` skip the remaining reads once the answer is decided and the preview is filled.

**Query hint:** `"execution": { "fold_parallel": false }` forces **sequential chunk visits** (offset order when full dense); it does **not** enable linear scan. `"fold_parallel": true` on an out-of-core linear-scan query keeps parallel chunk fold instead of linear scan.

**Execution stats** (also in **`--format stats`**): `io_regime` (`in_core` / `out_of_core` / `unknown`), `fold_parallel`, `fold_linear_scan`.

**Window / transform paths:** the same policy prefers **ordered chunk I/O** when a window or transform pass would otherwise thrash random mmap order across a large sealed file. Window folds visit a **covering** span of chunks for each window rather than re-decoding overlapping chunks per window index; transform pass-2 and softmax stats reuse the parallel chunk helpers. Answers are unchanged — this is visit-order and decode reuse, not a new wire. Out-of-core windows additionally skip linear scan (see above) so Rayon stays available on multi-chunk plans.

### Streaming fold performance

**Behavior:** tier-A/B ops route through [`scalar_fold`](../src/query/dispatch.rs) when `memory_strategy` is **`streaming_fold`**. When [`use_parallel_fold`](../src/query/fold/parallel/mod.rs) is true, fold uses Rayon over disjoint chunks (partial [`ValueAccum`](../src/query/fold/reduction/value_accum.rs) + `merge_from`). When **`fold_linear_scan`** is true, fold uses [`fold_read_plan_scalar_linear`](../src/query/fold/linear_scan.rs) instead — single-threaded byte stream, no per-chunk mmap fan-out.

Parallel per-axis folds process chunks in small batches sized to the worker count. Each chunk keeps accumulators only for the output cells it touches, and batches merge into a single output array in plan order. Under label `group_by` a chunk keeps a full accumulator array, and fewer chunks run at once so this extra state stays near 64 MiB.

So a full-file scalar op still **reads every payload byte once** and **touches every element** for the accumulator. Wall time is dominated by **page-cache / disk bandwidth** and CPU over the selection when out-of-core, or **memory bandwidth + cores** when in-core.

**SIMD bulk fold (tier-A/B slabs):** [`variance_simd`](../src/query/fold/variance_simd/mod.rs) — NEON on aarch64, SSE2 on x86_64, scalar fallback (`float` + `integer` modules):

- **mean / sum / var / std** — single-pass sum + sum-of-squares per slab → Welford merge
- **min / max** — single-pass vector min/max per slab → accumulator merge

Used in both parallel chunk fold (dense 1D tile bulk path) and linear scan windows. Integer wire tags promote to **`f64`** in accumulators.

**Reference (local, gitignored fixture):** `fixtures/extra_large/h5/tensor_20gb.tet` — 20 GiB logical **`f32`**, 320 chunks × 64 MiB raw (`dataset`: **`data`**). After convert from `tensor_20gb.h5`:

```bash
echo '{"dataset":"data","layout_version":1,"mean":[]}' \
  | tet query -t fixtures/extra_large/h5/tensor_20gb.tet -x -q
```

**In-core** (data fits ~85% of available RAM — e.g. Mac Studio with ~25 GiB free): expect on the order of **~0.5–0.6 s** for full-tensor **mean** and tier-A/B ops over 20 GiB (~30–40 GiB/s effective from warm page cache). Response checks:

- **`execution.memory_strategy`**: `"streaming_fold"`
- **`execution.io_regime`**: `"in_core"`
- **`execution.fold_parallel`**: `true`
- **`execution.fold_linear_scan`**: `false`
- **`read_plan.chunk_count`**: `320`

**Out-of-core** (logical size exceeds headroom — e.g. 20 GiB on a 16 GiB machine with ~6 GiB free): linear scan when payloads are contiguous. Warm 2nd pass on Apple Silicon (May 2026): **~3.7–4.0 s** for mean/sum/std/var/min/max (~2× warm HDF5 on the same fixture). Response checks:

- **`execution.io_regime`**: `"out_of_core"`
- **`execution.fold_linear_scan`**: `true`
- **`execution.fold_parallel`**: `false`

See [`fixtures/bench_results/latest.md`](../fixtures/bench_results/latest.md) for archived runs (`mise run bench:h5`).

A **single-chunk** slice (`selection` stopping after 16 777 216 elements) completes quickly — same fold path, one chunk.

**Parallel vs linear:** per-chunk parallel fold wins when the working set fits page cache. Linear scan wins when parallel mmap/page faults thrash on cold or oversubscribed RAM but payloads are one contiguous raw hyperslab on disk.

## Materialization and operations

```mermaid
flowchart TD
    BEP["build_execution_preview"]
    Budget["ExecutionBudget::resolve"]
    BEP --> Budget
    Budget --> OpGate{"operation set?"}

    OpGate -->|yes| TierGate{"materialize tier?"}
    TierGate -->|streaming| FoldPath["streaming_fold"]
    FoldPath --> Axes{"axes empty?"}
    Axes -->|yes| ScalarFold["fold_read_plan_scalar_operation"]
    Axes -->|no| PartialFold["fold_read_plan_partial_operation"]
    ScalarFold --> OpFields["operation_*"]
    PartialFold --> Reduced["operation_reduced_*"]
    OpFields --> Done["QueryExecutionPreview"]
    Reduced --> Done

    TierGate -->|materialize-required| MatGate{"logical ≤ budget?"}
    MatGate -->|yes| InRam["in_memory_materialize"]
    MatGate -->|no| TempSpill["temp_spill_materialize → delete on drop"]
    InRam --> TierCOp["median, quantile, histogram"]
    TempSpill --> TierCOp
    TierCOp --> Done

    OpGate -->|no| SpillGate{"spill set?"}
    SpillGate -->|yes| Spill["spill_read_plan_*_le → mmap_spill"]
    Spill --> Done

    SpillGate -->|no| CapMat["capped_in_memory materialize"]
    CapMat --> Preview["f32_preview / f64_preview"]
    Preview --> Done
```

- **`materialize_read_plan_f32_le`** / **`materialize_read_plan_f64_le`** — full logical tensor (caller must size for logical element count × element width).
- **`materialize_read_plan_f32_le_into`** / **`materialize_read_plan_f32_le_into_parallel`** — same decode path into caller-owned buffers (`f32` only for `_into` twins today).
- **`materialize_read_plan_f32_le_parallel`** / **`materialize_read_plan_f64_le_parallel`** — Rayon over planned chunks (raw and zstd). **`build_execution_preview`** uses parallel decode when the read plan touches more than one chunk and materialization is required.
- **`materialize_read_plan_{u8,u16,i16,i32,i64}_le`** and matching **`spill_read_plan_*_le`** — integer narrow-type materialize/spill (re-exported from `tetration::query`).
- **`planned_chunk_mmap_slices`** — zero-copy raw codec slices only (no zstd).
- **`spill_read_plan_f32_le`** (+ integer spill twins) — full logical decode to a caller-owned file path (used by **`mmap_spill`** / **`transform_spill`** strategies).

## `QueryResponse` fields (engine-produced)

| Field                                                                        | When set                                                                                                                                                        |
| ---------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `catalog`                                                                    | Always with `--tet` / `plan_query_with_tet_mmap`.                                                                                                               |
| `catalog.file_execution`                                                     | Matched dataset; mirrors TIDX header execution settings.                                                                                                        |
| `catalog.dataset_*_bytes`                                                    | Matched dataset; `elem_size × product(shape)` per wire dtype (`f32`, `f64`, `i32`, `i64`, `u8`, `u16`, `i16`, …).                                               |
| `read_plan`                                                                  | Dataset matched; lists touched chunks and selection geometry.                                                                                                   |
| `execution`                                                                  | `raw_f32_preview_max` is `Some(n)` (including `n = 0` when an **`operation`**, **`transform`**, or **`spill`** is set).                                         |
| `execution.*_preview`                                                        | First `n` logical row-major values (`n = 0` → empty vec); dtype-matched field (`f32_preview`, `f64_preview`, `i32_preview`, `u8_preview`, `f16_preview`, …).    |
| `execution.operation_*`                                                      | Scalar aggregates over full logical selection; preview cap does not truncate them.                                                                              |
| `execution.operation_reduced_*`                                              | Partial-axis reductions + `operation_reduced_shape`.                                                                                                            |
| `execution.operation_covariance*` / `operation_correlation*`                 | Rank-2 **`covariance`** / **`correlation`** (`*_order` = variable count).                                                                                       |
| `execution.operation_nan_*` / `operation_inf_count` / `operation_null_count` | Phase 9 QC aggregates.                                                                                                                                          |
| `execution.transform_method` / `transform_div_by_zero_*`                     | **`transform`** pass-1 method + capped div-by-zero warnings.                                                                                                    |
| `execution.memory_strategy`                                                  | `streaming_fold`, `capped_in_memory`, `mmap_spill`, `in_memory_materialize`, `temp_spill_materialize`, `transform_ram`, `transform_spill`, `transform_sidecar`. |
| `execution.io_regime`                                                        | `in_core`, `out_of_core`, or `unknown` (streaming fold only).                                                                                                   |
| `execution.fold_parallel` / `fold_workers`                                   | Parallel chunk fold selection and Rayon cap (`streaming_fold`).                                                                                                 |
| `execution.fold_linear_scan`                                                 | Whether out-of-core linear byte-stream fold ran (`streaming_fold`).                                                                                             |
| `execution.device_*`                                                         | `device_requested`, `device_used`, `device_fallback_reason`, `device_gpu_reduce`, `device_gpu_pipeline`, `device_gpu_multi` (Phase 10).                         |
| `execution.memory_budget_bytes`                                              | Resolved RAM budget used for this run.                                                                                                                          |
| `execution.host_available_ram_bytes`                                         | Host probe at budget resolution, when available.                                                                                                                |
| `execution.logical_selection_f32_bytes`                                      | `4 × logical_element_count` (f32 datasets). `ReadPlan.logical_element_count` is the selection length for every dtype.                                                                                                                 |
| `execution.logical_selection_bytes`                                          | `elem_size × logical element count` for the dataset dtype.                                                                                                      |
| `execution.spill_f32_path` / `spill_f32_bytes`                               | After **`mmap_spill`** or **`transform_spill`** decode (dtype-native spill paths for non-f32 use matching `spill_*` fields when set).                           |

## Chunk-touch policy

[`ChunkTouchPolicy`](../src/query/types/plan.rs) on `ReadPlan` (JSON still uses the long historical wire strings):

- **`DenseHalfOpenUnitStep`** — JSON `step` omitted or 1; chunk list follows dense half-open intervals.
- **`StridedHalfOpen`** — per-axis JSON `step` affects which chunks are touched.

## Related docs

- On-disk layout (TIDX execution header): [`layout_v1.md`](layout_v1.md)
- Axis metadata (dimension names vs coordinates): [`layout_v1.md` — axis metadata](layout_v1.md#axis-metadata-phase-7-baseline)
- Roadmap summary: [`README.md`](../README.md#library-use)

## Dimension names vs coordinate labels

Each **query document** names **one dataset** in the `.tet` file (`"dataset": "temperature"`); multi-dataset join/group is out of scope (see [Tier 3](#tier-3--not-operation-enum-variants)). Decimal axis indices remain the internal wire form; footer metadata ([`layout_v1.md — axis metadata`](layout_v1.md#axis-metadata-phase-7-baseline)) enables two user-facing layers:

### Dimension names (axis names)

- **One string per axis** — the name of the dimension, not each slot along it.
- **Query use (shipped):** resolve `"mean": "time"` → internal axis `0` at plan time when footer `dim_names` is set; decimal indices and numeric wire forms still accepted.
- **Size:** O(`ndim`) — fits in dataset attrs or file header.

### Coordinate labels (index values)

- **One value per position** along an axis — e.g. every row’s timestamp, every column’s variable name, every station id.
- **Query use (shipped):** `selection[].start_label` / `stop_label` resolve to axis indices at plan time when footer `coords` exist (axis key = `dim_names[d]` or `"d"`). Cell-value **`filter`** is a separate top-level key. **`group_by`** array form (0.4.2) partitions by dimension name / axis index. **`group_by` labels form** (0.6.2) `{ "by": "labels", "axes": [...] }` collapses repeated coordinate-label values.
- **Lookup:** `selection`, `label_filter`, label `group_by`, and `align` all find an axis's labels by `dim_names[d]`, then `"d"`, then a single unclaimed entry of the same length. `selection`, `label_filter`, and label `group_by` reject a label list whose length differs from the axis extent.
- **Size:** O(`shape[d]`) — may be stored inline, as attrs, or as a separate 1D array/dataset in the file.

### What labels do _not_ imply

| Capability                      | Needs                                                               |
| ------------------------------- | ------------------------------------------------------------------- |
| `"mean": "time"` (axis name)    | **Dimension names** only                                            |
| Slice rows 100–200 by index     | **Today** — numeric `selection`                                     |
| Slice by timestamp / station id | **Coordinate labels** on `selection` (**done**)                     |
| Filter cells by numeric value   | Top-level **`filter`** wire. Zone-map chunk skip **0.4.1**; cell filter on kept chunks **0.4.4**; exact `eq` posting skip when `INDEX.json` is present. |
| Fast lookup without full scan   | Zone maps for range overlap. Optional value postings for one exact `eq` on a low-cardinality dataset (≤ 64 distinct non-null values). Sorted-axis and label indexes are not this cut. |
| `GROUP BY` a dimension name     | **`group_by`** array + one reduction (**done**, 0.4.2). |
| `GROUP BY` repeated label values | **`group_by`: `{ "by": "labels", "axes": [...] }`** (**done**, 0.6.2). Missing coords fail closed. |
| Windowed stats along one axis   | **`window`** + one reduction (**done**, 0.6.0; mode `bins`/`rolling` in 0.6.1). Not SQL `OVER`. |
| Multi-dataset alignment checks  | **`align`** (**done**, 0.6.1). Metadata only — not a join.          |
| SQL-style join two datasets     | Two queries or spill + caller; **non-goal** as full engine          |

**Append vs join:** growing one dataset over time is a **writer** concern (Phase 7 session writer). Combining two datasets on shared coordinates is **join** semantics — metadata helps **alignment checks**, not automatic join in the query engine.

## Query document (JSON and TOML)

The wire format is **flat**: one top-level reduction key per document (`mean`, `sum`, …). Nested `"operation": { … }` is **rejected** at parse time. **TOML** uses the same keys and semantics after conversion to JSON (see examples below).

### JSON examples

| Write                                                            | Meaning (internal `operation.axes`)                                                                                                                                                                                                                                                                                                                             |
| ---------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `"mean": []`                                                     | Scalar mean over all selected elements                                                                                                                                                                                                                                                                                                                          |
| `"mean": 0`                                                      | Mean over axis **0** (`["0"]`)                                                                                                                                                                                                                                                                                                                                  |
| `"sum": [0, 1]`                                                  | Partial reduction over axes 0 and 1                                                                                                                                                                                                                                                                                                                             |
| `"quantile": { "q": 0.95, "axis": 0 }`                           | Quantile on axis 0 (or `"axes": [0, 1]` for multi-axis)                                                                                                                                                                                                                                                                                                         |
| `"histogram": { "bins": 10, "axis": 0 }`                         | Histogram on axis 0                                                                                                                                                                                                                                                                                                                                             |
| `"histogram": { "bins": 10, "min": 0, "max": 1 }`                | Histogram with fixed edge range (both `min` and `max` required)                                                                                                                                                                                                                                                                                                 |
| `"nan_count": []` / `"nan_count": 0`                             | Count of NaN elements (scalar / partial)                                                                                                                                                                                                                                                                                                                        |
| `"inf_count": []` / `"inf_count": 0`                             | Count of ±infinity elements (scalar / partial; integers contribute 0)                                                                                                                                                                                                                                                                                           |
| `"any_inf": []` / `"any_inf": 0`                                 | True when any element is ±infinity (scalar / partial; integers contribute false)                                                                                                                                                                                                                                                                                |
| `"null_count": []` or `{ "fill": 99, "axis": 0 }`                | Count of fill-missing values (fill from query or dataset attrs)                                                                                                                                                                                                                                                                                                 |
| `"selection": [{ "start_label": "r0", "stop_label": "r1" }, …]`  | Half-open slice by coordinate label (requires footer `coords` for that axis)                                                                                                                                                                                                                                                                                                  |
| `"filter": { "ge": 0, "lt": 40 }` / `{ "is_null": true }`         | Cell-value predicate (AND of closed keys: `eq`/`ne`/`lt`/`le`/`gt`/`ge`, `is_null`/`is_not_null`). Planner **skips** chunks whose zone min/max/null cannot match (missing zones → no skip). `ReadPlan.zone_filter_skipped_chunks` reports those drops. Kept chunks are then filtered **per cell**: tier-A/B folds, `median`, `quantile`, and `histogram` ignore non-matches; materialize and transform keep the selection shape and write **NaN** (`f16`/`f32`/`f64`) or the dataset fill (integers; refused when no fill is set) into non-matching cells, including cells in skipped chunks. Previews attached to reductions use the same masking, except on integer datasets without a usable fill. `eq`, `ne`, and fill values compare at the stored `f16`/`f32` precision. No SQL / expression strings.                        |
| `"label_filter": { "axis": "station", "eq": "nyc" }` | Footer coord-label equality (0.6.6). Pandas-style `axis_labels == eq` (all matching positions, not a contiguous slice). Closed keys only (`axis` / `eq`). AND with cell `filter` and geometric `selection`. Optional `coord_label_postings` in `INDEX.json` skip chunks that lack the label (`index_filter_skipped_chunks`); missing index still matches from footer. |
| `"group_by": ["col"], "sum": []`                                 | One sum per `col` index. Empty reduction axes mean the complement of `group_by`. Together they must cover the rank. Tier-A/B uses `streaming_fold`; `execution.group_count` is the group-axis product. Not valid with `transform`, `covariance`, or `correlation`. |
| `"group_by": {"by":"labels","axes":["col"]}, "sum": []`          | One sum per distinct `col` coordinate label (0.6.2). Repeated labels collapse. Requires footer `coords` on those axes (fail closed if missing). `group_count` is the product of distinct-label counts. Closed keys only (`by` / `axes`); `by` must be `labels`. |
| `"window": {"axis":"time","size":3,"mode":"bins"}, "sum": []` | Windowed reduction along one named axis. `mode` is `bins` (non-overlapping chunks of `size`) or `rolling` (length-`size`, stride `step`). Optional closed keys: `pad` (`none`/`0`/`nan`/`fill`), `step` (rolling only; default 1), `align` (`start`/`end`; short-bin side, or rolling overhang under pad), `min_count` (NaN unless enough real cells; `null` for `all_finite`, `any_nan`, `any_inf`, `arg_min`, and `arg_max`). Empty reduction axes mean reduce only within each window along that axis (other axes kept). Example: extent 5, `size` 2, `bins` → `window_count` 3; same inputs with `rolling` → `window_count` 4. Docs teach **bins** / **rolling** only (not tumbling/sliding). Not a join / SQL `OVER`. Not valid with `group_by`, `transform`, covariance/correlation, or tier-C materialize ops. All wire dtypes (0.6.3). |
| `"align": {"with":"b","axes":["time","lat"]}` | Alignment check between `dataset` and a second catalog name on the listed axes (0.6.1). Reports whether extents / dim names / coordinate labels agree via `execution.alignment` (mismatch is structured, not silent). Not a join or new array. Closed keys only (`with` / `axes`). Mutually exclusive with selection / filter / group_by / window / reduction / pipeline / spill / write. |
| `"pipeline": [{"select":[{},{}]}, {"group_by":["1"],"sum":[]}]` | Ordered steps lowered onto the flat document: `select`, `filter`, one reduction (`group_by` or `window` optional), then `spill` (only without a reduction) or `write`. Repeats, unknown steps, and out-of-order stages fail. Maximum eight steps. Cannot be combined with those keys at the top level. |
| `"covariance": { "axis": 0 }` / `"correlation": 0`               | Rank-2 only; `axis` = observation dimension; `operation_*_order` = variable count                                                                                                                                                                                                                                                                               |
| `"transform": { "method": "zscore", "axis": 0 }`                 | Shape-preserving transform; methods: `zscore`, `minmax`, `l1`, `l2`, `center`, `scale`, `log1p`, `sqrt`, `softmax`; pass-1 stats in `operation_*` / `operation_reduced_*`; div-by-zero → **NaN** with `transform_div_by_zero_*` warnings                                                                                                                        |
| `"nan_mean": []` / `"nan_std": []`                               | Mean/std over finite elements (NaN-skipping); results in `operation_nan_mean` / `operation_nan_std` (or `operation_reduced_nan_*`)                                                                                                                                                                                                                              |
| `"write": "switch"` / `{ "target": "spill", "path": "out.bin" }` | Transform output routing (`ram`, `spill`, `switch`, **`sidecar`**). Sidecar: draft `.tet` in cache → publish beside source (`fs_device` rename/copy). Auto filename `{stem}.{method}[.{timestamp}].tet` (timestamp default **true**); catalog dataset `{source}-{method}`; footer `history` row `op: transform`. Mutually exclusive with top-level **`spill`**. |
| `"execution": { "memory_budget_percent": 40 }`                   | **40%** of host RAM (`memory_budget_percent_bps` = 4000 internally)                                                                                                                                                                                                                                                                                             |
| `"execution": { "fold_parallel": false }`                        | Force sequential chunk visits (not linear scan); default is policy-driven                                                                                                                                                                                                                                                                                       |
| `"spill": "slice.bin"`                                           | Full logical tensor export beside the `.tet` parent (allowlist applies). Cannot be combined with a reduction or `transform`.                                                                                                                                                                                                                                                                                         |

`memory_budget_percent_bps` is still accepted in JSON for embedders; serialization prefers **`memory_budget_percent`**. Nested `"output": { … }` is rejected (use **`spill`**). Axis specs accept **non-negative decimals** (`0`) or **dimension names** (`"time"`) when `dim_names` is in footer metadata — see [Dimension names vs coordinate labels](#dimension-names-vs-coordinate-labels).

Serializing a parsed `QueryDocument` to JSON and parsing it again yields the same document. Dimension names stay strings, and an explicit `"write": "switch"` or `"execution": {}` is kept.

At most **one** reduction key per document. Unknown top-level fields are rejected (`deny_unknown_fields` style in [`parse_query_value`](../src/query/document_wire/parse.rs)).

Operation objects accept only their own options plus one of `axis` or `axes`: `q` for `quantile`; `bins`, `min`, and `max` for `histogram`; `fill` for `null_count`; `method` for `transform`. Other operations accept only `axis` or `axes`. Unknown options, both `axis` and `axes` together, and values of the wrong type (including `null`) are rejected. `q`, `min`, `max`, and `fill` must be finite numbers, so TOML `nan` and `inf` are rejected too.

### TOML examples

Equivalent TOML for the same wire (parametric ops use inline tables; `selection` uses `[[selection]]` array-of-tables):

| TOML                                                      | Same as JSON                                            |
| --------------------------------------------------------- | ------------------------------------------------------- |
| `dataset = "temperature"` / `mean = []`                   | `"dataset": "temperature", "mean": []`                  |
| `mean = 0`                                                | `"mean": 0`                                             |
| `sum = [0, 1]`                                            | `"sum": [0, 1]`                                         |
| `[quantile]` / `q = 0.95` / `axis = 0`                    | `"quantile": { "q": 0.95, "axis": 0 }`                  |
| `[execution]` / `memory_budget_percent = 40`              | `"execution": { "memory_budget_percent": 40 }`          |
| `spill = "slice.bin"`                                     | `"spill": "slice.bin"`                                  |
| `[[selection]]` / `start = 0` / `stop = 100` / `step = 2` | `"selection": [{ "start": 0, "stop": 100, "step": 2 }]` |
| `[filter]` / `ge = 0` / `lt = 40`                         | `"filter": { "ge": 0, "lt": 40 }`                       |

```toml
dataset = "temperature"
mean = []

[[selection]]
start = 0
stop = 100
step = 2
```

```bash
tet query q.toml -t data.tet -x -q
```

**Not supported in TOML:** nested `"operation"` / `"output"` objects (same rejection as JSON). Line-oriented query profiles remain a possible later front-end.

## Operations (shipped in v1)

Reduction keys map to response fields below. **Scalar** = empty axis list (`[]` on the wire); **partial** = one or more axis indices.

| Operation / JSON key | Scalar (`[]`)                                                                                   | Non-empty axes (partial reduction)                                                                                 |
| -------------------- | ----------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------ |
| `sum`                | `operation_sum`                                                                                 | `operation_reduced_sum` + `operation_reduced_shape`                                                                |
| `mean`               | `operation_mean`                                                                                | `operation_reduced_mean` + `operation_reduced_shape`                                                               |
| `min`                | `operation_min`                                                                                 | `operation_reduced_min` + `operation_reduced_shape`                                                                |
| `max`                | `operation_max`                                                                                 | `operation_reduced_max` + `operation_reduced_shape`                                                                |
| `count`              | `operation_element_count`                                                                       | `operation_reduced_count` + `operation_reduced_shape`                                                              |
| `var`                | `operation_var`                                                                                 | `operation_reduced_var` + `operation_reduced_shape`                                                                |
| `std`                | `operation_std`                                                                                 | `operation_reduced_std` + `operation_reduced_shape`                                                                |
| `product`            | `operation_product`                                                                             | `operation_reduced_product` + `operation_reduced_shape`                                                            |
| `norm_l1`            | `operation_norm_l1`                                                                             | `operation_reduced_norm_l1` + `operation_reduced_shape`                                                            |
| `norm_l2`            | `operation_norm_l2`                                                                             | `operation_reduced_norm_l2` + `operation_reduced_shape`                                                            |
| `all_finite`         | `operation_all_finite`                                                                          | `operation_reduced_all_finite` + `operation_reduced_shape`                                                         |
| `any_nan`            | `operation_any_nan`                                                                             | `operation_reduced_any_nan` + `operation_reduced_shape`                                                            |
| `any_inf`            | `operation_any_inf`                                                                             | `operation_reduced_any_inf` + `operation_reduced_shape`                                                            |
| `arg_min`            | `operation_argmin_index`                                                                        | `operation_reduced_argmin` + `operation_reduced_shape`                                                             |
| `arg_max`            | `operation_argmax_index`                                                                        | `operation_reduced_argmax` + `operation_reduced_shape`                                                             |
| `median`             | `operation_median`                                                                              | `operation_reduced_median` + `operation_reduced_shape`                                                             |
| `quantile`           | `operation_quantile` (`q` field)                                                                | `operation_reduced_quantile` + `operation_reduced_shape`                                                           |
| `histogram`          | `operation_histogram_counts`, `operation_histogram_edges`                                       | `operation_reduced_histogram_counts` (flat `out_len × bins`, row-major; edges omitted) + `operation_reduced_shape` |
| `nan_count`          | `operation_nan_count`                                                                           | `operation_reduced_nan_count` + `operation_reduced_shape`                                                          |
| `inf_count`          | `operation_inf_count`                                                                           | `operation_reduced_inf_count` + `operation_reduced_shape`                                                          |
| `null_count`         | `operation_null_count`                                                                          | `operation_reduced_null_count` + `operation_reduced_shape`                                                         |
| `nan_mean`           | `operation_nan_mean`                                                                            | `operation_reduced_nan_mean` + `operation_reduced_shape`                                                           |
| `nan_std`            | `operation_nan_std`                                                                             | `operation_reduced_nan_std` + `operation_reduced_shape`                                                            |
| `covariance`         | `operation_covariance`, `operation_covariance_order`                                            | — (rank-2 only; observation axis via `axis` / `axes`)                                                              |
| `correlation`        | `operation_correlation`, `operation_correlation_order`                                          | — (rank-2 only)                                                                                                    |
| `transform`          | `transform_method`, pass-1 `operation_*` / `operation_reduced_*`; pass-2 output in RAM or spill | Shape-preserving; not a single scalar aggregate field.                                                             |

Population **`var` / `std`**, `ddof = 0`. When a filter keeps no cells, `mean`, `min`, `max`, `var`, and `std` return NaN for that result or output cell. **`norm_l2`** is √(sum of squares).

`arg_min` and `arg_max` return JSON `null` when no cells remain, for example when `filter` or `label_filter` rejects every cell behind a result. This holds for scalar, per-axis, `group_by`, and windowed results on every execution path. NaN cells still count as cells, so an all-NaN input returns its lowest index.

| Scalar result | JSON | Rust `operation_argmin_index` / `operation_argmax_index` |
| ------------- | ---- | -------------------------------------------------------- |
| Operation did not run | field omitted | `None` |
| No cells remain | `"operation_argmin_index": null` | `Some(None)` |
| Index found | `"operation_argmin_index": 3` | `Some(Some(3))` |

Check for the key itself to tell the first two apart; a lookup that defaults to null hides the difference. `operation_reduced_argmin` and `operation_reduced_argmax` put `null` in the affected position (`Vec<Option<u64>>` in Rust).

**`correlation`** returns NaN for every entry that involves a constant variable, including that variable's diagonal. This covers a selection with a single observation, where every variable is constant. In-memory, spilled, and distributed execution agree. JSON output (`full`, `json`, `stats`, jobs, and the C API) writes these entries as `null`; `quiet` and `table` print `NaN`.

### Dtypes

| Wire tag | Name  | Writer | Query execution                                                                                 |
| -------- | ----- | ------ | ----------------------------------------------------------------------------------------------- |
| `1`      | `f32` | yes    | yes (`f32_preview`; tier-A/B GPU when routed)                                                   |
| `2`      | `f64` | yes    | yes (`f64_preview`)                                                                             |
| `3`      | `i32` | yes    | yes (`i32_preview`; aggregates promote to `f64` in fold paths)                                  |
| `4`      | `i64` | yes    | yes (`i64_preview`; aggregates promote to `f64` in fold paths)                                  |
| `5`      | `u8`  | yes    | yes (`u8_preview`; tier-A/B fold; booleans import as `u8`)                                      |
| `6`      | `u16` | yes    | yes (`u16_preview`)                                                                             |
| `7`      | `i16` | yes    | yes (`i16_preview`)                                                                             |
| `8`      | `u32` | yes    | yes (`u32_preview`)                                                                             |
| `9`      | `f16` | yes    | yes (`f16_preview`; scalar tier-A/B fold; promoted to `f32` on GPU; partial-axis fold rejected) |
| `10`     | `u64` | yes    | yes (`u64_preview`)                                                                             |

Element size and budget math: [`ElementDtype`](../src/utils/dtype.rs). **`transform`** supports **`f32`** / **`f64`** only.

Quantile example (exact selection on sorted values, linear blend between adjacent ranks):

```json
{ "dataset": "a", "quantile": { "q": 0.95 } }
```

Histogram example (equal-width bins from per-cell min/max; scalar returns edges):

```json
{ "dataset": "a", "histogram": { "axis": 0, "bins": 10 } }
```

`median` and `quantile` skip NaN and return NaN when no values remain. `histogram` counts only finite values inside `[min, max]`; without an explicit range it spans the finite values, and returns zero counts with NaN edges when there are none. All three ignore cells rejected by `filter` or `label_filter` and work on every dtype.

Example:

```json
{
  "dataset": "temperature",
  "mean": 0,
  "execution": { "memory_budget_percent": 40 }
}
```

Spill example (full logical tensor to disk, no JSON preview floats required):

```json
{
  "dataset": "temperature",
  "spill": "/tmp/temp_slice.bin"
}
```

Transform sidecar example (publish a one-chunk `.tet` beside the source; published path in `execution.spill_f32_path`):

```json
{
  "dataset": "temperature",
  "transform": { "method": "zscore" },
  "write": { "target": "sidecar", "timestamp": false }
}
```

Auto filename when `path` is omitted: `{stem}.{method}[.{UTC timestamp}].tet` (`timestamp` defaults **true**). Catalog dataset name: `{source}-{method}` (e.g. `temperature-zscore`).

**Execution paths today:**

- **Preview only** (no `operation`, no spill) — **`capped_in_memory`** when logical size ≤ budget.
- **Streaming ops** (`sum`, `mean`, …) — **`streaming_fold`**: scalar (empty axis list) via **`fold_read_plan_scalar_operation`**; partial axes via **`fold_read_plan_partial_operation`**. Preview is the first `n` logical values in dtype-matched preview arrays (`f32_preview`, `u8_preview`, …) when `raw_f32_preview_max > 0`.
- **Materialize-required ops** (`median`, `quantile`, `histogram`) — **`in_memory_materialize`** when logical size ≤ budget; **`temp_spill_materialize`** when over budget (engine temp file under cache allowlist, removed after the op). Requires `--tet` (or explicit **`SpillPathAllowlist`**) so temp paths are allowed.
- **Export spill** — **`mmap_spill`** when **`spill`** is set; `validate_query` rejects it alongside a reduction key. Preview is read from the spilled file (single full decode; dtype-native bytes).
- **Transform** — **`transform_ram`** when logical size ≤ budget; **`transform_spill`** when over budget or `write.target = spill`; **`transform_sidecar`** when `write.target = sidecar` (draft in cache → publish `.tet` beside source). Pass-1 fold stats in `operation_*`; pass-2 output in RAM, spill path, or sidecar file (`f32`/`f64` only). Pass 2 rewrites dense unit-step tiles as contiguous slices. A fully covered dense spill writes those tiles from each worker and keeps the spill file out of the page cache.

Supported dtypes: wire tags in [`DATASET_DTYPE_TAG_V1`](../src/catalog/mod.rs) — see table above and [`layout_v1.md`](layout_v1.md). Tier-A/B aggregates promote integers to **`f64`** in `operation_*`. The preview cap does **not** truncate `operation_*` aggregates.

### Window edges

| `mode` | `align` | Placement |
| ------ | ------- | --------- |
| `bins` | `start` | Bins start at 0. A short last bin is padded on the right. |
| `bins` | `end` | The last bin ends with the axis. A short first bin is padded on the left. |
| `rolling` | `start` | Without padding, only full windows. With padding, the first window overhangs the left edge and holds one real cell; windows advance by `step` while their end stays on the axis. |
| `rolling` | `end` | Requires padding. The first window starts at 0; windows advance by `step` while their start stays on the axis, and may overhang the right edge. |

`arg_min` and `arg_max` return a position inside the window. Padded windows count pad slots, so with one left pad slot the first real cell is at index 1. An unpadded short bin counts from its first real cell. Ties go to the lowest index.

A window with fewer real cells than `min_count` (default 1) returns NaN for numeric reductions. Pad slots and cells rejected by a filter do not count. `all_finite`, `any_nan`, `any_inf`, `arg_min`, and `arg_max` return JSON `null` for that window, for example `"operation_reduced_any_nan": [false, null]` or `"operation_reduced_argmin": [1, null]`. In Rust these fields hold `Vec<Option<bool>>` or `Vec<Option<u64>>`. Outside windows, boolean reductions always return `true` or `false`.

## Operations roadmap (planned)

Long-term product directions (cloud I/O, indexing, distributed execution, scientific semantics) live in [`roadmap.md`](roadmap.md). This section covers **query operations and tiers** only.

New ops should declare which **implementation tier** they use. That keeps “huge tensor + one number” fast while harder stats stay explicit about memory.

### Implementation tiers

| Tier  | Name                             | When to use                                                | Engine pattern                                                                                                                         |
| ----- | -------------------------------- | ---------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| **A** | **Scalar fold**                  | `axes: []`, associative or online stats                    | [`scalar_fold`](../src/query/dispatch.rs) → parallel chunks (in-core), linear scan (out-of-core contiguous raw), or sequential chunks. |
| **B** | **Partial-axis fold**            | Non-empty `axes`, element-wise combine along dimensions    | [`partial`](../src/query/fold/partial/mod.rs) with same `FoldIoPolicy` chunk ordering.                                                 |
| **C** | **Materialize-required**         | Needs full logical tensor order, sort, or index of extrema | Full decode (or spill file); may add new `operation_*` response fields.                                                                |
| **D** | **Out of scope for `Operation`** | Writers, dtype views, foreign format import                | Separate APIs (`materialize_*`, `tet convert`, metadata), not the JSON `operation` enum.                                               |

### Tier 1 — shipped (v1)

**Done:** tier-A/B streaming ops (`sum`, `mean`, `min`, `max`, `count`, `var`, `std`, `product`, `norm_l1`, `norm_l2`, `all_finite`, `any_nan`, `any_inf`, `arg_min`, `arg_max`) — scalar + partial axes.

**Done (v1):** element-wise **`transform`** — methods above; pass-1 fold stats, pass-2 rewrite; **`write`**: `switch` (default), `ram`, `spill`, **`sidecar`**; `f32`/`f64` only; zero denominator → **NaN** plus capped `transform_div_by_zero_indices` in the execution response. NaN and infinite inputs pass through unchanged and are left out of the pass-1 stats.

### Tier 2 — tensor stats (shipped)

**Shipped (index ops):** `arg_min`, `arg_max` (scalar logical index; partial = index within reduced axes fiber). Ties return the lowest index. `min`, `max`, `arg_min`, and `arg_max` skip NaN; when every value is NaN, `min`/`max` return NaN and `arg_min`/`arg_max` return the lowest index.

| Op                           | Tier (typical) | Notes                                                                    |
| ---------------------------- | -------------- | ------------------------------------------------------------------------ |
| **`argmin` / `argmax`**      | C → **A/B**    | **Done** as `arg_min` / `arg_max`.                                       |
| **`median`**                 | C              | **Done** (scalar + partial axes).                                        |
| **`quantile` / `histogram`** | C              | **Done** (scalar + partial axes; histogram partial returns counts only). |

### Phase 9 ops (shipped)

See [README — Library use](../README.md#library-use) and Phase 9 notes in this file.

| Op (wire key)                | Tier (typical) | Notes                                                                                                                         |
| ---------------------------- | -------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| **`nan_count`**              | A/B            | Count of NaN elements; complements **`any_nan`** (boolean).                                                                   |
| **`inf_count`**              | A/B            | Count of ±infinity; complements **`any_inf`** (boolean).                                                                      |
| **`any_inf`**                | A/B            | True when any element is ±infinity (float/`f16`; integers contribute false).                                                  |
| **`null_count`**             | A/B            | Fill from query `fill` or footer attrs (`_FillValue`, `missing_value`, `fill_value`). CF-decoded imports store NaN and have no active fill; use `nan_count`. |
| **Related QC counts**        | A/B            | Deferred — e.g. `finite_count`.                                                                                               |
| **Histogram `min` / `max`**  | C              | **Done** — caller-supplied bin edges on scalar histogram (both required when either set).                                     |
| **Covariance / correlation** | C              | **Done** — rank-2; `axis` = observation dimension (`operation_covariance` / `operation_correlation` row-major `order×order`). |
| **Named axis in JSON**       | —              | `"mean": "time"` via `dim_names` (resolver only).                                                                             |
| **Coord label slice**        | —              | **Done** — `selection` `start_label` / `stop_label` ([`resolve_selection.rs`](../src/query/resolve_selection.rs)).            |

### Tier 3 — not `Operation` enum variants

These match the product vision but belong **beside** the reduction enum:

| Capability                                | Why separate                                                                                                                                                                                                                                                                                                   |
| ----------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Read / export**                         | Plan + materialize or `output.spill` ([`OutputHint::SpillArray`](../src/query/types/document.rs)); **`.tet` → Zarr / HDF5 / NetCDF** via `tet export` ([`export`](../src/export/mod.rs)); **transform sidecar** publishes a derived `.tet` beside the source ([`transform/sidecar.rs`](../src/query/transform/sidecar.rs)). |
| **`cast` / integer dtypes**               | **`i32` / `i64`** on disk and in materialize/query fold (**done**).                                                                                                                                                                                                                                            |
| **Named axis labels**                     | **Done** — footer `dim_names` resolves `"time"` to axis index at plan time ([`resolve_axes.rs`](../src/query/resolve_axes.rs)).                                                                                                                                                                                |
| **Coordinate labels / filter-by-value**   | **Slice by label** shipped (`start_label` / `stop_label`). **Zone-map chunk skip** shipped in **0.4.1** (`zone_filter_skipped_chunks`). **Cell filter** ships in **0.4.4**: folds ignore non-matches inside kept chunks; materialize and transform stay dense (NaN for floats, dataset fill for integers). **Exact `eq` postings** (`index_filter_skipped_chunks`) drop chunks the zone map kept when `INDEX.json` is present and the literal encodes as one raw value. Missing or bad index: zone maps only. **Group-by** over dimension names shipped in **0.4.2**. **Label-value group-by** shipped in **0.6.2** (`group_by` `{ "by": "labels", "axes": [...] }`). **Footer label equality** shipped in **0.6.6** (`label_filter` + optional `coord_label_postings`). |
| **`rechunk` / resample**                  | Writer / transform path, not read-time aggregate.                                                                                                                                                                                                                                                              |
| **Linear algebra** (`matmul`, `einsum`)   | Belongs in caller libraries on materialized slabs.                                                                                                                                                                                                                                                             |
| **Spectral / ML** (FFT, CWT, conv, train) | Same: materialize or spill, then NumPy / SciPy / PyTorch / JAX — not chunk-local in the engine.                                                                                                                                                                                                                |
| **SQL / joins**                           | Explicit non-goal (see [README](../README.md)).                                                                                                                                                                                                                                                                |
| **CLI query history**                     | **Done** — platform cache JSONL (`tet qhist list` / `run`; `hist` alias); `TET_QUERY_HISTORY_MAX` rotation; `.tet` footer via `tet info --history`.                                                                                                                                                            |

### Non-goals for the JSON `operation` field

- Arbitrary per-chunk user callbacks (needs a sandbox and stable ABI).
- Plugin codecs or filters beyond the v1 catalog codec tags.
- Guarantees about numerical order beyond logical row-major **preview** order (aggregates are commutative where noted).
- **FFT, CWT, convolution, and ML ops** — export a hyperslab, then run ecosystem libraries (e.g. NumPy / SciPy / PyTorch via [**tet-py**](https://github.com/Latka-Industries/tet-py) — see [`ffi.md`](ffi.md)).
- **Query replay / result cache in `.tet`** — use optional client-side memoization (`tet qhist` stores recent query JSON in platform cache only; does not mutate the file or skip decode by default).

When adding an op, update this table, [`Operation`](../src/query/types/document.rs), `validate_query` / `document.rs`, `reduction/` / `operations.rs` / `partial/`, and (if tier **C**) `materialize_stats.rs`.

## JSON security (input and output)

The query control plane (JSON or TOML input) is a **declarative document**, not executable code. There is no query language interpreter, SQL engine, or “run this string from the payload” path. Security still matters in **both directions**: untrusted input must not drive memory-unsafe or out-of-policy behavior, and untrusted consumers must not treat output JSON as shell/HTML/SQL without encoding.

Job files (`tet run` / [`docs/job.md`](job.md)) follow the same trust model: documents are data; the host chooses which paths to open.

### Checklist (product)

| # | Rule | Notes |
| - | ---- | ----- |
| 1 | **Verify before open** when bytes are external | Run `tet verify` (or a job `verify` step) before query/index on untrusted ingest. Advisory in trusted pipelines; **not** mandatory on every `open`. |
| 2 | **Host owns `.tet` / package paths** | Paths come from CLI flags / API args / job step fields the **operator** wrote — never invent a store path from nested query-document fields alone. |
| 3 | **Spill allowlist; don’t widen casually** | [`SpillPathAllowlist`](../src/query/engine/spill_policy.rs), CLI `--spill-allow` / job `spill_allow`. Default roots stay tight. |
| 4 | **Query/job JSON is data** | No shell, SQL, or path construction by concatenating raw document fields. |
| 5 | **Response dataset/axis labels = untrusted display text** | Escape for HTML/logs; never `eval` response JSON. |
| 6 | **HTTP wrappers: auth, rate limits, body size, dataset allowlist outside the crate** | Document and enforce in your service. This library does **not** ship a multi-tenant auth daemon. |

Site UX guide (consume-facing): docs.tetration.sh **Trust boundaries** (ships with 0.8.3).

### Threat model (v1)

| Surface                | Source                                                   | Risk if mishandled                                                                                                  |
| ---------------------- | -------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------- |
| **Query JSON/TOML in** | User, HTTP body, stdin, agent prompt                     | DoS (huge/deep payload), logic abuse (absurd selection), confused deputy (if a host passes paths from the document) |
| **Job TOML/JSON in**   | Operator job file / CI artifact                          | Same as query for parse DoS; path steps resolve under `--root` — host must not run untrusted job files blindly      |
| **`.tet` mmap**        | Caller-chosen file path (CLI flag / job `tet`/`path`, not a nested query field) | Malicious file → bad index spans (mitigated in [catalog robustness](#robustness-catalog-index)); prefer verify first |
| **Query JSON out**     | `QueryResponse` pretty-print                             | Log/UI injection if embedded raw; unsafe `eval` in downstream scripts                                               |
| **Binary payloads**    | Chunk bytes on disk                                      | Not inlined in JSON; decoded only through catalog + read plan                                                       |
| **Spill path**         | `"spill"` string in query JSON/TOML                      | Host path chosen by caller; validated against [`SpillPathAllowlist`](../src/query/engine/spill_policy.rs)           |

The **dataset name** and **operation axis labels** in JSON are echoed in responses and errors. Treat them as **untrusted display data** unless your deployment pre-validates them.

### Input protections (today)

Implemented in [`document.rs`](../src/query/document.rs) and planning:

1. **Typed `serde` deserialization** — JSON maps into fixed structs/enums ([`QueryDocument`](../src/query/types/document.rs), [`Operation`](../src/query/types/document.rs)); there is no dynamic “operation name → callback” table fed by arbitrary strings.
2. **Closed `operation` enum** — Only the v1 ops listed above deserialize; unknown tags, unknown operation options, and mistyped option values fail at parse time.
3. **Axis tokens restricted** — `operation.axes` entries must be non-empty **ASCII decimal** indices (e.g. `"0"`) or **dimension names** (e.g. `"time"`); arbitrary expressions and coordinate values are rejected ([`validate_operation_axis_token`](../src/query/document.rs)).
4. **Slice sanity** — `step != 0`; when both `start` and `stop` are set, `start < stop`.
5. **Non-empty `dataset`** — Whitespace-only names rejected.
6. **Catalog binding** — After parse, selection rank/shape and axis indices are checked against the mmap’d dataset ([`plan_query_with_tet_mmap`](../src/query/engine/run.rs), [`resolved_dense_global_box`](../src/query/plan/selection.rs)); JSON cannot name chunk file offsets directly.
7. **No `.tet` path in query JSON** — Opening a `.tet` file uses the **host** path (`--tet`, API argument), not a field inside the query document. Spill **output** paths _are_ in JSON today; deployments should allowlist or rewrite them.
8. **Size and shape caps** — [`parse_query_json`](../src/query/document.rs) / [`parse_query_toml`](../src/query/document_toml.rs) reject payloads over [`QueryLimits::DEFAULT.max_json_bytes`](../src/query/document.rs) (1 MiB) and nesting depth over [`QueryLimits::DEFAULT.max_json_depth`](../src/query/document.rs) (64) on the converted JSON tree. [`validate_query`](../src/query/document.rs) caps `dataset` length, `selection` rank and `operation.axes` count (≤ [`MAX_NDIM`](../src/catalog/mod.rs)), per-axis label length, and **`filter`** predicate count via **`QueryLimits::DEFAULT`**.
9. **`deny_unknown_fields`** — [`QueryDocument`](../src/query/types/document.rs) and nested input types reject unexpected keys at parse time (after TOML→JSON conversion). Top-level **`filter`** accepts only closed compare / null keys (no SQL strings or expression trees).
10. **Fuzz / property tests** — `src/tests/query.rs` proptest: random UTF-8 must not panic in `parse_query_json` / `validate_query`; TOML covered by unit tests on representative profiles.

**Not enforced yet (deployments should add limits):**

- Canonical JSON / duplicate-key rejection (depends on `serde_json` behavior).
- Rate limiting, authentication, request body size, and dataset allowlists on any HTTP wrapper around `tet query` / `tet run` — **outside this crate** (checklist item 6).

**Fuzz:** `parse_query_json` and `parse_job` cargo-fuzz targets (`fuzz/`; CI `fuzz-smoke`). Job fuzz is parse/validate only — not full executor / `tet run`.

### Output protections (today)

1. **`serde_json` serialization** — Strings in `QueryResponse` are JSON-escaped when written (`tet query --format full` pretty-print, or `json` / `stats` compact JSON).
2. **Bounded preview arrays** — `execution.f32_preview` / `execution.f64_preview` are capped by `--preview-f32` / `raw_f32_preview_max`; aggregates use full-tensor math but return numeric summaries, not opaque blobs.
3. **Server-generated messages** — Most `message` text is produced by the engine; user strings appear mainly as echoed `dataset` / axis labels and in validation errors.

### Caller responsibilities (either direction)

#### Ingesting query JSON or TOML (and job files)

- Cap input size and parse time; reject documents above policy limits before calling the library.
- Do not build shell commands, SQL, or file paths by string-concatenating raw document fields.
- Keep the `.tet` / package path under caller control (allowlist directories, no user-supplied absolute paths in multi-tenant services unless intended). Job `path` / `tet` / `from` / `to` fields are still host-owned — only run job files you trust.
- Prefer **verify before query** when the bytes came from outside your trust boundary ([`docs/job.md`](job.md#trust-boundaries-jobs)).
- For **`spill`**, validate or rewrite the path before execution (path traversal, writable location, quota); do not casually widen `--spill-allow`.
- If you expose HTTP: put **auth, rate limits, body size, dataset allowlist** in the wrapper — not in this crate.

**Consuming `QueryResponse` JSON**

- Treat the document as **data**, not instructions: never `eval`, `source`, or template-interpolate response JSON into code without a schema.
- When embedding in HTML, email, or terminals, apply normal contextual escaping (JSON ≠ safe HTML).
- For logs, prefer structured JSON logging or strip/control characters in echoed `dataset` names if logs are human-facing.

### Hardening roadmap

| Item                                       | Direction | Notes                                                                                                             |
| ------------------------------------------ | --------- | ----------------------------------------------------------------------------------------------------------------- |
| Input size / depth limits                  | In        | **Done** — `QueryLimits::DEFAULT`                                                                                 |
| `deny_unknown_fields`                      | In        | **Done** on query input types                                                                                     |
| Dataset / axis length caps                 | In        | **Done** in `validate_query` via `QueryLimits`                                                                    |
| Spill path allowlist                       | In/out    | **Done** — `SpillPathAllowlist`, `plan_query_with_tet_mmap_ex`, CLI `--spill-allow`                               |
| Response schema version + stability        | Out       | Document breaking changes                                                                                         |
| Fuzz `parse_query_json` / `validate_query` | In        | **Done** — cargo-fuzz + proptest; post-0.6 corpus covered (window / group_by / label_filter) via conformance seeds |
| Fuzz `parse_job` (parse + validate)        | In        | **Done** — cargo-fuzz (THI-651); executor / `tet run` fuzz out of scope for 0.8.3                                 |
| TOML query front-end                       | In        | **Done** — [`parse_query_toml`](../src/query/document_toml.rs), CLI `.toml` + auto-detect                         |
| Redaction mode for echoed fields           | Out       | Multi-tenant logging                                                                                              |
| Capped preview without full-buffer alloc   | In        | **Done** — bounded scatter buffer when `max_elements < logical`                                                   |
| Parallel streaming fold (tier A/B ops)     | In        | **Done** — Rayon over chunks when in-core; see [Adaptive fold I/O](#adaptive-fold-io)                             |
| Out-of-core linear scan                    | In        | **Done** — contiguous raw hyperslab + SIMD windows; [PR #7](https://github.com/Latka-Industries/tetration/pull/7) |

## Robustness (catalog index)

- Catalog robustness and index property tests: [`src/tests/catalog.rs`](../src/tests/catalog.rs).
- Query planning, materialize, operations, memory budget, all dtype paths, tier-C stats, transform: [`src/tests/query.rs`](../src/tests/query.rs).
- Fold I/O policy and contiguous-span detection: [`src/tests/fold.rs`](../src/tests/fold.rs).
- Generated differential and metamorphic query checks (fixed seeds): [`src/tests/generated_query.rs`](../src/tests/generated_query.rs).
- SIMD bulk folds vs scalar reference: [`src/tests/variance_simd.rs`](../src/tests/variance_simd.rs).
- Bulk variance vs Welford reference: [`src/tests/reduction.rs`](../src/tests/reduction.rs).
- Device routing + GPU smoke: [`src/tests/device.rs`](../src/tests/device.rs).
- Cross-volume publish helpers: [`src/tests/fs_device.rs`](../src/tests/fs_device.rs).
- CLI output / info / history: [`src/tests/cli_output.rs`](../src/tests/cli_output.rs), [`src/tests/cli_info.rs`](../src/tests/cli_info.rs), [`src/tests/cli_history.rs`](../src/tests/cli_history.rs).
- File health: [`src/verify/`](../src/verify/), [`src/tests/verify.rs`](../src/tests/verify.rs), [`src/tests/repair.rs`](../src/tests/repair.rs), [`src/tests/verify_fixtures.rs`](../src/tests/verify_fixtures.rs), committed CLI smoke [`fixtures/small/tet/`](../fixtures/small/tet/README.md).
- Phase 9 ops + export + metadata: [`src/tests/resolve_axes.rs`](../src/tests/resolve_axes.rs), [`src/tests/resolve_selection.rs`](../src/tests/resolve_selection.rs), [`src/tests/covariance.rs`](../src/tests/covariance.rs), [`src/tests/export.rs`](../src/tests/export.rs), [`src/tests/metadata.rs`](../src/tests/metadata.rs).
- C ABI (feature `tetration-ffi`): [`src/tests/ffi.rs`](../src/tests/ffi.rs).
- Payload decode uses [`src/utils/le_pod.rs`](../src/utils/le_pod.rs) (`f32_le` / `f64_le` / …; bytemuck; aligned cast when possible).

## Intentional gaps (v1)

- Direct callers can still use **`materialize_read_plan_f32_le`** / **`_f64_le`** (always sequential) or **`_parallel`** twins; execution picks parallel decode/fold per `FoldIoPolicy` (see [Adaptive fold I/O](#adaptive-fold-io)). The `_parallel` functions return an error, before writing anything, when a hand-built plan repeats a `chunk_index` or has a logical shape too small for its selection.
- Cell-value **`filter`** skips impossible chunks via zone maps (`zone_filter_skipped_chunks`). An exact `eq` whose literal encodes as one raw value can then drop more of those chunks via optional value postings (`index_filter_skipped_chunks`) when the generation manifest says the index is present and the blob hashes. Ranges, `ne`, null tests, inexact literals, and a missing or unknown index stay on zone maps. The same predicate then applies to cells inside kept chunks. Folds accumulate only matches. Materialize and transform stay **dense** (same shape): non-matches are NaN for floats, or the dataset fill for integers. Integer materialize under `filter` without `_FillValue` / `missing_value` / `fill_value` is refused. **`group_by`** array form (0.4.2) partitions by dimension name; **`group_by` labels form** (0.6.2) collapses repeated coordinate labels. Both stream tier-A/B folds. **`operation.axes`** accepts decimal indices or **dimension names** (`dim_names`), not coordinate values — see [Dimension names vs coordinate labels](#dimension-names-vs-coordinate-labels).
- Spill path must lie under default roots (canonical **`.tet` parent** and descendants + platform `…/tetration` cache dirs) or `--spill-allow`; relative **`"spill"`** paths resolve against the **`.tet` directory** (not shell cwd), or the directory holding a `.tet.d` package. The source file, package contents, and symlink targets are refused ([details](#spill-path-allowlist)).
- Integer and narrow float dtypes (`u8`–`u64`, `f16`) are supported in writers, convert, and query execution (tier-A/B aggregates promote to `f64` for fold paths).
- Query hardening (JSON and TOML): byte size, depth, `deny_unknown_fields`, and string/rank caps via **`QueryLimits`**; spill path policy via **`SpillPathAllowlist`** (see [JSON security](#json-security-input-and-output)).
