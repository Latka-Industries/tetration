# `catalog` — datasets, chunk index, and I/O

Maps the on-disk layout **after** the superblock: dataset directory, `TIDX` chunk index, raw/zstd payloads, and optional `THST` footer. This is the core read/write surface for `.tet` files.

Spec: [`docs/layout_v1.md`](../../docs/layout_v1.md).

## Embedder entrypoints

| Type / fn             | Use                                                              |
| --------------------- | ---------------------------------------------------------------- |
| `TetWriterSession`    | Buffer datasets, `commit()` or `commit_with_fill()` → one `.tet`; both count fill values as nulls in zone maps |
| `TetDatasetWrite`     | In-memory row-major tiles: `f32_row_major`, `f64_row_major`, `row_major(dtype, …)` |
| `TetDatasetStreamSpec`| Streaming geometry: same builders, fill tiles at commit          |
| `TetFile`             | Open for mmap; `summary()`, path, backing mmap                   |
| `TetPackage`          | `.tet.d` skeleton: create/open, `CURRENT`, publish lock, seal `packed.tet` ([writer protocol v2](../../docs/writer_protocol_v2.md)) |
| `TetPackagePin`       | Reader pin: one generation for the life of a query handle (`pin_current` / `pin_generation`) |
| `TetShardWriter`      | Staging shard: `part-*.tet` + `PART_META.json` (no `CURRENT` flip) — multi-writer ingest |
| `publish_parts`       | Committer: frozen part ids → lock → merge new parts onto `CURRENT` into `packed.tet` (keeping dataset metadata) → seal generation / flip `CURRENT`. `PublishPartsOptions` replaces or drops datasets |
| `read_tet_summary_v1` | Parse catalog from bytes (no extra health checks)                |
| `TetFileSummaryV1`    | Superblock + datasets + chunks + history + metadata              |

Verify APIs are implemented in [`verify`](../verify/README.md) but re-exported here for compatibility.

## Submodules

| File              | Role                                                                           |
| ----------------- | ------------------------------------------------------------------------------ |
| `dataset.rs`      | Dataset directory record encoding (`name`, `dtype`, `shape`, `chunk_shape`, …) |
| `index.rs`        | `TIDX` header + `ChunkIndexEntryV1` parse/validate                             |
| `file_layout.rs`  | Shared chunk-grid math, index sizing, payload cursor (create/append/stream)    |
| `tile.rs`         | Chunk grid counts; which chunk coords intersect a global box                   |
| `write.rs`        | Create new files from in-memory tensors                                        |
| `stream_write.rs` | One-chunk-at-a-time writer (`StreamTileJob`)                                   |
| `append.rs`       | Add datasets to an existing file (rewrites catalog + index); `merge_tet_files` |
| `history.rs`      | `THST` footer: convert history rows, metadata blob refs                        |
| `metadata.rs`     | Typed `metadata` JSON (axes, coord labels, file/dataset attrs)                 |
| `merge_metadata.rs` | Combine footer metadata across merged parts; reject conflicts (`MetadataConflict`) |
| `execution.rs`    | Per-file defaults in chunk index header (memory budget bps)                    |
| `session.rs`      | `TetWriterSession` / `TetFile` façade; `TetDatasetWrite` / `TetDatasetStreamSpec` |
| `package.rs`      | `.tet.d` package roles (`PROTOCOL`, `CURRENT`, staging/generations/publishing)   |
| `store/`          | `PackageStore` (`ReadAt` / `WritePart` / `PublishGeneration`): `LocalStore` + `MemoryStore` (THI-469). `prune_store` drops leftover staging and sealed generations older than `CURRENT` / `CURRENT-1` (THI-557) |
| `publish_plan.rs` | Shared local/store publish plan: carry forward `CURRENT`, skip applied parts, replace/drop, `MANIFEST.lineage` |
| `shard.rs`        | `TetShardWriter` / `PartMeta` — immutable staging parts for concurrent ingest    |
| `mapped_files.rs` | Maps a live mmap slice back to the file handle that opened it, so streaming reads survive a later path replace |
| `zone.rs`         | Per-chunk min/max/null zone maps; `ZONE.json` at seal, embedded as footer spills on a sealed `.tet` |
| `secondary_index.rs` | Optional `value_postings` / `sorted_axis_range` / `coord_label_postings` at seal |
| `embed_index.rs`  | `tet index`: (re)build or clear embedded ZONE/INDEX (`history_version = 2`) |
| `package_semantics.rs` | Optional declare-only `SEMANTICS.json` beside a sealed generation |
| `semantics/`      | Declared attrs, one-file apply / scaffold / wizard, profile palette, and advisory lint |

## Codecs and dtypes

- **LE wire + span helpers:** [`argus-chunk`](https://docs.rs/argus-chunk) (`LeReader` / `LeWriter`, align8, byte-span checks); payload encode/decode via `argus::encode` / `argus::decode`
- **Payload codecs:** `raw` (0), `zstd` (1) — `ChunkPayloadCodecV1::encode_tile_payload` / `decode_tile_payload`
- **Element dtypes:** wire tags 1–10 (`f32` … `u64`) — `DATASET_DTYPE_TAG_V1`, `ElementDtype` in `utils`

## Write paths (choose one)

```text
In-memory arrays      → write.rs / session::commit
Streaming tiles       → stream_write.rs / session::commit_with_fill
Append to sealed file → append.rs
Package multi-writer  → package::TetPackage + shard::TetShardWriter (staging only)
```

## Read path

```text
mmap → layout::read_superblock_v1 → dataset blob → index::parse_chunk_index → optional THST
```

**Package / store:** `parse_tet_uri` → `pin_packed_tet` / `TetPackage::pin_current` → range `read_at` (catalog including spilled metadata, then touched chunks) → assemble or mmap `packed.tet`. The pin is fixed for the query. **0.3.1** adds `S3Store` (`tetration-s3`) and `stage_part` / `publish_staged_parts` (one CAS publish; `publish_staged_parts_with_dataset_options` adds replace/drop and `dry_run_publish_staged_parts` only checks). **0.3.2** adds cross-host `publishing/<G>` claims (`PublishOptions`, heartbeat, force stale takeover). **0.3.3** adds optional `CachingStore` / `BlockCache` (`(generation, offset)`) and single-file `tet convert` from `s3://` (`convert_s3_object_to_tet`). **Shipped in 0.3.4:** `open_s3_package` pins `s3://bucket/prefix` (optional `?generation=N`) and `tet query -t` runs the same range planner. **Shipped in 0.3.5:** `tet convert` reads a Zarr v2 or v3 prefix on `s3://` one chunk at a time (`convert_s3_object_to_tet`). **Shipped in 0.3.6:** local package cleanup — `pack_generation_with` / `tet pack --remove-package`, `gc` / `tet gc`, and `abort_publish` / `tet publish --abort`. **Shipped in 0.3.7:** publish conflict UX — structured overlap rejects, `dry_run_publish_parts` / `tet publish --dry-run`, identical-byte overlap, opt-in `--replace`, disjoint shard claims. **Shipped in 0.3.8:** library hygiene — shared `f16`/`f64` materialize, structured `CatalogError` variants for matchable package failures, deprecated `tetration::query` CLI formatters. **Shipped in 0.4.0:** those re-exports are removed (`query::cli` remains for `tet`); compact/publish writes `ZONE.json` zone maps and `ReadPlan.logical_element_count` replaces `logical_f32_element_count`. **Shipped in 0.4.1:** query `filter` + zone-map chunk skip (`zone_filter_skipped_chunks`). **Shipped in 0.4.3:** `prune_store` / `tet gc s3://bucket/prefix` drops leftover staging and sealed generations older than `CURRENT` / `CURRENT-1` (dry-run unless apply; does not write `CURRENT`). **Shipped in 0.4.4:** `filter` also drops non-matching cells inside kept chunks; materialize and transform stay dense. **Shipped in 0.4.5:** compact/publish may write `INDEX.json` value postings; exact `eq` skips are `index_filter_skipped_chunks` (missing index falls back). **Shipped in 0.5.0:** `query::distributed` shards a pinned-generation `ReadPlan` and merges tier-A/B fold partials (library protocol; no RPC). **Shipped in 0.5.1:** declared science/media attrs + `tet semantics` scaffold/set (`docs/semantics.md`); attrs do not change query answers by themselves. **Shipped in 0.5.2:** normative SPEC + conformance pack (`SPEC/`, `conformance/`). **Shipped in 0.5.3:** larger conformance accept / reject surface. **Shipped in 0.5.4:** crate hygiene + query-wire fuzz (answers unchanged). **Shipped in 0.6.0:** closed `window` query wire + conformance milestone 0.6.0 (THI-595). **Shipped in 0.6.1:** `window.mode` `bins`/`rolling` + multi-dataset `align` + pack milestone 0.6.1 (THI-594). **Shipped in 0.6.2:** label-value `group_by` + pack milestone 0.6.2 (THI-596). **Shipped in 0.6.3:** window `pad` / `step` / `align` / `min_count` + multi-dtype + pack milestone 0.6.3 (THI-606). **Shipped in 0.6.4:** hygiene + benches + ephemeral switch spills (THI-607 / THI-608); pack milestone unchanged. **Shipped in 0.6.5:** `sorted_axis_range` INDEX pushdown + fold dense-slab speedups (THI-613); pack milestone unchanged. **Shipped in 0.6.6:** `coord_label_postings` + `label_filter` (THI-614). **Shipped in 0.7.0:** convert and writer commit embed ZONE/INDEX in the sealed `.tet` (`history_version = 2`); pack milestone **0.7.0**. **Shipped in 0.8.0–0.8.2:** one-file semantics apply, wizard, and `tet run`. **Shipped in 0.9.0:** publish carries `CURRENT` datasets and metadata forward; overwrite takes `--replace`; `--drop` leaves a dataset out; session writes count fill values as nulls in zone maps. See [`docs/query_engine.md`](../../docs/query_engine.md#store-backed-reads-030--phase-12-foundation) and [`CHANGELOG.md`](../../CHANGELOG.md).

Chunk payload bytes are **not** decoded here during summary read; decoding happens in [`query/decode`](../query/decode/README.md) during query execution.
