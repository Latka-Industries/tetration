# `bin/` — `tet` CLI

The default binary (`cargo run`, `default-run = "tet"`). Entry: [`tet.rs`](tet.rs). Subcommand bodies live under [`tet/`](tet/) as `#[path = …]` modules (Cargo only compiles `tet.rs` as the bin target). `tet index` is implemented in `tet.rs`.

Full flag reference: [`docs/cli.md`](../../docs/cli.md).

## Commands

| Module           | Command                  | Library API                       |
| ---------------- | ------------------------ | --------------------------------- |
| `tet/info.rs`    | `tet info`               | `catalog`, `query::cli::info`     |
| `tet/verify.rs`  | `tet verify`             | `verify`, `repair`                |
| `tet/repair.rs`  | `tet repair`             | `repair`                          |
| `tet/query.rs`   | `tet query` (`q`)        | `query::execute_*`, `cli::output` |
| `tet/qhist.rs`   | `tet qhist` (`hist`)     | `query::cli::history`             |
| `tet/semantics.rs` | `tet semantics`        | `catalog::semantics`              |
| `tet/convert.rs` | `tet convert`            | `convert::convert_to_tet_*`       |
| `tet/export.rs`  | `tet export`             | `export::export_tet_*`            |
| `tet.rs` (`run_index`) | `tet index`        | `catalog::embed_indexes_in_tet`, `clear_embedded_indexes` |
| `tet/package_ops.rs` | `tet ingest` / `publish` / `compact` / `pack` / `gc` | `catalog::publish_parts_with_options`, `TetPackage` |
| `tet/run.rs`     | `tet run`                | `job::run_job_path_observed`      |
| `tet/worker.rs`  | `tet worker`             | `query::distributed::execute_worker_job_v1` |
| `tet/args.rs`    | clap `Cli` / `Commands`  | —                                 |
| `tet/util.rs`    | stdin query read, errors | `parse_query_text`                |

Publish keeps datasets already in `CURRENT`. Overwriting one takes `--replace`; `--drop` leaves a dataset out of the next generation. `tet compact` is an alias for publish.

## `tet query` flags (high level)

- `-t` / `--tet` — attach catalog (local `.tet`, `.tet.d`, or `s3://` package)
- `-x` / `--execute` — run operation
- `--format` — `full`, `json`, `stats`, `plan`, `quiet`, `table`, `table-verbose`
- `--preview N`, `--device DEVICE`, `--spill-allow DIR`
- `--serve` — keep the file open and run one query per stdin line; each reply includes in-process `elapsed_s` (`--format stats`, `json`, or `full`)

## Adding a subcommand

1. Add variant to `args.rs` `Commands`
2. Create `tet/<name>.rs` with `run_<name>`
3. `#[path = "tet/<name>.rs"] mod <name>;` in `tet.rs`
4. Wire in `run()` match arm

Keep heavy logic in the library modules (`query`, `catalog`, …); CLI should parse args and call library functions.
