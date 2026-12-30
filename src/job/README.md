# `job` — job-file sequencer

Library behind `tet run`. Parses a TOML or JSON job (`schema_version = 1`) and runs stock `tet` steps in order, fail-fast. It calls the same public APIs the CLI uses and never spawns `tet`.

Full guide: [`docs/job.md`](../../docs/job.md).

## Files

| File        | Role                                                         |
| ----------- | ------------------------------------------------------------ |
| `mod.rs`    | Public types, `run_job_path` / `run_job_path_observed`       |
| `schema.rs` | Job document, closed `op` set, static validate               |
| `exec.rs`   | Step dispatch, path resolution against `--root`, `StepReport` |

## Contract

- Closed v1 ops: `info`, `verify`, `repair`, `query`, `convert`, `export`, `index`, `semantics.*`, `ingest`, `publish`, `compact`, `pack`, `gc`
- Not a scheduler or DAG: no conditionals, loops, retries, or continue-on-error
- Relative paths resolve against `RunJobOptions::root` (default: the job file's directory)
- Query history stays off unless `record_query_history` is set
- Job documents are untrusted data; the host owns `.tet` and package paths

## Related

- CLI: [`bin/tet/run.rs`](../bin/tet/run.rs)
- Trust: [`docs/job.md`](../../docs/job.md#trust-boundaries-jobs)
- Fuzz: `parse_job` in [`fuzz/README.md`](../../fuzz/README.md)
