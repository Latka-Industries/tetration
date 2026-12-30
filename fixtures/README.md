# Fixtures

Python generators and checked-in tensors for **convert**, **query**, and **memory-stress** work. See [`README.md`](../README.md) and [`docs/query_engine.md`](../docs/query_engine.md).

## By phase

| Phase   | Role of fixtures                                                                                                                                                                                                               |
| ------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **1–3** | Tests build temp `.tet` in `src/tests/fixture.rs`; no tracked import fixtures yet.                                                                                                                                             |
| **4**   | Query tests use programmatic `.tet` files; optional manual runs against converted outputs.                                                                                                                                     |
| **5**   | **This directory** — HDF5 / NetCDF / Zarr small roundtrips; large ~20 GiB **suite** split across three formats (local only).                                                                                                   |
| **6**   | Bench harness (`benchmark/`, `spec.json`); [`queries/`](queries/) JSON/TOML golden profiles; [`bench_results/latest.md`](bench_results/latest.md) for local perf reports.                                                      |
| **7**   | History footer + dataset metadata (`dim_names`, `coords`, `attrs`) on import via `convert` / session writer; see [`cf_3d`](../fixtures/cf_3d/) and [`docs/layout_v1.md`](../docs/layout_v1.md#axis-metadata-phase-7-baseline). |
| **10**  | [**tet-py**](https://github.com/Latka-Industries/tet-py) vendors `.tet` fixtures in its own repo; optional convert extras there use Python libs (`h5py`, etc.), not Rust HDF5/NetCDF in wheels. `small/` here remains the source for manual convert roundtrips. |

## Layout

### Small (tracked)

| Path                         | Contents                                                                                                                                                               |
| ---------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `small/h5/`, `small/netcdf/` | **`tensor_{3,4,5}d`** — baseline root vars **f32, f64, i32, i64**                                                                                                      |
| `small/h5/`, `small/netcdf/` | **`groups_3d`** — nested **`primary/{dtype}`** + **`aux`**, **`meta`** groups                                                                                          |
| `small/h5/`, `small/netcdf/` | **`cf_3d`** — coords (**time/lat/lon**), **`temperature`** with **scale_factor / add_offset / \_FillValue**, plus root **f32…i64**                                     |
| `small/zarr/`                | **`tensor_{3,4,5}d`** directory stores; **`groups_3d`** with **`primary/`** subgroup                                                                                   |
| `small/tet/`                 | Tracked **`.tet`** for **`tet verify`**, **`tet verify --deep`**, **`tet repair`**, and **query** on **u8/u32/f16** — see [`small/tet/README.md`](small/tet/README.md) |
| `queries/`                   | Paired **JSON + TOML** query profiles for CLI smoke and `src/tests` — see [`queries/README.md`](queries/README.md)                                                     |

| File        | Shape              | Notes                                  |
| ----------- | ------------------ | -------------------------------------- |
| `tensor_3d` | 32³                | 128 KiB per f32/i32 var                |
| `tensor_4d` | 16⁴                | 256 KiB per f32/i32 var                |
| `tensor_5d` | 8⁵                 | 128 KiB per f32/i32 var                |
| `groups_3d` | 32³                | datasets under **`primary/`**          |
| `cf_3d`     | 32³ (time×lat×lon) | CF **`temperature`** + root dtype vars |

Float arrays use a mild `linspace` + noise pattern; integer arrays use a deterministic ramp with small jitter.

### Large (gitignored)

| Path                           | Size (logical f32)           |
| ------------------------------ | ---------------------------- |
| `large/h5/tensor_large.h5`     | ≈ **20 GiB ÷ 3** (~6.67 GiB) |
| `large/netcdf/tensor_large.nc` | ≈ **20 GiB ÷ 3**             |
| `large/zarr/tensor_large/`     | ≈ **20 GiB ÷ 3**             |

**Suite total ≈ 20 GiB** across HDF5 + NetCDF + Zarr. Slab writes use **~64 MiB** chunks so peak RAM stays modest during generation.

### Bench-small (gitignored)

Fast multi-chunk stress for `bench-large --tier small` (**not** the tracked `fixtures/small/` smoke shapes). **512 MiB** logical f32 per format (8 × 64 MiB slabs):

| Path                              | Size        |
| --------------------------------- | ----------- |
| `bench_small/h5/tensor_small.h5`  | **512 MiB** |
| `bench_small/netcdf/tensor_small.nc` | **512 MiB** |
| `bench_small/zarr/tensor_small/`  | **512 MiB** |

```bash
mise run fixtures:bench-small
mise run fixtures:clean-bench-small
```

### Extra-large (gitignored)

One **20 GiB logical f32** file per format (original single-file stress layout):

| Path                                | Size       |
| ----------------------------------- | ---------- |
| `extra_large/h5/tensor_20gb.h5`     | **20 GiB** |
| `extra_large/netcdf/tensor_20gb.nc` | **20 GiB** |
| `extra_large/zarr/tensor_20gb/`     | **20 GiB** |

Generate only what you need (~20 GiB disk each):

```bash
mise run fixtures:extra-large-h5
mise run fixtures:extra-large-netcdf
mise run fixtures:extra-large-zarr
mise run fixtures:clean-extra-large
```

## Tests

| Consumer                          | What it checks                                                                                                                                       |
| --------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| `src/tests/convert.rs`            | `tet convert` on **`tensor_*`**, **`groups_3d`**, **`cf_3d`**, and **Zarr** stores; byte equality vs source; parallel `--jobs 4` smoke; format sniff |
| `src/tests/small_tet_fixtures.rs` | Committed **`small/tet/*.tet`** — `tet verify` / `--deep` / `tet repair` / query sum\|var; see [`small/tet/README.md`](small/tet/README.md)          |
| `src/tests/query_fixtures.rs`     | **`fixtures/queries/`** JSON/TOML pairs parse to equivalent documents                                                                                |
| Manual / bench                    | `fixtures/large/*`, `fixtures/extra_large/*` — see [Benchmarks](#benchmarks); **`queries/`** + **`small/tet/`** for CLI/query smoke                  |

Regenerate tracked small files after changing the `generate/` package, then re-run `cargo test --lib tests::convert`.

## Benchmarks

Sequential per **tier**, then wipe the whole **format** tree before the next format.

1. Generate source
2. Source mean (native, chunked)
3. Convert → `.tet`
4. **Delete source** (only `.tet` needed from here)
5. `.tet` mean
6. **Delete `.tet`**
7. After all selected tiers: **delete `bench_small/{format}/`, `large/{format}/`, and `extra_large/{format}/`**

**Primary comparison:** full-tensor ops on the native file vs **`.tet`** query — see `fixtures/benchmark/constants.py` (`OP_REGISTRY`). Slice the matrix with **`--tier small|large|extra|all`** and **`--ops`** groups (`default`, `scalar`, `qc`, `transforms`, `windows` / `query06`, `align_group`, `all`) or named ops. **Default** ops: scalar + QC. **Windows** (`window_bins_sum`, `window_rolling_sum`) compare NumPy slab folds vs `.tet` (same axis/size/mode). **Align / group_by** (`align_check`, `group_by_sum`, `group_by_labels_sum`) use a dual-dataset 2-D HDF5 fixture (h5 only; other formats skip). Group_by reports **ST + parallel** (two page-cache warms, like `bench:index`) and uses a **chunk-aligned** fold when kept axes have tile extent 1 (per-chunk scalar slab sum).  
**Secondary:** **convert** time (one-time import).

**Source comparison:** the source side reads the same data with h5py, netCDF4, or zarr-python and reduces it with NumPy, one 64 MiB slab at a time, computing only the requested op (`count` comes from metadata on both the source and an unfiltered `.tet` query). Scalar and QC ops run four ways: source and `.tet`, each single-threaded and parallel. Parallel source splits the array across a warm process pool with the same worker count as `.tet` (`RAYON_NUM_THREADS` caps both). `.tet` time is measured inside `tet query --serve`, which keeps the file open, and every mode follows a warm-up pass. In `report.json`, `source_s` is single-threaded and `tet_s` repeats `tet_s_par`. Pass `--no-four-way` for one run per side with `.tet`'s default execution.

**NaN and inf:** `--nan-frac [FRAC]` and `--inf-frac [FRAC]` overwrite that fraction of the generated values (1% when no value is given) at random positions chosen by `--inject-seed`. Infinities get random signs. Injection happens after the workload check, applies to scalar and QC ops only, and the report records the exact counts. In these runs source `min` and `max` skip NaN to match `.tet`. Because `.tet` writes both NaN and ±inf as JSON `null`, any non-finite source value matches a null `.tet` result. `any_inf` stops at the first infinity, so its timing depends on where that lands.

```sh
uv run --directory fixtures bench-large h5 --tier small --nan-frac 0.01 --inf-frac 0.001
```

`.tet` query timing uses **`execution.device: auto`** by default (`tet query --device auto`); override with `--tet-device cpu` or `TET_BENCH_DEVICE`. Reports include a **device** column (`device_used` and fallback reason when CPU wins).

**Interpreting the device column (Phase 10):**

| Tier      | ~size    | Typical result                                                                                                                                                        |
| --------- | -------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **small** | 512 MiB  | In-core CPU/GPU smoke; catches dumb regressions without a multi-hour run.                                                                                             |
| **large** | 6.7 GiB  | `metal` or `cuda` when built with GPU features and host-RAM gate allows — GPU does sum/mean/min/max; var/std run on the CPU.                     |
| **extra** | 20 GiB   | Usually **CPU** or **streaming GPU** (dense path blocked by host-RAM gate) — ~2 s/op with CPU streaming; GPU may route via per-chunk streaming when features enabled. |

For CPU-only timing comparisons, use **`mise run bench:cpu`**. GPU backends are optional crate features; default `cargo build` does not link Metal/CUDA.

```bash
mise run bench              # alias for bench:auto (all formats)
mise run bench:auto         # execution.device auto (Metal on macOS with tetration-metal, else CUDA/CPU)
mise run bench:cpu          # default ops (scalar+QC) on small+large+extra, all formats, CPU
mise run bench:scalar       # mean/sum/min/max/count/std/var only (CPU)
mise run bench:transforms   # zscore…softmax vs fair NumPy peers — large, all formats, CPU
mise run bench:windows      # h5 large only: window bins/rolling vs NumPy (CPU)
mise run bench:windows:small  # h5 ~512 MiB windows smoke
mise run bench:windows:extra  # h5 20 GiB windows (OOC path)
mise run bench:align-group  # h5 large: align + index/label group_by vs NumPy (CPU)
mise run bench:align-group:small  # h5 ~256 MiB align/group_by smoke
mise run bench:align-group:extra  # h5 20 GiB align/group_by
mise run bench:index        # THI-613: small (≈16 MiB select) + large (≈0.4 GiB) vs HDF5+NumPy
mise run bench:index:small  # microbench only (~16 MiB select)
mise run bench:index:extra  # 20 GiB (select ≈1.25 GiB; long generate)
mise run bench:full         # ALL ops × small+large+extra × all formats — CPU; expect ≥1 hour
mise run bench:metal        # macOS: --features tetration-metal, device metal (large tier only useful)
mise run bench:gpu          # Linux+NVIDIA: --features tetration-gpu, device cuda
mise run bench:h5           # one format only (auto device)
uv run --directory fixtures bench-large --run-id my-run   # archived under bench_results/runs/
uv run --directory fixtures bench-large --skip-mean   # convert timing only
uv run --directory fixtures bench-large --ops transforms   # + transform_zscore, …, transform_softmax
uv run --directory fixtures bench-large h5 --tier small --ops windows --tet-device cpu
uv run --directory fixtures bench-large h5 --tier large --ops windows --tet-device cpu
uv run --directory fixtures bench-large h5 --tier large --ops align_group --tet-device cpu
uv run --directory fixtures bench-large --tier large --ops mean,sum
uv run --directory fixtures bench-large --tier all --ops all
uv run --directory fixtures bench-large --ops all h5     # every registered op, HDF5 only
# or: uv run --directory fixtures tet-fixtures bench --skip-ops
# same device flags via uv: bench-large --tet-device cpu
```

Results (gitignored):

- `fixtures/bench_results/latest.md` — convenience copy of the last run
- `fixtures/bench_results/runs/<git>_<timestamp>/report.md` — archived markdown
- `fixtures/bench_results/runs/<git>_<timestamp>/report.json` — same run, machine-readable
- `fixtures/bench_results/runs/<git>_<timestamp>/chart.json` — convert plus single-threaded and parallel `.tet` and source timings in `github-action-benchmark` format

## CI / local smoke (THI-895)

Manual GitHub Actions job [`.github/workflows/bench-smoke.yml`](../.github/workflows/bench-smoke.yml)
(`workflow_dispatch` only — no schedule, not part of the PR Test Suite):

- Ubuntu + Rust 1.95 + Python 3.13
- Workflow calls [`.github/scripts/bench-smoke.sh`](../.github/scripts/bench-smoke.sh)
- That script runs `uv run --directory fixtures bench-large --tier small --ops default --tet-device cpu`
- Uploads `latest.md`, `runs/bench-smoke/report.md`, `runs/bench-smoke/report.json`, `runs/bench-smoke/chart.json`, and `bench-smoke.log`
- Fails if generate, convert, query, or the spec value check fails
- Does **not** fail on noisy timing; large (~6.7 GiB) and extra (~20 GiB) benches stay local (`mise bench:*`)

```bash
# local equivalent
cargo build --release
uv sync --directory fixtures
.github/scripts/bench-smoke.sh
```

Workload contract (committed, no blobs): `fixtures/benchmark/spec.json` — seeds, element counts, expected mean. Each case is verified after generate.

Report header lists CPU, RAM, query/convert workers (`--jobs 0` = auto), and GPU. Convert `--jobs 0` resolves to host parallelism (capped at 64), same as `tet convert`.

Peak disk per **extra_large** row ≈ **one** 20 GiB file (source or `.tet`, not both).

### Timing history chart (THI-896)

Charts: <https://latka-industries.github.io/tetration/dev/bench/>

- Each successful run on `main` records convert time and, for every format and default op, single-threaded and parallel `.tet` and source timings
- The page shows the latest run as bars and the history as lines: convert time per format, median `.tet` ST and parallel time per op, and speedup over the source format
- Edit the page in [`.github/bench-chart/index.html`](../.github/bench-chart/index.html). A push to `main` that touches that file runs [Publish bench chart](../.github/workflows/publish-bench-chart.yml) and copies the page to `gh-pages` without rerunning Bench smoke. Bench smoke still copies the page when it publishes timings
- History lives in `dev/bench/data.js` on the `gh-pages` branch, which is excluded from the signed-commits ruleset
- The first `main` publish of the four-way series drops any older process-start history, because those points are not comparable
- Runs from other branches and local runs are not recorded; the chart only grows when someone dispatches the workflow
- Shared runners are noisy, so treat single spikes with caution. Hover a history point to see the runner CPU

## Regenerate

From the repo root (via [mise](https://mise.jdx.dev/)):

```bash
mise run fixtures:small        # baseline + groups + cf + zarr (tracked)
mise run fixtures:large        # h5 + nc + zarr ≈ 20 GiB total; needs ~20 GiB disk
mise run fixtures:large-h5     # ~6.67 GiB HDF5 only
mise run fixtures:large-netcdf
mise run fixtures:large-zarr
mise run fixtures:extra-large-h5       # one 20 GiB HDF5 (~20 GiB disk)
mise run fixtures:extra-large-netcdf   # one 20 GiB NetCDF
mise run fixtures:extra-large-zarr     # one 20 GiB Zarr store
mise run fixtures:all
mise run fixtures:clean-large
mise run fixtures:clean-extra-large
```

Or from this directory with uv directly:

```bash
uv sync
uv run tet-fixtures generate small
uv run tet-fixtures generate large
uv run tet-fixtures generate extra-large-h5
uv run tet-fixtures generate extra-large-netcdf
uv run tet-fixtures generate extra-large-zarr
uv run tet-fixtures generate all
uv run tet-fixtures generate large -q

# legacy entry points still work:
uv run generate-fixtures small
uv run bench-large h5
```

NumPy `.npy` / `.npz` and CSV / TSV convert are covered by in-memory fixtures in `src/tests/convert.rs` (the large speed bench is `.npy` only, and is not generated here). Other dense formats (GRIB, GeoTIFF, …) get fixtures only if/when convert support is added.
