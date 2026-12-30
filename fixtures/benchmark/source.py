"""Native source peers for benchmark comparisons.

Scalar/QC ops stream 64 MiB slabs and compute only the requested op. Window ops fold
NumPy slabs to match tetration bins/rolling wire. Transform ops run a two-pass+write peer
(pass-1 stats, then apply + spill f32 LE) so source times include the same I/O class
as `.tet` `write: switch`.
"""

from __future__ import annotations

import math
import multiprocessing
import os
import tempfile
import warnings
from collections.abc import Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager

import numpy as np
from generate.constants import CHUNK_ELEMS

from benchmark.case import BenchCase
from benchmark.constants import OpName, op_meta
from benchmark.log import time_warm_logged
from benchmark.system import _effective_worker_count
from generate.util import iter_slabs

_SLAB_MIB = CHUNK_ELEMS * 4 // (1024 * 1024)
# Worker ranges start on this boundary so the small tier can still use every core.
_SPLIT_ELEMS = 1024 * 1024

Partial = tuple[float, ...]


def _range_slabs(length: int, span: tuple[int, int] | None, slab: int = CHUNK_ELEMS):
    lo, hi = span if span is not None else (0, length)
    for start, end in iter_slabs(hi - lo, slab):
        yield lo + start, lo + end


def _iter_source_slabs(
    case: BenchCase, span: tuple[int, int] | None = None
) -> tuple[Iterator[np.ndarray], str]:
    """Stream the native `data` array (or one range of it) in its stored dtype."""

    def run_h5():
        import h5py

        with h5py.File(case.src, "r") as f:
            d = f["data"]
            length = int(d.shape[0])
            for start, end in _range_slabs(length, span):
                yield d[start:end]

    def run_netcdf():
        import netCDF4 as nc

        with nc.Dataset(case.src, "r") as ds:
            var = ds.variables["data"]
            var.set_auto_mask(False)
            length = int(var.shape[0])
            for start, end in _range_slabs(length, span):
                yield np.asarray(var[start:end])

    def run_zarr():
        import zarr

        root = zarr.open_group(str(case.src), mode="r")
        arr = root["data"]
        length = int(arr.shape[0])
        chunk_elems = int(arr.chunks[0])
        for start, end in _range_slabs(length, span, chunk_elems):
            yield np.asarray(arr[start:end])

    match case.format:
        case "h5":
            return run_h5(), f"source ({_SLAB_MIB} MiB slabs, h5py)"
        case "netcdf":
            return run_netcdf(), f"source ({_SLAB_MIB} MiB slabs, netCDF4)"
        case "zarr":
            return run_zarr(), f"source ({_SLAB_MIB} MiB zarr chunks, raw)"


def _drop_nan(slabs: Iterable[np.ndarray]) -> Iterator[np.ndarray]:
    for slab in slabs:
        mask = np.isnan(slab)
        yield slab[~mask] if mask.any() else slab


def _extreme(case: BenchCase, slab: np.ndarray, op: str) -> float:
    """Slab min or max. Injected runs skip NaN, as `.tet` does."""
    if case.injected:
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return float(np.nanmin(slab) if op == "min" else np.nanmax(slab))
    return float(slab.min() if op == "min" else slab.max())


def _merge_extreme(values: Iterable[float], op: str) -> float:
    pick = min if op == "min" else max
    return pick((v for v in values if not math.isnan(v)), default=math.nan)


def _count_sum(slabs: Iterable[np.ndarray]) -> tuple[int, float]:
    count, total = 0, 0.0
    for slab in slabs:
        count += int(slab.size)
        total += float(slab.sum(dtype=np.float64))
    return count, total


def _mean_var(slabs: Iterable[np.ndarray]) -> tuple[float, float]:
    """Population mean and variance, merged across slabs (Chan)."""
    count, mean, m2 = 0, 0.0, 0.0
    for slab in slabs:
        n = int(slab.size)
        if n == 0:
            continue
        slab_mean = float(slab.mean(dtype=np.float64))
        slab_m2 = float(slab.var(dtype=np.float64)) * n
        total = count + n
        delta = slab_mean - mean
        m2 += slab_m2 + delta * delta * count * n / total
        mean += delta * n / total
        count = total
    if count == 0:
        raise ValueError("empty selection")
    return mean, m2 / count


def _min_max(slabs: Iterable[np.ndarray]) -> tuple[float, float]:
    lo, hi = math.inf, -math.inf
    for slab in slabs:
        lo = min(lo, float(slab.min()))
        hi = max(hi, float(slab.max()))
    return lo, hi


def _reduce_scalar(case: BenchCase, op: OpName) -> float:
    """Compute one scalar/QC op, doing only the work that op needs."""
    if op == "count":
        return float(_source_length(case))

    slabs, _ = _iter_source_slabs(case)
    if op in ("nan_mean", "nan_std"):
        slabs = _drop_nan(slabs)

    match op:
        case "sum" | "mean" | "nan_mean":
            count, total = _count_sum(slabs)
            if count == 0:
                raise ValueError("empty selection")
            return total if op == "sum" else total / count
        case "min":
            return _merge_extreme((_extreme(case, s, "min") for s in slabs), "min")
        case "max":
            return _merge_extreme((_extreme(case, s, "max") for s in slabs), "max")
        case "var":
            return _mean_var(slabs)[1]
        case "std" | "nan_std":
            return math.sqrt(_mean_var(slabs)[1])
        case "any_inf":
            return 1.0 if any(np.isinf(slab).any() for slab in slabs) else 0.0
        case "inf_count":
            return float(sum(int(np.count_nonzero(np.isinf(slab))) for slab in slabs))
        case "nan_count":
            return float(sum(int(np.count_nonzero(np.isnan(slab))) for slab in slabs))
    raise ValueError(op)


def _scalar_partial(args: tuple[BenchCase, OpName, tuple[int, int]]) -> Partial:
    """Reduce one range inside a worker process."""
    case, op, span = args
    if case.injected:
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return _partial(case, op, span)
    return _partial(case, op, span)


def _partial(case: BenchCase, op: OpName, span: tuple[int, int]) -> Partial:
    slabs, _ = _iter_source_slabs(case, span)
    if op in ("nan_mean", "nan_std"):
        slabs = _drop_nan(slabs)
    match op:
        case "sum" | "mean" | "nan_mean":
            return _count_sum(slabs)
        case "min":
            return (_merge_extreme((_extreme(case, s, "min") for s in slabs), "min"),)
        case "max":
            return (_merge_extreme((_extreme(case, s, "max") for s in slabs), "max"),)
        case "var" | "std" | "nan_std":
            count = 0

            def counted() -> Iterator[np.ndarray]:
                nonlocal count
                for slab in slabs:
                    count += int(slab.size)
                    yield slab

            try:
                mean, var = _mean_var(counted())
            except ValueError:
                if count:
                    raise
                return (0, 0.0, 0.0)
            return (count, mean, var)
        case "any_inf":
            return (1.0 if any(np.isinf(slab).any() for slab in slabs) else 0.0,)
        case "inf_count":
            return (float(sum(int(np.count_nonzero(np.isinf(slab))) for slab in slabs)),)
        case "nan_count":
            return (float(sum(int(np.count_nonzero(np.isnan(slab))) for slab in slabs)),)
    raise ValueError(op)


def _merge_partials(op: OpName, parts: list[Partial]) -> float:
    match op:
        case "min" | "max":
            return _merge_extreme((p[0] for p in parts), op)
        case "any_inf":
            return max(p[0] for p in parts)
        case "inf_count" | "nan_count":
            return sum(p[0] for p in parts)
    count = sum(p[0] for p in parts)
    if count == 0:
        raise ValueError("empty selection")
    if op == "sum":
        return sum(p[1] for p in parts)
    if op in ("mean", "nan_mean"):
        return sum(p[1] for p in parts) / count
    mean = sum(n * m for n, m, _ in parts) / count
    var = sum(n * (v + (m - mean) ** 2) for n, m, v in parts) / count
    return var if op == "var" else math.sqrt(var)


def _import_readers() -> None:
    import h5py  # noqa: F401
    import netCDF4  # noqa: F401
    import zarr  # noqa: F401


class ParallelSource:
    """Process pool that splits a scalar/QC op across ranges of the source array.

    Processes are used because HDF5 serializes reads from threads. The pool stays
    warm across ops, so worker start-up is not timed.
    """

    def __init__(self, case: BenchCase, pool: ProcessPoolExecutor, workers: int) -> None:
        self.case = case
        self.pool = pool
        self.workers = workers

    def _compute(self, op: OpName) -> float:
        length = _source_length(self.case)
        if op == "count":
            return float(length)
        blocks = math.ceil(length / _SPLIT_ELEMS)
        n = min(self.workers, blocks)
        edges = [min(length, blocks * i // n * _SPLIT_ELEMS) for i in range(n + 1)]
        tasks = [(self.case, op, (edges[i], edges[i + 1])) for i in range(n)]
        return _merge_partials(op, list(self.pool.map(_scalar_partial, tasks)))

    def reduce(self, op: OpName) -> tuple[float, float]:
        return time_warm_logged(
            f"source {op} parallel ({self.workers} processes)", lambda: self._compute(op)
        )


@contextmanager
def parallel_source(case: BenchCase, enabled: bool = True) -> Iterator[ParallelSource | None]:
    if not enabled:
        yield None
        return
    workers = _effective_worker_count()
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=ctx, initializer=_import_readers) as pool:
        yield ParallelSource(case, pool, workers)


def reduce_source_op(case: BenchCase, op: OpName) -> tuple[float, float]:
    """Warm+timed source peer for `op`. Returns `(seconds, comparable_value)`."""
    meta = op_meta(op)
    if not meta.bench_source:
        raise ValueError(meta.note or "source not supported")

    if meta.value_mode == "aligned":
        return time_warm_logged(f"source {op} (h5 metadata)", lambda: _align_check_source(case))

    if meta.query_fields and "group_by" in meta.query_fields:
        by_labels = isinstance(meta.query_fields["group_by"], dict)

        def compute_group_by() -> float:
            return _group_by_sum_total(case, by_labels=by_labels)

        return time_warm_logged(f"source {op} (h5py+numpy group_by)", compute_group_by)

    _, slab_label = _iter_source_slabs(case)

    if meta.query_fields and "window" in meta.query_fields:
        window = meta.query_fields["window"]

        def compute_window() -> float:
            return _window_sum_total(
                case,
                size=int(window["size"]),
                mode=str(window["mode"]),
                step=int(window["step"]) if window.get("step") is not None else None,
            )

        return time_warm_logged(f"source {op} ({slab_label})", compute_window)

    if meta.is_transform:
        method = meta.transform_method
        assert method is not None

        def compute() -> float:
            # Full two-pass peer matching tet `write: switch` spill: pass-1 stats,
            # then stream-apply and write f32 LE to a temp file (same I/O class).
            return _transform_two_pass(case, method)

        return time_warm_logged(
            f"source transform/{method} two-pass+write ({slab_label})",
            compute,
        )

    def compute_scalar() -> float:
        if not case.injected:
            return _reduce_scalar(case, op)
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return _reduce_scalar(case, op)

    return time_warm_logged(f"source {op} ({slab_label})", compute_scalar)


def _source_length(case: BenchCase) -> int:
    """Leading-axis extent of the native `data` array (window peer geometry)."""
    match case.format:
        case "h5":
            import h5py

            with h5py.File(case.src, "r") as f:
                return int(f["data"].shape[0])
        case "netcdf":
            import netCDF4 as nc

            with nc.Dataset(case.src, "r") as ds:
                return int(ds.variables["data"].shape[0])
        case "zarr":
            import zarr

            root = zarr.open_group(str(case.src), mode="r")
            return int(root["data"].shape[0])


def _align_check_source(case: BenchCase) -> float:
    """1.0 when `data` and `ref` agree on shape (align peer; metadata only)."""
    if case.format != "h5":
        raise ValueError("align source peer is h5-only")
    import h5py

    with h5py.File(case.src, "r") as f:
        if "data" not in f or "ref" not in f:
            raise ValueError("align fixture missing data/ref datasets")
        left = tuple(int(x) for x in f["data"].shape)
        right = tuple(int(x) for x in f["ref"].shape)
    return 1.0 if left == right else 0.0


def _group_by_sum_total(case: BenchCase, *, by_labels: bool) -> float:
    """Sum of per-group totals along axis 0 (index or collapsed labels)."""
    if case.format != "h5":
        raise ValueError("group_by source peer is h5-only")
    import h5py

    with h5py.File(case.src, "r") as f:
        data = f["data"]
        time_len, width = (int(data.shape[0]), int(data.shape[1]))
        if by_labels:
            labels = np.asarray(f["coordinates/time"][:], dtype=np.int64)
            if labels.shape != (time_len,):
                raise ValueError("time coords length mismatch")
            # First-seen order matches tetration label_group index_to_group.
            order: list[int] = []
            first: dict[int, int] = {}
            for lab in labels.tolist():
                if lab not in first:
                    first[lab] = len(order)
                    order.append(lab)
            totals = np.zeros(len(order), dtype=np.float64)
            slab = min(width, 16 * 1024 * 1024)
            for t, lab in enumerate(labels.tolist()):
                gid = first[int(lab)]
                for x0 in range(0, width, slab):
                    x1 = min(x0 + slab, width)
                    totals[gid] += float(np.asarray(data[t, x0:x1], dtype=np.float64).sum())
            return float(totals.sum())

        totals = np.zeros(time_len, dtype=np.float64)
        slab = min(width, 16 * 1024 * 1024)
        for t in range(time_len):
            for x0 in range(0, width, slab):
                x1 = min(x0 + slab, width)
                totals[t] += float(np.asarray(data[t, x0:x1], dtype=np.float64).sum())
        return float(totals.sum())


def _window_sum_total(
    case: BenchCase,
    *,
    size: int,
    mode: str,
    step: int | None,
) -> float:
    """1-D windowed sum total matching tetration bins/rolling wire (pad none, align start)."""
    if size < 1:
        raise ValueError("window size must be >= 1")
    stride = step if step is not None else 1
    if stride < 1:
        raise ValueError("window step must be >= 1")
    if mode == "bins" and step is not None:
        raise ValueError("bins rejects step")

    length = _source_length(case)
    if length == 0:
        raise ValueError("empty selection")
    if size > length:
        raise ValueError(f"window size {size} exceeds extent {length}")

    slabs, _ = _iter_source_slabs(case)

    if mode == "bins":
        window_count = (length + size - 1) // size
        totals = np.zeros(window_count, dtype=np.float64)
        offset = 0
        for slab in slabs:
            flat = np.asarray(slab, dtype=np.float64).ravel()
            n = int(flat.size)
            idx = np.arange(offset, offset + n, dtype=np.int64) // size
            np.add.at(totals, idx, flat)
            offset += n
        return float(totals.sum())

    if mode == "rolling":
        # Fully in-bounds starts (pad none): 0, stride, … while start + size <= length.
        last = length - size
        starts = list(range(0, last + 1, stride))
        if not starts:
            raise ValueError("window produces zero output positions")
        # Fast path: non-overlapping rolling (step == size) — stream like bins, drop short tail.
        if stride == size:
            window_count = length // size
            totals = np.zeros(window_count, dtype=np.float64)
            offset = 0
            for slab in slabs:
                flat = np.asarray(slab, dtype=np.float64).ravel()
                n = int(flat.size)
                idx = np.arange(offset, offset + n, dtype=np.int64) // size
                mask = idx < window_count
                if mask.any():
                    np.add.at(totals, idx[mask], flat[mask])
                offset += n
            return float(totals.sum())

        # Overlapping rolling: one streaming cumsum via slab prefix (O(n) RAM for prefix only).
        totals = np.zeros(len(starts), dtype=np.float64)
        # Build full cumsum in one pass into a compact buffer — unavoidable for arbitrary step.
        c = np.empty(length + 1, dtype=np.float64)
        c[0] = 0.0
        offset = 0
        for slab in slabs:
            flat = np.asarray(slab, dtype=np.float64).ravel()
            n = int(flat.size)
            np.cumsum(flat, out=c[offset + 1 : offset + 1 + n])
            if offset > 0:
                c[offset + 1 : offset + 1 + n] += c[offset]
            offset += n
        for wi, start in enumerate(starts):
            totals[wi] = c[start + size] - c[start]
        return float(totals.sum())

    raise ValueError(f"unknown window mode {mode!r}")


def _l1_norm(case: BenchCase) -> float:
    """Streaming L1 over source slabs (transform pass-1 peer)."""
    total = 0.0
    slabs, _ = _iter_source_slabs(case)
    for slab in slabs:
        total += float(np.abs(slab).sum())
    return total


def _l2_norm(case: BenchCase) -> float:
    """Streaming L2 over source slabs (transform pass-1 peer)."""
    total = 0.0
    slabs, _ = _iter_source_slabs(case)
    for slab in slabs:
        wide = np.asarray(slab, dtype=np.float64)
        total += float(np.square(wide).sum())
    return math.sqrt(total)


def _transform_two_pass(case: BenchCase, method: str) -> float:
    """Fair transform peer: pass-1 stats, then apply+write f32 LE; return pass-1 scalar.

    Timed path includes the write so source seconds match `.tet` spill I/O class.
    """
    if method == "l1":
        pass1 = _l1_norm(case)
        apply = lambda x, n1=pass1: x / n1 if n1 != 0.0 else np.nan
    elif method == "l2":
        pass1 = _l2_norm(case)
        apply = lambda x, n2=pass1: x / n2 if n2 != 0.0 else np.nan
    elif method in ("zscore", "center", "minmax", "scale", "log1p", "sqrt", "softmax"):
        slabs, _ = _iter_source_slabs(case)
        if method in ("zscore", "center"):
            if method == "zscore":
                mean, var = _mean_var(slabs)
                std = math.sqrt(var)
            else:
                mean, std = _reduce_scalar(case, "mean"), 1.0
            pass1 = mean
            apply = (
                (lambda x, mean=mean, std=std: (x - mean) / std)
                if method == "zscore"
                else (lambda x, mean=mean: x - mean)
            )
        elif method == "minmax":
            lo, hi = _min_max(slabs)
            rng = hi - lo if hi != lo else 1.0
            pass1 = lo
            apply = lambda x, lo=lo, rng=rng: (x - lo) / rng
        elif method == "scale":
            std = _reduce_scalar(case, "std")
            pass1 = std
            apply = lambda x, std=std: x / std if std != 0.0 else np.nan
        elif method in ("log1p", "sqrt"):
            lo = _reduce_scalar(case, "min")
            pass1 = lo
            apply = (
                (lambda x, lo=lo: np.log1p(x - lo))
                if method == "log1p"
                else (lambda x, lo=lo: np.sqrt(np.maximum(x - lo, 0.0)))
            )
        else:  # softmax — extra pass for sum(exp(x-max))
            mx = _reduce_scalar(case, "max")
            sum_exp = 0.0
            slabs, _ = _iter_source_slabs(case)
            for slab in slabs:
                flat = np.asarray(slab, dtype=np.float64).ravel()
                finite = flat[np.isfinite(flat)]
                if finite.size:
                    sum_exp += float(np.exp(finite - mx).sum())
            pass1 = mx
            apply = (
                (lambda x, mx=mx, se=sum_exp: np.exp(x - mx) / se)
                if sum_exp != 0.0
                else (lambda x: np.full_like(x, np.nan, dtype=np.float64))
            )
    else:
        raise ValueError(method)

    fd, path = tempfile.mkstemp(prefix="bench-transform-", suffix=".f32.bin")
    os.close(fd)
    try:
        with open(path, "wb") as out:
            slabs, _ = _iter_source_slabs(case)
            for slab in slabs:
                flat = np.asarray(slab, dtype=np.float64).ravel()
                y = np.asarray(apply(flat), dtype=np.float32)
                out.write(y.tobytes(order="C"))
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass
    return float(pass1)
