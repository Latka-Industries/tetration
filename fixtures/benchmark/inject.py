"""Seeded NaN and ±inf injection into a generated benchmark source."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np

from benchmark.case import BenchCase
from generate.constants import CHUNK_ELEMS
from generate.util import iter_slabs

DEFAULT_FRACTION = 0.01
DEFAULT_SEED = 0


@dataclass(frozen=True)
class Injection:
    nan_frac: float = 0.0
    inf_frac: float = 0.0
    seed: int = DEFAULT_SEED

    def __post_init__(self) -> None:
        for name, frac in (("--nan-frac", self.nan_frac), ("--inf-frac", self.inf_frac)):
            if not 0.0 <= frac < 1.0:
                raise ValueError(f"{name} must be in [0, 1), got {frac}")
        if self.nan_frac + self.inf_frac >= 1.0:
            raise ValueError("--nan-frac + --inf-frac must be below 1")
        if self.seed < 0:
            raise ValueError("--inject-seed must be non-negative")

    def __bool__(self) -> bool:
        return self.nan_frac > 0 or self.inf_frac > 0

    def counts(self, length: int) -> tuple[int, int]:
        """Exact `(nan, inf)` totals; any positive fraction yields at least one value."""

        def total(frac: float) -> int:
            return max(1, round(frac * length)) if frac > 0 else 0

        return total(self.nan_frac), total(self.inf_frac)

    def expected(self, op: str, length: int) -> float | None:
        nans, infs = self.counts(length)
        return {"nan_count": nans, "inf_count": infs, "any_inf": float(infs > 0)}.get(op)


def _shares(total: int, sizes: list[int], rng: np.random.Generator) -> list[int]:
    """Split `total` across slabs in proportion to their size, with a random phase so
    that a lone value can land in any slab."""
    length = sum(sizes)
    phase = int(rng.integers(0, length))
    shares, end, done = [], 0, 0
    for size in sizes:
        end += size
        upto = (total * end + phase) // length
        shares.append(upto - done)
        done = upto
    return shares


def inject_slab(slab: np.ndarray, nans: int, infs: int, rng: np.random.Generator) -> None:
    picks = rng.choice(slab.size, size=nans + infs, replace=False)
    slab[picks[:nans]] = np.nan
    slab[picks[nans:]] = np.where(rng.integers(0, 2, infs) == 0, np.inf, -np.inf)


@contextmanager
def _open_rw(case: BenchCase) -> Iterator:
    match case.format:
        case "h5":
            import h5py

            with h5py.File(case.src, "r+") as f:
                yield f["data"]
        case "netcdf":
            import netCDF4 as nc

            with nc.Dataset(case.src, "r+") as ds:
                var = ds.variables["data"]
                var.set_auto_mask(False)
                yield var
        case "zarr":
            import zarr

            yield zarr.open_group(str(case.src), mode="r+")["data"]
        case _:
            raise ValueError(case.format)


def inject_case(case: BenchCase, inj: Injection) -> tuple[int, int]:
    """Overwrite random elements of `data` in place. Returns `(nan, inf)` counts."""
    rng = np.random.default_rng(inj.seed)
    with _open_rw(case) as arr:
        length = int(arr.shape[0])
        spans = list(iter_slabs(length, CHUNK_ELEMS))
        sizes = [end - start for start, end in spans]
        nan_total, inf_total = inj.counts(length)
        nan_shares = _shares(nan_total, sizes, rng)
        inf_shares = _shares(inf_total, sizes, rng)
        for (start, end), nans, infs in zip(spans, nan_shares, inf_shares, strict=True):
            if nans + infs == 0:
                continue
            slab = np.array(arr[start:end])
            inject_slab(slab, nans, infs, rng)
            arr[start:end] = slab
    return nan_total, inf_total
