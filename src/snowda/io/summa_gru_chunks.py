"""Split a SUMMA domain into GRU ranges and merge the range outputs.

``summa.exe -g start count`` runs GRUs ``start .. start + count - 1`` and
adds ``_G{start}-{end}`` (zero padded) to every output and restart name, e.g.
``001_2024_08_01_G001-040_timestep.nc``. mizuRoute reads one runoff file for
the whole domain, so the range outputs are joined back into the name an
unsplit run writes (``001_2024_08_01_timestep.nc``).

Restarts are not merged. Their snow-layer dimensions differ between ranges,
and the deterministic workflow does not read them.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Sequence

import numpy as np
import xarray as xr

from snowda.io.summa_ensemble import read_file_manager_option
from snowda.utils.logging import get_logger

log = get_logger(__name__)

_CHUNK_FILE_RE = re.compile(
    r"^(?P<head>.+)_G(?P<start>\d+)-(?P<end>\d+)(?P<tail>_[A-Za-z]+\.nc)$"
)
# Encoding keys copied from a range file that do not fit the merged shape.
_DROP_ENCODING = (
    "chunksizes",
    "contiguous",
    "original_shape",
    "zlib",
    "complevel",
    "shuffle",
    "fletcher32",
    "preferred_chunks",
    "source",
    "szip",
    "zstd",
    "bzip2",
    "blosc",
    "compression",
)
# Hours per dask block while merging: one year of hourly output per variable.
_MERGE_TIME_BLOCK = 8760


def attributes_path(file_manager: str | Path) -> Path:
    settings = read_file_manager_option(file_manager, "settingsPath")
    name = read_file_manager_option(file_manager, "attributeFile")
    return Path(settings) / name


def hru_counts_per_gru(attributes_nc: str | Path) -> list[int]:
    """Number of HRUs in each GRU, in the file's GRU order."""
    with xr.open_dataset(attributes_nc) as ds:
        gru_ids = np.asarray(ds["gruId"].values).astype(np.int64)
        hru2gru = np.asarray(ds["hru2gruId"].values).astype(np.int64)
    position = {int(gru): idx for idx, gru in enumerate(gru_ids)}
    counts = [0] * len(gru_ids)
    for gru in hru2gru:
        if int(gru) not in position:
            raise ValueError(f"hru2gruId {gru} is not in gruId of {attributes_nc}")
        counts[position[int(gru)]] += 1
    return counts


def balanced_gru_chunks(hru_counts: Sequence[int], n_chunks: int) -> list[tuple[int, int]]:
    """Contiguous ``(startGRU, countGRU)`` ranges with about equal HRU totals.

    ``startGRU`` is 1-based, as ``summa.exe -g`` expects. Each range holds at
    least one GRU, so fewer than ``n_chunks`` ranges come back when the domain
    has fewer GRUs.
    """
    n_gru = len(hru_counts)
    if n_gru == 0:
        raise ValueError("The domain has no GRUs.")
    n_chunks = max(1, min(int(n_chunks), n_gru))
    cumulative = np.cumsum(np.asarray(hru_counts, dtype=float))
    total = cumulative[-1]
    # GRU index where each range ends (exclusive), cut at equal HRU shares.
    stops: list[int] = []
    previous = 0
    for k in range(1, n_chunks):
        target = total * k / n_chunks
        stop = int(np.searchsorted(cumulative, target, side="left")) + 1
        # Leave room for one GRU in each later range, and keep ranges non-empty.
        stop = min(max(stop, previous + 1), n_gru - (n_chunks - k))
        stops.append(stop)
        previous = stop
    stops.append(n_gru)
    chunks: list[tuple[int, int]] = []
    start = 0
    for stop in stops:
        chunks.append((start + 1, stop - start))
        start = stop
    return chunks


def resolve_gru_chunk_count(setting: int | str, num_workers: int, n_gru: int) -> int:
    requested = num_workers if setting == "auto" else int(setting)
    return max(1, min(requested, n_gru))


def _clean_encoding(variable: xr.Variable) -> dict:
    return {k: v for k, v in variable.encoding.items() if k not in _DROP_ENCODING}


def _merge_group(target: Path, parts: list[Path]) -> None:
    datasets = [
        xr.open_dataset(path, chunks={"time": _MERGE_TIME_BLOCK}, decode_times=False)
        for path in parts
    ]
    try:
        first = datasets[0]
        hru_vars = [name for name in first.data_vars if "hru" in first[name].dims]
        gru_vars = [name for name in first.data_vars if "gru" in first[name].dims]
        other_vars = [
            name for name in first.data_vars if name not in hru_vars and name not in gru_vars
        ]
        pieces = [first[other_vars]]
        options = dict(data_vars="minimal", coords="minimal", compat="override", join="override")
        if hru_vars:
            pieces.append(xr.concat([ds[hru_vars] for ds in datasets], dim="hru", **options))
        if gru_vars:
            pieces.append(xr.concat([ds[gru_vars] for ds in datasets], dim="gru", **options))
        merged = xr.merge(pieces, compat="override", join="override")
        merged.attrs = dict(first.attrs)
        encoding = {name: _clean_encoding(first[name].variable) for name in merged.variables}
        partial = target.with_name(target.name + ".partial")
        if partial.exists():
            partial.unlink()
        import dask

        # One block at a time on this thread: HDF5 is not thread-safe.
        with dask.config.set(scheduler="synchronous"):
            merged.to_netcdf(
                partial,
                encoding=encoding,
                unlimited_dims=["time"] if "time" in merged.dims else None,
            )
    finally:
        for ds in datasets:
            ds.close()
    os.replace(partial, target)


def merge_gru_outputs(
    output_dir: str | Path,
    expected_chunks: Sequence[tuple[int, int]] | None = None,
    *,
    delete_parts: bool = True,
) -> list[Path]:
    """Join ``*_G{start}-{end}_<freq>.nc`` files into one file per frequency.

    Files are grouped by name without the ``_G`` token and joined in GRU
    order along ``hru`` and ``gru``. Variables without those dimensions
    (``time``) come from the first range. When ``expected_chunks`` is given,
    each group must hold exactly those ranges. The range files are deleted
    after their merged file is written; on an error they are kept.
    """
    output_dir = Path(output_dir)
    groups: dict[str, list[tuple[int, int, Path]]] = {}
    for path in sorted(output_dir.iterdir()):
        match = _CHUNK_FILE_RE.match(path.name)
        if not match or "_restart_" in path.name:
            continue
        name = match["head"] + match["tail"]
        groups.setdefault(name, []).append((int(match["start"]), int(match["end"]), path))
    if not groups:
        raise FileNotFoundError(f"No SUMMA GRU-range output (*_G*-*_*.nc) in {output_dir}")
    expected = (
        [(start, start + count - 1) for start, count in expected_chunks]
        if expected_chunks is not None
        else None
    )
    merged_paths: list[Path] = []
    for name, entries in sorted(groups.items()):
        entries.sort()
        ranges = [(start, end) for start, end, _ in entries]
        if expected is not None and ranges != expected:
            raise RuntimeError(
                f"GRU ranges for {name} are {ranges}; expected {expected}. "
                "A SUMMA range run is missing or left a stale file."
            )
        for (_, prev_end), (start, _) in zip(ranges, ranges[1:]):
            if start != prev_end + 1:
                raise RuntimeError(f"GRU ranges for {name} are not contiguous: {ranges}")
        target = output_dir / name
        log.info("Merging %s GRU ranges into %s", len(entries), target.name)
        _merge_group(target, [path for _, _, path in entries])
        merged_paths.append(target)
        if delete_parts:
            for _, _, path in entries:
                path.unlink()
    return merged_paths
