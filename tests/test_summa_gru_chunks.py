"""Deterministic SUMMA split into GRU ranges and merged before routing."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from snowda.adapters import pysumma as pysumma_adapter
from snowda.config.pysummada import (
    load_pysummada_config,
    validate_deterministic_config,
    validate_historic_config,
)
from snowda.io.summa_gru_chunks import (
    balanced_gru_chunks,
    hru_counts_per_gru,
    merge_gru_outputs,
    resolve_gru_chunk_count,
)
from snowda.workflows.run_summa import run_summa
from tests.test_pysummada_config import _build_config


def _covers(chunks: list[tuple[int, int]], n_gru: int) -> bool:
    expected_start = 1
    for start, count in chunks:
        if start != expected_start or count < 1:
            return False
        expected_start = start + count
    return expected_start == n_gru + 1


def test_balanced_chunks_split_equal_grus_evenly() -> None:
    chunks = balanced_gru_chunks([1] * 12, 4)
    assert chunks == [(1, 3), (4, 3), (7, 3), (10, 3)]


def test_balanced_chunks_follow_hru_counts() -> None:
    # The first GRU holds as many HRUs as the next six together.
    counts = [6, 1, 1, 1, 1, 1, 1]
    chunks = balanced_gru_chunks(counts, 2)
    assert chunks == [(1, 1), (2, 6)]


def test_balanced_chunks_cover_the_domain_and_stay_non_empty() -> None:
    rng = np.random.default_rng(3)
    for n_gru in (1, 2, 5, 45, 159):
        counts = list(rng.integers(1, 6, size=n_gru))
        for n_chunks in (1, 2, 7, 32, 200):
            chunks = balanced_gru_chunks(counts, n_chunks)
            assert _covers(chunks, n_gru)
            assert len(chunks) == min(n_chunks, n_gru)


def test_resolve_chunk_count() -> None:
    assert resolve_gru_chunk_count("auto", 32, 159) == 32
    assert resolve_gru_chunk_count("auto", 32, 1) == 1
    assert resolve_gru_chunk_count(8, 32, 159) == 8
    assert resolve_gru_chunk_count(500, 4, 45) == 45


def test_hru_counts_follow_gru_order(tmp_path: Path) -> None:
    path = tmp_path / "attributes.nc"
    xr.Dataset(
        {
            "gruId": ("gru", np.array([30, 10, 20])),
            "hru2gruId": ("hru", np.array([30, 30, 10, 20, 20, 20])),
        }
    ).to_netcdf(path)
    assert hru_counts_per_gru(path) == [2, 1, 3]


def _summa_like(hru_ids: np.ndarray, gru_ids: np.ndarray, n_time: int) -> xr.Dataset:
    time = np.arange(n_time, dtype="float64") * 3600.0
    hru_signal = hru_ids[None, :] * 1000.0 + np.arange(n_time)[:, None]
    gru_signal = gru_ids[None, :] * 10.0 + np.arange(n_time)[:, None]
    ds = xr.Dataset(
        {
            "scalarSWE": (("time", "hru"), hru_signal),
            "hruId": ("hru", hru_ids),
            "averageRoutedRunoff": (("time", "gru"), gru_signal),
            "gruId": ("gru", gru_ids),
        },
        coords={"time": ("time", time, {"units": "seconds since 1990-1-1 0:0:0.0 -0:00"})},
        attrs={"summaVersion": "test"},
    )
    return ds


def _write_ranges(output_dir: Path, hru_per_gru: list[int], chunks, n_time: int = 30) -> xr.Dataset:
    gru_ids = np.arange(1, len(hru_per_gru) + 1) * 100
    hru_gru = np.repeat(np.arange(len(hru_per_gru)), hru_per_gru)
    hru_ids = np.arange(1, len(hru_gru) + 1) + 5000
    full = _summa_like(hru_ids, gru_ids, n_time)
    for start, count in chunks:
        grus = np.arange(start - 1, start - 1 + count)
        hrus = np.isin(hru_gru, grus)
        part = full.isel(gru=grus, hru=np.where(hrus)[0])
        end = start + count - 1
        part.to_netcdf(output_dir / f"001_2024_08_01_G{start:03d}-{end:03d}_timestep.nc")
    return full


def test_merge_rebuilds_the_unsplit_output(tmp_path: Path) -> None:
    hru_per_gru = [3, 1, 2, 2, 1, 4]
    chunks = balanced_gru_chunks(hru_per_gru, 3)
    full = _write_ranges(tmp_path, hru_per_gru, chunks)
    restart = tmp_path / "001_restart_2024080100_2024_08_01_G001-002.nc"
    restart.write_bytes(b"not merged")

    merged_paths = merge_gru_outputs(tmp_path, chunks)

    assert merged_paths == [tmp_path / "001_2024_08_01_timestep.nc"]
    with xr.open_dataset(merged_paths[0], decode_times=False) as merged:
        xr.testing.assert_identical(merged.load(), full)
    assert not list(tmp_path.glob("*_G*_timestep.nc"))
    assert restart.exists()


def test_merge_refuses_a_missing_range(tmp_path: Path) -> None:
    hru_per_gru = [1, 1, 1, 1]
    chunks = [(1, 2), (3, 2)]
    _write_ranges(tmp_path, hru_per_gru, chunks[:1])
    with pytest.raises(RuntimeError, match="expected"):
        merge_gru_outputs(tmp_path, chunks)
    assert list(tmp_path.glob("*_G*_timestep.nc"))


def test_gru_chunks_config(tmp_path: Path) -> None:
    cfg = load_pysummada_config(_build_config(tmp_path, extra={"gru_chunks": "auto"}))
    assert cfg.gru_chunks == "auto"
    validate_deterministic_config(cfg)
    assert load_pysummada_config(_build_config(tmp_path)).gru_chunks == 1
    for bad in (0, -2, "many", 1.5):
        with pytest.raises(ValueError, match="gru_chunks"):
            load_pysummada_config(_build_config(tmp_path, extra={"gru_chunks": bad}))


def test_gru_chunks_rejected_outside_deterministic(tmp_path: Path) -> None:
    cfg = load_pysummada_config(
        _build_config(
            tmp_path,
            extra={
                "gru_chunks": 4,
                "ensemble_forcing_mode": "historic",
                "ensemble_forcing_dir": str(tmp_path),
                "num_ens": 2,
            },
        )
    )
    with pytest.raises(ValueError, match="only applies to deterministic"):
        validate_historic_config(cfg)
    with pytest.raises(ValueError, match="num_ens: 1"):
        validate_deterministic_config(cfg)


class _ChunkSimulation:
    def __init__(self, executable: str, filemanager: str, initialize: bool = True) -> None:
        self.manager_path = filemanager
        self.status = "Uninitialized"
        self.stdout = ""
        self.run_kwargs: dict | None = None

    def start(self, **kwargs) -> None:
        self.run_kwargs = kwargs
        self.status = "Error" if kwargs["startGRU"] == 5 else "Success"
        self.stdout = "range output"


def test_run_gru_chunks_starts_one_process_per_range(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        pysumma_adapter,
        "_require_pysumma",
        lambda: SimpleNamespace(Simulation=_ChunkSimulation),
    )
    sims = pysumma_adapter.run_gru_chunks(
        "summa.exe",
        {"001": {"file_manager": "fileManagerEns001.txt"}},
        [(1, 2), (3, 2)],
        num_workers=4,
        run_suffix="2024_08_01",
        freq_restart="e",
        progress="m",
    )
    kwargs = {name: sim.run_kwargs for name, sim in sims.items()}
    assert set(kwargs) == {"001 G1-2", "001 G3-4"}
    assert kwargs["001 G3-4"]["startGRU"] == 3
    assert kwargs["001 G3-4"]["countGRU"] == 2
    assert kwargs["001 G3-4"]["run_suffix"] == "2024_08_01"
    assert kwargs["001 G3-4"]["write_config"] is False

    with pytest.raises(RuntimeError, match="001 G5-6"):
        pysumma_adapter.run_gru_chunks(
            "summa.exe",
            {"001": {"file_manager": "fileManagerEns001.txt"}},
            [(1, 4), (5, 2)],
            num_workers=2,
        )


def test_deterministic_run_uses_ranges_then_merges(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_file = _build_config(
        tmp_path,
        extra={"gru_chunks": "auto", "num_workers": 3, "archive_model_files": False},
    )
    calls: dict = {}
    target = "snowda.workflows.run_summa"
    monkeypatch.setattr(
        f"{target}.prepare_ensemble",
        lambda _cfg, _run_dir: (SimpleNamespace(ens_file_managers=[]), SimpleNamespace()),
    )
    monkeypatch.setattr(
        f"{target}.apply_run_time",
        lambda *_args: {"001": {"file_manager": "fileManagerEns001.txt"}},
    )
    monkeypatch.setattr(f"{target}.redirect_summa_output", lambda _m, _c, out: out)
    monkeypatch.setattr(f"{target}.attributes_path", lambda fm: Path("attributes.nc"))
    monkeypatch.setattr(f"{target}.hru_counts_per_gru", lambda _path: [2, 1, 1, 2, 1, 1])

    def fake_run_ensemble(*_args, **_kwargs):
        raise AssertionError("run_ensemble should not run when GRUs are split")

    def fake_run_gru_chunks(_exe, ens_config, chunks, **kwargs):
        calls["chunks"] = chunks
        calls["kwargs"] = kwargs

    def fake_merge(output_dir, chunks):
        calls["merged"] = (output_dir, chunks)

    monkeypatch.setattr(f"{target}.run_ensemble", fake_run_ensemble)
    monkeypatch.setattr(f"{target}.run_gru_chunks", fake_run_gru_chunks)
    monkeypatch.setattr(f"{target}.merge_gru_outputs", fake_merge)

    run_summa(config_file)

    assert calls["chunks"] == [(1, 2), (3, 2), (5, 2)]
    assert calls["kwargs"]["num_workers"] == 3
    assert calls["merged"][1] == calls["chunks"]
