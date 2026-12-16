from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from snowda.core.assimilation import DataAssimilationCore, restart_filename
from snowda.core.particle_filter import (
    ParticleFilterCore,
    weighted_crps,
    weighted_ensemble_summary,
    weighted_quantile_rows,
)
from snowda.workflows.run_summa_da import _resample_member_states, _run_swe_assimilation
from tests.test_pysummada_config import _build_config


def _routing_config(tmp_path: Path) -> dict:
    return {
        "executable": str(tmp_path / "route.exe"),
        "control_file": str(tmp_path / "mizuroute.control"),
        "ancil_dir": str(tmp_path / "ancil"),
        "case_name": "Ross",
        "restart_write": "monthly",
    }


def _swe_on_issue(path: Path) -> None:
    when = pd.Timestamp("2014-03-01")
    ds = xr.Dataset(
        {
            "swe_model_equivalent": (("time", "station_id"), np.array([[12.0]])),
            "mapping_flag": (("time", "station_id"), np.array([[0]], dtype=np.int8)),
        },
        coords={"time": [when], "station_id": ["A"]},
    )
    ds["swe_model_equivalent"].attrs["units"] = "kg m**-2"
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(path)


def _da_config(tmp_path: Path, swe: Path) -> Path:
    return _build_config(
        tmp_path,
        extra={
            "num_ens": 1,
            "start_time": "2014-02-01 00:00",
            "end_time": "2014-08-01 00:00",
            "assimilation_mode": "swe",
            "assimilation": {
                "dates": ["2014-03-01 00:00"],
                "obs_window_days": 1,
                "swe_nc": str(swe),
                "swe_relative_uncertainty": 0.10,
                "swe_sigma_floor": 5,
                "hru_stations": [{"hru_id": 1, "station_id": "A"}],
            },
            "esp": {
                "initialization": "balanced_independent",
                "start_year": 2014,
                "end_year": 2014,
                "forecast_end": "08-01",
                "n_members": 1,
                "seed": 1,
                "dates": ["2014-03-01 00:00"],
                "run_mizuroute": True,
                "mizuroute": _routing_config(tmp_path),
            },
        },
    )


def test_swe_assimilation_routes_from_esp_mizuroute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    swe = tmp_path / "swe.nc"
    _swe_on_issue(swe)
    config_file = _da_config(tmp_path, swe)
    from snowda.config.pysummada import load_pysummada_config

    cfg = load_pysummada_config(config_file)
    assert cfg.mizuroute is None
    assert cfg.esp is not None and cfg.esp.mizuroute is not None
    manager = tmp_path / "fileManagerEns001.txt"
    manager.write_text(
        "simStartTime\t'2014-02-01 00:00'\nsimEndTime\t'2014-08-01 00:00'\n",
        encoding="utf-8",
    )
    assimilation = DataAssimilationCore(cfg)
    assimilation.create_ens_config([str(manager)])
    run_dir = tmp_path / "run"
    routed: list[tuple[datetime, datetime, bool, str]] = []

    def fake_run_ensemble(_exe, _ens_config, **kwargs):
        when = datetime.strptime(kwargs["run_suffix"], "%Y_%m_%d")
        state_dir = run_dir / "states"
        state_dir.mkdir(parents=True, exist_ok=True)
        (state_dir / restart_filename("001", when)).write_bytes(b"summa-001")
        return {}

    def fake_route(mizu, _run_dir, labels, _summa_dir, start, end, restarts, **kwargs):
        routed.append((start, end, kwargs["require_restart"], mizu.case_name))
        for label in labels:
            route = (
                Path(_run_dir)
                / "mizuroute"
                / "restart"
                / label
                / f"Ross.r.{end.strftime('%Y-%m-%d')}-00000.nc"
            )
            route.parent.mkdir(parents=True, exist_ok=True)
            route.write_bytes(f"route-{label}".encode())
            restarts[label] = route
            times = pd.date_range(start, end, freq="1D", inclusive="left")
            xr.Dataset(
                {"IRFroutedRunoff": (("time", "seg"), np.full((times.size, 1), 3.0))},
                coords={"time": times},
            ).to_netcdf(
                Path(_run_dir)
                / "mizuroute"
                / f"{label}_{end.strftime('%Y_%m_%d')}_mizuroute.nc"
            )

    monkeypatch.setattr("snowda.workflows.run_summa_da.run_ensemble", fake_run_ensemble)
    monkeypatch.setattr(
        "snowda.workflows.run_summa_da.route_ensemble_segment", fake_route
    )
    monkeypatch.setattr(
        "snowda.workflows.run_summa_da.read_member_hru_swe",
        lambda *_args, **_kwargs: {1: 12.0},
    )

    _run_swe_assimilation(
        cfg,
        assimilation,
        [str(manager)],
        ParticleFilterCore(),
        run_dir,
        tmp_path / "summa",
        logging.getLogger("test_run_summa_da"),
    )

    assert routed == [
        (datetime(2014, 2, 1), datetime(2014, 3, 1), True, "Ross"),
        (datetime(2014, 3, 1), datetime(2014, 8, 1), False, "Ross"),
    ]
    catalog = json.loads(
        (run_dir / "assimilation" / "post_da_2014030100.json").read_text(encoding="utf-8")
    )
    particle = catalog["particles"][0]
    assert particle["label"] == "001"
    assert Path(particle["summa_restart"]).read_bytes() == b"summa-001"
    assert Path(particle["mizuroute_restart"]).read_bytes() == b"route-001"
    updates = pd.read_csv(run_dir / "assimilation" / "updates.csv")
    assert list(updates["date"]) == ["2014-03-01T00:00:00"]
    assert not bool(updates["resampled"].iloc[0])
    assert updates["n_eff"].iloc[0] == pytest.approx(1.0)
    particles = pd.read_csv(
        run_dir / "assimilation" / "2014_03_01_swe_particles.csv", dtype={"001": float}
    )
    assert list(particles.columns) == ["hru", "time", "001"]
    assert particles["001"].iloc[0] == pytest.approx(12.0)
    assert not (run_dir / "assimilation" / "sis_weighted_streamflow.csv").exists()
    # The files the run wrote are enough to recompute its weights offline.
    from snowda.evaluation.replay import (
        hru_observations,
        load_assimilation_record,
        replay_weights,
    )

    record = load_assimilation_record(run_dir)
    replayed, _ = replay_weights(
        record.particles,
        hru_observations(record.samples),
        relative_uncertainty=0.10,
        sigma_floor=5,
    )
    written = pd.read_csv(
        run_dir / "assimilation" / "2014_03_01_swe_weights.csv", index_col=0
    )
    np.testing.assert_allclose(replayed.to_numpy(), written.to_numpy())


def test_weighted_ensemble_summary_uses_weights() -> None:
    flows = pd.DataFrame({"a": [1.0, 10.0], "b": [2.0, 20.0], "c": [3.0, 30.0]})
    summary = weighted_ensemble_summary(flows, np.array([0.7, 0.2, 0.1]))
    assert np.allclose(summary["mean"], [1.4, 14.0])
    assert summary["q05"].tolist() == [1.0, 10.0]
    assert summary["q50"].tolist() == [1.0, 10.0]
    assert summary["q95"].tolist() == [3.0, 30.0]
    equal = weighted_ensemble_summary(flows, np.ones(3))
    assert np.allclose(equal["mean"], [2.0, 20.0])
    assert equal["q50"].tolist() == [2.0, 20.0]


def test_likelihood_quantiles_and_crps_follow_the_heavy_member() -> None:
    values = np.array([[10.0, 80.0, 90.0]])
    weights = np.array([0.9, 0.05, 0.05])
    quantiles = weighted_quantile_rows(values, weights, (0.1, 0.5, 0.9))
    assert quantiles[0].tolist() == [10.0, 10.0, 10.0]
    with_gap = values.copy()
    with_gap[0, 1] = np.nan
    assert weighted_quantile_rows(with_gap, weights, (0.5,))[0, 0] == 10.0
    assert weighted_crps(values, weights, np.array([10.0]))[0] == pytest.approx(0.725)


def test_catalog_requires_restart_when_only_esp_mizuroute_is_set(tmp_path: Path) -> None:
    swe = tmp_path / "swe.nc"
    _swe_on_issue(swe)
    config_file = _da_config(tmp_path, swe)
    from snowda.config.pysummada import load_pysummada_config

    cfg = load_pysummada_config(config_file)
    when = datetime(2014, 3, 1)
    state_dir = tmp_path / "run" / "states"
    state_dir.mkdir(parents=True)
    (state_dir / restart_filename("001", when)).write_bytes(b"summa-001")
    manager = tmp_path / "fileManagerEns001.txt"
    manager.write_text("initConditionFile\t'coldState.nc'\n", encoding="utf-8")
    weights = pd.DataFrame([[1.0]], columns=cfg.ens_label_array)
    with pytest.raises(FileNotFoundError, match="mizuRoute restart"):
        _resample_member_states(
            cfg,
            DataAssimilationCore(cfg),
            [str(manager)],
            ParticleFilterCore(),
            weights,
            when,
            cfg.ens_label_array,
            {},
            run_dir=tmp_path / "run",
        )


def test_issue_dates_without_update_get_carried_weight_catalogs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An ESP date with no SWE update still gets a post-DA catalog.

    1 March is assimilated. 1 April is an issue date only, and 1 May is an
    assimilation date with no usable observation: both carry the March
    weights. 1 November is in the next season, so its weights are equal.
    """
    swe = tmp_path / "swe.nc"
    _swe_on_issue(swe)
    from snowda.config.pysummada import load_pysummada_config

    config_file = _build_config(
        tmp_path,
        extra={
            "num_ens": 2,
            "start_time": "2014-02-01 00:00",
            "end_time": "2014-12-01 00:00",
            "assimilation_mode": "swe",
            "season_start_month": 10,
            "assimilation": {
                "dates": ["2014-03-01 00:00", "2014-05-01 00:00"],
                "obs_window_days": 1,
                "swe_nc": str(swe),
                "swe_relative_uncertainty": 0.10,
                "swe_sigma_floor": 5,
                "hru_stations": [{"hru_id": 1, "station_id": "A"}],
            },
            "esp": {
                "initialization": "balanced_independent",
                "start_year": 2014,
                "end_year": 2014,
                "forecast_end": "08-01",
                "n_members": 2,
                "seed": 1,
                "dates": [
                    "2014-03-01 00:00",
                    "2014-04-01 00:00",
                    "2014-05-01 00:00",
                    "2014-11-01 00:00",
                ],
            },
        },
    )
    cfg = load_pysummada_config(config_file)
    managers = []
    for label in cfg.ens_label_array:
        manager = tmp_path / f"fileManagerEns{label}.txt"
        manager.write_text(
            "simStartTime\t'2014-02-01 00:00'\nsimEndTime\t'2014-12-01 00:00'\n",
            encoding="utf-8",
        )
        managers.append(str(manager))
    assimilation = DataAssimilationCore(cfg)
    assimilation.create_ens_config(managers)
    run_dir = tmp_path / "run"
    segment_ends: list[datetime] = []

    def fake_run_ensemble(_exe, _ens_config, **kwargs):
        when = datetime.strptime(kwargs["run_suffix"], "%Y_%m_%d")
        segment_ends.append(when)
        state_dir = run_dir / "states"
        state_dir.mkdir(parents=True, exist_ok=True)
        for label in cfg.ens_label_array:
            (state_dir / restart_filename(label, when)).write_bytes(label.encode())
        return {}

    member_swe = {"001": 12.0, "002": 20.0}
    monkeypatch.setattr("snowda.workflows.run_summa_da.run_ensemble", fake_run_ensemble)
    monkeypatch.setattr(
        "snowda.workflows.run_summa_da.read_member_hru_swe",
        lambda _dir, label, **_kwargs: {1: member_swe[label]},
    )
    issued: list[datetime] = []
    triggers = [datetime(2014, m, 1) for m in (3, 4, 5, 11)]

    _run_swe_assimilation(
        cfg,
        assimilation,
        managers,
        ParticleFilterCore(),
        run_dir,
        tmp_path / "summa",
        logging.getLogger("test_run_summa_da"),
        on_particle_catalog=lambda _dir, when: issued.append(when),
        issue_dates=triggers,
    )

    assert segment_ends == [*triggers, datetime(2014, 12, 1)]
    assert issued == triggers

    def catalog_weights(when: datetime) -> list[float]:
        path = run_dir / "assimilation" / f"post_da_{when.strftime('%Y%m%d%H')}.json"
        particles = json.loads(path.read_text(encoding="utf-8"))["particles"]
        assert [p["label"] for p in particles] == ["001", "002"]
        assert not any(p["resampled"] for p in particles)
        return [p["weight"] for p in particles]

    march = catalog_weights(datetime(2014, 3, 1))
    assert march[0] > march[1]
    np.testing.assert_allclose(catalog_weights(datetime(2014, 4, 1)), march)
    np.testing.assert_allclose(catalog_weights(datetime(2014, 5, 1)), march)
    np.testing.assert_allclose(catalog_weights(datetime(2014, 11, 1)), [0.5, 0.5])
    updates = pd.read_csv(run_dir / "assimilation" / "updates.csv")
    assert list(updates["date"]) == ["2014-03-01T00:00:00"]
