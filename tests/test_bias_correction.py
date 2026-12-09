"""Leave-one-out day-of-year bias correction of ESP streamflow."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from snowda.config.pysummada import load_pysummada_config
from snowda.core.bias_correction import (
    DAYS_PER_YEAR,
    apply_doy_factors,
    circular_rolling_mean,
    day_of_year_365,
    loo_doy_ratio_factors,
)
from snowda.evaluation import evaluate_run
from snowda.evaluation.historic import water_year_of
from tests.test_evaluation import (
    _config,
    _hydrograph,
    _provenance,
    _write_esp,
    _write_historic_ensemble,
    _write_mizuroute,
    _write_obs,
)
from tests.test_pysummada_config import _build_config


def _daily(start: str, end: str) -> pd.DatetimeIndex:
    return pd.date_range(start, end, freq="D")


def _factors(obs, sim, times, targets, **kwargs):
    return loo_doy_ratio_factors(
        pd.Series(obs, index=times),
        pd.Series(sim, index=times),
        water_year_of(times, 10),
        targets,
        **kwargs,
    )


def test_day_of_year_365_puts_29_february_on_day_59():
    times = pd.DatetimeIndex(["2003-02-28", "2004-02-28", "2004-02-29", "2004-03-01", "2004-12-31"])
    np.testing.assert_array_equal(day_of_year_365(times), [59, 59, 59, 60, 365])


def test_circular_rolling_mean_wraps_and_matches_pandas_inside():
    rng = np.random.default_rng(0)
    values = rng.normal(size=DAYS_PER_YEAR)
    smooth = circular_rolling_mean(values, 14)
    inside = pd.Series(values).rolling(14, center=True).mean().to_numpy()
    np.testing.assert_allclose(smooth[20:-20], inside[20:-20])
    # Rolling the cycle rolls the result: no edge at 31 December.
    np.testing.assert_allclose(circular_rolling_mean(np.roll(values, 100), 14), np.roll(smooth, 100))
    assert circular_rolling_mean(np.ones(DAYS_PER_YEAR), 14) == pytest.approx(np.ones(DAYS_PER_YEAR))


def test_constant_ratio_gives_that_factor_and_corrects_exactly():
    times = _daily("1990-10-01", "2000-09-30")
    truth = _hydrograph(times)
    result = _factors(truth, 0.5 * truth, times, [1995, 2001], min_years=5)
    np.testing.assert_allclose(result.factors.to_numpy(), 2.0)
    corrected = apply_doy_factors(0.5 * truth[:, None], times, result.for_year(1995))
    np.testing.assert_allclose(corrected[:, 0], truth)


def test_target_year_is_left_out():
    times = _daily("1990-10-01", "2000-09-30")
    truth = _hydrograph(times)
    years = water_year_of(times, 10)
    obs = truth.copy()
    obs[years == 1995] *= 10.0  # an outlier year
    result = _factors(obs, truth, times, [1995, 1996], min_years=5, window_days=1)
    # Leaving 1995 out removes the outlier; leaving 1996 out keeps it.
    np.testing.assert_allclose(result.for_year(1995), 1.0)
    assert (result.for_year(1996) > 1.5).all()
    assert (result.n_years.loc[1995] == 9).all()


def test_ratio_of_means_uses_paired_days_only():
    times = _daily("1990-10-01", "1994-09-30")
    sim = np.full(len(times), 10.0)
    obs = np.where(water_year_of(times, 10) == 1991, 30.0, 10.0)
    obs[water_year_of(times, 10) == 1992] = np.nan  # missing year drops out of both
    result = _factors(obs, sim, times, [1994], min_years=1, window_days=1)
    # 1994 left out and 1992 missing: (30 + 10) / 2 over 10, every day.
    np.testing.assert_allclose(result.for_year(1994), 2.0)
    assert (result.n_years.loc[1994] == 2).all()


def test_too_few_years_bounds_and_floor():
    times = _daily("1990-10-01", "1993-09-30")
    sim = np.full(len(times), 0.01)
    obs = np.full(len(times), 1.0)
    few = _factors(obs, sim, times, [1991], min_years=5)
    np.testing.assert_allclose(few.factors.to_numpy(), 1.0)
    bounded = _factors(obs, sim, times, [1991], min_years=1, factor_bounds=(0.25, 4.0))
    np.testing.assert_allclose(bounded.factors.to_numpy(), 4.0)
    floored = _factors(obs, sim, times, [1991], min_years=1, sim_floor=0.5)
    np.testing.assert_allclose(floored.factors.to_numpy(), 2.0)
    with pytest.raises(ValueError):
        _factors(obs, sim, times, [1991], factor_bounds=(1.5, 4.0))


def test_config_parses_and_validates_bias_correction(tmp_path: Path):
    def load(section):
        evaluation = {"obs_csv": str(tmp_path / "obs.csv"), "bias_correction": section}
        return load_pysummada_config(_build_config(tmp_path, extra={"evaluation": evaluation}))

    cfg = load({"reference_run_dir": "ref", "factor_bounds": [0.25, 4], "min_years": 3})
    settings = cfg.evaluation.bias_correction
    assert settings.reference_run_dir == (tmp_path / "ref").resolve()
    assert settings.factor_bounds == (0.25, 4.0)
    assert settings.window_days == 14
    assert load(None).evaluation.bias_correction is None
    with pytest.raises(ValueError):
        load({"window": 14})
    with pytest.raises(ValueError):
        load({"method": "quantile_mapping"})


def _write_reference(run: Path, times: pd.DatetimeIndex, scale: float, *, finished: bool) -> None:
    _write_mizuroute(run / "mizuroute" / "mizuroute_deterministic.nc", times, scale * _hydrograph(times))
    if finished:
        (run / "evaluation").mkdir(parents=True)
        (run / "evaluation" / "evaluation.json").write_text("{}")


def test_evaluate_run_scores_bias_corrected_forecasts(tmp_path: Path):
    # Open-loop reference: half the truth, in a timestamped run folder.
    reference_root = tmp_path / "reference"
    times = pd.date_range("2000-10-01", "2004-09-30", freq="D")
    _write_reference(reference_root / "20260101T000000Z", times, 0.5, finished=True)
    # A newer run still in progress must not be used.
    _write_reference(reference_root / "20260102T000000Z", times, 5.0, finished=False)
    run_dir = tmp_path / "esp_run"
    _write_historic_ensemble(run_dir)
    issues = [pd.Timestamp(f"{year}-03-01") for year in (2001, 2002, 2003, 2004)]
    _write_esp(run_dir, issues)
    _provenance(run_dir, "esp_open_loop")
    cfg = _config(
        tmp_path,
        _write_obs(tmp_path),
        evaluation={
            "forecast": {"bootstrap_iterations": 0, "return_periods": [2, 5]},
            "bias_correction": {"reference_run_dir": str(reference_root), "min_years": 2},
        },
    )

    record = evaluate_run(run_dir, cfg)

    assert record["bias_corrected"] is True
    out = run_dir / "evaluation"
    raw = pd.read_csv(out / "forecast" / "scores_by_issue.csv")
    corrected = pd.read_csv(out / "forecast_bc" / "scores_by_issue.csv")
    np.testing.assert_allclose(raw["volume_error_pct"], 0.0, atol=1e-6)
    # Factors of 2 double every trace, so the median volume doubles.
    np.testing.assert_allclose(corrected["volume_error_pct"], 100.0, rtol=1e-6)
    factors = xr.open_dataset(out / "forecast_bc" / "bc_factors.nc")
    assert list(factors["water_year"].values) == [2001, 2002, 2003, 2004]
    np.testing.assert_allclose(factors["factor"].values, 2.0)
    assert factors.attrs["reference_run_dir"].endswith("20260101T000000Z")
    summary = json.loads((out / "forecast_bc" / "summary.json").read_text())
    assert summary["bias_correction"]["factor_range"] == pytest.approx([2.0, 2.0])
    for name in (
        "forecast_bc/metrics.nc",
        "forecast_bc/series.nc",
        "forecast_bc/figures/bc_factors.png",
        "forecast_bc/figures/bc_wy_2002.png",
        "forecast_bc/figures/raw_vs_bc_scores.png",
    ):
        assert (out / name).is_file(), name


def test_evaluate_run_without_bias_correction_writes_no_forecast_bc(tmp_path: Path):
    run_dir = tmp_path / "esp_run"
    _write_historic_ensemble(run_dir)
    _write_esp(run_dir, [pd.Timestamp("2002-03-01")])
    _provenance(run_dir, "esp_open_loop")
    cfg = _config(
        tmp_path,
        _write_obs(tmp_path),
        evaluation={"figures": False, "forecast": {"bootstrap_iterations": 0, "return_periods": [2]}},
    )
    record = evaluate_run(run_dir, cfg)
    assert record["bias_corrected"] is False
    assert not (run_dir / "evaluation" / "forecast_bc").exists()


def test_unfinished_reference_skips_bias_correction_but_keeps_raw_scores(tmp_path: Path):
    reference_root = tmp_path / "reference"
    times = pd.date_range("2000-10-01", "2004-09-30", freq="D")
    _write_reference(reference_root / "20260101T000000Z", times, 0.5, finished=False)
    run_dir = tmp_path / "esp_run"
    _write_historic_ensemble(run_dir)
    _write_esp(run_dir, [pd.Timestamp("2002-03-01")])
    _provenance(run_dir, "esp_sir")
    cfg = _config(
        tmp_path,
        _write_obs(tmp_path),
        evaluation={
            "figures": False,
            "forecast": {"bootstrap_iterations": 0, "return_periods": [2]},
            "bias_correction": {"reference_run_dir": str(reference_root), "min_years": 2},
        },
    )
    record = evaluate_run(run_dir, cfg)
    assert record["bias_corrected"] is False
    assert "No finished run" in record["bias_correction_skipped"]
    assert (run_dir / "evaluation" / "forecast" / "scores_by_issue.csv").is_file()
    assert not (run_dir / "evaluation" / "forecast_bc").exists()


def test_bias_correction_accepts_equivalent_flow_unit_spellings(tmp_path: Path):
    """mizuRoute writes ``m3/s``; the historic reference is stored as ``m3 s-1``."""
    output_dir = tmp_path / "esp_open_loop"
    run_dir = output_dir / "20260101T000000Z"
    _write_historic_ensemble(run_dir)
    _write_esp(run_dir, [pd.Timestamp("2002-03-01")], units="m3/s")
    _provenance(run_dir, "esp_open_loop")
    cfg = _config(
        tmp_path,
        _write_obs(tmp_path),
        evaluation={
            "figures": False,
            "forecast": {"bootstrap_iterations": 0, "return_periods": [2]},
            "bias_correction": {"reference_run_dir": str(output_dir), "min_years": 2},
        },
    )
    record = evaluate_run(run_dir, cfg)
    assert record["bias_corrected"] is True
    factors = xr.open_dataset(run_dir / "evaluation" / "forecast_bc" / "bc_factors.nc")
    assert factors["factor"].attrs["units"] == "1"
    assert factors["obs_climatology"].attrs["units"] == "m3 s-1"


def test_open_loop_run_is_its_own_reference_while_being_evaluated(tmp_path: Path):
    output_dir = tmp_path / "esp_open_loop"
    run_dir = output_dir / "20260101T000000Z"
    _write_historic_ensemble(run_dir)
    _write_esp(run_dir, [pd.Timestamp("2002-03-01"), pd.Timestamp("2003-03-01")])
    _provenance(run_dir, "esp_open_loop")
    cfg = _config(
        tmp_path,
        _write_obs(tmp_path),
        evaluation={
            "figures": False,
            "forecast": {"bootstrap_iterations": 0, "return_periods": [2]},
            "bias_correction": {"reference_run_dir": str(output_dir), "min_years": 2},
        },
    )
    record = evaluate_run(run_dir, cfg)
    assert record["bias_corrected"] is True
    factors = xr.open_dataset(run_dir / "evaluation" / "forecast_bc" / "bc_factors.nc")
    # Member mean of the historic ensemble equals the truth, so every factor is 1.
    np.testing.assert_allclose(factors["factor"].values, 1.0, rtol=1e-9)
