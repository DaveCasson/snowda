from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from matplotlib.figure import Figure

from snowda.evaluation import compare as C
from snowda.evaluation import evaluate_run
from snowda.evaluation.swe import swe_series
from snowda.io.da_traces import AssimilationState, DaTraceSet, HistoricMemberTrace
from snowda.viz import compare_runs as V
from tests import test_evaluation as T


def _member_map(run_dir: Path, issues, weights: dict[str, float]) -> None:
    payload = {
        "issues": [
            {
                "issue_key": issue.strftime("%Y%m%d%H"),
                "weighting": "likelihood",
                "members": [
                    {"forecast_id": name, "trace_year": 1990 + i, "weight": weight}
                    for i, (name, weight) in enumerate(weights.items())
                ],
            }
            for issue in issues
        ]
    }
    (run_dir / "esp" / "member_map.json").write_text(json.dumps(payload))


@pytest.fixture(scope="module")
def results(tmp_path_factory) -> Path:
    """Three evaluated synthetic runs: open-loop ESP, SIS ESP and a deterministic run."""
    root = tmp_path_factory.mktemp("results")
    obs_csv = T._write_obs(root)
    for name in ("c1", "c2", "c3"):
        (root / name).mkdir()
    forecast = {"bootstrap_iterations": 0, "return_periods": [2, 5]}

    open_loop = root / "ross_esp_open_loop" / "20260101T000000Z"
    T._write_historic_ensemble(open_loop)
    T._write_esp(open_loop, [pd.Timestamp(f"{y}-03-01") for y in (2001, 2002, 2003, 2004)])
    T._provenance(open_loop, "esp_open_loop")
    evaluate_run(open_loop, T._config(root / "c1", obs_csv, evaluation={"figures": False, "forecast": forecast}))

    sis = root / "ross_esp_sis" / "20260101T000000Z"
    T._write_historic_ensemble(sis)
    issues = T._write_assimilation(sis)
    T._write_esp(sis, issues)
    _member_map(sis, issues, {"m001": 0.1, "m002": 0.8, "m003": 0.1})
    T._provenance(sis, "esp_sis")
    evaluate_run(sis, T._config(root / "c2", obs_csv, season_start_month=10,
                                evaluation={"figures": False, "forecast": forecast}))

    deterministic = root / "ross_deterministic" / "20260101T000000Z"
    times = pd.date_range(T.START, T.END, freq="D")
    T._write_mizuroute(deterministic / "mizuroute" / "mizuroute_deterministic.nc", times, 1.2 * T._hydrograph(times))
    T._provenance(deterministic, "deterministic")
    evaluate_run(deterministic, T._config(root / "c3", obs_csv, evaluation={"figures": False}))
    for run in (open_loop, sis, deterministic):
        (run / "config.resolved.json").write_text(json.dumps({"num_ens": 5, "start_time": T.START, "end_time": T.END}))
    return root


# ---- evaluation outputs -----------------------------------------------------


def test_forecast_outputs_carry_weights_series_and_event_scores(results: Path):
    evaluation = results / "ross_esp_sis" / "20260101T000000Z" / "evaluation" / "forecast"
    series = xr.open_dataset(evaluation / "series.nc")
    assert dict(series.sizes) == {"init_time": 4, "lead": 153, "quantile": 5}
    assert {"crps", "crpss", "mean", "quantiles", "obs", "n_eff"} <= set(series.data_vars)
    # The middle member (the truth) carries 80 % of the weight: the weighted median is the truth.
    np.testing.assert_allclose(
        series["quantiles"].sel(quantile=0.5).values, series["obs"].values, rtol=1e-9, equal_nan=True
    )
    by_issue = pd.read_csv(evaluation / "scores_by_issue.csv")
    for column in ("volume_q10", "volume_q90", "p_exceed_2y", "obs_exceed_2y", "p_climatology_2y"):
        assert column in by_issue
    assert ((by_issue["p_exceed_2y"] >= 0) & (by_issue["p_exceed_2y"] <= 1)).all()
    summary = json.loads((evaluation / "summary.json").read_text())
    month = summary["by_issue_month"]["03-01"]
    assert "bss_weighted_2y" in month and "n_events_2y" in month
    pit = summary["pit_histogram_by_issue_month"]["03-01"]
    assert len(pit) == 10 and sum(pit) == pytest.approx(1.0)


def test_swe_series_weights_and_observations():
    times = pd.date_range("2001-10-01", "2002-06-30", freq="D")
    members = []
    for k, scale in enumerate((0.5, 1.0, 1.5)):
        values = scale * np.clip(np.arange(times.size) - 30, 0, None).astype(float)
        members.append(HistoricMemberTrace(member=f"{k + 1:03d}", segments=(
            xr.DataArray(values, dims=("time",), coords={"time": times}),
        )))
    traces = DaTraceSet(
        historic=tuple(members),
        states=(AssimilationState(time=pd.Timestamp("2002-03-01"), values=xr.DataArray([1.0]), observation=150.0),),
        forecasts=(),
        units="kg m-2",
        ylabel="SWE",
    )
    weights = pd.DataFrame(0.0, index=times[times >= "2002-03-01"], columns=["001", "002", "003"])
    weights["002"] = 1.0
    series = swe_series(traces, weights=weights)
    # Before the first weights (spin-up) the weighted estimate equals the ensemble.
    early = series.sel(time="2001-12-01")
    assert float(early["weighted_mean"]) == pytest.approx(float(early["ensemble_mean"]))
    late = series.sel(time="2002-04-01")
    assert float(late["weighted_mean"]) == pytest.approx(float(late["ensemble_quantiles"].sel(quantile=0.5)))
    assert float(series["obs_swe"].sel(obs_time="2002-03-01")) == 150.0


# ---- compare module ---------------------------------------------------------


def test_discover_inventory_and_consistency(results: Path):
    runs = C.discover_runs(results)
    assert set(runs) == {"ross_deterministic", "ross_esp_open_loop", "ross_esp_sis"}
    inventory = C.inventory(runs)
    assert inventory.loc["ross_esp_sis", "method"] == C.SIS
    assert inventory.loc["ross_esp_sis", "forecasts"] == 4
    assert (inventory["status"] == "ok").all()
    checks = C.consistency_checks(runs)
    assert bool(checks.loc["forecast issue dates", "ok"])
    assert bool(checks.loc["scored water years", "ok"])


def test_discover_keeps_the_latest_run_folder(results: Path, tmp_path: Path):
    older = tmp_path / "ross_esp_sis" / "20250101T000000Z"
    older.mkdir(parents=True)
    (older / "provenance.json").write_text(json.dumps({"run_mode": "esp_sis"}))
    newer = tmp_path / "ross_esp_sis" / "20260101T000000Z"
    newer.mkdir(parents=True)
    (newer / "provenance.json").write_text(json.dumps({"run_mode": "esp_sis"}))
    runs = C.discover_runs(tmp_path)
    assert runs["ross_esp_sis"].run_dir == newer
    assert runs["ross_esp_sis"].status == "not evaluated"
    assert len(C.discover_runs(tmp_path, latest_only=False)) == 2


def test_historic_entries_and_paired_comparison(results: Path):
    runs = C.discover_runs(results)
    entries = C.historic_entries(runs)
    assert [(e.method, e.estimate) for e in entries] == [
        (C.DETERMINISTIC, "deterministic"), (C.OPEN_LOOP, "ensemble"), (C.SIS, "weighted")
    ]
    scores = C.historic_scores(entries)
    paired = C.paired_table(scores, ["crps"], key="water_year")
    sis = paired[(paired["method"] == C.SIS) & (paired["metric"] == "crps")].iloc[0]
    assert sis.n == 4 and sis.mean_improvement > 0
    assert not sis.significant  # four years are too few to call
    summary = C.historic_summary(entries)
    assert summary.loc[C.SIS, "crps"] < summary.loc[C.OPEN_LOOP, "crps"]
    lines = C.key_findings(paired, None)
    assert any("too few cases" in line for line in lines)
    assert not any(line.startswith("Deterministic") and "CRPS" in line for line in lines)


def test_paired_comparison_orientation_and_interval():
    years = pd.Index(range(30))
    reference = pd.Series(np.linspace(10, 20, 30), index=years)
    better = reference - 2.0
    result = C.paired_comparison(better, reference, "crps")
    assert result.mean_improvement == pytest.approx(2.0)
    assert result.win_fraction == 1.0 and result.significant
    skill = C.paired_comparison(pd.Series(0.5, index=years), pd.Series(0.2, index=years), "mse_skill")
    assert skill.mean_improvement == pytest.approx(0.3)
    assert C.improvement("spread_skill", 1.1, 0.7) == pytest.approx(0.2)


def test_forecast_tables(results: Path):
    runs = C.forecast_runs(C.discover_runs(results))
    assert list(runs) == [C.OPEN_LOOP, C.SIS]
    summary = C.forecast_summary(runs)
    assert ("03-01", C.SIS) in summary.index
    assert "bss_weighted_2y" in summary.columns and "bss_unweighted_2y" in summary.columns
    skill = C.lead_skill_against_reference(runs)
    assert set(skill["method"]) == {C.SIS}
    assert (skill["skill_vs_reference"] > 0).mean() > 0.5
    assert C.bias_corrected_forecast_runs(runs) == {}
    assert C.bias_correction_effect(runs, ["volume_error_pct"]).empty


def test_bias_corrected_scores_are_used_when_present(tmp_path: Path):
    run_dir = tmp_path / "ross_esp_open_loop" / "20260101T000000Z"
    (run_dir / "evaluation" / "forecast").mkdir(parents=True)
    (run_dir / "evaluation" / "forecast_bc").mkdir()
    (run_dir / "provenance.json").write_text(json.dumps({"run_mode": "esp_open_loop"}))
    (run_dir / "evaluation" / "evaluation.json").write_text(
        json.dumps({"run_mode": "esp_open_loop", "bias_corrected": True})
    )
    raw = pd.DataFrame(
        {
            "init_time": pd.to_datetime(["2001-03-01", "2001-03-01", "2002-04-01"]),
            "init_month": ["03-01", "03-01", "04-01"],
            "volume_error_pct": [10.0, -8.0, 4.0],
            "crps_mean": [5.0, 6.0, 7.0],
        }
    )
    # Two March issues need distinct times for the pair key.
    raw.loc[1, "init_time"] = pd.Timestamp("2002-03-01")
    raw.to_csv(run_dir / "evaluation" / "forecast" / "scores_by_issue.csv", index=False)
    corrected = raw.copy()
    corrected["volume_error_pct"] = [1.0, -2.0, 4.0]
    corrected["crps_mean"] = [4.0, 5.0, 9.0]
    corrected.to_csv(run_dir / "evaluation" / "forecast_bc" / "scores_by_issue.csv", index=False)
    (run_dir / "evaluation" / "forecast_bc" / "summary.json").write_text(
        json.dumps(
            {
                "by_issue_month": {"03-01": {"n_forecasts": 2, "crpss_mean": 0.2}},
                "bias_correction": {"factor_range": [0.8, 1.2], "reference_run_dir": str(run_dir)},
            }
        )
    )

    runs = C.discover_runs(tmp_path)
    inventory = C.inventory(runs)
    assert bool(inventory.loc["ross_esp_open_loop", "bias_corrected"])
    corrected_runs = C.bias_corrected_forecast_runs(runs)
    assert list(corrected_runs) == [C.OPEN_LOOP]
    assert corrected_runs[C.OPEN_LOOP].forecast_summary["bias_correction"]["factor_range"] == [0.8, 1.2]
    effect = C.bias_correction_effect(runs, ["volume_error_pct", "crps_mean"])
    march = effect.set_index(["init_month", "metric"])
    # |10| and |-8| move to |1| and |-2|: mean gain in distance to zero is 7.5.
    assert march.loc[("03-01", "volume_error_pct"), "mean_improvement"] == pytest.approx(7.5)
    assert march.loc[("03-01", "volume_error_pct"), "n"] == 2
    # CRPS falls by 1 on both March issues.
    assert march.loc[("03-01", "crps_mean"), "mean_improvement"] == pytest.approx(1.0)
    # April CRPS rises, so the correction is worse.
    assert march.loc[("04-01", "crps_mean"), "mean_improvement"] == pytest.approx(-2.0)


# ---- figures ----------------------------------------------------------------


def test_climatology_reference_includes_every_method(results: Path):
    runs = C.discover_runs(results)
    entries = C.historic_entries(runs)
    historic = C.historic_scores(entries)
    table = C.paired_against_climatology(historic, ["crps", "mse_skill"], key="water_year")
    assert set(table["reference"]) == {C.CLIMATOLOGY}
    assert C.OPEN_LOOP in set(table["method"])
    skill = table.set_index(["method", "metric"]).loc[(C.OPEN_LOOP, "mse_skill"), "mean_improvement"]
    expected = historic.loc[historic["method"] == C.OPEN_LOOP, "mse_skill"].mean()
    assert skill == pytest.approx(expected)
    # A metric with no stored climatology benchmark is omitted.
    missing = C.paired_against_climatology(historic, ["peak_crps"], key="water_year")
    assert missing.empty

    forecast_runs = C.forecast_runs(runs)
    forecast = C.forecast_scores(forecast_runs)
    by_month = C.paired_against_climatology(
        forecast, ["crps_mean", "volume_crps", "peak_crps"], key="init_time", group="init_month"
    )
    assert set(by_month["reference"]) == {C.CLIMATOLOGY}
    assert C.OPEN_LOOP in set(by_month["method"])
    lead = C.lead_skill_against_climatology(forecast_runs)
    assert not lead.empty
    assert set(lead["method"]) == set(forecast_runs)
    # Synthetic issues are 1 March; 1 May is lead 61, and blocks are aligned to it.
    assert lead["lead_start"].min() == 61
    assert C.lead_days_until("03-01") == 61
    assert C.lead_days_until("04-01") == 30
    assert C.lead_days_until("05-01") == 0


def test_every_comparison_figure_renders(results: Path):
    runs = C.discover_runs(results)
    entries = C.historic_entries(runs)
    scores = C.historic_scores(entries)
    paired = C.paired_table(scores, ["crps", "mse_skill"], key="water_year")
    forecast_runs = C.forecast_runs(runs)
    forecast = C.forecast_scores(forecast_runs)
    summary = C.forecast_summary(forecast_runs)
    clim = C.paired_against_climatology(scores, ["crps", "mse_skill"], key="water_year")
    card = C.historic_summary(entries, metrics=[*C.HISTORIC_SUMMARY_METRICS, "crps_climatology"])
    figures = [
        V.plot_scorecard(card, ["kge", "crps", "crpss", "mse_skill"]),
        V.plot_paired_by_year(scores, "crps", C.CLIMATOLOGY, paired=clim),
        V.plot_paired_by_year(scores, "mse_skill", C.CLIMATOLOGY, paired=clim),
        V.plot_paired_by_year(scores, "crps", paired=paired),
        V.plot_score_distributions(scores, ["crpss", "peak_timing_error_days"]),
        V.plot_seasonal_profile(C.seasonal_error_profile(entries)),
        V.plot_water_year_comparison(entries, 2003),
        V.plot_pit_histograms(entries),
        V.plot_da_diagnostics({C.SIS: runs["ross_esp_sis"]}),
        V.plot_crpss_by_lead(forecast_runs),
        V.plot_lead_skill_vs_reference(C.lead_skill_against_reference(forecast_runs)),
        V.plot_lead_skill_vs_reference(C.lead_skill_against_climatology(forecast_runs), C.CLIMATOLOGY),
        V.plot_paired_scatter(forecast, "volume_crps", scale=1e-9),
        V.plot_paired_scatter(forecast, "volume_crps", C.CLIMATOLOGY, scale=1e-9, unit="volume CRPS (km³)"),
        V.plot_paired_scatter(forecast, "crps_mean", C.CLIMATOLOGY, unit="mean CRPS (m³/s)"),
        V.plot_volume_intervals(forecast, "03-01"),
        V.plot_forecast_fans(forecast_runs, "2003-03-01"),
        V.plot_rank_histograms(forecast_runs),
        V.plot_monthly_forecast_skill(summary, ["crpss_mean", "volume_crpss_mean"]),
        V.plot_forecast_pit(forecast_runs),
        V.plot_event_skill(summary),
    ]
    for figure in figures:
        assert isinstance(figure, Figure)
        figure.canvas.draw()
        matplotlib.pyplot.close(figure)


def test_paired_skill_is_a_ratio_of_means_with_a_paired_interval():
    import pandas as pd

    from snowda.evaluation import compare as Cm

    keys = pd.date_range("2000-03-01", periods=10, freq="12MS")
    reference = pd.Series(np.linspace(1.0, 10.0, 10), index=keys)
    run = 0.75 * reference
    result = Cm.paired_skill(run, reference, "volume_crps", method="SIS", reference="Open loop")
    assert result.skill == pytest.approx(0.25)
    assert result.ci_lower == pytest.approx(0.25) and result.ci_upper == pytest.approx(0.25)
    assert result.significant
    with pytest.raises(ValueError, match="error score"):
        Cm.paired_skill(run, reference, "crpss")
    scores = pd.concat(
        [
            pd.DataFrame({"method": "Open loop", "init_time": keys, "volume_crps": reference.values}),
            pd.DataFrame({"method": "SIS", "init_time": keys, "volume_crps": run.values}),
        ]
    )
    table = Cm.paired_skill_table(scores, ["volume_crps"], key="init_time")
    assert table.loc[0, "skill"] == pytest.approx(0.25)
