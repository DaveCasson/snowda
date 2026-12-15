"""Evaluate a finished run directory into ``<run_dir>/evaluation``.

Layout written::

    evaluation/
      evaluation.json                    what was scored, with which settings
      historic/scores_by_water_year.csv  one row per water year, window, estimate
                                         (``climatology`` is one of the estimates)
      historic/summary.json              pooled scores per estimate and window
      historic/series.nc                 daily obs, means, quantile bands, weights
      historic/figures/wy_<year>.png     one figure per water year
      forecast/scores_by_issue.csv       one row per forecast issue date
      forecast/climatology_by_issue.csv  the same, for observed climatology
      forecast/summary.json              scores per issue month
      forecast/metrics.nc, metrics.json  lead-time, threshold and rank scores
      forecast/roc_peak.nc               ROC curves, peak return-period events
      forecast/roc_volume.nc             ROC curves, below/above-normal volume
      forecast/series.nc                 per-issue forecast mean and quantiles
      forecast_bc/...                    the same, for bias-corrected traces
      forecast_bc/bc_factors.nc          leave-one-out day-of-year factors
      swe/series.nc                      daily ensemble (and weighted) SWE
      da/updates.csv                     filter diagnostics per assimilation date

``historic`` is written for every run mode. ``forecast`` is written for the
ESP modes and ``da`` for the assimilating ones.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import math
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from snowda.config.pysummada import PysummadaConfig, load_pysummada_config
from snowda.config.run_dir import git_commit_hash, utc_timestamp
from snowda.config.run_modes import (
    ASSIMILATION_MODES,
    FORECAST_MODES,
    run_mode_from_provenance,
)
from snowda.evaluation import figures
from snowda.evaluation.da import update_diagnostics
from snowda.evaluation.forecast import (
    ForecastEvaluation,
    bias_correct_forecasts,
    bias_factors_dataset,
    evaluate_forecasts,
    fit_bias_factors,
    forecast_series,
    score_forecasts,
)
from snowda.evaluation.historic import water_year_of
from snowda.evaluation.historic import evaluate_historic
from snowda.evaluation.loaders import (
    load_historic_flow,
    load_observations,
    load_weight_updates,
    pair_historic,
    read_json,
)
from snowda.evaluation.swe import swe_series
from snowda.evaluation.weights import filter_weight_timeline
from snowda.io.da_traces import _historic_mizuroute_files
from snowda.io.esp_streamflow import discover_esp_mizuroute_outputs
from snowda.io.streamflow import _canonical_streamflow_unit
from snowda.utils.logging import get_logger

log = get_logger(__name__)

EVALUATION_DIRNAME = "evaluation"


def _plain(value: Any) -> Any:
    """JSON-ready copy: paths and times as text, NaN and infinity as null."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _plain(dataclasses.asdict(value))
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_plain(item) for item in value]
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, (Path, pd.Timestamp, datetime, np.datetime64)):
        return str(value)
    return value


def _write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_plain(payload), indent=2) + "\n", encoding="utf-8")
    return path


def _resolve_config(run_dir: Path, cfg: Optional[PysummadaConfig]) -> PysummadaConfig:
    if cfg is not None:
        return cfg
    config_path = read_json(run_dir / "provenance.json").get("config_path")
    if not config_path or not Path(str(config_path)).is_file():
        raise FileNotFoundError(
            f"Cannot find the config for {run_dir}: provenance.json names "
            f"{config_path!r}. Pass the run's YAML config."
        )
    return load_pysummada_config(str(config_path))


def _resolve_run_mode(
    run_dir: Path, cfg: PysummadaConfig, run_mode: Optional[str]
) -> Optional[str]:
    return (
        run_mode
        or run_mode_from_provenance(read_json(run_dir / "provenance.json"))
        or cfg.run_mode
    )


def _evaluate_historic(
    run_dir: Path, cfg: PysummadaConfig, out_dir: Path, updates
) -> tuple[Any, list[str]]:
    evaluation = cfg.evaluation
    flow = load_historic_flow(run_dir, evaluation)
    frame, observed, units, record = pair_historic(
        flow, load_observations(evaluation), evaluation
    )
    weights = None
    if updates is not None and frame.shape[1] > 1:
        weights = filter_weight_timeline(
            updates.weights,
            pd.DatetimeIndex(frame.index),
            resampled=updates.resampled.to_numpy(),
            season_start_month=cfg.season_start_month,
        )
    result = evaluate_historic(
        frame, observed, evaluation, weights=weights, units=units, climatology_obs=record
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    result.by_water_year.to_csv(out_dir / "scores_by_water_year.csv", index=False)
    _write_json(out_dir / "summary.json", result.summary)
    result.series.to_netcdf(out_dir / "series.nc", engine="scipy")
    return result, [
        "historic/scores_by_water_year.csv",
        "historic/summary.json",
        "historic/series.nc",
    ]


def _evaluate_forecast(
    run_dir: Path, cfg: PysummadaConfig, out_dir: Path
) -> tuple[ForecastEvaluation, list[str]]:
    result = evaluate_forecasts(run_dir, cfg.evaluation, out_dir)
    _write_forecast_products(result, out_dir)
    roc = _write_forecast_products(result, out_dir)
    return result, [
        "forecast/scores_by_issue.csv",
        "forecast/summary.json",
        "forecast/series.nc",
        "forecast/metrics.nc",
        "forecast/metrics.json",
    ] + [f"forecast/{name}" for name in roc]


def _write_forecast_products(result: ForecastEvaluation, out_dir: Path) -> list[str]:
    """Write the per-issue table, summary, series and ROC curves; return ROC file names."""
    result.by_issue.to_csv(out_dir / "scores_by_issue.csv", index=False)
    if result.climatology_by_issue is not None:
        result.climatology_by_issue.to_csv(out_dir / "climatology_by_issue.csv", index=False)
    _write_json(out_dir / "summary.json", result.summary)
    forecast_series(result.forecasts, lead_scores=result.lead_scores).to_netcdf(
        out_dir / "series.nc", engine="scipy"
    )
    written = ["climatology_by_issue.csv"] if result.climatology_by_issue is not None else []
    for name, roc in (("roc_peak.nc", result.roc_peak), ("roc_volume.nc", result.roc_volume)):
        if roc is None:
            continue
        roc = roc.copy()
        if "init_month" in roc.coords:
            roc = roc.assign_coords(init_month=roc["init_month"].astype(str))
        if "category" in roc.coords:
            roc = roc.assign_coords(category=roc["category"].astype(str))
        # The last decision threshold is +inf (the curve's origin); keep it finite on disk.
        roc = roc.assign_coords(
            probability_threshold=np.nan_to_num(
                roc["probability_threshold"].values, posinf=np.finfo(float).max
            )
        )
        roc.to_netcdf(out_dir / name, engine="scipy")
        written.append(name)
    return written


def _finished(run: Path, current: Optional[Path]) -> bool:
    """A run folder whose model run is complete: it has been evaluated, or is being now."""
    if current is not None and run.resolve() == current.resolve():
        return True
    return (run / EVALUATION_DIRNAME / "evaluation.json").is_file()


def resolve_reference_run_dir(path: Path, current: Optional[Path] = None) -> Path:
    """``path`` itself, or its newest finished run folder with routed historic output.

    A run folder counts as finished once its ``evaluation/evaluation.json`` is
    written, so a reference run still in progress (comparison runs submitted
    together) is never used half-written. ``current`` is the run being
    evaluated, which counts as finished: an open-loop run is its own reference.
    """
    if _historic_mizuroute_files(path):
        return path
    runs = sorted(
        (
            child
            for child in path.iterdir()
            if child.is_dir() and _historic_mizuroute_files(child) and _finished(child, current)
        ),
        key=lambda child: child.name,
    ) if path.is_dir() else []
    if not runs:
        raise FileNotFoundError(
            f"No finished run with routed historic streamflow in {path} "
            "(`evaluation.bias_correction.reference_run_dir`). Run the reference "
            "first, then score this run again with "
            "`python -m snowda.workflows.evaluate_run <run_dir>`."
        )
    log.info("Bias-correction reference: newest finished run folder %s", runs[-1])
    return runs[-1]


def _evaluate_forecast_bc(
    run_dir: Path,
    cfg: PysummadaConfig,
    out_dir: Path,
    raw: ForecastEvaluation,
    *,
    assimilating: bool,
) -> tuple[ForecastEvaluation, Any, list[str]]:
    """Score the forecasts again after the leave-one-out day-of-year correction."""
    evaluation = cfg.evaluation
    settings = evaluation.bias_correction
    if settings.reference_run_dir is None:
        reference = run_dir
        if assimilating:
            log.warning(
                "Bias correction fitted on this run's own historic flow. After a SIR "
                "resample that is not an open loop; set "
                "`evaluation.bias_correction.reference_run_dir` to the open-loop run."
            )
    else:
        reference = resolve_reference_run_dir(Path(settings.reference_run_dir), run_dir)
    frame, observed, units, _ = pair_historic(
        load_historic_flow(reference, evaluation), load_observations(evaluation), evaluation
    )
    units = _canonical_streamflow_unit(units) or units
    forecast_units = {str(f.fcst.attrs.get("units", units)) for f in raw.forecasts}
    canonical_forecast = {_canonical_streamflow_unit(unit) or unit for unit in forecast_units}
    if canonical_forecast - {units}:
        raise ValueError(
            f"Reference flow is in {units} but forecasts are in {sorted(forecast_units)}."
        )
    for forecast in raw.forecasts:
        forecast.fcst.attrs["units"] = units
    issues = pd.DatetimeIndex([f.init_time for f in raw.forecasts])
    years = sorted({int(y) for y in water_year_of(issues, evaluation.water_year_start_month)})
    factors = fit_bias_factors(frame, observed, evaluation, years)
    corrected = bias_correct_forecasts(raw.forecasts, factors, evaluation.water_year_start_month)
    result = score_forecasts(corrected, raw.obs, evaluation, out_dir)
    result.summary["bias_correction"] = {
        "method": settings.method,
        "reference_run_dir": str(reference),
        "window_days": settings.window_days,
        "min_years": settings.min_years,
        "factor_bounds": settings.factor_bounds,
        "sim_floor": settings.sim_floor,
        "factor_range": [
            float(factors.factors.to_numpy().min()),
            float(factors.factors.to_numpy().max()),
        ],
    }
    roc = _write_forecast_products(result, out_dir)
    bias_factors_dataset(factors, units, str(reference)).to_netcdf(
        out_dir / "bc_factors.nc", engine="scipy"
    )
    log.info(
        "Bias-corrected forecasts scored into %s (factors %.3g to %.3g)",
        out_dir,
        *result.summary["bias_correction"]["factor_range"],
    )
    return result, factors, [
        "forecast_bc/scores_by_issue.csv",
        "forecast_bc/summary.json",
        "forecast_bc/series.nc",
        "forecast_bc/metrics.nc",
        "forecast_bc/metrics.json",
        "forecast_bc/bc_factors.nc",
    ] + [f"forecast_bc/{name}" for name in roc]


def _load_swe(run_dir: Path, cfg: PysummadaConfig):
    """Member SWE traces, or ``None`` when not wanted or not readable."""
    if not (cfg.evaluation.swe or (cfg.evaluation.figures and cfg.evaluation.figures_swe)):
        return None
    try:
        from snowda.io.da_traces import load_da_swe

        return load_da_swe(run_dir)
    except Exception as exc:  # SWE is optional: a multi-HRU or missing SUMMA output
        log.warning("SWE skipped: %s", exc)
        return None


def _write_swe(historic, swe, out_dir: Path) -> list[str]:
    weights = None
    if "weights" in historic.series:
        weights = historic.series["weights"].to_pandas()
    try:
        dataset = swe_series(swe, weights=weights)
    except Exception as exc:
        log.warning("SWE series skipped: %s", exc)
        return []
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset.to_netcdf(out_dir / "series.nc", engine="scipy")
    return ["swe/series.nc"]


def _write_figures(
    run_dir: Path,
    cfg: PysummadaConfig,
    out_dir: Path,
    historic,
    forecast: Optional[ForecastEvaluation],
    updates,
    swe=None,
    forecast_bc=None,
) -> list[str]:
    written: list[Path] = []
    if not cfg.evaluation.figures_swe:
        swe = None
    if historic is not None:
        figure_dir = out_dir / "historic" / "figures"
        written.extend(
            figures.write_water_year_figures(
                historic.series,
                historic.by_water_year,
                figure_dir,
                forecasts=forecast.forecasts if forecast is not None else (),
                update_dates=list(updates.weights.index) if updates is not None else (),
                swe=swe,
                title=cfg.case_name,
            )
        )
        if not historic.by_water_year.empty:
            written.append(
                figures.save_figure(
                    figures.plot_scores_by_water_year(historic.by_water_year),
                    figure_dir / "scores_by_water_year.png",
                )
            )
        written.append(
            figures.save_figure(
                figures.plot_pit_histograms(historic.summary),
                figure_dir / "pit_histogram.png",
            )
        )
    if forecast is not None and not forecast.by_issue.empty:
        written.append(
            figures.save_figure(
                figures.plot_forecast_scores(forecast.by_issue),
                out_dir / "forecast" / "figures" / "volume_scores.png",
            )
        )
        written.extend(figures.write_roc_figures(forecast, out_dir / "forecast" / "figures"))
    if forecast is not None and forecast_bc is not None:
        corrected, factors = forecast_bc
        figure_dir = out_dir / "forecast_bc" / "figures"
        if not corrected.by_issue.empty:
            written.append(
                figures.save_figure(
                    figures.plot_forecast_scores(corrected.by_issue),
                    figure_dir / "volume_scores.png",
                )
            )
            written.append(
                figures.save_figure(
                    figures.plot_bias_correction_skill(forecast.by_issue, corrected.by_issue),
                    figure_dir / "raw_vs_bc_scores.png",
                )
            )
        written.extend(figures.write_roc_figures(corrected, figure_dir))
        written.extend(
            figures.write_bias_correction_figures(
                forecast.forecasts,
                corrected.forecasts,
                factors,
                cfg.evaluation.water_year_start_month,
                figure_dir,
                title=cfg.case_name,
            )
        )
    return [str(path.relative_to(out_dir)) for path in written if path is not None]


def evaluate_run(
    run_dir: str | Path,
    cfg: Optional[PysummadaConfig] = None,
    *,
    run_mode: Optional[str] = None,
) -> dict[str, Any]:
    """Score a finished run and write ``<run_dir>/evaluation``.

    ``cfg`` defaults to the config named in the run's ``provenance.json``.
    ``run_mode`` defaults to the mode recorded there. Returns the contents of
    ``evaluation/evaluation.json``.
    """
    root = Path(run_dir)
    cfg = _resolve_config(root, cfg)
    if cfg.evaluation is None:
        raise ValueError("The config has no `evaluation` section.")
    mode = _resolve_run_mode(root, cfg, run_mode)
    out_dir = root / EVALUATION_DIRNAME
    out_dir.mkdir(parents=True, exist_ok=True)
    log.info("Evaluating %s (run_mode %s) into %s", root, mode, out_dir)

    updates = load_weight_updates(root)
    if updates is not None and mode is not None and mode not in ASSIMILATION_MODES:
        log.warning("Run mode %s has particle weights in %s; they are used.", mode, root)
    outputs: list[str] = []

    historic, written = _evaluate_historic(root, cfg, out_dir / "historic", updates)
    outputs.extend(written)

    forecast = None
    forecast_bc = None
    bias_correction_skipped = None
    has_forecasts = bool(discover_esp_mizuroute_outputs(root))
    if mode in FORECAST_MODES and not has_forecasts:
        raise FileNotFoundError(f"Run mode {mode} but no ESP mizuRoute traces in {root}.")
    if has_forecasts:
        forecast, written = _evaluate_forecast(root, cfg, out_dir / "forecast")
        outputs.extend(written)
        if cfg.evaluation.bias_correction is not None:
            try:
                forecast_bc, bc_factors, written = _evaluate_forecast_bc(
                    root,
                    cfg,
                    out_dir / "forecast_bc",
                    forecast,
                    assimilating=updates is not None,
                )
            except FileNotFoundError as exc:
                # The reference run may not have finished yet; the raw scores stand.
                log.warning("Bias-corrected forecasts skipped: %s", exc)
                bias_correction_skipped = str(exc)
            else:
                forecast_bc = (forecast_bc, bc_factors)
                outputs.extend(written)

    if updates is not None:
        (out_dir / "da").mkdir(parents=True, exist_ok=True)
        update_diagnostics(root, updates).to_csv(out_dir / "da" / "updates.csv", index=False)
        outputs.append("da/updates.csv")

    swe = _load_swe(root, cfg)
    if swe is not None and cfg.evaluation.swe:
        outputs.extend(_write_swe(historic, swe, out_dir / "swe"))

    if cfg.evaluation.figures:
        outputs.extend(
            _write_figures(
                root, cfg, out_dir, historic, forecast, updates, swe=swe, forecast_bc=forecast_bc
            )
        )

    record = {
        "timestamp_utc": utc_timestamp(),
        "git_commit": git_commit_hash(Path(__file__).resolve().parents[3]),
        "run_dir": str(root),
        "run_mode": mode,
        "case_name": cfg.case_name,
        "num_ens": cfg.num_ens,
        "pf_scheme": cfg.pf_scheme if updates is not None else None,
        "season_start_month": cfg.season_start_month,
        "evaluation": cfg.evaluation,
        "primary_estimate": historic.summary["primary_estimate"],
        "n_water_years": int(historic.by_water_year["water_year"].nunique())
        if not historic.by_water_year.empty
        else 0,
        "n_forecasts": int(len(forecast.by_issue)) if forecast is not None else 0,
        "bias_corrected": forecast_bc is not None,
        "bias_correction_skipped": bias_correction_skipped,
        "outputs": outputs,
    }
    _write_json(out_dir / "evaluation.json", record)
    # A successful evaluation replaces any earlier failure record.
    (out_dir / "FAILED.txt").unlink(missing_ok=True)
    log.info("Evaluation complete: %s", out_dir)
    return _plain(record)


def evaluate_run_safely(
    run_dir: str | Path,
    cfg: PysummadaConfig,
    *,
    run_mode: Optional[str],
    run_log: Optional[logging.Logger] = None,
) -> Optional[dict[str, Any]]:
    """Evaluate at the end of a workflow without risking the run.

    A run without an ``evaluation`` section is skipped. A scoring error is
    logged and recorded in ``evaluation/FAILED.txt``; the model output is kept
    and can be scored again with ``python -m snowda.workflows.evaluate_run``.
    """
    logger = run_log or log
    if cfg.evaluation is None:
        logger.info("No `evaluation` section; skipping automatic evaluation.")
        return None
    failed = Path(run_dir) / EVALUATION_DIRNAME / "FAILED.txt"
    try:
        record = evaluate_run(run_dir, cfg, run_mode=run_mode)
    except Exception as exc:
        logger.exception("Automatic evaluation failed; the run output is intact.")
        failed.parent.mkdir(parents=True, exist_ok=True)
        failed.write_text(f"{type(exc).__name__}: {exc}\n", encoding="utf-8")
        return None
    failed.unlink(missing_ok=True)
    return record
