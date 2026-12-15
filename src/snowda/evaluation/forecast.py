"""Score the ESP forecasts of a run and tabulate them per issue date.

The monthly scores come from ``compute_esp_metrics``, unchanged. This module
adds one row per issue date, which is the unit a paired comparison between
two runs needs: with the same ``esp.seed``, issue dates and ``n_members``,
two runs use the same weather years for the same forecast member, so score
differences at one issue date come from the initial states and their weights.

An unresampled (SIS) issue keeps every particle and carries its likelihood
weight on each forecast member (``esp_sampling.WEIGHTING_LIKELIHOOD``). The
CRPS, median, mean and spread here use those weights. Resampled (SIR) and
open-loop issues have equally weighted members.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import xarray as xr

from snowda.adapters.scores import roc_auc, roc_diagram
from snowda.config.pysummada import StreamflowEvaluationConfig
from snowda.core.bias_correction import (
    DOY_RATIO_LOO,
    DoyBiasFactors,
    apply_doy_factors,
    loo_doy_ratio_factors,
)
from snowda.core.particle_filter import weighted_quantile_rows
from snowda.evaluation.ensemble_scores import (
    ABOVE_NORMAL,
    BELOW_NORMAL,
    DEFAULT_CATEGORY_QUANTILES,
    pit_histogram,
    weighted_pit,
)
from snowda.evaluation.historic import water_year_of
from snowda.evaluation.loaders import empirical_return_period_thresholds
from snowda.evaluation.weights import effective_weights
from snowda.io.esp_streamflow import (
    CLIMO_MEMBER_DIM,
    DEFAULT_RETURN_PERIODS,
    ENSEMBLE_DIM,
    EspPairedForecast,
    climatology_window_peaks,
    group_forecasts_by_init_month,
    load_esp_forecasts,
    member_weights,
    observational_climatology_ensemble,
    peak_over_horizon,
    read_return_period_thresholds,
    select_return_period_thresholds,
    volume_over_horizon,
)
from snowda.utils.logging import get_logger
from snowda.workflows.evaluate_esp_streamflow import (
    _score_crps_group,
    _score_peak_group,
    _score_volume_group,
    CATEGORICAL_PREDICTANDS,
    compute_esp_metrics,
    issue_rps_scores,
    ratio_of_means_skill,
    write_esp_evaluation_products,
)

log = get_logger(__name__)

# Scored for every run so forecast runs are comparable without extra settings.
FORECAST_DEFAULTS: dict[str, Any] = {
    "return_periods": DEFAULT_RETURN_PERIODS,
    "event_probability_threshold": 0.5,
    "exclude_verification_year": True,
    # Plain (ECDF) CRPS, not "fair": likelihood-weighted issues (SIS, and SIR
    # issues that were not resampled) can only be scored with the plain weighted
    # CRPS, and the fair estimator is systematically lower for a finite
    # ensemble. One estimator for every issue keeps runs comparable.
    "crps_method": "ecdf",
    # Plain Brier score for the same reason: the fair correction exists only
    # for equally weighted members.
    "fair_brier": False,
    "score_peak": True,
    "score_volume": True,
    "bootstrap_iterations": 100,
    "bootstrap_block_size": 2,
    "bootstrap_circular": True,
    "bootstrap_ci_level": 0.9,
    "bootstrap_seed": 0,
}


@dataclass(frozen=True)
class ForecastEvaluation:
    metrics: xr.Dataset
    by_issue: pd.DataFrame
    summary: dict[str, Any]
    forecasts: tuple[EspPairedForecast, ...]
    lead_scores: xr.Dataset
    obs: xr.DataArray
    thresholds: xr.DataArray
    # ROC curves: peak return-period events (init_month, return_period, ...)
    # and the outer volume categories (init_month, category, ...).
    roc_peak: xr.Dataset | None = None
    roc_volume: xr.Dataset | None = None
    # The observed climatology scored as a forecast on the same issues.
    climatology_by_issue: pd.DataFrame | None = None


def forecast_options(evaluation: StreamflowEvaluationConfig) -> dict[str, Any]:
    options = dict(FORECAST_DEFAULTS)
    options.update(dict(evaluation.forecast))
    options["return_periods"] = [float(t) for t in options["return_periods"]]
    return options


def _member_statistics(
    values: xr.DataArray, weights: np.ndarray | None
) -> dict[str, float]:
    """Median, mean, spread and 10/90 % quantiles of one value per member.

    ``weights`` are the likelihood weights of an unresampled issue, or
    ``None`` for equally weighted members. Quantiles follow
    ``weighted_quantile_rows``; the spread is the (weighted) standard deviation.
    """
    data = np.asarray(values.transpose(ENSEMBLE_DIM).values, dtype=float)
    empty = {"median": np.nan, "mean": np.nan, "spread": np.nan, "q10": np.nan, "q90": np.nan}
    finite = np.isfinite(data)
    if not finite.any():
        return empty
    weight_vector = (
        np.full(data.size, 1.0 / data.size) if weights is None else np.asarray(weights, float)
    )
    w = np.where(finite, weight_vector, 0.0)
    w = w / w.sum()
    mean = float(np.sum(w * np.where(finite, data, 0.0)))
    q10, median, q90 = weighted_quantile_rows(data[None, :], weight_vector, [0.1, 0.5, 0.9])[0]
    if weights is None:
        sample = data[finite]
        median = float(np.median(sample))
        spread = float(np.std(sample, ddof=1)) if sample.size > 1 else np.nan
    else:
        spread = float(np.sqrt(np.sum(w * np.where(finite, data - mean, 0.0) ** 2)))
    return {
        "median": float(median),
        "mean": mean,
        "spread": spread,
        "q10": float(q10),
        "q90": float(q90),
    }


def forecast_series(
    forecasts: Sequence[EspPairedForecast],
    quantiles: Sequence[float] = (0.10, 0.25, 0.50, 0.75, 0.90),
    lead_scores: xr.Dataset | None = None,
) -> xr.Dataset:
    """Forecast mean and quantiles for every issue, aligned on lead time.

    Dims ``(init_time, lead, quantile)``. Likelihood-weighted issues use their
    member weights. Shorter issues (May) are NaN past their last lead. This is
    what a comparison of forecast fans between runs needs without the traces.
    """
    ordered = sorted(forecasts, key=lambda item: pd.Timestamp(item.init_time))
    if not ordered:
        raise ValueError("No forecasts to tabulate.")
    n_lead = max(int(item.fcst.sizes["lead"]) for item in ordered)
    shape = (len(ordered), n_lead)
    obs = np.full(shape, np.nan)
    mean = np.full(shape, np.nan)
    bands = np.full(shape + (len(quantiles),), np.nan)
    valid = np.full(shape, np.datetime64("NaT"), dtype="datetime64[ns]")
    n_eff = np.full(len(ordered), np.nan)
    for i, forecast in enumerate(ordered):
        leads = np.asarray(forecast.fcst["lead"].values, dtype=int)
        keep = (leads >= 0) & (leads < n_lead)
        values = np.asarray(forecast.fcst.transpose("lead", ENSEMBLE_DIM).values, dtype=float)
        weights = member_weights(forecast.fcst)
        member_w = (
            np.full(values.shape[1], 1.0 / values.shape[1]) if weights is None else weights
        )
        n_eff[i] = 1.0 / np.sum(np.square(member_w / member_w.sum()))
        finite = np.isfinite(values)
        w = np.where(finite, member_w, 0.0)
        totals = w.sum(axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            row_mean = np.sum(np.where(finite, values, 0.0) * w, axis=1) / totals[:, 0]
        mean[i, leads[keep]] = row_mean[keep]
        bands[i, leads[keep]] = weighted_quantile_rows(values, member_w, quantiles)[keep]
        obs[i, leads[keep]] = np.asarray(forecast.obs.values, dtype=float)[keep]
        valid[i, leads[keep]] = pd.DatetimeIndex(forecast.valid_time.values)[keep].to_numpy()
    init = pd.DatetimeIndex([pd.Timestamp(item.init_time) for item in ordered])
    dataset = xr.Dataset(
        {
            "obs": (("init_time", "lead"), obs),
            "mean": (("init_time", "lead"), mean),
            "quantiles": (("init_time", "lead", "quantile"), bands),
            "valid_time": (("init_time", "lead"), valid),
            "n_eff": ("init_time", n_eff),
            "init_month": ("init_time", [item.init_month for item in ordered]),
        },
        coords={
            "init_time": init.to_numpy(),
            "lead": np.arange(n_lead),
            "quantile": list(quantiles),
        },
        attrs={
            "description": (
                "Daily ESP streamflow per issue: mean and quantiles (likelihood-"
                "weighted where the issue carries weights) with the paired observation."
            ),
        },
    )
    if lead_scores is not None:
        aligned = lead_scores.reindex(init_time=dataset["init_time"], lead=dataset["lead"])
        dataset["crps"] = aligned["crps"].transpose("init_time", "lead")
        if "crps_ref" in aligned:
            dataset["crps_ref"] = aligned["crps_ref"].transpose("init_time", "lead")
        dataset["crpss"] = aligned["crpss"].transpose("init_time", "lead")
        for name in ("rps", "rps_ref"):
            if name in aligned:
                dataset[name] = aligned[name].transpose("init_time", "lead")
    return dataset


def _event_columns(
    forecast: EspPairedForecast,
    fcst_peak: xr.DataArray,
    obs_peak: xr.DataArray,
    weights: np.ndarray | None,
    obs: xr.DataArray,
    thresholds: xr.DataArray | None,
    *,
    exclude_verification_year: bool,
) -> dict[str, float]:
    """Weighted peak-exceedance probability, outcome and climatological rate."""
    if thresholds is None:
        return {}
    peaks = np.asarray(fcst_peak.transpose(ENSEMBLE_DIM).values, dtype=float)
    finite = np.isfinite(peaks)
    if not finite.any():
        return {}
    w = np.full(peaks.size, 1.0) if weights is None else np.asarray(weights, float)
    w = np.where(finite, w, 0.0)
    w = w / w.sum()
    exclude = [int(pd.Timestamp(forecast.init_time).year)] if exclude_verification_year else []
    climatology = climatology_window_peaks(
        obs, forecast.init_time, int(forecast.fcst.sizes["lead"]), exclude_years=exclude
    ).values
    climatology = climatology[np.isfinite(climatology)]
    observed = float(obs_peak)
    out: dict[str, float] = {}
    for period in thresholds["return_period"].values:
        threshold = float(thresholds.sel(return_period=period))
        tag = f"{int(period)}y"
        out[f"p_exceed_{tag}"] = float(np.sum(w * (np.where(finite, peaks, -np.inf) >= threshold)))
        out[f"obs_exceed_{tag}"] = float(observed >= threshold) if np.isfinite(observed) else np.nan
        out[f"p_climatology_{tag}"] = (
            float(np.mean(climatology >= threshold)) if climatology.size else np.nan
        )
    return out


def weighted_pit_by_month(
    forecasts: Sequence[EspPairedForecast], bins: int = 10
) -> dict[str, list[float]]:
    """PIT histogram of daily flow per issue month, using member weights.

    Pooled over every lead and issue of the month. Unlike the rank histogram,
    this uses the likelihood weights of SIS issues, so it shows the
    calibration of the distribution the forecast actually issues.
    """
    pooled: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {}
    for forecast in forecasts:
        values = np.asarray(forecast.fcst.transpose("lead", ENSEMBLE_DIM).values, dtype=float)
        weights = member_weights(forecast.fcst)
        lower, upper = weighted_pit(
            values,
            effective_weights(values, weights),
            np.asarray(forecast.obs.values, dtype=float),
        )
        bucket = pooled.setdefault(forecast.init_month, ([], []))
        bucket[0].append(lower)
        bucket[1].append(upper)
    return {
        month: pit_histogram(np.concatenate(low), np.concatenate(high), bins).tolist()
        for month, (low, high) in sorted(pooled.items())
    }


def _brier_skill(rows: pd.DataFrame) -> dict[str, float]:
    """Brier skill of the weighted exceedance probabilities against climatology."""
    out: dict[str, float] = {}
    for column in [c for c in rows.columns if c.startswith("p_exceed_")]:
        tag = column[len("p_exceed_"):]
        frame = rows[[column, f"obs_exceed_{tag}", f"p_climatology_{tag}"]].dropna()
        if frame.empty:
            continue
        outcome = frame[f"obs_exceed_{tag}"]
        brier = float(np.mean((frame[column] - outcome) ** 2))
        reference = float(np.mean((frame[f"p_climatology_{tag}"] - outcome) ** 2))
        out[f"brier_{tag}"] = brier
        out[f"bss_weighted_{tag}"] = 1.0 - brier / reference if reference > 0 else float("nan")
        out[f"n_events_{tag}"] = int(outcome.sum())
    return out


def scores_by_issue(
    forecasts: Sequence[EspPairedForecast],
    obs: xr.DataArray,
    *,
    exclude_verification_year: bool,
    crps_method: str,
    water_year_start_month: int,
    thresholds: xr.DataArray | None = None,
    category_quantiles: Sequence[float] = DEFAULT_CATEGORY_QUANTILES,
) -> tuple[pd.DataFrame, xr.Dataset]:
    """One row per forecast issue date, and CRPS / CRPSS per issue and lead.

    The second result has dims ``(init_time, lead)``; it lets two runs be
    compared lead by lead on the issue dates they share.

    Each row carries the forecast CRPS and the climatology CRPS behind every
    skill score (``crps_mean`` / ``crps_ref_mean`` over the ``n_lead_scored``
    leads where both exist, ``volume_crps`` / ``volume_crps_ref``,
    ``peak_crps`` / ``peak_crps_ref``), so skill over any set of issues is a
    ratio of means. The per-issue CRPSS columns are diagnostics.

    With ``thresholds`` (``return_period`` coordinate), each row also holds,
    per return period ``T``: ``p_exceed_{T}y``, the (likelihood-weighted)
    probability that the peak over the horizon exceeds the threshold;
    ``obs_exceed_{T}y``, whether it did; and ``p_climatology_{T}y``, the
    fraction of other years whose observed peak in the same window did.

    Ranked probability scores use categories bounded by ``category_quantiles``
    (terciles by default) of the same climatologies as the CRPS skill:
    ``rps_mean`` / ``rps_ref_mean`` over the ``n_lead_rps`` daily leads where
    both exist, ``volume_rps`` / ``volume_rps_ref`` and ``peak_rps`` /
    ``peak_rps_ref``. ``{volume,peak}_p_{below,above}_normal`` and
    ``{volume,peak}_obs_{below,above}_normal`` are the probability and outcome
    of the lowest and highest category, from which the ROC is drawn.
    """
    rows: list[dict[str, Any]] = []
    lead_crps: list[xr.DataArray] = []
    lead_ref: list[xr.DataArray] = []
    lead_crpss: list[xr.DataArray] = []
    lead_rps: list[xr.DataArray] = []
    lead_rps_ref: list[xr.DataArray] = []
    for init_month, group in group_forecasts_by_init_month(forecasts).items():
        kwargs = {
            "exclude_verification_year": exclude_verification_year,
            "crps_method": crps_method,
        }
        crps, crps_ref, crpss = _score_crps_group(group, obs, **kwargs)
        lead_crps.append(crps)
        lead_ref.append(crps_ref)
        lead_crpss.append(crpss)
        paired = np.isfinite(crps) & np.isfinite(crps_ref)
        peak_crps, peak_ref, peak_crpss = _score_peak_group(group, obs, **kwargs)
        volume_crps, volume_ref, volume_crpss = _score_volume_group(group, obs, **kwargs)
        for forecast in group:
            init = pd.Timestamp(forecast.init_time)
            fcst_volume, obs_volume = volume_over_horizon(forecast.fcst, forecast.obs)
            fcst_peak, obs_peak = peak_over_horizon(forecast.fcst, forecast.obs)
            weights = member_weights(forecast.fcst)
            volume = _member_statistics(fcst_volume, weights)
            peak = _member_statistics(fcst_peak, weights)
            observed_volume = float(obs_volume)
            events = _event_columns(
                forecast, fcst_peak, obs_peak, weights, obs, thresholds,
                exclude_verification_year=exclude_verification_year,
            )
            categorical, rps_by_lead, rps_ref_by_lead = issue_rps_scores(
                forecast, obs, weights, category_quantiles,
                exclude_verification_year=exclude_verification_year,
            )
            lead_rps.append(rps_by_lead)
            lead_rps_ref.append(rps_ref_by_lead)
            rows.append(
                events | categorical | {
                    "init_time": init,
                    "init_month": init_month,
                    "water_year": int(
                        water_year_of(pd.DatetimeIndex([init]), water_year_start_month)[0]
                    ),
                    "n_members": forecast.n_members,
                    "weighting": "likelihood" if weights is not None else "equal",
                    "n_eff": (
                        float(1.0 / np.sum(np.square(weights)))
                        if weights is not None
                        else float(forecast.n_members)
                    ),
                    "n_lead": int(forecast.fcst.sizes["lead"]),
                    "n_lead_scored": int(paired.sel(init_time=init).sum()),
                    "crps_mean": float(
                        crps.where(paired).sel(init_time=init).mean("lead", skipna=True)
                    ),
                    "crps_ref_mean": float(
                        crps_ref.where(paired).sel(init_time=init).mean("lead", skipna=True)
                    ),
                    "crpss_mean": float(
                        ratio_of_means_skill(
                            crps.sel(init_time=init), crps_ref.sel(init_time=init), "lead"
                        )
                    ),
                    "volume_obs": observed_volume,
                    "volume_median": volume["median"],
                    "volume_mean": volume["mean"],
                    "volume_spread": volume["spread"],
                    "volume_q10": volume["q10"],
                    "volume_q90": volume["q90"],
                    "volume_error_pct": (
                        100.0 * (volume["median"] - observed_volume) / observed_volume
                        if np.isfinite(observed_volume) and observed_volume > 0
                        else np.nan
                    ),
                    "volume_crps": float(volume_crps.sel(init_time=init)),
                    "volume_crps_ref": float(volume_ref.sel(init_time=init)),
                    "volume_crpss": float(volume_crpss.sel(init_time=init)),
                    "peak_obs": float(obs_peak),
                    "peak_median": peak["median"],
                    "peak_q10": peak["q10"],
                    "peak_q90": peak["q90"],
                    "peak_crps": float(peak_crps.sel(init_time=init)),
                    "peak_crps_ref": float(peak_ref.sel(init_time=init)),
                    "peak_crpss": float(peak_crpss.sel(init_time=init)),
                }
            )
    table = pd.DataFrame(rows)
    lead_scores = xr.Dataset(
        {
            "crps": xr.concat(lead_crps, dim="init_time", join="outer"),
            "crps_ref": xr.concat(lead_ref, dim="init_time", join="outer"),
            "crpss": xr.concat(lead_crpss, dim="init_time", join="outer"),
            "rps": xr.concat(lead_rps, dim="init_time", join="outer"),
            "rps_ref": xr.concat(lead_rps_ref, dim="init_time", join="outer"),
        }
    ).sortby("init_time")
    if not table.empty:
        table = table.sort_values(["init_month", "init_time"]).reset_index(drop=True)
    return table, lead_scores


def climatology_forecasts(
    forecasts: Sequence[EspPairedForecast],
    obs: xr.DataArray,
    *,
    exclude_verification_year: bool,
) -> list[EspPairedForecast]:
    """The observational climatology issued as an ESP forecast on each issue date.

    Each member is the observed flow on the forecast's valid days in another
    year (the verification year left out), exactly the reference ensemble of
    the CRPS skill. Scoring these with ``scores_by_issue`` gives climatology a
    value for every per-issue score, so runs can be compared with it as with
    another run.
    """
    out = []
    for forecast in forecasts:
        exclude = (
            [int(pd.Timestamp(forecast.init_time).year)] if exclude_verification_year else []
        )
        climo = observational_climatology_ensemble(
            obs, forecast.valid_time, exclude_years=exclude
        ).rename({CLIMO_MEMBER_DIM: ENSEMBLE_DIM})
        climo = climo.assign_coords(
            {ENSEMBLE_DIM: [str(year) for year in climo[ENSEMBLE_DIM].values]}
        ).assign_coords(valid_time=forecast.valid_time)
        dims = [dim for dim in forecast.fcst.dims if dim in climo.dims]
        climo = climo.transpose(*dims, ...)
        climo.attrs = {
            **forecast.fcst.attrs,
            "long_name": "observational streamflow climatology issued as a forecast",
        }
        out.append(dataclasses.replace(forecast, fcst=climo, source_files=()))
    return out


def ratio_of_means(
    rows: pd.DataFrame, score: str, reference: str, weight: str | None = None
) -> tuple[float, float, float]:
    """Mean score, mean reference score and ``1 - mean / mean_ref`` over ``rows``.

    Only rows where both scores are finite count. ``weight`` names a column of
    case counts (such as ``n_lead_scored``) when each row is itself a mean.
    """
    if score not in rows or reference not in rows:
        return float("nan"), float("nan"), float("nan")
    columns = [score, reference] + ([weight] if weight and weight in rows else [])
    frame = rows[columns].replace([np.inf, -np.inf], np.nan).dropna()
    if frame.empty:
        return float("nan"), float("nan"), float("nan")
    w = frame[weight].to_numpy(float) if len(columns) == 3 else np.ones(len(frame))
    if not np.sum(w) > 0:
        return float("nan"), float("nan"), float("nan")
    mean = float(np.average(frame[score], weights=w))
    mean_ref = float(np.average(frame[reference], weights=w))
    skill = 1.0 - mean / mean_ref if mean_ref > 0 else float("nan")
    return mean, mean_ref, skill


def _peak_event_roc(rows: pd.DataFrame) -> dict[str, float]:
    """ROC area of the weighted peak-exceedance probabilities, per return period."""
    out: dict[str, float] = {}
    for column in [c for c in rows.columns if c.startswith("p_exceed_")]:
        tag = column[len("p_exceed_"):]
        out[f"roc_auc_{tag}"] = roc_auc(rows[column], rows[f"obs_exceed_{tag}"])
    return out


def peak_event_roc(metrics: xr.Dataset) -> xr.Dataset | None:
    """ROC curves of the peak return-period events, per issue month.

    Uses ``event_probability`` (member-weighted) and ``event_observed`` from
    ``compute_esp_metrics``. Dims ``(init_month, return_period,
    probability_threshold)``; ``AUC`` is NaN where the event never occurred.
    """
    if "event_probability" not in metrics or "event_observed" not in metrics:
        return None
    roc = roc_diagram(
        metrics["event_probability"], metrics["event_observed"], reduce_dims="init_time"
    )
    roc.attrs["event"] = "peak over the forecast horizon exceeds the return-period threshold"
    return roc


def volume_category_roc(by_issue: pd.DataFrame, prefix: str = "volume") -> xr.Dataset | None:
    """ROC curves of the lowest and highest category of ``prefix``, per issue month.

    Dims ``(init_month, category, probability_threshold)``. With the default
    terciles the categories are below and above normal.
    """
    events = (BELOW_NORMAL, ABOVE_NORMAL)
    columns = [f"{prefix}_{kind}_{event}" for event in events for kind in ("p", "obs")]
    if by_issue.empty or any(column not in by_issue for column in columns):
        return None
    months = []
    for init_month, rows in by_issue.groupby("init_month"):
        init = pd.DatetimeIndex(rows["init_time"])
        probability = xr.DataArray(
            np.stack([rows[f"{prefix}_p_{e}"].to_numpy(float) for e in events]),
            dims=("category", "init_time"),
            coords={"category": list(events), "init_time": init},
        )
        observed = xr.DataArray(
            np.stack([rows[f"{prefix}_obs_{e}"].to_numpy(float) for e in events]),
            dims=("category", "init_time"),
            coords={"category": list(events), "init_time": init},
        )
        roc = roc_diagram(probability, observed, reduce_dims="init_time")
        months.append(roc.expand_dims(init_month=[str(init_month)]))
    roc = xr.concat(months, dim="init_month", join="outer")
    roc.attrs["event"] = f"{prefix} over the forecast horizon in the outer climatological category"
    return roc


def summarise_by_issue_month(by_issue: pd.DataFrame) -> dict[str, Any]:
    """Mean scores and volume-forecast statistics for each issue month.

    Skill scores are ratios of means over the month's issues (``ratio_of_means``),
    not means of per-issue skill. ``rpss_mean`` and ``{volume,peak}_rpss_mean``
    are the ranked probability skill against climatology; ``roc_auc_*`` are
    ROC areas of the outer categories and of the peak return-period events.
    """
    out: dict[str, Any] = {}
    for init_month, rows in by_issue.groupby("init_month"):
        volumes = rows[["volume_obs", "volume_median", "volume_spread"]].dropna()
        correlation = float("nan")
        spread_skill = float("nan")
        if len(volumes) >= 3 and volumes[["volume_obs", "volume_median"]].std().min() > 0:
            correlation = float(
                np.corrcoef(volumes["volume_obs"], volumes["volume_median"])[0, 1]
            )
            error = volumes["volume_median"] - volumes["volume_obs"]
            rmse = float(np.sqrt(np.mean(error**2)))
            if rmse > 0:
                spread_skill = float(
                    np.sqrt(np.mean(volumes["volume_spread"] ** 2)) / rmse
                )
        crps_mean, crps_ref_mean, crpss_mean = ratio_of_means(
            rows, "crps_mean", "crps_ref_mean", "n_lead_scored"
        )
        volume_crps, volume_crps_ref, volume_crpss = ratio_of_means(
            rows, "volume_crps", "volume_crps_ref"
        )
        peak_crps, peak_crps_ref, peak_crpss = ratio_of_means(
            rows, "peak_crps", "peak_crps_ref"
        )
        rps_mean, rps_ref_mean, rpss_mean = ratio_of_means(
            rows, "rps_mean", "rps_ref_mean", "n_lead_rps"
        )
        categorical: dict[str, float] = {
            "rps_mean": rps_mean,
            "rps_ref_mean": rps_ref_mean,
            "rpss_mean": rpss_mean,
        }
        for prefix in CATEGORICAL_PREDICTANDS:
            rps, rps_ref, rpss = ratio_of_means(rows, f"{prefix}_rps", f"{prefix}_rps_ref")
            categorical[f"{prefix}_rps_mean"] = rps
            categorical[f"{prefix}_rps_ref_mean"] = rps_ref
            categorical[f"{prefix}_rpss_mean"] = rpss
            for event in (BELOW_NORMAL, ABOVE_NORMAL):
                p_col, o_col = f"{prefix}_p_{event}", f"{prefix}_obs_{event}"
                if p_col in rows and o_col in rows:
                    categorical[f"{prefix}_roc_auc_{event}"] = roc_auc(rows[p_col], rows[o_col])
        out[str(init_month)] = {
            "n_forecasts": int(len(rows)),
            "crps_mean": crps_mean,
            "crps_ref_mean": crps_ref_mean,
            "crpss_mean": crpss_mean,
            "volume_crps_mean": volume_crps,
            "volume_crps_ref_mean": volume_crps_ref,
            "volume_crpss_mean": volume_crpss,
            "volume_bias_pct": float(rows["volume_error_pct"].mean()),
            "volume_mean_abs_error_pct": float(rows["volume_error_pct"].abs().mean()),
            "volume_correlation": correlation,
            "volume_spread_skill": spread_skill,
            "peak_crps_mean": peak_crps,
            "peak_crps_ref_mean": peak_crps_ref,
            "peak_crpss_mean": peak_crpss,
        } | categorical | _brier_skill(rows) | _peak_event_roc(rows)
    return out


def bias_correct_forecasts(
    forecasts: Sequence[EspPairedForecast],
    factors: DoyBiasFactors,
    water_year_start_month: int,
) -> list[EspPairedForecast]:
    """Each forecast scaled by the day-of-year factors that leave out its water year.

    Every member of one issue gets the same factor on one valid day, so ranks,
    member weights and the paired observations are unchanged.
    """
    corrected = []
    for forecast in forecasts:
        issue = pd.DatetimeIndex([forecast.init_time])
        year = int(water_year_of(issue, water_year_start_month)[0])
        if year not in factors.factors.index:
            raise KeyError(f"No bias-correction factors for water year {year}.")
        fcst = forecast.fcst.transpose("lead", ...)
        values = apply_doy_factors(
            fcst.values, pd.DatetimeIndex(forecast.valid_time.values), factors.for_year(year)
        )
        scaled = fcst.copy(data=values).transpose(*forecast.fcst.dims)
        scaled.attrs = dict(forecast.fcst.attrs)
        scaled.attrs["bias_correction"] = f"{DOY_RATIO_LOO} (left out water year {year})"
        corrected.append(dataclasses.replace(forecast, fcst=scaled))
    return corrected


def fit_bias_factors(
    reference_flow: pd.DataFrame,
    observed: pd.Series,
    evaluation: StreamflowEvaluationConfig,
    target_years: Sequence[int],
) -> DoyBiasFactors:
    """Leave-one-water-year-out factors from a historic simulation and observations.

    ``reference_flow`` is ``(time, member)`` routed historic flow and
    ``observed`` the observations on the same index and unit (as returned by
    ``pair_historic``). The simulated climatology is the member mean.
    """
    settings = evaluation.bias_correction
    if settings is None:
        raise ValueError("The evaluation config has no `bias_correction` section.")
    times = pd.DatetimeIndex(reference_flow.index)
    sim = pd.Series(reference_flow.mean(axis=1, skipna=True).to_numpy(dtype=float), index=times)
    obs = pd.Series(observed.reindex(times).to_numpy(dtype=float), index=times)
    return loo_doy_ratio_factors(
        obs,
        sim,
        water_year_of(times, evaluation.water_year_start_month),
        target_years,
        window_days=settings.window_days,
        min_years=settings.min_years,
        factor_bounds=settings.factor_bounds,
        sim_floor=settings.sim_floor,
    )


def bias_factors_dataset(factors: DoyBiasFactors, units: str, reference: str) -> xr.Dataset:
    """The factors and smoothed climatologies as a CF-style dataset."""

    def variable(frame: pd.DataFrame, long_name: str, unit: str) -> xr.DataArray:
        return xr.DataArray(
            frame.to_numpy(),
            dims=("water_year", "doy"),
            attrs={"long_name": long_name, "units": unit},
        )

    dataset = xr.Dataset(
        {
            "factor": variable(
                factors.factors, "multiplicative bias-correction factor (obs / sim)", "1"
            ),
            "obs_climatology": variable(
                factors.obs_climatology, "smoothed observed day-of-year mean flow", units
            ),
            "sim_climatology": variable(
                factors.sim_climatology, "smoothed simulated day-of-year mean flow", units
            ),
            "n_years": variable(factors.n_years, "years in the climatology", "1"),
        },
        coords={
            "water_year": np.asarray(factors.factors.index, dtype=int),
            "doy": np.asarray(factors.factors.columns, dtype=int),
        },
        attrs={
            "method": DOY_RATIO_LOO,
            "description": (
                "Leave-one-water-year-out day-of-year ratio of observed to simulated "
                "climatology, each smoothed by a centred circular rolling mean "
                "(Sturtevant et al. 2026, section 2.2.4). Row Y leaves water year Y out."
            ),
            "reference_run_dir": reference,
            "window_days": factors.window_days,
            "min_years": factors.min_years,
            "factor_bounds": "none" if factors.factor_bounds is None else str(list(factors.factor_bounds)),
            "sim_floor": "none" if factors.sim_floor is None else factors.sim_floor,
            "calendar_note": "29 February shares doy 59 with 28 February",
        },
    )
    dataset["doy"].attrs = {"long_name": "day of year on a 365-day calendar"}
    return dataset


def evaluate_forecasts(
    run_dir: str | Path,
    evaluation: StreamflowEvaluationConfig,
    output_dir: str | Path,
) -> ForecastEvaluation:
    """Score every ESP issue of ``run_dir`` and write the products to ``output_dir``."""
    forecasts, obs = load_esp_forecasts(
        run_dir,
        evaluation.obs_csv,
        variable=evaluation.variable,
        resample=evaluation.resample,
        seg=evaluation.seg,
        reach_id=evaluation.reach_id,
        date_col=evaluation.date_col,
        flow_col=evaluation.flow_col,
    )
    return score_forecasts(forecasts, obs, evaluation, output_dir)


def score_forecasts(
    forecasts: Sequence[EspPairedForecast],
    obs: xr.DataArray,
    evaluation: StreamflowEvaluationConfig,
    output_dir: str | Path,
) -> ForecastEvaluation:
    """Score paired forecasts (raw or post-processed) and write the products."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    options = forecast_options(evaluation)
    forecasts = list(forecasts)
    if evaluation.thresholds_csv is not None:
        thresholds = read_return_period_thresholds(evaluation.thresholds_csv)
    else:
        thresholds = empirical_return_period_thresholds(obs, options["return_periods"])
        log.info(
            "No `evaluation.thresholds_csv`; using empirical return-period "
            "thresholds from the observed annual maxima."
        )
    metrics = compute_esp_metrics(
        forecasts, obs, thresholds, **options,
        category_quantiles=evaluation.category_quantiles,
    )
    metrics.attrs["thresholds_source"] = str(thresholds.attrs.get("source", ""))
    write_esp_evaluation_products(metrics, out_dir)
    by_issue, lead_scores = scores_by_issue(
        forecasts,
        obs,
        exclude_verification_year=bool(options["exclude_verification_year"]),
        crps_method=str(options["crps_method"]),
        water_year_start_month=evaluation.water_year_start_month,
        thresholds=select_return_period_thresholds(thresholds, options["return_periods"]),
        category_quantiles=evaluation.category_quantiles,
    )
    climatology, _ = scores_by_issue(
        climatology_forecasts(
            forecasts,
            obs,
            exclude_verification_year=bool(options["exclude_verification_year"]),
        ),
        obs,
        exclude_verification_year=bool(options["exclude_verification_year"]),
        crps_method=str(options["crps_method"]),
        water_year_start_month=evaluation.water_year_start_month,
        thresholds=select_return_period_thresholds(thresholds, options["return_periods"]),
        category_quantiles=evaluation.category_quantiles,
    )
    summary = {
        "n_forecasts": int(len(by_issue)),
        "n_members": int(max((f.n_members for f in forecasts), default=0)),
        "ensemble_dim": ENSEMBLE_DIM,
        "crps_method": str(options["crps_method"]),
        "skill_reference": "observational streamflow climatology",
        "skill_aggregation": "ratio_of_means",
        "thresholds_source": metrics.attrs["thresholds_source"],
        "by_issue_month": summarise_by_issue_month(by_issue),
        # The same scores for the observational climatology issued as a forecast.
        "climatology_by_issue_month": summarise_by_issue_month(climatology),
        "pit_histogram_by_issue_month": weighted_pit_by_month(forecasts),
        "category_quantiles": list(evaluation.category_quantiles),
        "rps": (
            "ranked probability score over categories bounded by category_quantiles "
            "of the observational climatology (same day for daily flow, same window "
            "for volume and peak); rpss is a ratio of means against that climatology"
        ),
        "roc": (
            "roc_auc_<T>y: ROC area of the weighted peak-exceedance probability; "
            "<volume|peak>_roc_auc_<below|above>_normal: ROC area of the outer categories"
        ),
        "event_scores": (
            "bss_weighted_<T>y: Brier skill of the likelihood-weighted probability that "
            "the peak over the horizon exceeds the T-year threshold, against the "
            "observed rate in the same window of other years (plain Brier, no fair correction)."
        ),
    }
    return ForecastEvaluation(
        metrics=metrics,
        by_issue=by_issue,
        summary=summary,
        forecasts=tuple(forecasts),
        lead_scores=lead_scores,
        obs=obs,
        thresholds=thresholds,
        roc_peak=peak_event_roc(metrics),
        roc_volume=volume_category_roc(by_issue),
        climatology_by_issue=climatology,
    )
