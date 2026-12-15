"""Evaluate ESP streamflow ensembles against gauge observations."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import scores
import xarray as xr

from snowda.adapters.scores import (
    block_bootstrap,
    brier_score,
    brier_score_for_ensemble,
    crps_for_ensemble,
    false_alarm_ratio,
    probability_of_detection,
    rank_histogram,
    roc_auc,
    skill_score,
)
from snowda.config.loader import load_config
from snowda.config.pysummada import _load_category_quantiles
from snowda.config.run_dir import (
    git_commit_hash,
    make_run_dir,
    run_name_from_config,
    utc_timestamp,
)
from snowda.core.particle_filter import weighted_crps
from snowda.io.esp_streamflow import (
    CLIMO_MEMBER_DIM,
    DEFAULT_RETURN_PERIODS,
    ENSEMBLE_DIM,
    VOLUME_UNIT,
    EspPairedForecast,
    climatology_window_peaks,
    climatology_window_volumes,
    group_forecasts_by_init_month,
    load_esp_forecasts,
    member_weights,
    observational_climatology_ensemble,
    peak_over_horizon,
    read_return_period_thresholds,
    select_return_period_thresholds,
    volume_over_horizon,
)
from snowda.io.streamflow import DEFAULT_RESAMPLE
from snowda.utils.logging import configure_logging, get_logger
from snowda.workflows.evaluate_streamflow import (
    _json_safe,
    _normalize_output_dir,
    _require_absolute_input,
    _write_eval_netcdf,
)

log = get_logger(__name__)

DEFAULT_BOOTSTRAP_ITERATIONS = 100
DEFAULT_BOOTSTRAP_BLOCK_SIZE = 2
DEFAULT_BOOTSTRAP_CI_LEVEL = 0.9
DEFAULT_BOOTSTRAP_SEED = 0
VOLUME_DEFINITION = "sum of paired daily mean discharge times 86400 s, in m3"
VOLUME_SKILL_REFERENCE = "observational water volume on the same calendar days"
# Plain (ECDF) CRPS for every ensemble, forecast and climatology alike. A
# likelihood-weighted (SIS) issue can only be scored with the plain weighted
# estimator, and the fair estimator is systematically lower for a finite
# ensemble, so mixing the two would bias comparisons between runs.
ESP_CRPS_METHOD = "ecdf"
# Skill scores are ``1 - mean(score) / mean(score_ref)`` over the forecasts
# pooled (Murphy 1988; Wilks 2019), not the mean of per-forecast skill.
SKILL_AGGREGATION = "ratio_of_means"
# Ranked probability score categories: terciles of the observed climatology.
DEFAULT_CATEGORY_QUANTILES = (1.0 / 3.0, 2.0 / 3.0)
# The outer categories, whose forecast probabilities enter the ROC.
CATEGORY_EVENTS = ("below_normal", "above_normal")


def _exclude_years_for_forecast(
    forecast: EspPairedForecast,
    exclude_verification_year: bool,
) -> list[int]:
    if exclude_verification_year:
        return [int(pd.Timestamp(forecast.init_time).year)]
    return []


def _event_probability(
    values: xr.DataArray,
    threshold: float,
    dim: str,
    weights: xr.DataArray | None = None,
) -> xr.DataArray:
    """Probability that a member reaches ``threshold``, over finite members.

    ``weights`` (same dims as ``values``) are member weights, such as the
    likelihood weights of an SIS issue; ``None`` weights members equally.
    A ratio that rounds a ulp outside ``[0, 1]`` is clipped back into that range.
    """
    finite = np.isfinite(values)
    w = xr.ones_like(values, dtype=float) if weights is None else weights.astype(float)
    w = w.where(finite & np.isfinite(w), 0.0)
    hits = (values >= threshold) & finite
    total = w.sum(dim=dim)
    with np.errstate(invalid="ignore", divide="ignore"):
        probability = (w * hits).sum(dim=dim) / total
    return probability.where(total > 0).clip(min=0.0, max=1.0)


def _binary_from_probability(
    probability: xr.DataArray,
    event_probability_threshold: float,
) -> xr.DataArray:
    return xr.where(
        np.isfinite(probability),
        (probability >= event_probability_threshold).astype(np.int64),
        np.nan,
    )


def _binary_obs_event(obs_peak: xr.DataArray, threshold: float) -> xr.DataArray:
    return xr.where(
        np.isfinite(obs_peak), (obs_peak >= threshold).astype(np.int64), np.nan
    )


def _finite_ensemble(values: xr.DataArray, dim: str) -> xr.DataArray:
    """Drop ensemble members whose scalar predictand is missing."""
    if dim not in values.dims:
        return values
    mask = np.isfinite(np.asarray(values.values, dtype=float))
    return values.isel({dim: mask})


def _require_plain_crps_for_weights(crps_method: str) -> None:
    if crps_method != ESP_CRPS_METHOD:
        raise ValueError(
            f"crps_method={crps_method!r} cannot score a likelihood-weighted ensemble: "
            f"only the plain weighted CRPS exists for unequal weights. Use "
            f"crps_method={ESP_CRPS_METHOD!r} so every issue and the climatology "
            "are scored with the same estimator."
        )


def _scalar_ensemble_crps(
    ensemble: xr.DataArray,
    observation: xr.DataArray,
    *,
    member_dim: str,
    crps_method: str,
) -> xr.DataArray:
    """One CRPS for a scalar ensemble. NaN when the observation or ensemble is empty."""
    obs_values = np.ravel(np.asarray(observation.values, dtype=float))
    obs_value = float(obs_values[0]) if obs_values.size == 1 else np.nan
    weights = member_weights(ensemble)
    if weights is not None:
        _require_plain_crps_for_weights(crps_method)
        if not np.isfinite(obs_value):
            return xr.DataArray(np.nan)
        score = weighted_crps(
            np.asarray(ensemble.transpose(..., member_dim).values, dtype=float),
            weights,
            np.asarray([obs_value]),
        )
        return xr.DataArray(float(score[0]))
    members = _finite_ensemble(ensemble, member_dim)
    if int(members.sizes.get(member_dim, 0)) == 0 or not np.isfinite(obs_value):
        return xr.DataArray(np.nan)
    return crps_for_ensemble(
        members,
        xr.DataArray(obs_value),
        ensemble_member_dim=member_dim,
        method=crps_method,
    ).astype(float)


def _ensemble_crps(
    ensemble: xr.DataArray,
    observation: xr.DataArray,
    *,
    member_dim: str,
    crps_method: str,
    preserve_dims: str | Sequence[str] | None = None,
) -> xr.DataArray:
    """CRPS of an ensemble, using its likelihood weights when it carries them."""
    weights = member_weights(ensemble)
    if weights is None:
        return crps_for_ensemble(
            ensemble,
            observation,
            ensemble_member_dim=member_dim,
            method=crps_method,
            preserve_dims=preserve_dims,
        )
    _require_plain_crps_for_weights(crps_method)
    other = [dim for dim in ensemble.dims if dim != member_dim]
    ordered = ensemble.transpose(*other, member_dim)
    observed = np.asarray(observation.values, dtype=float)
    scores = weighted_crps(
        np.asarray(ordered.values, dtype=float).reshape(-1, ordered.sizes[member_dim]),
        weights,
        observed.reshape(-1),
    )
    return xr.DataArray(
        scores.reshape([ordered.sizes[dim] for dim in other]),
        dims=other,
        coords={dim: ordered[dim] for dim in other},
    )


def _score_only(score: xr.DataArray) -> xr.DataArray:
    """The array with only its dimension coordinates.

    The likelihood-weighted CRPS path returns no auxiliary coordinates, while
    ``scores`` keeps ``seg`` and ``valid_time``. An SIR run mixes resampled
    (equal) and unresampled (likelihood) issues in one month, so the two must
    agree before they are combined along ``init_time``.
    """
    return score.reset_coords(drop=True)


def _paired_valid(
    score: xr.DataArray, score_ref: xr.DataArray
) -> tuple[xr.DataArray, xr.DataArray]:
    """Both arrays masked to the cases where both are finite."""
    score, score_ref = xr.align(score, score_ref, join="inner")
    valid = np.isfinite(score) & np.isfinite(score_ref)
    return score.where(valid), score_ref.where(valid)


def ratio_of_means_skill(
    score: xr.DataArray,
    score_ref: xr.DataArray,
    dims: str | Sequence[str],
) -> xr.DataArray:
    """``1 - mean(score) / mean(score_ref)`` over ``dims``, on paired cases.

    Only cases where both scores are finite enter either mean. The result is
    NaN where the mean reference score is not positive. This is the standard
    skill score of a verification set; the mean of per-case skill weights
    each case by ``1 / score_ref`` and is not used.
    """
    reduce = [dims] if isinstance(dims, str) else list(dims)
    score, score_ref = _paired_valid(score, score_ref)
    reduce = [dim for dim in reduce if dim in score.dims]
    mean_score = score.mean(reduce, skipna=True)
    mean_ref = score_ref.mean(reduce, skipna=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        skill = 1.0 - mean_score / mean_ref
    return skill.where(np.isfinite(mean_ref) & (mean_ref > 0))


def _score_crps_group(
    forecasts: Sequence[EspPairedForecast],
    obs: xr.DataArray,
    *,
    exclude_verification_year: bool,
    crps_method: str,
) -> tuple[xr.DataArray, xr.DataArray, xr.DataArray]:
    """Daily CRPS, climatology CRPS and CRPSS for each forecast and lead.

    The per-forecast CRPSS is a diagnostic. Aggregate skill comes from the
    first two with ``ratio_of_means_skill``.
    """
    crps_items: list[xr.DataArray] = []
    ref_items: list[xr.DataArray] = []
    crpss_items: list[xr.DataArray] = []
    for forecast in forecasts:
        exclude = _exclude_years_for_forecast(forecast, exclude_verification_year)
        climo = observational_climatology_ensemble(
            obs,
            forecast.valid_time,
            exclude_years=exclude,
        )
        crps = _ensemble_crps(
            forecast.fcst,
            forecast.obs,
            member_dim=ENSEMBLE_DIM,
            crps_method=crps_method,
            preserve_dims="lead",
        )
        crps_ref = crps_for_ensemble(
            climo,
            forecast.obs,
            ensemble_member_dim=CLIMO_MEMBER_DIM,
            method=crps_method,
            preserve_dims="lead",
        )
        crpss = skill_score(crps, crps_ref)
        init = pd.Timestamp(forecast.init_time)
        crps_items.append(_score_only(crps).expand_dims(init_time=[init]))
        ref_items.append(_score_only(crps_ref).expand_dims(init_time=[init]))
        crpss_items.append(_score_only(crpss).expand_dims(init_time=[init]))
    crps_by_init = xr.concat(crps_items, dim="init_time", join="outer").rename("crps")
    ref_by_init = xr.concat(ref_items, dim="init_time", join="outer").rename(
        "crps_ref"
    )
    crpss_by_init = xr.concat(crpss_items, dim="init_time", join="outer").rename(
        "crpss"
    )
    return crps_by_init, ref_by_init, crpss_by_init


def _stack_peaks(
    forecasts: Sequence[EspPairedForecast],
    obs: xr.DataArray,
    *,
    exclude_verification_year: bool,
) -> tuple[xr.DataArray, xr.DataArray, xr.DataArray, xr.DataArray, bool]:
    """Peaks over the horizon for every forecast, with member weights.

    Returns forecast peaks, observed peaks, climatology peaks, member weights
    (``(init_time, member)``, equal for unweighted issues, zero for absent
    members) and whether any issue carries unequal likelihood weights.
    """
    fcst_items: list[xr.DataArray] = []
    obs_items: list[xr.DataArray] = []
    climo_items: list[xr.DataArray] = []
    weight_items: list[xr.DataArray] = []
    any_weighted = False
    for forecast in forecasts:
        fcst_peak, obs_peak = peak_over_horizon(forecast.fcst, forecast.obs)
        climo_peak = climatology_window_peaks(
            obs,
            forecast.init_time,
            int(forecast.fcst.sizes["lead"]),
            exclude_years=_exclude_years_for_forecast(
                forecast, exclude_verification_year
            ),
        )
        init = pd.Timestamp(forecast.init_time)
        weights = member_weights(forecast.fcst)
        any_weighted = any_weighted or weights is not None
        n_member = int(fcst_peak.sizes[ENSEMBLE_DIM])
        weight = xr.DataArray(
            np.full(n_member, 1.0 / n_member) if weights is None else weights,
            dims=(ENSEMBLE_DIM,),
            coords={ENSEMBLE_DIM: fcst_peak[ENSEMBLE_DIM].values}
            if ENSEMBLE_DIM in fcst_peak.coords
            else None,
        )
        # Likelihood-weighted issues carry a ``weight`` coordinate that equally
        # weighted (resampled) issues of an SIR run do not; drop it to stack.
        fcst_items.append(_score_only(fcst_peak).expand_dims(init_time=[init]))
        obs_items.append(_score_only(obs_peak).expand_dims(init_time=[init]))
        climo_items.append(_score_only(climo_peak).expand_dims(init_time=[init]))
        weight_items.append(weight.expand_dims(init_time=[init]))
    fcst_peak = xr.concat(fcst_items, dim="init_time", join="outer")
    obs_peak = xr.concat(obs_items, dim="init_time", join="outer")
    climo_peak = xr.concat(climo_items, dim="init_time", join="outer")
    weight = xr.concat(weight_items, dim="init_time", join="outer").fillna(0.0)
    return fcst_peak, obs_peak, climo_peak, weight, any_weighted


def _score_peak_group(
    forecasts: Sequence[EspPairedForecast],
    obs: xr.DataArray,
    *,
    exclude_verification_year: bool,
    crps_method: str,
) -> tuple[xr.DataArray, xr.DataArray, xr.DataArray]:
    """Peak-flow CRPS, climatology CRPS and CRPSS for each forecast.

    The predictand is the maximum streamflow over the forecast horizon. The
    reference ensemble is the maximum observed streamflow in that same calendar
    window of each other year. The per-forecast CRPSS ``1 - CRPS / CRPS_ref``
    is a diagnostic; aggregate skill is ``ratio_of_means_skill``.
    """
    crps_items: list[xr.DataArray] = []
    ref_items: list[xr.DataArray] = []
    crpss_items: list[xr.DataArray] = []
    for forecast in forecasts:
        fcst_peak, obs_peak = peak_over_horizon(forecast.fcst, forecast.obs)
        climo_peak = climatology_window_peaks(
            obs,
            forecast.init_time,
            int(forecast.fcst.sizes["lead"]),
            exclude_years=_exclude_years_for_forecast(
                forecast, exclude_verification_year
            ),
        )
        crps = _scalar_ensemble_crps(
            fcst_peak,
            obs_peak,
            member_dim=ENSEMBLE_DIM,
            crps_method=crps_method,
        )
        crps_ref = _scalar_ensemble_crps(
            climo_peak,
            obs_peak,
            member_dim=CLIMO_MEMBER_DIM,
            crps_method=crps_method,
        )
        crpss = skill_score(crps, crps_ref)
        init = pd.Timestamp(forecast.init_time)
        crps_items.append(_score_only(crps).expand_dims(init_time=[init]))
        ref_items.append(_score_only(crps_ref).expand_dims(init_time=[init]))
        crpss_items.append(_score_only(crpss).expand_dims(init_time=[init]))
    peak_crps = xr.concat(crps_items, dim="init_time", join="outer").rename("peak_crps")
    peak_ref = xr.concat(ref_items, dim="init_time", join="outer").rename(
        "peak_crps_ref"
    )
    peak_crpss = xr.concat(crpss_items, dim="init_time", join="outer").rename(
        "peak_crpss"
    )
    peak_crps.attrs["long_name"] = "CRPS of peak streamflow over the forecast horizon"
    peak_crps.attrs["units"] = str(obs.attrs.get("units", "m3 s-1"))
    peak_crpss.attrs["long_name"] = (
        "CRPSS of peak streamflow versus observational peak climatology, per forecast"
    )
    peak_crpss.attrs["units"] = "1"
    peak_ref.attrs["long_name"] = "CRPS of the observational peak climatology"
    peak_ref.attrs["units"] = peak_crps.attrs["units"]
    return peak_crps, peak_ref, peak_crpss


def _score_volume_group(
    forecasts: Sequence[EspPairedForecast],
    obs: xr.DataArray,
    *,
    exclude_verification_year: bool,
    crps_method: str,
) -> tuple[xr.DataArray, xr.DataArray, xr.DataArray]:
    """Water-volume CRPS, climatology CRPS and CRPSS for each forecast.

    The predictand is the total volume over the paired forecast days. The
    reference ensemble is the observed volume on those same calendar days in
    each other year. The per-forecast CRPSS is a diagnostic; aggregate skill
    is ``ratio_of_means_skill``.
    """
    crps_items: list[xr.DataArray] = []
    ref_items: list[xr.DataArray] = []
    crpss_items: list[xr.DataArray] = []
    for forecast in forecasts:
        fcst_volume, obs_volume = volume_over_horizon(forecast.fcst, forecast.obs)
        climo_volume = climatology_window_volumes(
            obs,
            forecast.valid_time,
            exclude_years=_exclude_years_for_forecast(
                forecast, exclude_verification_year
            ),
        )
        crps = _scalar_ensemble_crps(
            fcst_volume,
            obs_volume,
            member_dim=ENSEMBLE_DIM,
            crps_method=crps_method,
        )
        crps_ref = _scalar_ensemble_crps(
            climo_volume,
            obs_volume,
            member_dim=CLIMO_MEMBER_DIM,
            crps_method=crps_method,
        )
        crpss = skill_score(crps, crps_ref)
        init = pd.Timestamp(forecast.init_time)
        crps_items.append(_score_only(crps).expand_dims(init_time=[init]))
        ref_items.append(_score_only(crps_ref).expand_dims(init_time=[init]))
        crpss_items.append(_score_only(crpss).expand_dims(init_time=[init]))
    volume_crps = xr.concat(crps_items, dim="init_time", join="outer").rename(
        "volume_crps"
    )
    volume_ref = xr.concat(ref_items, dim="init_time", join="outer").rename(
        "volume_crps_ref"
    )
    volume_crpss = xr.concat(crpss_items, dim="init_time", join="outer").rename(
        "volume_crpss"
    )
    volume_crps.attrs["long_name"] = "CRPS of water volume over the forecast horizon"
    volume_crps.attrs["units"] = VOLUME_UNIT
    volume_crpss.attrs["long_name"] = (
        "CRPSS of water volume versus observational volume climatology, per forecast"
    )
    volume_crpss.attrs["units"] = "1"
    volume_ref.attrs["long_name"] = "CRPS of the observational volume climatology"
    volume_ref.attrs["units"] = VOLUME_UNIT
    return volume_crps, volume_ref, volume_crpss


CATEGORICAL_PREDICTANDS = ("volume", "peak")


def categorical_scores(
    values: np.ndarray,
    weights: np.ndarray | None,
    observed: np.ndarray,
    reference: np.ndarray,
    quantiles: Sequence[float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Forecast and climatology RPS, forecast CDF and observed CDF for each row.

    ``values`` is ``(row, member)`` and ``reference`` ``(row, climo_year)``;
    the category boundaries are quantiles of ``reference``, so the
    climatology issues (about) equal category probabilities.
    """
    # Imported here: importing snowda.evaluation at module load would cycle
    # back through snowda.evaluation.forecast, which imports this module.
    from snowda.evaluation.ensemble_scores import (
        category_edges,
        observed_cumulative,
        ranked_probability_score,
        weighted_cumulative_probabilities,
    )
    from snowda.evaluation.weights import effective_weights

    edges = category_edges(reference, quantiles)
    obs_cdf = observed_cumulative(observed, edges)
    cdf = weighted_cumulative_probabilities(values, effective_weights(values, weights), edges)
    ref_cdf = weighted_cumulative_probabilities(
        reference, effective_weights(reference, None), edges
    )
    return (
        ranked_probability_score(cdf, obs_cdf),
        ranked_probability_score(ref_cdf, obs_cdf),
        cdf,
        obs_cdf,
    )


def issue_rps_scores(
    forecast: EspPairedForecast,
    obs: xr.DataArray,
    weights: np.ndarray | None,
    quantiles: Sequence[float],
    *,
    exclude_verification_year: bool,
) -> tuple[dict[str, float], xr.DataArray, xr.DataArray]:
    """RPS columns of one issue, and its daily RPS and climatology RPS by lead.

    Daily flow is put in categories of the observed flow on the same calendar
    day in other years; volume and peak in categories of the observed volume
    and peak over the same calendar window in other years. These are the
    climatologies the CRPS skill uses. The columns also carry the forecast
    probability and outcome of the lowest and highest volume and peak
    categories, the inputs to the ROC.
    """
    from snowda.evaluation.ensemble_scores import outer_category_events

    exclude = _exclude_years_for_forecast(forecast, exclude_verification_year)
    values = np.asarray(forecast.fcst.transpose("lead", ENSEMBLE_DIM).values, dtype=float)
    climo = observational_climatology_ensemble(
        obs, forecast.valid_time, exclude_years=exclude
    )
    daily_rps, daily_ref, _, _ = categorical_scores(
        values,
        weights,
        np.asarray(forecast.obs.values, dtype=float),
        np.asarray(climo.transpose(..., CLIMO_MEMBER_DIM).values, dtype=float),
        quantiles,
    )
    paired = np.isfinite(daily_rps) & np.isfinite(daily_ref)
    lead = forecast.fcst["lead"].values
    out: dict[str, float] = {
        "n_lead_rps": int(paired.sum()),
        "rps_mean": float(np.mean(daily_rps[paired])) if paired.any() else np.nan,
        "rps_ref_mean": float(np.mean(daily_ref[paired])) if paired.any() else np.nan,
    }
    out["rpss_mean"] = (
        1.0 - out["rps_mean"] / out["rps_ref_mean"]
        if paired.any() and out["rps_ref_mean"] > 0
        else np.nan
    )
    fcst_volume, obs_volume = volume_over_horizon(forecast.fcst, forecast.obs)
    fcst_peak, obs_peak = peak_over_horizon(forecast.fcst, forecast.obs)
    horizon = {
        "volume": (
            fcst_volume,
            obs_volume,
            climatology_window_volumes(obs, forecast.valid_time, exclude_years=exclude),
        ),
        "peak": (
            fcst_peak,
            obs_peak,
            climatology_window_peaks(
                obs, forecast.init_time, int(forecast.fcst.sizes["lead"]), exclude_years=exclude
            ),
        ),
    }
    for prefix in CATEGORICAL_PREDICTANDS:
        member_values, observed, reference = horizon[prefix]
        rps, rps_ref, cdf, obs_cdf = categorical_scores(
            np.asarray(member_values.transpose(ENSEMBLE_DIM).values, dtype=float)[None, :],
            weights,
            np.atleast_1d(np.asarray(observed, dtype=float)),
            np.asarray(reference.values, dtype=float)[None, :],
            quantiles,
        )
        out[f"{prefix}_rps"] = float(rps[0])
        out[f"{prefix}_rps_ref"] = float(rps_ref[0])
        out[f"{prefix}_rpss"] = (
            1.0 - float(rps[0]) / float(rps_ref[0])
            if np.isfinite(rps[0]) and np.isfinite(rps_ref[0]) and rps_ref[0] > 0
            else np.nan
        )
        for event, (probability, outcome) in outer_category_events(cdf, obs_cdf).items():
            out[f"{prefix}_p_{event}"] = float(probability[0])
            out[f"{prefix}_obs_{event}"] = float(outcome[0])
    init = pd.Timestamp(forecast.init_time)
    by_lead = [
        xr.DataArray(score, dims=("lead",), coords={"lead": lead}).expand_dims(init_time=[init])
        for score in (daily_rps, daily_ref)
    ]
    return out, by_lead[0], by_lead[1]


def _score_rps_group(
    forecasts: Sequence[EspPairedForecast],
    obs: xr.DataArray,
    quantiles: Sequence[float],
    *,
    exclude_verification_year: bool,
) -> tuple[xr.DataArray, xr.DataArray, pd.DataFrame]:
    """Daily RPS and climatology RPS by issue and lead, and each issue's columns.

    The columns are those of ``issue_rps_scores``: volume and peak RPS and
    the outer-category probabilities and outcomes, indexed by issue time.
    """
    rps_items: list[xr.DataArray] = []
    ref_items: list[xr.DataArray] = []
    rows: dict[pd.Timestamp, dict[str, float]] = {}
    for forecast in forecasts:
        columns, rps, rps_ref = issue_rps_scores(
            forecast,
            obs,
            member_weights(forecast.fcst),
            quantiles,
            exclude_verification_year=exclude_verification_year,
        )
        rps_items.append(rps)
        ref_items.append(rps_ref)
        rows[pd.Timestamp(forecast.init_time)] = columns
    rps_by_init = xr.concat(rps_items, dim="init_time", join="outer").rename("rps")
    ref_by_init = xr.concat(ref_items, dim="init_time", join="outer").rename("rps_ref")
    issues = pd.DataFrame.from_dict(rows, orient="index")
    issues.index.name = "init_time"
    return rps_by_init, ref_by_init, issues


def _category_roc_auc(issues: pd.DataFrame, prefix: str) -> xr.DataArray:
    """ROC area of the outer categories of ``prefix``, pooled over the issues."""
    areas = [
        roc_auc(
            issues[f"{prefix}_p_{event}"].to_numpy(dtype=float),
            issues[f"{prefix}_obs_{event}"].to_numpy(dtype=float),
        )
        if f"{prefix}_p_{event}" in issues
        else np.nan
        for event in CATEGORY_EVENTS
    ]
    out = xr.DataArray(
        np.asarray(areas, dtype=float),
        dims=("category",),
        coords={"category": list(CATEGORY_EVENTS)},
        name=f"{prefix}_roc_auc",
    )
    out.attrs["long_name"] = (
        f"ROC area of the forecast probability of the lowest and highest {prefix} category"
    )
    out.attrs["units"] = "1"
    return out


def _return_period_roc_auc(threshold_ds: xr.Dataset) -> xr.DataArray:
    """ROC area of the peak-over-horizon exceedance of each return period."""
    probability = threshold_ds["event_probability"]
    observed = threshold_ds["event_observed"]
    areas = [
        roc_auc(
            np.ravel(probability.sel(return_period=period).values),
            np.ravel(observed.sel(return_period=period).values),
        )
        for period in probability["return_period"].values
    ]
    out = xr.DataArray(
        np.asarray(areas, dtype=float),
        dims=("return_period",),
        coords={"return_period": probability["return_period"].values},
        name="roc_auc",
    )
    out.attrs["long_name"] = "ROC area of the peak-over-horizon return-period event"
    out.attrs["units"] = "1"
    return out


def _inits_with_a_score(
    scores: xr.DataArray, dim: str, reference: xr.DataArray | None = None
) -> tuple[xr.DataArray, xr.DataArray | None]:
    """Initializations with a finite score (and reference), in chronological order."""
    if dim not in scores.dims:
        return scores, reference
    finite = np.isfinite(scores)
    if reference is not None:
        scores, reference = _paired_valid(scores, reference)
        finite = np.isfinite(scores)
    other = [name for name in scores.dims if name != dim]
    keep = finite.any(dim=other) if other else finite
    picked = scores.sel({dim: keep}).sortby(dim)
    if reference is None:
        return picked, None
    return picked, reference.sel({dim: keep}).sortby(dim)


def _nan_reduced(scores: xr.DataArray, reduce_dims: Sequence[str]) -> xr.DataArray:
    keep_dims = [name for name in scores.dims if name not in set(reduce_dims)]
    if not keep_dims:
        return xr.DataArray(np.nan)
    coords = {name: scores[name] for name in keep_dims}
    shape = [int(scores.sizes[name]) for name in keep_dims]
    return xr.DataArray(
        np.full(shape, np.nan, dtype=float), dims=keep_dims, coords=coords
    )


def _drop_quantile(bounds: xr.DataArray) -> xr.DataArray:
    if "quantile" in bounds.coords:
        bounds = bounds.reset_coords("quantile", drop=True)
    if "quantile" in bounds.dims:
        bounds = bounds.squeeze("quantile", drop=True)
    return bounds


def _confidence_bounds(
    scores: xr.DataArray,
    reductions: dict[str, tuple[str, ...]],
    *,
    reference: xr.DataArray | None = None,
    dim: str = "init_time",
    block_size: int,
    n_iteration: int,
    circular: bool,
    ci_level: float,
    seed: int | None,
) -> dict[str, tuple[xr.DataArray, xr.DataArray]]:
    """Percentile interval for each reduction after block-resampling ``dim``.

    Without ``reference``, each reduction is the mean of ``scores``. With
    ``reference``, it is the ratio-of-means skill
    ``1 - mean(scores) / mean(reference)``, and the two are resampled with the
    same blocks so each resample keeps forecasts paired with their reference.
    One resample is reused for every reduction. Fewer than two finite
    initializations leaves the bounds missing.
    """
    sample, sample_ref = _inits_with_a_score(scores, dim, reference)
    n_inits = int(sample.sizes[dim]) if dim in sample.dims else 0
    if n_inits < 2 or n_iteration < 1:
        return {
            name: (
                _nan_reduced(scores, reduce_dims),
                _nan_reduced(scores, reduce_dims),
            )
            for name, reduce_dims in reductions.items()
        }
    block = min(int(block_size), n_inits)
    bootstrap_kwargs = {
        "blocks": {dim: block},
        "n_iteration": int(n_iteration),
        "circular": circular,
        "seed": seed,
    }
    if sample_ref is None:
        resampled = block_bootstrap(sample, **bootstrap_kwargs)
        resampled_ref = None
    else:
        resampled, resampled_ref = block_bootstrap(
            [sample, sample_ref], **bootstrap_kwargs
        )
    alpha = (1.0 - float(ci_level)) / 2.0
    bounds: dict[str, tuple[xr.DataArray, xr.DataArray]] = {}
    for name, reduce_dims in reductions.items():
        if resampled_ref is None:
            reduced = resampled
            for reduce_dim in reduce_dims:
                if reduce_dim in reduced.dims:
                    reduced = reduced.mean(reduce_dim, skipna=True)
        else:
            reduced = ratio_of_means_skill(resampled, resampled_ref, reduce_dims)
        lower = _drop_quantile(reduced.quantile(alpha, dim="iteration", skipna=True))
        upper = _drop_quantile(
            reduced.quantile(1.0 - alpha, dim="iteration", skipna=True)
        )
        bounds[name] = (lower.astype(float), upper.astype(float))
    return bounds


def _interval_variables(
    bounds: dict[str, tuple[xr.DataArray, xr.DataArray]],
    *,
    units: dict[str, str],
    ci_level: float,
) -> dict[str, xr.DataArray]:
    percent = f"{ci_level * 100:g}%"
    variables: dict[str, xr.DataArray] = {}
    for name, (lower, upper) in bounds.items():
        unit = units.get(name, "")
        pair = (
            (
                f"{name}_ci_lower",
                lower,
                f"lower {percent} block-bootstrap bound for {name}",
            ),
            (
                f"{name}_ci_upper",
                upper,
                f"upper {percent} block-bootstrap bound for {name}",
            ),
        )
        for variable_name, values, long_name in pair:
            da = values.rename(variable_name)
            da.attrs["units"] = unit
            da.attrs["long_name"] = long_name
            variables[variable_name] = da
    return variables


def _score_threshold_group(
    fcst_peak: xr.DataArray,
    obs_peak: xr.DataArray,
    climo_peak: xr.DataArray,
    thresholds: xr.DataArray,
    *,
    event_probability_threshold: float,
    fair_brier: bool,
    fcst_weights: xr.DataArray | None = None,
    any_weighted: bool = False,
) -> xr.Dataset:
    """Brier score and skill, POD and FAR for each return-period threshold.

    Event probabilities use ``fcst_weights``, so a likelihood-weighted issue
    is scored on the distribution it issues. The plain Brier score of those
    probabilities is used unless ``fair_brier``; the fair correction exists
    only for equally weighted members, so it is refused when any issue in
    the group carries likelihood weights. Brier skill is a ratio of means.
    """
    if fair_brier and any_weighted:
        raise ValueError(
            "fair_brier=True cannot score likelihood-weighted issues: the fair "
            "correction is defined only for equally weighted members. Set "
            "fair_brier: false so every issue uses the plain Brier score."
        )
    yp_values = [
        float(thresholds.sel(return_period=t))
        for t in thresholds["return_period"].values
    ]
    return_periods = [
        int(t) if float(t).is_integer() else float(t)
        for t in thresholds["return_period"].values
    ]

    p_clim_vars = []
    p_fcst_vars = []
    obs_event_vars = []
    pod_vars = []
    far_vars = []
    for period, yp in zip(return_periods, yp_values):
        p_clim = _event_probability(climo_peak, yp, CLIMO_MEMBER_DIM)
        obs_event = _binary_obs_event(obs_peak, yp).astype(float)
        p_fcst = _event_probability(fcst_peak, yp, ENSEMBLE_DIM, fcst_weights)
        fcst_bin = _binary_from_probability(p_fcst, event_probability_threshold)
        obs_bin = _binary_obs_event(obs_peak, yp)
        pod = probability_of_detection(fcst_bin, obs_bin, reduce_dims="init_time")
        far = false_alarm_ratio(fcst_bin, obs_bin, reduce_dims="init_time")
        p_clim_vars.append(p_clim.expand_dims(return_period=[period]))
        p_fcst_vars.append(p_fcst.expand_dims(return_period=[period]))
        obs_event_vars.append(obs_event.expand_dims(return_period=[period]))
        pod_vars.append(pod.expand_dims(return_period=[period]))
        far_vars.append(far.expand_dims(return_period=[period]))

    p_clim = xr.concat(p_clim_vars, dim="return_period")
    event_probability = xr.concat(p_fcst_vars, dim="return_period").rename(
        "event_probability"
    )
    event_observed = xr.concat(obs_event_vars, dim="return_period").rename(
        "event_observed"
    )
    event_probability.attrs["long_name"] = (
        "probability (member-weighted) that the peak flow exceeds the "
        "return-period threshold"
    )
    event_observed.attrs["long_name"] = (
        "observed peak flow exceeds the return-period threshold"
    )
    if fair_brier:
        bs = brier_score_for_ensemble(
            fcst_peak,
            obs_peak,
            yp_values,
            ensemble_member_dim=ENSEMBLE_DIM,
            fair_correction=True,
            reduce_dims="init_time",
        )
        bs = (
            bs.assign_coords(threshold=("threshold", np.asarray(return_periods)))
            .rename({"threshold": "return_period"})
            .rename("bs")
        )
    else:
        bs = brier_score(
            event_probability, event_observed, reduce_dims="init_time"
        ).rename("bs")
    # The reference is scored on the same issues as the forecast.
    bs_ref = brier_score(
        p_clim.where(np.isfinite(event_probability)),
        event_observed,
        reduce_dims="init_time",
    ).rename("bs_ref")
    bss = skill_score(bs, bs_ref).rename("bss")
    pod = xr.concat(pod_vars, dim="return_period").rename("pod")
    far = xr.concat(far_vars, dim="return_period").rename("far")
    yp = thresholds.rename("yp")
    return xr.Dataset(
        {
            "bs": bs,
            "bs_ref": bs_ref,
            "bss": bss,
            "pod": pod,
            "far": far,
            "yp": yp,
            "event_probability": event_probability,
            "event_observed": event_observed,
        }
    )


def _forecast_rank_histogram(forecast: EspPairedForecast) -> tuple[xr.DataArray, int]:
    """Rank histogram for one ESP forecast. Leads with a missing value are omitted."""
    valid = np.isfinite(forecast.obs) & np.isfinite(forecast.fcst).all(dim=ENSEMBLE_DIM)
    lead_index = np.flatnonzero(np.asarray(valid.values, dtype=bool))
    n_valid = int(lead_index.size)
    if n_valid == 0:
        return xr.DataArray(np.nan, name="rank_histogram"), 0
    histogram = rank_histogram(
        forecast.fcst.isel(lead=lead_index),
        forecast.obs.isel(lead=lead_index),
        ensemble_member_dim=ENSEMBLE_DIM,
        reduce_dims=["lead"],
    ).rename("rank_histogram")
    return histogram, n_valid


def _spread_rank_histogram(histogram: xr.DataArray, n_bins: int) -> np.ndarray:
    """Place a rank histogram onto ``n_bins`` equal probability bins.

    A histogram whose length already equals ``n_bins`` is copied unchanged.
    A shorter histogram, from a smaller ensemble, is spread by the probability
    interval each rank occupies.
    """
    frequency = np.asarray(histogram.values, dtype=float)
    n_ranks = int(frequency.size)
    if n_ranks == n_bins:
        return frequency
    spread = np.zeros(n_bins, dtype=float)
    for rank_index, weight in enumerate(frequency):
        if not np.isfinite(weight) or weight == 0.0:
            continue
        left = rank_index / n_ranks
        right = (rank_index + 1) / n_ranks
        for bin_index in range(n_bins):
            bin_left = bin_index / n_bins
            bin_right = (bin_index + 1) / n_bins
            overlap = min(right, bin_right) - max(left, bin_left)
            if overlap > 0.0:
                spread[bin_index] += weight * overlap / (right - left)
    return spread


def _score_rank_histogram_group(
    forecasts: Sequence[EspPairedForecast],
) -> tuple[xr.DataArray, int]:
    """Pool lead-time rank histograms for forecasts that share an initiation month.

    Forecasts with fewer ensemble members are spread onto the rank axis of the
    largest ensemble in the month.
    """
    pieces: list[xr.DataArray] = []
    weights: list[int] = []
    for forecast in forecasts:
        histogram, n_valid = _forecast_rank_histogram(forecast)
        if n_valid == 0:
            continue
        pieces.append(histogram)
        weights.append(n_valid)
    if not pieces:
        n_members = int(forecasts[0].n_members)
        ranks = np.arange(1, n_members + 2)
        empty = xr.DataArray(
            np.full(ranks.size, np.nan),
            dims=("rank",),
            coords={"rank": ranks},
            name="rank_histogram",
        )
        return empty, 0
    n_bins = max(int(piece.sizes["rank"]) for piece in pieces)
    total = float(sum(weights))
    combined_values = np.zeros(n_bins, dtype=float)
    for histogram, n_valid in zip(pieces, weights):
        combined_values += _spread_rank_histogram(histogram, n_bins) * n_valid
    combined_values /= total
    combined = xr.DataArray(
        combined_values,
        dims=("rank",),
        coords={"rank": np.arange(1, n_bins + 1)},
        name="rank_histogram",
    )
    combined.attrs["long_name"] = (
        "relative frequency of the observation rank in the ensemble"
    )
    combined.attrs["weighting"] = (
        "equally weighted members; likelihood weights are ignored. Use the "
        "weighted PIT histogram for likelihood-weighted (SIS) issues."
    )
    return combined, int(total)


def compute_esp_metrics(
    forecasts: Sequence[EspPairedForecast],
    obs: xr.DataArray,
    thresholds: xr.DataArray,
    *,
    return_periods: Sequence[float] = DEFAULT_RETURN_PERIODS,
    event_probability_threshold: float = 0.5,
    exclude_verification_year: bool = True,
    crps_method: str = ESP_CRPS_METHOD,
    fair_brier: bool = False,
    score_peak: bool = False,
    score_volume: bool = True,
    bootstrap_iterations: int = DEFAULT_BOOTSTRAP_ITERATIONS,
    bootstrap_block_size: int = DEFAULT_BOOTSTRAP_BLOCK_SIZE,
    bootstrap_circular: bool = True,
    bootstrap_ci_level: float = DEFAULT_BOOTSTRAP_CI_LEVEL,
    bootstrap_seed: int | None = DEFAULT_BOOTSTRAP_SEED,
    category_quantiles: Sequence[float] = DEFAULT_CATEGORY_QUANTILES,
) -> xr.Dataset:
    """Score ESP forecasts and aggregate by forecast-initiation month.

    Every skill score is a ratio of means over the forecasts of a month:
    ``crpss = 1 - mean(CRPS) / mean(CRPS_ref)`` for each lead, and
    ``crpss_mean`` pools issues and leads the same way. ``crps_ref`` holds the
    climatology CRPS behind it. Every ensemble, forecast and climatology, is
    scored with the plain (ECDF) CRPS unless ``crps_method`` says otherwise,
    and likelihood-weighted issues require it.

    When ``score_peak`` is true, also score the maximum streamflow over each
    forecast horizon, referenced to the observed peak in the same calendar
    window of other years. ``peak_crps`` and ``peak_crpss`` are per forecast
    (diagnostics); ``peak_crpss_mean`` is the ratio-of-means skill.

    When ``score_volume`` is true, score the total water volume over the paired
    days the same way. The reference ensemble is the observed volume on those
    calendar days in other years.

    ``bootstrap_iterations`` above zero adds a circular block-bootstrap
    percentile interval for each CRPS and CRPSS that is averaged over
    initialization time. Lead time is not resampled. Forecast and reference
    CRPS are resampled together, and each skill interval is that of the ratio
    of means. The point estimates use all forecasts. Set
    ``bootstrap_iterations`` to zero to skip the intervals.

    ``event_probability`` is the fraction of finite ensemble members whose peak
    exceeds each return-period threshold, and ``event_observed`` is the matching
    binary observation. Those two fields are the inputs to the reliability
    diagram and ROC curve. Event probabilities use the member weights of
    likelihood-weighted issues. ``fair_brier`` (equal weights only) applies
    the fair correction to ``bs``.

    ``rps``, ``rps_ref`` and ``rpss`` are the ranked probability score of
    daily flow, that of the climatology, and its skill, by lead; ``rps_mean``
    and ``rpss_mean`` pool issues and leads. The categories are bounded by
    ``category_quantiles`` (terciles by default) of the same observed
    climatology the CRPS skill uses. ``volume_rps`` and ``peak_rps`` (with
    ``_ref`` and ``_rpss_mean``) score the volume and peak the same way,
    per forecast. ``volume_roc_auc`` and ``peak_roc_auc`` are the ROC area of
    the forecast probability of the lowest and highest category, pooled over
    the issues of a month, and ``roc_auc`` that of each return-period event.
    RPSS intervals are bootstrapped like the CRPSS ones.

    ``rank_histogram`` is the relative frequency of the observation's rank in
    the ensemble at each lead, pooled over forecasts that share an initiation
    month. It treats members as equally weighted. A lead is omitted when the observation or any ensemble member is
    missing. ``rank_histogram_n`` is the number of leads that entered the histogram.
    """
    if not forecasts:
        raise ValueError("No ESP forecasts to score.")
    if bootstrap_iterations < 0:
        raise ValueError("bootstrap_iterations must be zero or positive.")
    if bootstrap_block_size < 1:
        raise ValueError("bootstrap_block_size must be at least 1.")
    if not 0.0 < float(bootstrap_ci_level) < 1.0:
        raise ValueError("bootstrap_ci_level must be between 0 and 1.")
    selected = select_return_period_thresholds(thresholds, return_periods)
    grouped = group_forecasts_by_init_month(forecasts)
    flow_units = str(obs.attrs.get("units", "m3 s-1"))
    bootstrap_kwargs = {
        "block_size": int(bootstrap_block_size),
        "n_iteration": int(bootstrap_iterations),
        "circular": bool(bootstrap_circular),
        "ci_level": float(bootstrap_ci_level),
        "seed": bootstrap_seed,
    }

    month_datasets: list[xr.Dataset] = []
    for init_month, group in grouped.items():
        crps_by_init, crps_ref_by_init, _ = _score_crps_group(
            group,
            obs,
            exclude_verification_year=exclude_verification_year,
            crps_method=crps_method,
        )
        crps_paired, crps_ref_paired = _paired_valid(crps_by_init, crps_ref_by_init)
        crps = crps_paired.mean("init_time", skipna=True).rename("crps")
        crps_ref = crps_ref_paired.mean("init_time", skipna=True).rename("crps_ref")
        crpss = ratio_of_means_skill(crps_by_init, crps_ref_by_init, "init_time").rename(
            "crpss"
        )
        crps_ref.attrs["long_name"] = "mean CRPS of the observational climatology"
        crpss.attrs["long_name"] = "CRPSS by lead: 1 - mean CRPS / mean climatology CRPS"
        fcst_peak, obs_peak, climo_peak, peak_weights, any_weighted = _stack_peaks(
            group,
            obs,
            exclude_verification_year=exclude_verification_year,
        )
        threshold_ds = _score_threshold_group(
            fcst_peak,
            obs_peak,
            climo_peak,
            selected,
            event_probability_threshold=event_probability_threshold,
            fair_brier=fair_brier,
            fcst_weights=peak_weights,
            any_weighted=any_weighted,
        )
        rps_by_init, rps_ref_by_init, issues = _score_rps_group(
            group,
            obs,
            category_quantiles,
            exclude_verification_year=exclude_verification_year,
        )
        rps_paired, rps_ref_paired = _paired_valid(rps_by_init, rps_ref_by_init)
        rank_hist, rank_n = _score_rank_histogram_group(group)
        n_pairs = int(sum(item.n_pairs for item in group))
        n_members = int(max(item.n_members for item in group))
        month_vars: dict[str, xr.DataArray] = {
            "crps": crps,
            "crps_ref": crps_ref,
            "crpss": crpss,
            "crps_mean": crps_paired.mean(skipna=True).rename("crps_mean"),
            "crpss_mean": ratio_of_means_skill(
                crps_by_init, crps_ref_by_init, ("init_time", "lead")
            ).rename("crpss_mean"),
            "rank_histogram": rank_hist,
            "rank_histogram_n": xr.DataArray(rank_n, name="rank_histogram_n"),
            "rps": rps_paired.mean("init_time", skipna=True).rename("rps"),
            "rps_ref": rps_ref_paired.mean("init_time", skipna=True).rename("rps_ref"),
            "rpss": ratio_of_means_skill(rps_by_init, rps_ref_by_init, "init_time").rename(
                "rpss"
            ),
            "rps_mean": rps_paired.mean(skipna=True).rename("rps_mean"),
            "rpss_mean": ratio_of_means_skill(
                rps_by_init, rps_ref_by_init, ("init_time", "lead")
            ).rename("rpss_mean"),
            "roc_auc": _return_period_roc_auc(threshold_ds),
        }
        month_vars["rps_ref"].attrs["long_name"] = "mean RPS of the observational climatology"
        month_vars["rpss"].attrs["long_name"] = "RPSS by lead: 1 - mean RPS / mean climatology RPS"
        if bootstrap_iterations > 0:
            month_vars.update(
                _interval_variables(
                    _confidence_bounds(
                        crps_paired,
                        {
                            "crps": ("init_time",),
                            "crps_mean": ("init_time", "lead"),
                        },
                        **bootstrap_kwargs,
                    ),
                    units={"crps": flow_units, "crps_mean": flow_units},
                    ci_level=float(bootstrap_ci_level),
                )
            )
            month_vars.update(
                _interval_variables(
                    _confidence_bounds(
                        crps_by_init,
                        {
                            "crpss": ("init_time",),
                            "crpss_mean": ("init_time", "lead"),
                        },
                        reference=crps_ref_by_init,
                        **bootstrap_kwargs,
                    ),
                    units={"crpss": "1", "crpss_mean": "1"},
                    ci_level=float(bootstrap_ci_level),
                )
            )
            month_vars.update(
                _interval_variables(
                    _confidence_bounds(
                        rps_by_init,
                        {
                            "rpss": ("init_time",),
                            "rpss_mean": ("init_time", "lead"),
                        },
                        reference=rps_ref_by_init,
                        **bootstrap_kwargs,
                    ),
                    units={"rpss": "1", "rpss_mean": "1"},
                    ci_level=float(bootstrap_ci_level),
                )
            )
        horizon_scores = []
        if score_peak:
            horizon_scores.append(("peak", _score_peak_group, flow_units))
        if score_volume:
            horizon_scores.append(("volume", _score_volume_group, VOLUME_UNIT))
        for prefix, scorer, unit in horizon_scores:
            per_crps, per_ref, per_crpss = scorer(
                group,
                obs,
                exclude_verification_year=exclude_verification_year,
                crps_method=crps_method,
            )
            paired_crps, paired_ref = _paired_valid(per_crps, per_ref)
            month_vars[f"{prefix}_crps"] = per_crps
            month_vars[f"{prefix}_crps_ref"] = per_ref
            month_vars[f"{prefix}_crpss"] = per_crpss
            month_vars[f"{prefix}_crps_mean"] = paired_crps.mean(
                "init_time", skipna=True
            ).rename(f"{prefix}_crps_mean")
            month_vars[f"{prefix}_crpss_mean"] = ratio_of_means_skill(
                per_crps, per_ref, "init_time"
            ).rename(f"{prefix}_crpss_mean")
            if bootstrap_iterations > 0:
                month_vars.update(
                    _interval_variables(
                        _confidence_bounds(
                            paired_crps,
                            {f"{prefix}_crps_mean": ("init_time",)},
                            **bootstrap_kwargs,
                        ),
                        units={f"{prefix}_crps_mean": unit},
                        ci_level=float(bootstrap_ci_level),
                    )
                )
                month_vars.update(
                    _interval_variables(
                        _confidence_bounds(
                            per_crps,
                            {f"{prefix}_crpss_mean": ("init_time",)},
                            reference=per_ref,
                            **bootstrap_kwargs,
                        ),
                        units={f"{prefix}_crpss_mean": "1"},
                        ci_level=float(bootstrap_ci_level),
                    )
                )
            per_rps, per_rps_ref = (
                xr.DataArray(
                    issues[column].to_numpy(dtype=float),
                    dims=("init_time",),
                    coords={"init_time": issues.index.values},
                    name=column,
                )
                for column in (f"{prefix}_rps", f"{prefix}_rps_ref")
            )
            per_rps.attrs.update(long_name=f"RPS of {prefix} in climatological categories", units="1")
            per_rps_ref.attrs.update(long_name=f"RPS of the observational {prefix} climatology", units="1")
            month_vars[f"{prefix}_rps"] = per_rps
            month_vars[f"{prefix}_rps_ref"] = per_rps_ref
            month_vars[f"{prefix}_rpss_mean"] = ratio_of_means_skill(
                per_rps, per_rps_ref, "init_time"
            ).rename(f"{prefix}_rpss_mean")
            month_vars[f"{prefix}_roc_auc"] = _category_roc_auc(issues, prefix)
            if bootstrap_iterations > 0:
                month_vars.update(
                    _interval_variables(
                        _confidence_bounds(
                            per_rps,
                            {f"{prefix}_rpss_mean": ("init_time",)},
                            reference=per_rps_ref,
                            **bootstrap_kwargs,
                        ),
                        units={f"{prefix}_rpss_mean": "1"},
                        ci_level=float(bootstrap_ci_level),
                    )
                )
        month_ds = xr.Dataset(month_vars)
        month_ds = xr.merge([month_ds, threshold_ds])
        month_ds["n_forecasts"] = n_forecasts = len(group)
        month_ds["n_pairs"] = n_pairs
        month_ds["n_members"] = n_members
        month_ds = month_ds.expand_dims(init_month=[init_month])
        month_ds.attrs["n_forecasts"] = n_forecasts
        month_datasets.append(month_ds)

    metrics = xr.concat(month_datasets, dim="init_month", join="outer")
    metrics.attrs["n_forecasts"] = int(
        sum(int(ds.attrs["n_forecasts"]) for ds in month_datasets)
    )
    metrics.attrs["n_pairs"] = int(
        sum(int(ds["n_pairs"].item()) for ds in month_datasets)
    )
    metrics.attrs["scores_version"] = getattr(scores, "__version__", "unknown")
    metrics.attrs["crps_method"] = crps_method
    metrics.attrs["fair_brier"] = str(fair_brier)
    metrics.attrs["event_probability_threshold"] = float(event_probability_threshold)
    metrics.attrs["exclude_verification_year"] = str(exclude_verification_year)
    metrics.attrs["return_periods"] = ",".join(str(t) for t in return_periods)
    metrics.attrs["skill_reference"] = "observational streamflow climatology"
    metrics.attrs["skill_aggregation"] = SKILL_AGGREGATION
    metrics.attrs["event_probability_weighting"] = "member likelihood weights"
    metrics.attrs["binary_event"] = "peak-over-horizon"
    metrics.attrs["score_peak"] = str(bool(score_peak))
    if score_peak:
        metrics.attrs["peak_definition"] = (
            "maximum streamflow over the forecast horizon"
        )
        metrics.attrs["peak_skill_reference"] = (
            "observational peak streamflow in the same calendar window"
        )
    metrics.attrs["score_volume"] = str(bool(score_volume))
    if score_volume:
        metrics.attrs["volume_definition"] = VOLUME_DEFINITION
        metrics.attrs["volume_skill_reference"] = VOLUME_SKILL_REFERENCE
    metrics.attrs["category_quantiles"] = ",".join(f"{q:.6g}" for q in category_quantiles)
    metrics.attrs["rps_categories"] = (
        "quantiles of the observational climatology (verification year excluded "
        "when exclude_verification_year)"
    )
    metrics.attrs["bootstrap_iterations"] = int(bootstrap_iterations)
    metrics.attrs["bootstrap_block_size"] = int(bootstrap_block_size)
    metrics.attrs["bootstrap_circular"] = str(bool(bootstrap_circular))
    metrics.attrs["bootstrap_ci_level"] = float(bootstrap_ci_level)
    metrics.attrs["bootstrap_seed"] = (
        "" if bootstrap_seed is None else int(bootstrap_seed)
    )
    return metrics


def _scores_by_init(row: xr.Dataset, name: str) -> dict[str, Any]:
    """Finite per-forecast scores, dropping inits that belong to other months."""
    if name not in row:
        return {}
    da = row[name]
    if "init_time" not in da.dims:
        return {}
    scores_by_init: dict[str, Any] = {}
    for init in np.atleast_1d(da["init_time"].values):
        value = float(np.asarray(da.sel(init_time=init).values, dtype=float))
        if np.isfinite(value):
            scores_by_init[str(pd.Timestamp(init))] = _json_safe(value)
    return scores_by_init


def _json_values(da: xr.DataArray) -> Any:
    values = np.asarray(da.values, dtype=float)
    if values.shape == ():
        return _json_safe(float(values))
    return _json_safe(values)


def _put_interval(entry: dict[str, Any], row: xr.Dataset, name: str) -> None:
    for suffix in ("ci_lower", "ci_upper"):
        key = f"{name}_{suffix}"
        if key in row:
            entry[key] = _json_values(row[key])


def esp_metrics_to_dict(metrics: xr.Dataset) -> dict[str, Any]:
    """Nested JSON payload keyed by initiation month."""
    payload: dict[str, Any] = {str(k): _json_safe(v) for k, v in metrics.attrs.items()}
    months = [str(m) for m in np.atleast_1d(metrics["init_month"].values)]
    periods = [
        int(t) if float(t).is_integer() else float(t)
        for t in np.atleast_1d(metrics["return_period"].values)
    ]
    payload["init_months"] = months
    payload["return_periods"] = periods
    by_month: dict[str, Any] = {}
    for month in months:
        row = metrics.sel(init_month=month)
        leads = np.atleast_1d(row["lead"].values) if "lead" in row.coords else []
        crps_vals = np.atleast_1d(row["crps"].values) if "crps" in row else []
        crpss_vals = np.atleast_1d(row["crpss"].values) if "crpss" in row else []
        entry: dict[str, Any] = {
            "n_forecasts": _json_safe(np.asarray(row["n_forecasts"].values).item()),
            "n_pairs": _json_safe(np.asarray(row["n_pairs"].values).item()),
            "n_members": _json_safe(np.asarray(row["n_members"].values).item()),
            "crps_mean": _json_safe(np.asarray(row["crps_mean"].values).item()),
            "crpss_mean": _json_safe(np.asarray(row["crpss_mean"].values).item()),
            "lead": _json_safe(leads),
            "crps_by_lead": _json_safe(crps_vals),
            "crpss_by_lead": _json_safe(crpss_vals),
            "bs": {},
            "bss": {},
            "pod": {},
            "far": {},
            "yp": {},
        }
        for period in periods:
            cell = row.sel(return_period=period)
            key = str(period)
            entry["bs"][key] = _json_safe(np.asarray(cell["bs"].values).item())
            entry["bss"][key] = _json_safe(np.asarray(cell["bss"].values).item())
            entry["pod"][key] = _json_safe(np.asarray(cell["pod"].values).item())
            entry["far"][key] = _json_safe(np.asarray(cell["far"].values).item())
            entry["yp"][key] = _json_safe(np.asarray(cell["yp"].values).item())
        _put_interval(entry, row, "crps")
        _put_interval(entry, row, "crpss")
        _put_interval(entry, row, "crps_mean")
        _put_interval(entry, row, "crpss_mean")
        if "rps_mean" in row:
            entry["rps_mean"] = _json_safe(np.asarray(row["rps_mean"].values).item())
            entry["rpss_mean"] = _json_safe(np.asarray(row["rpss_mean"].values).item())
            entry["rpss_by_lead"] = _json_safe(np.atleast_1d(row["rpss"].values))
            entry["roc_auc"] = {
                str(period): _json_safe(np.asarray(row["roc_auc"].sel(return_period=period).values).item())
                for period in periods
            }
            _put_interval(entry, row, "rpss_mean")
        for prefix in CATEGORICAL_PREDICTANDS:
            if f"{prefix}_rps" not in row:
                continue
            entry[f"{prefix}_rpss_mean"] = _json_safe(
                np.asarray(row[f"{prefix}_rpss_mean"].values).item()
            )
            entry[f"{prefix}_rps"] = _scores_by_init(row, f"{prefix}_rps")
            entry[f"{prefix}_rps_ref"] = _scores_by_init(row, f"{prefix}_rps_ref")
            entry[f"{prefix}_roc_auc"] = {
                str(event): _json_safe(float(row[f"{prefix}_roc_auc"].sel(category=event)))
                for event in CATEGORY_EVENTS
            }
            _put_interval(entry, row, f"{prefix}_rpss_mean")
        if "peak_crps" in row:
            entry["peak_crps_mean"] = _json_safe(
                np.asarray(row["peak_crps_mean"].values).item()
            )
            entry["peak_crpss_mean"] = _json_safe(
                np.asarray(row["peak_crpss_mean"].values).item()
            )
            entry["peak_crps"] = _scores_by_init(row, "peak_crps")
            entry["peak_crpss"] = _scores_by_init(row, "peak_crpss")
            entry["peak_crps_ref"] = _scores_by_init(row, "peak_crps_ref")
            _put_interval(entry, row, "peak_crps_mean")
            _put_interval(entry, row, "peak_crpss_mean")
        if "volume_crps" in row:
            entry["volume_crps_mean"] = _json_safe(
                np.asarray(row["volume_crps_mean"].values).item()
            )
            entry["volume_crpss_mean"] = _json_safe(
                np.asarray(row["volume_crpss_mean"].values).item()
            )
            entry["volume_crps"] = _scores_by_init(row, "volume_crps")
            entry["volume_crpss"] = _scores_by_init(row, "volume_crpss")
            entry["volume_crps_ref"] = _scores_by_init(row, "volume_crps_ref")
            _put_interval(entry, row, "volume_crps_mean")
            _put_interval(entry, row, "volume_crpss_mean")
        by_month[month] = entry
    payload["by_init_month"] = by_month
    return payload


def _prepare_metrics_for_netcdf(metrics: xr.Dataset) -> xr.Dataset:
    ds = metrics.copy()
    if "init_month" in ds.coords:
        ds = ds.assign_coords(init_month=ds["init_month"].astype("U5"))
    for name, da in list(ds.data_vars.items()):
        if da.dtype == object:
            ds[name] = da.astype("U32")
    return ds


def write_esp_evaluation_products(
    metrics: xr.Dataset,
    output_dir: str | Path,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_dict = esp_metrics_to_dict(metrics)
    _write_eval_netcdf(_prepare_metrics_for_netcdf(metrics), output_dir / "metrics.nc")
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics_dict, indent=2),
        encoding="utf-8",
    )
    log.info("Wrote ESP streamflow evaluation to %s", output_dir)
    log.info("Metrics: %s", json.dumps(metrics_dict, indent=2))
    return metrics_dict


def evaluate_esp_run(
    run_dir: str | Path,
    obs_csv: str | Path,
    thresholds_csv: str | Path,
    *,
    output_dir: str | Path,
    return_periods: Sequence[float] = DEFAULT_RETURN_PERIODS,
    event_probability_threshold: float = 0.5,
    exclude_verification_year: bool = True,
    crps_method: str = ESP_CRPS_METHOD,
    fair_brier: bool = False,
    score_peak: bool = False,
    score_volume: bool = True,
    bootstrap_iterations: int = DEFAULT_BOOTSTRAP_ITERATIONS,
    bootstrap_block_size: int = DEFAULT_BOOTSTRAP_BLOCK_SIZE,
    bootstrap_circular: bool = True,
    bootstrap_ci_level: float = DEFAULT_BOOTSTRAP_CI_LEVEL,
    bootstrap_seed: int | None = DEFAULT_BOOTSTRAP_SEED,
    category_quantiles: Sequence[float] = DEFAULT_CATEGORY_QUANTILES,
    resample: str | None = DEFAULT_RESAMPLE,
    variable: str = "IRFroutedRunoff",
    seg: int = 0,
    reach_id: Any | None = None,
    date_col: str | None = None,
    flow_col: str | None = None,
    case_name: str = "esp_streamflow_eval",
    run_name: str | None = None,
    config_path: str | Path | None = None,
    resolved_config: dict[str, Any] | None = None,
) -> Path:
    """Load an ESP run, score it, and write a evaluation directory (named by ``run_name`` or a UTC timestamp)."""
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    eval_dir = make_run_dir(output_root, run_name)

    configure_logging(
        level=logging.INFO, log_file=eval_dir / "evaluate_esp_streamflow.log"
    )
    log.info("snowda ESP streamflow evaluation starting")
    if config_path:
        log.info("Config: %s", config_path)
    log.info("Eval dir: %s", eval_dir)
    log.info("ESP run: %s", run_dir)
    log.info("Observations: %s", obs_csv)
    log.info("Thresholds: %s", thresholds_csv)

    snapshot = resolved_config or {
        "case_name": case_name,
        "run_dir": str(run_dir),
        "obs_csv": str(obs_csv),
        "thresholds_csv": str(thresholds_csv),
        "return_periods": list(return_periods),
        "event_probability_threshold": event_probability_threshold,
        "exclude_verification_year": exclude_verification_year,
        "crps_method": crps_method,
        "fair_brier": fair_brier,
        "score_peak": score_peak,
        "score_volume": score_volume,
        "bootstrap_iterations": bootstrap_iterations,
        "bootstrap_block_size": bootstrap_block_size,
        "bootstrap_circular": bootstrap_circular,
        "bootstrap_ci_level": bootstrap_ci_level,
        "bootstrap_seed": bootstrap_seed,
        "category_quantiles": list(category_quantiles),
        "resample": resample,
        "variable": variable,
        "seg": seg,
        "reach_id": reach_id,
        "date_col": date_col,
        "flow_col": flow_col,
        "output_dir": str(output_root),
    }
    (eval_dir / "config.resolved.json").write_text(
        json.dumps(_json_safe(snapshot), indent=2),
        encoding="utf-8",
    )

    forecasts, obs = load_esp_forecasts(
        run_dir,
        obs_csv,
        variable=variable,
        resample=resample,
        seg=seg,
        reach_id=reach_id,
        date_col=date_col,
        flow_col=flow_col,
    )
    thresholds = read_return_period_thresholds(thresholds_csv)
    metrics = compute_esp_metrics(
        forecasts,
        obs,
        thresholds,
        return_periods=return_periods,
        event_probability_threshold=event_probability_threshold,
        exclude_verification_year=exclude_verification_year,
        crps_method=crps_method,
        fair_brier=fair_brier,
        score_peak=score_peak,
        score_volume=score_volume,
        bootstrap_iterations=bootstrap_iterations,
        bootstrap_block_size=bootstrap_block_size,
        bootstrap_circular=bootstrap_circular,
        bootstrap_ci_level=bootstrap_ci_level,
        bootstrap_seed=bootstrap_seed,
        category_quantiles=category_quantiles,
    )
    metrics_dict = write_esp_evaluation_products(metrics, eval_dir)

    repo_root = Path(__file__).resolve().parents[3]
    provenance = {
        "timestamp_utc": utc_timestamp(),
        "git_commit": git_commit_hash(repo_root),
        "config_path": str(Path(config_path).resolve()) if config_path else None,
        "eval_dir": str(eval_dir),
        "run_dir": str(run_dir),
        "obs_csv": str(obs_csv),
        "thresholds_csv": str(thresholds_csv),
        "n_forecasts": metrics_dict.get("n_forecasts"),
        "scores_version": metrics_dict.get("scores_version"),
        "crps_method": metrics_dict.get("crps_method"),
    }
    (eval_dir / "provenance.json").write_text(
        json.dumps(_json_safe(provenance), indent=2),
        encoding="utf-8",
    )
    log.info("Wrote provenance: %s", eval_dir / "provenance.json")
    log.info("snowda ESP streamflow evaluation complete")
    return eval_dir


def _as_bool(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    return default


def _load_esp_eval_config(config_path: str | Path) -> dict[str, Any]:
    raw = load_config(config_path)
    base_dir = Path(raw.get("_meta", {}).get("config_dir", Path(config_path).parent))
    output_dir = raw.get("output_dir") or raw.get("paths", {}).get("output_dir")
    if not output_dir:
        raise ValueError("Config must define `output_dir`.")
    run_dir = raw.get("run_dir")
    obs_csv = raw.get("obs_csv")
    thresholds_csv = raw.get("thresholds_csv")
    if not run_dir:
        raise ValueError("Config must define `run_dir`.")
    if not obs_csv:
        raise ValueError("Config must define `obs_csv`.")
    if not thresholds_csv:
        raise ValueError("Config must define `thresholds_csv`.")
    resample = raw.get("resample", DEFAULT_RESAMPLE)
    if resample in (None, "null"):
        resample = None
    return_periods = raw.get("return_periods", list(DEFAULT_RETURN_PERIODS))
    if isinstance(return_periods, (int, float)):
        return_periods = [return_periods]
    return {
        "case_name": raw.get("case_name", "esp_streamflow_eval"),
        "output_dir": _normalize_output_dir(str(output_dir), base_dir),
        "run_name": run_name_from_config(raw),
        "run_dir": _require_absolute_input(str(run_dir), "run_dir"),
        "obs_csv": _require_absolute_input(str(obs_csv), "obs_csv"),
        "thresholds_csv": _require_absolute_input(
            str(thresholds_csv), "thresholds_csv"
        ),
        "variable": raw.get("variable", "IRFroutedRunoff"),
        "resample": resample,
        "seg": int(raw.get("seg", 0)),
        "reach_id": raw.get("reach_id"),
        "date_col": raw.get("date_col") or raw.get("obs_date_col"),
        "flow_col": raw.get("flow_col") or raw.get("obs_flow_col"),
        "return_periods": tuple(return_periods),
        "event_probability_threshold": float(
            raw.get("event_probability_threshold", 0.5)
        ),
        "exclude_verification_year": _as_bool(
            raw.get("exclude_verification_year"), True
        ),
        "crps_method": str(raw.get("crps_method", ESP_CRPS_METHOD)),
        "fair_brier": _as_bool(raw.get("fair_brier"), False),
        "score_peak": _as_bool(raw.get("score_peak"), False),
        "score_volume": _as_bool(raw.get("score_volume"), True),
        "bootstrap_iterations": int(
            raw.get("bootstrap_iterations", DEFAULT_BOOTSTRAP_ITERATIONS)
        ),
        "bootstrap_block_size": int(
            raw.get("bootstrap_block_size", DEFAULT_BOOTSTRAP_BLOCK_SIZE)
        ),
        "bootstrap_circular": _as_bool(raw.get("bootstrap_circular"), True),
        "bootstrap_ci_level": float(
            raw.get("bootstrap_ci_level", DEFAULT_BOOTSTRAP_CI_LEVEL)
        ),
        "bootstrap_seed": (
            None
            if raw.get("bootstrap_seed", DEFAULT_BOOTSTRAP_SEED) is None
            else int(raw.get("bootstrap_seed", DEFAULT_BOOTSTRAP_SEED))
        ),
        # Same key and validation as `evaluation.category_quantiles` in run configs.
        "category_quantiles": list(_load_category_quantiles(raw.get("category_quantiles"))),
        "_raw": raw,
        "_config_path": str(Path(config_path).resolve()),
    }


def evaluate_esp_streamflow(config_path: str | Path) -> Path:
    """Run ESP evaluation from a YAML config."""
    cfg = _load_esp_eval_config(config_path)
    snapshot = {k: v for k, v in cfg.items() if not str(k).startswith("_")}
    snapshot["config_path"] = cfg["_config_path"]
    return evaluate_esp_run(
        cfg["run_dir"],
        cfg["obs_csv"],
        cfg["thresholds_csv"],
        output_dir=cfg["output_dir"],
        return_periods=cfg["return_periods"],
        event_probability_threshold=cfg["event_probability_threshold"],
        exclude_verification_year=cfg["exclude_verification_year"],
        crps_method=cfg["crps_method"],
        fair_brier=cfg["fair_brier"],
        score_peak=cfg["score_peak"],
        score_volume=cfg["score_volume"],
        bootstrap_iterations=cfg["bootstrap_iterations"],
        bootstrap_block_size=cfg["bootstrap_block_size"],
        bootstrap_circular=cfg["bootstrap_circular"],
        bootstrap_ci_level=cfg["bootstrap_ci_level"],
        bootstrap_seed=cfg["bootstrap_seed"],
        category_quantiles=cfg["category_quantiles"],
        resample=cfg["resample"],
        variable=cfg["variable"],
        seg=cfg["seg"],
        reach_id=cfg["reach_id"],
        date_col=cfg["date_col"],
        flow_col=cfg["flow_col"],
        case_name=cfg["case_name"],
        run_name=cfg["run_name"],
        config_path=cfg["_config_path"],
        resolved_config=snapshot,
    )


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Evaluate ESP streamflow ensembles against observations."
    )
    parser.add_argument("config", type=str, help="Path to YAML config file")
    args = parser.parse_args()
    evaluate_esp_streamflow(args.config)


if __name__ == "__main__":
    main()
