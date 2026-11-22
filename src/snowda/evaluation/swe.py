"""Daily snow water equivalent of a run, for comparing snowpacks across runs.

Written to ``evaluation/swe/series.nc`` for every ensemble run, open loop
included, so the effect of assimilation on the snowpack can be compared with
the run that had none. SWE observations are those the run assimilated; they
are not independent verification.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
import xarray as xr

from snowda.evaluation.weights import (
    QUANTILES,
    effective_weights,
    weighted_mean,
    weighted_quantiles,
)
from snowda.io.da_traces import DaTraceSet


def member_swe(traces: DaTraceSet) -> pd.DataFrame:
    """Daily historic SWE as ``(time, member)``.

    A member's segments are joined in time. Where two segments share a day,
    the later one is kept: it starts from the state the filter left behind.
    """
    columns: dict[str, pd.Series] = {}
    for member in traces.historic:
        pieces = [segment.to_series() for segment in member.segments]
        if not pieces:
            continue
        series = pd.concat(pieces)
        series.index = pd.DatetimeIndex(series.index).normalize()
        columns[str(member.member)] = series[~series.index.duplicated(keep="last")]
    if not columns:
        raise ValueError("No historic SWE traces to tabulate.")
    return pd.DataFrame(columns).sort_index()


def swe_series(
    traces: DaTraceSet,
    *,
    weights: Optional[pd.DataFrame] = None,
) -> xr.Dataset:
    """Ensemble (and weighted) daily SWE statistics plus the assimilated observations.

    ``weights`` is the daily filter-weight timeline used for streamflow, so
    the weighted SWE and the weighted streamflow describe the same estimate.
    """
    frame = member_swe(traces)
    times = pd.DatetimeIndex(frame.index)
    values = frame.to_numpy(dtype=float, copy=True)
    members = [str(member) for member in frame.columns]
    data: dict[str, tuple] = {}
    estimates = {"ensemble": effective_weights(values, None)}
    if weights is not None and values.shape[1] > 1:
        aligned = (
            weights.reindex(index=times, method="ffill")
            .reindex(columns=members)
            .to_numpy(dtype=float, copy=True)
        )
        # Days before the scored period (spin-up) precede every update, so
        # their filter weights are equal.
        aligned[~np.isfinite(aligned).all(axis=1)] = 1.0 / len(members)
        estimates["weighted"] = effective_weights(values, aligned)
    for name, w in estimates.items():
        mean = np.where(np.isfinite(values).any(axis=1), weighted_mean(values, w), np.nan)
        data[f"{name}_mean"] = ("time", mean)
        data[f"{name}_quantiles"] = (("time", "quantile"), weighted_quantiles(values, w))

    observed = [
        (pd.Timestamp(state.time), float(state.observation))
        for state in traces.states
        if state.observation is not None and np.isfinite(state.observation)
    ]
    coords = {"time": times.to_numpy(), "quantile": list(QUANTILES)}
    if observed:
        dates, obs = zip(*sorted(observed))
        data["obs_swe"] = ("obs_time", np.asarray(obs, dtype=float))
        coords["obs_time"] = pd.DatetimeIndex(dates).to_numpy()
    dataset = xr.Dataset(data, coords=coords)
    dataset.attrs.update(
        {
            "units": traces.units,
            "n_members": len(members),
            "description": (
                "Daily historic SWE: ensemble (equal weights) and, for assimilating "
                "runs, filter-weighted mean and 10/25/50/75/90 % quantiles. obs_swe "
                "holds the assimilated observations, which are not independent."
            ),
        }
    )
    return dataset
