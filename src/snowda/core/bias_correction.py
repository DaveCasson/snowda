"""Leave-one-out day-of-year bias correction of simulated streamflow.

Sturtevant et al. (2026, JAWRA, §2.2.4 and Fig. 4) correct ESP traces with
multiplicative day-of-year factors: the observed climatology over the
climatology of a continuous retrospective simulation. Both climatologies are
smoothed with a centred 14-day rolling mean. The factors for one hindcast year
come from all other years, so a forecast is never corrected with its own
observations. The same idea, a correction fitted on a historical simulation
against observations and applied to every trace, is evaluated for ESP volumes
by Hashino et al. (2007, HESS 11, 939-950).

Conventions used here, which the paper does not state:

- Days of year are on a 365-day calendar. 29 February shares day 59 with
  28 February, and later days of a leap year move back by one.
- The rolling window wraps from 31 December to 1 January.
- Each climatology is the mean over years of the paired days only (both an
  observation and a simulation), so the ratio is a ratio of means.
- Each climatology is smoothed before the ratio is taken.
- A day of year seen in fewer than ``min_years`` years gets a factor of 1.

``factor_bounds`` and ``sim_floor`` are optional protections for low and
ice-affected flows. They are off by default, which reproduces the paper.

Inputs are daily ``pandas.Series`` in one unit. No file I/O.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np
import pandas as pd

DAYS_PER_YEAR = 365
DOY_RATIO_LOO = "doy_ratio_loo"
BIAS_CORRECTION_METHODS = (DOY_RATIO_LOO,)
_DOY = np.arange(1, DAYS_PER_YEAR + 1)


def day_of_year_365(times: Iterable) -> np.ndarray:
    """Day of year 1..365; 29 February is day 59, like 28 February."""
    index = pd.DatetimeIndex(times)
    doy = np.asarray(index.dayofyear, dtype=int)
    # Day 60 onward of a leap year (29 February and later) moves back one day.
    late_leap = np.asarray(index.is_leap_year) & (doy >= 60)
    return doy - late_leap.astype(int)


def circular_rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    """Centred rolling mean along the last axis, wrapping at the ends.

    Follows ``pandas.Series.rolling(window, center=True, min_periods=1)`` on a
    series repeated three times; NaN values are skipped.
    """
    data = np.asarray(values, dtype=float)
    window = int(window)
    if window <= 1:
        return data.copy()
    n = data.shape[-1]
    if window > n:
        raise ValueError(f"Window {window} is longer than the cycle ({n}).")
    flat = data.reshape(-1, n)
    out = np.empty_like(flat)
    for row, series in enumerate(flat):
        tiled = pd.Series(np.concatenate([series, series, series]))
        smooth = tiled.rolling(window, center=True, min_periods=1).mean().to_numpy()
        out[row] = smooth[n : 2 * n]
    return out.reshape(data.shape)


def annual_doy_table(series: pd.Series, years: np.ndarray) -> pd.DataFrame:
    """Values as ``year`` x ``doy`` (1..365); the mean where two days share a doy."""
    frame = pd.DataFrame(
        {
            "year": np.asarray(years, dtype=int),
            "doy": day_of_year_365(series.index),
            "value": np.asarray(series.to_numpy(), dtype=float),
        }
    )
    table = frame.pivot_table(index="year", columns="doy", values="value", aggfunc="mean")
    return table.reindex(columns=_DOY)


@dataclass(frozen=True)
class DoyBiasFactors:
    """Leave-one-out factors and the climatologies behind them.

    ``factors``, ``obs_climatology`` and ``sim_climatology`` are indexed by
    the left-out year with columns ``doy`` 1..365. The climatologies are the
    smoothed means over the other years; ``n_years`` counts those years per doy.
    """

    factors: pd.DataFrame
    obs_climatology: pd.DataFrame
    sim_climatology: pd.DataFrame
    n_years: pd.DataFrame
    window_days: int
    min_years: int
    factor_bounds: Optional[tuple[float, float]]
    sim_floor: Optional[float]

    def for_year(self, year: int) -> np.ndarray:
        return self.factors.loc[int(year)].to_numpy(dtype=float)


def loo_doy_ratio_factors(
    obs: pd.Series,
    sim: pd.Series,
    group_years: np.ndarray,
    target_years: Iterable[int],
    *,
    window_days: int = 14,
    min_years: int = 10,
    factor_bounds: Optional[tuple[float, float]] = None,
    sim_floor: Optional[float] = None,
) -> DoyBiasFactors:
    """Observed over simulated day-of-year climatology, leaving each target year out.

    ``obs`` and ``sim`` are daily series on the same index and unit.
    ``group_years`` names the year each day belongs to (the water year, so a
    forecast's whole season is left out together). Days missing either value
    are dropped from both climatologies. A target year with no data is still
    valid: its factors use every year.
    """
    if not obs.index.equals(sim.index):
        raise ValueError("Observed and simulated series must share one time index.")
    group_years = np.asarray(group_years, dtype=int)
    if group_years.shape != (len(obs),):
        raise ValueError("`group_years` needs one year per day.")
    if min_years < 1:
        raise ValueError("`min_years` must be at least 1.")
    if factor_bounds is not None:
        low, high = (float(b) for b in factor_bounds)
        if not 0.0 < low <= 1.0 <= high:
            raise ValueError("`factor_bounds` must satisfy 0 < low <= 1 <= high.")
    obs_values = np.asarray(obs.to_numpy(), dtype=float)
    sim_values = np.asarray(sim.to_numpy(), dtype=float)
    paired = np.isfinite(obs_values) & np.isfinite(sim_values)
    index = obs.index[paired]
    years = group_years[paired]
    obs_table = annual_doy_table(pd.Series(obs_values[paired], index=index), years)
    sim_table = annual_doy_table(pd.Series(sim_values[paired], index=index), years)

    obs_sum = np.nansum(obs_table.to_numpy(), axis=0)
    sim_sum = np.nansum(sim_table.to_numpy(), axis=0)
    count = np.sum(np.isfinite(obs_table.to_numpy()), axis=0)

    targets = sorted({int(year) for year in target_years})
    shape = (len(targets), DAYS_PER_YEAR)
    obs_clim = np.full(shape, np.nan)
    sim_clim = np.full(shape, np.nan)
    n_years = np.zeros(shape, dtype=int)
    for i, year in enumerate(targets):
        o_sum, s_sum, n = obs_sum.copy(), sim_sum.copy(), count.copy()
        if year in obs_table.index:
            o_row = obs_table.loc[year].to_numpy(dtype=float)
            s_row = sim_table.loc[year].to_numpy(dtype=float)
            seen = np.isfinite(o_row)
            o_sum[seen] -= o_row[seen]
            s_sum[seen] -= s_row[seen]
            n = n - seen.astype(int)
        with np.errstate(invalid="ignore", divide="ignore"):
            obs_clim[i] = np.where(n > 0, o_sum / n, np.nan)
            sim_clim[i] = np.where(n > 0, s_sum / n, np.nan)
        n_years[i] = n

    obs_smooth = circular_rolling_mean(obs_clim, window_days)
    sim_smooth = circular_rolling_mean(sim_clim, window_days)
    denominator = sim_smooth if sim_floor is None else np.maximum(sim_smooth, float(sim_floor))
    with np.errstate(invalid="ignore", divide="ignore"):
        factors = obs_smooth / denominator
    factors = np.where(np.isfinite(factors) & (factors > 0), factors, 1.0)
    factors = np.where(n_years >= int(min_years), factors, 1.0)
    if factor_bounds is not None:
        factors = np.clip(factors, float(factor_bounds[0]), float(factor_bounds[1]))

    def frame(values: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(
            values,
            index=pd.Index(targets, name="year"),
            columns=pd.Index(_DOY, name="doy"),
        )

    return DoyBiasFactors(
        factors=frame(factors),
        obs_climatology=frame(obs_smooth),
        sim_climatology=frame(sim_smooth),
        n_years=frame(n_years),
        window_days=int(window_days),
        min_years=int(min_years),
        factor_bounds=None if factor_bounds is None else (float(factor_bounds[0]), float(factor_bounds[1])),
        sim_floor=None if sim_floor is None else float(sim_floor),
    )


def apply_doy_factors(
    values: np.ndarray, valid_times: Iterable, factors: np.ndarray
) -> np.ndarray:
    """Multiply ``values`` (time first) by the factor for each valid day of year."""
    data = np.asarray(values, dtype=float)
    factor_row = np.asarray(factors, dtype=float)
    if factor_row.shape != (DAYS_PER_YEAR,):
        raise ValueError(f"Expected {DAYS_PER_YEAR} factors, got {factor_row.shape}.")
    doy = day_of_year_365(valid_times)
    if doy.shape[0] != data.shape[0]:
        raise ValueError("One valid time is needed for each row of `values`.")
    scale = factor_row[doy - 1]
    return data * scale.reshape((-1,) + (1,) * (data.ndim - 1))
