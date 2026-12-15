"""Figures for comparing evaluated runs (``snowda.evaluation.compare``).

One colour per method, the same in every figure: Open loop blue, SIS orange,
SIR aqua, Deterministic neutral grey. Observations are drawn in primary ink.
Improvements are plotted so that up (or right) is always better.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator, Optional, Sequence

import matplotlib as mpl
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.figure import Figure

from snowda.evaluation.compare import (
    CLIMATOLOGY,
    CLIMATOLOGY_COLUMN,
    CLIMATOLOGY_ZERO,
    DEFAULT_REFERENCE,
    DETERMINISTIC,
    ENSEMBLE_ONLY_METRICS,
    METHODS,
    OPEN_LOOP,
    SIR,
    SIS,
    HistoricEntry,
    RunResult,
    improvement,
    lead_days_until,
)

# Reference palette (dataviz skill): categorical slots 1-3 validate all-pairs.
METHOD_COLORS = {
    OPEN_LOOP: "#2a78d6",
    SIS: "#eb6834",
    SIR: "#1baf7a",
    DETERMINISTIC: "#52514e",
    CLIMATOLOGY: "#898781",
}
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"
SURFACE = "#fcfcfb"
CLIMATOLOGY_COLOR = "#898781"
# Diverging: red (worse) - neutral grey - blue (better).
DIVERGING = LinearSegmentedColormap.from_list(
    "better_worse", ["#e34948", "#f0efec", "#2a78d6"]
)

LABELS = {
    "kge": "KGE",
    "nse": "NSE",
    "crps": "CRPS (m³/s)",
    "crpss": "CRPSS vs climatology",
    "mse_skill": "Squared-error skill\nvs climatology",
    "mae_skill": "MAE skill\nvs climatology",
    "anomaly_correlation": "Anomaly correlation",
    "anomaly_std_ratio": "Anomaly size ratio",
    "spread_skill": "Spread / skill",
    "coverage_80": "80 % interval coverage",
    "volume_bias_pct": "Volume bias (%)",
    "volume_mean_abs_error_pct": "Volume |error| (%)",
    "volume_error_pct": "Volume error (%)",
    "volume_correlation": "Volume correlation",
    "peak_bias_pct": "Peak bias (%)",
    "peak_timing_mean_abs_error_days": "Peak timing |error| (d)",
    "crps_mean": "Mean CRPS (m³/s)",
    "volume_crps": "Volume CRPS (m³)",
    "peak_crps": "Peak CRPS (m³/s)",
    "crpss_mean": "CRPSS (pooled over issues and leads)",
    "volume_crpss_mean": "Volume CRPSS",
    "peak_crpss_mean": "Peak CRPSS",
    "volume_spread_skill": "Volume spread / skill",
    "rps": "RPS",
    "rpss": "RPSS vs climatology",
    "roc_auc_below_normal": "ROC area, below normal",
    "roc_auc_above_normal": "ROC area, above normal",
    "rps_mean": "Mean RPS",
    "rpss_mean": "RPSS (pooled over issues and leads)",
    "volume_rps": "Volume RPS",
    "volume_rpss_mean": "Volume RPSS",
    "peak_rps": "Peak RPS",
    "peak_rpss_mean": "Peak RPSS",
    "volume_roc_auc_below_normal": "Volume ROC area, below normal",
    "volume_roc_auc_above_normal": "Volume ROC area, above normal",
    "peak_timing_error_days": "Peak timing error (d)",
    "centre_of_volume_error_days": "Centre-of-volume error (d)",
}
MONTH_TICKS = (0, 31, 61, 92, 123, 151, 182, 212, 243, 273, 304, 335)
MONTH_NAMES = ("Oct", "Nov", "Dec", "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep")
ISSUE_MARKERS = {"03-01": "o", "04-01": "s", "05-01": "^"}


def label(metric: str) -> str:
    return LABELS.get(metric, metric)


@contextmanager
def comparison_style() -> Iterator[None]:
    """Recessive grid and axes, thin marks, system sans."""
    params = {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": BASELINE,
        "axes.labelcolor": INK_SECONDARY,
        "axes.titlecolor": INK,
        "axes.titlesize": 11,
        "axes.titlelocation": "left",
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.7,
        "xtick.color": INK_MUTED,
        "ytick.color": INK_MUTED,
        "xtick.labelcolor": INK_SECONDARY,
        "ytick.labelcolor": INK_SECONDARY,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.frameon": False,
        "legend.fontsize": 8.5,
        "lines.linewidth": 1.6,
        "font.family": "sans-serif",
        "figure.dpi": 110,
        "figure.constrained_layout.use": True,
    }
    with mpl.rc_context(params):
        yield


def _methods_in(values: Sequence[str]) -> list[str]:
    present = set(values)
    return [method for method in METHODS if method in present]


def _zero_line(ax) -> None:
    ax.axhline(0, color=BASELINE, linewidth=1.0, zorder=1)


def _month_axis(ax) -> None:
    ax.set_xticks(MONTH_TICKS)
    ax.set_xticklabels(MONTH_NAMES)
    ax.set_xlim(0, 364)


def _method_legend(fig_or_ax, methods: Sequence[str], **kwargs) -> None:
    handles = [
        plt.Line2D([], [], color=METHOD_COLORS[m], linewidth=2.2, label=m) for m in methods
    ]
    fig_or_ax.legend(handles=handles, **kwargs)


# ---- historic ---------------------------------------------------------------


def _against_climatology(summary: pd.DataFrame, table: pd.DataFrame, metric: str) -> Optional[pd.Series]:
    """Gain of each method over climatology, or None when no benchmark is stored."""
    if metric in CLIMATOLOGY_ZERO:
        return pd.Series(improvement(metric, table[metric], 0.0), index=table.index)
    column = CLIMATOLOGY_COLUMN.get(metric)
    if column and column in summary.columns:
        benchmark = summary.loc[table.index, column]
        if np.isfinite(benchmark.to_numpy(dtype=float)).any():
            return pd.Series(improvement(metric, table[metric], benchmark), index=table.index)
    return None


def plot_scorecard(
    summary: pd.DataFrame,
    metrics: Sequence[str],
    reference: str = DEFAULT_REFERENCE,
    title: str = "",
) -> Figure:
    """Pooled scores per method, coloured by gain over climatology where it is stored.

    Cell text is the score itself. Colour is the gain over observed streamflow
    climatology for scores that have that benchmark (skill scores from zero,
    CRPS from ``crps_climatology``). Other columns are coloured against
    ``reference`` and marked †. Blue is better and red is worse, each column
    scaled by its largest gain or loss.
    """
    with comparison_style():
        table = summary.loc[[m for m in METHODS if m in summary.index], list(metrics)]
        clim_metrics = []
        gain_columns = {}
        for metric in metrics:
            against_clim = _against_climatology(summary, table, metric)
            if against_clim is not None:
                gain_columns[metric] = against_clim
                clim_metrics.append(metric)
            elif reference in table.index:
                gain_columns[metric] = pd.Series(
                    improvement(metric, table[metric], table.loc[reference, metric]),
                    index=table.index,
                )
            else:
                gain_columns[metric] = pd.Series(np.nan, index=table.index)
        gains = pd.DataFrame(gain_columns, index=table.index)
        # A single trace's CRPS is its absolute error, so it stays uncoloured
        # when the column is a comparison with an ensemble run.
        open_loop_columns = [metric for metric in metrics if metric not in clim_metrics]
        for metric in open_loop_columns:
            if metric in ENSEMBLE_ONLY_METRICS and DETERMINISTIC in gains.index:
                gains.loc[DETERMINISTIC, metric] = np.nan
        scale = gains.abs().max().replace(0, np.nan)
        shaded = (gains / scale).fillna(0.0)
        fig, ax = plt.subplots(figsize=(1.15 * len(metrics) + 1.6, 0.55 * len(table) + 1.4))
        ax.imshow(shaded.to_numpy(), cmap=DIVERGING, norm=TwoSlopeNorm(0, -1, 1), aspect="auto")
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for i, method in enumerate(table.index):
            for j, metric in enumerate(metrics):
                value = table.loc[method, metric]
                text = "–" if not np.isfinite(value) else f"{value:.2f}"
                if (
                    method == DETERMINISTIC
                    and metric in open_loop_columns
                    and metric in ENSEMBLE_ONLY_METRICS
                    and np.isfinite(value)
                ):
                    text += "*"
                ax.text(j, i, text, ha="center", va="center", fontsize=8.5, color=INK)
        ax.set_xticks(range(len(metrics)))
        ax.set_xticklabels(
            [label(metric) + ("" if metric in clim_metrics else " †") for metric in metrics],
            rotation=35,
            ha="right",
        )
        ax.set_yticks(range(len(table)))
        ax.set_yticklabels(table.index)
        ax.tick_params(length=0)
        ax.set_title(title or "Scorecard: blue is better than climatology, red is worse")
        notes = []
        if open_loop_columns:
            notes.append(f"† compared with {reference}; no climatology score is stored for that column.")
        if DETERMINISTIC in table.index and any(
            metric in ENSEMBLE_ONLY_METRICS for metric in open_loop_columns
        ):
            notes.append("* single trace: CRPS is its absolute error, not comparable with an ensemble (left uncoloured).")
        if notes:
            fig.text(0.01, 0.0, " ".join(notes), fontsize=8, color=INK_MUTED, ha="left", va="bottom")
    return fig


def _year_baseline(values: pd.DataFrame, metric: str, reference: str) -> pd.Series:
    """Reference score aligned to ``values`` (indexed by water year)."""
    if reference == CLIMATOLOGY:
        if metric in CLIMATOLOGY_ZERO:
            return pd.Series(0.0, index=values.index)
        column = CLIMATOLOGY_COLUMN[metric]
        return values[column]
    return values[metric]


def plot_paired_by_year(
    scores: pd.DataFrame,
    metric: str,
    reference: str = DEFAULT_REFERENCE,
    paired: Optional[pd.DataFrame] = None,
) -> Figure:
    """Gain over the reference in each water year, one panel per method.

    ``reference=CLIMATOLOGY`` uses the climatology benchmark stored on each
    row (or zero, for a skill score) and includes every method.
    """
    with comparison_style():
        stored = reference == CLIMATOLOGY and (
            metric in CLIMATOLOGY_ZERO or CLIMATOLOGY_COLUMN.get(metric) in scores.columns
        )
        if reference == CLIMATOLOGY and not stored and CLIMATOLOGY not in set(scores["method"]):
            reference = OPEN_LOOP
        if stored:
            methods = [m for m in _methods_in(scores["method"]) if m != CLIMATOLOGY]
        else:
            base = scores[scores["method"] == reference].set_index("water_year")
            methods = [m for m in _methods_in(scores["method"]) if m != reference]
        fig, axes = plt.subplots(len(methods), 1, figsize=(11, 2.3 * max(len(methods), 1)), sharex=True, sharey=True, squeeze=False)
        for ax, method in zip(axes[:, 0], methods):
            values = scores[scores["method"] == method].set_index("water_year")
            if stored:
                baseline = _year_baseline(values, metric, reference)
                years = values.index[np.isfinite(values[metric].to_numpy(dtype=float)) & np.isfinite(baseline.to_numpy(dtype=float))]
                gains = improvement(metric, values.loc[years, metric], baseline.loc[years])
            else:
                years = values.index.intersection(base.index)
                gains = improvement(metric, values.loc[years, metric], base.loc[years, metric])
            ax.bar(years, gains, width=0.75, color=METHOD_COLORS[method], linewidth=0)
            _zero_line(ax)
            text = f"{method} vs {reference}"
            if paired is not None:
                row = paired[(paired["method"] == method) & (paired["metric"] == metric)]
                if not row.empty:
                    r = row.iloc[0]
                    ax.axhline(r.mean_improvement, color=INK_SECONDARY, linewidth=1.0, linestyle="--")
                    text += (
                        f": mean {r.mean_improvement:+.3g} (90 % CI {r.ci_lower:+.3g} to "
                        f"{r.ci_upper:+.3g}), better in {r.win_fraction:.0%} of years"
                    )
            ax.set_title(text, fontsize=9.5)
            ax.set_ylabel("Gain")
        axes[-1, 0].set_xlabel("Water year")
        fig.suptitle(f"{label(metric)}: gain over {reference} by water year (up is better)", x=0.01, ha="left", fontsize=11.5)
    return fig


def plot_score_distributions(scores: pd.DataFrame, metrics: Sequence[str]) -> Figure:
    """Per-water-year scores of each method: dots for years, a bar for the median."""
    with comparison_style():
        methods = _methods_in(scores["method"])
        fig, axes = plt.subplots(1, len(metrics), figsize=(3.1 * len(metrics), 3.6), squeeze=False)
        rng = np.random.default_rng(0)
        for ax, metric in zip(axes[0], metrics):
            for i, method in enumerate(methods):
                values = scores.loc[scores["method"] == method, metric].dropna().to_numpy()
                jitter = rng.uniform(-0.18, 0.18, size=values.size)
                ax.scatter(i + jitter, values, s=12, color=METHOD_COLORS[method], alpha=0.65, linewidths=0)
                if values.size:
                    ax.hlines(np.median(values), i - 0.3, i + 0.3, color=INK, linewidth=1.6)
            ax.set_xticks(range(len(methods)))
            ax.set_xticklabels(methods, rotation=25, ha="right")
            ax.set_title(label(metric), fontsize=10)
            if metric in ("crpss", "mse_skill", "mae_skill", "anomaly_correlation", "volume_error_pct"):
                _zero_line(ax)
            ax.grid(axis="x", visible=False)
        fig.suptitle("Melt-season scores per water year (dots) and median (bar)", x=0.01, ha="left", fontsize=11.5)
    return fig


def plot_seasonal_profile(profile: pd.DataFrame) -> Figure:
    """CRPS and bias through the water year, one line per method."""
    with comparison_style():
        fig, (top, bottom) = plt.subplots(2, 1, figsize=(11, 6.2), sharex=True)
        methods = [m for m in _methods_in([m for m, _ in profile.columns]) if m != CLIMATOLOGY]
        days = profile.index.to_numpy()
        for method in methods:
            top.plot(days, profile[(method, "crps")], color=METHOD_COLORS[method], label=method)
            bottom.plot(days, profile[(method, "bias")], color=METHOD_COLORS[method], label=method)
        if (CLIMATOLOGY, "crps") in profile:
            top.plot(days, profile[(CLIMATOLOGY, "crps")], color=CLIMATOLOGY_COLOR, linestyle="--", linewidth=1.3, label=CLIMATOLOGY)
        if (CLIMATOLOGY, "bias") in profile:
            bottom.plot(days, profile[(CLIMATOLOGY, "bias")], color=CLIMATOLOGY_COLOR, linestyle="--", linewidth=1.3, label=CLIMATOLOGY)
        top.set_ylabel("CRPS (m³/s)")
        top.set_title("Error through the water year (15-day mean over shared years)")
        top.legend(ncols=len(methods) + 1, loc="upper left")
        _zero_line(bottom)
        bottom.set_ylabel("Mean bias (m³/s)")
        bottom.set_title("Bias: simulated minus observed")
        _month_axis(bottom)
    return fig


def plot_water_year_comparison(
    entries: Sequence[HistoricEntry],
    water_year: int,
    reference: str = DEFAULT_REFERENCE,
) -> Figure:
    """One panel per method for one water year: 10-90 % band, mean and observation.

    The dashed line is the observed day-of-year climatological mean when
    ``series.nc`` has it. Otherwise it is the mean of ``reference``.
    """
    with comparison_style():
        fig, axes = plt.subplots(len(entries), 1, figsize=(11, 2.5 * len(entries)), sharex=True, sharey=True, squeeze=False)
        climatology = None
        reference_mean = None
        for entry in entries:
            series = entry.run.historic_series
            if series is None:
                continue
            keep = series["water_year"].values == water_year
            times = pd.DatetimeIndex(series["time"].values[keep])
            if climatology is None and "climatology_mean" in series:
                climatology = (times, series["climatology_mean"].values[keep])
            if entry.method == reference:
                reference_mean = (times, series[f"{entry.estimate}_mean"].values[keep])
        for ax, entry in zip(axes[:, 0], entries):
            series = entry.run.historic_series
            if series is None:
                ax.set_title(f"{entry.method}: no series.nc")
                continue
            keep = series["water_year"].values == water_year
            times = pd.DatetimeIndex(series["time"].values[keep])
            color = METHOD_COLORS[entry.method]
            bands = series[f"{entry.estimate}_quantiles"].values[keep]
            if entry.method != DETERMINISTIC:
                ax.fill_between(times, bands[:, 0], bands[:, -1], color=color, alpha=0.18, linewidth=0, label="10–90 %")
            ax.plot(times, series[f"{entry.estimate}_mean"].values[keep], color=color, label=f"{entry.method} mean")
            if climatology is not None:
                ax.plot(*climatology, color=CLIMATOLOGY_COLOR, linewidth=1.1, linestyle="--", label="Climatology")
            elif reference_mean is not None and entry.method != reference:
                ax.plot(*reference_mean, color=METHOD_COLORS[reference], linewidth=1.0, linestyle="--", label=f"{reference} mean")
            ax.plot(times, series["obs"].values[keep], color=INK, linewidth=1.3, label="Observed")
            scores = entry.run.historic_scores
            row = scores[(scores["water_year"] == water_year) & (scores["window"] == "season") & (scores["estimate"] == entry.estimate)]
            title = entry.method
            if not row.empty:
                r = row.iloc[0]
                title += (
                    f" — season KGE {r.kge:.2f}, CRPS {r.crps:.1f}, skill vs clim "
                    f"{r.mse_skill:+.2f}, volume {r.volume_error_pct:+.0f} %"
                )
            ax.set_title(title, fontsize=9.5)
            ax.set_ylabel("m³/s")
            ax.legend(loc="upper left", ncols=4, fontsize=8)
        axes[0, 0].set_ylim(bottom=0)  # shared axis: once, after every panel is drawn
        fig.suptitle(f"Water year {water_year}", x=0.01, ha="left", fontsize=11.5)
    return fig


def plot_pit_histograms(entries: Sequence[HistoricEntry], window: str = "season") -> Optional[Figure]:
    """PIT histogram of each ensemble estimate; flat is calibrated."""
    usable = [
        entry
        for entry in entries
        if entry.run.historic_summary.get("estimates", {}).get(entry.estimate, {}).get(window, {}).get("pit_histogram")
    ]
    if not usable:
        return None
    with comparison_style():
        fig, axes = plt.subplots(1, len(usable), figsize=(3.4 * len(usable), 3.0), sharey=True, squeeze=False)
        for ax, entry in zip(axes[0], usable):
            values = np.asarray(entry.run.historic_summary["estimates"][entry.estimate][window]["pit_histogram"], dtype=float)
            edges = np.linspace(0, 1, values.size + 1)
            ax.bar(edges[:-1], values, width=np.diff(edges) * 0.92, align="edge", color=METHOD_COLORS[entry.method], linewidth=0)
            ax.axhline(1.0 / values.size, color=INK_SECONDARY, linestyle="--", linewidth=1.0)
            ax.set_title(entry.method, fontsize=10)
            ax.set_xlabel("PIT")
            ax.grid(axis="x", visible=False)
        axes[0, 0].set_ylabel("Frequency")
        fig.suptitle("Calibration (melt season): U-shape too narrow, hump too wide, slope biased", x=0.01, ha="left", fontsize=11)
    return fig


def plot_da_diagnostics(runs: dict[str, RunResult]) -> Optional[Figure]:
    """Filter behaviour per assimilating method: N_eff and SWE fit at each update."""
    usable = {m: r for m, r in runs.items() if r.da_updates is not None and not r.da_updates.empty}
    if not usable:
        return None
    with comparison_style():
        fig, axes = plt.subplots(len(usable), 3, figsize=(13, 3.2 * len(usable)), squeeze=False)
        for row, (method, run) in zip(axes, usable.items()):
            updates = run.da_updates
            color = METHOD_COLORS.get(method, INK)
            months = updates["date"].dt.strftime("%m-01")
            for month, marker in ISSUE_MARKERS.items():
                pick = months == month
                row[0].scatter(updates.loc[pick, "date"], updates.loc[pick, "n_eff"], s=16, marker=marker, color=color, label=month)
            if "resampled" in updates and updates["resampled"].any():
                resampled = updates[updates["resampled"].astype(bool)]
                row[0].scatter(resampled["date"], resampled["n_eff"], s=40, facecolors="none", edgecolors=INK, linewidths=0.8, label="resampled")
            row[0].set_title(f"{method}: effective sample size\n", fontsize=10)
            row[0].set_ylabel(f"N_eff (of {int(updates['n_members'].iloc[0])})")
            row[0].set_ylim(bottom=0)
            row[0].legend(ncols=4, fontsize=7.5, loc="lower left", bbox_to_anchor=(0.0, 1.0), borderaxespad=0.1, handletextpad=0.2, columnspacing=0.8)
            if {"prior_mean", "posterior_mean", "obs_swe"} <= set(updates.columns):
                limit = np.nanmax(updates[["prior_mean", "posterior_mean", "obs_swe"]].to_numpy()) * 1.05
                row[1].scatter(updates["obs_swe"], updates["prior_mean"], s=14, color=INK_MUTED, label="prior (equal weights)")
                row[1].scatter(updates["obs_swe"], updates["posterior_mean"], s=14, color=color, label="posterior")
                row[1].plot([0, limit], [0, limit], color=BASELINE, linewidth=1.0)
                row[1].set_xlim(0, limit)
                row[1].set_ylim(0, limit)
                row[1].set_xlabel("Observed SWE (kg/m²)")
                row[1].set_ylabel("Ensemble mean SWE")
                row[1].set_title("SWE fit at updates (assimilated, not independent)", fontsize=10)
                row[1].legend(fontsize=7.5, loc="upper left")
                by_month = updates.assign(month=months).groupby("month")
                residual = pd.DataFrame(
                    {
                        "prior": by_month["innovation"].apply(lambda x: np.sqrt(np.mean(x**2))),
                        "posterior": by_month["posterior_residual"].apply(lambda x: np.sqrt(np.mean(x**2))),
                    }
                )
                x = np.arange(len(residual))
                row[2].bar(x - 0.2, residual["prior"], width=0.38, color=INK_MUTED, label="prior")
                row[2].bar(x + 0.2, residual["posterior"], width=0.38, color=color, label="posterior")
                row[2].set_xticks(x)
                row[2].set_xticklabels([f"Issued {m}" for m in residual.index])
                row[2].set_ylabel("RMS (obs − ensemble mean)")
                row[2].set_title("SWE misfit by update month", fontsize=10)
                row[2].legend(fontsize=7.5)
                row[2].grid(axis="x", visible=False)
    return fig


def plot_swe_comparison(runs: dict[str, RunResult], water_year: int, start_month: int = 10) -> Optional[Figure]:
    """Daily SWE for one water year: one panel per method, with assimilated observations."""
    usable = {m: r for m, r in runs.items() if r.swe_series is not None}
    if not usable:
        return None
    start = pd.Timestamp(year=water_year - 1, month=start_month, day=1)
    end = start + pd.DateOffset(years=1) - pd.Timedelta(days=1)
    with comparison_style():
        fig, axes = plt.subplots(len(usable), 1, figsize=(11, 2.4 * len(usable)), sharex=True, sharey=True, squeeze=False)
        for ax, (method, run) in zip(axes[:, 0], usable.items()):
            series = run.swe_series.sel(time=slice(start, end))
            estimate = "weighted" if "weighted_mean" in series else "ensemble"
            color = METHOD_COLORS.get(method, INK)
            times = pd.DatetimeIndex(series["time"].values)
            bands = series[f"{estimate}_quantiles"].values
            if int(run.swe_series.attrs.get("n_members", 2)) > 1:
                ax.fill_between(times, bands[:, 0], bands[:, -1], color=color, alpha=0.18, linewidth=0, label="10–90 %")
            ax.plot(times, series[f"{estimate}_mean"].values, color=color, label=f"{method} mean")
            if estimate == "weighted":
                ax.plot(times, series["ensemble_mean"].values, color=INK_MUTED, linewidth=1.0, linestyle="--", label="equal-weight mean")
            if "obs_swe" in run.swe_series:
                obs = run.swe_series["obs_swe"].sel(obs_time=slice(start, end))
                ax.scatter(pd.DatetimeIndex(obs["obs_time"].values), obs.values, s=36, marker="*", color=INK, zorder=5, label="assimilated SWE obs")
            ax.set_title(method, fontsize=10)
            ax.set_ylabel("SWE (kg/m²)")
            ax.legend(loc="upper left", ncols=4, fontsize=8)
        axes[0, 0].set_ylim(bottom=0)
        fig.suptitle(f"Snow water equivalent, water year {water_year}", x=0.01, ha="left", fontsize=11.5)
    return fig


# ---- forecast ---------------------------------------------------------------


# Axis year for valid dates. Non-leap, and February 29 is before the issue
# dates, so 1 May falls on the same lead in every year.
_AXIS_YEAR = 2001
_MELT_START = (5, 1)
_MELT_END = (8, 1)


def _valid_dates(init_month: str, lead_days: np.ndarray) -> pd.DatetimeIndex:
    """Calendar date of each lead for an issue on ``init_month`` (``MM-DD``)."""
    month_text, day_text = str(init_month).split("-")
    issue = pd.Timestamp(year=_AXIS_YEAR, month=int(month_text), day=int(day_text))
    return issue + pd.to_timedelta(np.asarray(lead_days), unit="D")


def _melt_season_axis(ax) -> None:
    """Valid-date axis from 1 May through 1 August, labelled by month."""
    ax.set_xlim(pd.Timestamp(_AXIS_YEAR, *_MELT_START), pd.Timestamp(_AXIS_YEAR, *_MELT_END))
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.set_xlabel("Valid date")


def plot_crpss_by_lead(runs: dict[str, RunResult]) -> Figure:
    """CRPSS against climatology from 1 May, one panel per issue month, with 90 % CIs."""
    with comparison_style():
        months = sorted({str(m) for run in runs.values() for m in run.forecast_metrics["init_month"].values})
        fig, axes = plt.subplots(
            1, len(months), figsize=(4.2 * len(months), 3.6), sharex=True, sharey=True, squeeze=False
        )
        for ax, month in zip(axes[0], months):
            start_lead = max(lead_days_until(month, _MELT_START, _AXIS_YEAR), 0)
            for method, run in runs.items():
                metrics = run.forecast_metrics
                if month not in metrics["init_month"].values:
                    continue
                skill = metrics["crpss"].sel(init_month=month)
                lead = np.asarray(skill["lead"].values)
                keep = lead >= start_lead
                dates = _valid_dates(month, lead[keep])
                color = METHOD_COLORS[method]
                if "crpss_ci_lower" in metrics:
                    lower = np.asarray(metrics["crpss_ci_lower"].sel(init_month=month).values)[keep]
                    upper = np.asarray(metrics["crpss_ci_upper"].sel(init_month=month).values)[keep]
                    ax.fill_between(dates, lower, upper, color=color, alpha=0.15, linewidth=0)
                ax.plot(dates, np.asarray(skill.values)[keep], color=color, label=method)
            _zero_line(ax)
            _melt_season_axis(ax)
            ax.set_title(f"Issued {month}", fontsize=10)
        axes[0, 0].set_ylabel("CRPSS vs climatology")
        _method_legend(fig, list(runs), loc="upper right", ncols=len(runs))
        fig.suptitle(
            "Daily-flow forecast skill from 1 May (shaded: 90 % bootstrap CI)",
            x=0.01,
            ha="left",
            fontsize=11.5,
        )
    return fig


def plot_lead_skill_vs_reference(skill: pd.DataFrame, reference: str = DEFAULT_REFERENCE) -> Optional[Figure]:
    """CRPS skill of each method against the reference, in weekly blocks from 1 May."""
    if skill.empty:
        return None
    with comparison_style():
        months = sorted(skill["init_month"].unique())
        fig, axes = plt.subplots(
            1, len(months), figsize=(4.2 * len(months), 3.4), sharex=True, sharey=True, squeeze=False
        )
        for ax, month in zip(axes[0], months):
            rows = skill[skill["init_month"] == month]
            start = pd.Timestamp(_AXIS_YEAR, *_MELT_START)
            for method in _methods_in(rows["method"]):
                part = rows[rows["method"] == method].sort_values("lead_start")
                dates = _valid_dates(month, part["lead_start"].to_numpy())
                keep = dates >= start
                ax.plot(
                    dates[keep],
                    part["skill_vs_reference"].to_numpy()[keep],
                    color=METHOD_COLORS[method],
                    marker="o",
                    markersize=3.5,
                    label=method,
                )
            _zero_line(ax)
            _melt_season_axis(ax)
            ax.set_title(f"Issued {month}", fontsize=10)
        axes[0, 0].set_ylabel(f"CRPS skill vs {reference}")
        _method_legend(fig, _methods_in(skill["method"]), loc="upper right", ncols=3)
        fig.suptitle(
            f"CRPS skill from 1 May, in weekly blocks (above 0 beats {reference})",
            x=0.01,
            ha="left",
            fontsize=11.5,
        )
    return fig


def plot_paired_scatter(scores: pd.DataFrame, metric: str, reference: str = DEFAULT_REFERENCE, scale: float = 1.0, unit: str = "") -> Figure:
    """Each issue's score: reference on x, method on y. Below the diagonal is better (for errors).

    ``reference=CLIMATOLOGY`` puts the climatology error stored on each row on
    x and includes every method. An error score with no stored climatology
    column uses the scored Climatology rows instead, or else the open loop.
    """
    with comparison_style():
        column = CLIMATOLOGY_COLUMN.get(metric) if reference == CLIMATOLOGY else None
        against_climatology = column is not None and column in scores.columns
        if reference == CLIMATOLOGY and not against_climatology and CLIMATOLOGY not in set(scores["method"]):
            reference = OPEN_LOOP
        months = sorted(scores["init_month"].unique())
        methods = [m for m in _methods_in(scores["method"]) if m != CLIMATOLOGY] if against_climatology else [
            m for m in _methods_in(scores["method"]) if m != reference
        ]
        fig, axes = plt.subplots(1, len(months), figsize=(4.0 * len(months), 4.0), squeeze=False)
        base = None if against_climatology else scores[scores["method"] == reference].set_index("init_time")
        for ax, month in zip(axes[0], months):
            limit = 0.0
            for method in methods:
                rows = scores[(scores["method"] == method) & (scores["init_month"] == month)].set_index("init_time")
                if against_climatology:
                    x = rows[column] * scale
                    y = rows[metric] * scale
                else:
                    common = rows.index.intersection(base.index)
                    x = base.loc[common, metric] * scale
                    y = rows.loc[common, metric] * scale
                better = float(np.mean(improvement(metric, y, x) > 0)) if len(x) else np.nan
                ax.scatter(x, y, s=18, color=METHOD_COLORS[method], alpha=0.8, linewidths=0, label=f"{method}: better in {better:.0%}")
                if len(x):
                    limit = max(limit, float(np.nanmax(np.concatenate([np.asarray(x, dtype=float), np.asarray(y, dtype=float)]))))
            ax.plot([0, limit * 1.05], [0, limit * 1.05], color=BASELINE, linewidth=1.0)
            ax.set_xlim(0, limit * 1.05)
            ax.set_ylim(0, limit * 1.05)
            ax.set_aspect("equal")
            ax.set_title(f"Issued {month}", fontsize=10)
            ax.set_xlabel(f"{reference} {unit}")
            ax.legend(loc="upper left", fontsize=8)
        axes[0, 0].set_ylabel(unit or label(metric))
        fig.suptitle(f"{label(metric)} per issue — points below the line beat {reference}", x=0.01, ha="left", fontsize=11.5)
    return fig


def plot_volume_intervals(scores: pd.DataFrame, month: str, scale: float = 1e-9) -> Figure:
    """Forecast-period volume per issue year: 10–90 % interval and median per method, observation as a dot."""
    with comparison_style():
        rows = scores[scores["init_month"] == month]
        methods = _methods_in(rows["method"])
        fig, ax = plt.subplots(figsize=(12, 3.8))
        offsets = np.linspace(-0.25, 0.25, len(methods)) if len(methods) > 1 else [0.0]
        has_quantiles = "volume_q10" in rows
        for offset, method in zip(offsets, methods):
            part = rows[rows["method"] == method]
            years = part["init_time"].dt.year + offset
            color = METHOD_COLORS[method]
            if has_quantiles:
                ax.vlines(years, part["volume_q10"] * scale, part["volume_q90"] * scale, color=color, linewidth=2.0, alpha=0.85)
            ax.scatter(years, part["volume_median"] * scale, s=14, color=color, zorder=3, label=method)
        observed = rows.drop_duplicates("init_time")
        ax.scatter(observed["init_time"].dt.year, observed["volume_obs"] * scale, s=26, color=INK, marker="D", zorder=4, label="Observed")
        ax.set_ylabel("Volume to 1 Aug (km³)")
        ax.set_xlabel("Issue year")
        note = "10–90 % interval and median" if has_quantiles else "median (re-run evaluation for intervals)"
        ax.set_title(f"Seasonal volume forecasts issued {month}: {note}")
        ax.legend(ncols=len(methods) + 1, loc="upper left")
    return fig


def plot_forecast_fans(runs: dict[str, RunResult], init_time: str | pd.Timestamp) -> Optional[Figure]:
    """Forecast quantiles for one issue date, one panel per method."""
    usable = {m: r for m, r in runs.items() if r.forecast_series is not None}
    if not usable:
        return None
    init = pd.Timestamp(init_time)
    with comparison_style():
        fig, axes = plt.subplots(1, len(usable), figsize=(4.4 * len(usable), 3.6), sharey=True, squeeze=False)
        for ax, (method, run) in zip(axes[0], usable.items()):
            series = run.forecast_series
            if init not in pd.DatetimeIndex(series["init_time"].values):
                ax.set_title(f"{method}: no issue on {init:%Y-%m-%d}", fontsize=10)
                continue
            issue = series.sel(init_time=init)
            times = pd.DatetimeIndex(issue["valid_time"].values)
            keep = ~times.isna()
            bands = issue["quantiles"].values[keep]
            color = METHOD_COLORS[method]
            ax.fill_between(times[keep], bands[:, 0], bands[:, -1], color=color, alpha=0.18, linewidth=0, label="10–90 %")
            ax.fill_between(times[keep], bands[:, 1], bands[:, -2], color=color, alpha=0.30, linewidth=0, label="25–75 %")
            ax.plot(times[keep], bands[:, 2], color=color, label="median")
            ax.plot(times[keep], issue["obs"].values[keep], color=INK, linewidth=1.3, label="Observed")
            n_eff = float(issue["n_eff"]) if "n_eff" in issue else np.nan
            ax.set_title(f"{method} (N_eff {n_eff:.0f})", fontsize=10)
            ax.tick_params(axis="x", rotation=30)
        axes[0, 0].set_ylabel("m³/s")
        axes[0, 0].legend(loc="upper left", fontsize=8)
        fig.suptitle(f"Forecast issued {init:%Y-%m-%d}", x=0.01, ha="left", fontsize=11.5)
    return fig


def plot_rank_histograms(runs: dict[str, RunResult]) -> Figure:
    """Rank of the observation in each forecast ensemble, by method and issue month."""
    with comparison_style():
        methods = list(runs)
        months = sorted({str(m) for run in runs.values() for m in run.forecast_metrics["init_month"].values})
        fig, axes = plt.subplots(len(methods), len(months), figsize=(3.6 * len(months), 2.2 * len(methods)), sharex=True, sharey=True, squeeze=False)
        for i, method in enumerate(methods):
            metrics = runs[method].forecast_metrics
            for j, month in enumerate(months):
                ax = axes[i, j]
                if month in metrics["init_month"].values:
                    histogram = metrics["rank_histogram"].sel(init_month=month)
                    ranks = histogram["rank"].values
                    ax.bar(ranks, histogram.values, width=0.9, color=METHOD_COLORS[method], linewidth=0)
                    ax.axhline(1.0 / ranks.size, color=INK_SECONDARY, linestyle="--", linewidth=1.0)
                ax.grid(axis="x", visible=False)
                if i == 0:
                    ax.set_title(f"Issued {month}", fontsize=10)
                if j == 0:
                    ax.set_ylabel(method)
        for ax in axes[-1]:
            ax.set_xlabel("Rank of observation")
        fig.suptitle("Rank histograms (members counted equally; flat is calibrated)", x=0.01, ha="left", fontsize=11.5)
    return fig


def plot_monthly_forecast_skill(summary: pd.DataFrame, metrics: Sequence[str]) -> Figure:
    """Grouped bars per issue month for several skill scores, one bar per method."""
    with comparison_style():
        table = summary.reset_index()
        months = sorted(table["init_month"].unique())
        methods = _methods_in(table["method"])
        fig, axes = plt.subplots(1, len(metrics), figsize=(3.8 * len(metrics), 3.4), squeeze=False)
        width = 0.8 / len(methods)
        for ax, metric in zip(axes[0], metrics):
            for k, method in enumerate(methods):
                part = table[table["method"] == method].set_index("init_month").reindex(months)
                x = np.arange(len(months)) + (k - (len(methods) - 1) / 2) * width
                ax.bar(x, part[metric], width=width * 0.92, color=METHOD_COLORS[method], linewidth=0, label=method)
            _zero_line(ax)
            ax.set_xticks(range(len(months)))
            ax.set_xticklabels([f"Issued {m}" for m in months], fontsize=8)
            ax.set_title(label(metric), fontsize=10)
            ax.grid(axis="x", visible=False)
        _method_legend(fig, methods, loc="upper right", ncols=len(methods))
        fig.suptitle("Forecast skill by issue month", x=0.01, ha="left", fontsize=11.5)
    return fig


def plot_consistency(a: xr.Dataset, b: xr.Dataset, label_a: str, label_b: str, variable: str) -> Figure:
    """Scatter of one daily series from two runs that should match."""
    with comparison_style():
        x, y = xr.align(a[variable], b[variable], join="inner")
        fig, ax = plt.subplots(figsize=(4.2, 4.0))
        ax.scatter(x, y, s=3, color=METHOD_COLORS[OPEN_LOOP], alpha=0.4, linewidths=0)
        limit = float(np.nanmax([x.max(), y.max()]))
        ax.plot([0, limit], [0, limit], color=BASELINE, linewidth=1.0)
        ax.set_xlabel(label_a)
        ax.set_ylabel(label_b)
        ax.set_title(f"{variable}: should lie on the line", fontsize=10)
    return fig


def plot_forecast_pit(runs: dict[str, RunResult]) -> Optional[Figure]:
    """Likelihood-weighted PIT histogram of daily forecast flow, by method and issue month."""
    usable = {m: r for m, r in runs.items() if r.forecast_pit}
    if not usable:
        return None
    with comparison_style():
        months = sorted({month for run in usable.values() for month in run.forecast_pit})
        fig, axes = plt.subplots(len(usable), len(months), figsize=(3.6 * len(months), 2.2 * len(usable)), sharex=True, sharey=True, squeeze=False)
        for i, (method, run) in enumerate(usable.items()):
            for j, month in enumerate(months):
                ax = axes[i, j]
                values = np.asarray(run.forecast_pit.get(month, []), dtype=float)
                if values.size:
                    edges = np.linspace(0, 1, values.size + 1)
                    ax.bar(edges[:-1], values, width=np.diff(edges) * 0.92, align="edge", color=METHOD_COLORS[method], linewidth=0)
                    ax.axhline(1.0 / values.size, color=INK_SECONDARY, linestyle="--", linewidth=1.0)
                ax.grid(axis="x", visible=False)
                if i == 0:
                    ax.set_title(f"Issued {month}", fontsize=10)
                if j == 0:
                    ax.set_ylabel(method)
        for ax in axes[-1]:
            ax.set_xlabel("PIT (member weights applied)")
        fig.suptitle("Forecast calibration with SIS likelihood weights applied (flat is calibrated)", x=0.01, ha="left", fontsize=11.5)
    return fig


def plot_event_skill(summary: pd.DataFrame, prefix: str = "bss_weighted_") -> Optional[Figure]:
    """Brier skill for peak-flow exceedance by return period, per issue month."""
    columns = [c for c in summary.columns if c.startswith(prefix)]
    if not columns:
        return None
    periods = sorted(columns, key=lambda c: int(c[len(prefix):-1]))
    with comparison_style():
        table = summary.reset_index()
        months = sorted(table["init_month"].unique())
        methods = _methods_in(table["method"])
        fig, axes = plt.subplots(1, len(months), figsize=(4.0 * len(months), 3.3), sharey=True, squeeze=False)
        width = 0.8 / len(methods)
        for ax, month in zip(axes[0], months):
            part = table[table["init_month"] == month].set_index("method")
            for k, method in enumerate(methods):
                if method not in part.index:
                    continue
                x = np.arange(len(periods)) + (k - (len(methods) - 1) / 2) * width
                ax.bar(x, part.loc[method, periods].astype(float), width=width * 0.92, color=METHOD_COLORS[method], linewidth=0)
            events = [c.replace(prefix, "n_events_") for c in periods]
            ticks = []
            for column, event in zip(periods, events):
                n = part[event].iloc[0] if event in part else np.nan
                ticks.append(f"{column[len(prefix):-1]}-yr" + ("" if not np.isfinite(n) else f"\n({int(n)} events)"))
            ax.set_xticks(range(len(periods)))
            ax.set_xticklabels(ticks, fontsize=8)
            _zero_line(ax)
            ax.set_title(f"Issued {month}", fontsize=10)
            ax.grid(axis="x", visible=False)
        axes[0, 0].set_ylabel("Brier skill vs climatology")
        _method_legend(fig, methods, loc="upper right", ncols=len(methods))
        fig.suptitle("Peak-flow exceedance forecasts (member weights applied)", x=0.01, ha="left", fontsize=11.5)
    return fig
