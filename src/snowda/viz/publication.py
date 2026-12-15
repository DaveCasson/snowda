"""Journal figures comparing methods with climatology.

Every figure shows skill against the observed climatology,
``1 - mean(score) / mean(climatology score)``, so zero is climatology, with
the bootstrap interval the tables from ``snowda.evaluation.compare`` carry
(``skill_vs_climatology``, ``seasonal_skill_vs_climatology``,
``lead_skill_vs_climatology``, ``roc_vs_climatology``). Each method keeps one
colour and one marker in every figure, so the figures read in greyscale and
for colour-blind readers. A filled marker is a skill whose interval excludes
zero; a hollow one is not distinguishable from climatology.

Sizes follow common journal columns: 89 mm (single) and 183 mm (double).
Text is 7-8 pt. ``save_publication_figure`` writes an editable vector PDF and
a 600 dpi PNG.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Mapping, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from snowda.evaluation.compare import (
    CLIMATOLOGY,
    DETERMINISTIC,
    METHODS,
    OPEN_LOOP,
    SIR,
    SIS,
)
from snowda.viz.compare_runs import METHOD_COLORS

MM = 1.0 / 25.4
SINGLE_COLUMN = 89 * MM
DOUBLE_COLUMN = 183 * MM

INK = "#191919"
INK_MUTED = "#666666"
GRID = "#e4e4e4"
CLIMATOLOGY_COLOR = "#8c8c8c"

METHOD_MARKERS = {DETERMINISTIC: "D", OPEN_LOOP: "o", SIS: "s", SIR: "^"}

SCORE_LABELS = {
    "crps": "CRPS",
    "rps": "RPS",
    "mse": "MSE",
    "mae": "MAE",
    "volume_crps": "Volume CRPS",
    "peak_crps": "Peak-flow CRPS",
    "crps_mean": "Daily-flow CRPS",
    "rps_mean": "Daily-flow RPS",
    "volume_rps": "Volume RPS",
    "peak_rps": "Peak-flow RPS",
}
SKILL_LABELS = {
    "crps": "CRPSS",
    "rps": "RPSS",
}
EVENT_LABELS = {"below_normal": "Below-normal volume", "above_normal": "Above-normal volume"}
MONTH_ABBR = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


@contextmanager
def publication_style() -> Iterator[None]:
    """Matplotlib settings for journal figures: small sans-serif text, thin lines."""
    with plt.rc_context(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
            "font.size": 8,
            "axes.titlesize": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "axes.linewidth": 0.6,
            "axes.edgecolor": INK,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "lines.linewidth": 1.2,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
            "figure.dpi": 150,
        }
    ):
        yield


def save_publication_figure(fig: Figure, stem: str | Path, dpi: int = 600) -> list[Path]:
    """Write ``<stem>.pdf`` (vector, editable text) and ``<stem>.png`` at ``dpi``."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    paths = []
    # Fonts are resolved when the figure is drawn, so save inside the style:
    # Arial, embedded as TrueType (Type 42) rather than Type 3.
    with publication_style():
        for suffix in (".pdf", ".png"):
            path = stem.with_suffix(suffix)
            fig.savefig(path, dpi=dpi)
            paths.append(path)
    return paths


def _panel_label(ax, index: int, title: str = "") -> None:
    text = f"({chr(ord('a') + index)})"
    if title:
        text += f" {title}"
    ax.set_title(text, loc="left", fontsize=8, pad=4)


def _methods(values: Sequence[str]) -> list[str]:
    present = set(values)
    return [m for m in METHODS if m in present and m != CLIMATOLOGY]


def _climatology_line(ax, *, vertical: bool = False) -> None:
    line = ax.axvline if vertical else ax.axhline
    line(0.0, color=CLIMATOLOGY_COLOR, linewidth=0.8, linestyle="--", zorder=1)


def _method_handles(methods: Sequence[str], *, with_climatology: bool = True) -> list[Line2D]:
    handles = [
        Line2D(
            [], [], color=METHOD_COLORS[m], marker=METHOD_MARKERS.get(m, "o"),
            markersize=4.5, linewidth=1.0, label=m,
        )
        for m in methods
    ]
    if with_climatology:
        handles.append(
            Line2D([], [], color=CLIMATOLOGY_COLOR, linestyle="--", linewidth=0.8,
                   label="Climatology (skill 0)")
        )
    return handles


def _significance_handles() -> list[Line2D]:
    return [
        Line2D([], [], color=INK_MUTED, marker="o", linestyle="", markersize=4,
               label="interval excludes 0"),
        Line2D([], [], color=INK_MUTED, marker="o", linestyle="", markersize=4,
               markerfacecolor="white", label="interval includes 0"),
    ]


def _dot_whisker(ax, x: float, y: float, lower: float, upper: float, method: str,
                 *, horizontal: bool) -> None:
    color = METHOD_COLORS[method]
    excludes_zero = np.isfinite(lower) and np.isfinite(upper) and (lower > 0 or upper < 0)
    if horizontal:
        ax.plot([lower, upper], [y, y], color=color, linewidth=1.0, solid_capstyle="butt", zorder=2)
        point = (x, y)
    else:
        ax.plot([x, x], [lower, upper], color=color, linewidth=1.0, solid_capstyle="butt", zorder=2)
        point = (x, y)
    ax.plot(
        *point, marker=METHOD_MARKERS.get(method, "o"), markersize=4.5, color=color,
        markerfacecolor=color if excludes_zero else "white", markeredgewidth=0.9,
        linestyle="", zorder=3, clip_on=False,
    )


def _clip_below(values: pd.Series | np.ndarray, ylim: Optional[tuple[float, float]]) -> np.ndarray:
    """Values with anything below the lower axis limit set to that limit."""
    data = np.asarray(values, dtype=float)
    if ylim is None:
        return data
    return np.where(np.isfinite(data), np.maximum(data, ylim[0]), np.nan)


def _clipped_note(fig: Figure, clipped: bool, ylim: Optional[tuple[float, float]]) -> None:
    if clipped and ylim is not None:
        fig.text(0.995, 0.005, f"Skill below {ylim[0]:g} is drawn at {ylim[0]:g}.",
                 ha="right", va="bottom", fontsize=6, color=INK_MUTED)


def _month_label(init_month: str) -> str:
    month, day = (int(part) for part in str(init_month).split("-"))
    return f"{day} {MONTH_ABBR[month - 1]}"


def plot_historic_skill(
    panels: Mapping[str, pd.DataFrame],
    metrics: Sequence[str],
    *,
    xlim: Optional[tuple[float, float]] = None,
) -> Figure:
    """Historic skill against climatology, one row per score and one panel per window.

    ``panels`` maps a panel title (such as "Melt season") to a
    ``skill_vs_climatology`` table. Whiskers are the bootstrap interval
    across water years. Skills below the left axis limit are drawn as an
    arrow at the limit with the value written beside it.
    """
    with publication_style():
        n = len(panels)
        fig, axes = plt.subplots(
            1, n, figsize=(DOUBLE_COLUMN if n > 1 else SINGLE_COLUMN, 0.36 * len(metrics) + 0.9),
            sharey=True, squeeze=False, layout="constrained",
        )
        clipped = False
        all_methods = _methods(pd.concat(list(panels.values()))["method"])
        offsets = np.linspace(-0.27, 0.27, max(len(all_methods), 1))
        offset = dict(zip(all_methods, offsets if len(all_methods) > 1 else [0.0]))
        for index, (ax, (title, table)) in enumerate(zip(axes[0], panels.items())):
            _climatology_line(ax, vertical=True)
            low = xlim[0] if xlim else -np.inf
            for i, metric in enumerate(metrics):
                y0 = len(metrics) - 1 - i
                if i % 2 == 0:
                    ax.axhspan(y0 - 0.5, y0 + 0.5, color="#f5f5f5", zorder=0, linewidth=0)
                rows = table[table["metric"] == metric]
                for row in rows.itertuples():
                    if row.method not in offset:
                        continue
                    y = y0 - offset[row.method]
                    if row.skill < low:
                        ax.annotate(
                            f"{row.skill:.2f}", xy=(low, y), xytext=(low + 0.06 * (1 - low), y),
                            va="center", fontsize=6, color=INK_MUTED,
                            arrowprops={"arrowstyle": "->", "color": METHOD_COLORS[row.method], "lw": 0.8},
                        )
                        continue
                    clipped |= bool(row.ci_lower < low)
                    _dot_whisker(ax, row.skill, y, max(row.ci_lower, low), row.ci_upper,
                                 row.method, horizontal=True)
            ax.set_yticks(range(len(metrics)))
            ax.set_yticklabels([SCORE_LABELS.get(m, m) for m in reversed(metrics)])
            ax.set_ylim(-0.6, len(metrics) - 0.4)
            ax.tick_params(axis="y", length=0)
            ax.set_xlabel("Skill relative to climatology")
            if xlim:
                ax.set_xlim(*xlim)
            ax.grid(axis="x", color=GRID, linewidth=0.5)
            ax.set_axisbelow(True)
            _panel_label(ax, index, title)
        fig.legend(
            handles=_method_handles(all_methods) + _significance_handles(),
            loc="outside lower center", ncols=min(len(all_methods) + 3, 6),
        )
        if clipped and xlim:
            fig.text(0.995, 0.005, f"Intervals below {xlim[0]:g} are cut at {xlim[0]:g}.",
                     ha="right", va="bottom", fontsize=6, color=INK_MUTED)
    return fig


def plot_seasonal_skill(
    profiles: Mapping[str, pd.DataFrame],
    *,
    water_year_start_month: int = 10,
    ylim: Optional[tuple[float, float]] = (-1.0, 1.0),
) -> Figure:
    """Skill against climatology through the water year, one panel per score.

    ``profiles`` maps a score (``crps`` or ``rps``) to a
    ``seasonal_skill_vs_climatology`` table. Bands are the bootstrap interval
    across water years. Skill below ``ylim[0]`` (days when climatology is
    nearly exact, such as steady winter baseflow) is drawn at that limit and
    noted on the figure.
    """
    clipped = False
    with publication_style():
        n = len(profiles)
        fig, axes = plt.subplots(
            n, 1, figsize=(DOUBLE_COLUMN, 1.75 * n + 0.5), sharex=True, squeeze=False,
            layout="constrained",
        )
        methods = _methods(pd.concat(list(profiles.values()))["method"])
        # Day of the water year on which each month starts (non-leap year).
        first = pd.Timestamp(2001, water_year_start_month, 1)
        starts = [(first + pd.DateOffset(months=k) - first).days for k in range(12)]
        for index, (ax, (score, table)) in enumerate(zip(axes[:, 0], profiles.items())):
            _climatology_line(ax)
            for method in methods:
                part = table[table["method"] == method].sort_values("day_of_water_year")
                if part.empty:
                    continue
                color = METHOD_COLORS[method]
                clipped |= bool(ylim is not None and (part["skill"] < ylim[0]).any())
                part = part.assign(
                    skill=_clip_below(part["skill"], ylim),
                    ci_lower=_clip_below(part["ci_lower"], ylim),
                    ci_upper=_clip_below(part["ci_upper"], ylim),
                )
                ax.fill_between(part["day_of_water_year"], part["ci_lower"], part["ci_upper"],
                                color=color, alpha=0.18, linewidth=0)
                ax.plot(part["day_of_water_year"], part["skill"], color=color, linewidth=1.2)
                # One marker per month keeps methods apart in greyscale.
                marks = part[part["day_of_water_year"].isin([s + 14 for s in starts])]
                ax.plot(marks["day_of_water_year"], marks["skill"], linestyle="",
                        marker=METHOD_MARKERS.get(method, "o"), markersize=3.5, color=color,
                        clip_on=False)
            ax.set_ylabel(SKILL_LABELS.get(score, f"{score} skill"))
            if ylim:
                ax.set_ylim(*ylim)
            ax.grid(axis="y", color=GRID, linewidth=0.5)
            ax.set_axisbelow(True)
            _panel_label(ax, index)
        last = axes[-1, 0]
        last.set_xticks(starts)
        last.set_xticklabels([MONTH_ABBR[(water_year_start_month - 1 + k) % 12] for k in range(12)])
        last.set_xlim(0, 364)
        last.set_xlabel("Month of water year")
        fig.legend(handles=_method_handles(methods), loc="outside lower center",
                   ncols=len(methods) + 1)
        _clipped_note(fig, clipped, ylim)
    return fig


def plot_forecast_skill_by_month(
    table: pd.DataFrame,
    metrics: Sequence[str],
    *,
    ylim: Optional[tuple[float, float]] = None,
) -> Figure:
    """Forecast skill against climatology by issue month, one panel per score.

    ``table`` is ``skill_vs_climatology(..., group="init_month")``. Whiskers
    are the bootstrap interval across issue dates.
    """
    with publication_style():
        n = len(metrics)
        ncols = 1 if n == 1 else 2
        nrows = int(np.ceil(n / ncols))
        fig, axes = plt.subplots(
            nrows, ncols, figsize=(DOUBLE_COLUMN, 1.85 * nrows + 0.45), sharex=True,
            sharey=True, squeeze=False, layout="constrained",
        )
        methods = _methods(table["method"])
        months = sorted(table["init_month"].unique())
        offsets = np.linspace(-0.22, 0.22, max(len(methods), 1)) if len(methods) > 1 else [0.0]
        offset = dict(zip(methods, offsets))
        for index, (ax, metric) in enumerate(zip(axes.ravel(), metrics)):
            _climatology_line(ax)
            rows = table[table["metric"] == metric]
            for row in rows.itertuples():
                if row.method not in offset:
                    continue
                x = months.index(row.init_month) + offset[row.method]
                _dot_whisker(ax, x, row.skill, row.ci_lower, row.ci_upper, row.method,
                             horizontal=False)
            ax.set_xticks(range(len(months)))
            ax.set_xticklabels([_month_label(m) for m in months])
            ax.set_xlim(-0.5, len(months) - 0.5)
            if ylim:
                ax.set_ylim(*ylim)
            ax.grid(axis="y", color=GRID, linewidth=0.5)
            ax.set_axisbelow(True)
            _panel_label(ax, index, SCORE_LABELS.get(metric, metric))
        for ax in axes[:, 0]:
            ax.set_ylabel("Skill relative to\nclimatology")
        for ax in axes[-1, :]:
            ax.set_xlabel("Issue date")
        for ax in axes.ravel()[n:]:
            ax.axis("off")
        fig.legend(handles=_method_handles(methods) + _significance_handles(),
                   loc="outside lower center", ncols=min(len(methods) + 3, 6))
    return fig


def plot_lead_skill(
    table: pd.DataFrame,
    *,
    lead_block: int = 7,
    score_label: str = "CRPSS",
    ylim: Optional[tuple[float, float]] = (-1.0, 1.0),
) -> Figure:
    """Forecast skill against climatology by lead time, one panel per issue month.

    ``table`` is ``lead_skill_vs_climatology``. Each point is a lead block
    plotted at its centre; bands are the bootstrap interval across issues.
    Skill below ``ylim[0]`` is drawn at that limit and noted on the figure.
    """
    clipped = False
    with publication_style():
        months = sorted(table["init_month"].unique())
        n = len(months)
        ncols = min(n, 3)
        nrows = int(np.ceil(n / ncols))
        fig, axes = plt.subplots(
            nrows, ncols, figsize=(DOUBLE_COLUMN, 1.7 * nrows + 0.45), sharex=True,
            sharey=True, squeeze=False, layout="constrained",
        )
        methods = _methods(table["method"])
        for index, (ax, month) in enumerate(zip(axes.ravel(), months)):
            _climatology_line(ax)
            for method in methods:
                part = table[(table["method"] == method) & (table["init_month"] == month)]
                if part.empty:
                    continue
                part = part.sort_values("lead_start")
                x = (part["lead_start"] + lead_block / 2.0) / 7.0
                color = METHOD_COLORS[method]
                clipped |= bool(ylim is not None and (part["skill"] < ylim[0]).any())
                ax.fill_between(x, _clip_below(part["ci_lower"], ylim),
                                _clip_below(part["ci_upper"], ylim), color=color, alpha=0.18,
                                linewidth=0)
                ax.plot(x, _clip_below(part["skill"], ylim), color=color,
                        marker=METHOD_MARKERS.get(method, "o"), markersize=3, linewidth=1.1,
                        clip_on=False)
            if ylim:
                ax.set_ylim(*ylim)
            ax.grid(axis="y", color=GRID, linewidth=0.5)
            ax.set_axisbelow(True)
            _panel_label(ax, index, f"Issued {_month_label(month)}")
        for ax in axes[:, 0]:
            ax.set_ylabel(score_label)
        for ax in axes[-1, :]:
            ax.set_xlabel("Lead time (weeks)")
        for ax in axes.ravel()[n:]:
            ax.axis("off")
        fig.legend(handles=_method_handles(methods), loc="outside lower center",
                   ncols=len(methods) + 1)
        _clipped_note(fig, clipped, ylim)
    return fig


def plot_roc(curves: pd.DataFrame, areas: pd.DataFrame) -> Figure:
    """ROC of below- and above-normal volume, one curve per method and climatology.

    The legend gives each area under the curve with its bootstrap interval
    across issue dates.
    """
    with publication_style():
        events = [e for e in ("below_normal", "above_normal") if e in set(curves["event"])]
        fig, axes = plt.subplots(
            1, len(events), figsize=(DOUBLE_COLUMN * 0.72, DOUBLE_COLUMN * 0.72 / len(events) + 0.35),
            squeeze=False, layout="constrained",
        )
        level = int(round(100 * float(areas["ci_level"].iloc[0]))) if not areas.empty else 90
        for index, (ax, event) in enumerate(zip(axes[0], events)):
            ax.plot([0, 1], [0, 1], color=GRID, linewidth=0.8, zorder=0)
            handles = []
            for method in [m for m in METHODS if m in set(curves["method"])]:
                part = curves[(curves["method"] == method) & (curves["event"] == event)]
                if part.empty:
                    continue
                area = areas[(areas["method"] == method) & (areas["event"] == event)].iloc[0]
                label = f"{method}  {area.auc:.2f} [{area.ci_lower:.2f}, {area.ci_upper:.2f}]"
                if method == CLIMATOLOGY:
                    (line,) = ax.plot(part["pofd"], part["pod"], color=CLIMATOLOGY_COLOR,
                                      linestyle="--", linewidth=0.9, label=label)
                else:
                    (line,) = ax.plot(part["pofd"], part["pod"], color=METHOD_COLORS[method],
                                      marker=METHOD_MARKERS.get(method, "o"), markersize=2.5,
                                      linewidth=1.1, label=label)
                handles.append(line)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_aspect("equal")
            ax.set_xlabel("False alarm rate")
            ax.set_ylabel("Hit rate")
            ax.legend(handles=handles, loc="lower right", title=f"AUC [{level} % interval]",
                      title_fontsize=6.5, fontsize=6.5, handlelength=1.6)
            _panel_label(ax, index, EVENT_LABELS.get(event, event))
    return fig
