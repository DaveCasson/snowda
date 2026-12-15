"""Load evaluated runs and compare them: tables and paired statistics.

Used by ``notebooks/results_processing/compare_runs.ipynb``. Everything here
reads the ``evaluation/`` folder each run writes; no model output is needed.

Runs are grouped by *method*: Deterministic, Open loop, SIS and SIR. Historic
runs are compared on the water years they share, forecast runs on the issue
dates they share. A difference is always ``run - reference`` in the score's
own units; ``improvement`` flips the sign for scores where lower is better,
so a positive improvement always means the run did better.

Forecast scores are the raw ESP scores in ``evaluation/forecast/``. When a run
was scored with the leave-one-out day-of-year correction, the same tables for
the corrected traces are in ``evaluation/forecast_bc/`` and are used only when
that folder is present.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import numpy as np
import pandas as pd
import xarray as xr

from snowda.config.run_modes import FORECAST_MODES

DETERMINISTIC = "Deterministic"
OPEN_LOOP = "Open loop"
SIS = "SIS"
SIR = "SIR"
CLIMATOLOGY = "Climatology"
METHODS = (DETERMINISTIC, OPEN_LOOP, SIS, SIR)

# Skill scores whose zero is observed streamflow climatology.
CLIMATOLOGY_ZERO = frozenset(
    {
        "crpss",
        "mse_skill",
        "mae_skill",
        "anomaly_correlation",
        "crpss_mean",
        "volume_crpss",
        "peak_crpss",
        "volume_crpss_mean",
        "peak_crpss_mean",
    }
)
# Error scores stored beside the climatology error on the same row.
CLIMATOLOGY_COLUMN = {
    "crps": "crps_climatology",
    "crps_mean": "crps_ref_mean",
    "volume_crps": "volume_crps_ref",
    "peak_crps": "peak_crps_ref",
}

METHOD_BY_MODE = {
    "deterministic": DETERMINISTIC,
    "historic_ensemble": OPEN_LOOP,
    "esp_open_loop": OPEN_LOOP,
    "historic_sis": SIS,
    "esp_sis": SIS,
    "historic_sir": SIR,
    "esp_sir": SIR,
}

# Scores where a higher value is better. Every other score is an error.
HIGHER_IS_BETTER = frozenset(
    {
        "kge",
        "nse",
        "rho",
        "pearsonr",
        "crpss",
        "crpss_mean",
        "mse_skill",
        "mae_skill",
        "anomaly_correlation",
        "volume_correlation",
        "volume_crpss",
        "volume_crpss_mean",
        "peak_crpss",
        "peak_crpss_mean",
        "bss",
        "coverage_80",
    }
)
# Scores whose best value is a target rather than an extreme.
TARGET_VALUE = {
    "spread_skill": 1.0,
    "anomaly_std_ratio": 1.0,
    "alpha": 1.0,
    "beta": 1.0,
    "volume_spread_skill": 1.0,
    "coverage_80": 0.8,
    "pbias": 0.0,
    "volume_bias_pct": 0.0,
    "peak_bias_pct": 0.0,
    "volume_error_pct": 0.0,
}


def improvement(metric: str, run: Any, reference: Any) -> Any:
    """Positive when ``run`` is better than ``reference`` on ``metric``."""
    if metric in TARGET_VALUE:
        target = TARGET_VALUE[metric]
        return np.abs(np.asarray(reference) - target) - np.abs(np.asarray(run) - target)
    difference = np.asarray(run) - np.asarray(reference)
    return difference if metric in HIGHER_IS_BETTER else -difference


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv(path: Path, **kwargs) -> Optional[pd.DataFrame]:
    return pd.read_csv(path, **kwargs) if path.is_file() else None


def _open_dataset(path: Path) -> Optional[xr.Dataset]:
    if not path.is_file():
        return None
    with xr.open_dataset(path) as dataset:
        return dataset.load()


@dataclass
class RunResult:
    """One evaluated run, read lazily from its ``evaluation`` folder."""

    case: str
    run_dir: Path
    provenance: dict[str, Any] = field(repr=False)
    record: dict[str, Any] = field(repr=False)

    @property
    def evaluation_dir(self) -> Path:
        return self.run_dir / "evaluation"

    @property
    def run_mode(self) -> Optional[str]:
        return self.record.get("run_mode") or self.provenance.get("run_mode")

    @property
    def method(self) -> str:
        return METHOD_BY_MODE.get(self.run_mode or "", self.case)

    @property
    def is_forecast(self) -> bool:
        return self.run_mode in FORECAST_MODES

    @property
    def failure(self) -> Optional[str]:
        path = self.evaluation_dir / "FAILED.txt"
        return path.read_text(encoding="utf-8").strip() if path.is_file() else None

    @property
    def status(self) -> str:
        if self.failure:
            return "evaluation failed"
        if not self.record:
            return "not evaluated"
        return "ok"

    @cached_property
    def config(self) -> dict[str, Any]:
        return _read_json(self.run_dir / "config.resolved.json")

    # ---- historic --------------------------------------------------------
    @cached_property
    def historic_scores(self) -> Optional[pd.DataFrame]:
        return _read_csv(self.evaluation_dir / "historic" / "scores_by_water_year.csv")

    @cached_property
    def historic_summary(self) -> dict[str, Any]:
        return _read_json(self.evaluation_dir / "historic" / "summary.json")

    @cached_property
    def historic_series(self) -> Optional[xr.Dataset]:
        return _open_dataset(self.evaluation_dir / "historic" / "series.nc")

    @property
    def primary_estimate(self) -> Optional[str]:
        return self.historic_summary.get("primary_estimate") or self.record.get(
            "primary_estimate"
        )

    # ---- forecast --------------------------------------------------------
    @cached_property
    def forecast_scores(self) -> Optional[pd.DataFrame]:
        return _read_csv(
            self.evaluation_dir / "forecast" / "scores_by_issue.csv",
            parse_dates=["init_time"],
        )

    @cached_property
    def forecast_summary(self) -> dict[str, Any]:
        return _read_json(self.evaluation_dir / "forecast" / "summary.json")

    @cached_property
    def forecast_metrics(self) -> Optional[xr.Dataset]:
        return _open_dataset(self.evaluation_dir / "forecast" / "metrics.nc")

    @property
    def forecast_pit(self) -> dict[str, list[float]]:
        """Likelihood-weighted PIT histogram per issue month (may be empty)."""
        return self.forecast_summary.get("pit_histogram_by_issue_month", {})

    @cached_property
    def forecast_series(self) -> Optional[xr.Dataset]:
        return _open_dataset(self.evaluation_dir / "forecast" / "series.nc")

    # ---- bias-corrected forecasts (absent unless forecast_bc/ was written) --
    @property
    def has_bias_correction(self) -> bool:
        """True when leave-one-out day-of-year corrected scores were written."""
        return (self.evaluation_dir / "forecast_bc" / "scores_by_issue.csv").is_file()

    @cached_property
    def forecast_bc_scores(self) -> Optional[pd.DataFrame]:
        return _read_csv(
            self.evaluation_dir / "forecast_bc" / "scores_by_issue.csv",
            parse_dates=["init_time"],
        )

    @cached_property
    def forecast_bc_summary(self) -> dict[str, Any]:
        return _read_json(self.evaluation_dir / "forecast_bc" / "summary.json")

    @cached_property
    def forecast_bc_metrics(self) -> Optional[xr.Dataset]:
        return _open_dataset(self.evaluation_dir / "forecast_bc" / "metrics.nc")

    @cached_property
    def forecast_bc_series(self) -> Optional[xr.Dataset]:
        return _open_dataset(self.evaluation_dir / "forecast_bc" / "series.nc")

    # ---- assimilation and snow -------------------------------------------
    @cached_property
    def da_updates(self) -> Optional[pd.DataFrame]:
        return _read_csv(self.evaluation_dir / "da" / "updates.csv", parse_dates=["date"])

    @cached_property
    def swe_series(self) -> Optional[xr.Dataset]:
        return _open_dataset(self.evaluation_dir / "swe" / "series.nc")


def _run_folders(root: Path) -> Iterable[Path]:
    """Folders holding a ``provenance.json``: ``root/<case>/<run>`` or ``root/<case>``."""
    for provenance in sorted(root.glob("*/provenance.json")):
        yield provenance.parent
    for provenance in sorted(root.glob("*/*/provenance.json")):
        yield provenance.parent


def discover_runs(
    root: str | Path, *, latest_only: bool = True, cases: Optional[Sequence[str]] = None
) -> dict[str, RunResult]:
    """Evaluated runs under ``root``, keyed by case folder name.

    With ``latest_only``, a case with several run folders keeps the one whose
    name sorts last (timestamp run names sort in time order).
    """
    root = Path(root).expanduser()
    found: dict[str, list[Path]] = {}
    for folder in _run_folders(root):
        case = folder.parent.name if folder.parent != root else folder.name
        if cases is not None and case not in cases:
            continue
        found.setdefault(case, []).append(folder)
    runs: dict[str, RunResult] = {}
    for case, folders in sorted(found.items()):
        chosen = sorted(folders, key=lambda path: path.name)
        for folder in chosen[-1:] if latest_only else chosen:
            key = case if latest_only else f"{case}/{folder.name}"
            runs[key] = RunResult(
                case=case,
                run_dir=folder,
                provenance=_read_json(folder / "provenance.json"),
                record=_read_json(folder / "evaluation" / "evaluation.json"),
            )
    if not runs:
        raise FileNotFoundError(f"No run folders with a provenance.json under {root}.")
    return runs


def inventory(runs: dict[str, RunResult]) -> pd.DataFrame:
    """One row per run: what it is, how it was set up, and whether it was scored."""
    rows = []
    for name, run in runs.items():
        cfg = run.config
        forecast = run.forecast_scores
        rows.append(
            {
                "run": name,
                "run_mode": run.run_mode,
                "method": run.method,
                "status": run.status,
                "members": cfg.get("num_ens"),
                "pf_scheme": cfg.get("pf_scheme") if run.method in (SIS, SIR) else None,
                "tempering": cfg.get("tempering_target") if run.method in (SIS, SIR) else None,
                "start": str(cfg.get("start_time", ""))[:10],
                "end": str(cfg.get("end_time", ""))[:10],
                "water_years": (
                    int(run.historic_scores["water_year"].nunique())
                    if run.historic_scores is not None
                    else 0
                ),
                "forecasts": int(len(forecast)) if forecast is not None else 0,
                "bias_corrected": run.has_bias_correction,
                "git_commit": (run.record.get("git_commit") or "")[:8] or None,
                "evaluated": str(run.record.get("timestamp_utc", ""))[:19] or None,
            }
        )
    return pd.DataFrame(rows).set_index("run")


def _evaluation_settings(run: RunResult) -> dict[str, Any]:
    settings = dict(run.record.get("evaluation") or {})
    for key in ("obs_csv", "thresholds_csv"):
        if settings.get(key):
            settings[key] = Path(str(settings[key])).name
    settings.pop("figures", None)
    settings.pop("figures_swe", None)
    settings.pop("swe", None)
    return settings


def consistency_checks(runs: dict[str, RunResult]) -> pd.DataFrame:
    """Settings that must agree for the runs to be comparable.

    Each row is one check: ``ok`` is True when every run that has the setting
    agrees. ``values`` lists the distinct values found.
    """
    scored = {name: run for name, run in runs.items() if run.record or run.historic_scores is not None}
    forecast_runs = {name: run for name, run in scored.items() if run.is_forecast}
    ensemble_runs = {name: run for name, run in scored.items() if run.method != DETERMINISTIC}
    checks = [
        ("simulation period", scored, lambda r: (str(r.config.get("start_time"))[:10], str(r.config.get("end_time"))[:10])),
        ("evaluation settings", scored, lambda r: json.dumps(_evaluation_settings(r), sort_keys=True) if r.record else None),
        ("code version (git commit)", scored, lambda r: (r.record.get("git_commit") or "")[:8] or None),
        ("ensemble members", ensemble_runs, lambda r: r.config.get("num_ens")),
        ("ESP setup", forecast_runs, lambda r: r.config.get("esp")),
        (
            "scored water years",
            scored,
            lambda r: (
                tuple(sorted(r.historic_scores["water_year"].unique()))
                if r.historic_scores is not None
                else None
            ),
        ),
        (
            "forecast issue dates",
            forecast_runs,
            lambda r: (
                tuple(r.forecast_scores["init_time"].dt.strftime("%Y-%m-%d"))
                if r.forecast_scores is not None
                else None
            ),
        ),
    ]
    rows = []
    for label, group, read in checks:
        values = {name: read(run) for name, run in group.items()}
        present = {name: value for name, value in values.items() if value is not None}
        distinct = {json.dumps(value, sort_keys=True, default=str) for value in present.values()}
        rows.append(
            {
                "check": label,
                "ok": len(distinct) <= 1,
                "runs": ", ".join(present) or "-",
                "missing": ", ".join(name for name in group if name not in present) or "-",
                "n_distinct": len(distinct),
            }
        )
    return pd.DataFrame(rows).set_index("check")


# ---- historic -----------------------------------------------------------


@dataclass(frozen=True)
class HistoricEntry:
    """One historic estimate to compare: a run and the estimate within it."""

    method: str
    run: RunResult
    estimate: str

    @property
    def label(self) -> str:
        return self.method


def historic_entries(runs: dict[str, RunResult]) -> list[HistoricEntry]:
    """One historic estimate per method, in ``METHODS`` order.

    Dedicated historic runs are preferred over the historic leg of an ESP run;
    SIR has only the ESP run. The estimate is the run's primary one: the
    weighted estimate for assimilating runs, the ensemble otherwise.
    """
    by_method: dict[str, HistoricEntry] = {}
    ranked = sorted(
        runs.values(),
        key=lambda run: (run.is_forecast, run.case),
    )
    for run in ranked:
        if run.historic_scores is None or run.method not in METHODS:
            continue
        if run.method in by_method:
            continue
        estimate = run.primary_estimate or str(run.historic_scores["estimate"].iloc[0])
        by_method[run.method] = HistoricEntry(run.method, run, estimate)
    return [by_method[method] for method in METHODS if method in by_method]


def historic_scores(entries: Sequence[HistoricEntry], window: str = "season") -> pd.DataFrame:
    """Per-water-year scores of every entry, long format with a ``method`` column."""
    frames = []
    for entry in entries:
        table = entry.run.historic_scores
        rows = table[(table["window"] == window) & (table["estimate"] == entry.estimate)].copy()
        rows.insert(0, "method", entry.method)
        frames.append(rows)
    return pd.concat(frames, ignore_index=True)


# Scores that compare a single trace with an ensemble unfairly (CRPS of one
# trace is its absolute error) or are undefined for one member.
ENSEMBLE_ONLY_METRICS = frozenset({"crps", "crpss", "spread_skill", "coverage_80", "peak_crps", "volume_crps"})

HISTORIC_SUMMARY_METRICS = (
    "kge",
    "nse",
    "crps",
    "crpss",
    "mse_skill",
    "mae_skill",
    "anomaly_correlation",
    "anomaly_std_ratio",
    "spread_skill",
    "coverage_80",
    "volume_bias_pct",
    "volume_mean_abs_error_pct",
    "volume_correlation",
    "peak_bias_pct",
    "peak_timing_mean_abs_error_days",
)


def historic_summary(
    entries: Sequence[HistoricEntry],
    window: str = "season",
    metrics: Sequence[str] = HISTORIC_SUMMARY_METRICS,
) -> pd.DataFrame:
    """Pooled scores, one row per method, from each run's ``summary.json``."""
    rows = {}
    for entry in entries:
        pooled = entry.run.historic_summary.get("estimates", {}).get(entry.estimate, {}).get(window, {})
        rows[entry.method] = {metric: pooled.get(metric, np.nan) for metric in metrics}
        rows[entry.method]["n_water_years"] = pooled.get("n_water_years")
    return pd.DataFrame(rows).T.astype(float)


# Below this many paired water years or issue dates no difference is called clear.
MIN_PAIRED_CASES = 8


@dataclass(frozen=True)
class PairedResult:
    """A paired comparison of one score between a run and a reference."""

    metric: str
    method: str
    reference: str
    n: int
    run_mean: float
    reference_mean: float
    mean_improvement: float
    ci_lower: float
    ci_upper: float
    win_fraction: float
    p_value: float

    @property
    def significant(self) -> bool:
        """The interval excludes zero, with enough cases for an interval to mean much."""
        return bool(self.n >= MIN_PAIRED_CASES and (self.ci_lower > 0 or self.ci_upper < 0))


def paired_comparison(
    run_values: pd.Series,
    reference_values: pd.Series,
    metric: str,
    *,
    method: str = "",
    reference: str = "",
    n_boot: int = 4000,
    block: int = 1,
    ci_level: float = 0.9,
    seed: int = 0,
) -> PairedResult:
    """Mean improvement of ``run`` over ``reference`` on the keys both have.

    The interval is a (block) bootstrap of the mean paired improvement; with
    ``block > 1`` consecutive keys are resampled together, for scores that are
    correlated from one water year or issue date to the next. ``p_value`` is
    the two-sided Wilcoxon signed-rank test of the paired improvements.

    Use it on scores, such as CRPS, rather than on per-case skill (CRPSS):
    the mean difference in per-case skill weights each case by one over its
    reference score. ``paired_skill`` gives the skill of one run against
    another as a ratio of means.
    """
    paired = pd.concat([run_values.rename("run"), reference_values.rename("ref")], axis=1).dropna()
    paired = paired.sort_index()
    gains = np.asarray(improvement(metric, paired["run"], paired["ref"]), dtype=float)
    n = int(gains.size)
    if n == 0:
        nan = float("nan")
        return PairedResult(metric, method, reference, 0, nan, nan, nan, nan, nan, nan, nan)
    rng = np.random.default_rng(seed)
    block = max(1, min(int(block), n))
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    index = (starts[:, :, None] + np.arange(block)[None, None, :]) % n
    means = gains[index.reshape(n_boot, -1)[:, :n]].mean(axis=1)
    alpha = (1.0 - ci_level) / 2.0
    lower, upper = np.quantile(means, [alpha, 1.0 - alpha])
    p_value = float("nan")
    nonzero = gains[gains != 0]
    if nonzero.size >= 5:
        from scipy.stats import wilcoxon

        p_value = float(wilcoxon(nonzero).pvalue)
    return PairedResult(
        metric=metric,
        method=method,
        reference=reference,
        n=n,
        run_mean=float(paired["run"].mean()),
        reference_mean=float(paired["ref"].mean()),
        mean_improvement=float(gains.mean()),
        ci_lower=float(lower),
        ci_upper=float(upper),
        win_fraction=float(np.mean(gains > 0)),
        p_value=p_value,
    )


@dataclass(frozen=True)
class PairedSkill:
    """Skill of a run against a reference run, ``1 - mean(run) / mean(reference)``."""

    metric: str
    method: str
    reference: str
    n: int
    run_mean: float
    reference_mean: float
    skill: float
    ci_lower: float
    ci_upper: float

    @property
    def significant(self) -> bool:
        """The interval excludes zero, with enough cases for an interval to mean much."""
        return bool(self.n >= MIN_PAIRED_CASES and (self.ci_lower > 0 or self.ci_upper < 0))


def paired_skill(
    run_values: pd.Series,
    reference_values: pd.Series,
    metric: str,
    *,
    method: str = "",
    reference: str = "",
    n_boot: int = 4000,
    block: int = 1,
    ci_level: float = 0.9,
    seed: int = 0,
) -> PairedSkill:
    """Skill of ``run`` over ``reference`` on an error score, as a ratio of means.

    ``skill = 1 - mean(run) / mean(reference)`` over the keys both have, for
    a negatively oriented score such as CRPS, volume CRPS or peak CRPS. With
    the open-loop run as ``reference`` this is the CRPSS of a filter against
    the open loop. The interval is a (block) bootstrap that resamples the same
    keys for both runs, so it keeps the pairing.
    """
    if metric in HIGHER_IS_BETTER or metric in TARGET_VALUE:
        raise ValueError(
            f"paired_skill needs an error score where lower is better, not {metric!r}."
        )
    paired = pd.concat([run_values.rename("run"), reference_values.rename("ref")], axis=1)
    paired = paired.replace([np.inf, -np.inf], np.nan).dropna().sort_index()
    run = paired["run"].to_numpy(float)
    ref = paired["ref"].to_numpy(float)
    n = int(run.size)
    nan = float("nan")
    if n == 0 or not ref.mean() > 0:
        return PairedSkill(metric, method, reference, n, nan, nan, nan, nan, nan)
    skill = 1.0 - run.mean() / ref.mean()
    rng = np.random.default_rng(seed)
    block = max(1, min(int(block), n))
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    index = ((starts[:, :, None] + np.arange(block)[None, None, :]) % n).reshape(n_boot, -1)[:, :n]
    with np.errstate(invalid="ignore", divide="ignore"):
        resampled = 1.0 - run[index].mean(axis=1) / ref[index].mean(axis=1)
    alpha = (1.0 - ci_level) / 2.0
    lower, upper = np.nanquantile(resampled, [alpha, 1.0 - alpha])
    return PairedSkill(
        metric=metric,
        method=method,
        reference=reference,
        n=n,
        run_mean=float(run.mean()),
        reference_mean=float(ref.mean()),
        skill=float(skill),
        ci_lower=float(lower),
        ci_upper=float(upper),
    )


def paired_skill_table(
    scores: pd.DataFrame,
    metrics: Sequence[str],
    *,
    key: str,
    reference: str = OPEN_LOOP,
    group: Optional[str] = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """``paired_skill`` of every method against ``reference`` for each error score.

    Same layout as ``paired_table``: ``scores`` is long format with
    ``method``, ``key`` and metric columns, and ``group`` splits the table.
    """
    rows = []
    groups = [(None, scores)] if group is None else list(scores.groupby(group))
    for group_value, frame in groups:
        base = frame[frame["method"] == reference].set_index(key)
        for method in [m for m in METHODS if m in set(frame["method"]) and m != reference]:
            other = frame[frame["method"] == method].set_index(key)
            for metric in metrics:
                if metric not in other or metric not in base:
                    continue
                result = paired_skill(
                    other[metric], base[metric], metric, method=method, reference=reference, **kwargs
                )
                row = result.__dict__ | {"significant": result.significant}
                if group is not None:
                    row = {group: group_value} | row
                rows.append(row)
    return pd.DataFrame(rows)


def paired_table(
    scores: pd.DataFrame,
    metrics: Sequence[str],
    *,
    key: str,
    reference: str = OPEN_LOOP,
    group: Optional[str] = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """Paired comparison of every method against ``reference`` for each metric.

    ``scores`` is long format with ``method``, ``key`` (``water_year`` or
    ``init_time``) and metric columns; ``group`` (e.g. ``init_month``) splits
    the comparison.
    """
    rows = []
    groups = [(None, scores)] if group is None else list(scores.groupby(group))
    for group_value, frame in groups:
        base = frame[frame["method"] == reference].set_index(key)
        for method in [m for m in METHODS if m in set(frame["method"]) and m != reference]:
            other = frame[frame["method"] == method].set_index(key)
            for metric in metrics:
                if metric not in other or metric not in base:
                    continue
                result = paired_comparison(
                    other[metric], base[metric], metric, method=method, reference=reference, **kwargs
                )
                row = result.__dict__ | {"significant": result.significant}
                if group is not None:
                    row = {group: group_value} | row
                rows.append(row)
    return pd.DataFrame(rows)


def climatology_reference_values(frame: pd.DataFrame, metric: str) -> Optional[pd.Series]:
    """Climatology benchmark for ``metric`` on each row of ``frame``.

    Skill scores are measured from zero. Error scores use the climatology
    column stored beside them. ``None`` means this evaluation did not store
    a climatology benchmark for the metric.
    """
    if metric in CLIMATOLOGY_ZERO:
        return pd.Series(0.0, index=frame.index)
    column = CLIMATOLOGY_COLUMN.get(metric)
    if column and column in frame.columns:
        return frame[column]
    return None


def paired_against_climatology(
    scores: pd.DataFrame,
    metrics: Sequence[str],
    *,
    key: str,
    group: Optional[str] = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """Paired comparison of every method with observed streamflow climatology.

    Same table as ``paired_table``. Metrics with no stored climatology
    benchmark are left out, including historic volume and peak scores.
    """
    rows = []
    groups = [(None, scores)] if group is None else list(scores.groupby(group, sort=True))
    for group_value, frame in groups:
        for method in [m for m in METHODS if m in set(frame["method"])]:
            other = frame[frame["method"] == method].set_index(key)
            for metric in metrics:
                if metric not in other:
                    continue
                baseline = climatology_reference_values(other, metric)
                if baseline is None:
                    continue
                result = paired_comparison(
                    other[metric],
                    baseline,
                    metric,
                    method=method,
                    reference=CLIMATOLOGY,
                    **kwargs,
                )
                row = result.__dict__ | {"significant": result.significant}
                if group is not None:
                    row = {group: group_value} | row
                rows.append(row)
    return pd.DataFrame(rows)


def seasonal_error_profile(
    entries: Sequence[HistoricEntry], window_days: int = 15
) -> pd.DataFrame:
    """Mean CRPS and bias by day of water year, smoothed, one column pair per method.

    Water years and days scored by every entry are used, so the profiles are
    comparable. ``climatology`` is the CRPS of the climatological ensemble.
    """
    pieces = {}
    climatology = None
    for entry in entries:
        series = entry.run.historic_series
        if series is None:
            continue
        frame = pd.DataFrame(
            {
                "crps": series[f"{entry.estimate}_crps"].values,
                "bias": series[f"{entry.estimate}_mean"].values - series["obs"].values,
                "clim": series["crps_climatology"].values,
            },
            index=pd.DatetimeIndex(series["time"].values),
        )
        pieces[entry.method] = frame
    if not pieces:
        return pd.DataFrame()
    common = None
    for frame in pieces.values():
        valid = frame.dropna().index
        common = valid if common is None else common.intersection(valid)
    start_month = int(
        entries[0].run.historic_summary.get("water_year_start_month", 10) or 10
    )
    out = {}
    for method, frame in pieces.items():
        frame = frame.loc[common]
        index = pd.DatetimeIndex(frame.index)
        first_year = index.year - (index.month < start_month).astype(int)
        water_year_start = pd.to_datetime(
            {"year": first_year, "month": start_month, "day": 1}
        )
        days = np.asarray((index - pd.DatetimeIndex(water_year_start)).days)
        grouped = frame.groupby(days)
        out[(method, "crps")] = grouped["crps"].mean()
        out[(method, "bias")] = grouped["bias"].mean()
        climatology = grouped["clim"].mean()
    table = pd.DataFrame(out)
    table[("Climatology", "crps")] = climatology
    table = table.sort_index().iloc[:365]
    smoothed = table.rolling(window_days, center=True, min_periods=1).mean()
    smoothed.index.name = "day_of_water_year"
    return smoothed


# ---- forecast -----------------------------------------------------------


class _CorrectedForecast:
    """A forecast run whose forecast attributes read ``evaluation/forecast_bc``."""

    def __init__(self, run: RunResult) -> None:
        self.source = run

    def __getattr__(self, name: str) -> Any:
        return getattr(self.source, name)

    @property
    def forecast_scores(self) -> Optional[pd.DataFrame]:
        return self.source.forecast_bc_scores

    @property
    def forecast_summary(self) -> dict[str, Any]:
        return self.source.forecast_bc_summary

    @property
    def forecast_metrics(self) -> Optional[xr.Dataset]:
        return self.source.forecast_bc_metrics

    @property
    def forecast_series(self) -> Optional[xr.Dataset]:
        return self.source.forecast_bc_series

    @property
    def forecast_pit(self) -> dict[str, list[float]]:
        return self.source.forecast_bc_summary.get("pit_histogram_by_issue_month", {})


def forecast_runs(runs: dict[str, RunResult]) -> dict[str, RunResult]:
    """Forecast runs by method, in ``METHODS`` order, that have scores."""
    by_method = {
        run.method: run
        for run in runs.values()
        if run.is_forecast and run.forecast_scores is not None
    }
    return {method: by_method[method] for method in METHODS if method in by_method}


def bias_corrected_forecast_runs(runs: dict[str, RunResult]) -> dict[str, RunResult]:
    """Forecast runs that have ``forecast_bc/``, read as their corrected scores.

    Methods without a corrected score file are omitted. The returned objects
    behave as forecast runs: ``forecast_scores``, ``forecast_summary``,
    ``forecast_metrics``, ``forecast_series`` and ``forecast_pit`` are the
    corrected products.
    """
    by_method = {
        run.method: _CorrectedForecast(run)
        for run in runs.values()
        if run.is_forecast and run.has_bias_correction
    }
    return {method: by_method[method] for method in METHODS if method in by_method}


def forecast_scores(runs: dict[str, RunResult]) -> pd.DataFrame:
    """Per-issue scores of every forecast run, long format with a ``method`` column."""
    frames = []
    for method, run in runs.items():
        table = run.forecast_scores.copy()
        table.insert(0, "method", method)
        frames.append(table)
    return pd.concat(frames, ignore_index=True)


FORECAST_SUMMARY_METRICS = (
    "crpss_mean",
    "volume_crpss_mean",
    "peak_crpss_mean",
    "volume_bias_pct",
    "volume_mean_abs_error_pct",
    "volume_correlation",
    "volume_spread_skill",
)


def forecast_summary(runs: dict[str, RunResult]) -> pd.DataFrame:
    """Scores per issue month and method, from each run's ``summary.json`` and metrics."""
    rows = []
    for method, run in runs.items():
        months = run.forecast_summary.get("by_issue_month", {})
        metrics = run.forecast_metrics
        for month, values in months.items():
            row = {"init_month": month, "method": method, "n_forecasts": values.get("n_forecasts")}
            row.update({metric: values.get(metric, np.nan) for metric in FORECAST_SUMMARY_METRICS})
            # Likelihood-weighted event skill (evaluations from this version on).
            row.update({k: v for k, v in values.items() if k.startswith(("bss_weighted_", "n_events_"))})
            if metrics is not None and "bss" in metrics and month in metrics["init_month"].values:
                for period in metrics["return_period"].values:
                    row[f"bss_unweighted_{int(period)}y"] = float(
                        metrics["bss"].sel(init_month=month, return_period=period)
                    )
            rows.append(row)
    return pd.DataFrame(rows).set_index(["init_month", "method"]).sort_index()


def lead_skill_against_reference(
    runs: dict[str, RunResult],
    reference: str = OPEN_LOOP,
    *,
    lead_block: int = 7,
) -> pd.DataFrame:
    """CRPS skill of each run against the reference run, by issue month and lead.

    ``1 - mean CRPS(run) / mean CRPS(reference)`` over the issues both have,
    on lead blocks of ``lead_block`` days. Needs ``forecast/series.nc`` with
    ``crps`` (written by evaluations from this version on).
    """
    base = runs.get(reference)
    if base is None or base.forecast_series is None or "crps" not in base.forecast_series:
        return pd.DataFrame()
    rows = []
    for method, run in runs.items():
        if method == reference or run.forecast_series is None or "crps" not in run.forecast_series:
            continue
        a, b = xr.align(run.forecast_series["crps"], base.forecast_series["crps"], join="inner")
        months = run.forecast_series["init_month"].sel(init_time=a["init_time"]).values
        for month in sorted(set(months)):
            pick = months == month
            run_crps = a.isel(init_time=pick)
            ref_crps = b.isel(init_time=pick)
            valid = np.isfinite(run_crps) & np.isfinite(ref_crps)
            blocks = run_crps["lead"] // lead_block
            num = run_crps.where(valid).groupby(blocks).mean(...)
            den = ref_crps.where(valid).groupby(blocks).mean(...)
            skill_by_block = (1.0 - num / den.where(den > 1e-9)).to_series().dropna()
            for block, skill in skill_by_block.items():
                rows.append(
                    {
                        "init_month": month,
                        "method": method,
                        "lead_start": int(block) * lead_block,
                        "skill_vs_reference": float(skill),
                    }
                )
    return pd.DataFrame(rows)


def lead_days_until(init_month: str, when: tuple[int, int] = (5, 1), year: int = 2001) -> int:
    """Days from an issue date ``MM-DD`` to ``when`` in a non-leap ``year``.

    February 29 is before March, so a 1 March, 1 April or 1 May issue has the
    same lead to 1 May in a leap year. Negative when the issue is after ``when``.
    """
    month_text, day_text = str(init_month).split("-")
    issue = pd.Timestamp(year=year, month=int(month_text), day=int(day_text))
    target = pd.Timestamp(year=year, month=when[0], day=when[1])
    return int((target - issue) / pd.Timedelta(days=1))


def lead_skill_against_climatology(
    runs: dict[str, RunResult],
    *,
    lead_block: int = 7,
    start: tuple[int, int] | None = (5, 1),
) -> pd.DataFrame:
    """CRPS skill of each run against observed streamflow climatology, by lead.

    ``1 - mean CRPS(run) / mean CRPS(climatology)`` on lead blocks of
    ``lead_block`` days. Needs ``forecast/series.nc`` with ``crps`` and
    ``crps_ref``. Every method is included, the open loop among them.

    ``start`` drops leads before that month and day and aligns the blocks to
    it, so the first block begins on 1 May. ``None`` keeps every lead, counted
    from the issue date.
    """
    rows = []
    for method, run in runs.items():
        series = run.forecast_series
        if series is None or "crps" not in series or "crps_ref" not in series:
            continue
        run_all = series["crps"]
        ref_all = series["crps_ref"]
        months = series["init_month"].values
        for month in sorted(set(months)):
            pick = months == month
            run_crps = run_all.isel(init_time=pick)
            ref_crps = ref_all.isel(init_time=pick)
            offset = max(lead_days_until(str(month), start), 0) if start else 0
            run_crps = run_crps.isel(lead=run_crps["lead"] >= offset)
            ref_crps = ref_crps.isel(lead=ref_crps["lead"] >= offset)
            if run_crps.sizes.get("lead", 0) == 0:
                continue
            valid = np.isfinite(run_crps) & np.isfinite(ref_crps)
            blocks = (run_crps["lead"] - offset) // lead_block
            num = run_crps.where(valid).groupby(blocks).mean(...)
            den = ref_crps.where(valid).groupby(blocks).mean(...)
            skill_by_block = (1.0 - num / den.where(den > 1e-9)).to_series().dropna()
            for block, skill in skill_by_block.items():
                rows.append(
                    {
                        "init_month": month,
                        "method": method,
                        "lead_start": offset + int(block) * lead_block,
                        "skill_vs_reference": float(skill),
                    }
                )
    return pd.DataFrame(rows)


def bias_correction_effect(
    runs: dict[str, RunResult],
    metrics: Sequence[str],
    *,
    group: str = "init_month",
) -> pd.DataFrame:
    """Paired improvement of bias-corrected scores over the raw scores.

    One row per method, issue month and metric. Positive ``mean_improvement``
    means the correction is better (closer to the target, or higher where
    higher is better). Methods without ``forecast_bc`` are omitted. Issues
    present on only one of the two score files are dropped.
    """
    corrected_runs = bias_corrected_forecast_runs(runs)
    if not corrected_runs:
        return pd.DataFrame()
    raw = forecast_scores({method: view.source for method, view in corrected_runs.items()})
    corrected = forecast_scores(corrected_runs)
    rows = []
    for method in corrected_runs:
        raw_method = raw[raw["method"] == method].set_index("init_time").sort_index()
        corrected_method = corrected[corrected["method"] == method].set_index("init_time").sort_index()
        common = raw_method.index.intersection(corrected_method.index)
        raw_method = raw_method.loc[common]
        corrected_method = corrected_method.loc[common]
        months = [None] if group not in raw_method.columns else sorted(raw_method[group].unique())
        for month in months:
            if month is None:
                raw_part, corrected_part = raw_method, corrected_method
            else:
                raw_part = raw_method[raw_method[group] == month]
                corrected_part = corrected_method.loc[raw_part.index]
            for metric in metrics:
                if metric not in raw_part.columns or metric not in corrected_part.columns:
                    continue
                result = paired_comparison(
                    corrected_part[metric],
                    raw_part[metric],
                    metric,
                    method=method,
                    reference="raw",
                )
                row = result.__dict__ | {"significant": result.significant}
                if month is not None:
                    row = {group: month} | row
                rows.append(row)
    return pd.DataFrame(rows)


# ---- summary text -------------------------------------------------------


def key_findings(
    historic: pd.DataFrame,
    forecast: Optional[pd.DataFrame] = None,
    *,
    reference: str = OPEN_LOOP,
) -> list[str]:
    """Plain-language statements from paired tables, significant results first."""
    labels = {
        "crps": "CRPS",
        "crpss": "CRPSS",
        "mse_skill": "squared-error skill",
        "anomaly_correlation": "anomaly correlation",
        "volume_error_pct": "volume error",
        "volume_crps": "volume CRPS",
        "crps_mean": "mean CRPS",
        "peak_crps": "peak CRPS",
        "volume_crpss": "volume CRPSS",
        "crpss_mean": "mean CRPSS",
        "peak_crpss": "peak CRPSS",
    }

    def describe(row: Any, where: str) -> str:
        if row.n < MIN_PAIRED_CASES:
            head = f"{row.method} vs {reference}: too few cases to judge"
        elif row.significant:
            verdict = "better than" if row.mean_improvement > 0 else "worse than"
            head = f"{row.method} is {verdict} {reference}"
        else:
            head = f"{row.method} is not distinguishable from {reference}"
        test = "" if not np.isfinite(row.p_value) else f"; Wilcoxon p = {row.p_value:.2g}"
        return (
            f"{head} on {labels.get(row.metric, row.metric)} {where}: mean gain "
            f"{row.mean_improvement:+.3g} (90 % CI {row.ci_lower:+.3g} to "
            f"{row.ci_upper:+.3g}), better in {row.win_fraction:.0%} of {row.n} cases{test}."
        )

    lines = []
    if historic is not None and not historic.empty:
        fair = ~(
            (historic["method"] == DETERMINISTIC) & historic["metric"].isin(ENSEMBLE_ONLY_METRICS)
        )
        historic = historic[fair]
        for row in historic.sort_values("significant", ascending=False).itertuples():
            lines.append(describe(row, "(historic, melt season, per water year)"))
    if forecast is not None and not forecast.empty:
        for row in forecast.sort_values("significant", ascending=False).itertuples():
            lines.append(describe(row, f"(forecasts issued {row.init_month})"))
    return lines
