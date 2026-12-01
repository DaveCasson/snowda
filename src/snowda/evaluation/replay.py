"""Recompute SIS weights from a finished run, without rerunning the model.

SIS never changes a member's state, so the weights are a function of the
members' SWE at each assimilation date and of the observations alone. A run
writes both (``assimilation/<date>_swe_particles.csv`` and
``<date>_swe_obs.csv``), so the weights for any subset of its stations can be
replayed here: leave one site out, one HRU alone, or another ``sigma``.

This does not hold for a run that resampled (``pf_scheme: sir``). Resampling
changes the states that later dates are compared with, so a different
station set needs a new run.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from snowda.core.particle_filter import TEMPERING_BETA, ParticleFilterCore
from snowda.evaluation.ensemble_scores import weighted_crps

_OBS_COLUMN = "meas_snw"


@dataclass(frozen=True)
class AssimilationRecord:
    """What a run compared at its SWE updates.

    ``particles`` has one row per ``(date, hru_id)`` and one column per
    member: each member's SWE on that HRU at the assimilation date.
    ``samples`` has one row per station sample used, with columns ``date``,
    ``hru_id``, ``station_id`` and ``value`` (model-equivalent SWE).
    """

    particles: pd.DataFrame
    samples: pd.DataFrame


def load_assimilation_record(run_dir: str | Path) -> AssimilationRecord:
    """Read the particle and observation files of every SWE update in a run."""
    folder = Path(run_dir) / "assimilation"
    particle_frames = []
    for path in sorted(folder.glob("*_swe_particles.csv")):
        frame = pd.read_csv(path)
        if frame.empty:
            continue
        frame = frame.rename(columns={"hru": "hru_id", "time": "date"})
        frame["date"] = pd.to_datetime(frame["date"])
        frame["hru_id"] = frame["hru_id"].astype(int)
        particle_frames.append(frame.set_index(["date", "hru_id"]))
    sample_frames = []
    for path in sorted(folder.glob("*_swe_obs.csv")):
        frame = pd.read_csv(path, dtype={"station_id": str})
        if frame.empty:
            continue
        sample_frames.append(
            pd.DataFrame(
                {
                    "date": pd.to_datetime(frame["assimilation_date"]),
                    "hru_id": frame["hru_id"].astype(int),
                    "station_id": frame["station_id"],
                    "value": frame["swe_model_equivalent"].astype(float),
                }
            )
        )
    if not particle_frames or not sample_frames:
        raise FileNotFoundError(
            f"No *_swe_particles.csv and *_swe_obs.csv pairs in {folder}"
        )
    particles = pd.concat(particle_frames).sort_index()
    particles.columns = [str(column) for column in particles.columns]
    samples = pd.concat(sample_frames, ignore_index=True)
    return AssimilationRecord(particles=particles.astype(float), samples=samples)


def hru_observations(
    samples: pd.DataFrame,
    *,
    exclude_stations: Iterable[str] = (),
    only_hrus: Optional[Iterable[int]] = None,
) -> pd.Series:
    """Mean sample value per ``(date, hru_id)``, as the run computes it.

    ``exclude_stations`` drops stations before averaging, so an HRU that
    loses every station drops out. ``only_hrus`` keeps the named HRUs.
    """
    excluded = {str(station) for station in exclude_stations}
    kept = samples.loc[~samples["station_id"].astype(str).isin(excluded)]
    if only_hrus is not None:
        kept = kept.loc[kept["hru_id"].isin({int(hru) for hru in only_hrus})]
    return kept.groupby(["date", "hru_id"])["value"].mean().sort_index()


def replay_weights(
    particles: pd.DataFrame,
    observations: pd.Series,
    *,
    relative_uncertainty: float,
    sigma_floor: float,
    tempering_target: Optional[float] = None,
    season_start_month: Optional[int] = None,
    carry_forward: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sequential SIS weights for ``observations``, and one diagnostic row per date.

    ``particles`` and ``observations`` are indexed by ``(date, hru_id)``
    (``AssimilationRecord.particles`` and ``hru_observations``). Each date is
    updated with ``ParticleFilterCore.update_particle_weights``, the function
    the run itself calls, with the same carry-forward and season reset.

    Every date in ``particles`` gets a row of weights. A date with no
    observation keeps the weights in force: the carried ones, or equal
    weights at the start of a season. ``carry_forward=False`` starts every
    date from equal weights, which gives each date's own likelihood.

    The table has ``n_hru`` (HRUs observed), ``n_eff``, ``tempering_beta``
    (NaN without an update) and ``season_reset``.
    """
    core = ParticleFilterCore()
    members = [str(column) for column in particles.columns]
    equal = np.full(len(members), 1.0 / len(members))
    observed_dates = set(observations.index.get_level_values(0))
    prior: Optional[pd.DataFrame] = None
    weight_rows: dict[pd.Timestamp, np.ndarray] = {}
    table_rows: list[dict[str, object]] = []
    for date in particles.index.get_level_values(0).unique().sort_values():
        season_prior = core.season_prior(prior, date, season_start_month)
        season_reset = prior is not None and season_prior is None
        prior = season_prior if carry_forward else None
        beta = float("nan")
        n_hru = 0
        if date in observed_dates:
            at_date = observations.xs(date, level=0)
            hru_ids = [
                int(hru)
                for hru in at_date.index
                if (date, hru) in particles.index and np.isfinite(at_date[hru])
            ]
            n_hru = len(hru_ids)
        if n_hru:
            index = pd.MultiIndex.from_tuples(
                [(hru, date) for hru in hru_ids], names=["hru", "time"]
            )
            member_swe = pd.DataFrame(
                particles.loc[[(date, hru) for hru in hru_ids]].to_numpy(),
                index=index,
                columns=members,
            )
            measurements = pd.DataFrame(
                {
                    "hruId": hru_ids,
                    _OBS_COLUMN: [float(at_date[hru]) for hru in hru_ids],
                },
                index=index,
            )
            weights = core.update_particle_weights(
                member_swe,
                measurements,
                end_date_current_run=date,
                hru_index=pd.DataFrame({"hruId": hru_ids}),
                ens_label_array=members,
                obs_column=_OBS_COLUMN,
                relative_uncertainty=relative_uncertainty,
                sigma_floor=sigma_floor,
                prior_weights=prior,
                tempering_target=tempering_target,
            )
            beta = float(weights.attrs[TEMPERING_BETA])
            prior = core.next_prior(weights, resampled=False)
        row = equal if prior is None else prior.iloc[0].to_numpy(dtype=float)
        weight_rows[date] = row
        table_rows.append(
            {
                "date": date,
                "n_hru": n_hru,
                "n_eff": float(1.0 / np.sum(np.square(row))),
                "tempering_beta": beta,
                "season_reset": bool(season_reset),
            }
        )
    weights_frame = pd.DataFrame.from_dict(weight_rows, orient="index", columns=members)
    weights_frame.index.name = "date"
    return weights_frame, pd.DataFrame(table_rows).set_index("date")


def leave_group_out_scores(
    record: AssimilationRecord,
    groups: Mapping[str, Sequence[str]],
    **settings,
) -> pd.DataFrame:
    """Score each group of stations against weights that never saw it.

    ``groups`` maps a name to the stations held out together. Stations that
    share a site, or sit in neighbouring HRUs of one site, belong in one
    group: holding out one of them alone leaves its twin assimilated.
    ``settings`` are passed to ``replay_weights``.

    One row per group, date and held-out HRU. ``observed`` is the mean of the
    held-out stations on that HRU. Each estimate has a CRPS and the error of
    its weighted mean:

    - ``open``: equal weights, the open loop;
    - ``left_out``: weights from every station outside the group. This is
      the independent test;
    - ``all``: weights from every station, the held-out ones included. Not
      independent; it shows the most the filter could do at that HRU.
    """
    members = list(record.particles.columns)
    all_weights, _ = replay_weights(
        record.particles, hru_observations(record.samples), **settings
    )
    rows: list[dict[str, object]] = []
    for name, stations in groups.items():
        held = {str(station) for station in stations}
        inside = record.samples.loc[record.samples["station_id"].astype(str).isin(held)]
        if inside.empty:
            continue
        targets = hru_observations(inside)
        left_out, _ = replay_weights(
            record.particles,
            hru_observations(record.samples, exclude_stations=held),
            **settings,
        )
        estimates = {
            "open": pd.DataFrame(
                1.0 / len(members), index=all_weights.index, columns=members
            ),
            "left_out": left_out,
            "all": all_weights,
        }
        for (date, hru_id), observed in targets.items():
            if (date, hru_id) not in record.particles.index:
                continue
            values = record.particles.loc[(date, hru_id)].to_numpy(dtype=float)[None, :]
            row: dict[str, object] = {
                "group": name,
                "date": date,
                "hru_id": int(hru_id),
                "observed": float(observed),
            }
            for label, weights in estimates.items():
                w = weights.loc[date].to_numpy(dtype=float)[None, :]
                row[f"crps_{label}"] = float(
                    weighted_crps(values, w, np.asarray([observed]))[0]
                )
                row[f"error_{label}"] = float(np.sum(values * w) - observed)
            rows.append(row)
    return pd.DataFrame(rows)
