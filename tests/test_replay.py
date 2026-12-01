"""Replaying SIS weights from a run's particle and observation records."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from snowda.evaluation.replay import (
    AssimilationRecord,
    hru_observations,
    leave_group_out_scores,
    load_assimilation_record,
    replay_weights,
)

MARCH = pd.Timestamp("2014-03-01")
APRIL = pd.Timestamp("2014-04-01")
NEXT_MARCH = pd.Timestamp("2015-03-01")
SIGMA = 10.0  # the floor; relative uncertainty is too small to matter here
SETTINGS = {"relative_uncertainty": 1e-6, "sigma_floor": SIGMA}


def _particles() -> pd.DataFrame:
    rows = {
        (MARCH, 1): [100.0, 110.0, 120.0],
        (MARCH, 2): [50.0, 70.0, 60.0],
        (APRIL, 1): [130.0, 150.0, 140.0],
        (APRIL, 2): [80.0, 90.0, 85.0],
        (NEXT_MARCH, 1): [90.0, 100.0, 95.0],
        (NEXT_MARCH, 2): [40.0, 45.0, 50.0],
    }
    frame = pd.DataFrame.from_dict(rows, orient="index", columns=["001", "002", "003"])
    frame.index = pd.MultiIndex.from_tuples(frame.index, names=["date", "hru_id"])
    return frame


def _samples() -> pd.DataFrame:
    return pd.DataFrame(
        [
            (MARCH, 1, "A", 104.0),
            (MARCH, 1, "B", 116.0),  # A and B share HRU 1: mean 110
            (MARCH, 2, "C", 55.0),
            (APRIL, 1, "A", 140.0),
            (NEXT_MARCH, 2, "C", 45.0),
        ],
        columns=["date", "hru_id", "station_id", "value"],
    )


def _likelihood(predicted, observed) -> np.ndarray:
    residual = np.asarray(predicted, dtype=float) - observed
    return np.exp(-0.5 * (residual / SIGMA) ** 2)


def _normalised(values) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    return values / values.sum()


def test_replay_multiplies_hrus_and_dates() -> None:
    particles = _particles()
    weights, table = replay_weights(
        particles, hru_observations(_samples()), **SETTINGS
    )
    march = _likelihood(particles.loc[(MARCH, 1)], 110.0) * _likelihood(
        particles.loc[(MARCH, 2)], 55.0
    )
    april = march * _likelihood(particles.loc[(APRIL, 1)], 140.0)
    np.testing.assert_allclose(weights.loc[MARCH], _normalised(march))
    np.testing.assert_allclose(weights.loc[APRIL], _normalised(april))
    assert list(table["n_hru"]) == [2, 1, 1]
    assert table.loc[APRIL, "n_eff"] == pytest.approx(
        1.0 / np.sum(_normalised(april) ** 2)
    )


def test_excluding_a_station_changes_the_hru_mean_or_drops_the_hru() -> None:
    particles = _particles()
    without_b = hru_observations(_samples(), exclude_stations=["B"])
    assert without_b.loc[(MARCH, 1)] == pytest.approx(104.0)
    without_c = hru_observations(_samples(), exclude_stations=["C"])
    assert (MARCH, 2) not in without_c.index
    weights, table = replay_weights(particles, without_c, **SETTINGS)
    np.testing.assert_allclose(
        weights.loc[MARCH], _normalised(_likelihood(particles.loc[(MARCH, 1)], 110.0))
    )
    # No observation is left in the second winter: the weights carried from
    # April stay in force without a season reset.
    assert table.loc[NEXT_MARCH, "n_hru"] == 0
    np.testing.assert_allclose(weights.loc[NEXT_MARCH], weights.loc[APRIL])


def test_season_reset_and_dates_without_observations() -> None:
    particles = _particles()
    observations = hru_observations(_samples(), exclude_stations=["C"])
    weights, table = replay_weights(
        particles, observations, season_start_month=10, **SETTINGS
    )
    # Station C is the only one in the second winter, so nothing is observed
    # there and the new season starts from equal weights.
    np.testing.assert_allclose(weights.loc[NEXT_MARCH], np.full(3, 1 / 3))
    assert bool(table.loc[NEXT_MARCH, "season_reset"])
    assert np.isnan(table.loc[NEXT_MARCH, "tempering_beta"])


def test_without_carry_forward_each_date_is_its_own_likelihood() -> None:
    particles = _particles()
    weights, _ = replay_weights(
        particles,
        hru_observations(_samples(), only_hrus=[1]),
        carry_forward=False,
        **SETTINGS,
    )
    np.testing.assert_allclose(
        weights.loc[APRIL], _normalised(_likelihood(particles.loc[(APRIL, 1)], 140.0))
    )


def test_tempering_keeps_the_target_share_of_prior_n_eff() -> None:
    particles = _particles()
    _, table = replay_weights(
        particles,
        hru_observations(_samples()),
        tempering_target=0.9,
        relative_uncertainty=1e-6,
        sigma_floor=2.0,
    )
    assert table.loc[MARCH, "tempering_beta"] < 1.0
    assert table.loc[MARCH, "n_eff"] == pytest.approx(0.9 * 3, rel=1e-3)


def test_record_round_trip_from_run_files(tmp_path: Path) -> None:
    """The loader reads the files a run writes (see ``run_summa_da``)."""
    folder = tmp_path / "assimilation"
    folder.mkdir()
    particles = _particles()
    samples = _samples()
    for date in (MARCH, APRIL):
        stamp = date.strftime("%Y_%m_%d")
        at_date = particles.xs(date, level="date")
        index = pd.MultiIndex.from_tuples(
            [(hru, date) for hru in at_date.index], names=["hru", "time"]
        )
        pd.DataFrame(at_date.to_numpy(), index=index, columns=at_date.columns).to_csv(
            folder / f"{stamp}_swe_particles.csv"
        )
        rows = samples.loc[samples["date"] == date]
        pd.DataFrame(
            {
                "assimilation_date": date.strftime("%Y-%m-%d %H:%M"),
                "hru_id": rows["hru_id"],
                "station_id": rows["station_id"],
                "time": date.strftime("%Y-%m-%d %H:%M"),
                "swe_model_equivalent": rows["value"],
            }
        ).to_csv(folder / f"{stamp}_swe_obs.csv", index=False)
    record = load_assimilation_record(tmp_path)
    assert list(record.particles.columns) == ["001", "002", "003"]
    replayed, _ = replay_weights(
        record.particles, hru_observations(record.samples), **SETTINGS
    )
    expected, _ = replay_weights(
        particles.loc[[MARCH, APRIL]], hru_observations(samples), **SETTINGS
    )
    np.testing.assert_allclose(replayed.to_numpy(), expected.loc[replayed.index].to_numpy())


def test_leave_group_out_uses_weights_that_never_saw_the_group() -> None:
    particles = _particles()
    record = AssimilationRecord(particles=particles, samples=_samples())
    scores = leave_group_out_scores(record, {"site_c": ["C"]}, **SETTINGS)
    # Station C is on HRU 2 in March 2014 and March 2015.
    assert list(scores["hru_id"]) == [2, 2]
    march = scores.loc[scores["date"] == MARCH].iloc[0]
    members = particles.loc[(MARCH, 2)].to_numpy()
    left_out = _normalised(_likelihood(particles.loc[(MARCH, 1)], 110.0))
    with_c = _normalised(left_out * _likelihood(members, 55.0))
    assert march["observed"] == pytest.approx(55.0)
    assert march["error_open"] == pytest.approx(members.mean() - 55.0)
    assert march["error_left_out"] == pytest.approx(np.sum(left_out * members) - 55.0)
    assert march["error_all"] == pytest.approx(np.sum(with_c * members) - 55.0)
    # CRPS of three equally weighted members, from its definition.
    spread = np.abs(members[:, None] - members[None, :]).mean() / 2.0
    assert march["crps_open"] == pytest.approx(np.abs(members - 55.0).mean() - spread)
