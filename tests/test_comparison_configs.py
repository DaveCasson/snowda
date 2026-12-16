"""The comparison configs must stay aligned, or their scores are not comparable.

Every model in models/ has a local set (runs/<model>_comparison) and an Anvil
set (runs/<model>_comparison_anvil). Within a set the runs must match; the two
sets of one model must match apart from paths; and every model must use the
same period, ensemble, ESP, filter and evaluation settings as Ross lumped.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from snowda.config.run_modes import ASSIMILATION_MODES, FORECAST_MODES, RUN_MODES

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "runs"
MODELS = sorted(path.name for path in (REPO / "models").iterdir() if (path / "SUMMA").is_dir())
CONFIG_DIRS = {
    f"{model}{suffix}": RUNS / f"{model}_comparison{suffix}"
    for model in MODELS
    for suffix in ("", "_anvil")
}
ENSEMBLE_KEYS = (
    "num_ens",
    "base_file_manager",
    "forcing_file_base",
    "ensemble_forcing_mode",
    "ensemble_forcing_dir",
)
FILTER_KEYS = (
    "n_eff_threshold",
    "tempering_target",
    "pf_seed",
    "season_start_month",
    "assimilation_mode",
    "assimilation",
)


def _load(folder: Path) -> dict[str, dict]:
    loaded = {
        path.stem: yaml.safe_load(path.read_text(encoding="utf-8"))
        for path in sorted(folder.glob("*.yaml"))
    }
    assert loaded, f"No comparison configs in {folder}"
    return loaded


@pytest.fixture(scope="module", params=sorted(CONFIG_DIRS))
def configs(request: pytest.FixtureRequest) -> dict[str, dict]:
    return _load(CONFIG_DIRS[request.param])


def _all_equal(values: list) -> bool:
    return all(value == values[0] for value in values)


def test_each_file_is_named_after_its_run_mode(configs: dict[str, dict]) -> None:
    for name, cfg in configs.items():
        assert cfg["run_mode"] == name
        assert name in RUN_MODES
        assert "pf_scheme" not in cfg, "run_mode sets the scheme"
    assert FORECAST_MODES <= set(configs)


def test_period_and_evaluation_are_shared(configs: dict[str, dict]) -> None:
    for key in ("start_time", "end_time", "evaluation"):
        assert _all_equal([cfg[key] for cfg in configs.values()]), key


def test_ensemble_runs_share_members_and_forcing(configs: dict[str, dict]) -> None:
    ensembles = [cfg for name, cfg in configs.items() if name != "deterministic"]
    for key in ENSEMBLE_KEYS:
        # `forcing_file_base` is optional with historic ensemble forcing.
        assert _all_equal([cfg.get(key) for cfg in ensembles]), key


def test_forecast_runs_share_the_esp_block(configs: dict[str, dict]) -> None:
    blocks = [configs[name]["esp"] for name in sorted(FORECAST_MODES)]
    assert _all_equal(blocks)
    assert blocks[0]["n_members"] == configs["esp_sis"]["num_ens"]


def test_assimilating_runs_share_the_filter_settings(configs: dict[str, dict]) -> None:
    runs = [cfg for name, cfg in configs.items() if name in ASSIMILATION_MODES]
    assert len(runs) >= 3
    for key in FILTER_KEYS:
        assert _all_equal([cfg[key] for cfg in runs]), key
    for cfg in runs:
        if "esp" in cfg:
            assert cfg["assimilation"]["dates"] == cfg["esp"]["dates"]


def _without_paths(value):
    """Drop path-valued settings, which differ between machines."""
    if isinstance(value, dict):
        return {
            key: _without_paths(item)
            for key, item in value.items()
            if not (isinstance(item, str) and item.startswith(("/", "..")))
        }
    if isinstance(value, list):
        return [_without_paths(item) for item in value]
    return value


def test_every_model_has_a_local_and_an_anvil_set() -> None:
    assert "ross_lumped" in MODELS
    for name, folder in CONFIG_DIRS.items():
        assert folder.is_dir(), f"{name}: missing {folder}"


@pytest.mark.parametrize("model", MODELS)
def test_anvil_set_matches_the_local_set_apart_from_paths(model: str) -> None:
    local_dir = CONFIG_DIRS[model]
    anvil_dir = CONFIG_DIRS[f"{model}_anvil"]
    local = _load(local_dir)
    anvil = _load(anvil_dir)
    assert set(local) == set(anvil)
    for name in local:
        ours = _without_paths(local[name])
        theirs = _without_paths(anvil[name])
        # One CPU per member on Anvil; the laptop has fewer cores.
        ours.pop("num_workers", None)
        theirs.pop("num_workers", None)
        assert ours == theirs, name
        assert "/Users/" not in (anvil_dir / f"{name}.yaml").read_text()
        assert "/anvil/" not in (local_dir / f"{name}.yaml").read_text()
        assert "/x-dcasson/" not in (local_dir / f"{name}.yaml").read_text()


# Settings that differ between models: names, basin-specific observations, the
# SWE station mapping and the SWE observation error. Everything else must match
# Ross lumped.
_PER_MODEL_KEYS = ("case_name", "model_run_id", "description")


def _shared_settings(cfg: dict) -> dict:
    shared = _without_paths(cfg)
    for key in _PER_MODEL_KEYS:
        shared.pop(key, None)
    # GRU chunking only changes how many CPUs a run uses, not its results,
    # and the right count follows each model's GRU count.
    if shared.pop("gru_chunks", None) is not None:
        shared.pop("num_workers", None)
    for block in (shared, shared.get("esp", {})):
        if isinstance(block.get("mizuroute"), dict):
            block["mizuroute"].pop("case_name", None)
    if "assimilation" in shared:
        # The station mapping and the observation error belong to a basin's
        # stations: the error is estimated from them (scripts/swe_error_budget.py).
        # The months with an update depend on when a basin's stations carry
        # snow information (Chena lumped skips 1 May; ESP dates still match).
        for key in ("hru_stations", "swe_relative_uncertainty", "swe_sigma_floor", "months"):
            shared["assimilation"].pop(key, None)
    return shared


@pytest.mark.parametrize("model", [m for m in MODELS if m != "ross_lumped"])
def test_every_model_uses_the_ross_settings(model: str) -> None:
    ross = _load(CONFIG_DIRS["ross_lumped_anvil"])
    other = _load(CONFIG_DIRS[f"{model}_anvil"])
    assert set(other) == set(ross)
    for name in ross:
        assert _shared_settings(other[name]) == _shared_settings(ross[name]), name
        assert other[name]["case_name"] == f"{model}_{name}"
