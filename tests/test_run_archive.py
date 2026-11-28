"""Bulk model files are tarred after a run; evaluation inputs and diagnostics stay."""

from __future__ import annotations

import tarfile
from pathlib import Path, PurePosixPath

import pytest

from snowda.io.run_archive import (
    ARCHIVE_DIRNAME,
    archive_run_dir,
    archive_run_safely,
    is_kept,
)

KEPT = [
    "provenance.json",
    "config.resolved.yaml",
    "summa_run_plan.json",
    "logs/esp_sis.log",
    "evaluation/evaluation.json",
    "evaluation/historic/figures/hydrograph.png",
    "assimilation/2001_03_01_weights.csv",
    "assimilation/particles.nc",
    "esp/member_map.json",
    "summa/001_1981_08_01_timestep.nc",
    "mizuroute/001_1981_08_01_mizuroute.nc",
    "mizuroute/mizuroute_deterministic.nc",
    "mizuroute/topology.nc",
    "mizuroute/segments/001/1981/topology.nc",
    "esp/001/1982030100/1990/mizuroute/summa_1990.nc",
    "esp/001/1982030100/1990/mizuroute/mizuroute_1990.nc",
    "esp/001/1982030100/1990/mizuroute/topology.nc",
    "esp_intervals/001/1982030100/mizuroute/topology.nc",
]

ARCHIVED = [
    "summa/001_1981_08_01_restart_1981-09-01.nc",
    "states/001/restart.nc",
    "esp_states/001/state.nc",
    "esp/001/1982030100/1990/run_1_timestep.nc",
    "esp/001/1982030100/1990/mizuroute/mizuroute.control",
    "esp/001/1982030100/1990/mizuroute/restart_1990.nc",
    "esp_intervals/001/1982030100/summa_timestep.nc",
    "mizuroute/restart_1982.nc",
    "mizuroute/001/mizuroute.control",
    ".pysumma/esp_trace/fileManager.txt",
    "fileManagers/fileManagerEns001.txt",
]


@pytest.mark.parametrize("path", KEPT)
def test_evaluation_and_diagnostic_files_are_kept(path: str) -> None:
    assert is_kept(PurePosixPath(path))


@pytest.mark.parametrize("path", ARCHIVED)
def test_bulk_model_files_are_archived(path: str) -> None:
    assert not is_kept(PurePosixPath(path))


def _populate(run_dir: Path) -> None:
    for relative in KEPT + ARCHIVED:
        path = run_dir / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(relative, encoding="utf-8")


def test_archive_run_dir_tars_bulk_files_and_keeps_the_rest(tmp_path: Path) -> None:
    _populate(tmp_path)
    summary = archive_run_dir(tmp_path)

    assert summary.files_archived == len(ARCHIVED)
    assert summary.files_kept == len(KEPT)
    for relative in KEPT:
        assert (tmp_path / relative).read_text(encoding="utf-8") == relative
    for relative in ARCHIVED:
        assert not (tmp_path / relative).exists()
    # Folders emptied by archiving are removed.
    assert not (tmp_path / "states").exists()
    assert not (tmp_path / ".pysumma").exists()
    assert not (tmp_path / "esp" / "001" / "1982030100" / "1990" / "mizuroute" / "mizuroute.control").exists()

    archive_dir = tmp_path / ARCHIVE_DIRNAME
    names: dict[str, str] = {}
    for tar_path in archive_dir.glob("*.tar"):
        with tarfile.open(tar_path) as tar:
            for member in tar.getmembers():
                names[member.name] = tar.extractfile(member).read().decode("utf-8")
    assert sorted(names) == sorted(ARCHIVED)
    assert all(content == name for name, content in names.items())
    assert not list(archive_dir.glob("*.partial"))


def test_archives_restore_in_place(tmp_path: Path) -> None:
    _populate(tmp_path)
    archive_run_dir(tmp_path)
    for tar_path in (tmp_path / ARCHIVE_DIRNAME).glob("*.tar"):
        with tarfile.open(tar_path) as tar:
            tar.extractall(tmp_path)
    for relative in ARCHIVED:
        assert (tmp_path / relative).read_text(encoding="utf-8") == relative


def test_archiving_twice_does_not_overwrite_earlier_archives(tmp_path: Path) -> None:
    _populate(tmp_path)
    archive_run_dir(tmp_path)
    (tmp_path / "states" / "002").mkdir(parents=True)
    (tmp_path / "states" / "002" / "restart.nc").write_text("again", encoding="utf-8")
    summary = archive_run_dir(tmp_path)
    assert summary.files_archived == 1
    assert (tmp_path / ARCHIVE_DIRNAME / "states.tar").exists()
    assert (tmp_path / ARCHIVE_DIRNAME / "states.1.tar").exists()


def test_archive_run_safely_respects_the_switch(tmp_path: Path) -> None:
    _populate(tmp_path)
    assert archive_run_safely(tmp_path, False) is None
    for relative in ARCHIVED:
        assert (tmp_path / relative).exists()


def test_archive_failure_keeps_originals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _populate(tmp_path)

    def _broken_open(*_args: object, **_kwargs: object) -> None:
        raise OSError("disk quota exceeded")

    monkeypatch.setattr("snowda.io.run_archive.tarfile.open", _broken_open)
    assert archive_run_safely(tmp_path, True) is None
    for relative in KEPT + ARCHIVED:
        assert (tmp_path / relative).exists()
