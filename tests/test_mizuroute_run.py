"""mizuRoute subprocess failures keep the program's own output."""

from __future__ import annotations

import subprocess
from datetime import datetime
from pathlib import Path

import pytest

from snowda.adapters import mizuroute


def _completed(returncode: int, stdout: bytes, stderr: bytes) -> subprocess.CompletedProcess[bytes]:
    return subprocess.CompletedProcess(
        args=["route_runoff.exe", "case.control"],
        returncode=returncode,
        stdout=stdout,
        stderr=stderr,
    )


def test_failure_message_includes_stdout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        mizuroute.subprocess,
        "run",
        lambda *args, **kwargs: _completed(1, b"FATAL ERROR: not enough slots\n", b""),
    )

    with pytest.raises(RuntimeError, match="FATAL ERROR: not enough slots") as exc_info:
        mizuroute.run_mizuroute("route_runoff.exe", "case.control")

    message = str(exc_info.value)
    assert "exit 1" in message
    assert "stderr:\n(empty)" in message


def test_launch_drops_slurm_step_id(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, dict[str, str] | None] = {}

    def _run(*args, **kwargs):
        seen["env"] = kwargs.get("env")
        return _completed(0, b"SUCCESSFUL EXECUTION\n", b"")

    monkeypatch.setenv("SLURM_JOBID", "999")
    monkeypatch.setenv("SLURM_NODELIST", "a013")
    monkeypatch.setenv("SLURM_STEP_ID", "0")
    monkeypatch.setenv("SLURM_STEPID", "0")
    monkeypatch.setattr(mizuroute.subprocess, "run", _run)

    mizuroute.run_mizuroute("route_runoff.exe", "case.control", log_stdout=False)

    env = seen["env"]
    assert env is not None
    assert "SLURM_STEP_ID" not in env
    assert "SLURM_STEPID" not in env
    assert env["SLURM_NODELIST"] == "a013"
    assert env["SLURM_JOBID"] == "999"


@pytest.mark.parametrize("token", ["none", "ColdStart"])
def test_cold_start_token_is_not_treated_as_a_state_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, token: str
) -> None:
    from snowda.config.pysummada import MizuRouteEspConfig
    from snowda.workflows.summa_common import (
        _seed_mizuroute_initial_state,
        route_summa_output,
    )

    ancil = tmp_path / "ancil"
    ancil.mkdir()
    (ancil / "param.nml.default").write_text("&KWT\n/\n", encoding="utf-8")
    # A dated restart must not replace an explicit cold start.
    (ancil / "chena.r.1980-08-01-00000.nc").write_bytes(b"restart")
    control = ancil / "mizuroute.control"
    control.write_text(
        f"<fname_state_in>        {token}    !\n"
        "<fname_qsim>              placeholder.nc\n"
        "<case_name>               chena\n"
        "<sim_start>               1980-01-01 00:00:00\n"
        "<sim_end>                 1980-01-02 00:00:00\n"
        "<ancil_dir>               /\n"
        "<input_dir>               /\n"
        "<output_dir>              /\n"
        "<restart_dir>             /\n"
        "<restart_write>           never\n",
        encoding="utf-8",
    )
    mizu = MizuRouteEspConfig(
        executable=tmp_path / "route.exe",
        control_file=control,
        ancil_dir=ancil,
        case_name="chena",
        restart_write="never",
    )
    restart_dir = tmp_path / "restart"
    restart_dir.mkdir()
    seen: dict[str, str | None] = {}

    def fake_run(_executable, control_file, log_stdout=False) -> None:
        seen["state"] = mizuroute.read_control_value(control_file, "fname_state_in")

    monkeypatch.setattr("snowda.workflows.summa_common.run_mizuroute", fake_run)
    state_in = _seed_mizuroute_initial_state(mizu, restart_dir, datetime(1980, 8, 1))
    route_summa_output(
        mizu,
        summa_output=tmp_path / "summa" / "001_1982_08_01_timestep.nc",
        output_dir=tmp_path / "out",
        restart_dir=restart_dir,
        control_name="mizuroute_deterministic.control",
        sim_start=datetime(1980, 8, 1),
        sim_end=datetime(1982, 7, 31, 23),
        state_in=state_in,
    )

    assert state_in is None
    assert list(restart_dir.iterdir()) == []
    assert seen["state"] == token


def test_success_returns_completed_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        mizuroute.subprocess,
        "run",
        lambda *args, **kwargs: _completed(0, b"SUCCESSFUL EXECUTION\n", b""),
    )

    completed = mizuroute.run_mizuroute("route_runoff.exe", "case.control", log_stdout=False)

    assert completed.returncode == 0
