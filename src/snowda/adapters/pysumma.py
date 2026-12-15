from __future__ import annotations

import os
import shutil
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Optional

from snowda.utils.logging import get_logger

log = get_logger(__name__)

# HDF5, through netCDF4, is not safe to call from two threads at once.
# SUMMA setup and the ESP time-shift take this lock. Waiting on summa.exe does not.
netcdf_lock = threading.Lock()


def _require_pysumma() -> Any:
    try:
        import pysumma as ps  # type: ignore
    except Exception as e:  # pragma: no cover - optional dependency
        raise ImportError(
            "pysumma is required for SUMMA integration. Install from "
            "https://github.com/CH-Earth/pysumma"
        ) from e
    return ps


def get_file_manager_value(file_manager_path: str, key: str) -> str:
    """Read a value from a SUMMA file manager using pysumma."""
    ps = _require_pysumma()
    fm = ps.FileManager(file_manager_path)
    return str(fm.get_value(key))


_PYSUMMA_FILE_EDITS = (
    "decisions",
    "parameters",
    "output_control",
    "attributes",
    "trial_parameters",
)


def _config_rewrites_files(config: Dict[str, Any], *, write_config: bool, write_manager: bool) -> bool:
    if write_config or write_manager:
        return True
    return any(config.get(key) for key in _PYSUMMA_FILE_EDITS)


def _close_dataset(dataset: Any) -> None:
    if dataset is None:
        return
    try:
        dataset.close()
    except Exception:
        pass


def _release_loaded_datasets(simulation: Any) -> None:
    """Drop datasets pysumma already closed.

    ``FileManager`` stores attributes, trial parameters, and the initial
    state after a ``with xr.open_dataset`` block. Garbage collection then
    closes those NetCDF ids again and prints ``NetCDF: Not a valid ID``.
    """
    manager = getattr(simulation, "manager", None)
    if manager is None:
        return
    for name in ("_local_attrs", "_trial_params", "_init_cond"):
        dataset = getattr(manager, name, None)
        _close_dataset(dataset)
        if dataset is not None:
            setattr(manager, name, None)


def _drop_simulation_datasets(simulation: Any) -> None:
    """Drop the datasets ``start`` used to stage settings.

    The simulation object keeps aliases of the manager datasets, and
    ``create_backup`` keeps another copy. Those have to be closed before
    the NetCDF lock is released, or a later garbage collection closes them
    while another worker is writing.
    """
    _release_loaded_datasets(simulation)
    for name in ("local_attributes", "trial_params", "initial_conditions"):
        dataset = getattr(simulation, name, None)
        _close_dataset(dataset)
        if dataset is not None:
            setattr(simulation, name, None)
    backup = getattr(simulation, "backup", None)
    if not isinstance(backup, dict):
        return
    manager = backup.get("manager")
    if manager is not None:
        for name in ("_local_attrs", "_trial_params", "_init_cond"):
            dataset = getattr(manager, name, None)
            _close_dataset(dataset)
            if dataset is not None:
                setattr(manager, name, None)
    backup.clear()


def _prepare_simulation(
    ps: Any,
    summa_exe: str,
    config: Dict[str, Any],
    *,
    write_config: bool,
    write_manager: bool,
) -> Any:
    file_manager = config.get("file_manager")
    if not file_manager:
        raise ValueError("Ensemble member config is missing file_manager.")
    simulation = ps.Simulation(summa_exe, file_manager, False)
    # Member runs read the file manager already written to disk. Loading the
    # shared NetCDF settings in this process makes xarray close them twice.
    if _config_rewrites_files(config, write_config=write_config, write_manager=write_manager):
        simulation.initialize()
        simulation.apply_config(config)
        _release_loaded_datasets(simulation)
    return simulation


_SUMMA_SUCCESS = "FORTRAN STOP: finished simulation successfully."


def _finish_simulation(simulation: Any) -> None:
    """Wait for ``summa.exe`` and record its status without opening NetCDF.

    pysumma's ``Simulation.monitor`` opens every new output file on the
    calling thread. Ensemble workers finish together, so those opens overlap.
    The HDF5 library behind netCDF4 is not thread-safe, and that overlap
    segfaults the process. snowda reads the output files later, one member
    at a time.
    """
    process = getattr(simulation, "process", None)
    if process is None:
        if getattr(simulation, "status", None) in {"Success", "Error"}:
            return
        raise RuntimeError("SUMMA simulation has no process to wait on.")
    stdout, stderr = process.communicate()
    if isinstance(stdout, bytes):
        stdout = stdout.decode("utf-8", "ignore")
    if isinstance(stderr, bytes):
        stderr = stderr.decode("utf-8", "ignore")
    simulation.stdout = "" if stdout is None else stdout
    simulation.stderr = "" if stderr is None else stderr
    simulation.status = (
        "Success" if _SUMMA_SUCCESS in simulation.stdout else "Error"
    )
    simulation._output = None


def _path_is_within(path: str, parent: str) -> bool:
    path = path.rstrip("/")
    parent = parent.rstrip("/")
    return path == parent or path.startswith(parent + os.sep)


def _retarget_staging_manager(simulation: Any) -> None:
    """Keep pysumma's settings rewrite pointed at the real settings directory.

    ``Simulation._write_configuration`` replaces the file manager's parent
    directory inside ``settingsPath``. Ensemble file managers live in the
    run directory, so that parent is not a prefix of ``settingsPath`` and the
    replace would write decisions, attributes, and forcing lists back into
    the model settings. The in-memory manager path is moved to
    ``<settingsPath>/<file name>`` for that replace only. ``config_path``
    stays ``<run_dir>/.pysumma``, so the staged tree is still written there.
    """
    manager = getattr(simulation, "manager", None)
    manager_path = getattr(simulation, "manager_path", None)
    if manager is None or manager_path is None:
        return
    settings_value = str(manager.get_value("settingsPath"))
    settings = os.path.abspath(os.path.realpath(settings_value))
    parent = str(Path(manager_path).parent)
    if _path_is_within(settings, parent):
        return
    simulation.manager_path = Path(settings) / Path(manager_path).name


def _bind_summa_cwd(simulation: Any) -> None:
    """Launch ``summa.exe`` in the directory that contains the ``-m`` file."""

    def _run_local(
        self: Any,
        run_suffix: str,
        processes: int = 1,
        prerun_cmds: list[str] | None = None,
        startGRU: Any = None,
        countGRU: Any = None,
        iHRU: Any = None,
        freq_restart: Any = None,
        progress: Any = None,
    ) -> None:
        run_cmd = self._gen_summa_cmd(
            run_suffix,
            processes,
            prerun_cmds,
            startGRU,
            countGRU,
            iHRU,
            freq_restart,
            progress,
        )
        # Read the path at launch. ``write_config`` may have replaced it
        # with the staged file manager under ``<run_dir>/.pysumma``.
        cwd = str(Path(self.manager_path).parent)
        self.process = subprocess.Popen(
            run_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            shell=True,
            cwd=cwd,
        )
        self.status = "Running"

    simulation._run_local = _run_local.__get__(simulation, type(simulation))


def _run_prepared_simulation(name: str, simulation: Any, run_kwargs: Dict[str, Any]) -> None:
    log.info("SUMMA member %s running", name)
    # ``start`` launches the process. ``run`` would also open the NetCDF
    # output on this worker thread.
    if run_kwargs.get("write_config"):
        _retarget_staging_manager(simulation)
    _bind_summa_cwd(simulation)
    simulation.start(**run_kwargs)
    _finish_simulation(simulation)


def _ensemble_summary(simulations: Dict[str, Any]) -> Dict[str, list[str]]:
    success: list[str] = []
    error: list[str] = []
    other: list[str] = []
    for name, simulation in simulations.items():
        status = getattr(simulation, "status", "Unknown")
        if status == "Success":
            success.append(name)
        elif status == "Error":
            error.append(name)
        else:
            other.append(name)
    return {"Success": success, "Error": error, "Other": other}


def run_ensemble(
    summa_exe: str,
    ens_config: Dict[str, Dict[str, str]],
    *,
    num_workers: int = 5,
    run_option: str = "local",
    run_suffix: Optional[str] = None,
    freq_restart: str = "e",
    progress: Optional[str] = None,
    write_config: bool = False,
    log_stdout: bool = False,
) -> Dict[str, Any]:
    """Run SUMMA members in a thread pool and return summary metadata.

    Each member is a separate ``summa.exe`` process. Threads only wait on
    those processes and do not open the NetCDF output. pysumma's dask
    ensemble is not used: its workers exit when spawned from a Jupyter
    kernel, and the gather then waits forever.
    """
    ps = _require_pysumma()
    total = len(ens_config)
    workers = max(1, min(num_workers, total or 1))
    log.info(
        "SUMMA ensemble starting: %s members, %s workers, suffix %s",
        total,
        workers,
        run_suffix,
    )
    write_manager = False
    simulations = {
        name: _prepare_simulation(
            ps,
            summa_exe,
            config,
            write_config=write_config,
            write_manager=write_manager,
        )
        for name, config in ens_config.items()
    }
    run_kwargs: Dict[str, Any] = {
        "run_option": run_option,
        "run_suffix": run_suffix,
        "freq_restart": freq_restart,
        "write_config": write_config,
        "write_manager": write_manager,
    }
    if progress is not None:
        run_kwargs["progress"] = progress
    finished = 0
    errors = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(_run_prepared_simulation, name, simulation, run_kwargs): name
            for name, simulation in simulations.items()
        }
        for future in as_completed(futures):
            name = futures[future]
            try:
                future.result()
            except Exception:
                finished += 1
                log.exception("SUMMA member %s raised (%s/%s)", name, finished, total)
                raise
            finished += 1
            status = getattr(simulations[name], "status", "Unknown")
            if status != "Success":
                errors += 1
                log.warning(
                    "SUMMA member %s finished with status %s (%s/%s)",
                    name,
                    status,
                    finished,
                    total,
                )
            else:
                log.info("SUMMA member %s complete (%s/%s)", name, finished, total)
    log.info("SUMMA ensemble finished: %s/%s successful", total - errors, total)
    summary = _ensemble_summary(simulations)
    if log_stdout:
        log.info("SUMMA ensemble summary: %s", summary)
        log.info("SUMMA stdout (001): %s", simulations["001"].stdout)
    _raise_ensemble_failures(simulations, summary)
    return summary


def run_gru_chunks(
    summa_exe: str,
    ens_config: Dict[str, Dict[str, str]],
    chunks: list[tuple[int, int]],
    *,
    num_workers: int,
    run_option: str = "local",
    run_suffix: Optional[str] = None,
    freq_restart: str = "e",
    progress: Optional[str] = None,
) -> Dict[str, Any]:
    """Run one SUMMA member as several ``summa.exe -g start count`` processes.

    ``chunks`` holds ``(startGRU, countGRU)`` ranges (1-based). Each range is
    its own process in the same thread pool ``run_ensemble`` uses, reading
    the member's file manager as written to disk. SUMMA adds
    ``_G{start}-{end}`` to each output name; ``merge_gru_outputs`` joins them.
    Raises when any range fails.
    """
    if len(ens_config) != 1:
        raise ValueError(f"GRU chunking runs one member; got {len(ens_config)}.")
    ps = _require_pysumma()
    (member, config), = ens_config.items()
    workers = max(1, min(num_workers, len(chunks)))
    log.info(
        "SUMMA member %s starting as %s GRU ranges, %s workers, suffix %s",
        member,
        len(chunks),
        workers,
        run_suffix,
    )
    base_kwargs: Dict[str, Any] = {
        "run_option": run_option,
        "run_suffix": run_suffix,
        "freq_restart": freq_restart,
        "write_config": False,
        "write_manager": False,
    }
    if progress is not None:
        base_kwargs["progress"] = progress
    tasks: Dict[str, tuple[Any, Dict[str, Any]]] = {}
    for start, count in chunks:
        name = f"{member} G{start}-{start + count - 1}"
        simulation = _prepare_simulation(
            ps, summa_exe, config, write_config=False, write_manager=False
        )
        tasks[name] = (simulation, {**base_kwargs, "startGRU": start, "countGRU": count})
    failed: list[str] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(_run_prepared_simulation, name, simulation, kwargs): name
            for name, (simulation, kwargs) in tasks.items()
        }
        for done, future in enumerate(as_completed(futures), start=1):
            name = futures[future]
            future.result()
            simulation = tasks[name][0]
            if getattr(simulation, "status", None) == "Success":
                log.info("SUMMA %s complete (%s/%s)", name, done, len(tasks))
            else:
                failed.append(name)
                stdout = getattr(simulation, "stdout", "") or ""
                stderr = getattr(simulation, "stderr", "") or ""
                log.error(
                    "SUMMA %s failed (%s/%s)\n%s\n%s",
                    name,
                    done,
                    len(tasks),
                    stdout[-2000:],
                    stderr[-1000:],
                )
    if failed:
        raise RuntimeError(f"SUMMA GRU ranges failed: {', '.join(sorted(failed))}")
    return {name: simulation for name, (simulation, _) in tasks.items()}


class _RelativeForcingOption:
    """Stand-in whose text is the forcing path relative to ``forcingPath``."""

    def __init__(self, name: str, text: str) -> None:
        self.name = name
        self.value = name
        self._text = text

    def __str__(self) -> str:
        return self._text


def _forcing_list_entry(option: Any, prefix: str) -> str:
    """Return one forcing-list line, keeping a subdirectory under ``prefix``.

    pysumma stores each entry as an absolute path and writes only the final
    path component. ``050/member.nc`` would otherwise be staged as ``member.nc``.
    """
    raw = str(option.name).strip().strip("'\"").replace("\\", "/")
    root = prefix.strip().strip("'\"").replace("\\", "/").rstrip("/")
    if root and raw.startswith(root + "/"):
        relative = raw[len(root) + 1 :]
    else:
        relative = raw.split("/")[-1]
    if not relative:
        relative = raw.split("/")[-1]
    return f"'{relative}'"


def _stage_forcing_names_relative_to_prefix(force_file_list: Any) -> None:
    """Write forcing names relative to ``forcingPath``, including subdirectories."""
    if getattr(force_file_list, "_snowda_relative_forcing_names", False):
        return
    original_write = force_file_list.write

    def write(path: Any = None) -> None:
        prefix = str(getattr(force_file_list, "prefix", "") or "")
        saved = list(force_file_list.options)
        force_file_list.options = [
            _RelativeForcingOption(option.name, _forcing_list_entry(option, prefix))
            for option in saved
        ]
        try:
            original_write(path)
        finally:
            force_file_list.options = saved

    force_file_list.write = write
    force_file_list._snowda_relative_forcing_names = True


def _refresh_staged_inputs(simulation: Any, sim_config: Dict[str, Any]) -> None:
    """Reload inputs pysumma snapshotted before ``apply_config``.

    ``Simulation`` reads the forcing list and initial state at startup.
    ``_write_configuration`` later writes those objects into the staged
    settings directory. A file-manager override that only changes the
    path strings would otherwise stage the original member forcing list
    under the new name. The reloaded list is written with paths relative
    to ``forcingPath``, so a member subdirectory such as ``050/`` is kept.
    """
    manager_cfg = sim_config.get("manager") or {}
    if any(key in manager_cfg for key in ("forcingListFile", "forcingPath")):
        simulation.force_file_list = simulation.manager.force_file_list
        _stage_forcing_names_relative_to_prefix(simulation.force_file_list)
    if any(key in manager_cfg for key in ("statePath", "initConditionFile")):
        simulation.initial_conditions = simulation.manager.initial_conditions


def _raise_ensemble_failures(simulations: Dict[str, Any], summary: Dict[str, list[str]]) -> None:
    """Stop after a partial ensemble instead of routing members that never wrote output."""
    failed = summary["Error"] + summary["Other"]
    if not failed:
        return
    lines = [f"SUMMA ensemble members failed: {', '.join(sorted(failed))}"]
    for name in sorted(failed):
        simulation = simulations[name]
        stdout = getattr(simulation, "stdout", None) or ""
        stderr = getattr(simulation, "stderr", None) or ""
        detail = stdout[-2000:]
        if stderr.strip():
            detail = f"{detail}\n{stderr[-1000:]}"
        status = getattr(simulation, "status", "Unknown")
        lines.append(f"{name} ({status})\n{detail}")
    raise RuntimeError("\n".join(lines))


def _with_ida_decision(sim_config: Dict[str, Any] | None) -> Dict[str, Any]:
    """Return a copy of ``sim_config`` that selects the SUNDIALS IDA solver."""
    config = dict(sim_config or {})
    decisions = dict(config.get("decisions") or {})
    decisions["num_method"] = "ida"
    config["decisions"] = decisions
    return config


def _retry_infeasible_with_ida(summa_exe: str, simulation: Any) -> bool:
    """True when this executable can rerun an infeasible state with IDA.

    The homegrown Newton solver returns a fatal error, and the timestep is
    not halved. IDA is linked into ``summa_sundials`` and does not take that
    path. Other binaries and other SUMMA failures are left alone.
    """
    if "sundials" not in Path(summa_exe).name:
        return False
    stdout = getattr(simulation, "stdout", None) or ""
    stderr = getattr(simulation, "stderr", None) or ""
    return "state vector not feasible" in stdout or "state vector not feasible" in stderr


def _raise_summa_failure(simulation: Any, run_suffix: str | None) -> None:
    stdout = getattr(simulation, "stdout", None) or ""
    stderr = getattr(simulation, "stderr", None) or ""
    detail = stdout[-2000:]
    if stderr.strip():
        detail = f"{detail}\n{stderr[-1000:]}"
    label = run_suffix or "simulation"
    raise RuntimeError(f"SUMMA run failed ({label}).\n{detail}")


def _remove_staged_config(simulation: Any, staging_root: Any) -> None:
    """Delete the settings tree pysumma staged for this run.

    ``_write_configuration`` copies the file manager, decisions, forcing
    list, parameter files, attribute and state NetCDFs and the lookup tables
    into ``<staging_root>/<run_suffix>``. Runs with a unique suffix (ESP
    traces) would otherwise leave about 13 files each behind. Only that
    run's subdirectory is removed: ``staging_root`` itself (``.pysumma``)
    is shared by concurrent runs.
    """
    if staging_root is None:
        return
    staged = getattr(simulation, "config_path", None)
    if staged is None:
        return
    staged_path = Path(staged)
    root_path = Path(staging_root)
    if staged_path == root_path or not _path_is_within(str(staged_path), str(root_path)):
        return
    if not staged_path.is_dir():
        return
    shutil.rmtree(staged_path, ignore_errors=True)


def run_simulation(
    summa_exe: str,
    file_manager: str,
    *,
    run_option: str | None = None,
    run_suffix: str | None = None,
    freq_restart: str | None = None,
    progress: str | None = None,
    write_config: bool | None = None,
    update_manager: bool | None = None,
    log_stdout: bool = True,
    sim_start_time: str | None = None,
    sim_end_time: str | None = None,
    sim_config: Dict[str, Any] | None = None,
    write_configuration_name: str | None = None,
    open_output: bool = True,
    cleanup_staged_config: bool = False,
) -> Any:
    """Run a single SUMMA simulation via pysumma.

    ``open_output`` false launches ``summa.exe`` and waits without opening
    the NetCDF output. Setup and ``start`` hold ``netcdf_lock`` because they
    write staged settings. The wait does not. Worker threads use that path.
    ``Simulation.monitor`` opens every output file, and overlapping opens
    segfault the process.

    ``cleanup_staged_config`` true deletes the ``.pysumma/<run_suffix>``
    settings copy after a successful run. A failed run keeps it so the
    staged inputs can be inspected.

    A ``summa_sundials`` run whose stdout or stderr reports
    ``state vector not feasible`` is launched once more with
    ``num_method`` set to ``ida``. The caller's ``sim_config`` is not
    changed. Any other failure is raised immediately.
    """
    ps = _require_pysumma()
    staging_root: list[Any] = [None]

    def _launch(active_config: Dict[str, Any] | None) -> Any:
        sim = ps.Simulation(summa_exe, file_manager)
        staging_root[0] = getattr(sim, "config_path", None)
        if active_config:
            sim.apply_config(active_config)
            _refresh_staged_inputs(sim, active_config)
        # pysumma defaults ``write_config`` to true when the argument is omitted.
        if write_configuration_name is not None or write_config is not False:
            _retarget_staging_manager(sim)
        _bind_summa_cwd(sim)
        if write_configuration_name:
            sim.run_suffix = write_configuration_name
            sim._write_configuration(name=write_configuration_name)
        if sim_start_time:
            sim.manager.set_option("simStartTime", sim_start_time)
        if sim_end_time:
            sim.manager.set_option("simEndTime", sim_end_time)
        if sim_start_time or sim_end_time:
            sim.manager.write()
        run_kwargs: Dict[str, Any] = {}
        if run_option is not None:
            run_kwargs["run_option"] = run_option
        if run_suffix is not None:
            run_kwargs["run_suffix"] = run_suffix
        if freq_restart is not None:
            run_kwargs["freq_restart"] = freq_restart
        if progress is not None:
            run_kwargs["progress"] = progress
        if write_config is not None:
            run_kwargs["write_config"] = write_config
        if update_manager is not None:
            run_kwargs["write_manager"] = update_manager
        if open_output:
            sim.run(**run_kwargs)
        else:
            sim.start(**run_kwargs)
            _drop_simulation_datasets(sim)
        return sim

    def _execute(active_config: Dict[str, Any] | None) -> Any:
        if open_output:
            return _launch(active_config)
        with netcdf_lock:
            launched = _launch(active_config)
        _finish_simulation(launched)
        return launched

    sim = _execute(sim_config)
    if log_stdout:
        log.info("SUMMA stdout: %s", sim.stdout)
    infeasible = getattr(sim, "status", None) != "Success" and _retry_infeasible_with_ida(
        summa_exe, sim
    )
    if infeasible:
        log.warning(
            "SUMMA state vector not feasible (%s); retrying with num_method ida",
            run_suffix or "simulation",
        )
        sim = _execute(_with_ida_decision(sim_config))
        if log_stdout:
            log.info("SUMMA stdout: %s", sim.stdout)
    if getattr(sim, "status", None) != "Success":
        _raise_summa_failure(sim, run_suffix)
    if cleanup_staged_config:
        _remove_staged_config(sim, staging_root[0])
    return sim
