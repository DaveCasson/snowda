"""Pack a finished run's bulk model files into tar archives.

Long ensemble and ESP runs leave hundreds of thousands of small files
(SUMMA restarts, per-trace raw output, mizuRoute restarts and control files,
staged settings). Scratch file systems cap the number of files, so after a
run those are moved into one tar per top-level folder under
``<run_dir>/archive``.

Files that evaluation reads, and diagnostic files, stay where they are so
``python -m snowda.workflows.evaluate_run`` still works on the run:

* everything directly in the run directory (config, provenance, run plan, logs)
* ``evaluation/``, ``assimilation/``, ``logs/`` and ``archive/``
* any ``.log``, ``.json``, ``.csv``, ``.yaml`` or ``.yml`` file
* ``summa/<member>_<YYYY_MM_DD>_timestep.nc`` (historic SWE)
* ``mizuroute/`` routed member output, ``mizuroute_deterministic.nc`` and topology
* ``esp/<member>/<date>/<year>/mizuroute/`` shifted SUMMA, mizuRoute output and topology
* mizuRoute topology under ``esp_intervals/`` and ``mizuroute/segments/``

Restore an archive with ``tar -xf <run_dir>/archive/<name>.tar -C <run_dir>``.
"""

from __future__ import annotations

import os
import re
import tarfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Optional

from snowda.utils.logging import get_logger

log = get_logger(__name__)

ARCHIVE_DIRNAME = "archive"

_KEEP_TOP_DIRS = frozenset({"evaluation", "assimilation", "logs", ARCHIVE_DIRNAME})
_KEEP_SUFFIXES = frozenset({".log", ".json", ".csv", ".yaml", ".yml"})
_SUMMA_HISTORIC_RE = re.compile(r"^.+?_\d{4}_\d{2}_\d{2}_timestep\.nc$")
_MIZUROUTE_MEMBER_RE = re.compile(r"^.+?_\d{4}_\d{2}_\d{2}_mizuroute\.nc$")


def is_kept(relative: PurePosixPath) -> bool:
    """True when a file must stay unarchived (evaluation input or diagnostic)."""
    parts = relative.parts
    name = relative.name
    if len(parts) == 1:
        return True
    if parts[0] in _KEEP_TOP_DIRS:
        return True
    if relative.suffix.lower() in _KEEP_SUFFIXES:
        return True
    top = parts[0]
    if top == "summa" and len(parts) == 2:
        return bool(_SUMMA_HISTORIC_RE.match(name))
    if top == "mizuroute":
        if len(parts) == 2:
            return (
                bool(_MIZUROUTE_MEMBER_RE.match(name))
                or name in {"mizuroute_deterministic.nc", "topology.nc"}
            )
        # mizuroute/segments/<a>/<b>/topology.nc
        return len(parts) == 5 and parts[1] == "segments" and name == "topology.nc"
    if top == "esp" and len(parts) == 6 and parts[4] == "mizuroute":
        # esp/<member>/<date>/<year>/mizuroute/<file>
        return name == "topology.nc" or (
            name.endswith(".nc") and name.startswith(("summa_", "mizuroute_"))
        )
    if top == "esp_intervals" and len(parts) == 5 and parts[3] == "mizuroute":
        return name == "topology.nc"
    return False


@dataclass
class ArchiveSummary:
    archives: list[Path] = field(default_factory=list)
    files_archived: int = 0
    files_kept: int = 0
    bytes_archived: int = 0


def _unique_archive_path(archive_dir: Path, name: str) -> Path:
    path = archive_dir / f"{name}.tar"
    index = 1
    while path.exists():
        path = archive_dir / f"{name}.{index}.tar"
        index += 1
    return path


def _collect(run_dir: Path) -> tuple[dict[str, list[PurePosixPath]], int]:
    """Files to archive, grouped by top-level folder, and the kept count."""
    groups: dict[str, list[PurePosixPath]] = {}
    kept = 0
    for dirpath, dirnames, filenames in os.walk(run_dir):
        current = Path(dirpath)
        relative_dir = PurePosixPath(current.relative_to(run_dir).as_posix())
        if relative_dir.parts and relative_dir.parts[0] in _KEEP_TOP_DIRS:
            kept += len(filenames)
            continue
        for filename in filenames:
            relative = relative_dir / filename if relative_dir.parts else PurePosixPath(filename)
            if (current / filename).is_symlink() or is_kept(relative):
                kept += 1
                continue
            groups.setdefault(relative.parts[0], []).append(relative)
    return groups, kept


def _remove_empty_dirs(root: Path) -> None:
    for dirpath, _dirnames, _filenames in os.walk(root, topdown=False):
        path = Path(dirpath)
        if path == root:
            continue
        try:
            path.rmdir()
        except OSError:
            pass


def archive_run_dir(run_dir: str | Path) -> ArchiveSummary:
    """Tar every file evaluation does not need and delete the originals.

    One uncompressed tar per top-level folder is written to
    ``<run_dir>/archive``; member paths are relative to ``run_dir``. A tar is
    written under a temporary name and renamed once complete, and the
    originals are deleted only after that, so an interrupted archive never
    loses data.
    """
    root = Path(run_dir).resolve()
    summary = ArchiveSummary()
    groups, summary.files_kept = _collect(root)
    if not groups:
        log.info("Archive: nothing to archive in %s", root)
        return summary
    archive_dir = root / ARCHIVE_DIRNAME
    archive_dir.mkdir(parents=True, exist_ok=True)
    for name, files in sorted(groups.items()):
        target = _unique_archive_path(archive_dir, name)
        partial = target.with_name(target.name + ".partial")
        with tarfile.open(partial, "w") as tar:
            for relative in files:
                source = root / relative
                summary.bytes_archived += source.stat().st_size
                tar.add(source, arcname=relative.as_posix(), recursive=False)
        partial.rename(target)
        for relative in files:
            (root / relative).unlink()
        top = root / name
        if top.is_dir():
            _remove_empty_dirs(top)
            try:
                top.rmdir()
            except OSError:
                pass
        summary.archives.append(target)
        summary.files_archived += len(files)
        log.info("Archive: %s files from %s/ -> %s", len(files), name, target.name)
    log.info(
        "Archive complete: %s files (%.1f MB) into %s tar files; %s files kept in place",
        summary.files_archived,
        summary.bytes_archived / 1e6,
        len(summary.archives),
        summary.files_kept,
    )
    return summary


def archive_run_safely(run_dir: str | Path, enabled: bool, run_log=None) -> Optional[ArchiveSummary]:
    """Archive at the end of a workflow; an archive error never fails the run."""
    logger = run_log or log
    if not enabled:
        logger.info("archive_model_files is false; leaving model files unarchived.")
        return None
    try:
        return archive_run_dir(run_dir)
    except Exception:
        logger.exception("Archiving model files failed; the run output is intact.")
        for partial in (Path(run_dir) / ARCHIVE_DIRNAME).glob("*.partial"):
            partial.unlink(missing_ok=True)
        return None
