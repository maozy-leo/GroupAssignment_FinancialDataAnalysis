"""Load a real market-data archive into an isolated integration-test workspace."""

import fcntl
from pathlib import Path
import shutil


def copy_archive(source: Path, directory: Path) -> Path:
    """Copy a DuckDB archive and its matching WAL while holding the application's reader lock.

    Args:
        source: Existing local DuckDB file following the workspace lock convention.
        directory: New isolated test directory.

    Returns:
        The standalone copy, independent of adjacent live warehouse and DataHub exports.
    """
    target = directory / source.name
    with source.with_suffix(".lock").open("ab") as lease:
        fcntl.flock(lease, fcntl.LOCK_SH)
        shutil.copyfile(source, target)
        wal = source.with_name(source.name + ".wal")
        if wal.is_file():
            shutil.copyfile(wal, directory / wal.name)
    return target
