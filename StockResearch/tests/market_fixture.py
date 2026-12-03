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
    if source.name == "market.duckdb":
        from StockResearch.market import StockMarket
        import json

        original = StockMarket(source)
        replica = StockMarket(target)
        for manifest in replica.snapshots():
            if not manifest.pop("warehouse_reference", False):
                continue
            identifier = manifest["snapshot_id"]
            observations = original.bars(identifier)
            with replica._connection(write=True) as db:
                db.register("observations", observations)
                db.execute("INSERT INTO bars BY NAME SELECT ? AS snapshot_id,* FROM observations", [identifier])
                db.execute("UPDATE snapshots SET metadata=? WHERE snapshot_id=?", [json.dumps(manifest), identifier])
    return target
