"""Inspect and sync reusable factor releases in a selected local research workspace."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..service import DEFAULT_HOME
from . import FactorLibrary


def main() -> None:
    """Run one read or bounded warehouse synchronization operation."""
    parser = argparse.ArgumentParser(description="本地因子库登记与查询")
    parser.add_argument(
        "action", choices=["catalog", "sync", "release-history", "revisions", "query"]
    )
    parser.add_argument("--workspace", type=Path, default=DEFAULT_HOME)
    parser.add_argument("--key", action="append", default=[])
    parser.add_argument("--symbol", action="append")
    parser.add_argument("--revision")
    parser.add_argument("--start")
    parser.add_argument("--end")
    parser.add_argument("--as-of")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    library = FactorLibrary(args.workspace)
    if args.action == "catalog":
        result = library.catalog()
    elif args.action == "release-history":
        from .warehouse_sync import publish_audited_history

        result = publish_audited_history(library, args.batch_size)
    elif args.action == "sync":
        result = library.sync(args.key, args.symbol, args.batch_size)
    elif len(args.key) != 1:
        parser.error("读取版本或观测时须指定一个 --key。")
    elif args.action == "revisions":
        result = library.revisions(args.key[0])
    else:
        frame = library.query(
            args.key[0],
            args.start,
            args.end,
            revision=args.revision,
            symbols=args.symbol,
            as_of=args.as_of,
            limit=args.limit,
        )
        result = json.loads(
            frame.to_json(
                orient="records",
                date_format="iso",
                date_unit="us",
                double_precision=15,
            )
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
