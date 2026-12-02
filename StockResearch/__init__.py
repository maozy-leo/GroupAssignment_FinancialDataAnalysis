"""Stock research workbench for composable, reproducible A-share experiments."""

from pathlib import Path

# Keep imports and module CLI entry points from earlier releases available lazily.
__path__.append(str(Path(__file__).resolve().parent / "_compat"))
