"""Local paths shared by conversation history and authorized research artifacts."""

from pathlib import Path


DEFAULT_HOME = Path(__file__).resolve().parents[1] / "runtime" / "research"
ARTIFACT_FORMATS: frozenset[str] = frozenset(
    {"parquet", "png", "csv", "json", "md", "txt", "py"}
)


class Workspace:
    """Locate a conversation database and its content-addressed objects."""

    def __init__(self, home: Path = DEFAULT_HOME) -> None:
        self.objects = home / "objects"
        self.objects.mkdir(exist_ok=True, parents=True)
        self.database = home / "runs.sqlite3"
