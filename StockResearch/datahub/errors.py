"""Coverage diagnostics shared by data readers and online research fallback."""


class LocalCoverageError(ValueError):
    """A legitimate research request needs stock dates that are not locally available."""
