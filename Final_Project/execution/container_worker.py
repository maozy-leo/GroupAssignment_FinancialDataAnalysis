"""Container entry point. Collect only small output files from the task tmpfs."""

import base64
import json
from pathlib import Path
import subprocess
import sys


def main() -> None:
    """Run one script in Docker and serialize the bounded output to stdout.

    Returns:
        None. Prints a JSON envelope containing exit status, log and files.
    """
    script = {"test": "checks.py", "run": "study.py"}[sys.argv[1]]
    log = Path("execution.log")
    with log.open("wb") as stream:
        result = subprocess.run(
            [sys.executable, "-B", f"/input/{script}"],
            stdout=stream,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
        )
    files: dict[str, str] = {}
    size = 0
    for path in sorted(Path.cwd().iterdir()):
        if path.suffix not in {".png", ".json", ".csv"} or path.is_symlink() or not path.is_file():
            continue
        size += path.stat().st_size
        if size > 8 * 1024**2 or len(files) >= 12:
            raise ValueError("研究产物超过 8 MiB 或 12 个文件")
        files[path.name] = base64.b64encode(path.read_bytes()).decode("ascii")
    trace = log.read_bytes()[-4096:].decode("utf-8", errors="replace")
    print(json.dumps({"exit_code": result.returncode, "log": trace, "files": files}))


if __name__ == "__main__":
    main()
