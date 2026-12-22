"""Docker-only entry point for test coverage and bounded research artifacts."""

import ast
import base64
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryFile
from types import ModuleType


class AssertionProbe(ast.NodeTransformer):
    """Count evaluated assertions in checks.py, preserving source line numbers."""

    def __init__(self) -> None:
        self.passed = 0
        self.failed = 0


    def visit_Assert(self, node: ast.Assert) -> ast.Assert:
        """Observe the actual branch of an assertion, keeping its message lazy.

        Args:
            node: Original assert statement in the generated test program.

        Returns:
            An instrumented statement that still raises on a false condition.
        """
        verdict = ast.IfExp(node.test, ast.Constant(True), ast.Constant(False))
        call = ast.Call(ast.Name("_record_assertion", ast.Load()), [verdict], [])
        node.test = ast.copy_location(call, node.test)
        return node


    def record(self, passed: bool) -> bool:
        if passed:
            self.passed += 1
        else:
            self.failed += 1
        return passed


def _run_checks(descriptor: int) -> None:
    """Run checks in a disposable child interpreter inside the test container.

    Args:
        descriptor: Private file descriptor for the number of verified checks.

    Returns:
        None. Only normal completion writes a count to the container supervisor.
    """
    path = "/input/checks.py"
    probe = AssertionProbe()
    tree = probe.visit(ast.parse(Path(path).read_bytes(), filename=path))
    program = compile(
        ast.fix_missing_locations(tree),
        path,
        "exec",
        optimize=0,
    )

    # Match direct script invocation so imports and __main__ guards work normally.
    module = ModuleType("__main__")
    module.__file__ = path
    module._record_assertion = probe.record
    sys.modules["__main__"] = module
    sys.path[0] = "/input"
    sys.argv = [path]
    try:
        exec(program, vars(module))
    except SystemExit as error:
        if error.code not in (0, None):
            raise
    if probe.failed:
        raise AssertionError("checks.py caught a failed assertion")
    os.write(descriptor, str(probe.passed).encode("ascii"))


def _launch(stage: str, log: Path) -> tuple[int, int]:
    """Run a stage with stdout separated from the test completion signal.

    Args:
        stage: test or run.
        log: Path inside the task-specific tmpfs.

    Returns:
        Process status and number of successful checks in the test stage.
    """
    with log.open("wb") as stream, TemporaryFile() as receipt:
        command = [sys.executable, "-B"]
        if stage == "test":
            command.extend([__file__, "checks", str(receipt.fileno())])
        elif stage == "run":
            command.append("/input/study.py")
        else:
            raise ValueError(f"Unknown stage {stage!r}")
        result = subprocess.run(
            command,
            stdout=stream,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            pass_fds=(receipt.fileno(),) if stage == "test" else (),
        )
        receipt.seek(0)
        count = receipt.read(20)
    return result.returncode, int(count) if count.isdigit() else 0


def main() -> None:
    """Run one script in Docker and serialize the bounded output to stdout.

    Returns:
        None. Prints a JSON envelope containing exit status, log and files.
    """
    stage = sys.argv[1]
    if stage == "sql":
        from execution.sql_worker import main as run_query

        run_query()
        return
    if stage == "checks":
        _run_checks(int(sys.argv[2]))
        return

    log = Path("execution.log")
    status, assertions = _launch(stage, log)
    files: dict[str, str] = {}
    size = 0
    if stage == "run" and not status:
        for path in sorted(Path.cwd().iterdir()):
            if path.suffix not in {".png", ".json", ".csv"}:
                continue
            if path.is_symlink() or not path.is_file():
                continue
            size += path.stat().st_size
            if size > 8 * 1024**2 or len(files) >= 12:
                raise ValueError("研究产物超过 8 MiB 或 12 个文件")
            files[path.name] = base64.b64encode(path.read_bytes()).decode("ascii")
    trace = log.read_bytes()[-4096:].decode("utf-8", errors="replace")
    if stage == "test" and not status and not assertions:
        status = 1
        trace = "NoAssertionExecutedError: checks.py must execute an assert statement"
    reply = {"exit_code": status, "log": trace, "files": files, "assertions_run": assertions}
    print(json.dumps(reply))


if __name__ == "__main__":
    main()
