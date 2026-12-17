"""Check Docker worker privileges and separate, disposable test and execution stages."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

import duckdb

from execution.sandbox import IMAGE, ExecutionManager, Script, WorkerReply


# These scripts are staged as files only. No test executes container code on the host.
STUDY = '''
import errno
import json
import os
from pathlib import Path
import socket

import duckdb
import pandas as pd

from financial_core import moving_average
from research_tools import RESEARCH_REGISTRY, ToolRequest


def last_average(close: pd.Series) -> float:
    """Average the final two observations.

    Args:
        close: Numeric adjusted closing prices [sessions].

    Returns:
        Final two-day moving average in price units.
    """
    return float(moving_average(close, 2).iloc[-1])


def verify_isolation() -> None:
    """Verify effective permissions from within the worker.

    Returns:
        None. Assertions report insecure deployment settings.
    """
    assert os.geteuid() == 65534
    assert os.getegid() == 65534
    # Docker Desktop may expose inactive kernel tunnel devices in a networkless namespace.
    active = {
        name for _, name in socket.if_nameindex()
        if int(Path(f"/sys/class/net/{name}/flags").read_text(), 16) & 1
    }
    assert active == {"lo"}, active
    assert len(Path("/proc/net/route").read_text().splitlines()) == 1
    if Path("/proc/net/if_inet6").exists():
        addresses = Path("/proc/net/if_inet6").read_text().splitlines()
        assert all(row.split()[-1] == "lo" for row in addresses)
    # UDP connect asks the kernel to resolve a route. It sends no datagram.
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        assert probe.connect_ex(("192.0.2.1", 9)) == errno.ENETUNREACH
    assert not {"OPENAI_API_KEY", "DEEPSEEK_API_KEY", "TEST_WORKER_SECRET"} & os.environ.keys()
    assert not Path("/opt/research/.env").exists()
    assert not Path("/opt/research/database/market.duckdb").exists()
    assert Path.cwd() == Path("/work")

    for directory in ("/", "/opt/research", "/input"):
        assert os.statvfs(directory).f_flag & os.ST_RDONLY, directory

    assert {entry.name for entry in Path("/input").iterdir()} == {
        "study.py", "checks.py", "prices.parquet",
    }


class Snapshot:
    """Read only this synthetic dataset, with no access to the live market database."""

    def read_table(self, artifact_id: str) -> pd.DataFrame:
        """Read the one table staged by the host.

        Args:
            artifact_id: Identifier of the synthetic quote series.

        Returns:
            Three float64 prices [sessions, 1].
        """
        assert artifact_id == "sample"
        return duckdb.read_parquet("/input/prices.parquet").df()


if __name__ == "__main__":
    verify_isolation()
    assert not Path("checks.json").exists()
    request = ToolRequest(
        tool="inspect_dataset",
        run_id="example",
        task_id="inspect",
        inputs={"dataset_id": "sample"},
    )
    snapshot = Snapshot()
    report = RESEARCH_REGISTRY.invoke(request, snapshot)
    assert report.status == "success", report.summary
    average = last_average(snapshot.read_table("sample")["adj_close"])
    metrics = {"mean": average, "rows": report.metrics["n_rows"]}
    Path("result.json").write_text(json.dumps({"metrics": metrics}))
    Path("scratch.txt").write_text("local-only")
    Path("link.csv").symlink_to("/input/prices.parquet")
'''

CHECKS = '''
from pathlib import Path

import pandas as pd

from study import last_average, verify_isolation


verify_isolation()
assert last_average(pd.Series([1.0, 3.0, 7.0])) == 5.0
Path("checks.json").write_text("{}")
'''


def _snapshot() -> bytes:
    """Create a synthetic Parquet snapshot independent of the local market database.

    Returns:
        Three ordered float64 prices [sessions, 1] as Parquet bytes.
    """
    with TemporaryDirectory() as private, duckdb.connect() as connection:
        target = Path(private) / "sample.parquet"
        connection.sql(
            "SELECT (i * 2)::DOUBLE AS adj_close FROM range(1, 4) prices(i) ORDER BY i"
        ).write_parquet(str(target))
        return target.read_bytes()


class WorkerBoundaryTests(TestCase):
    """Run on any development machine without a Docker daemon."""

    def test_staging_checks_syntax_and_preserves_the_snapshot(self) -> None:
        """Reject invalid programs and test suites with no assertions before launching."""
        with TemporaryDirectory() as private:
            folder = Path(private)
            for script in (
                Script(source="bad:", tests="assert False"),
                Script(source=STUDY, tests="assert"),
                Script(source=STUDY, tests="pass"),
            ):
                with self.subTest(tests=script.tests), self.assertRaises(ValueError):
                    ExecutionManager.create_script(folder, script, b"")
            self.assertEqual(list(folder.iterdir()), [])

            dataset = _snapshot()
            ExecutionManager.create_script(folder, Script(source=STUDY, tests=CHECKS), dataset)
            self.assertEqual((folder / "study.py").read_text(), STUDY)
            self.assertEqual((folder / "checks.py").read_text(), CHECKS)
            self.assertEqual((folder / "prices.parquet").read_bytes(), dataset)
            for entry in folder.iterdir():
                self.assertEqual(entry.stat().st_mode & 0o777, 0o444)


    def test_no_host_fallback(self) -> None:
        """The absence of Docker must never trigger a local Python interpreter."""
        with (
            patch("execution.sandbox.shutil.which", return_value=None),
            patch("execution.sandbox.DESKTOP", Path("/no-such-docker")),
            patch("execution.sandbox.subprocess.Popen") as launch,
            self.assertRaisesRegex(RuntimeError, "Docker"),
        ):
            ExecutionManager().run(Script(source=STUDY, tests=CHECKS), _snapshot())
        launch.assert_not_called()


    def test_docker_flags_and_environment(self) -> None:
        """Capture both worker launches and ensure only one read-only bind mount."""
        with (
            patch("execution.sandbox.shutil.which", return_value=sys.executable),
            patch("execution.sandbox.subprocess.Popen") as launch,
            patch.dict(os.environ, {"OPENAI_API_KEY": "fake-key"}),
            self.assertLogs("execution.sandbox", level="INFO") as audit,
        ):
            process = launch.return_value.__enter__.return_value
            process.stdout.read.side_effect = [
                b'{"exit_code":0,"log":"private","files":{},"assertions_run":2}',
                b'{"exit_code":0,"log":"private","files":{}}',
            ]
            process.wait.return_value = process.poll.return_value = 0
            reply = ExecutionManager().run(Script(source=STUDY, tests=CHECKS), _snapshot())

        self.assertEqual(reply.assertions_run, 2)
        self.assertEqual(launch.call_count, 2)
        names = []
        for call, stage in zip(launch.call_args_list, ("test", "run"), strict=True):
            command = call.args[0]
            self.assertEqual(command[-2:], [IMAGE, stage])
            names.append(command[command.index("--name") + 1])
            self.assertEqual(command.count("--mount"), 1)
            mount = command[command.index("--mount") + 1]
            self.assertTrue(mount.endswith(",dst=/input,readonly"))
            self.assertNotIn("fake-key", str(call))
            self.assertLessEqual(set(call.kwargs["env"]), {"HOME", "PATH"})
            for flag in (
                "--network=none", "--read-only", "--cap-drop=ALL",
                "--user=65534:65534", "--security-opt=no-new-privileges",
                "--cpus=1", "--memory=1g", "--pids-limit=64", "--pull=never",
            ):
                self.assertIn(flag, command)
        self.assertEqual(len(set(names)), 2)
        self.assertEqual(
            [(row.worker_stage, row.container_name, row.worker_exit) for row in audit.records],
            [
                ("test", names[0], None),
                ("test", names[0], 0),
                ("run", names[1], None),
                ("run", names[1], 0),
            ],
        )
        self.assertNotIn("private", str(audit.output))
        self.assertNotIn("/input", str(audit.output))


    def test_zero_exit_without_execution_receipt_is_not_a_pass(self) -> None:
        """An outdated image or early exit cannot authorize the analysis stage."""
        old_reply = WorkerReply(exit_code=0, log="assertions_run=99", files={})
        with patch.object(ExecutionManager, "_execute", return_value=old_reply) as launch:
            script = Script(source=STUDY, tests="def test_missing(): assert False")
            reply = ExecutionManager().run(script, _snapshot())
        launch.assert_called_once()
        self.assertEqual(launch.call_args.args[-1], "test")
        self.assertNotEqual(reply.exit_code, 0)
        self.assertIn("NoAssertionExecutedError", reply.log)
        self.assertEqual(reply.assertions_run, 0)


    def test_termination_removes_only_the_current_container(self) -> None:
        """If the Docker client is killed, clean up the named job and signal a timeout."""
        with (
            patch("execution.sandbox.shutil.which", return_value=sys.executable),
            patch("execution.sandbox.subprocess.Popen") as launch,
            patch("execution.sandbox.subprocess.run") as cleanup,
            self.assertRaises(TimeoutError),
        ):
            process = launch.return_value.__enter__.return_value
            process.stdout.read.return_value = b""
            process.wait.return_value = process.poll.return_value = -9
            ExecutionManager().run(Script(source=STUDY, tests=CHECKS), _snapshot())
        launch.assert_called_once()
        command = launch.call_args.args[0]
        name = command[command.index("--name") + 1]
        self.assertRegex(name, "^study-[a-f0-9]{32}$")
        cleanup.assert_called_once()
        self.assertEqual(cleanup.call_args.args[0], [command[0], "rm", "-f", name])


    def test_reject_unsafe_artifact_references(self) -> None:
        """Reject paths, executable payload names and malformed transfer encodings."""
        for name in ("../result.json", "/result.json", "report.html", "x.py"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                reply = WorkerReply(exit_code=0, log="", files={name: "e30="})
                reply.inspect_artifact(name)
        malformed = WorkerReply(exit_code=0, log="", files={"valid.csv": "!"})
        with self.assertRaises(ValueError):
            malformed.inspect_artifact("valid.csv")


@skipUnless(
    os.environ.get("RUN_DOCKER_TESTS") == "1",
    "Set RUN_DOCKER_TESTS=1 after building the worker",
)
class DockerIsolationTests(TestCase):
    """Run against a real local worker image, never pulling images implicitly."""

    def test_snapshot_permissions_and_disposable_workdirs(self) -> None:
        """Run separate tests and a study using actual L1, L2 and Parquet data."""
        secrets = {
            "OPENAI_API_KEY": "fake-key",
            "DEEPSEEK_API_KEY": "fake-key",
            "TEST_WORKER_SECRET": "fake-key",
        }
        with patch.dict(os.environ, secrets):
            reply = ExecutionManager().run(Script(source=STUDY, tests=CHECKS), _snapshot())

        self.assertEqual(reply.exit_code, 0, reply.log)
        self.assertEqual(reply.assertions_run, 1)
        self.assertEqual(set(reply.files), {"result.json"})
        report = json.loads(reply.inspect_artifact("result.json"))
        self.assertEqual(report["metrics"], {"mean": 5.0, "rows": 3})


    def test_failed_checks_do_not_run_the_study(self) -> None:
        """Preserve test diagnostics and prevent execution after a rejected check."""
        script = Script(
            source='raise RuntimeError("study entered")',
            tests='assert False, "checks rejected"',
        )
        reply = ExecutionManager().run(script, _snapshot())
        self.assertNotEqual(reply.exit_code, 0)
        self.assertIn("checks rejected", reply.log)
        self.assertNotIn("study entered", reply.log)
        self.assertFalse(reply.files)


    def test_unreached_assertions_are_rejected(self) -> None:
        """Skipping every assertion must fail even if the script exits cleanly."""
        for checks in (
            "def test_missing():\n    assert False",
            "if False:\n    assert False",
            "raise SystemExit(0)\nassert False",
        ):
            with self.subTest(checks=checks):
                study = 'raise RuntimeError("study entered")'
                script = Script(source=study, tests=checks)
                reply = ExecutionManager().run(script, b"")
                self.assertNotEqual(reply.exit_code, 0)
                self.assertIn("NoAssertionExecutedError", reply.log)
                self.assertNotIn("study entered", reply.log)
                self.assertFalse(reply.files)


    def test_direct_and_explicitly_called_assertions(self) -> None:
        """Only checks.py counts, including explicitly invoked nested checks."""
        source = "def double(value: int) -> int:\n    return 2 * value"
        checks = """
from study import double


def test_value(value: int) -> None:
    assert double(value) == value + value


assert double(0) == 0
test_value(2)
if __name__ == "__main__":
    test_value(-2)
"""
        reply = ExecutionManager().run(Script(source=source, tests=checks), b"")
        self.assertEqual(reply.exit_code, 0, reply.log)
        self.assertEqual(reply.assertions_run, 3)


    def test_caught_assertion_failure_still_blocks_execution(self) -> None:
        """A generated broad exception handler must not hide an incorrect result."""
        checks = "try:\n    assert False\nexcept AssertionError:\n    pass\nassert True"
        reply = ExecutionManager().run(Script(source=STUDY, tests=checks), b"")
        self.assertNotEqual(reply.exit_code, 0)
        self.assertIn("caught a failed assertion", reply.log)


    def test_time_limit_interrupts_a_sleeping_worker(self) -> None:
        """Check the real per-stage timeout without burning CPU or calling the network."""
        script = Script(source="import time\ntime.sleep(30)", tests="assert 1 + 1 == 2")
        with TemporaryDirectory() as private:
            directory = Path(private)
            ExecutionManager.create_script(directory, script, _snapshot())
            with self.assertRaises(TimeoutError):
                ExecutionManager(timeout_seconds=3).execute_python(directory)
