"""Execute untrusted research programs only inside an isolated local Docker worker."""

from __future__ import annotations

import ast
import base64
from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Timer
from uuid import uuid4

from pydantic import Field

from financial_core.data import DATABASE, market_connection
from research_tools.contracts import StrictModel
from research_tools.registry import Scalar


IMAGE = "financial-research-worker:1"
DESKTOP = Path("/Applications/Docker.app/Contents/Resources/bin/docker")
MAX_REPLY = 12 * 1024**2
LOGGER = logging.getLogger(__name__)


class Script(StrictModel):
    """A separate test program must exercise the generated implementation."""

    source: str = Field(min_length=1, max_length=24000)
    tests: str = Field(min_length=1, max_length=12000)


class WorkerReply(StrictModel):
    """Bounded result from the disposable container."""

    exit_code: int
    log: str = Field(max_length=4096)
    files: dict[str, str] = Field(max_length=12)
    assertions_run: int = Field(default=0, ge=0)


    def inspect_artifact(self, name: str) -> bytes:
        """Decode only portable, named outputs, never host filenames.

        Args:
            name: Output basename produced inside tmpfs.

        Returns:
            Validated file bytes.
        """
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,60}\.(png|csv|json)", name):
            raise ValueError("产物名称应为英文、数字、下划线或短横线")
        return base64.b64decode(self.files[name], validate=True)


@dataclass(frozen=True)
class ExecutionManager:
    """Expose only a private, read-only input directory. Never run a host fallback."""

    timeout_seconds: int = 45


    @staticmethod
    def create_script(directory: Path, script: Script, dataset: bytes) -> None:
        """Stage immutable input in a newly created task directory.

        Args:
            directory: Private temporary directory.
            script: Proposed Python and assertions.
            dataset: Authorized quote snapshot in Parquet format.

        Returns:
            None. The mount is read-only and readable by container UID 65534.
        """
        try:
            ast.parse(script.source)
            checks = ast.parse(script.tests)
        except (SyntaxError, RecursionError) as error:
            raise ValueError(f"Python 语法检查未通过，{error}") from error
        if not any(isinstance(node, ast.Assert) for node in ast.walk(checks)):
            raise ValueError("checks.py 缺少测试断言")
        for name, content in {
            "study.py": script.source.encode(),
            "checks.py": script.tests.encode(),
            "prices.parquet": dataset,
        }.items():
            path = directory / name
            path.write_bytes(content)
            path.chmod(0o444)
        directory.chmod(0o755)


    @staticmethod
    def _command(directory: Path, name: str, stage: str) -> list[str]:
        docker = shutil.which("docker") or str(DESKTOP)
        if not Path(docker).is_file():
            raise RuntimeError("未安装 Docker，无法执行隔离计算")
        if stage not in {"test", "run", "sql"}:
            raise ValueError("未知的隔离任务类型")
        return [
            docker, "run", "--rm", "--pull=never", "--name", name, "--network=none",
            "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges",
            "--user=65534:65534", "--pids-limit=64", "--cpus=1", "--memory=1g",
            "--memory-swap=1g", "--ulimit", "nofile=128:128", "--log-driver=none",
            "--tmpfs", "/work:rw,noexec,nosuid,nodev,size=64m,mode=1777",
            "--mount", f"type=bind,src={directory.resolve()},dst=/input,readonly",
            IMAGE, stage,
        ]


    def _execute(self, directory: Path, stage: str) -> WorkerReply:
        """Collect a bounded response, killing the container on failure or timeout.

        Args:
            directory: Task input mount.
            stage: One of test, run or sql.

        Returns:
            Parsed worker result. The host does not import generated modules.
        """
        name = f"study-{uuid4().hex}"
        command = self._command(directory, name, stage)
        environment = {key: os.environ[key] for key in ("PATH", "HOME") if key in os.environ}
        with subprocess.Popen(
            command,
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        ) as process:
            LOGGER.info(
                "Worker started",
                extra={"worker_stage": stage, "container_name": name, "worker_exit": None},
            )
            timer = Timer(self.timeout_seconds, process.kill)
            timer.start()
            try:
                output = process.stdout.read(MAX_REPLY + 1)
                if len(output) > MAX_REPLY:
                    process.kill()
                    raise ValueError("Worker 输出超出上限")
                status = process.wait()
            finally:
                timer.cancel()
                if process.poll() not in (None, 0):
                    try:
                        subprocess.run(
                            [command[0], "rm", "-f", name],
                            env=environment,
                            timeout=10,
                            capture_output=True,
                        )
                    except subprocess.TimeoutExpired:
                        LOGGER.warning("Docker cleanup timed out for %s", name)
            if status < 0:
                raise TimeoutError("隔离执行超时或被中止")
            if status:
                raise RuntimeError(
                    f"Docker Worker 未能运行（退出码 {status}），请检查 Docker 服务和 {IMAGE} 镜像"
                )
        worker = WorkerReply.model_validate_json(output)
        LOGGER.info(
            "Worker finished",
            extra={"worker_stage": stage, "container_name": name, "worker_exit": worker.exit_code},
        )
        return worker


    @staticmethod
    def _stage_market(directory: Path) -> None:
        """Snapshot the single market file under a shared reader lock.

        Args:
            directory: SQL-only staging directory, never reused by Python.

        Returns:
            None. On macOS, clone APFS blocks instead of copying the whole file.
        """
        if DATABASE.is_symlink() or not DATABASE.is_file():
            raise ValueError("缺少只读行情库 database/market.duckdb。")
        target = directory / "market.duckdb"
        with market_connection():
            if DATABASE.with_suffix(".duckdb.wal").exists():
                raise ValueError("行情库仍有待合并的 WAL，请完成同步再查询。")
            if sys.platform == "darwin":
                clone = subprocess.run(
                    ["/bin/cp", "-c", str(DATABASE), str(target)],
                    timeout=30,
                    capture_output=True,
                )
                if clone.returncode == 0:
                    return
            shutil.copyfile(DATABASE, target)


    def query(
        self,
        sql: str,
        params: list[Scalar],
        snapshot: bytes | list[bytes] | None,
    ) -> bytes:
        """Run SQL in the fixed, isolated reader and return its bounded Parquet output.

        Args:
            sql: One analytical statement, checked by DuckDB inside the container.
            params: JSON scalar values to bind.
            snapshot: Authorized Parquet bytes for input_table or an ordered
                list for input_1 through input_N. None binds no study data.

        Returns:
            A complete table generated by the trusted SQL worker.
        """
        with TemporaryDirectory() as private:
            directory = Path(private) / "task"
            directory.mkdir(mode=0o755)
            self._stage_market(directory)
            query = json.dumps({"sql": sql, "params": params}, allow_nan=False)
            (directory / "query.json").write_text(query, encoding="utf-8")
            if isinstance(snapshot, list):
                for index, content in enumerate(snapshot, start=1):
                    (directory / f"snapshot_{index}.parquet").write_bytes(content)
            elif snapshot is not None:
                (directory / "snapshot.parquet").write_bytes(snapshot)
            for path in directory.iterdir():
                path.chmod(0o444)
            directory.chmod(0o755)
            reply = self._execute(directory, "sql")

        if reply.exit_code:
            raise ValueError(f"SQL 未执行成功，{reply.log[:400]}")
        if set(reply.files) != {"query.parquet"}:
            raise ValueError("SQL Worker 返回格式错误，请重新构建研究镜像。")
        return base64.b64decode(reply.files["query.parquet"], validate=True)


    def run_tests(self, directory: Path) -> WorkerReply:
        """Run generated assertions inside a fresh worker.

        Args:
            directory: Read-only script and data bundle.

        Returns:
            Test status and diagnostic log.
        """
        worker = self._execute(directory, "test")
        # Older images report only the process exit code. Fail closed until
        # the rebuilt worker confirms that a test assertion actually ran.
        if worker.exit_code == 0 and worker.assertions_run == 0:
            return WorkerReply(
                exit_code=1,
                log="NoAssertionExecutedError: checks.py did not confirm any assertion",
                files={},
            )
        return worker


    def execute_python(self, directory: Path) -> WorkerReply:
        """Run the study with a fresh tmpfs, independent of the tests.

        Args:
            directory: Read-only script and data bundle.

        Returns:
            Study result, log and output files.
        """
        return self._execute(directory, "run")


    def run(self, script: Script, dataset: bytes) -> WorkerReply:
        """Run both stages, refusing to advance after a failed test.

        Args:
            script: Proposed study and its tests.
            dataset: Authorized snapshot bytes.

        Returns:
            Verified worker envelope from the last stage executed.
        """
        with TemporaryDirectory() as private:
            directory = Path(private) / "task"
            directory.mkdir()
            self.create_script(directory, script, dataset)
            checks = self.run_tests(directory)
            if checks.exit_code:
                return checks
            result = self.execute_python(directory)
            return result.model_copy(update={"assertions_run": checks.assertions_run})
