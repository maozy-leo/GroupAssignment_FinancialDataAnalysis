"""Run Codex research functions against one granted table inside the Docker worker."""

from __future__ import annotations

import csv
from io import BytesIO, StringIO
import re
from subprocess import TimeoutExpired

import pandas as pd
from PIL import Image
from pydantic import ValidationError

from execution.sandbox import IMAGE, ExecutionManager, Script, WorkerReply
from orchestration.coding import Findings, executable, read_execution_log, script_diagnostic
from research_tools import Artifact, ToolRequest, ToolResult
from workspace.artifacts import ArtifactContext


MAX_OUTPUT_BYTES = 8 * 1024**2
MAX_METRICS_BYTES = 64 * 1024
MAX_CSV_CELLS = 1_000_000
MAX_CSV_COLUMNS = 256
MAX_IMAGE_PIXELS = 16_000_000


def _run(script: Script, snapshot: bytes) -> WorkerReply:
    """Run tests and analysis in separate containers without exposing raw logs.

    Args:
        script: Checked Python module with the worker entry point and tests.
        snapshot: Authorized input table in Parquet format.

    Returns:
        Successful worker reply with a nonzero assertion receipt.
    """
    try:
        reply = ExecutionManager().run(script, snapshot)
    except (TimeoutError, TimeoutExpired) as error:
        raise ValueError("Docker 执行超时，请减少输入规模或简化计算。") from error
    except (RuntimeError, OSError) as error:
        raise ValueError(f"无法运行隔离脚本，请检查 Docker 服务及 {IMAGE} 镜像。") from error
    except ValueError as error:
        raise ValueError(script_diagnostic(error)) from error

    if reply.exit_code:
        raise ValueError(f"隔离测试或执行失败，{read_execution_log(reply.log, script)}")
    if not reply.assertions_run:
        raise ValueError("tests 必须实际运行至少一个 assert 断言。")
    return reply


def _read_csv(content: bytes) -> pd.DataFrame:
    """Validate a bounded CSV and preserve leading zeros in identifier columns.

    Args:
        content: UTF-8 CSV data from an untrusted container.

    Returns:
        Table with shape [records, distinct fields], with blank cells as nulls.
    """
    if b"\x00" in content:
        raise ValueError("CSV 不能包含空字节。")

    try:
        stream = StringIO(content.decode("utf-8-sig"), newline="")
        rows = csv.reader(stream, strict=True)
        names = next(rows, [])
        if not 1 <= len(names) <= MAX_CSV_COLUMNS or any(not name.strip() for name in names):
            raise ValueError(f"CSV 需要 1 至 {MAX_CSV_COLUMNS} 个非空列名。")
        if len({name.casefold() for name in names}) != len(names):
            raise ValueError("CSV 列名不能重复，大小写差异也视作重复。")

        # A small byte payload can contain millions of empty cells. Bound the
        # expanded table before parsing it into pandas columns.
        text_types: dict[str, str] = {}
        for number, row in enumerate(rows, 1):
            if not row:
                continue
            if len(row) != len(names):
                raise ValueError(f"CSV 第 {number} 条记录与表头列数不一致。")
            if number * len(names) > MAX_CSV_CELLS:
                raise ValueError(f"单份 CSV 不能超过 {MAX_CSV_CELLS} 个单元格。")
            for name, value in zip(names, row):
                if re.match(r"0[0-9]", value.strip()):
                    text_types[name] = "string"

        stream.seek(0)
        return pd.read_csv(
            stream,
            dtype=text_types,
            keep_default_na=False,
            na_values=[""],
            float_precision="round_trip",
        )
    except (UnicodeError, csv.Error, pd.errors.ParserError) as error:
        raise ValueError("请导出格式正确、带表头的 UTF-8 CSV。") from error


def _check_png(content: bytes) -> None:
    """Verify image format and size before granting a chart reference.

    Args:
        content: Encoded worker output.

    Returns:
        None on valid PNG data.
    """
    try:
        with Image.open(BytesIO(content), formats=["PNG"]) as image:
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise ValueError(f"PNG 不能超过 {MAX_IMAGE_PIXELS} 像素。")
            image.verify()
    except (OSError, SyntaxError, Image.DecompressionBombError) as error:
        raise ValueError("生成的图表不是有效的 PNG 文件。") from error


def _validate_outputs(
    reply: WorkerReply,
) -> tuple[Findings, dict[str, pd.DataFrame], dict[str, bytes]]:
    """Check all outputs before publishing any artifacts to the study.

    Args:
        reply: Successful container response with base64-encoded outputs.

    Returns:
        Scalar measurements, tables [records, fields] and PNG bytes keyed by stem.
    """
    if "result.json" not in reply.files:
        raise ValueError("未收到 result.json，请让 research(prices) 正常返回指标字典。")
    raw = reply.inspect_artifact("result.json")
    if len(raw) > MAX_METRICS_BYTES:
        raise ValueError("result.json 超过 64 KiB，请仅返回数值摘要。")
    try:
        findings = Findings.model_validate_json(raw)
    except ValidationError as error:
        raise ValueError("research 必须返回 1 至 32 个有限数值组成的扁平字典。") from error
    if any(not key.isidentifier() or len(key) > 60 for key in findings.metrics):
        raise ValueError("指标名必须是长度不超过 60 的 Python 标识符。")

    tables: dict[str, pd.DataFrame] = {}
    images: dict[str, bytes] = {}
    size = len(raw)
    for name in reply.files:
        if name == "result.json":
            continue
        content = reply.inspect_artifact(name)
        size += len(content)
        if size > MAX_OUTPUT_BYTES:
            raise ValueError("输出文件合计不能超过 8 MiB。")
        stem, extension = name.rsplit(".", 1)
        if stem in {"study", "checks", "result"} or stem in tables or stem in images:
            raise ValueError("产物名不能重复或使用 study、checks、result。")
        if extension == "csv":
            tables[stem] = _read_csv(content)
        elif extension == "png":
            _check_png(content)
            images[stem] = content
        else:
            raise ValueError("请仅额外输出 CSV 和 PNG 文件。")
    return findings, tables, images


def execute_python(request: ToolRequest, context: ArtifactContext) -> ToolResult:
    """Run one tested custom analysis and publish its reproducible evidence.

    Args:
        request: run_python request containing artifact_id, source and tests.
        context: Current study's authorized Parquet inputs and artifact store.

    Returns:
        Metrics, executed source and test references, optional tables and charts.

    Raises:
        ValueError: If input, isolation, tests, execution or output checks fail.
    """
    inputs = request.inputs.copy()
    artifact_id = inputs.pop("artifact_id", None)
    if (
        not isinstance(artifact_id, str)
        or context.refs.get(artifact_id, {}).get("format") != "parquet"
    ):
        raise ValueError("artifact_id 必须引用本研究中已授权的 Parquet 表。")

    script = executable(Script.model_validate(inputs))
    snapshot, _ = context.read_file(artifact_id)
    reply = _run(script, snapshot)
    findings, tables, images = _validate_outputs(reply)

    source = context.save_artifact("study", script.source.encode(), "py")
    tests = context.save_artifact("checks", script.tests.encode(), "py")
    artifacts = [Artifact.model_validate(source), Artifact.model_validate(tests)]
    for name, frame in tables.items():
        table_id = context.save_table(name, frame)
        artifacts.append(Artifact(id=table_id, type=name, format="parquet"))
    for name, image in images.items():
        image_id = context.save_image(name, image)
        artifacts.append(Artifact(id=image_id, type=name, format="png"))

    return ToolResult(
        **request.model_dump(exclude={"inputs"}),
        status="success",
        summary=f"自定义 Python 通过 {reply.assertions_run} 个断言，返回 {len(findings.metrics)} 项指标。",
        metrics=findings.metrics,
        artifacts=artifacts,
        warnings=["脚本通过了提交的测试，研究方法和结论仍需另行核验。"],
        provenance={
            "parameters": {
                "artifact_id": artifact_id,
                "source_id": source["id"],
                "tests_id": tests["id"],
            },
            "image": IMAGE,
            "assertions_run": reply.assertions_run,
            "csv_rows": {name: len(frame) for name, frame in tables.items()},
        },
    )
