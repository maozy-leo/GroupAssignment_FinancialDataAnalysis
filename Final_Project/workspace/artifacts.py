"""Capability-scoped, content-addressed tables and files for one task."""

from __future__ import annotations

import hashlib
from contextlib import closing
from pathlib import Path
import re
import shutil
import sqlite3
from uuid import uuid4

import duckdb
import pandas as pd
from pydantic_core import to_jsonable_python

from . import ARTIFACT_FORMATS, Workspace


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _projection(schema: list[str], columns: list[str] | None) -> tuple[list[str], str]:
    """Select approved columns by position so no input names enter SQL.

    Args:
        schema: Ordered column names from the verified Parquet file.
        columns: Distinct column names in output order, or None for every field.

    Returns:
        Selected names and a DuckDB projection of one-based column positions.
    """
    if columns is None:
        return schema, "*"
    if not isinstance(columns, list) or not columns:
        raise ValueError("columns 必须是非空列名列表或 null")
    if not all(isinstance(name, str) for name in columns):
        raise ValueError("columns 中的每个列名都必须是字符串")
    if len(set(columns)) != len(columns):
        raise ValueError("columns 不能包含重复列名")

    positions = {name: index for index, name in enumerate(schema, start=1)}
    unknown = [name for name in columns if name not in positions]
    if unknown:
        raise ValueError(f"columns 包含表中不存在的列 {unknown}")
    return columns.copy(), ", ".join(f"#{positions[name]}" for name in columns)


def object_name(digest: str, extension: str) -> str:
    """Build a single content-addressed filename from untrusted metadata.

    Args:
        digest: Lowercase SHA-256 hexadecimal identifier.
        extension: Registered output format without the dot.

    Returns:
        A filename with no path components.
    """
    if not isinstance(digest, str) or not re.fullmatch("[a-f0-9]{64}", digest):
        raise ValueError("无效的研究产物编号")
    if not isinstance(extension, str) or extension not in ARTIFACT_FORMATS:
        raise ValueError("不支持该产物格式")
    return f"{digest}.{extension}"


class ArtifactContext:
    """Resolve only explicitly granted references and outputs of the current task."""

    def __init__(
        self,
        workspace: Workspace,
        refs: list[dict],
        run_id: str | None = None,
    ) -> None:
        self.workspace = workspace
        self.run_id = run_id
        self.refs = {ref["id"]: ref for ref in refs}


    def _checked_path(self, artifact_id: str) -> Path:
        reference = self.refs.get(artifact_id)
        if not reference:
            raise ValueError("没有对应的研究产物或超出当前任务权限")
        path = self.workspace.objects / object_name(artifact_id, reference["format"])
        if path.is_symlink() or not path.is_file() or _digest(path) != artifact_id:
            raise ValueError("研究产物不存在或完整性校验失败")
        return path


    def _publish(
        self,
        temporary: Path,
        digest: str,
        extension: str,
    ) -> None:
        """Register ownership before a concurrent deletion can see the file.

        Args:
            temporary: Complete, unpublished file in the object directory.
            digest: SHA-256 of its contents.
            extension: Registered file format.

        Returns:
            None. Run-scoped writes share the deletion transaction's SQLite lock.
        """
        destination = self.workspace.objects / object_name(digest, extension)
        if self.run_id is None:
            temporary.replace(destination)
            return

        # Results can be cancelled or fail before their next reply checkpoint.
        with closing(sqlite3.connect(self.workspace.database, timeout=10)) as connection, connection:
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute(
                "INSERT OR IGNORE INTO exchange_objects VALUES (?, ?, ?)",
                (self.run_id, digest, extension),
            )
            temporary.replace(destination)


    def read_file(self, artifact_id: str) -> tuple[bytes, str]:
        """Read a file after checking its grant and SHA-256.

        Args:
            artifact_id: Opaque ID from this context.

        Returns:
            Original bytes and allowlisted format.
        """
        path = self._checked_path(artifact_id)
        return path.read_bytes(), self.refs[artifact_id]["format"]


    def copy_to(self, destination: Workspace) -> None:
        """Export verified grants without materializing large tables in memory.

        Args:
            destination: Private staging workspace allocated by the host.

        Returns:
            None. Files retain their content-addressed names.
        """
        for artifact_id in self.refs:
            source = self._checked_path(artifact_id)
            shutil.copyfile(source, destination.objects / source.name)


    def _table_path(self, artifact_id: str) -> Path:
        """Resolve a verified Parquet file granted to this context."""
        if self.refs.get(artifact_id, {}).get("format") != "parquet":
            raise ValueError("该表不属于本任务或格式错误")
        return self._checked_path(artifact_id)


    def read_table(self, artifact_id: str) -> pd.DataFrame:
        """Resolve an authorized, verified research table.

        Args:
            artifact_id: A Parquet ID issued to this context.

        Returns:
            Original table with shape [rows, fields].
        """
        path = self._table_path(artifact_id)
        with duckdb.connect() as connection:
            return connection.read_parquet(str(path)).df()


    def read_page(
        self,
        artifact_id: str,
        columns: list[str] | None,
        offset: int,
        limit: int,
    ) -> dict:
        """Read a bounded page in the stored row order without loading a DataFrame.

        Args:
            artifact_id: Parquet artifact ID already granted to this task.
            columns: Ordered, distinct schema names or None for all columns.
            offset: Nonnegative number of rows to skip.
            limit: Maximum number of rows to return, from 1 to 100.

        Returns:
            JSON-ready column names, row dictionaries, total row count, offset
            and next offset (None at end). Dates use ISO 8601. Missing values
            and non-finite floats become null.
        """
        if type(offset) is not int or offset < 0:
            raise ValueError(f"offset 必须是非负整数，实际为 {offset!r}")
        if type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError(f"limit 必须是 1 到 100 的整数，实际为 {limit!r}")

        path = self._table_path(artifact_id)
        with duckdb.connect() as connection:
            table = connection.read_parquet(str(path))
            names, projection = _projection(table.columns, columns)
            total_rows = table.count("*").fetchone()[0]
            rows = []
            if offset < total_rows:
                page = table.select(projection).limit(limit, offset)
                rows = [dict(zip(names, row, strict=True)) for row in page.fetchall()]

        end = offset + len(rows)
        return {
            "columns": names,
            "rows": to_jsonable_python(rows, inf_nan_mode="null", bytes_mode="base64"),
            "total_rows": total_rows,
            "offset": offset,
            "next_offset": end if end < total_rows else None,
        }


    def save_table(self, name: str, frame: pd.DataFrame) -> str:
        """Persist an immutable table for use by dependent tasks.

        Args:
            name: Semantic artifact kind.
            frame: Financial observations with shape [rows, fields].

        Returns:
            SHA-256 of the persisted Parquet bytes.
        """
        temporary = self.workspace.objects / f"{uuid4().hex}.part"
        try:
            with duckdb.connect() as connection:
                connection.from_df(frame).write_parquet(str(temporary))
            digest = _digest(temporary)
            self._publish(temporary, digest, "parquet")
        finally:
            temporary.unlink(missing_ok=True)

        self.refs[digest] = {"id": digest, "type": name, "format": "parquet"}
        return digest


    def save_query_table(self, content: bytes) -> str:
        """Store bounded Parquet bytes from the fixed SQL worker without type conversion.

        Args:
            content: Result of the trusted DuckDB writer. Never accept Python uploads.

        Returns:
            Verified table ID for the current study.
        """
        if not 8 <= len(content) <= 8 * 1024**2:
            raise ValueError("SQL 结果文件为空或超过 8 MiB。")
        digest = hashlib.sha256(content).hexdigest()
        temporary = self.workspace.objects / f"{uuid4().hex}.part"
        try:
            temporary.write_bytes(content)
            with duckdb.connect() as db:
                table = db.read_parquet(str(temporary))
                if len(table.columns) > 100 or table.count("*").fetchone()[0] > 100_000:
                    raise ValueError("SQL 结果超过 100 列或 100000 行。")
            self._publish(temporary, digest, "parquet")
        finally:
            temporary.unlink(missing_ok=True)

        self.refs[digest] = {"id": digest, "type": "query_result", "format": "parquet"}
        return digest


    def save_image(self, name: str, content: bytes) -> str:
        """Publish a PNG produced by a research tool.

        Args:
            name: Figure label.
            content: PNG bytes.

        Returns:
            Immutable figure ID.
        """
        return self.save_artifact(name, content, "png")["id"]


    def save_artifact(
        self,
        name: str,
        content: bytes,
        extension: str,
    ) -> dict:
        """Atomically publish a bounded non-tabular output.

        Args:
            name: Descriptive label, never used to construct a path.
            content: File bytes, up to 16 MiB.
            extension: Allowed file format. Only trusted L2 tools publish Parquet.

        Returns:
            Reference for the output manifest.
        """
        if extension not in ARTIFACT_FORMATS - {"parquet"} or len(content) > 16 * 1024**2:
            raise ValueError("文件格式或大小超出研究产物限制")
        if extension == "png" and not content.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError("无效的 PNG 图片")
        digest = hashlib.sha256(content).hexdigest()
        temporary = self.workspace.objects / f"{uuid4().hex}.part"
        try:
            temporary.write_bytes(content)
            self._publish(temporary, digest, extension)
        finally:
            temporary.unlink(missing_ok=True)
        reference = {"id": digest, "type": name, "format": extension}
        self.refs[digest] = reference
        return reference
