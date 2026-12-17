"""Capability-scoped, content-addressed tables and files for one task."""

from __future__ import annotations

import hashlib
from pathlib import Path
import re
from uuid import uuid4

import duckdb
import pandas as pd

from . import Workspace


FORMATS = {"parquet", "png", "csv", "json", "txt", "py"}


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class ArtifactContext:
    """Resolve only explicitly granted references and outputs of the current task."""

    def __init__(self, workspace: Workspace, refs: list[dict]) -> None:
        self.workspace = workspace
        self.refs = {ref["id"]: ref for ref in refs}


    def _checked_path(self, artifact_id: str) -> Path:
        reference = self.refs.get(artifact_id)
        if not reference or not re.fullmatch("[a-f0-9]{64}", artifact_id):
            raise ValueError("没有对应的研究产物或超出当前任务权限")
        extension = reference["format"]
        if extension not in FORMATS:
            raise ValueError("不支持该产物格式")
        path = self.workspace.objects / f"{artifact_id}.{extension}"
        if path.is_symlink() or not path.is_file() or _digest(path) != artifact_id:
            raise ValueError("研究产物不存在或完整性校验失败")
        return path


    def read_file(self, artifact_id: str) -> tuple[bytes, str]:
        """Read a file after checking its grant and SHA-256.

        Args:
            artifact_id: Opaque ID from this context.

        Returns:
            Original bytes and allowlisted format.
        """
        path = self._checked_path(artifact_id)
        return path.read_bytes(), self.refs[artifact_id]["format"]


    def read_table(self, artifact_id: str) -> pd.DataFrame:
        """Resolve an authorized, verified research table.

        Args:
            artifact_id: A Parquet ID issued to this context.

        Returns:
            Original table with shape [rows, fields].
        """
        if self.refs.get(artifact_id, {}).get("format") != "parquet":
            raise ValueError("该表不属于本任务或格式错误")
        path = self._checked_path(artifact_id)
        with duckdb.connect() as connection:
            return connection.read_parquet(str(path)).df()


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
            temporary.replace(self.workspace.objects / f"{digest}.parquet")
        finally:
            temporary.unlink(missing_ok=True)

        self.refs[digest] = {"id": digest, "type": name, "format": "parquet"}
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
        if extension not in FORMATS - {"parquet"} or len(content) > 16 * 1024**2:
            raise ValueError("文件格式或大小超出研究产物限制")
        if extension == "png" and not content.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError("无效的 PNG 图片")
        digest = hashlib.sha256(content).hexdigest()
        temporary = self.workspace.objects / f"{uuid4().hex}.part"
        try:
            temporary.write_bytes(content)
            temporary.replace(self.workspace.objects / f"{digest}.{extension}")
        finally:
            temporary.unlink(missing_ok=True)
        reference = {"id": digest, "type": name, "format": extension}
        self.refs[digest] = reference
        return reference
