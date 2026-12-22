"""Scope L2 grants to one study and explicitly publish completed local research."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from uuid import uuid4

from pydantic import JsonValue

from research_tools import RESEARCH_REGISTRY, ToolRequest, ToolResult
from research_tools.contracts import StrictModel
from workspace import Workspace
from workspace.artifacts import ArtifactContext, object_name


Executor = Callable[[ToolRequest, ArtifactContext], ToolResult]


class Report(StrictModel):
    """Persist the analyst's interpretation separately from measured tool results."""

    study_id: str
    saved_at: str
    title: str
    question: str
    conclusion: str
    calls: list[ToolResult]


    def markdown(self) -> str:
        """Render a portable report with relative links to the archived evidence.

        Returns:
            UTF-8 Markdown containing the question, interpretation and actual runs.
        """
        lines = [
            f"# {self.title}",
            f"研究编号 `{self.study_id}` · {self.saved_at} · [完整调用记录](manifest.json)",
            "## 研究问题",
            self.question,
            "## 分析结论",
            self.conclusion,
            "## 计算与证据",
        ]
        for index, result in enumerate(self.calls, 1):
            lines.append(f"### {index}. `{result.tool}` · {result.version}")
            lines.append(result.summary)
            lines.extend(f"> {warning}" for warning in result.warnings)
            evidence = {
                "parameters": result.provenance["parameters"],
                "metrics": result.metrics,
            }
            values = json.dumps(evidence, ensure_ascii=False, indent=2)
            lines.append(
                "<details>\n<summary>实际参数和指标</summary>\n\n"
                f"```json\n{values}\n```\n\n</details>"
            )
            tables = []
            scripts = []
            for artifact in result.artifacts:
                filename = object_name(artifact.id, artifact.format)
                link = f"[{artifact.type}](objects/{filename})"
                if artifact.format == "png":
                    lines.append(f"!{link}")
                elif artifact.format == "py":
                    scripts.append(link)
                else:
                    tables.append(link)
            if tables:
                lines.append("明细表　" + " · ".join(tables))
            if scripts:
                lines.append("程序和测试　" + " · ".join(scripts))

        return "\n\n".join(lines) + "\n"


@dataclass
class Study:
    """Keep only successfully issued artifact grants in the working history."""

    directory: Path
    calls: list[ToolResult] = field(default_factory=list)


    def context(self) -> ArtifactContext:
        """Create a fresh grant list, preventing failed calls from granting files.

        Returns:
            Storage scoped to outputs of completed tools in this study alone.
        """
        grants = [
            artifact.model_dump()
            for result in self.calls
            for artifact in result.artifacts
        ]
        return ArtifactContext(Workspace(self.directory), grants)


    def invoke(
        self,
        name: str,
        inputs: dict[str, JsonValue],
        executor: Executor,
    ) -> ToolResult:
        """Run one step with a server-owned identity and validated inputs.

        Args:
            name: Registered L2 name.
            inputs: JSON parameters, including any earlier artifact references.
            executor: Registry or explicitly selected custom operation.

        Returns:
            The original typed result, including structured L2 errors.
        """
        request = ToolRequest(
            tool=name,
            run_id=self.directory.name,
            task_id=f"step_{len(self.calls) + 1}",
            inputs=inputs,
        )
        result = executor(request, self.context())
        if result.status == "success":
            self.calls.append(result)
        return result


class Studies:
    """Own temporary studies for one stdio connection and local immutable reports."""

    def __init__(self, scratch: Path, archive: Path) -> None:
        self.scratch = scratch
        self.archive = archive
        self.active: dict[str, Study] = {}


    def run(
        self,
        study_id: str | None,
        tool: str,
        inputs: dict[str, JsonValue],
        *,
        executor: Executor = RESEARCH_REGISTRY.invoke,
    ) -> ToolResult:
        """Continue an active study or allocate a fresh random ID on first success.

        Args:
            study_id: Current connection's ID, or None for a new study.
            tool: Registered tool or MCP operation name.
            inputs: Parameters validated by the registry.
            executor: Trusted adapter chosen by the endpoint, never by the input name.

        Returns:
            Result whose run_id doubles as the study ID.
        """
        if study_id is not None:
            if study_id not in self.active:
                raise ValueError("研究未打开或已归档。新研究请省略 study_id。")
            return self.active[study_id].invoke(tool, inputs, executor)

        with TemporaryDirectory(dir=self.scratch) as attempt:
            study = Study(Path(attempt) / uuid4().hex)
            result = study.invoke(tool, inputs, executor)
            if result.status == "success":
                study.directory = study.directory.rename(self.scratch / result.run_id)
                self.active[result.run_id] = study
            return result


    def open_report(self, study_id: str) -> Report:
        """Load an explicitly named archive, without scanning other studies.

        Args:
            study_id: Validated random 32-character study ID.

        Returns:
            Saved report after matching the manifest to its directory.
        """
        directory = self.archive / study_id
        manifest = directory / "manifest.json"
        if (
            directory.parent != self.archive
            or directory.is_symlink()
            or (directory / "objects").is_symlink()
            or manifest.is_symlink()
            or not manifest.is_file()
        ):
            raise ValueError("没有此研究记录，请检查 study_id。")
        report = Report.model_validate_json(manifest.read_bytes())
        if report.study_id != study_id or any(call.run_id != study_id for call in report.calls):
            raise ValueError("研究编号与归档记录不符。")
        return report


    def context(self, study_id: str) -> ArtifactContext:
        """Resolve only files granted by active calls or a saved manifest.

        Args:
            study_id: Current or archived study ID.

        Returns:
            Scoped context for verified table and figure reads.
        """
        if study_id in self.active:
            return self.active[study_id].context()

        report = self.open_report(study_id)
        return Study(self.archive / study_id, report.calls).context()


    def save(
        self,
        study_id: str,
        title: str,
        question: str,
        conclusion: str,
    ) -> dict:
        """Publish a completed study in one rename on the same filesystem.

        Args:
            study_id: ID issued on the current connection.
            title: Human-readable report title, never used for a path.
            question: Research question and requested constraints.
            conclusion: Analyst interpretation in Markdown.

        Returns:
            Study ID, number of successful calls and local report path.
        """
        study = self.active.get(study_id)
        if study is None:
            raise ValueError("只能保存当前连接中尚未归档的研究。")

        report = Report(
            study_id=study_id,
            saved_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            title=title,
            question=question,
            conclusion=conclusion,
            calls=study.calls,
        )
        # Drafts live in system temp. Publish only granted, verified objects and
        # rename the completed directory atomically on the archive filesystem.
        destination = self.archive / study_id
        self.archive.mkdir(mode=0o700, parents=True, exist_ok=True)
        with TemporaryDirectory(dir=self.archive) as staging:
            folder = Path(staging) / study_id
            study.context().copy_to(Workspace(folder))
            manifest = folder / "manifest.json"
            manifest.write_text(report.model_dump_json(indent=2), encoding="utf-8")
            (folder / "report.md").write_text(report.markdown(), encoding="utf-8")
            folder.rename(destination)

        del self.active[study_id]
        shutil.rmtree(study.directory, ignore_errors=True)
        return {
            "study_id": study_id,
            "calls": len(report.calls),
            "report": str(destination / "report.md"),
        }
