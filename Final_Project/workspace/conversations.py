"""Transactional, conversation-scoped research history and progress checkpoints."""

from __future__ import annotations

import json
import os
import sqlite3
import stat
from collections.abc import Iterator
from contextlib import ExitStack, closing, contextmanager
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from .artifacts import object_name


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except PermissionError:
        # The owner exists but belongs to a different execution context.
        return True
    except ProcessLookupError:
        return False
    return True


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="microseconds")


def _dump(value: dict) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def _reply_objects(reply: dict) -> set[str]:
    """Read all published file references, including older unindexed exchanges.

    Args:
        reply: Stored assistant checkpoint.

    Returns:
        Unique filenames. Results may contain formats hidden by the UI's ID deduplication.
    """
    references = list(reply.get("artifacts", []))
    for task in reply.get("tasks", []):
        for result in task.get("results", []):
            references.extend(result.get("artifacts", []))
    return {object_name(ref["id"], ref["format"]) for ref in references}


def _exclusive_objects(connection: sqlite3.Connection, conversation_id: str) -> set[str]:
    """Find the thread's files under the same write lock as publication.

    Args:
        connection: SQLite transaction blocking new publications and checkpoints.
        conversation_id: Thread being deleted.

    Returns:
        Filenames with no references outside the selected conversation.
    """
    owned: set[str] = set()
    retained: set[str] = set()
    for owner, digest, extension in connection.execute(
        "SELECT conversation, digest, extension FROM exchange_objects JOIN exchanges USING(run_id)"
    ):
        target = owned if owner == conversation_id else retained
        target.add(object_name(digest, extension))
    for owner, reply in connection.execute("SELECT conversation, reply FROM exchanges"):
        target = owned if owner == conversation_id else retained
        target.update(_reply_objects(json.loads(reply)))

    # Older workspaces can also contain independent, archived Parquet experiments.
    archived = connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='runs'"
    ).fetchone()
    if archived:
        for (digest,) in connection.execute(
            "SELECT value FROM runs, json_tree(runs.record) WHERE key='sha256'"
        ):
            retained.add(object_name(digest, "parquet"))
    return owned - retained


def _detach_thread(
    connection: sqlite3.Connection,
    conversation_id: str,
    expected_updated_at: str | None,
) -> set[str]:
    """Reserve the writer lock, remove the thread records and return unshared files.

    Args:
        connection: New transaction, committed by the caller after file staging.
        conversation_id: Thread selected for deletion.
        expected_updated_at: Timestamp of the confirmed thread, if supplied.

    Returns:
        Validated private filenames for this thread.
    """
    connection.execute("BEGIN IMMEDIATE")
    thread = connection.execute(
        "SELECT status, updated_at FROM conversations WHERE id=?", (conversation_id,)
    ).fetchone()
    if not thread:
        raise ValueError("没有找到指定的研究对话")
    if thread["status"] == "running":
        raise ValueError("研究进行中，请先停止并等待本轮结束再删除")
    if expected_updated_at is not None and thread["updated_at"] != expected_updated_at:
        raise ValueError("对话已更新，请刷新后重试。")
    try:
        names = _exclusive_objects(connection, conversation_id)
    except (ValueError, TypeError, KeyError, AttributeError) as error:
        raise ValueError("研究产物记录异常，未删除对话") from error

    connection.execute("DELETE FROM exchanges WHERE conversation=?", (conversation_id,))
    connection.execute("DELETE FROM conversations WHERE id=?", (conversation_id,))
    return names


def stop_tasks(message: dict, status: str) -> None:
    """Close unfinished DAG nodes while retaining completed observations.

    Args:
        message: The assistant checkpoint for one run.
        status: Terminal state of the run, failed or cancelled.

    Returns:
        None. Updates the task states in place.
    """
    for task in message["tasks"]:
        if task["status"] in {"PENDING", "READY", "RUNNING"}:
            task["status"] = "CANCELLED" if status == "cancelled" else "BLOCKED"


class ConversationStore:
    """Index each exchange separately so checkpoints never overwrite other turns."""

    def __init__(self, database: Path) -> None:
        self.database = database
        with self.connection() as connection:
            connection.executescript("""
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY, title TEXT NOT NULL, updated_at TEXT NOT NULL,
                    status TEXT NOT NULL, owner INTEGER, cancel INTEGER DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS exchanges (
                    run_id TEXT PRIMARY KEY,
                    conversation TEXT NOT NULL REFERENCES conversations(id),
                    question TEXT NOT NULL, reply TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS exchange_history ON exchanges(conversation);
                CREATE TABLE IF NOT EXISTS exchange_objects (
                    run_id TEXT NOT NULL REFERENCES exchanges(run_id) ON DELETE CASCADE,
                    digest TEXT NOT NULL, extension TEXT NOT NULL,
                    PRIMARY KEY (run_id, digest, extension)
                );
            """)
            connection.execute("BEGIN IMMEDIATE")
            pending = connection.execute(
                "SELECT id, owner FROM conversations WHERE status='running'"
            ).fetchall()
            for conversation_id, owner in pending:
                if not _alive(owner):
                    self._recover(connection, conversation_id)


    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        """Open a short transaction and always release SQLite resources.

        Returns:
            Context manager yielding a connection with named columns.
        """
        with closing(sqlite3.connect(self.database, timeout=10)) as connection, connection:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys = ON")
            yield connection


    def _recover(self, connection: sqlite3.Connection, conversation_id: str) -> None:
        row = connection.execute(
            "SELECT reply FROM exchanges WHERE conversation=? ORDER BY rowid DESC LIMIT 1",
            (conversation_id,),
        ).fetchone()
        reply = json.loads(row["reply"])
        reply.update(status="failed", content="上次研究进程已退出。可在本对话中重新提交。")
        stop_tasks(reply, "failed")
        self._save(connection, conversation_id, reply)


    def create(self) -> str:
        """Create a thread without importing settings from another conversation.

        Returns:
            Opaque conversation ID.
        """
        conversation_id = uuid4().hex
        with self.connection() as connection:
            connection.execute(
                "INSERT INTO conversations(id,title,updated_at,status) VALUES(?,?,?,'idle')",
                (conversation_id, "新研究", _now()),
            )
        return conversation_id


    def history(self) -> list[dict]:
        """List thread labels without exposing any messages to other agents.

        Returns:
            Most recently updated thread first.
        """
        with self.connection() as connection:
            rows = connection.execute(
                "SELECT id,title,updated_at,status FROM conversations ORDER BY updated_at DESC"
            )
            return [dict(row) for row in rows]


    def delete(
        self,
        conversation_id: str,
        objects: Path,
        *,
        expected_updated_at: str | None = None,
    ) -> int:
        """Remove a thread and stage its private files until the deletion commits.

        Args:
            conversation_id: ID of the selected inactive thread.
            objects: Workspace directory containing the immutable files.
            expected_updated_at: Optional comparison with the confirmed version.

        Returns:
            Number of files actually removed.

        Raises:
            ValueError: The thread is missing, active, or contains unsafe references.
        """
        if objects != self.database.parent / "objects" or objects.is_symlink():
            raise ValueError("研究产物目录无效，未删除对话")
        removed = 0
        try:
            with (
                self.connection() as connection,
                TemporaryDirectory(dir=objects) as staging,
                ExitStack() as rollback,
            ):
                names = _detach_thread(connection, conversation_id, expected_updated_at)
                for name in sorted(names):
                    path = objects / name
                    try:
                        mode = path.lstat().st_mode
                    except FileNotFoundError:
                        continue
                    if not stat.S_ISREG(mode):
                        raise ValueError("研究产物必须为普通文件，未删除对话")
                    staged = path.rename(Path(staging) / name)
                    rollback.callback(staged.replace, path)
                    removed += 1
                connection.commit()
                rollback.pop_all()
        except sqlite3.Error as error:
            raise RuntimeError("删除研究记录失败，请稍后重试") from error
        except OSError as error:
            raise RuntimeError("清理研究文件失败，请检查目录权限") from error
        return removed


    def get(self, conversation_id: str) -> dict:
        """Read all exchanges in one consistent snapshot.

        Args:
            conversation_id: Thread to resume.

        Returns:
            Thread metadata with alternating user and assistant messages.
        """
        with self.connection() as connection:
            connection.execute("BEGIN")
            thread = connection.execute(
                "SELECT id,title,updated_at,status FROM conversations WHERE id=?",
                (conversation_id,),
            ).fetchone()
            if not thread:
                raise ValueError("没有找到指定的研究对话")
            rows = connection.execute(
                "SELECT * FROM exchanges WHERE conversation=? ORDER BY rowid",
                (conversation_id,),
            )
            messages = []
            for row in rows:
                messages.append({
                    "run_id": row["run_id"],
                    "role": "user",
                    "content": row["question"],
                    "tasks": [],
                    "artifacts": [],
                    "review": [],
                })
                messages.append(json.loads(row["reply"]))
        return {**thread, "messages": messages}


    def begin(self, conversation_id: str, question: str) -> dict:
        """Atomically reserve one active run per thread, including across processes.

        Args:
            conversation_id: Existing thread ID.
            question: User input, limited to 4000 characters.

        Returns:
            Initial assistant message to checkpoint as the graph advances.
        """
        if not isinstance(question, str) or not 1 <= len(question.strip()) <= 4000:
            raise ValueError("研究问题应为 1 到 4000 字")
        question = question.strip()
        reply = {
            "run_id": uuid4().hex,
            "role": "assistant",
            "status": "running",
            "content": "正在规划研究…",
            "tasks": [],
            "artifacts": [],
            "review": [],
        }
        with self.connection() as connection:
            cursor = connection.execute(
                """UPDATE conversations SET status='running',owner=?,cancel=0,updated_at=?,
                   title=CASE WHEN status='idle' THEN ? ELSE title END
                   WHERE id=? AND status!='running'""",
                (os.getpid(), _now(), " ".join(question.split())[:40], conversation_id),
            )
            if not cursor.rowcount:
                raise ValueError("对话不存在或已有研究在进行中")
            connection.execute(
                "INSERT INTO exchanges VALUES (?,?,?,?)",
                (reply["run_id"], conversation_id, question, _dump(reply)),
            )
        return reply


    def cancel(self, conversation_id: str) -> None:
        """Request cooperative cancellation without touching other conversations.

        Args:
            conversation_id: Thread with an active run.

        Returns:
            None.
        """
        with self.connection() as connection:
            connection.execute(
                "UPDATE conversations SET cancel=1 WHERE id=? AND status='running'",
                (conversation_id,),
            )


    def cancelled(self, conversation_id: str) -> bool:
        """Read the cancellation flag for a running conversation.

        Args:
            conversation_id: Current thread ID.

        Returns:
            Whether to stop scheduling further work.
        """
        with self.connection() as connection:
            return bool(connection.execute(
                "SELECT cancel FROM conversations WHERE id=?", (conversation_id,)
            ).fetchone()[0])


    def _save(
        self,
        connection: sqlite3.Connection,
        conversation_id: str,
        reply: dict,
    ) -> None:
        cursor = connection.execute(
            "UPDATE exchanges SET reply=? WHERE run_id=? AND conversation=?",
            (_dump(reply), reply["run_id"], conversation_id),
        )
        if not cursor.rowcount:
            raise ValueError("对话与实验 ID 不匹配")
        connection.execute(
            "UPDATE conversations SET updated_at=?,status=? WHERE id=?",
            (_now(), reply["status"], conversation_id),
        )


    def save(self, conversation_id: str, reply: dict) -> None:
        """Checkpoint only the current exchange and its thread's summary.

        Args:
            conversation_id: Current thread ID.
            reply: Assistant message including the task graph and results.

        Returns:
            None.
        """
        with self.connection() as connection:
            self._save(connection, conversation_id, reply)
