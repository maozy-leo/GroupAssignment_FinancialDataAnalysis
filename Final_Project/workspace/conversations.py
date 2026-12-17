"""Transactional, conversation-scoped research history and progress checkpoints."""

from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import datetime
from pathlib import Path
from uuid import uuid4


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="microseconds")


def _dump(value: dict) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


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
