"""Delete only the selected thread and files with no remaining owners."""

import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from unittest.mock import patch

import pandas as pd

from orchestration import ChatService
from workspace.artifacts import ArtifactContext


class ConversationDeleteTests(unittest.TestCase):
    """Use independent clients and a disposable database for every test."""

    def setUp(self) -> None:
        """Create a private workspace with a separate deletion client."""
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.chat = ChatService(self.home)
        self.observer = ChatService(self.home)
        self.thread = self.chat.create()
        self.objects = self.chat.workspace.objects


    def _record(self, thread: str, references: list[dict]) -> None:
        """Save a historical message that predates per-run file registration."""
        reply = self.chat.store.begin(thread, "记录历史产物")
        reply.update(status="succeeded", artifacts=references)
        self.chat.store.save(thread, reply)


    def test_idle_running_and_unknown(self) -> None:
        """Reject active, cancellation-pending and absent conversations."""
        other = self.chat.create()
        self.assertEqual(self.observer.delete(other), 0)
        with self.assertRaisesRegex(ValueError, "没有找到"):
            self.observer.delete(other)

        reply = self.chat.store.begin(self.thread, "尚未结束")
        with self.assertRaisesRegex(ValueError, "进行中"):
            self.observer.delete(self.thread)
        self.chat.cancel(self.thread)
        with self.assertRaisesRegex(ValueError, "进行中"):
            self.observer.delete(self.thread)
        reply.update(status="cancelled")
        self.chat.store.save(self.thread, reply)
        self.assertEqual(self.observer.delete(self.thread), 0)
        self.assertEqual(self.chat.history(), [])


    def test_stale_confirmation(self) -> None:
        """Reject confirmation if another client has already finished a new turn."""
        before = self.chat.get(self.thread)["updated_at"]
        self._record(self.thread, [])
        with self.assertRaisesRegex(ValueError, "已更新"):
            self.observer.delete(self.thread, expected_updated_at=before)
        current = self.chat.get(self.thread)["updated_at"]
        self.assertEqual(self.observer.delete(self.thread, expected_updated_at=current), 0)


    def test_old_checkpoints_and_shared_files(self) -> None:
        """Respect nested references, repeated messages and same-hash file formats."""
        context = ArtifactContext(self.chat.workspace, [])
        shared = context.save_artifact("summary", b"report", "md")
        text = context.save_artifact("raw", b"report", "txt")
        private = context.save_artifact("study", b"print(1)", "py")
        unrelated = context.save_artifact("separate", b"standalone", "csv")
        self._record(self.thread, [shared, private])
        reply = self.chat.store.begin(self.thread, "重新研究")
        reply.update(
            status="succeeded",
            artifacts=[private, shared],
            tasks=[{"results": [{"artifacts": [text, shared]}]}],
        )
        self.chat.store.save(self.thread, reply)

        other = self.chat.create()
        self._record(other, [shared])
        self.assertEqual(self.observer.delete(self.thread), 2)
        self.assertEqual(self.chat.artifact(other, shared["id"]), (b"report", "md"))
        with self.assertRaises(ValueError):
            self.chat.get(self.thread)
        self.assertEqual(self.chat.delete(other), 1)
        self.assertEqual(list(self.objects.iterdir()), [self.objects / f"{unrelated['id']}.csv"])


    def test_pending_outputs_and_missing_files(self) -> None:
        """Protect a concurrent writer even before its first result checkpoint."""
        other = self.chat.create()
        reply = self.chat.store.begin(other, "并行任务")
        context = ArtifactContext(self.chat.workspace, [], run_id=reply["run_id"])
        shared = context.save_artifact("result", b"{}", "json")
        context.save_table("prices", pd.DataFrame({"price": [12.5]}))
        missing = context.save_artifact("log", b"empty", "txt")
        (self.objects / f"{missing['id']}.txt").unlink()

        self._record(self.thread, [shared])
        self.assertEqual(self.observer.delete(self.thread), 0)
        self.assertEqual(context.read_file(shared["id"]), (b"{}", "json"))
        reply.update(status="failed")
        self.chat.store.save(other, reply)
        self.assertEqual(self.observer.delete(other), 2)
        self.assertEqual(list(self.objects.iterdir()), [])
        with self.chat.store.connection() as connection:
            for table in ("conversations", "exchanges", "exchange_objects"):
                self.assertIsNone(connection.execute(f"SELECT 1 FROM {table}").fetchone())


    def test_delete_waits_for_concurrent_publication(self) -> None:
        """Race a second client's deletion against an uncommitted file claim."""
        initial = ArtifactContext(self.chat.workspace, [])
        shared = initial.save_artifact("report", b"same", "md")
        self._record(self.thread, [shared])
        other = self.chat.create()
        reply = self.chat.store.begin(other, "同时生成相同报告")
        writer = ArtifactContext(self.chat.workspace, [], run_id=reply["run_id"])
        published = Event()
        resume = Event()
        replace = Path.replace

        def pause_before_commit(source: Path, destination: Path) -> Path:
            path = replace(source, destination)
            published.set()
            if not resume.wait(5):
                raise TimeoutError("等待测试释放写入锁超时")
            return path

        with patch.object(Path, "replace", pause_before_commit), ThreadPoolExecutor(2) as pool:
            writing = pool.submit(
                writer.save_artifact,
                "report",
                b"same",
                "md",
            )
            try:
                self.assertTrue(published.wait(5))
                deleting = pool.submit(self.observer.delete, self.thread)
                with self.assertRaises(TimeoutError):
                    deleting.result(timeout=0.05)
            finally:
                resume.set()
            self.assertEqual(writing.result(), shared)
            self.assertEqual(deleting.result(), 0)

        reply.update(status="succeeded", artifacts=[shared])
        self.chat.store.save(other, reply)
        self.assertEqual(self.chat.artifact(other, shared["id"]), (b"same", "md"))
        self.assertEqual(self.chat.delete(other), 1)


    def test_archived_parquet(self) -> None:
        """Keep a table still linked from a previous independent experiment."""
        context = ArtifactContext(self.chat.workspace, [])
        digest = context.save_table("quotes", pd.DataFrame({"close": [1.0]}))
        self._record(self.thread, [context.refs[digest]])
        with self.chat.store.connection() as connection:
            connection.execute("CREATE TABLE runs(record TEXT)")
            archive = {"artifacts": {"quotes": {"sha256": digest}}}
            connection.execute("INSERT INTO runs VALUES (?)", (json.dumps(archive),))
        self.assertEqual(self.chat.delete(self.thread), 0)
        self.assertEqual(context.read_table(digest)["close"].tolist(), [1.0])


    def test_unsafe_paths(self) -> None:
        """A forged reference or symlink must never remove another file."""
        outside = self.home / "outside.txt"
        outside.write_bytes(b"safe")
        digest = "a" * 64
        path = self.objects / f"{digest}.txt"
        path.symlink_to(outside)
        self._record(self.thread, [{"id": digest, "format": "txt"}])
        with self.assertRaises(ValueError):
            self.chat.delete(self.thread)
        path.unlink()
        self._record(self.thread, [{"id": "../outside", "format": "txt"}])
        with self.assertRaises(ValueError):
            self.chat.delete(self.thread)
        self.assertEqual(outside.read_bytes(), b"safe")
        self.assertEqual(len(self.chat.get(self.thread)["messages"]), 4)


    def test_partial_failure_restores_files_and_history(self) -> None:
        """Roll back both filesystem and database when a later move fails."""
        context = ArtifactContext(self.chat.workspace, [])
        files = [context.save_artifact("log", raw, "txt") for raw in (b"one", b"two")]
        self._record(self.thread, files)
        first, second = sorted(self.objects.iterdir())
        original = Path.rename

        def fail_second(path: Path, destination: Path) -> Path:
            if path == second:
                raise PermissionError
            return original(path, destination)

        with patch.object(Path, "rename", fail_second):
            with self.assertRaises(RuntimeError):
                self.observer.delete(self.thread)
        self.assertEqual(sorted(self.objects.iterdir()), [first, second])
        self.assertEqual(self.chat.artifact(self.thread, files[0]["id"]), (b"one", "txt"))
        self.assertEqual(self.observer.delete(self.thread), 2)
