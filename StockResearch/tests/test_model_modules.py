"""Verify compatible module identity and source hashing after grouping numerical implementations."""

import importlib
from pathlib import Path
import unittest
from unittest.mock import patch

from StockResearch import service


class ModelModuleTests(unittest.TestCase):
    def test_old_paths_resolve_to_same_patchable_module(self) -> None:
        groups = {
            "portfolio": ("allocation", "strategies"),
            "models": ("signals", "expressions", "factor_optimizer"),
            "backtesting": ("execution",),
        }
        for group, modules in groups.items():
            for name in modules:
                old = importlib.import_module(f"StockResearch.{name}")
                new = importlib.import_module(f"StockResearch.{group}.{name}")
                self.assertIs(old, new)
                self.assertEqual(Path(new.__file__).parent.name, group)

    def test_code_signature_tracks_current_numerical_implementation(self) -> None:
        read_original = Path.read_bytes

        def altered_bytes(path: Path) -> bytes:
            value = read_original(path)
            return value + b"changed" if path == affected else value

        original = service._code_signature()
        affected = service.ROOT / "execution.py"
        with patch.object(Path, "read_bytes", altered_bytes):
            self.assertEqual(original, service._code_signature())
            affected = service.ROOT / "backtesting" / "execution.py"
            self.assertNotEqual(original, service._code_signature())
