from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from cli_paths import REPO_ROOT, resolve_cli_path, resolve_optional_cli_path  # noqa: E402


class CliPathsTest(unittest.TestCase):
    def test_accepts_paths_inside_repo_and_temp(self) -> None:
        repo_target = Path(REPO_ROOT) / "runs" / "example.json"
        self.assertEqual(resolve_cli_path(repo_target), repo_target)
        with tempfile.TemporaryDirectory() as tmp:
            temp_target = Path(tmp) / "nested" / "out.json"
            self.assertEqual(
                resolve_cli_path(temp_target),
                Path(os.path.realpath(str(temp_target))),
            )

    def test_optional_none_returns_none(self) -> None:
        self.assertIsNone(resolve_optional_cli_path(None))

    def test_rejects_traversal_and_sibling_prefix_escape(self) -> None:
        sibling = f"{REPO_ROOT}_escape" + os.sep + "secret.txt"
        with self.assertRaises(ValueError):
            resolve_cli_path(sibling)
        with self.assertRaises(ValueError):
            resolve_cli_path(Path(REPO_ROOT) / ".." / "outside_traversal_probe.txt")
        with self.assertRaises(ValueError):
            resolve_cli_path("bad\x00path.txt")


if __name__ == "__main__":
    unittest.main()
