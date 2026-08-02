from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXCLUDED_PARTS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    "data",
    "paper_audit_bundle",
    "paper_batch_analysis",
    "paper_revision_experiments",
}


def source_files() -> list[Path]:
    return sorted(
        path
        for path in ROOT.rglob("*.py")
        if not any(part in EXCLUDED_PARTS for part in path.relative_to(ROOT).parts)
    )


class RepositorySmokeTests(unittest.TestCase):
    def test_python_sources_compile(self) -> None:
        for path in source_files():
            with self.subTest(path=path.relative_to(ROOT)):
                compile(path.read_text(encoding="utf-8"), str(path), "exec")

    def test_no_hard_coded_local_paths(self) -> None:
        local_path = re.compile(r"/(?:Users|home)/[^/]+/")
        offenders = [
            str(path.relative_to(ROOT))
            for path in source_files()
            if local_path.search(path.read_text(encoding="utf-8"))
        ]
        self.assertEqual([], offenders)

    def test_no_openai_style_secret_in_source(self) -> None:
        secret = re.compile(r"sk-[A-Za-z0-9_-]{20,}")
        offenders = [
            str(path.relative_to(ROOT))
            for path in source_files()
            if secret.search(path.read_text(encoding="utf-8"))
        ]
        self.assertEqual([], offenders)

    def test_evaluation_configs_are_valid_json(self) -> None:
        for path in sorted((ROOT / "evaluation").glob("*_config.json")):
            with self.subTest(path=path.name):
                value = json.loads(path.read_text(encoding="utf-8"))
                self.assertIsInstance(value, dict)

    def test_primary_pipeline_help(self) -> None:
        environment = os.environ.copy()
        environment.pop("OPENAI_API_KEY", None)
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        result = subprocess.run(
            [sys.executable, str(ROOT / "run_caregraph_pipeline.py"), "--help"],
            cwd=ROOT,
            env=environment,
            text=True,
            capture_output=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(0, result.returncode, result.stderr)

    def test_dataset_audit_help(self) -> None:
        result = subprocess.run(
            [sys.executable, str(ROOT / "audit.py"), "--help"],
            cwd=ROOT,
            text=True,
            capture_output=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(0, result.returncode, result.stderr)

    def test_monolithic_batch_help_does_not_require_api_key(self) -> None:
        environment = os.environ.copy()
        environment.pop("OPENAI_API_KEY", None)
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        result = subprocess.run(
            [sys.executable, str(ROOT / "agents" / "run_monolithic_56.py"), "--help"],
            cwd=ROOT,
            env=environment,
            text=True,
            capture_output=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(0, result.returncode, result.stderr)


if __name__ == "__main__":
    unittest.main()
