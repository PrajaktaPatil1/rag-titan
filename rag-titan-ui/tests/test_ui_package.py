"""Tests for rag-titan-ui CLI, launcher, and UI state helpers."""

import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from rag_titan_ui import cli, launcher, ui


class TestRagTitanUI(unittest.TestCase):
    def test_cli_parses_options_and_calls_launch(self):
        called = {}

        def fake_launch_ui(**kwargs):
            called.update(kwargs)
            return 0

        with patch.object(cli, "launch_ui", fake_launch_ui):
            exit_code = cli.main([
                "--rag-type", "adaptive",
                "--chunker", "recursive",
                "--retriever", "hybrid",
                "--top-k", "8",
                "--port", "8600",
                "--headless",
            ])

        self.assertEqual(exit_code, 0)
        self.assertEqual(
            called,
            {
                "rag_type": "adaptive",
                "settings": {"chunker": "recursive", "retriever": "hybrid", "top_k": 8},
                "port": 8600,
                "host": "localhost",
                "headless": True,
            },
        )

    def test_launch_ui_builds_streamlit_command(self):
        captured = {}

        def fake_run(cmd, env=None, check=False):
            captured["cmd"] = cmd
            captured["env"] = env
            return SimpleNamespace(returncode=0)

        with patch.object(launcher.subprocess, "run", fake_run):
            code = launcher.launch_ui(
                rag_type="hyde",
                settings={"chunker": "word", "top_k": 4},
                port=8502,
                host="0.0.0.0",
                headless=True,
            )

        self.assertEqual(code, 0)
        self.assertIn("streamlit", captured["cmd"])
        self.assertEqual(captured["cmd"][captured["cmd"].index("--server.port") + 1], "8502")
        self.assertEqual(captured["cmd"][captured["cmd"].index("--server.address") + 1], "0.0.0.0")
        self.assertIn("--server.headless", captured["cmd"])
        self.assertEqual(captured["env"]["RAG_TITAN_UI_TYPE"], "hyde")
        self.assertEqual(
            json.loads(captured["env"]["RAG_TITAN_UI_SETTINGS"]),
            {"chunker": "word", "top_k": 4},
        )

    def test_save_uploaded_files(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            fake_file = SimpleNamespace(name="nested/policy.txt", getvalue=lambda: b"Leave is 25 days.")
            saved = ui._save_uploaded_files([fake_file], tmp_dir)

            self.assertEqual(len(saved), 1)
            saved_path = Path(saved[0])
            self.assertEqual(saved_path.name, "policy.txt")
            self.assertEqual(saved_path.read_text(encoding="utf-8"), "Leave is 25 days.")

    def test_initial_config_reads_env(self):
        with patch.dict(
            os.environ,
            {
                "RAG_TITAN_UI_TYPE": "parent_child",
                "RAG_TITAN_UI_SETTINGS": '{"retriever": "bm25"}',
            },
        ):
            rag_type, settings = ui._initial_config()

        self.assertEqual(rag_type, "parent_child")
        self.assertEqual(settings, {"retriever": "bm25"})


if __name__ == "__main__":
    unittest.main()
