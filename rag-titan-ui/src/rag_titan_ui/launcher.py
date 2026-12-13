"""Launch the Streamlit UI server from Python."""

import json
import os
from pathlib import Path
import subprocess
import sys


def launch_ui(rag_type="simple", settings=None, port=8501, host="localhost", headless=False):
    """
    Start the rag-titan Streamlit UI in a subprocess.

    Args:
        rag_type: initial RAG type (e.g. "simple", "adaptive", "parent_child").
        settings: optional dict of rag-titan settings overrides.
        port: port for the Streamlit server.
        host: bind address for the Streamlit server.
        headless: run without opening a browser automatically.

    Returns:
        CompletedProcess exit code.
    """
    app_path = Path(__file__).resolve().with_name("app.py")
    env = os.environ.copy()
    env["RAG_TITAN_UI_TYPE"] = rag_type
    if settings:
        env["RAG_TITAN_UI_SETTINGS"] = json.dumps(settings)

    cmd = [
        sys.executable, "-m", "streamlit", "run", str(app_path),
        "--server.port", str(port),
        "--server.address", str(host),
    ]
    if headless:
        cmd.extend(["--server.headless", "true"])

    return subprocess.run(cmd, env=env, check=False).returncode
