"""One-package Streamlit frontend for rag-titan."""

from rag_titan_ui.launcher import launch_ui
from rag_titan_ui.ui import render_ui

__version__ = "0.1.0"
__all__ = ["__version__", "launch_ui", "render_ui"]
