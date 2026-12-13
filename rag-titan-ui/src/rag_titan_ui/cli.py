"""Command-line entry point for rag-titan-ui."""

import argparse
import sys

from rag_titan_ui.launcher import launch_ui


def build_parser():
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="rag-titan-ui",
        description="Launch the Streamlit frontend for rag-titan.",
    )
    parser.add_argument("--rag-type", default="simple", help="Initial RAG type (default: simple)")
    parser.add_argument("--chunker", default=None, help="Initial chunker name")
    parser.add_argument("--retriever", default=None, help="Initial retriever (dense, bm25, hybrid)")
    parser.add_argument("--reranker", default=None, help="Initial reranker name")
    parser.add_argument("--top-k", type=int, default=None, help="Initial top_k")
    parser.add_argument("--port", type=int, default=8501, help="Streamlit port (default: 8501)")
    parser.add_argument("--host", default="localhost", help="Bind address (default: localhost)")
    parser.add_argument("--headless", action="store_true", help="Do not open a browser tab")
    return parser


def main(argv=None):
    """Parse arguments and launch the Streamlit UI."""
    args = build_parser().parse_args(argv)
    settings = {}
    for key, attr in (
        ("chunker", "chunker"),
        ("retriever", "retriever"),
        ("reranker", "reranker"),
        ("top_k", "top_k"),
    ):
        value = getattr(args, attr)
        if value is not None:
            settings[key] = value

    return launch_ui(
        rag_type=args.rag_type,
        settings=settings or None,
        port=args.port,
        host=args.host,
        headless=args.headless,
    )


if __name__ == "__main__":
    sys.exit(main())
