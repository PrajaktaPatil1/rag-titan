"""Streamlit UI components for rag-titan."""

import json
import os
from pathlib import Path
import tempfile

import streamlit as st

from rag_titan import RAGTitan
from rag_titan.evaluation.collect import collect_dataset
from rag_titan.evaluation.rag_evaluator import RAGEvaluator
from rag_titan.factory import (
    CHUNKERS,
    EMBED_PROVIDERS,
    LLM_PROVIDERS,
    RAG_TYPES,
    RERANKERS,
    RETRIEVERS,
)


def _initial_config():
    """Read initial rag_type and settings from environment variables."""
    rag_type = os.getenv("RAG_TITAN_UI_TYPE", "simple")
    raw = os.getenv("RAG_TITAN_UI_SETTINGS")
    settings = json.loads(raw) if raw else {}
    return rag_type, settings


def _init_state(rag):
    """Initialize Streamlit session state once per browser session."""
    if "rag" not in st.session_state:
        if rag is not None:
            st.session_state.rag = rag
        else:
            rag_type, settings = _initial_config()
            st.session_state.rag = RAGTitan(rag_type=rag_type, settings=settings or None)

    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("last_run", None)
    st.session_state.setdefault("eval_report", None)
    st.session_state.setdefault("indexed_files", [])
    st.session_state.setdefault("upload_dir", tempfile.mkdtemp(prefix="rag_titan_ui_"))


def _save_uploaded_files(uploaded_files, upload_dir):
    """Persist uploaded files to a session directory and return their paths."""
    paths = []
    target_dir = Path(upload_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    for uploaded in uploaded_files:
        dest = target_dir / Path(uploaded.name).name
        dest.write_bytes(uploaded.getvalue())
        paths.append(str(dest))
    return paths


def _render_sidebar():
    """Render RAG settings switcher and document indexing controls."""
    rag = st.session_state.rag
    settings = rag.settings

    with st.sidebar:
        st.header("RAG Configuration")

        rag_type = st.selectbox(
            "RAG Type",
            RAG_TYPES,
            index=RAG_TYPES.index(rag.rag_type) if rag.rag_type in RAG_TYPES else 0,
        )
        chunker = st.selectbox(
            "Chunker",
            CHUNKERS,
            index=CHUNKERS.index(settings["chunker"]) if settings["chunker"] in CHUNKERS else 0,
        )
        col1, col2 = st.columns(2)
        chunk_size = col1.number_input("Chunk Size", min_value=10, max_value=4000,
                                       value=int(settings.get("chunk_size", 150)))
        chunk_overlap = col2.number_input("Overlap", min_value=0, max_value=1000,
                                          value=int(settings.get("chunk_overlap", 30)))

        retriever = st.selectbox(
            "Retriever",
            RETRIEVERS,
            index=RETRIEVERS.index(settings["retriever"]) if settings["retriever"] in RETRIEVERS else 0,
        )
        reranker = st.selectbox(
            "Reranker",
            RERANKERS,
            index=RERANKERS.index(settings["reranker"]) if settings["reranker"] in RERANKERS else 0,
        )
        col3, col4 = st.columns(2)
        top_k = col3.number_input("Top K", min_value=1, max_value=50,
                                  value=int(settings.get("top_k") or 5))
        top_n = col4.number_input("Top N", min_value=1, max_value=20,
                                  value=int(settings.get("top_n") or 2))

        with st.expander("Model & Provider Settings"):
            llm_provider = st.selectbox(
                "LLM Provider",
                LLM_PROVIDERS,
                index=LLM_PROVIDERS.index(settings["llm_provider"])
                if settings["llm_provider"] in LLM_PROVIDERS else 0,
            )
            llm_model = st.text_input("LLM Model", value=settings.get("llm_model") or "")
            embed_provider = st.selectbox(
                "Embed Provider",
                EMBED_PROVIDERS,
                index=EMBED_PROVIDERS.index(settings["embed_provider"])
                if settings["embed_provider"] in EMBED_PROVIDERS else 0,
            )
            embed_model = st.text_input("Embed Model", value=settings.get("embed_model") or "")

        if st.button("Apply Settings", width="stretch"):
            new_settings = {
                "chunker": chunker,
                "chunk_size": int(chunk_size),
                "chunk_overlap": int(chunk_overlap),
                "retriever": retriever,
                "reranker": reranker,
                "top_k": int(top_k),
                "top_n": int(top_n),
                "llm_provider": llm_provider,
                "embed_provider": embed_provider,
            }
            if llm_model.strip():
                new_settings["llm_model"] = llm_model.strip()
            if embed_model.strip():
                new_settings["embed_model"] = embed_model.strip()

            st.session_state.rag = RAGTitan(rag_type=rag_type, settings=new_settings)
            if st.session_state.indexed_files:
                st.session_state.rag.index(st.session_state.indexed_files, reset=True)
            st.success("RAG configuration updated.")
            st.rerun()

        st.divider()
        st.header("Documents")
        st.metric("Indexed Chunks", st.session_state.rag.count())

        uploaded = st.file_uploader(
            "Upload files (.txt, .md, .pdf, .docx)",
            type=["txt", "md", "pdf", "docx"],
            accept_multiple_files=True,
        )
        local_paths_raw = st.text_input(
            "Or local file paths (comma-separated)",
            placeholder="docs/policy.pdf, docs/faq.md",
        )
        reset_index = st.checkbox("Reset index before indexing", value=True)

        if st.button("Index Documents", type="primary", width="stretch"):
            paths = _save_uploaded_files(uploaded or [], st.session_state.upload_dir)
            if local_paths_raw.strip():
                paths.extend(p.strip() for p in local_paths_raw.split(",") if p.strip())

            if not paths:
                st.warning("Upload at least one file or enter a local path.")
            else:
                try:
                    count = st.session_state.rag.index(paths, reset=reset_index)
                    if reset_index:
                        st.session_state.indexed_files = list(dict.fromkeys(paths))
                    else:
                        st.session_state.indexed_files = list(
                            dict.fromkeys(st.session_state.indexed_files + paths)
                        )
                    st.success(f"Indexed {count} chunks from {len(paths)} file(s).")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Indexing failed: {exc}")


def _render_sources(sources):
    """Render cited source chunks inside an expander."""
    if not sources:
        return
    with st.expander(f"Cited Sources ({len(sources)})"):
        for idx, chunk in enumerate(sources, start=1):
            source_name = chunk.get("source", "unknown")
            chunk_id = chunk.get("id", f"chunk_{idx}")
            score = chunk.get("score")
            header = f"**{idx}. `{chunk_id}`** — `{source_name}`"
            if score is not None:
                header += f" (score: `{score:.4f}`)"
            st.markdown(header)
            st.caption(chunk.get("text", ""))


def _render_chat_tab():
    """Render Chat & Q&A interface with cited sources."""
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("sources"):
                _render_sources(msg["sources"])

    prompt = st.chat_input("Ask a question about your indexed documents...")
    if not prompt:
        return

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                result = st.session_state.rag.run(prompt)
                answer = result.get("answer", "")
                sources = result.get("sources", [])
                st.session_state.last_run = result
                st.markdown(answer)
                _render_sources(sources)
                st.session_state.messages.append(
                    {"role": "assistant", "content": answer, "sources": sources}
                )
            except Exception as exc:
                st.error(f"Query failed: {exc}")


def _render_trace_tab():
    """Render step-by-step execution trace for the latest query."""
    last_run = st.session_state.last_run
    if not last_run:
        st.info("Ask a question in the Chat tab to inspect its execution trace.")
        return

    st.subheader("Pipeline Log")
    st.code(last_run.get("log", ""), language="text")

    steps = last_run.get("steps", [])
    if steps:
        st.subheader(f"Steps ({len(steps)})")
        for idx, step in enumerate(steps, start=1):
            name = step.get("step", "unknown")
            ms = step.get("ms")
            label = f"Step {idx}: {name}" + (f" ({ms:.1f} ms)" if ms is not None else "")
            with st.expander(label, expanded=(idx == 1)):
                st.json(step)


def _render_eval_tab():
    """Render golden-set stage evaluation and scorecard viewer."""
    st.subheader("Stage Evaluation & Scorecard")
    st.caption(
        "Runs collect_dataset() + RAGEvaluator() against your indexed files and golden questions."
    )

    golden_file = st.file_uploader("Upload golden questions JSON", type=["json"])
    golden_text = st.text_area(
        "Or paste golden questions JSON",
        height=140,
        placeholder='[{"id": "q1", "question": "What is the leave policy?", "expected_answer": "..."}]',
    )

    col1, col2, col3 = st.columns(3)
    eval_k = col1.number_input("k", min_value=1, max_value=20, value=5)
    max_ctx_tokens = col2.number_input("max_context_tokens (0 = unset)", min_value=0, value=0)
    include_embeddings = col3.checkbox("Include embedding stage", value=True)

    if st.button("Run Evaluation", type="primary"):
        files = st.session_state.indexed_files
        if not files:
            st.warning("Index at least one document first.")
            return

        try:
            if golden_file is not None:
                questions = json.loads(golden_file.getvalue().decode("utf-8"))
            elif golden_text.strip():
                questions = json.loads(golden_text)
            else:
                st.warning("Upload or paste golden questions JSON.")
                return

            with st.spinner("Running stage evaluation..."):
                dataset = collect_dataset(
                    st.session_state.rag,
                    files,
                    questions,
                    include_embeddings=include_embeddings,
                )
                kwargs = {}
                if max_ctx_tokens > 0:
                    kwargs["max_context_tokens"] = int(max_ctx_tokens)
                report = RAGEvaluator(k=int(eval_k)).evaluate(**dataset, **kwargs)
                st.session_state.eval_report = report
        except Exception as exc:
            st.error(f"Evaluation failed: {exc}")
            return

    report = st.session_state.eval_report
    if not report:
        return

    scorecard = report.get("scorecard", {})
    overall = scorecard.get("overall", {})
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Overall Score", overall.get("score"))
    m2.metric("Rating", overall.get("rating"))
    m3.metric("Status", overall.get("status"))
    m4.metric("First Failing Stage", report.get("root_causes", {}).get("first_failing_stage") or "None")

    stages = scorecard.get("stages", {})
    if stages:
        st.subheader("Stage Breakdown")
        rows = [
            {
                "stage": name,
                "score": info.get("score"),
                "rating": info.get("rating"),
                "coverage": info.get("evaluation_coverage"),
                "scored": f"{info.get('metrics_scored')}/{info.get('metrics_expected')}",
                "missing": ", ".join(info.get("missing_metrics", [])),
            }
            for name, info in stages.items()
        ]
        st.dataframe(rows, width="stretch")

    failures = report.get("root_causes", {}).get("failures", [])
    if failures:
        st.subheader("Root Cause Hints")
        st.dataframe(failures, width="stretch")

    st.download_button(
        "Download Full Evaluation JSON",
        data=json.dumps(report, indent=2),
        file_name="rag_titan_eval_report.json",
        mime="application/json",
    )


def render_ui(rag=None, title="RAG Titan UI"):
    """
    Render the complete Streamlit UI for a RAGTitan instance.

    Args:
        rag: optional pre-configured RAGTitan instance. If omitted, one is
            created from environment variables or defaults.
        title: page title shown at the top of the app.
    """
    try:
        st.set_page_config(page_title=title, layout="wide")
    except Exception:
        pass

    _init_state(rag)
    st.title(title)
    _render_sidebar()

    chat_tab, trace_tab, eval_tab = st.tabs(["Chat & Sources", "Step Trace", "Evaluation Scorecard"])
    with chat_tab:
        _render_chat_tab()
    with trace_tab:
        _render_trace_tab()
    with eval_tab:
        _render_eval_tab()
