# rag-titan-ui

A one-package Streamlit frontend for `rag-titan`.

## Install

```bash
pip install -e ./rag-titan-ui
```

## Quick Start

### 1. From the terminal (zero code)

```bash
rag-titan-ui
```

### 2. From Python (one call)

```python
from rag_titan_ui import launch_ui

launch_ui(rag_type="simple", settings={"chunker": "word", "retriever": "hybrid"})
```

### 3. Inside your own Streamlit script

```python
from rag_titan import RAGTitan
from rag_titan_ui import render_ui

rag = RAGTitan(rag_type="simple")
render_ui(rag)
```

## Features

- **Chat & Q&A**: Ask questions with cited source chunks.
- **Document Indexing**: Upload `.txt`, `.md`, `.pdf`, or `.docx` files or index local paths.
- **Live Settings Switcher**: Change `rag_type`, chunker, retriever, reranker, `top_k`, `top_n`, and LLM/embedding providers.
- **Step Trace & Evaluation Scorecard**: Inspect `rag.run()` step timings and run `RAGEvaluator` stage scorecards on golden JSON sets.
