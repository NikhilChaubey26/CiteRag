# CiteRAG

**Hybrid-Search Retrieval-Augmented Generation (RAG) Assistant with Verifiable Inline Citations**

[Python](https://www.python.org/)
[FastAPI](https://fastapi.tiangolo.com/)
[PostgreSQL](https://supabase.com/)
[React](https://react.dev/)
[Groq](https://groq.com/)
[Jina AI](https://jina.ai/)
[Deployed on Render](https://render.com/)

*Ask questions over your PDFs and get grounded answers backed by exact source passages and top-5 Reciprocal Rank Fusion (RRF) scores.*

[Features](#-features) • [Architecture](#-architecture) • [How Hybrid Search Works](#-how-hybrid-search-works) • [Quick Start](#-quick-start) • [Evaluation Harness](#-evaluation-harness)

## Overview

Standard vector-only RAG pipelines often miss exact terms like acronyms, error codes, or specific identifiers, while keyword-only search struggles with paraphrased questions.

**CiteRAG** combines **semantic vector search** (`pgvector` with 768-dim **Jina AI** embeddings) and **full-text keyword search** (`tsvector`) inside Supabase PostgreSQL, merges the ranked lists using **Reciprocal Rank Fusion (RRF, $k=60$)**, and passes the top passages to **Groq** (`openai/gpt-oss-20b`). Every response is returned through a React interface with **inline source citations** and the **top-5 RRF retrieval scores**, alongside an automated evaluation harness to track retrieval quality, groundedness, and latency.

## Features

- **PDF Ingestion Pipeline:** Extracts and chunks PDF documents with PyMuPDF, generating 768-dimension embeddings via Jina AI (`jina-embeddings-v5-text-small`) and storing text chunks, metadata, and vectors in Supabase PostgreSQL.
- **Hybrid Retrieval:** Runs dense semantic search (`pgvector`) and sparse full-text search (`tsvector`) in parallel over the same database.
- **Reciprocal Rank Fusion (RRF):** Combines vector and keyword rankings (`k = 60`) for more resilient top-$k$ passage selection.
- **Verifiable Citations UI:** React frontend surfaces inline source citations (`[filename, Page X]`) and displays the top-5 RRF scores for each query.
- **Automated Evaluation Harness:** Run `eval.run_eval` to measure **Recall@5**, **groundedness**, and **end-to-end latency** as you iterate on chunking or retrieval.

## Architecture

```mermaid
flowchart LR
    subgraph Client["Frontend"]
        UI["React UI<br/>(Inline Citations & Top-5 RRF Scores)"]
    end

    subgraph Backend["FastAPI Backend"]
        ING["PDF Ingestion<br/>(PyMuPDF & Chunking)"]
        RET["Hybrid Retriever<br/>(RRF k=60 Fusion)"]
        GEN["Answer Generator<br/>(Prompt + Citations)"]
        EVAL["Eval Harness<br/>(eval.run_eval)"]
    end

    subgraph DB["Supabase PostgreSQL"]
        VEC["pgvector<br/>(Semantic Search)"]
        FTS["tsvector<br/>(Full-Text Search)"]
    end

    JINA["Jina AI API<br/>(768-dim Embeddings)"]
    GROQ["Groq API<br/>(openai/gpt-oss-20b)"]

    UI -->|"Upload PDF"| ING
    ING -->|"Generate Embeddings"| JINA
    JINA -->|"768-dim Vectors"| VEC
    ING -->|"Text Chunks & Metadata"| FTS

    UI -->|"User Query"| RET
    RET -->|"Query Embedding"| JINA
    RET --> VEC
    RET --> FTS
    VEC -->|"Vector Ranks"| RET
    FTS -->|"Keyword Ranks"| RET
    RET -->|"Top-5 Fused Chunks"| GEN
    GEN -->|"Context + Prompt"| GROQ
    GROQ -->|"Grounded Answer"| UI
    EVAL -.->|"Recall@5, Groundedness, Latency"| RET

## Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Frontend** | React |
| **Backend** | Python, FastAPI, PyMuPDF |
| **Database & Search** | Supabase PostgreSQL (`pgvector`, `tsvector`) |
| **LLM & Retrieval** | Google Gemini API, Reciprocal Rank Fusion (`k=60`) |
| **Evaluation** | Custom Python harness (`eval.run_eval`) |
| **Deployment** | Render, Git & GitHub |

## Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/NikhilChaubey26/<your-citerag-repo>.git
cd <your-citerag-repo>
```

### 2. Configure environment variables

Create a `.env` file in the backend directory with your Supabase and Gemini credentials:

```env
GEMINI_API_KEY=your_gemini_api_key
DATABASE_URL=your_supabase_postgres_connection_string
SUPABASE_URL=your_supabase_project_url
SUPABASE_KEY=your_supabase_key
```

### 3. Run the backend

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --reload
```

### 4. Run the frontend

```bash
cd frontend
npm install
npm run dev
```

*(Update the folder names, entry-point module, or environment variable keys above if your repository uses slightly different names.)*

## Evaluation Harness

CiteRAG ships with an automated evaluation script to measure retrieval and response quality consistently across changes:

```bash
python -m eval.run_eval
```

| Metric | What It Measures |
| :--- | :--- |
| **Recall@5** | Whether the relevant source passage appears in the top-5 retrieved chunks |
| **Groundedness** | How faithfully the generated answer sticks to the retrieved context |
| **Latency** | End-to-end query response time (in milliseconds) |

## Author

**Nikhil Chaubey**
Final-year B.Tech Computer Science & Engineering, Lovely Professional University (2027)

[](https://github.com/NikhilChaubey26)
[](https://linkedin.com/in/nikhilchaubey26)
