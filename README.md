# CiteRAG

**Hybrid-Search Retrieval-Augmented Generation (RAG) Assistant with Verifiable Inline Citations**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/Supabase_PostgreSQL-3ECF8E?logo=supabase&logoColor=white)
![React](https://img.shields.io/badge/React-61DAFB?logo=react&logoColor=black)
![Groq](https://img.shields.io/badge/Groq-F55036?logoColor=white)
![Jina AI](https://img.shields.io/badge/Jina_AI-009191?logoColor=white)
![Deployed on Render](https://img.shields.io/badge/Render-46E3B7?logo=render&logoColor=black)

**Live Demo:** [https://cite-rag-chi.vercel.app/](https://cite-rag-chi.vercel.app/)

*Ask questions over your PDFs and get grounded answers backed by exact source passages and top-5 Reciprocal Rank Fusion (RRF) scores.*

[Features](#features) • [Architecture](#architecture) • [How Hybrid Search Works](#how-hybrid-search-works) • [Quick Start](#quick-start) • [Evaluation Harness](#evaluation-harness)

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
```

## How Hybrid Search Works

1. **Query Execution:** When a question arrives, CiteRAG embeds the query using Jina AI (`jina-embeddings-v5-text-small`, 768 dimensions) and queries both `pgvector` (semantic similarity) and `tsvector` (PostgreSQL full-text search).
2. **Rank Fusion:** The two ranked candidate lists are merged using **Reciprocal Rank Fusion** with smoothing constant $k = 60$:

$$\text{RRF}(d) = \sum_{r \in \{\text{vector},\, \text{fts}\}} \frac{1}{k + \text{rank}_r(d)}$$

3. **Grounded Generation:** The top-5 fused passages and their source metadata are passed to Groq (`openai/gpt-oss-20b` via the OpenAI-compatible SDK) to generate an answer with inline citations.

```mermaid
sequenceDiagram
    actor User
    participant React as React UI
    participant API as FastAPI
    participant Jina as Jina AI API
    participant DB as Supabase (pgvector + tsvector)
    participant Groq as Groq API

    User->>React: Submit question
    React->>API: POST /ask
    API->>Jina: Embed query (768-dim)
    Jina-->>API: Query vector
    par Semantic Search
        API->>DB: Vector similarity (pgvector)
    and Keyword Search
        API->>DB: Full-text search (tsvector)
    end
    DB-->>API: Ranked passage lists
    API->>API: Fuse rankings via RRF (k=60)
    API->>Groq: Prompt with top-5 chunks
    Groq-->>API: Grounded answer with citations
    API-->>React: Answer + inline sources + top-5 RRF scores
    React-->>User: Render cited response
```

## Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Frontend** | React |
| **Backend** | Python, FastAPI, PyMuPDF |
| **Database & Search** | Supabase PostgreSQL (`pgvector`, `tsvector`) |
| **LLM** | Groq (`openai/gpt-oss-20b` via OpenAI SDK) |
| **Embeddings** | Jina AI (`jina-embeddings-v5-text-small`, 768-dim) |
| **Retrieval** | Reciprocal Rank Fusion (`k=60`) |
| **Evaluation** | Custom Python harness (`eval.run_eval`) |
| **Deployment** | Render, Git & GitHub |

## Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/NikhilChaubey26/CiteRag.git
cd CiteRag
```

### 2. Configure environment variables

Create a `.env` file in the `backend/` directory:

```env
GROQ_API_KEY=your_groq_api_key
JINA_API_KEY=your_jina_api_key
EMBED_MODEL=jina-embeddings-v5-text-small
EMBED_DIM=768
LLM_MODEL=openai/gpt-oss-20b
DATABASE_URL=your_supabase_postgres_connection_string
```

### 3. Run the backend

```bash
cd backend
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Ingest PDFs from backend/sample_docs/ into Supabase
python -m app.ingest

# Start the FastAPI server
uvicorn app.main:app --reload
```

### 4. Run the frontend

```bash
cd frontend
npm install
npm run dev
```

## Evaluation Harness

CiteRAG ships with an automated evaluation script to measure retrieval and response quality consistently across changes:

```bash
cd backend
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

- [GitHub](https://github.com/NikhilChaubey26)
- [LinkedIn](https://linkedin.com/in/nikhilchaubey26)
