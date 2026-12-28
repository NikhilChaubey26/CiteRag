&lt;div align=&quot;center&quot;&gt;

# CiteRAG

**Hybrid-Search Retrieval-Augmented Generation (RAG) Assistant with Verifiable Inline Citations**

[Python](https://www.google.com/search?q=https%3A%2F%2Fwww.python.org%2F)
[FastAPI](https://www.google.com/search?q=https%3A%2F%2Ffastapi.tiangolo.com%2F)
[PostgreSQL](https://www.google.com/search?q=https%3A%2F%2Fsupabase.com%2F)
[React](https://www.google.com/search?q=https%3A%2F%2Freact.dev%2F)
[Gemini API](https://www.google.com/search?q=https%3A%2F%2Fai.google.dev%2F)
[Deployed on Render](https://www.google.com/search?q=https%3A%2F%2Frender.com%2F)

*Ask questions over your PDFs and get grounded answers backed by exact source passages and top-5 Reciprocal Rank Fusion (RRF) scores.*

[Features](#-features) • [Architecture](#-architecture) • [How Hybrid Search Works](#-how-hybrid-search-works) • [Quick Start](#-quick-start) • [Evaluation Harness](#-evaluation-harness)

&lt;/div&gt;

## Overview

Standard vector-only RAG pipelines often miss exact terms like acronyms, error codes, or specific identifiers, while keyword-only search struggles with paraphrased questions.

**CiteRAG** combines **semantic vector search** (`pgvector`) and **full-text keyword search** (`tsvector`) inside Supabase PostgreSQL, merges the ranked lists using **Reciprocal Rank Fusion (RRF, $k=60$)**, and passes the top passages to the **Gemini API**. Every response is returned through a React interface with **inline source citations** and the **top-5 RRF retrieval scores**, alongside an automated evaluation harness to track retrieval quality, groundedness, and latency.

## Features

- **PDF Ingestion Pipeline:** Extracts and chunks PDF documents with PyMuPDF, storing text chunks, metadata, and embeddings in PostgreSQL.
- **Hybrid Retrieval:** Runs dense semantic search (`pgvector`) and sparse full-text search (`tsvector`) in parallel over the same database.
- **Reciprocal Rank Fusion (RRF):** Combines vector and keyword rankings (`k = 60`) for more resilient top-$k$ passage selection.
- **Verifiable Citations UI:** React frontend surfaces inline source citations and displays the top-5 RRF scores for each query.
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

    LLM["Gemini API"]

    UI -->|"Upload PDF"| ING
    ING -->|"Embeddings & Metadata"| VEC
    ING -->|"Text Chunks"| FTS

    UI -->|"User Query"| RET
    RET --> VEC
    RET --> FTS
    VEC -->|"Vector Ranks"| RET
    FTS -->|"Keyword Ranks"| RET
    RET -->|"Top-5 Fused Chunks"| GEN
    GEN -->|"Context + Prompt"| LLM
    LLM -->|"Grounded Answer"| UI
    EVAL -.->|"Recall@5, Groundedness, Latency"| RET
```

## How Hybrid Search Works

1. **Query Execution:** When a question arrives, CiteRAG queries both `pgvector` (semantic similarity) and `tsvector` (PostgreSQL full-text search).
2. **Rank Fusion:** The two ranked candidate lists are merged using **Reciprocal Rank Fusion** with smoothing constant $k = 60$:

$$\text{RRF}(d) = \sum_{r \in \{\text{vector},\, \text{fts}\}} \frac{1}{k + \text{rank}_r(d)}$$

3. **Grounded Generation:** The top-5 fused passages and their source metadata are passed to the Gemini API to generate an answer with inline citations.

```mermaid
sequenceDiagram
    actor User
    participant React as React UI
    participant API as FastAPI
    participant DB as Supabase (pgvector + tsvector)
    participant Gemini as Gemini API

    User->>React: Submit question
    React->>API: POST /query
    par Semantic Search
        API->>DB: Vector similarity (pgvector)
    and Keyword Search
        API->>DB: Full-text search (tsvector)
    end
    DB-->>API: Ranked passage lists
    API->>API: Fuse rankings via RRF (k=60)
    API->>Gemini: Prompt with top-5 chunks
    Gemini-->>API: Grounded answer with citations
    API-->>React: Answer + inline sources + top-5 RRF scores
    React-->>User: Render cited response
```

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
