import os
import requests
from dotenv import load_dotenv

from app.db import get_connection

load_dotenv()

JINA_API_KEY = os.getenv("JINA_API_KEY")
EMBED_MODEL = os.getenv("EMBED_MODEL", "jina-embeddings-v5-text-small")
EMBED_DIM = int(os.getenv("EMBED_DIM", "768"))

JINA_URL = "https://api.jina.ai/v1/embeddings"


def embed_query(query: str) -> str:
    """Generate query embedding using Jina and format it for pgvector."""
    if not JINA_API_KEY:
        raise ValueError("JINA_API_KEY is not set in your environment / .env file.")

    headers = {
        "Authorization": f"Bearer {JINA_API_KEY}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": EMBED_MODEL,
        "task": "retrieval.query",
        "dimensions": EMBED_DIM,
        "input": [query],
    }

    response = requests.post(
        JINA_URL,
        headers=headers,
        json=payload,
        timeout=60,
    )
    response.raise_for_status()

    vec = response.json()["data"][0]["embedding"]

    if len(vec) != EMBED_DIM:
        raise ValueError(f"Expected {EMBED_DIM} dimensions, got {len(vec)}")

    return "[" + ",".join(f"{v:.6f}" for v in vec) + "]"


def vector_search(query_vec: str, limit: int = 10) -> list[dict]:
    """Semantic search using pgvector cosine distance."""
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    id,
                    filename,
                    page_number,
                    chunk_text,
                    1 - (embedding <=> %s::vector) AS similarity
                FROM documents
                ORDER BY embedding <=> %s::vector
                LIMIT %s;
                """,
                (query_vec, query_vec, limit),
            )
            return list(cur.fetchall())


def keyword_search(query: str, limit: int = 10) -> list[dict]:
    """Full-text keyword search using PostgreSQL."""
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    id,
                    filename,
                    page_number,
                    chunk_text,
                    ts_rank_cd(fts, websearch_to_tsquery('english', %s)) AS rank_score
                FROM documents
                WHERE fts @@ websearch_to_tsquery('english', %s)
                ORDER BY rank_score DESC
                LIMIT %s;
                """,
                (query, query, limit),
            )
            return list(cur.fetchall())


def hybrid_search(
    query: str,
    top_k: int = 5,
    candidate_limit: int = 10,
    rrf_k: int = 60,
) -> list[dict]:
    """Combine vector search and keyword search using RRF."""
    query_vec = embed_query(query)

    vec_results = vector_search(query_vec, limit=candidate_limit)
    kw_results = keyword_search(query, limit=candidate_limit)

    scores: dict[int, float] = {}
    docs: dict[int, dict] = {}

    for rank, row in enumerate(vec_results, start=1):
        doc_id = row["id"]
        scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)
        docs[doc_id] = {
            "id": doc_id,
            "filename": row["filename"],
            "page_number": row["page_number"],
            "chunk_text": row["chunk_text"],
            "vector_rank": rank,
            "keyword_rank": None,
        }

    for rank, row in enumerate(kw_results, start=1):
        doc_id = row["id"]
        scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)
        if doc_id not in docs:
            docs[doc_id] = {
                "id": doc_id,
                "filename": row["filename"],
                "page_number": row["page_number"],
                "chunk_text": row["chunk_text"],
                "vector_rank": None,
                "keyword_rank": rank,
            }
        else:
            docs[doc_id]["keyword_rank"] = rank

    ranked_ids = sorted(
        scores.keys(),
        key=lambda x: scores[x],
        reverse=True,
    )[:top_k]

    results = []
    for doc_id in ranked_ids:
        entry = docs[doc_id]
        entry["rrf_score"] = round(scores[doc_id], 5)
        results.append(entry)

    return results


if __name__ == "__main__":
    test_query = input("Enter a test question about your PDF: ").strip()
    if not test_query:
        print("Empty query, exiting.")
    else:
        hits = hybrid_search(test_query, top_k=5)
        print(f"\nTop {len(hits)} hybrid results for: '{test_query}'\n")
        for i, h in enumerate(hits, start=1):
            print(
                f"{i}. [{h['filename']}, Page {h['page_number']}] "
                f"RRF={h['rrf_score']} "
                f"(vec_rank={h['vector_rank']}, "
                f"kw_rank={h['keyword_rank']})"
            )
            print(f"   {h['chunk_text'][:180]}...\n")