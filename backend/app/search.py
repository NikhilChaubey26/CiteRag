import os 
from dotenv import load_dotenv
from google import genai
from google.genai import types

from app.db import get_connection

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-001")
EMBED_DIM = int(os.getenv("EMBED_DIM", "768"))

client = genai.Client(api_key= GEMINI_API_KEY)

def embed_query(query:str) -> str:
    # embed a user query anf format it as a pgvector literal string
    response = client.models.embed_content(
        model = EMBED_MODEL,
        contents = query,
        config = types.EmbedContentConfig(
            task_type = "RETRIEVAL_QUERY",
            output_dimensionality= EMBED_DIM,
        ),
    )
    vec = response.embeddings[0].values
    return "[" + ",".join(f"{v:.6f}" for v in vec) + "]"


def vector_search(query_vec: str, limit: int = 10)->list[dict]:
    # semantic seearch using pgvector consine distance(<=>).
    with get_connection()as conn:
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
    """Full-text keyword search using PostgreSQL tsvector + GIN index."""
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
    """
    Combine vector search and keyword search using Reciprocal Rank Fusion (RRF).
    Returns the top_k most relevant unique chunks with citation metadata and scores.
    """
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

    ranked_ids = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)[:top_k]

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
                f"RRF={h['rrf_score']} (vec_rank={h['vector_rank']}, kw_rank={h['keyword_rank']})"
            )
            print(f"   {h['chunk_text'][:180]}...\n")