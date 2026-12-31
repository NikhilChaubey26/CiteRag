import os
import time
from dotenv import load_dotenv
from openai import OpenAI

from app.search import hybrid_search

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-20b")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY is not set in your environment / .env file.")

client = OpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key=GROQ_API_KEY,
)

SYSTEM_PROMPT = """You are a strict, accurate document Q&A assistant.
Follow these rules strictly:
1. Answer the user's question ONLY using the provided context chunks below.
2. Do NOT use outside knowledge or make assumptions beyond the context.
3. After every factual claim, include an inline citation in the exact format: [filename, Page X].
4. If the provided context does not contain enough information to answer the question, reply strictly with:
"I could not find this information in the provided documents."
5. Keep your answer clear, concise, and directly grounded in the context."""


def build_context(chunks: list[dict]) -> str:
    """Format retrieved chunks with source metadata for the LLM prompt."""
    formatted = []
    for i, chunk in enumerate(chunks, start=1):
        formatted.append(
            f"[Source {i}] File: {chunk['filename']} | Page: {chunk['page_number']}\n"
            f"{chunk['chunk_text']}"
        )
    return "\n\n---\n\n".join(formatted)


def answer_question(query: str, top_k: int = 5) -> dict:
    """Run hybrid search, generate a cited answer, and measure latency."""
    start_time = time.perf_counter()

    chunks = hybrid_search(query, top_k=top_k)

    if not chunks:
        latency_ms = round((time.perf_counter() - start_time) * 1000, 1)
        return {
            "answer": "I could not find this information in the provided documents.",
            "sources": [],
            "latency_ms": latency_ms,
        }

    context_text = build_context(chunks)
    user_prompt = f"Context:\n{context_text}\n\nQuestion: {query}\n\nAnswer:"

    response = client.chat.completions.create(
        model=LLM_MODEL,
        temperature=0.1,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    )

    answer_text = (response.choices[0].message.content or "").strip()
    latency_ms = round((time.perf_counter() - start_time) * 1000, 1)

    sources = [
        {
            "filename": c["filename"],
            "page_number": c["page_number"],
            "snippet": c["chunk_text"][:220] + ("..." if len(c["chunk_text"]) > 220 else ""),
            "rrf_score": c["rrf_score"],
            "vector_rank": c["vector_rank"],
            "keyword_rank": c["keyword_rank"],
        }
        for c in chunks
    ]

    return {
        "answer": answer_text,
        "sources": sources,
        "latency_ms": latency_ms,
    }


if __name__ == "__main__":
    q = input("Ask a question about your PDF: ").strip()
    if q:
        result = answer_question(q)
        print(f"\nAnswer ({result['latency_ms']} ms):\n{result['answer']}\n")
        print("Sources:")
        for i, s in enumerate(result["sources"], start=1):
            print(f"  {i}. [{s['filename']}, Page {s['page_number']}] (RRF: {s['rrf_score']})")