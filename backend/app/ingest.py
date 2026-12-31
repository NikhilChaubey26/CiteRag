import os
import time
from pathlib import Path
import fitz
import requests
from dotenv import load_dotenv
from psycopg2.extras import execute_values

from app.db import get_connection

load_dotenv()

JINA_API_KEY = os.getenv("JINA_API_KEY")
JINA_API_URL = "https://api.jina.ai/v1/embeddings"
EMBED_MODEL = os.getenv("EMBED_MODEL", "jina-embeddings-v5-text-small")
EMBED_DIM = int(os.getenv("EMBED_DIM", "768"))


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]:
    """Split text into overlapping character chunks."""
    cleaned = " ".join(text.split())
    if not cleaned:
        return []

    chunks = []
    start = 0
    while start < len(cleaned):
        end = start + chunk_size
        chunk = cleaned[start:end].strip()
        if len(chunk) > 40:  # skip tiny trailing fragments
            chunks.append(chunk)
        start += chunk_size - overlap

    return chunks


def extract_pdf_chunks(pdf_path: str) -> list[dict]:
    """Extract text page by page from a PDF and return chunk metadata."""
    filename = Path(pdf_path).name
    doc = fitz.open(pdf_path)
    records = []

    for page_index in range(len(doc)):
        page_num = page_index + 1
        page_text = doc[page_index].get_text("text")
        for chunk in chunk_text(page_text):
            records.append({
                "filename": filename,
                "page_number": page_num,
                "chunk_text": chunk,
            })
    doc.close()
    return records


def get_embeddings(texts: list[str], batch_size: int = 20) -> list[list[float]]:
    """Generate 768-dim embeddings in batches using the Jina AI API."""
    if not JINA_API_KEY:
        raise ValueError("JINA_API_KEY is not set in your environment / .env file.")

    all_embeddings = []
    headers = {
        "Authorization": f"Bearer {JINA_API_KEY}",
        "Content-Type": "application/json",
    }

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        payload = {
            "model": EMBED_MODEL,
            "task": "retrieval.passage",
            "dimensions": EMBED_DIM,
            "input": batch,
        }
        response = requests.post(JINA_API_URL, headers=headers, json=payload, timeout=30)
        response.raise_for_status()
        data = response.json()["data"]

        data.sort(key=lambda item: item["index"])
        for item in data:
            emb = item["embedding"]
            if len(emb) != EMBED_DIM:
                raise ValueError(f"Expected {EMBED_DIM} dimensions, got {len(emb)}")
            all_embeddings.append(emb)

        if i + batch_size < len(texts):
            time.sleep(0.5)

    return all_embeddings


def ingest_pdf(pdf_path: str) -> int:
    """Parse a PDF, embed its chunks, and insert them into Supabase."""
    print(f"Processing: {pdf_path}")
    records = extract_pdf_chunks(pdf_path)

    if not records:
        print(f"No extractable text found in {pdf_path}")
        return 0

    texts = [r["chunk_text"] for r in records]
    print(f"Generating embeddings for {len(texts)} chunks...")
    embeddings = get_embeddings(texts)

    rows = [
        (
            r["filename"],
            r["page_number"],
            r["chunk_text"],
            "[" + ",".join(f"{v:.6f}" for v in emb) + "]",
        )
        for r, emb in zip(records, embeddings)
    ]

    with get_connection() as conn:
        with conn.cursor() as cur:
            filename = Path(pdf_path).name
            cur.execute("DELETE FROM documents WHERE filename = %s;", (filename,))
            execute_values(
                cur,
                """
                INSERT INTO documents (filename, page_number, chunk_text, embedding)
                VALUES %s
                """,
                rows,
                template="(%s, %s, %s, %s::vector)",
            )
        conn.commit()

    print(f"  Inserted {len(rows)} chunks from '{Path(pdf_path).name}' into Supabase.")
    return len(rows)


def ingest_folder(folder_path: str = "sample_docs") -> int:
    """Ingest all PDFs inside a folder."""
    folder = Path(folder_path)
    pdf_files = sorted(folder.glob("*.pdf"))

    if not pdf_files:
        print(f"No PDF files found in '{folder.resolve()}'.")
        return 0

    total = 0
    for pdf_file in pdf_files:
        total += ingest_pdf(str(pdf_file))

    print(f"\nDone! Total chunks inserted: {total}")
    return total


if __name__ == "__main__":
    ingest_folder("sample_docs")