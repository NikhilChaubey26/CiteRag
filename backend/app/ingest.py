import os
import time
from pathlib import Path
import fitz
from dotenv import load_dotenv
from google import genai
from google.genai import types
from psycopg2.extras import execute_values

from app.db import get_connection

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-001")
EMBED_DIM = int(os.getenv("EMBED_DIM", "768"))

client = genai.Client(api_key=GEMINI_API_KEY)

def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]:
    # split text into overlapping character chunks
    cleaned = " ".join(text.split())
    if not cleaned:
        return[]

    chunks = []
    start = 0
    while start < len(cleaned):
        end = start+chunk_size
        chunk = cleaned[start:end].strip()
        if len(chunk) > 40: #here we are skipping tiny triailing fragments
            chunks.append(chunk)
        start += chunk_size - overlap

    return chunks


def extract_pdf_chunks(pdf_path: str)->list[dict]:
    "extrating text pape by papge from a pdf and return chunk metadata"
    filename = Path(pdf_path).name
    doc = fitz.open(pdf_path)
    records = []

    for page_index in range(len(doc)):
        page_num = page_index +1
        page_text = doc[page_index].get_text("text")
        for chunk in chunk_text(page_text):
            records.append({
                "filename": filename,
                "page_number": page_num,
                "chunk_text": chunk,
            })
    doc.close()
    return records

def get_embeddings(texts: list[str], batch_size: int = 20)->list[list[float]]:
    "generating 768-dim embeddings in batches using the gemini api"
    all_embeddings = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        respose = client.models.embed_content(
            model = EMBED_MODEL,
            contents = batch,
            config = types.EmbedContentConfig(
                task_type = "RETRIEVAL_DOCUMENT",
                output_dimensionality= EMBED_DIM,
            ),
        )
        for emb in respose.embeddings:
            all_embeddings.append(emb.values)

            #gentle pause to stay comfortably inside free tier rate limits
        if i + batch_size < len(texts):
            time.sleep(0.5)

    return all_embeddings

def ingest_pdf(pdf_path: str) ->int:
    "parse a pdf, embed its chunks, and insert them into supabase"
    print(f"Processing: {pdf_path}")
    records = extract_pdf_chunks(pdf_path)

    if not records:
        print(f"NO extractable text found in {pdf_path}")
        return 0

    texts = [r["chunk_text"] for r in records]
    print(f"Generating embeddings for {len(texts)} chunks ....")
    embeddings = get_embeddings(texts)

    rows = [
        (
            r["filename"],
            r["page_number"],
            r["chunk_text"],
            #format vector as pgvector string literal: '[0.1,0.2....]
            "[" + ",".join(f"{v:.6f}" for v in emb)+"]",
        )
        for r,emb in zip(records,embeddings)
    ]

    with get_connection() as conn:
        with conn.cursor() as cur:
            # remove existing chunks for this filename so re-running doesn't duplicate
            filename = Path(pdf_path).name
            cur.execute("DELETE FROM documents where filename = %s;",(filename,))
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

















