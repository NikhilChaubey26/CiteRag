import os
import tempfile
from pathlib import Path
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from app.db import test_connection
from app.generator import answer_question
from app.ingest import ingest_pdf

app = FastAPI(
    title="Hybrid-Search RAG Assistant API",
    description="RAG API with pgvector + PostgreSQL FTS (RRF), strict inline citations, and latency tracking.",
    version="1.0.0",
)

# Allow frontend (local Vite or Vercel) to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AskRequest(BaseModel):
    question: str
    top_k: int = 5


@app.get("/health")
def health_check():
    try:
        chunk_count = test_connection()
        return {"status": "ok", "indexed_chunks": chunk_count}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ask")
def ask(request: AskRequest):
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    try:
        return answer_question(question, top_k=request.top_k)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ingest")
async def ingest_endpoint(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            content = await file.read()
            tmp.write(content)
            tmp_path = tmp.name

        # Preserve original filename by renaming temp file inside temp dir
        target_path = Path(tmp_path).parent / file.filename
        if target_path.exists():
            target_path.unlink()
        os.rename(tmp_path, target_path)
        tmp_path = str(target_path)

        chunks_inserted = ingest_pdf(tmp_path)
        return {
            "status": "success",
            "filename": file.filename,
            "chunks_inserted": chunks_inserted,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)