import json
import os
import time
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types

from app.search import embed_query, vector_search, hybrid_search
from app.generator import answer_question

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")


def judge_groundedness(question: str, answer: str, sources: list[dict]) -> int:
    """Ask Gemini to score 1-5 whether the answer is strictly grounded in sources."""
    context = "\n\n".join(
        f"[Page {s['page_number']}]: {s['snippet']}" for s in sources
    )
    prompt = f"""Score how well the Answer is supported ONLY by the Context (1 to 5).
- 5 = Completely supported, or correctly refused when context lacks the answer.
- 3 = Mostly supported with minor unsupported claims.
- 1 = Hallucinated / contradicted context.

Question: {question}
Context: {context}
Answer: {answer}

Reply with ONLY a single integer from 1 to 5."""

    resp = client.models.generate_content(
        model=LLM_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.0),
    )
    digits = [ch for ch in resp.text.strip() if ch.isdigit()]
    return int(digits[0]) if digits else 3


def run_evaluation(test_file: str = "eval/test_set.json"):
    data = json.loads(Path(test_file).read_text(encoding="utf-8"))

    answerable = [d for d in data if d["expected_page"] is not None]
    vec_hits = 0
    hybrid_hits = 0
    grounded_scores = []
    latencies = []

    print(f"Running evaluation on {len(data)} questions...\n")

    for i, item in enumerate(data, start=1):
        q = item["question"]
        exp_page = item["expected_page"]

        # 1. Compare Vector-Only vs Hybrid Recall@5 (for answerable questions)
        if exp_page is not None:
            q_vec = embed_query(q)
            v_pages = [r["page_number"] for r in vector_search(q_vec, limit=5)]
            h_pages = [r["page_number"] for r in hybrid_search(q, top_k=5)]
            if exp_page in v_pages:
                vec_hits += 1
            if exp_page in h_pages:
                hybrid_hits += 1

        # 2. Full RAG generation + latency
        start = time.perf_counter()
        result = answer_question(q, top_k=5)
        elapsed_ms = (time.perf_counter() - start) * 1000
        latencies.append(elapsed_ms)

        # 3. Groundedness check
        g_score = judge_groundedness(q, result["answer"], result["sources"])
        grounded_scores.append(g_score)

        print(f"[{i}/{len(data)}] {q[:55]}... | {elapsed_ms:.0f} ms | Grounded: {g_score}/5")

    n_ans = max(len(answerable), 1)
    vec_recall = (vec_hits / n_ans) * 100
    hybrid_recall = (hybrid_hits / n_ans) * 100
    avg_grounded = sum(grounded_scores) / len(grounded_scores)
    avg_latency = sum(latencies) / len(latencies)

    print("\n" + "=" * 48)
    print("EVALUATION SUMMARY (Copy into GitHub README)")
    print("=" * 48)
    print(f"Questions Tested          : {len(data)}")
    print(f"Vector-Only Recall@5      : {vec_recall:.1f}% ({vec_hits}/{len(answerable)})")
    print(f"Hybrid (RRF) Recall@5     : {hybrid_recall:.1f}% ({hybrid_hits}/{len(answerable)})")
    print(f"Avg Groundedness (1-5)    : {avg_grounded:.2f} / 5.0")
    print(f"Avg End-to-End Latency    : {avg_latency:.0f} ms")
    print("=" * 48)


if __name__ == "__main__":
    run_evaluation()