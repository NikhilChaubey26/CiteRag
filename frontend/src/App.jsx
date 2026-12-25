import { useState } from "react";
import "./App.css";

const API_BASE = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

export default function App() {
  const [question, setQuestion] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);

  const handleAsk = async (e) => {
    e.preventDefault();
    if (!question.trim()) return;

    setLoading(true);
    setError("");
    setResult(null);

    try {
      const res = await fetch(`${API_BASE}/ask`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: question.trim(), top_k: 5 }),
      });

      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.detail || `Server error (${res.status})`);
      }

      const data = await res.json();
      setResult(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="container">
      <header>
        <h1>Hybrid-Search RAG Assistant</h1>
        <p className="subtitle">
          PostgreSQL Full-Text Search + pgvector (RRF) · Inline Citations
        </p>
      </header>

      <form onSubmit={handleAsk} className="search-form">
        <input
          type="text"
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder="Ask a question about your uploaded PDF..."
          disabled={loading}
        />
        <button type="submit" disabled={loading || !question.trim()}>
          {loading ? "Searching..." : "Ask"}
        </button>
      </form>

      {error && <div className="error-box">Error: {error}</div>}

      {result && (
        <div className="results">
          <div className="answer-card">
            <div className="answer-header">
              <h2>Answer</h2>
              <span className="latency-badge">{result.latency_ms} ms</span>
            </div>
            <p className="answer-text">{result.answer}</p>
          </div>

          {result.sources?.length > 0 && (
            <div className="sources-section">
              <h3>Retrieved Sources ({result.sources.length})</h3>
              <div className="sources-grid">
                {result.sources.map((src, idx) => (
                  <div key={idx} className="source-card">
                    <div className="source-meta">
                      <strong>
                        {src.filename} — Page {src.page_number}
                      </strong>
                      <span className="score-tag">RRF: {src.rrf_score}</span>
                    </div>
                    <p className="snippet">{src.snippet}</p>
                    <div className="ranks">
                      Vector Rank: {src.vector_rank ?? "—"} · Keyword Rank:{" "}
                      {src.keyword_rank ?? "—"}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}