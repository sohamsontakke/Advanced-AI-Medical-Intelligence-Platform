import { useState, useEffect } from "react";
import axios from "axios";
import UploadPanel from "./components/UploadPanel";
import ResultView from "./components/ResultView";
import HistoryPanel from "./components/HistoryPanel";

const API_BASE = import.meta.env.VITE_API_BASE || "";

export default function App() {
  const [tab, setTab] = useState("analyze");
  const [result, setResult] = useState(null);
  const [detail, setDetail] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  // Clear detail when switching away from history tab
  useEffect(() => {
    if (tab !== "history") {
      setDetail(null);
    }
  }, [tab]);

  async function handleSubmit(file) {
    setLoading(true);
    setError(null);
    setResult(null);
    const form = new FormData();
    form.append("file", file);
    try {
      const res = await axios.post(`${API_BASE}/api/predict`, form, {
        headers: { "Content-Type": "multipart/form-data" },
      });
      setResult(res.data);
    } catch (e) {
      setError(e.response?.data?.detail || e.message);
    } finally {
      setLoading(false);
    }
  }

  async function handleSelectHistory(id) {
    try {
      const res = await axios.get(`${API_BASE}/api/history/${id}`);
      setDetail(res.data);
    } catch (e) {
      setError(e.response?.data?.detail || e.message);
    }
  }

  return (
    <div className="app-shell">
      <header className="app-header">
        <div>
          <div className="brand">
            Osteo<span>Lens</span>
          </div>
          <div className="tagline">KNEE OSTEOARTHRITIS SEVERITY GRADING — KL 0–4 · GRAD-CAM · LLM REPORTS</div>
        </div>
      </header>

      <div className="tabs">
        <button className={`tab ${tab === "analyze" ? "active" : ""}`} onClick={() => setTab("analyze")}>
          ANALYZE
        </button>
        <button className={`tab ${tab === "history" ? "active" : ""}`} onClick={() => setTab("history")}>
          HISTORY
        </button>
      </div>

      {error && <div className="error-banner">{error}</div>}

      {tab === "analyze" && (
        <>
          <UploadPanel onSubmit={handleSubmit} loading={loading} />
          {result && <div style={{ marginTop: 28 }}><ResultView result={result} /></div>}
        </>
      )}

      {tab === "history" && (
        <>
          <HistoryPanel onSelect={handleSelectHistory} />
          {detail && (
            <div style={{ marginTop: 28 }}>
              <ResultView result={detail} />
            </div>
          )}
        </>
      )}
    </div>
  );
}
