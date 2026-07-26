import { useEffect, useState } from "react";
import axios from "axios";
import { gradeColor } from "../gradeColors";

const API_BASE = import.meta.env.VITE_API_BASE || "";

export default function HistoryPanel({ onSelect }) {
  const [items, setItems] = useState([]);
  const [error, setError] = useState(null);

  useEffect(() => {
    axios
      .get(`${API_BASE}/api/history`)
      .then((res) => setItems(res.data))
      .catch((e) => setError(e.message));
  }, []);

  if (error) return <div className="error-banner">Couldn't load history: {error}</div>;

  if (!items.length) {
    return <div className="panel empty-state">No predictions yet — run an analysis to populate history.</div>;
  }

  return (
    <div className="panel">
      <table className="history">
        <thead>
          <tr>
            <th>#</th>
            <th>File</th>
            <th>Predicted grade</th>
            <th>Confidence</th>
            <th>Date</th>
          </tr>
        </thead>
        <tbody>
          {items.map((item) => {
            const idx = Number(item.predicted_class_name.match(/\d/)?.[0] ?? 0);
            return (
              <tr key={item.id} onClick={() => onSelect(item.id)}>
                <td>{item.id}</td>
                <td>{item.original_filename}</td>
                <td>
                  <span className="pill" style={{ background: `${gradeColor(idx)}30`, color: gradeColor(idx) }}>
                    {item.predicted_class_name}
                  </span>
                </td>
                <td>{(item.confidence * 100).toFixed(1)}%</td>
                <td>{new Date(item.created_at).toLocaleString()}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
