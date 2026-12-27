import { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import "./style.css";

function App() {
  const [runs, setRuns] = useState([]);
  const [message, setMessage] = useState("");
  const load = () => fetch("/api/runs").then(r => { if (!r.ok) throw 0; return r.json(); })
    .then(setRuns).catch(() => setMessage("Cannot reach the server. Check that the backend is running."));
  useEffect(() => { load(); const t = setInterval(load, 3000); return () => clearInterval(t); }, []);

  async function upload(e) {
    const file = e.target.files[0];
    if (!file) return;
    const body = new FormData();
    body.append("file", file);
    setMessage("Uploading…");
    const r = await fetch("/api/runs", { method: "POST", body }).catch(() => null);
    setMessage(r?.ok ? "Uploaded. Counting has started." : "Upload failed. Use a video under 200 MB.");
    e.target.value = "";
    load();
  }

  return (
    <main>
      <h1>Conveyor counter</h1>
      <label>Upload a video <input type="file" accept="video/*" onChange={upload} /></label>
      <p role="status">{message}</p>
      {runs.length === 0 && <p>No runs yet. Upload a video to get your first count.</p>}
      <ul>{runs.map(r => (
        <li key={r.id}>
          <strong>{r.result ? r.result.total : "–"}</strong>
          <div>
            <b>{r.filename}</b><br />
            {r.status === "done" ? Object.entries(r.result.by_class).map(([k, v]) => `${k}: ${v}`).join(", ") || "Nothing crossed the line" : r.error || "Counting…"}
          </div>
        </li>))}
      </ul>
    </main>
  );
}
createRoot(document.getElementById("root")).render(<App />);
