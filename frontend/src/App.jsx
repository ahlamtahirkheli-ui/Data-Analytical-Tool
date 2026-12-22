import { useEffect, useRef, useState } from "react";
import { apiDelete, apiGet, apiUpload } from "./api";
import ChatWidget from "./ChatWidget";
import DatasetPage from "./DatasetPage";
import ForecastPage from "./ForecastPage";
import ModelsPage from "./ModelsPage";
import OverviewPage from "./OverviewPage";
import TargetPage from "./TargetPage";
import "./Overview.css";
import "./Actions.css";
import "./Home.css";

const PAGES = [
  { id: "load", label: "Loaded Dataset" },
  { id: "overview", label: "Overview" },
  { id: "models", label: "Models" },
  { id: "forecast", label: "Forecast" },
  { id: "target", label: "Target markets" },
];

const BADGE_TEXT = {
  checking: "Checking server...",
  ready: "Dataset ready",
  empty: "No dataset",
  offline: "Server offline",
};

const toStatus = (info) => ({ state: info.ready ? "ready" : "empty", message: "", info });

export default function App() {
  const [status, setStatus] = useState({ state: "checking", message: "", info: null });
  const [analyzing, setAnalyzing] = useState(false);
  const [page, setPage] = useState("overview");
  const [busy, setBusy] = useState("");
  const [notice, setNotice] = useState(null);
  const [version, setVersion] = useState(0);
  const fileInput = useRef(null);

  useEffect(() => {
    let cancelled = false;
    apiGet("/data/status")
      .then((info) => !cancelled && setStatus(toStatus(info)))
      .catch((err) => !cancelled && setStatus({ state: "offline", message: err.message, info: null }));
    return () => {
      cancelled = true;
    };
  }, []);

  async function refreshStatus() {
    try {
      setStatus(toStatus(await apiGet("/data/status")));
    } catch (err) {
      setStatus({ state: "offline", message: err.message, info: null });
    }
    setVersion((v) => v + 1);                 // makes open pages load fresh data
  }

  async function handleFiles(event) {
    const files = Array.from(event.target.files || []);
    event.target.value = "";                  // lets the same file be chosen again
    if (files.length === 0) return;
    setBusy("upload");
    setNotice(null);
    const form = new FormData();
    files.forEach((f) => form.append("files", f));
    try {
      const result = await apiUpload("/upload", form);
      await refreshStatus();
      const n = result.loaded.length;
      setNotice({
        kind: result.failed.length ? "warn" : "success",
        text: `Upload finished: ${n} ${n === 1 ? "sheet" : "sheets"} loaded and cleaned.`,
        details: result.failed.map((f) => `${f.path}: ${f.error}`),
      });
    } catch (err) {
      setNotice({ kind: "error", text: err.message, details: [] });
    } finally {
      setBusy("");
    }
  }

  async function handleRemove() {
    if (!window.confirm("Remove the dataset? The uploaded files and the cleaned data will be deleted.")) return;
    setBusy("remove");
    setNotice(null);
    try {
      const result = await apiDelete("/dataset");
      setAnalyzing(false);
      await refreshStatus();
      setNotice({ kind: "success", text: `Dataset removed (${result.removed_files} files deleted).`, details: [] });
    } catch (err) {
      setNotice({ kind: "error", text: err.message, details: [] });
    } finally {
      setBusy("");
    }
  }

  function handleAnalyze() {
    setNotice(null);
    setPage("overview");
    setAnalyzing(true);
  }

  const info = status.info;
  const offline = status.state === "offline";
  const ready = status.state === "ready";
  const hasData = Boolean(info && info.dataset);
  const summary = hasData
    ? `Dataset loaded: ${info.loaded_sheets} sheets, ${info.dataset.countries} countries, ${info.dataset.years}.`
    : "No dataset loaded. Choose Upload to add the Eurostat workbook (.xlsx) or CSV files.";

  return (
    <div className="app">
      <header className="hero">
        <div className="hero-top">
          <span className="eyebrow">BuzzCloud Data &middot; Market Intelligence</span>
          <span className={`badge badge-${status.state}`}>{BADGE_TEXT[status.state]}</span>
        </div>
        <h1>Cloud storage adoption, <em>across Europe</em></h1>
        <p className="lede">
          Explore how individuals in 38 countries use internet storage, 2014&ndash;2020. Find the fastest-growing markets,
          forecast mobile usage and see where BCD should focus next.
        </p>
      </header>

      <section className="workspace">
        <div className="step">
          <div className="step-no">1</div>
          <h2>Load your data</h2>
          <p>{offline ? "The analysis server is not reachable." : hasData ? summary : "Add the Eurostat workbook (.xlsx) or CSV files. Files are validated and cleaned automatically."}</p>
          <div className="actions">
            <button className="btn-outline" onClick={() => fileInput.current.click()} disabled={Boolean(busy) || offline}>
              Upload
            </button>
            <button className="btn-ghost danger-text" onClick={handleRemove} disabled={Boolean(busy) || offline || !hasData}>
              Remove
            </button>
            <input ref={fileInput} type="file" accept=".xlsx,.csv" multiple hidden onChange={handleFiles}
                   aria-label="Choose dataset files" />
          </div>
        </div>
        <div className="step">
          <div className="step-no">2</div>
          <h2>Run the analysis</h2>
          <p>Answers BCD&rsquo;s three questions: biggest growth, age-group change and the 2023 forecast, plus target markets.</p>
          <div className="actions">
            <button className="btn-solid" onClick={handleAnalyze} disabled={Boolean(busy) || !ready}>
              Analyze
            </button>
          </div>
        </div>
        <div className="step">
          <div className="step-no">3</div>
          <h2>Ask for guidance</h2>
          <p>After you analyze, use <strong>Ask a question</strong> (bottom right) for short answers, or request a suggestion on which country or age group to target.</p>
        </div>
        {(busy || notice || offline) && (
          <div className="step wide">
            {busy === "upload" && <p className="muted">Uploading and cleaning the data...</p>}
            {busy === "remove" && <p className="muted">Removing the dataset...</p>}
            {notice && (
              <div className={notice.kind === "error" ? "alert error" : notice.kind === "warn" ? "alert warn" : "alert success"}
                   role={notice.kind === "error" ? "alert" : "status"}>
                {notice.text}
                {notice.details.length > 0 && (
                  <ul className="notice-list">
                    {notice.details.map((d) => <li key={d}>{d}</li>)}
                  </ul>
                )}
              </div>
            )}
            {offline && <div className="alert error" role="alert">{status.message}</div>}
          </div>
        )}
      </section>

      {analyzing && ready && (
        <>
          <nav className="tabs" aria-label="Dashboard sections">
            {PAGES.map((p) => (
              <button key={p.id} className={page === p.id ? "tab active" : "tab"} onClick={() => setPage(p.id)}>
                {p.label}
              </button>
            ))}
          </nav>
          <main>
            {page === "load" && <DatasetPage key={version} info={info} />}
            {page === "overview" && <OverviewPage key={version} />}
            {page === "models" && <ModelsPage key={version} />}
            {page === "forecast" && <ForecastPage key={version} />}
            {page === "target" && <TargetPage key={version} />}
          </main>
        </>
      )}

      {analyzing && ready && !offline && <ChatWidget key={version} />}
      <footer className="foot">BCD Cloud Storage Analytics &middot; Source: Eurostat isoc_cicci_use</footer>
    </div>
  );
}