import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "./api";
import { Library } from "./components/Library";
import { Progress } from "./components/Progress";
import { Result } from "./components/Result";
import { UploadPanel, type VideoMeta } from "./components/UploadPanel";
import type { AnalysisResult, AnalysisStatus, ProvidersResponse } from "./types";

type Selection = { file: File; meta: VideoMeta } | null;

export default function App() {
  const [providers, setProviders] = useState<ProvidersResponse | null>(null);
  const [selA, setSelA] = useState<Selection>(null);
  const [selB, setSelB] = useState<Selection>(null);
  const [analysisId, setAnalysisId] = useState<string | null>(null);
  const [status, setStatus] = useState<AnalysisStatus | null>(null);
  const [result, setResult] = useState<AnalysisResult | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const pollRef = useRef<number | null>(null);

  useEffect(() => {
    api.getProviders().then(setProviders).catch((e) => setError(String(e)));
  }, []);

  const stopPolling = useCallback(() => {
    if (pollRef.current) {
      window.clearInterval(pollRef.current);
      pollRef.current = null;
    }
  }, []);

  const poll = useCallback(
    (id: string) => {
      stopPolling();
      pollRef.current = window.setInterval(async () => {
        try {
          const s = await api.status(id);
          setStatus(s);
          if (s.status === "COMPLETED" || s.status === "FAILED") {
            stopPolling();
            if (s.status === "COMPLETED") setResult(await api.result(id));
          }
        } catch (e) {
          setError(String(e));
          stopPolling();
        }
      }, 700);
    },
    [stopPolling],
  );

  useEffect(() => () => stopPolling(), [stopPolling]);

  async function startAnalysis() {
    if (!selA || !selB) return;
    setBusy(true);
    setError(null);
    setResult(null);
    try {
      const { analysis_id } = await api.createAnalysis();
      setAnalysisId(analysis_id);
      await api.uploadVideo(analysis_id, "a", selA.file, selA.meta);
      await api.uploadVideo(analysis_id, "b", selB.file, selB.meta);
      await api.start(analysis_id);
      setStatus(await api.status(analysis_id));
      poll(analysis_id);
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  }

  async function retry() {
    if (!analysisId) return;
    setError(null);
    try {
      await api.retry(analysisId);
      poll(analysisId);
    } catch (e) {
      setError(String(e));
    }
  }

  async function reverify() {
    if (!analysisId) return;
    setError(null);
    setResult(null); // fall back to the progress view while verification re-runs
    try {
      await api.retry(analysisId);
      poll(analysisId);
    } catch (e) {
      setError(String(e));
    }
  }

  async function reset() {
    stopPolling();
    setError(null);
    try {
      await api.reset();
    } catch (e) {
      setError(String(e));
    }
    setSelA(null);
    setSelB(null);
    setAnalysisId(null);
    setStatus(null);
    setResult(null);
  }

  const mode = providers?.providers.mode ?? "…";
  const isMock = mode === "mock";
  const running = status && (status.status === "PROCESSING" || status.status === "ASSOCIATING");
  const showUpload = !status || (!running && !result && status.status !== "FAILED");

  return (
    <div className="app">
      <header className="masthead">
        <div>
          <h1>Sentinai — Event Correlation</h1>
          <div className="tagline">
            Assesses whether two independently recorded events may be semantically related.
            Evaluates relationships between events — never the identity of a person or vehicle.
          </div>
        </div>
        <div className={`badge ${isMock ? "mock" : "real"}`}>
          <span>●</span> {isMock ? "MOCK MODE — deterministic mock models" : `Providers: ${mode}`}
        </div>
      </header>

      {error && (
        <div className="error-box">
          <b>Error:</b> {error}
        </div>
      )}

      {showUpload && (
        <>
          <div className="grid-2">
            <UploadPanel
              label="a"
              title="Video A"
              disabled={busy}
              onSelect={(file, meta) => setSelA({ file, meta })}
              selectedName={selA?.file.name}
            />
            <UploadPanel
              label="b"
              title="Video B"
              disabled={busy}
              onSelect={(file, meta) => setSelB({ file, meta })}
              selectedName={selB?.file.name}
            />
          </div>
          <div className="panel">
            <div className="actions">
              <button className="primary" disabled={!selA || !selB || busy} onClick={startAnalysis}>
                {busy ? "Starting…" : "Start analysis"}
              </button>
              <button className="ghost" onClick={reset} disabled={busy}>
                Reset demo
              </button>
            </div>
            {providers && (
              <>
                <div className="footer-meta" style={{ marginTop: 12 }}>
                  {(
                    [
                      ["VLM", providers.providers.vlm],
                      ["Canonicalizer", providers.providers.canonicalizer],
                      ["Embedding", providers.providers.embedding],
                      ["Reasoner", providers.providers.reasoning],
                    ] as const
                  ).map(([label, p]) => (
                    <span key={label}>
                      {label}:{" "}
                      <b style={{ color: p.provider === "mock" ? "var(--amber)" : "var(--green)" }}>
                        {p.provider}
                      </b>{" "}
                      <span className="stage-name">({p.model})</span>
                    </span>
                  ))}
                </div>
                <div className="footer-meta" style={{ marginTop: 8 }}>
                  <span>
                    Correlated ≥ <b>{providers.thresholds.correlated}</b>
                  </span>
                  <span>
                    Not-correlated &lt; <b>{providers.thresholds.not_correlated}</b>
                  </span>
                  <span>
                    Min coverage <b>{providers.thresholds.minimum_coverage}</b>
                  </span>
                  <span>
                    Policy <b>{providers.versions.association_policy_version}</b>
                  </span>
                </div>
                {isMock && (
                  <div className="stage-name" style={{ marginTop: 8 }}>
                    Switch to real analysis by setting <code>MODEL_MODE=real</code> (plus the
                    Modal endpoints / Anthropic key) in <code>.env</code> and restarting the API.
                  </div>
                )}
              </>
            )}
          </div>
        </>
      )}

      {status && (running || status.status === "FAILED") && !result && (
        <Progress status={status} onRetry={retry} />
      )}

      {result && (
        <>
          <Result result={result} onReverify={reverify} />
          <div className="panel">
            <div className="actions">
              <button className="primary" onClick={reset}>
                Run another comparison
              </button>
            </div>
          </div>
        </>
      )}

      <hr style={{ border: "none", borderTop: "1px solid var(--border)", margin: "32px 0" }} />
      <Library />
    </div>
  );
}
