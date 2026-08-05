import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "../api";
import type { LibraryMatchResult, LibraryVideoSummary } from "../types";

function VerdictBadge({ verdict }: { verdict: string | null }) {
  if (!verdict) return <span className="pill">pending</span>;
  const cls =
    verdict === "CORRELATED"
      ? "verdict-correlated"
      : verdict === "NOT_CORRELATED"
        ? "verdict-not-correlated"
        : "verdict-insufficient";
  return <span className={`verdict-badge ${cls}`}>{verdict.replace(/_/g, " ")}</span>;
}

function VideoCard({
  video,
  selected,
  onClick,
}: {
  video: LibraryVideoSummary;
  selected: boolean;
  onClick: () => void;
}) {
  const isReady = video.stage === "READY";
  const isFailed = video.stage === "FAILED";
  const isProcessing = !isReady && !isFailed;

  return (
    <div className={`lib-card ${selected ? "selected" : ""}`} onClick={onClick}>
      <div className="lib-thumb-wrap">
        {isReady ? (
          <img
            src={api.libraryThumbnailUrl(video.id)}
            alt={video.original_filename}
            className="lib-thumb"
          />
        ) : (
          <div className="lib-thumb-placeholder">
            {isProcessing && <span className="spinner" />}
            {isFailed && <span style={{ color: "var(--red)" }}>FAILED</span>}
          </div>
        )}
      </div>
      <div className="lib-card-info">
        <div className="lib-card-name" title={video.original_filename}>
          {video.original_filename}
        </div>
        <div className="lib-card-meta">
          {video.stage === "READY" ? (
            <>
              {video.duration_ms && `${(video.duration_ms / 1000).toFixed(1)}s`}
              {video.camera_id && ` · ${video.camera_id}`}
              {video.location && ` · ${video.location}`}
              {video.captured_at && (
                <span style={{ display: "block", fontSize: 11, opacity: 0.7 }}>
                  {new Date(video.captured_at).toLocaleString()}
                </span>
              )}
            </>
          ) : (
            <span className="stage-name">
              {video.stage} {isProcessing && `${Math.round(video.progress * 100)}%`}
            </span>
          )}
        </div>
      </div>
    </div>
  );
}

function MatchPanel({ matches }: { matches: LibraryMatchResult[] }) {
  if (matches.length === 0) {
    return <div className="lib-matches-empty">No matches found in the library.</div>;
  }

  return (
    <div className="lib-matches">
      <h3>Matches (ranked by similarity)</h3>
      {matches.map((m) => (
        <div key={m.match_id} className="lib-match-row">
          <div className="lib-match-thumb-wrap">
            {m.match_video ? (
              <img
                src={api.libraryThumbnailUrl(m.match_video.id)}
                alt={m.match_video.original_filename}
                className="lib-match-thumb"
              />
            ) : (
              <div className="lib-thumb-placeholder" />
            )}
          </div>
          <div className="lib-match-info">
            <div className="lib-match-name">
              {m.match_video?.original_filename ?? "Unknown"}
            </div>
            <div className="lib-match-scores">
              <span>Similarity: <b>{(m.cosine_similarity * 100).toFixed(1)}%</b></span>
              {m.association_score != null && (
                <span>Score: <b>{(m.association_score * 100).toFixed(1)}%</b></span>
              )}
            </div>
          </div>
          <VerdictBadge verdict={m.verdict} />
        </div>
      ))}
    </div>
  );
}

function UploadForm({
  onUpload,
  uploading,
}: {
  onUpload: (file: File, meta: { camera_id?: string; location?: string; captured_at?: string }) => void;
  uploading: boolean;
}) {
  const [file, setFile] = useState<File | null>(null);
  const [cameraId, setCameraId] = useState("");
  const [location, setLocation] = useState("");
  const [date, setDate] = useState("");
  const [time, setTime] = useState("");

  function buildCapturedAt(): string | undefined {
    if (!date) return undefined;
    const t = time || "00:00";
    return `${date}T${t}:00`;
  }

  function handleSubmit() {
    if (!file) return;
    onUpload(file, {
      camera_id: cameraId || undefined,
      location: location || undefined,
      captured_at: buildCapturedAt(),
    });
    setFile(null);
    setCameraId("");
    setLocation("");
    setDate("");
    setTime("");
  }

  return (
    <div className="lib-upload-form">
      <div className="field">
        <label>Video file</label>
        <input
          type="file"
          accept="video/*"
          disabled={uploading}
          onChange={(e) => setFile(e.target.files?.[0] ?? null)}
        />
      </div>
      <div className="field">
        <label>Camera ID</label>
        <input
          value={cameraId}
          placeholder="e.g. cam-east-01"
          disabled={uploading}
          onChange={(e) => setCameraId(e.target.value)}
        />
      </div>
      <div className="field">
        <label>Location</label>
        <input
          value={location}
          placeholder="e.g. North Perimeter Gate"
          disabled={uploading}
          onChange={(e) => setLocation(e.target.value)}
        />
      </div>
      <div style={{ display: "flex", gap: 8 }}>
        <div className="field" style={{ flex: 1 }}>
          <label>Date</label>
          <input
            type="date"
            value={date}
            disabled={uploading}
            onChange={(e) => setDate(e.target.value)}
          />
        </div>
        <div className="field" style={{ flex: 1 }}>
          <label>Time</label>
          <input
            type="time"
            value={time}
            disabled={uploading}
            onChange={(e) => setTime(e.target.value)}
          />
        </div>
      </div>
      <button
        className="primary"
        disabled={!file || uploading}
        onClick={handleSubmit}
        style={{ marginTop: 8 }}
      >
        {uploading ? "Uploading..." : "Upload to Library"}
      </button>
    </div>
  );
}

export function Library() {
  const [videos, setVideos] = useState<LibraryVideoSummary[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [matches, setMatches] = useState<LibraryMatchResult[] | null>(null);
  const [showMatches, setShowMatches] = useState(true);
  const [showUploadForm, setShowUploadForm] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [rematching, setRematching] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const pollRef = useRef<number | null>(null);

  const refresh = useCallback(async () => {
    try {
      const resp = await api.listLibrary();
      setVideos(resp.videos);
    } catch (e) {
      setError(String(e));
    }
  }, []);

  useEffect(() => {
    refresh();
  }, [refresh]);

  // Poll while any video is processing
  useEffect(() => {
    const hasProcessing = videos.some(
      (v) => v.stage !== "READY" && v.stage !== "FAILED",
    );
    if (hasProcessing) {
      pollRef.current = window.setInterval(refresh, 1000);
    } else if (pollRef.current) {
      window.clearInterval(pollRef.current);
      pollRef.current = null;
    }
    return () => {
      if (pollRef.current) window.clearInterval(pollRef.current);
    };
  }, [videos, refresh]);

  // Load matches when a video is selected
  useEffect(() => {
    if (!selectedId) {
      setMatches(null);
      return;
    }
    const video = videos.find((v) => v.id === selectedId);
    if (!video || video.stage !== "READY") {
      setMatches(null);
      return;
    }
    api.getLibraryMatches(selectedId).then((r) => setMatches(r.matches)).catch(() => setMatches(null));
  }, [selectedId, videos]);

  async function handleUpload(file: File, meta: { camera_id?: string; location?: string; captured_at?: string }) {
    setUploading(true);
    setError(null);
    try {
      const resp = await api.uploadLibraryVideo(file, meta);
      setSelectedId(resp.video_id);
      setShowUploadForm(false);
      await refresh();
    } catch (err) {
      setError(String(err));
    } finally {
      setUploading(false);
    }
  }

  async function handleRematch() {
    setRematching(true);
    setError(null);
    try {
      await api.rematchLibrary();
      if (selectedId) {
        const r = await api.getLibraryMatches(selectedId);
        setMatches(r.matches);
      }
    } catch (err) {
      setError(String(err));
    } finally {
      setRematching(false);
    }
  }

  return (
    <div className="library-page">
      <div className="lib-toolbar">
        <h2>Video Library</h2>
        <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
          <label style={{ display: "flex", alignItems: "center", gap: 6, cursor: "pointer", fontSize: 14 }}>
            <input
              type="checkbox"
              checked={showMatches}
              onChange={(e) => setShowMatches(e.target.checked)}
            />
            Show matches
          </label>
          <button
            className="lib-upload-btn"
            onClick={handleRematch}
            disabled={rematching || videos.filter((v) => v.stage === "READY").length < 2}
          >
            {rematching ? "Rematching..." : "Rematch All"}
          </button>
          <button
            className="lib-upload-btn"
            onClick={() => setShowUploadForm(!showUploadForm)}
            disabled={uploading}
          >
            {showUploadForm ? "Cancel" : "+ Add Video"}
          </button>
        </div>
      </div>

      {showUploadForm && (
        <div className="panel" style={{ marginBottom: 16 }}>
          <UploadForm onUpload={handleUpload} uploading={uploading} />
        </div>
      )}

      {error && <div className="error-box"><b>Error:</b> {error}</div>}

      <div className="lib-layout">
        <div className="lib-grid">
          {videos.length === 0 && !uploading && (
            <div className="lib-empty">
              No videos in the library yet. Upload one to get started.
            </div>
          )}
          {videos.map((v) => (
            <VideoCard
              key={v.id}
              video={v}
              selected={v.id === selectedId}
              onClick={() => setSelectedId(v.id === selectedId ? null : v.id)}
            />
          ))}
        </div>

        {selectedId && showMatches && (
          <div className="lib-detail-panel">
            {matches === null ? (
              <div className="lib-matches-empty">
                {videos.find((v) => v.id === selectedId)?.stage !== "READY"
                  ? "Video is still processing..."
                  : "Loading matches..."}
              </div>
            ) : (
              <MatchPanel matches={matches} />
            )}
          </div>
        )}
      </div>
    </div>
  );
}
