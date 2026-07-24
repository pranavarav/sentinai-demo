import type { AnalysisStatus, VideoSummary } from "../types";

const VIDEO_STAGES = [
  "UPLOADED",
  "VALIDATING",
  "SAMPLING",
  "VLM_ANALYSIS",
  "CANONICALIZING",
  "EMBEDDING",
  "READY",
];
const STAGE_LABEL: Record<string, string> = {
  UPLOADED: "Uploaded",
  VALIDATING: "Validating video",
  SAMPLING: "Sampling frames",
  VLM_ANALYSIS: "VLM visual analysis",
  CANONICALIZING: "Canonicalizing (Claude)",
  EMBEDDING: "Semantic embedding",
  READY: "Ready",
  FAILED: "Failed",
  RETRIEVING: "Retrieving candidates",
  SCORING: "Association scoring",
  VERIFYING: "Cosmos verification",
};

function VideoProgress({ video }: { video: VideoSummary }) {
  const idx = VIDEO_STAGES.indexOf(video.stage === "FAILED" ? "READY" : video.stage);
  const pct = video.stage === "FAILED" ? 100 : Math.round((Math.max(0, idx) / (VIDEO_STAGES.length - 1)) * 100);
  return (
    <div className="progress-row">
      <div className="label">
        <span>
          Video {video.label.toUpperCase()} — {video.original_filename}
        </span>
        <span className="stage-name">
          {STAGE_LABEL[video.stage] ?? video.stage}
          {video.stage !== "READY" && video.stage !== "FAILED" && (
            <>
              {" "}
              <span className="spinner" />
            </>
          )}
        </span>
      </div>
      <div className="bar">
        <span
          style={{
            width: `${pct}%`,
            background: video.stage === "FAILED" ? "var(--red)" : "var(--accent)",
          }}
        />
      </div>
      {video.error_code && (
        <div className="error-box">
          <code>{video.error_code}</code> — {video.error_message}
        </div>
      )}
    </div>
  );
}

export function Progress({
  status,
  onRetry,
}: {
  status: AnalysisStatus;
  onRetry: () => void;
}) {
  return (
    <div className="panel">
      <p className="section-title">Pipeline progress</p>
      <div style={{ fontSize: 13, marginBottom: 10 }}>
        Overall status: <b>{status.status}</b>
        {status.current_stage && (
          <>
            {" "}
            · cross-video stage: <b>{STAGE_LABEL[status.current_stage] ?? status.current_stage}</b>
          </>
        )}
      </div>
      {status.videos
        .slice()
        .sort((a, b) => a.label.localeCompare(b.label))
        .map((v) => (
          <VideoProgress key={v.video_id} video={v} />
        ))}
      {status.status === "FAILED" && (
        <div className="error-box">
          <div>
            <code>{status.error_code}</code> — {status.error_message}
          </div>
          <div className="actions" style={{ marginTop: 10 }}>
            <button onClick={onRetry}>Retry from failed stage</button>
          </div>
        </div>
      )}
    </div>
  );
}
