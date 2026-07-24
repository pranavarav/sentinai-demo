import { useRef, useState } from "react";

export interface VideoMeta {
  camera_id: string;
  location: string;
  captured_at: string;
}

interface Props {
  label: "a" | "b";
  title: string;
  disabled: boolean;
  onSelect: (file: File, meta: VideoMeta) => void;
  selectedName?: string;
}

export function UploadPanel({ label, title, disabled, onSelect, selectedName }: Props) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [meta, setMeta] = useState<VideoMeta>({ camera_id: "", location: "", captured_at: "" });

  function handleFile(f: File) {
    setFile(f);
    setPreviewUrl(URL.createObjectURL(f));
    onSelect(f, meta);
  }

  function updateMeta(patch: Partial<VideoMeta>) {
    const next = { ...meta, ...patch };
    setMeta(next);
    if (file) onSelect(file, next);
  }

  return (
    <div className="panel upload-panel">
      <h3>{title}</h3>
      <div
        className={`dropzone${file ? " filled" : ""}`}
        onClick={() => !disabled && inputRef.current?.click()}
        onDragOver={(e) => e.preventDefault()}
        onDrop={(e) => {
          e.preventDefault();
          if (!disabled && e.dataTransfer.files[0]) handleFile(e.dataTransfer.files[0]);
        }}
      >
        <input
          ref={inputRef}
          type="file"
          accept="video/*"
          disabled={disabled}
          onChange={(e) => e.target.files?.[0] && handleFile(e.target.files[0])}
        />
        {file ? (
          <div>
            <strong>{file.name}</strong>
            <div className="stage-name">{(file.size / 1_000_000).toFixed(2)} MB</div>
          </div>
        ) : selectedName ? (
          <strong>{selectedName}</strong>
        ) : (
          <div>
            <div style={{ fontSize: 28 }}>⬆</div>
            Click or drop a video file
          </div>
        )}
      </div>

      {previewUrl && (
        <video className="preview-thumb" src={previewUrl} controls muted playsInline />
      )}

      <div className="field">
        <label htmlFor={`cam-${label}`}>Camera ID (optional)</label>
        <input
          id={`cam-${label}`}
          disabled={disabled}
          value={meta.camera_id}
          placeholder="e.g. east_gate"
          onChange={(e) => updateMeta({ camera_id: e.target.value })}
        />
      </div>
      <div className="field">
        <label htmlFor={`loc-${label}`}>Location (optional)</label>
        <input
          id={`loc-${label}`}
          disabled={disabled}
          value={meta.location}
          placeholder="e.g. Site 01 — North Perimeter"
          onChange={(e) => updateMeta({ location: e.target.value })}
        />
      </div>
      <div className="field">
        <label htmlFor={`ts-${label}`}>Capture timestamp (optional, ISO-8601)</label>
        <input
          id={`ts-${label}`}
          disabled={disabled}
          value={meta.captured_at}
          placeholder="2026-07-20T10:00:00+00:00"
          onChange={(e) => updateMeta({ captured_at: e.target.value })}
        />
      </div>
    </div>
  );
}
