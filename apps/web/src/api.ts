import type {
  AnalysisResult,
  AnalysisStatus,
  LibraryMatchesResponse,
  LibraryResponse,
  LibraryVideoSummary,
  ProvidersResponse,
} from "./types";

async function jsonOrThrow<T>(resp: Response): Promise<T> {
  if (!resp.ok) {
    let detail = resp.statusText;
    try {
      const body = await resp.json();
      detail = body?.error?.message ?? detail;
    } catch {
      /* keep statusText */
    }
    throw new Error(detail);
  }
  return (await resp.json()) as T;
}

export const api = {
  async getProviders(): Promise<ProvidersResponse> {
    return jsonOrThrow(await fetch("/api/providers"));
  },

  async createAnalysis(): Promise<{ analysis_id: string }> {
    return jsonOrThrow(await fetch("/api/analyses", { method: "POST" }));
  },

  async uploadVideo(
    analysisId: string,
    label: "a" | "b",
    file: File,
    meta: { camera_id?: string; location?: string; captured_at?: string },
  ): Promise<{ video_id: string }> {
    const form = new FormData();
    form.append("file", file);
    if (meta.camera_id) form.append("camera_id", meta.camera_id);
    if (meta.location) form.append("location", meta.location);
    if (meta.captured_at) form.append("captured_at", meta.captured_at);
    return jsonOrThrow(
      await fetch(`/api/analyses/${analysisId}/videos/${label}`, {
        method: "POST",
        body: form,
      }),
    );
  },

  async start(analysisId: string): Promise<{ status: string }> {
    return jsonOrThrow(
      await fetch(`/api/analyses/${analysisId}/start`, { method: "POST" }),
    );
  },

  async status(analysisId: string): Promise<AnalysisStatus> {
    return jsonOrThrow(await fetch(`/api/analyses/${analysisId}`));
  },

  async result(analysisId: string): Promise<AnalysisResult> {
    return jsonOrThrow(await fetch(`/api/analyses/${analysisId}/result`));
  },

  async retry(analysisId: string): Promise<unknown> {
    return jsonOrThrow(
      await fetch(`/api/analyses/${analysisId}/retry`, { method: "POST" }),
    );
  },

  async reset(): Promise<unknown> {
    return jsonOrThrow(await fetch("/api/demo/reset", { method: "POST" }));
  },

  thumbnailUrl(videoId: string): string {
    return `/api/videos/${videoId}/thumbnail`;
  },

  // ── Library ──────────────────────────────────────────────────────────

  async listLibrary(): Promise<LibraryResponse> {
    return jsonOrThrow(await fetch("/api/library"));
  },

  async uploadLibraryVideo(
    file: File,
    meta: { camera_id?: string; location?: string; captured_at?: string },
  ): Promise<{ video_id: string }> {
    const form = new FormData();
    form.append("file", file);
    if (meta.camera_id) form.append("camera_id", meta.camera_id);
    if (meta.location) form.append("location", meta.location);
    if (meta.captured_at) form.append("captured_at", meta.captured_at);
    return jsonOrThrow(
      await fetch("/api/library/upload", { method: "POST", body: form }),
    );
  },

  async getLibraryVideo(videoId: string): Promise<LibraryVideoSummary> {
    return jsonOrThrow(await fetch(`/api/library/${videoId}`));
  },

  async getLibraryMatches(videoId: string): Promise<LibraryMatchesResponse> {
    return jsonOrThrow(await fetch(`/api/library/${videoId}/matches`));
  },

  async rematchLibrary(): Promise<{ videos_processed: number; matches_created: number }> {
    return jsonOrThrow(
      await fetch("/api/library/rematch", { method: "POST" }),
    );
  },

  libraryThumbnailUrl(videoId: string): string {
    return `/api/library/${videoId}/thumbnail`;
  },
};
