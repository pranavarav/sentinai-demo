export type FinalStatus = "CORRELATED" | "NOT_CORRELATED" | "INSUFFICIENT_EVIDENCE";

export interface VideoSummary {
  video_id: string;
  label: string;
  original_filename: string;
  media_type: string;
  size_bytes: number;
  sha256: string;
  duration_ms: number | null;
  width: number | null;
  height: number | null;
  fps: number | null;
  camera_id: string | null;
  location: string | null;
  captured_at: string | null;
  stage: string;
  progress: number;
  error_code: string | null;
  error_message: string | null;
}

export interface AnalysisStatus {
  analysis_id: string;
  correlation_id: string;
  status: string;
  current_stage: string | null;
  final_status: FinalStatus | null;
  verification_status: string | null;
  error_code: string | null;
  error_message: string | null;
  videos: VideoSummary[];
}

export interface ComponentScore {
  name: string;
  weight: number;
  scorable: boolean;
  score: number | null;
  detail: string;
}

export interface GateResult {
  name: string;
  action: string;
  triggered: boolean;
  detail: string;
}

export interface Association {
  config_version: string;
  policy_id: string;
  score: number;
  normalized_component_score: number;
  contradiction_penalty: number;
  evidence_quality_multiplier: number;
  coverage: number;
  components: ComponentScore[];
  gates: GateResult[];
  contradictions: string[];
  supporting_evidence: string[];
  contradicting_evidence: string[];
  missing_evidence: string[];
  deterministic_status: FinalStatus;
  status_reason: string;
}

export interface Verification {
  recommended_status: FinalStatus;
  confidence: "high" | "medium" | "low";
  conclusion: string;
  supporting_evidence: string[];
  contradicting_evidence: string[];
  missing_evidence: string[];
  uncertainty_statement: string;
  human_review_recommended: boolean;
  referenced_observation_ids: string[];
  flagged_inconsistency: string | null;
  provider: string;
  model_version: string;
  mocked: boolean;
}

export interface CanonicalObservation {
  observation_id: string;
  schema_version: string;
  payload: Record<string, unknown>;
  provider: string;
  model_version: string;
  prompt_version: string;
  request_id: string | null;
  retry_count: number;
  validation_ok: boolean;
  validation_errors: string[] | null;
  mocked: boolean;
  latency_ms: number;
}

export interface VlmObservation {
  vlm_observation_id: string;
  provider: string;
  model_version: string;
  prompt_version: string;
  raw_text: string;
  mocked: boolean;
  latency_ms: number;
}

export interface AnalysisResult {
  analysis_id: string;
  status: string;
  final_status: FinalStatus | null;
  verification_status: string | null;
  error_code: string | null;
  error_message: string | null;
  videos: VideoSummary[];
  vlm_observations: Record<string, VlmObservation>;
  canonical_observations: Record<string, CanonicalObservation>;
  retrieval: { degraded: boolean; note: string; pairs: unknown[] } | null;
  association: Association | null;
  verification: Verification | null;
  latencies: { stages_ms: Record<string, number>; total_pipeline_ms: number | null } | null;
  provider_snapshot: ProviderSnapshot | null;
  config_versions: Record<string, string> | null;
}

export interface ProviderSnapshot {
  mode: string;
  vlm: { provider: string; model: string };
  canonicalizer: { provider: string; model: string };
  embedding: { provider: string; model: string; dimension: number };
  reasoning: { provider: string; model: string };
}

export interface ProvidersResponse {
  providers: ProviderSnapshot;
  versions: Record<string, string>;
  thresholds: { correlated: number; not_correlated: number; minimum_coverage: number };
}

// ── Library ──────────────────────────────────────────────────────────────────

export interface LibraryVideoSummary {
  id: string;
  original_filename: string;
  media_type: string;
  size_bytes: number;
  sha256: string;
  duration_ms: number | null;
  width: number | null;
  height: number | null;
  fps: number | null;
  camera_id: string | null;
  location: string | null;
  captured_at: string | null;
  stage: string;
  progress: number;
  error_code: string | null;
  error_message: string | null;
  created_at: string | null;
}

export interface LibraryResponse {
  videos: LibraryVideoSummary[];
}

export interface LibraryMatchResult {
  match_id: string;
  match_video: LibraryVideoSummary | null;
  cosine_similarity: number;
  association_score: number | null;
  verdict: FinalStatus | null;
  association_detail: Record<string, unknown> | null;
  created_at: string | null;
}

export interface LibraryMatchesResponse {
  video_id: string;
  stage: string;
  matches: LibraryMatchResult[];
}
