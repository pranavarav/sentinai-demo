import type {
  AnalysisResult,
  CanonicalObservation,
  ComponentScore,
  FinalStatus,
  VlmObservation,
} from "../types";

const STATUS_META: Record<FinalStatus, { icon: string; title: string }> = {
  CORRELATED: { icon: "⚠", title: "Recon Pattern Detected" },
  NOT_CORRELATED: { icon: "✓", title: "No Pattern" },
  INSUFFICIENT_EVIDENCE: { icon: "?", title: "Insufficient Evidence" },
};

const COMPONENT_LABEL: Record<string, string> = {
  semantic_similarity: "Semantic similarity",
  entity_type_compatibility: "Entity-type compatibility",
  attribute_compatibility: "Visible-attribute compatibility",
  action_compatibility: "Action compatibility",
  object_compatibility: "Object compatibility",
  scene_compatibility: "Scene compatibility",
  temporal_compatibility: "Temporal compatibility",
  location_compatibility: "Location compatibility",
};

function EvidenceCol({
  kind,
  title,
  items,
}: {
  kind: "support" | "contra" | "missing";
  title: string;
  items: string[];
}) {
  return (
    <div className={`evidence-col ${kind}`}>
      <h4>{title}</h4>
      {items.length ? (
        <ul>
          {items.map((it, i) => (
            <li key={i}>{it}</li>
          ))}
        </ul>
      ) : (
        <div className="empty">None recorded</div>
      )}
    </div>
  );
}

function ComponentBar({ c }: { c: ComponentScore }) {
  return (
    <div className={`component${c.scorable ? "" : " unscorable"}`}>
      <div className="cname">
        {COMPONENT_LABEL[c.name] ?? c.name}
        <br />
        <small>weight {c.weight.toFixed(2)}</small>
      </div>
      <div className="cbar">
        <span style={{ width: `${(c.score ?? 0) * 100}%` }} />
      </div>
      <div className="cscore">{c.scorable ? c.score?.toFixed(2) : "n/a"}</div>
    </div>
  );
}

function ObservationCard({
  label,
  canonical,
  vlm,
}: {
  label: string;
  canonical?: CanonicalObservation;
  vlm?: VlmObservation;
}) {
  const payload = canonical?.payload as Record<string, unknown> | undefined;
  const summary = (payload?.event_summary as string) ?? "—";
  const keywords = (payload?.canonical_keywords as string[]) ?? [];
  return (
    <div className="obs-card">
      <h4>
        Video {label.toUpperCase()} observation
        {canonical?.mocked && <span className="pill">mocked</span>}
      </h4>
      <div className="obs-summary">{summary}</div>
      <div style={{ marginTop: 8 }}>
        {keywords.map((k) => (
          <span className="kw" key={k}>
            {k}
          </span>
        ))}
      </div>
      {vlm && (
        <details>
          <summary>Raw VLM observation</summary>
          <div className="raw-text">{vlm.raw_text}</div>
        </details>
      )}
      {canonical && (
        <details>
          <summary>Canonical JSON</summary>
          <div className="raw-text">{JSON.stringify(canonical.payload, null, 2)}</div>
        </details>
      )}
    </div>
  );
}

export function Result({
  result,
  onReverify,
  reverifying,
}: {
  result: AnalysisResult;
  onReverify?: () => void;
  reverifying?: boolean;
}) {
  const finalStatus = (result.final_status ?? "INSUFFICIENT_EVIDENCE") as FinalStatus;
  const meta = STATUS_META[finalStatus];
  const assoc = result.association;
  const verification = result.verification;
  const versions = result.config_versions ?? {};
  const latencyMs = result.latencies?.total_pipeline_ms;
  const verifyRetryable =
    result.verification_status === "unavailable" || result.verification_status === "failed";

  return (
    <div>
      <div className={`status-banner status-${finalStatus}`}>
        <div className="icon">{meta.icon}</div>
        <div>
          <h2>
            {meta.title}
            <span className="pill">event relationship — not identity</span>
          </h2>
          <p>{assoc?.status_reason}</p>
        </div>
      </div>

      {verifyRetryable && (
        <div className="notice">
          Verification pending / unavailable — the deterministic association result is shown.
          {onReverify && (
            <>
              {" "}
              <button
                className="ghost"
                style={{ marginLeft: 8, padding: "4px 10px", fontSize: 13 }}
                disabled={reverifying}
                onClick={onReverify}
              >
                {reverifying ? "Re-verifying…" : "Retry verification"}
              </button>
            </>
          )}
        </div>
      )}
      {result.retrieval?.degraded && (
        <div className="notice">
          Degraded retrieval: semantic embeddings were unavailable; scoring used lexical and
          controlled-concept evidence only.
        </div>
      )}
      {verification?.flagged_inconsistency && (
        <div className="notice">Flagged: {verification.flagged_inconsistency}</div>
      )}

      {assoc && (
        <div className="panel">
          <p className="section-title">Candidate association score</p>
          <div className="score-headline">
            <span className="big">{assoc.score.toFixed(2)}</span>
            <span className="sub">
              ranking score (0–1), not a probability · coverage {(assoc.coverage * 100).toFixed(0)}%
              · quality ×{assoc.evidence_quality_multiplier.toFixed(2)}
              {assoc.contradiction_penalty > 0 &&
                ` · penalty −${assoc.contradiction_penalty.toFixed(2)}`}
            </span>
          </div>
          <div style={{ marginTop: 14 }}>
            {assoc.components.map((c) => (
              <ComponentBar key={c.name} c={c} />
            ))}
          </div>
        </div>
      )}

      {assoc && (
        <div className="panel">
          <p className="section-title">Triggered gates</p>
          <div>
            {assoc.gates.map((g) => (
              <span key={g.name} className={`gate ${g.triggered ? "triggered" : "clear"}`}>
                {g.triggered ? "⛔" : "○"} {g.name}
                {g.triggered && g.detail ? ` — ${g.detail}` : ""} [{g.action}]
              </span>
            ))}
          </div>
        </div>
      )}

      {assoc && (
        <div className="panel grid-2">
          <EvidenceCol kind="support" title="Supporting evidence" items={assoc.supporting_evidence} />
          <EvidenceCol
            kind="contra"
            title="Contradicting evidence"
            items={assoc.contradicting_evidence}
          />
          <EvidenceCol kind="missing" title="Missing evidence" items={assoc.missing_evidence} />
          <div className="evidence-col">
            <h4>Verification (Cosmos)</h4>
            {verification ? (
              <>
                <div style={{ fontSize: 13 }}>{verification.conclusion}</div>
                <div style={{ marginTop: 6, fontSize: 13 }}>
                  Confidence: <b>{verification.confidence}</b>
                  {verification.mocked && <span className="pill">mocked</span>}
                </div>
                <div style={{ marginTop: 4, fontSize: 13 }}>
                  Human review recommended: <b>{verification.human_review_recommended ? "yes" : "no"}</b>
                </div>
                <div className="uncertainty">{verification.uncertainty_statement}</div>
              </>
            ) : (
              <div className="empty">Verification not available.</div>
            )}
          </div>
        </div>
      )}

      <div className="panel">
        <p className="section-title">Independent observations</p>
        <div className="obs-grid">
          {(["a", "b"] as const).map((label) => (
            <ObservationCard
              key={label}
              label={label}
              canonical={result.canonical_observations[label]}
              vlm={result.vlm_observations[label]}
            />
          ))}
        </div>
      </div>

      <div className="panel">
        <div className="footer-meta">
          <span>
            Final status: <b>{finalStatus}</b>
          </span>
          <span>
            Schema: <b>{versions.schema_version}</b>
          </span>
          <span>
            Vocabulary: <b>{versions.vocabulary_version}</b>
          </span>
          <span>
            Scoring policy: <b>{versions.association_policy_version}</b>
          </span>
          <span>
            Embedding input: <b>{versions.embedding_input_version}</b>
          </span>
          {result.provider_snapshot && (
            <>
              <span>
                VLM: <b>{result.provider_snapshot.vlm.model}</b>
              </span>
              <span>
                Canonicalizer: <b>{result.provider_snapshot.canonicalizer.model}</b>
              </span>
              <span>
                Embedding: <b>{result.provider_snapshot.embedding.model}</b>
              </span>
              <span>
                Reasoner: <b>{result.provider_snapshot.reasoning.model}</b>
              </span>
            </>
          )}
          {latencyMs != null && (
            <span>
              Total pipeline: <b>{(latencyMs / 1000).toFixed(1)}s</b>
            </span>
          )}
        </div>
      </div>
    </div>
  );
}
