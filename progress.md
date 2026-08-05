# SentinAI Progress

## What is SentinAI?

SentinAI is a counter-surveillance reconnaissance detection system. It watches security camera footage and detects **patterns of suspicious activity** — repeated recon behavior at the same location over time.

Example: A white truck slow-passes a facility gate at 5pm. Three weeks later, a different vehicle does the same thing at the same gate. SentinAI links these as a reconnaissance pattern — someone is casing the location, possibly switching vehicles to avoid detection.

This is fundamentally different from simple "event matching." We don't care if it's the same car or the same person — we care that the same *type of suspicious behavior* is happening at the same *location* repeatedly.

## Why This Matters

Pre-attack reconnaissance is one of the few detectable phases before a break-in, theft, or attack. Adversaries often:
- Drive past a target multiple times over days/weeks
- Switch vehicles to avoid pattern recognition
- Use different people for different passes
- Photograph or record entry points, guard rotations, fence lines

Traditional surveillance systems treat each clip in isolation. SentinAI connects them across time and cameras to surface the pattern.

## Architecture

```
Video Upload → Frame Sampling → VLM Analysis → Canonicalization → Embedding → Library Match
```

### Pipeline Stages

1. **UPLOADED** — Video received and stored
2. **VALIDATING** — Format/duration checks
3. **SAMPLING** — Key frames extracted from video
4. **VLM_ANALYSIS** — Cosmos-Reason2-8B (local VLM) analyzes frames for recon indicators: vehicle descriptors, behavioral patterns, movement, scene context
5. **CANONICALIZING** — Claude (sonnet-4-6 via AWS) normalizes VLM prose into structured JSON using native structured output
6. **EMBEDDING** — Qwen model generates vector embeddings from canonical observation text
7. **READY** — Video indexed in library, auto-matched against all existing observations

### Key Components

- **VLM Prompt** (`packages/providers/prompts.py`): Focused on extracting surveillance-relevant details — vehicle type/color/features, suspicious behaviors (slow passes, loitering, photographing), scene targets (gates, fences, guard posts)
- **Canonical Schema** (`packages/schemas/canonical.py`): Structured observation format with vehicle attributes (make/model, distinguishing features, partial plates), entity descriptions, actions, scene context
- **Association Engine** (`packages/association/engine.py`): Deterministic scoring across 8 weighted dimensions — semantic similarity, entity type, attributes, actions, objects, scene, temporal, location
- **Association Config** (`config/association.v2-recon.yaml`): Recon-tuned weights that prioritize behavior + location over time or exact appearance match

### Design Decisions

- **Time gaps never penalize matches** — recon happens over days/weeks; temporal_weight = 0.0
- **Vehicle color differences don't hard-reject** — actors switch cars; decisive_attribute_contradiction gate = insufficient
- **Same-camera boost** — +0.1 cosine similarity for same camera in retrieval, so same-location patterns surface first
- **VLM is the core intelligence** — single focused pass, not a multi-stage pipeline
- **Structured output is mandatory** — Claude canonicalizer uses `output_config` with JSON schema; removing it causes cascading validation failures

## Current State

### Working
- Full pipeline: upload → VLM analysis → canonicalization → embedding → library storage
- Auto-matching: new videos automatically scored against all existing library entries
- Recon pattern detection: same behavior + same location = CORRELATED ("Recon Pattern Detected") regardless of time gap
- Same-color vehicles at same location: CORRELATED
- Different-color vehicles at same location with similar behavior: INSUFFICIENT_EVIDENCE (not hard-rejected)
- Frontend: Library tab shows upload, processing status, observations, and correlation results
- API running on port 8000, frontend on port 5173
- 11+ videos processed and in library

### Verdicts
- **CORRELATED** → "Recon Pattern Detected" — repeated suspicious pattern confirmed
- **NOT_CORRELATED** → "No Pattern" — unrelated activity
- **INSUFFICIENT_EVIDENCE** → "Insufficient Evidence" — ambiguous, needs more data

### Tuning Applied
- Correlated threshold: 0.55 (allows fuzzier pattern matches)
- Attribute contradiction penalty: 0.15 (down from 0.50 — color differences are minor)
- Temporal weight: 0.00 (time is irrelevant for recon)
- Location weight: 0.10 with exact_match_score: 1.0 (same camera = strong signal)
- Action weight: 0.20 (same suspicious behavior = strong indicator)

## What's Next

- **Tessera tab**: UI section exists but calls endpoints that don't exist yet. Plan pending approval — either shim new `/api/tessera/*` endpoints or rewrite the JS to use existing `/api/library/*` endpoints.
- **Cross-camera correlation**: Currently works but `different_score` is low (0.15). May need tuning if user wants stronger cross-camera pattern linking.
- **Further attribute tuning**: Could reduce `attribute_compatibility` weight (currently 0.25) to make different-colored vehicles correlate more strongly — tradeoff is more false positives.

## Tech Stack

- **Backend**: FastAPI (Python)
- **VLM**: Cosmos-Reason2-8B (local inference)
- **Canonicalizer**: Claude sonnet-4-6 via AWS Bedrock (structured output)
- **Embeddings**: Qwen model (local)
- **Frontend**: React + TypeScript (Vite)
- **Vector Store**: Local embedding index for similarity search
