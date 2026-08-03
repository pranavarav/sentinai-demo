# SentinAI Demo: Persistent Video Library + Auto-Match

## Goal
Single-video upload → process → store in library → auto-match against all previous videos → show ranked results with correlation verdicts.

---

## Phase 1: Backend — Library Store

- [x] Add `library_videos` table to persist processed videos beyond a single analysis
- [x] Add `GET /api/library` endpoint — list all stored videos with thumbnails, timestamps, status
- [x] Add `POST /api/library/upload` endpoint — accept a single video, kick off the pipeline
- [x] Create library pipeline (`workers/library_pipeline.py`) — single-video mode (validate → sample → VLM → canonicalize → embed)

## Phase 2: Backend — Auto-Match

- [x] Cosine similarity search against all embeddings in the store (in `_auto_match`)
- [x] Add `GET /api/library/{id}/matches` endpoint — returns ranked matches with verdicts
- [x] Auto-trigger matching when a video finishes embedding (at end of library pipeline)
- [x] Run the existing association engine on the top-K matches to produce verdicts
- [x] Store match results (pairs + scores + verdicts) in `library_matches` table

## Phase 3: Frontend — Library View

- [x] New "Library" page showing all uploaded videos (card list with thumbnails)
- [x] Upload widget on the library page (single video)
- [x] Processing status indicator per video (polling while any video is processing)
- [x] "Matches" panel — when a video is selected, show its top matches ranked by score with verdict badges
- [x] Navigation tabs between Library and Pairwise Compare modes

## Phase 4: Polish & Demo Flow

- [ ] Pre-seed the library with 3–4 videos on first run (from existing seed scenarios)
- [ ] Upload a new video → auto-match → show "CORRELATED" result linking to a library video
- [x] Mock mode works end-to-end (verified — no API keys needed for the demo)
- [ ] Test all 6 seed scenarios through the library flow

---

## What Stays Unchanged
- VLM → canonicalize → embed pipeline (identical logic, adapted for LibraryVideo model)
- Association engine scoring logic, weights, gates, thresholds
- Provider abstraction (mock mode still works)
- Language policy enforcement
- Controlled vocabulary + schema validation

## Key Files Modified/Created
- `packages/db/models.py` — added LibraryVideo + LibraryMatch tables
- `workers/library_pipeline.py` — NEW: single-video pipeline + auto-match
- `workers/worker.py` — polls library_videos in addition to analyses
- `apps/api/main.py` — library endpoints (list, upload, get, thumbnail, matches)
- `apps/web/src/api.ts` — library API client functions
- `apps/web/src/types.ts` — library type definitions
- `apps/web/src/components/Library.tsx` — NEW: library UI component
- `apps/web/src/App.tsx` — tab navigation, library page integration
- `apps/web/src/styles.css` — library + navigation styles
