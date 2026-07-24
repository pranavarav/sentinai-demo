# Demo runbook

## Mock demo (no credentials)

```bash
python3.12 -m venv .venv && .venv/bin/pip install -e '.[dev]'
cp .env.example .env
bash scripts/make_sample_videos.sh
.venv/bin/python scripts/preflight.py     # expect "Preflight OK"
bash scripts/run_mock_demo.sh             # API :8000 + UI :5173
```

Open http://localhost:5173.

### Narrative (covers all three statuses)

The demo application does not assume two uploaded videos are related; each pair
is judged purely on evidence against frozen thresholds.

1. **Strong plausible correlation** → **CORRELATED** (green).
   Upload `scenario1_a.mp4` + `scenario1_b.mp4`. A person in a dark hooded top
   with a backpack near a residential entrance in both clips. Score ≈ 0.90.
2. **Reset**, then **clear non-correlation** → **NOT_CORRELATED** (red).
   `scenario2_a.mp4` (white van at a gate) + `scenario2_b.mp4` (person with a dog
   in a park). The `incompatible_entity_types` gate fires.
3. **Reset**, then **insufficient evidence** → **INSUFFICIENT_EVIDENCE** (amber).
   `scenario3_a.mp4` + `scenario3_b.mp4`. One clip is heavily occluded/low-res;
   coverage and quality are too low to conclude either way.
4. **Optional controls**:
   - `scenario4_a/b` — conflicting attributes (red van vs white van, both high
     confidence) → NOT_CORRELATED via `decisive_attribute_contradiction`.
   - `scenario5_a/b` — no timestamps/locations → INSUFFICIENT_EVIDENCE.
   - `scenario6_a/b` — unusable footage → INSUFFICIENT_EVIDENCE via
     `insufficient_usable_evidence`.

For each result, point out on screen: the status banner + "event relationship —
not identity" pill, the association **ranking** score (explicitly *not* a
probability), the component breakdown, supporting/contradicting/missing evidence,
triggered gates, the Cosmos verification conclusion + confidence, and the
versions/latency footer. The MOCK MODE badge is always visible.

## Real-provider demo

Set the providers and endpoints (see README §10–13), then re-run preflight. The
badge switches away from "MOCK MODE" and observations/canonical JSON/verification
are no longer labeled `mocked`.

### Warming Modal services before a live demo

Cold starts download weights (minutes on first run). Warm each service with one
small request so the live demo is fast:

```bash
# VLM — one tiny frame
python - <<'PY'
import base64, httpx, os
frame = base64.b64encode(open("sample_data/scenario1_a.mp4","rb").read(2000)).decode()
httpx.post(os.environ["VLM_MODAL_URL"].rstrip("/") + "/observe",
           json={"frames_b64":[frame], "prompt":"warmup", "metadata":{}}, timeout=1200)
print("VLM warm")
PY

# Embedding
curl -s -X POST "$EMBEDDING_MODAL_URL/embed" \
  -H 'content-type: application/json' -d '{"texts":["warmup"]}' >/dev/null && echo "embed warm"

# Cosmos
curl -s -X POST "$REASONING_MODAL_URL/verify" \
  -H 'content-type: application/json' \
  -d '{"system":"warmup","prompt":"return {}","schema":{}}' >/dev/null && echo "cosmos warm"
```

Run the warm-up ~5–10 minutes before the demo. Modal keeps the Cosmos container
warm for `scaledown_window` (120s) after each inference; send a keep-alive ping
within two minutes during a long idle period if needed.

## Reset between runs

Click **Reset demo** in the UI, or `curl -X POST http://127.0.0.1:8000/api/demo/reset`.
