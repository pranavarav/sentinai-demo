"""Integration: failure recovery, retries, idempotency, API validation."""
from __future__ import annotations

from packages.providers.base import ProviderUnavailable

from .conftest import drive, upload


# ── upload validation ────────────────────────────────────────────────────────

def test_health_ready_providers(client):
    assert client.get("/api/health").json()["status"] == "ok"
    ready = client.get("/api/ready").json()
    assert ready["ready"] is True, ready
    providers = client.get("/api/providers").json()
    assert providers["providers"]["mode"] == "mock"
    assert providers["versions"]["association_policy_id"] == "event-association-v1"


def test_unsupported_media_type_rejected(client, sample_videos):
    analysis_id = client.post("/api/analyses").json()["analysis_id"]
    resp = upload(client, analysis_id, "a", sample_videos / "scenario1_a.mp4",
                  media_type="text/plain")
    assert resp.status_code == 415
    assert resp.json()["error"]["code"] == "UNSUPPORTED_MEDIA_TYPE"


def test_invalid_label_and_timestamp(client, sample_videos):
    analysis_id = client.post("/api/analyses").json()["analysis_id"]
    assert upload(client, analysis_id, "c",
                  sample_videos / "scenario1_a.mp4").status_code == 400
    resp = upload(client, analysis_id, "a", sample_videos / "scenario1_a.mp4",
                  captured_at="not-a-date")
    assert resp.json()["error"]["code"] == "INVALID_TIMESTAMP"


def test_oversize_upload_rejected(client, tmp_path, monkeypatch, sample_videos):
    from packages.settings import get_settings, reset_settings_cache

    monkeypatch.setenv("MAX_UPLOAD_BYTES", "1000")
    reset_settings_cache()
    try:
        analysis_id = client.post("/api/analyses").json()["analysis_id"]
        resp = upload(client, analysis_id, "a", sample_videos / "scenario1_a.mp4")
        assert resp.status_code == 413
        assert resp.json()["error"]["code"] == "FILE_TOO_LARGE"
    finally:
        monkeypatch.delenv("MAX_UPLOAD_BYTES")
        reset_settings_cache()
        get_settings()


def test_start_requires_both_videos(client, sample_videos):
    analysis_id = client.post("/api/analyses").json()["analysis_id"]
    upload(client, analysis_id, "a", sample_videos / "scenario1_a.mp4")
    resp = client.post(f"/api/analyses/{analysis_id}/start")
    assert resp.status_code == 409
    assert resp.json()["error"]["code"] == "MISSING_VIDEOS"


def test_duplicate_upload_replaces_slot(client, sample_videos):
    analysis_id = client.post("/api/analyses").json()["analysis_id"]
    first = upload(client, analysis_id, "a", sample_videos / "scenario1_a.mp4").json()
    second = upload(client, analysis_id, "a", sample_videos / "scenario2_a.mp4").json()
    assert first["replaced_previous"] is False
    assert second["replaced_previous"] is True
    status = client.get(f"/api/analyses/{analysis_id}").json()
    assert len([v for v in status["videos"] if v["label"] == "a"]) == 1


def test_idempotent_start(client, pipeline_ctx, sample_videos):
    analysis_id = client.post("/api/analyses").json()["analysis_id"]
    upload(client, analysis_id, "a", sample_videos / "scenario1_a.mp4")
    upload(client, analysis_id, "b", sample_videos / "scenario1_b.mp4")
    assert client.post(f"/api/analyses/{analysis_id}/start").status_code == 200
    assert client.post(f"/api/analyses/{analysis_id}/start").status_code == 200  # no-op
    drive(client, pipeline_ctx, analysis_id)
    assert client.post(f"/api/analyses/{analysis_id}/start").json()["status"] == "COMPLETED"


# ── pipeline failure recovery ────────────────────────────────────────────────

def test_corrupt_video_fails_visibly(client, pipeline_ctx, sample_videos):
    analysis_id = client.post("/api/analyses").json()["analysis_id"]
    upload(client, analysis_id, "a", sample_videos / "corrupt.mp4")
    upload(client, analysis_id, "b", sample_videos / "scenario1_b.mp4")
    client.post(f"/api/analyses/{analysis_id}/start")
    status = drive(client, pipeline_ctx, analysis_id)
    assert status["status"] == "FAILED"
    assert status["error_code"] in ("UNREADABLE_MEDIA", "NO_VIDEO_STREAM", "INVALID_DURATION")
    video_a = next(v for v in status["videos"] if v["label"] == "a")
    assert video_a["stage"] == "FAILED"
    # Video B's partial progress is preserved, not erased.
    video_b = next(v for v in status["videos"] if v["label"] == "b")
    assert video_b["stage"] != "FAILED"


class FlakyVLM:
    """Fails N times with a retryable error, then delegates to the real mock."""

    name = "flaky"

    def __init__(self, inner, failures: int):
        self.inner = inner
        self.remaining = failures
        self.calls = 0

    def observe(self, request):
        self.calls += 1
        if self.remaining > 0:
            self.remaining -= 1
            raise ProviderUnavailable("simulated VLM outage")
        return self.inner.observe(request)


def test_vlm_transient_failure_is_retried_and_recovers(client, pipeline_ctx, sample_videos):
    pipeline_ctx.vlm = FlakyVLM(pipeline_ctx.vlm, failures=2)
    analysis_id = client.post("/api/analyses").json()["analysis_id"]
    upload(client, analysis_id, "a", sample_videos / "scenario1_a.mp4")
    upload(client, analysis_id, "b", sample_videos / "scenario1_b.mp4")
    client.post(f"/api/analyses/{analysis_id}/start")
    status = drive(client, pipeline_ctx, analysis_id)
    assert status["status"] == "COMPLETED"
    assert pipeline_ctx.vlm.calls >= 3  # two failures + successes


def test_vlm_permanent_failure_then_manual_retry(client, pipeline_ctx, sample_videos):
    pipeline_ctx.vlm = FlakyVLM(pipeline_ctx.vlm, failures=99)
    analysis_id = client.post("/api/analyses").json()["analysis_id"]
    upload(client, analysis_id, "a", sample_videos / "scenario1_a.mp4")
    upload(client, analysis_id, "b", sample_videos / "scenario1_b.mp4")
    client.post(f"/api/analyses/{analysis_id}/start")
    status = drive(client, pipeline_ctx, analysis_id)
    assert status["status"] == "FAILED"
    # After bounded retries the last provider error (or the attempts cap) is surfaced.
    assert status["error_code"] in ("UNAVAILABLE", "MAX_ATTEMPTS_EXCEEDED")

    # Manual retry resumes from the failed stage, not from upload.
    pipeline_ctx.vlm.remaining = 0
    retry = client.post(f"/api/analyses/{analysis_id}/retry")
    assert retry.status_code == 200
    assert retry.json()["resumed"][0]["resume_stage"] == "VLM_ANALYSIS"
    status = drive(client, pipeline_ctx, analysis_id)
    assert status["status"] == "COMPLETED"


class BrokenEmbedding:
    name = "broken"

    def embed(self, text):
        raise ProviderUnavailable("simulated embedding outage")


def test_embedding_outage_degrades_not_fails(client, pipeline_ctx, sample_videos):
    pipeline_ctx.embedding = BrokenEmbedding()
    analysis_id = client.post("/api/analyses").json()["analysis_id"]
    upload(client, analysis_id, "a", sample_videos / "scenario1_a.mp4")
    upload(client, analysis_id, "b", sample_videos / "scenario1_b.mp4")
    client.post(f"/api/analyses/{analysis_id}/start")
    status = drive(client, pipeline_ctx, analysis_id)
    assert status["status"] == "COMPLETED"
    result = client.get(f"/api/analyses/{analysis_id}/result").json()
    assert result["retrieval"]["degraded"] is True
    comps = {c["name"]: c for c in result["association"]["components"]}
    assert not comps["semantic_similarity"]["scorable"]
    assert result["final_status"] in ("CORRELATED", "NOT_CORRELATED", "INSUFFICIENT_EVIDENCE")


class BrokenReasoner:
    name = "broken"

    def verify(self, *args, **kwargs):
        raise ProviderUnavailable("simulated reasoner outage")


def test_verifier_outage_preserves_deterministic_result(client, pipeline_ctx, sample_videos):
    real_reasoner = pipeline_ctx.reasoner
    pipeline_ctx.reasoner = BrokenReasoner()
    analysis_id = client.post("/api/analyses").json()["analysis_id"]
    upload(client, analysis_id, "a", sample_videos / "scenario1_a.mp4")
    upload(client, analysis_id, "b", sample_videos / "scenario1_b.mp4")
    client.post(f"/api/analyses/{analysis_id}/start")
    status = drive(client, pipeline_ctx, analysis_id)
    assert status["status"] == "COMPLETED"
    assert status["verification_status"] == "unavailable"
    result = client.get(f"/api/analyses/{analysis_id}/result").json()
    assert result["association"] is not None          # score/evidence preserved
    assert result["final_status"] == "CORRELATED"     # deterministic result stands
    assert result["verification"] is None

    # Verification can be retried once the service is back.
    pipeline_ctx.reasoner = real_reasoner
    assert client.post(f"/api/analyses/{analysis_id}/retry").status_code == 200
    status = drive(client, pipeline_ctx, analysis_id)
    assert status["verification_status"] == "ok"
    result = client.get(f"/api/analyses/{analysis_id}/result").json()
    assert result["verification"]["recommended_status"] == "CORRELATED"


def test_stage_idempotency_no_duplicate_work(client, pipeline_ctx, sample_videos):
    from sqlalchemy import select

    from packages.db.models import StageRun, VlmObservation
    from packages.db.session import get_session
    from workers.pipeline import advance_analysis
    from workers.worker import process_once

    analysis_id = client.post("/api/analyses").json()["analysis_id"]
    upload(client, analysis_id, "a", sample_videos / "scenario1_a.mp4")
    upload(client, analysis_id, "b", sample_videos / "scenario1_b.mp4")
    client.post(f"/api/analyses/{analysis_id}/start")
    drive(client, pipeline_ctx, analysis_id)

    session = get_session()
    try:
        runs_before = len(session.execute(select(StageRun)).scalars().all())
        vlm_before = len(session.execute(select(VlmObservation)).scalars().all())
        # Completed analysis: further ticks must do nothing.
        assert advance_analysis(session, pipeline_ctx, analysis_id) is False
        process_once(pipeline_ctx)
        runs_after = len(session.execute(select(StageRun)).scalars().all())
        vlm_after = len(session.execute(select(VlmObservation)).scalars().all())
        assert runs_before == runs_after
        assert vlm_before == vlm_after == 2
    finally:
        session.close()


def test_results_survive_restart(client, pipeline_ctx, sample_videos, test_env):
    """Persistence: results are still there after an application restart."""
    import packages.db.session as db_session

    analysis_id = client.post("/api/analyses").json()["analysis_id"]
    upload(client, analysis_id, "a", sample_videos / "scenario1_a.mp4")
    upload(client, analysis_id, "b", sample_videos / "scenario1_b.mp4")
    client.post(f"/api/analyses/{analysis_id}/start")
    drive(client, pipeline_ctx, analysis_id)

    db_session.dispose_db()          # simulate restart
    db_session.init_db(test_env)
    result = client.get(f"/api/analyses/{analysis_id}/result").json()
    assert result["status"] == "COMPLETED"
    assert result["final_status"] == "CORRELATED"


def test_demo_reset(client, pipeline_ctx, sample_videos):
    analysis_id = client.post("/api/analyses").json()["analysis_id"]
    upload(client, analysis_id, "a", sample_videos / "scenario1_a.mp4")
    upload(client, analysis_id, "b", sample_videos / "scenario1_b.mp4")
    client.post(f"/api/analyses/{analysis_id}/start")
    drive(client, pipeline_ctx, analysis_id)
    assert client.post("/api/demo/reset").json()["reset"] is True
    assert client.get(f"/api/analyses/{analysis_id}").status_code == 404
