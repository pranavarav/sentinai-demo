"""Regression tests for the review findings (#1, #2, #3, #5, #6, MODEL_MODE)."""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from .conftest import drive, upload


# ── #2: mixed timezone-aware / naive timestamps must not crash scoring ────────

def test_mixed_tz_timestamps_do_not_crash_scoring(client, pipeline_ctx, sample_videos):
    analysis_id = client.post("/api/analyses").json()["analysis_id"]
    # A has an explicit offset; B is naive (no offset) — previously a TypeError.
    upload(client, analysis_id, "a", sample_videos / "scenario1_a.mp4",
           captured_at="2026-07-20T10:00:00+00:00")
    upload(client, analysis_id, "b", sample_videos / "scenario1_b.mp4",
           captured_at="2026-07-20T10:05:00")
    client.post(f"/api/analyses/{analysis_id}/start")
    status = drive(client, pipeline_ctx, analysis_id)
    assert status["status"] == "COMPLETED", status
    result = client.get(f"/api/analyses/{analysis_id}/result").json()
    comp = {c["name"]: c for c in result["association"]["components"]}["temporal_compatibility"]
    assert comp["scorable"]  # naive treated as UTC → both aware → scored


def test_engine_parse_ts_normalizes_naive_to_utc():
    from packages.association.engine import _parse_ts

    aware = _parse_ts("2026-07-20T10:00:00+00:00")
    naive = _parse_ts("2026-07-20T10:00:00")
    assert aware is not None and naive is not None
    assert naive.tzinfo is not None
    # Subtraction must not raise (the original bug).
    assert abs((aware - naive).total_seconds()) == 0.0


# ── #1: /start on a FAILED analysis must not strand it in PROCESSING ──────────

def test_start_on_failed_analysis_resumes_not_strands(client, pipeline_ctx, sample_videos):
    analysis_id = client.post("/api/analyses").json()["analysis_id"]
    upload(client, analysis_id, "a", sample_videos / "corrupt.mp4")  # will fail
    upload(client, analysis_id, "b", sample_videos / "scenario1_b.mp4")
    client.post(f"/api/analyses/{analysis_id}/start")
    status = drive(client, pipeline_ctx, analysis_id)
    assert status["status"] == "FAILED"

    # Calling /start again on a FAILED analysis previously flipped it to
    # PROCESSING without resetting the FAILED video → stuck forever. Now it
    # must reset and re-run (and fail again cleanly, not hang).
    resp = client.post(f"/api/analyses/{analysis_id}/start")
    assert resp.status_code == 200
    assert resp.json()["status"] == "PROCESSING"
    status2 = drive(client, pipeline_ctx, analysis_id)
    assert status2["status"] == "FAILED"  # reached a terminal state, not stuck

    # And a real retry with a good video path succeeds.
    upload(client, analysis_id, "a", sample_videos / "scenario1_a.mp4")
    # replacing the failed slot resets it to UPLOADED
    client.post(f"/api/analyses/{analysis_id}/start")
    status3 = drive(client, pipeline_ctx, analysis_id)
    assert status3["status"] == "COMPLETED"


def test_canonicalization_retry_preserves_failed_row_without_pk_collision(
    client, pipeline_ctx, sample_videos
):
    """A failed canonical output is audit evidence, not the row id for all retries."""
    from packages.db.models import CanonicalObservationRow
    from packages.db.session import get_session
    from sqlalchemy import select

    original = pipeline_ctx.canonicalizer.canonicalize
    calls = 0

    def fail_first_stage(*args, **kwargs):
        nonlocal calls
        calls += 1
        payload, meta = original(*args, **kwargs)
        if calls <= 2:  # initial call + structured repair call
            payload["actions"] = ["definitely_not_in_the_controlled_vocabulary"]
        return payload, meta

    pipeline_ctx.canonicalizer.canonicalize = fail_first_stage

    analysis_id = client.post("/api/analyses").json()["analysis_id"]
    upload(client, analysis_id, "a", sample_videos / "scenario1_a.mp4")
    upload(client, analysis_id, "b", sample_videos / "scenario1_b.mp4")
    client.post(f"/api/analyses/{analysis_id}/start")
    failed = drive(client, pipeline_ctx, analysis_id)
    assert failed["status"] == "FAILED"
    assert failed["error_code"] == "NORMALIZATION_FAILED"

    assert client.post(f"/api/analyses/{analysis_id}/retry").status_code == 200
    completed = drive(client, pipeline_ctx, analysis_id)
    assert completed["status"] == "COMPLETED", completed

    video_a = next(v for v in completed["videos"] if v["label"] == "a")
    session = get_session()
    try:
        rows = session.execute(
            select(CanonicalObservationRow)
            .where(CanonicalObservationRow.video_id == video_a["video_id"])
            .order_by(CanonicalObservationRow.created_at)
        ).scalars().all()
        assert [row.validation_ok for row in rows] == [False, True]
        assert len({row.id for row in rows}) == 2
        assert rows[0].payload["actions"] == [
            "definitely_not_in_the_controlled_vocabulary"
        ]
        assert rows[1].payload["observation_id"] == f"obs_{video_a['video_id']}"
    finally:
        session.close()


def test_static_scene_features_are_removed_from_carried_objects(
    client, pipeline_ctx, sample_videos
):
    """Fixed scenery misplaced in `objects` must not fail canonicalization."""
    from sqlalchemy import select

    from packages.db.models import CanonicalObservationRow
    from packages.db.session import get_session

    original = pipeline_ctx.canonicalizer.canonicalize

    def inject_static_scene_features(*args, **kwargs):
        payload, meta = original(*args, **kwargs)
        payload["objects"] = [
            "fence",
            "gate",
            "lighting_poles",
            "signboard",
            "grass",
            "backpack",
        ]
        return payload, meta

    pipeline_ctx.canonicalizer.canonicalize = inject_static_scene_features

    analysis_id = client.post("/api/analyses").json()["analysis_id"]
    upload(client, analysis_id, "a", sample_videos / "scenario1_a.mp4")
    upload(client, analysis_id, "b", sample_videos / "scenario1_b.mp4")
    client.post(f"/api/analyses/{analysis_id}/start")
    completed = drive(client, pipeline_ctx, analysis_id)
    assert completed["status"] == "COMPLETED", completed

    video_a = next(v for v in completed["videos"] if v["label"] == "a")
    session = get_session()
    try:
        row = session.execute(
            select(CanonicalObservationRow)
            .where(
                CanonicalObservationRow.video_id == video_a["video_id"],
                CanonicalObservationRow.validation_ok.is_(True),
            )
            .order_by(CanonicalObservationRow.created_at.desc())
        ).scalars().first()
        assert row is not None
        assert row.payload["objects"] == ["backpack"]
    finally:
        session.close()


def test_db_error_marks_stage_failed_instead_of_leaving_running(
    client, pipeline_ctx
):
    from sqlalchemy import select, text

    from packages.db.models import Analysis, StageRun
    from packages.db.session import get_session
    from workers.pipeline import StageFailure, _execute_stage

    session = get_session()
    try:
        analysis = Analysis(status="PROCESSING")
        session.add(analysis)
        session.commit()

        def broken_sql(stage_session, _ctx, _arg):
            stage_session.execute(text("SELECT definitely_missing_column"))

        with pytest.raises(StageFailure) as exc:
            _execute_stage(
                session,
                pipeline_ctx,
                correlation_id=analysis.correlation_id,
                subject_type="analysis",
                subject_id=analysis.id,
                stage="RETRIEVING",
                input_hash="db-error",
                fn=broken_sql,
                fn_arg=analysis,
            )
        assert exc.value.code == "UNEXPECTED_ERROR"
        run = session.execute(
            select(StageRun).where(StageRun.subject_id == analysis.id)
        ).scalar_one()
        assert run.status == "failed"
        assert run.error_code == "UNEXPECTED_ERROR"
    finally:
        session.close()


# ── #3: worker survives a provider-context construction failure ──────────────

def test_worker_survives_bad_provider_context(monkeypatch):
    import packages.settings as settings_mod
    from workers import worker as worker_mod

    def boom(_settings):
        raise RuntimeError("simulated bad provider config")

    monkeypatch.setattr(worker_mod, "PipelineContext", boom)
    # _build_context must swallow the error and return None (not raise).
    assert worker_mod._build_context(settings_mod.get_settings()) is None


def test_start_rejects_missing_real_provider_config(
    client, test_env, sample_videos, monkeypatch
):
    from apps.api import main as api_main

    analysis_id = client.post("/api/analyses").json()["analysis_id"]
    upload(client, analysis_id, "a", sample_videos / "scenario1_a.mp4")
    upload(client, analysis_id, "b", sample_videos / "scenario1_b.mp4")

    bad_settings = test_env.model_copy(
        update={"vlm_provider": "modal", "vlm_modal_url": ""}
    )
    monkeypatch.setattr(api_main, "get_settings", lambda: bad_settings)
    response = client.post(f"/api/analyses/{analysis_id}/start")
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "PROVIDERS_NOT_CONFIGURED"

    # The job remains startable after configuration is corrected; it is not
    # stranded in PROCESSING while the worker lacks a provider context.
    monkeypatch.setattr(api_main, "get_settings", lambda: test_env)
    assert client.get(f"/api/analyses/{analysis_id}").json()["status"] == "READY"


# ── #5: color compatibility and multi-entity contradiction detection ─────────

def test_color_compatibility_only_true_synonyms():
    from packages.association.engine import _colors_compatible

    assert _colors_compatible("dark", "black")
    assert _colors_compatible("light", "white")
    assert _colors_compatible("gray", "silver")
    assert _colors_compatible("red", "red")
    # Distinct hues are NOT compatible (previously lumped together).
    assert not _colors_compatible("blue", "green")
    assert not _colors_compatible("brown", "blue")
    assert not _colors_compatible("red", "white")


def test_multi_entity_pairing_avoids_false_contradiction(assoc_config):
    from packages.association.engine import associate
    from packages.schemas import (
        AttributeValue, CanonicalObservation, ObservedEntity, Provenance,
        SceneContext, VehicleAttributes,
    )

    prov = Provenance(
        vlm_provider="mock", vlm_model="m", vlm_prompt_version="v1",
        canonicalizer_provider="mock", canonicalizer_model="m",
        canonicalizer_prompt_version="v1",
    )

    def veh(color):
        return ObservedEntity(
            ref=f"vehicle_{color}", entity_type="vehicle", entity_type_confidence=0.9,
            vehicle=VehicleAttributes(
                vehicle_type=AttributeValue(value="sedan", confidence=0.9),
                color=AttributeValue(value=color, confidence=0.9)),
            visibility_quality="high",
        )

    def obs(oid, ents):
        return CanonicalObservation(
            observation_id=oid, video_id=oid, source_name=f"{oid}.mp4",
            scene=SceneContext(scene_type="street", lighting="daylight", weather="clear"),
            entities=ents, actions=["driving"], event_summary="x",
            canonical_keywords=["vehicle"], evidence_quality="high", provenance=prov,
        )

    # A has {red, white} vehicles, B has {white}. A compatible pairing (white↔white)
    # exists, so this must NOT be flagged as a decisive contradiction — earlier the
    # arbitrary first-of-type pairing could report red-vs-white.
    a = obs("a", [veh("red"), veh("white")])
    b = obs("b", [veh("white")])
    result = associate(a, b, [1.0, 0.0], [1.0, 0.0], assoc_config)
    gate = next(g for g in result.gates if g.name == "decisive_attribute_contradiction")
    assert not gate.triggered, result.contradictions

    # Fully disjoint sets ({red} vs {white}) with no compatible pairing → decisive.
    a2 = obs("a", [veh("red")])
    b2 = obs("b", [veh("white")])
    result2 = associate(a2, b2, [1.0, 0.0], [1.0, 0.0], assoc_config)
    gate2 = next(g for g in result2.gates if g.name == "decisive_attribute_contradiction")
    assert gate2.triggered


# ── #6: replaced upload deletes the old stored object ────────────────────────

def test_replaced_upload_deletes_old_storage(client, test_env, sample_videos):
    from packages.providers.registry import get_object_storage

    storage = get_object_storage(test_env)
    analysis_id = client.post("/api/analyses").json()["analysis_id"]
    first = upload(client, analysis_id, "a", sample_videos / "scenario1_a.mp4").json()
    video = client.get(f"/api/videos/{first['video_id']}").json()  # noqa: F841
    # Grab the first upload's storage key from the DB.
    from sqlalchemy import select

    from packages.db.models import Video
    from packages.db.session import get_session

    s = get_session()
    old_key = s.execute(select(Video.storage_key).where(Video.id == first["video_id"])).scalar_one()
    s.close()
    assert storage.exists(old_key)

    upload(client, analysis_id, "a", sample_videos / "scenario2_a.mp4")
    assert not storage.exists(old_key)  # superseded object removed, no leak


# ── #6: portrait frames are bounded on the long edge ─────────────────────────

def test_portrait_frames_bounded_on_long_edge(tmp_path):
    from packages.media import sample_frames

    portrait = tmp_path / "portrait.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi",
         "-i", "color=c=blue:s=240x640:d=1:r=8", "-pix_fmt", "yuv420p", "-y", str(portrait)],
        check=True, capture_output=True, timeout=60,
    )
    frames = sample_frames(portrait, duration_ms=1000, count=1, max_dimension=256)
    # Decode the JPEG dimensions without a CV library (parse SOF marker).
    w, h = _jpeg_dimensions(frames[0][1])
    assert max(w, h) <= 256, f"long edge {max(w, h)} exceeds cap"
    assert w <= 256 and h <= 256


def _jpeg_dimensions(data: bytes) -> tuple[int, int]:
    i = 2
    while i < len(data):
        if data[i] != 0xFF:
            i += 1
            continue
        marker = data[i + 1]
        if marker in (0xC0, 0xC1, 0xC2, 0xC3):
            h = int.from_bytes(data[i + 5:i + 7], "big")
            w = int.from_bytes(data[i + 7:i + 9], "big")
            return w, h
        length = int.from_bytes(data[i + 2:i + 4], "big")
        i += 2 + length
    raise ValueError("no SOF marker found")


# ── MODEL_MODE switch ────────────────────────────────────────────────────────

def test_model_mode_real_flips_providers(monkeypatch):
    from packages.settings import Settings, reset_settings_cache

    for var in ("VLM_PROVIDER", "CANONICALIZER_PROVIDER", "EMBEDDING_PROVIDER",
                "REASONING_PROVIDER"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("MODEL_MODE", "real")
    reset_settings_cache()
    s = Settings()
    assert s.vlm_provider == "modal"
    assert s.canonicalizer_provider == "claude"
    assert s.embedding_provider == "modal"
    assert s.reasoning_provider == "modal"
    reset_settings_cache()


def test_model_mode_real_respects_explicit_override(monkeypatch):
    from packages.settings import Settings, reset_settings_cache

    monkeypatch.setenv("MODEL_MODE", "real")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "mock")  # explicit override wins
    monkeypatch.delenv("VLM_PROVIDER", raising=False)
    reset_settings_cache()
    s = Settings()
    assert s.embedding_provider == "mock"
    assert s.vlm_provider == "modal"
    reset_settings_cache()


def test_model_mode_mock_is_default(monkeypatch):
    from packages.settings import Settings, reset_settings_cache

    for var in ("MODEL_MODE", "VLM_PROVIDER", "CANONICALIZER_PROVIDER",
                "EMBEDDING_PROVIDER", "REASONING_PROVIDER"):
        monkeypatch.delenv(var, raising=False)
    reset_settings_cache()
    s = Settings()
    assert (s.vlm_provider, s.canonicalizer_provider, s.embedding_provider,
            s.reasoning_provider) == ("mock", "mock", "mock", "mock")
    reset_settings_cache()


# ── #4: Modal provider constructs base_url + path correctly ──────────────────

def test_modal_vlm_provider_appends_path(monkeypatch):
    import httpx

    from packages.providers.base import VLMRequest
    from packages.providers.modal_providers import ModalVLMProvider
    from packages.settings import Settings, reset_settings_cache

    monkeypatch.setenv("VLM_MODAL_URL", "https://ws--sentinai-qwen3-vl-qwen3vl-web.modal.run")
    reset_settings_cache()
    provider = ModalVLMProvider(Settings())

    captured = {}

    def fake_post(url, json, timeout):
        captured["url"] = url
        return httpx.Response(200, json={"text": "an observation", "model": "qwen3-vl"})

    monkeypatch.setattr(httpx, "post", fake_post)
    provider.observe(VLMRequest(
        video_id="v", filename="f.mp4", video_sha256="0", frames_jpeg=[b"x"],
        frame_refs=["r"], duration_ms=1000,
    ))
    assert captured["url"] == (
        "https://ws--sentinai-qwen3-vl-qwen3vl-web.modal.run/observe"
    )
    reset_settings_cache()
