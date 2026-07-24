from __future__ import annotations

import threading

from sqlalchemy import select

from packages.db.models import VlmObservation
from packages.db.session import get_session

from .conftest import upload


def _start_pair(client, sample_videos) -> str:
    analysis_id = client.post("/api/analyses").json()["analysis_id"]
    assert upload(
        client, analysis_id, "a", sample_videos / "scenario1_a.mp4"
    ).status_code == 200
    assert upload(
        client, analysis_id, "b", sample_videos / "scenario1_b.mp4"
    ).status_code == 200
    assert client.post(f"/api/analyses/{analysis_id}/start").status_code == 200
    return analysis_id


def _video_stages(client, analysis_id: str) -> dict[str, str]:
    status = client.get(f"/api/analyses/{analysis_id}").json()
    return {video["label"]: video["stage"] for video in status["videos"]}


def test_b_preprocessing_overlaps_a_canonicalization(
    client, pipeline_ctx, sample_videos, monkeypatch
):
    from workers import pipeline as pipeline_mod
    from workers.worker import process_once

    analysis_id = _start_pair(client, sample_videos)

    # A: validation, sampling, VLM. B is still untouched.
    for _ in range(3):
        assert process_once(pipeline_ctx)
    assert _video_stages(client, analysis_id) == {
        "a": "CANONICALIZING",
        "b": "UPLOADED",
    }

    canonicalization_started = threading.Event()
    b_sampling_started = threading.Event()
    original_canonicalize = pipeline_ctx.canonicalizer.canonicalize
    original_sampling = pipeline_mod._VIDEO_STAGE_FN["SAMPLING"]

    def canonicalize_with_overlap(*args, **kwargs):
        canonicalization_started.set()
        assert b_sampling_started.wait(timeout=5), (
            "Video B sampling did not start while Video A was canonicalizing"
        )
        return original_canonicalize(*args, **kwargs)

    def sampling_with_overlap(session, ctx, video):
        if video.label == "b":
            assert canonicalization_started.wait(timeout=5)
            b_sampling_started.set()
        return original_sampling(session, ctx, video)

    monkeypatch.setattr(
        pipeline_ctx.canonicalizer, "canonicalize", canonicalize_with_overlap
    )
    monkeypatch.setitem(
        pipeline_mod._VIDEO_STAGE_FN, "SAMPLING", sampling_with_overlap
    )

    assert process_once(pipeline_ctx)
    assert canonicalization_started.is_set()
    assert b_sampling_started.is_set()
    assert _video_stages(client, analysis_id) == {
        "a": "EMBEDDING",
        "b": "VLM_ANALYSIS",
    }


def test_b_vlm_waits_until_a_is_ready(client, pipeline_ctx, sample_videos):
    from workers.worker import process_once

    analysis_id = _start_pair(client, sample_videos)

    for _ in range(3):
        assert process_once(pipeline_ctx)
    assert process_once(pipeline_ctx)  # overlapping A canonicalization + B preprocessing
    assert _video_stages(client, analysis_id) == {
        "a": "EMBEDDING",
        "b": "VLM_ANALYSIS",
    }

    # The next tick must finish A, not run B's VLM early.
    assert process_once(pipeline_ctx)
    assert _video_stages(client, analysis_id) == {
        "a": "READY",
        "b": "VLM_ANALYSIS",
    }
    session = get_session()
    try:
        b_video_id = next(
            video["video_id"]
            for video in client.get(f"/api/analyses/{analysis_id}").json()["videos"]
            if video["label"] == "b"
        )
        b_vlm_count = len(
            session.execute(
                select(VlmObservation).where(VlmObservation.video_id == b_video_id)
            ).scalars().all()
        )
        assert b_vlm_count == 0
    finally:
        session.close()

    # Only after A is READY may B enter and complete its VLM stage.
    assert process_once(pipeline_ctx)
    assert _video_stages(client, analysis_id) == {
        "a": "READY",
        "b": "CANONICALIZING",
    }
