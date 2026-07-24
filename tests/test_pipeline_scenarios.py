"""Integration: complete two-video mock pipeline for every seed scenario."""
from __future__ import annotations

import pytest

from packages.schemas import ALLOWED_FINAL_STATUSES, find_identity_language

from .conftest import drive, run_scenario, upload


def test_strong_plausible_correlation(client, pipeline_ctx, sample_videos):
    result = run_scenario(client, pipeline_ctx, sample_videos,
                          "scenario1_a.mp4", "scenario1_b.mp4")
    assert result["status"] == "COMPLETED"
    assert result["final_status"] == "CORRELATED"
    assert result["verification_status"] == "ok"
    assoc = result["association"]
    assert assoc["score"] >= 0.70
    assert assoc["supporting_evidence"]
    assert not any(g["triggered"] for g in assoc["gates"])
    verification = result["verification"]
    assert verification["recommended_status"] == "CORRELATED"
    assert verification["mocked"] is True
    # language policy on everything operator-facing
    joined = " ".join([verification["conclusion"], verification["uncertainty_statement"]]
                      + assoc["supporting_evidence"])
    assert find_identity_language(joined) == []


def test_clear_non_correlation(client, pipeline_ctx, sample_videos):
    result = run_scenario(client, pipeline_ctx, sample_videos,
                          "scenario2_a.mp4", "scenario2_b.mp4")
    assert result["final_status"] == "NOT_CORRELATED"
    gates = {g["name"]: g for g in result["association"]["gates"]}
    assert gates["incompatible_entity_types"]["triggered"]


def test_insufficient_evidence(client, pipeline_ctx, sample_videos):
    result = run_scenario(client, pipeline_ctx, sample_videos,
                          "scenario3_a.mp4", "scenario3_b.mp4")
    assert result["final_status"] == "INSUFFICIENT_EVIDENCE"
    assert result["association"]["missing_evidence"]


def test_conflicting_attributes(client, pipeline_ctx, sample_videos):
    result = run_scenario(client, pipeline_ctx, sample_videos,
                          "scenario4_a.mp4", "scenario4_b.mp4")
    assert result["final_status"] == "NOT_CORRELATED"
    gates = {g["name"]: g for g in result["association"]["gates"]}
    assert gates["decisive_attribute_contradiction"]["triggered"]
    assert result["association"]["contradicting_evidence"]


def test_missing_timestamp_and_location(client, pipeline_ctx, sample_videos):
    result = run_scenario(client, pipeline_ctx, sample_videos,
                          "scenario5_a.mp4", "scenario5_b.mp4")
    assert result["final_status"] == "INSUFFICIENT_EVIDENCE"
    missing = " ".join(result["association"]["missing_evidence"]).lower()
    assert "timestamp" in missing
    assert "location" in missing


def test_low_quality_visual_evidence(client, pipeline_ctx, sample_videos):
    result = run_scenario(client, pipeline_ctx, sample_videos,
                          "scenario6_a.mp4", "scenario6_b.mp4")
    assert result["final_status"] == "INSUFFICIENT_EVIDENCE"
    gates = {g["name"]: g for g in result["association"]["gates"]}
    assert gates["insufficient_usable_evidence"]["triggered"]


def test_metadata_flows_into_scoring(client, pipeline_ctx, sample_videos):
    """Timestamps/locations supplied at upload are preserved and scored."""
    analysis_id = client.post("/api/analyses").json()["analysis_id"]
    upload(client, analysis_id, "a", sample_videos / "scenario1_a.mp4",
           camera_id="cam-north", location="Gate 4",
           captured_at="2026-07-20T10:00:00+00:00")
    upload(client, analysis_id, "b", sample_videos / "scenario1_b.mp4",
           camera_id="cam-south", location="Gate 4",
           captured_at="2026-07-20T10:12:00+00:00")
    client.post(f"/api/analyses/{analysis_id}/start")
    drive(client, pipeline_ctx, analysis_id)
    result = client.get(f"/api/analyses/{analysis_id}/result").json()
    comps = {c["name"]: c for c in result["association"]["components"]}
    assert comps["temporal_compatibility"]["scorable"]
    assert comps["temporal_compatibility"]["score"] == pytest.approx(1.0)
    assert comps["location_compatibility"]["score"] == pytest.approx(1.0)
    obs_a = result["canonical_observations"]["a"]["payload"]
    assert obs_a["observed_at"] == "2026-07-20T10:00:00+00:00"
    assert obs_a["camera_id"] == "cam-north"


def test_pipeline_never_assumes_videos_are_related(client, pipeline_ctx, sample_videos):
    """Unmatched videos fall back to the deterministic bank; the result is one
    of the three allowed statuses, decided purely by evidence."""
    result = run_scenario(client, pipeline_ctx, sample_videos,
                          "scenario1_a.mp4", "scenario2_b.mp4")
    assert result["final_status"] in ALLOWED_FINAL_STATUSES


def test_full_provenance_and_versions_recorded(client, pipeline_ctx, sample_videos):
    result = run_scenario(client, pipeline_ctx, sample_videos,
                          "scenario1_a.mp4", "scenario1_b.mp4")
    versions = result["config_versions"]
    assert versions["schema_version"] == "1.0.0"
    assert versions["vocabulary_version"] == "1.0.0"
    assert versions["association_policy_version"] == "1.0.0"
    assert versions["embedding_input_version"] == "1.0.0"
    obs = result["canonical_observations"]["a"]
    prov = obs["payload"]["provenance"]
    assert prov["vlm_model"] and prov["canonicalizer_model"]
    assert prov["frame_refs"]
    assert result["vlm_observations"]["a"]["raw_text"]
    assert result["latencies"]["total_pipeline_ms"] is not None
    assert result["provider_snapshot"]["mode"] == "mock"
    # mocked outputs are clearly labeled
    assert result["vlm_observations"]["a"]["mocked"] is True
    assert result["verification"]["mocked"] is True
