from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import packages.db.session as db_session
from packages.settings import PROJECT_ROOT, get_settings, reset_settings_cache

# Scenario filenames the mock VLM matches by substring.
SCENARIO_FILES = [
    "scenario1_a.mp4", "scenario1_b.mp4",
    "scenario2_a.mp4", "scenario2_b.mp4",
    "scenario3_a.mp4", "scenario3_b.mp4",
    "scenario4_a.mp4", "scenario4_b.mp4",
    "scenario5_a.mp4", "scenario5_b.mp4",
    "scenario6_a.mp4", "scenario6_b.mp4",
]

_COLORS = ["red", "blue", "green", "yellow", "magenta", "cyan",
           "orange", "purple", "white", "gray", "brown", "pink"]


@pytest.fixture(scope="session")
def sample_videos(tmp_path_factory) -> Path:
    """Generate tiny real MP4 files with ffmpeg (one distinct color each)."""
    root = tmp_path_factory.mktemp("videos")
    for name, color in zip(SCENARIO_FILES, _COLORS):
        out = root / name
        subprocess.run(
            ["ffmpeg", "-v", "error", "-f", "lavfi",
             "-i", f"color=c={color}:s=192x144:d=1.5:r=8",
             "-pix_fmt", "yuv420p", "-y", str(out)],
            check=True, capture_output=True, timeout=60,
        )
    # A corrupt "video" for failure tests.
    (root / "corrupt.mp4").write_bytes(b"this is not a real video file")
    return root


@pytest.fixture()
def test_env(tmp_path, monkeypatch):
    """Isolated settings: fresh sqlite DB + local storage per test, no inline worker."""
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path}/test.db")
    monkeypatch.setenv("OBJECT_STORAGE_BACKEND", "local")
    monkeypatch.setenv("OBJECT_STORAGE_ROOT", str(tmp_path / "media"))
    monkeypatch.setenv("INLINE_WORKER", "false")
    monkeypatch.setenv("FRAME_SAMPLE_COUNT", "3")
    monkeypatch.setenv("STAGE_RETRY_BACKOFF_SECONDS", "0.01")
    monkeypatch.setenv("WORKER_POLL_SECONDS", "0.05")
    monkeypatch.setenv("VLM_PROVIDER", "mock")
    monkeypatch.setenv("CANONICALIZER_PROVIDER", "mock")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "mock")
    monkeypatch.setenv("REASONING_PROVIDER", "mock")
    reset_settings_cache()
    db_session.dispose_db()
    settings = get_settings()
    yield settings
    db_session.dispose_db()
    reset_settings_cache()


@pytest.fixture()
def client(test_env):
    from apps.api.main import app

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture()
def pipeline_ctx(test_env, client):
    """PipelineContext built after the app initialized the database."""
    from workers.pipeline import PipelineContext

    return PipelineContext(test_env)


@pytest.fixture()
def vocab(test_env):
    from packages.schemas import get_vocabulary

    return get_vocabulary(str(test_env.resolve_path(test_env.vocabulary_path)))


@pytest.fixture()
def assoc_config(test_env):
    from packages.association import load_association_config

    return load_association_config(
        str(test_env.resolve_path(test_env.association_config_path))
    )


# ── helpers importable from tests ────────────────────────────────────────────

def upload(client, analysis_id: str, label: str, path: Path,
           media_type: str = "video/mp4", **form):
    with open(path, "rb") as fh:
        return client.post(
            f"/api/analyses/{analysis_id}/videos/{label}",
            files={"file": (path.name, fh, media_type)},
            data={k: v for k, v in form.items() if v is not None},
        )


def drive(client, pipeline_ctx, analysis_id: str, max_ticks: int = 300) -> dict:
    """Synchronously drive the worker until the analysis reaches a terminal state."""
    from workers.worker import process_once

    for _ in range(max_ticks):
        status = client.get(f"/api/analyses/{analysis_id}").json()["status"]
        if status in ("COMPLETED", "FAILED"):
            break
        process_once(pipeline_ctx)
    return client.get(f"/api/analyses/{analysis_id}").json()


def run_scenario(client, pipeline_ctx, videos_dir: Path, name_a: str, name_b: str,
                 **form) -> dict:
    analysis_id = client.post("/api/analyses").json()["analysis_id"]
    assert upload(client, analysis_id, "a", videos_dir / name_a, **form).status_code == 200
    assert upload(client, analysis_id, "b", videos_dir / name_b, **form).status_code == 200
    assert client.post(f"/api/analyses/{analysis_id}/start").status_code == 200
    drive(client, pipeline_ctx, analysis_id)
    return client.get(f"/api/analyses/{analysis_id}/result").json()


def make_project_relative(path: Path) -> str:
    return str(path.relative_to(PROJECT_ROOT))
