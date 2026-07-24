#!/usr/bin/env python
"""Demo preflight: verify every dependency the current configuration needs.

Checks the API/DB/storage, ffmpeg tooling, config files, and — depending on the
selected providers — the Anthropic API key and Modal endpoints. Exits non-zero
if anything required by the active configuration is missing.

    python scripts/preflight.py
"""
from __future__ import annotations

import shutil
import sys

import httpx

from packages.association import load_association_config
from packages.db.session import dispose_db, init_db
from packages.providers.registry import get_object_storage, provider_status
from packages.schemas import get_vocabulary
from packages.settings import get_settings

GREEN, RED, YELLOW, RESET = "\033[32m", "\033[31m", "\033[33m", "\033[0m"


def _line(ok: bool | None, name: str, detail: str = "") -> bool:
    mark = f"{GREEN}PASS{RESET}" if ok else (f"{YELLOW}WARN{RESET}" if ok is None else f"{RED}FAIL{RESET}")
    print(f"  [{mark}] {name}" + (f" — {detail}" if detail else ""))
    return bool(ok) or ok is None


def main() -> int:
    settings = get_settings()
    print(f"Preflight — APP_ENV={settings.app_env}, providers="
          f"{settings.vlm_provider}/{settings.canonicalizer_provider}/"
          f"{settings.embedding_provider}/{settings.reasoning_provider}\n")
    all_ok = True

    # config files
    try:
        vocab = get_vocabulary(str(settings.resolve_path(settings.vocabulary_path)))
        all_ok &= _line(True, "controlled vocabulary", f"v{vocab.version}")
    except Exception as exc:
        all_ok &= _line(False, "controlled vocabulary", str(exc))
    try:
        cfg = load_association_config(str(settings.resolve_path(settings.association_config_path)))
        all_ok &= _line(True, "association policy",
                        f"v{cfg.version} ({cfg.policy_id})")
    except Exception as exc:
        all_ok &= _line(False, "association policy", str(exc))

    # tooling
    all_ok &= _line(shutil.which("ffprobe") is not None, "ffprobe on PATH")
    all_ok &= _line(shutil.which("ffmpeg") is not None, "ffmpeg on PATH")

    # database
    try:
        init_db(settings)
        all_ok &= _line(True, "database", settings.database_url.split("://")[0])
    except Exception as exc:
        all_ok &= _line(False, "database", str(exc))
    finally:
        dispose_db()

    # object storage
    try:
        storage = get_object_storage(settings)
        import io

        storage.save("preflight/probe.txt", io.BytesIO(b"ok"))
        all_ok &= _line(storage.exists("preflight/probe.txt"), "object storage",
                        settings.object_storage_backend)
    except Exception as exc:
        all_ok &= _line(False, "object storage", str(exc))

    # providers
    status = provider_status(settings)
    if settings.canonicalizer_provider == "claude":
        all_ok &= _line(status["canonicalizer"]["api_key_configured"],
                        "ANTHROPIC_API_KEY", "required for CANONICALIZER_PROVIDER=claude")
    else:
        _line(None, "canonicalizer", "mock (no credentials needed)")

    for prov, url, label, path in (
        (
            settings.vlm_provider,
            settings.vlm_modal_url
            if settings.vlm_provider == "modal"
            else settings.modal_cosmos_reasoner_url,
            "VLM_MODAL_URL"
            if settings.vlm_provider == "modal"
            else "MODAL_COSMOS_REASONER_URL",
            "observe",
        ),
        (settings.embedding_provider, settings.embedding_modal_url, "EMBEDDING_MODAL_URL", "embed"),
        (
            settings.reasoning_provider,
            settings.reasoning_modal_url
            if settings.reasoning_provider == "modal"
            else settings.modal_cosmos_reasoner_url,
            "REASONING_MODAL_URL"
            if settings.reasoning_provider == "modal"
            else "MODAL_COSMOS_REASONER_URL",
            "verify",
        ),
    ):
        if prov == "modal":
            if not url:
                all_ok &= _line(False, label, "required for provider=modal but not set")
            else:
                state, detail = _probe_endpoint(url, path)
                if state == "ok":
                    _line(True, label, url)
                elif state == "misconfigured":
                    all_ok &= _line(False, label, detail)
                else:  # unreachable — warn (service may be cold), do not fail hard
                    _line(None, label, detail)
        elif prov == "parent_cosmos":
            if not url:
                all_ok &= _line(False, label, "required for parent Cosmos provider")
            else:
                state, detail = _probe_direct_post_endpoint(url)
                if state == "ok":
                    _line(True, label, detail)
                elif state == "misconfigured":
                    all_ok &= _line(False, label, detail)
                else:
                    _line(None, label, detail)
        elif prov == "openai_embedding":
            url = settings.nvidia_nim_embedding_url
            label = "NVIDIA_NIM_EMBEDDING_URL"
            if not url:
                all_ok &= _line(False, label, "required for OpenAI embedding provider")
            else:
                state, detail = _probe_openai_embedding(url)
                if state == "ok":
                    _line(True, label, detail)
                elif state == "misconfigured":
                    all_ok &= _line(False, label, detail)
                else:
                    _line(None, label, detail)
        else:
            _line(None, label.replace("_MODAL_URL", ""), "mock (no endpoint needed)")

    print()
    if all_ok:
        print(f"{GREEN}Preflight OK — configuration is ready.{RESET}")
        return 0
    print(f"{RED}Preflight failed — resolve the items marked FAIL above.{RESET}")
    return 1


def _probe_endpoint(url: str, path: str) -> tuple[str, str]:
    """Probe the exact endpoint the provider will call.

    Returns (state, detail) where state is:
      "ok"            — the endpoint exists and does not reject/fail the probe,
      "misconfigured" — wrong path, unauthorized route, or failing service,
      "unreachable"   — connection error / timeout (service may be cold).
    A bare GET that only checks for a connection is not enough: a POST-only or
    wrong-path endpoint answers 404/405 without raising, which must not pass.
    """
    endpoint = f"{url.rstrip('/')}/{path}"
    openapi_url = f"{url.rstrip('/')}/openapi.json"
    try:
        # The demo services are FastAPI ASGI apps. Inspecting OpenAPI proves the
        # exact route exists without triggering an expensive model inference or
        # making a healthy route fail because an empty payload was supplied.
        schema_resp = httpx.get(openapi_url, timeout=8)
    except Exception as exc:
        return "unreachable", f"could not reach {openapi_url}: {exc}"
    if schema_resp.status_code == 200:
        try:
            paths = schema_resp.json().get("paths", {})
        except Exception:
            return "misconfigured", f"{openapi_url} did not return valid OpenAPI JSON"
        route = f"/{path}"
        if route not in paths or "post" not in paths[route]:
            return "misconfigured", (
                f"{openapi_url} does not advertise POST {route} — check that this "
                "URL belongs to the matching Sentinai demo service"
            )
        return "ok", endpoint

    # Fallback for a non-FastAPI endpoint: a lightweight invalid request still
    # distinguishes a missing path from an existing POST route.
    try:
        resp = httpx.post(endpoint, json={}, timeout=8)
    except Exception as exc:
        return "unreachable", f"could not reach {endpoint}: {exc}"
    if resp.status_code in (404, 405):
        return "misconfigured", (
            f"{endpoint} returned {resp.status_code} — check the *_MODAL_URL "
            "(it should be the service base URL; the provider appends the path)"
        )
    if resp.status_code in (401, 403):
        return "misconfigured", (
            f"{endpoint} returned {resp.status_code} — the route exists but this "
            "client is not authorized to call it"
        )
    if resp.status_code >= 500:
        return "misconfigured", (
            f"{endpoint} returned {resp.status_code} — the route exists but the "
            "service failed its probe request"
        )
    return "ok", endpoint


def _probe_direct_post_endpoint(url: str) -> tuple[str, str]:
    """Check a single-URL POST endpoint without triggering model inference."""
    try:
        response = httpx.get(url, timeout=8)
    except Exception as exc:
        return "unreachable", f"could not reach {url}: {exc}"
    if response.status_code in (200, 405, 422):
        return "ok", f"{url} (parent pickle contract)"
    if response.status_code in (401, 403, 404):
        return "misconfigured", f"{url} returned {response.status_code}"
    if response.status_code >= 500:
        return "unreachable", f"{url} returned {response.status_code}"
    return "ok", f"{url} (HTTP {response.status_code})"


def _probe_openai_embedding(url: str) -> tuple[str, str]:
    """Check the OpenAI-compatible model-list route without embedding text."""
    base = url.rstrip("/")
    endpoint = f"{base}/models"
    try:
        response = httpx.get(endpoint, timeout=8)
    except Exception as exc:
        return "unreachable", f"could not reach {endpoint}: {exc}"
    if response.status_code == 200:
        return "ok", f"{base}/embeddings"
    if response.status_code in (401, 403, 404):
        return "misconfigured", f"{endpoint} returned {response.status_code}"
    return "unreachable", f"{endpoint} returned {response.status_code}"


if __name__ == "__main__":
    sys.exit(main())
