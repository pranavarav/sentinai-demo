"""Identity-language restrictions."""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from packages.schemas import (
    IdentityLanguageError,
    assert_no_identity_language,
    find_identity_language,
)
from packages.settings import PROJECT_ROOT


@pytest.mark.parametrize("bad", [
    "This is the same person from Video A.",
    "The vehicle is an identity match.",
    "Suspect identified near the gate.",
    "ReID confidence 0.92",
    "Biometric match confirmed",
    "The two entities are confirmed to be the same individual.",
    "Same vehicle confirmed by color.",
    "facial recognition match",
])
def test_disallowed_identity_language_is_detected(bad):
    assert find_identity_language(bad)
    with pytest.raises(IdentityLanguageError):
        assert_no_identity_language(bad)


@pytest.mark.parametrize("ok", [
    "Visually consistent attributes were observed.",
    "Similar observed entity in both clips.",
    "Evidence supports a plausible correlation between the events.",
    "Insufficient evidence to establish a relationship.",
    "Identity cannot be established from the available evidence.",
    "A person appears to be wearing a dark hooded top.",
    "Semantically related observations.",
])
def test_allowed_language_passes(ok):
    assert find_identity_language(ok) == []
    assert_no_identity_language(ok)


def test_seed_scenarios_contain_no_identity_language():
    data = yaml.safe_load((PROJECT_ROOT / "config/seed_scenarios.v1.yaml").read_text())
    texts = [spec["text"] for s in data["scenarios"] for spec in (s["a"], s["b"])]
    texts += data["default_bank"]
    for text in texts:
        assert find_identity_language(text) == [], text


def test_mock_reasoner_templates_contain_no_identity_language():
    from packages.providers.reasoner_mock import _STATUS_SENTENCES

    for sentence in _STATUS_SENTENCES.values():
        assert find_identity_language(sentence) == []


def test_frontend_source_contains_no_identity_language():
    web_src = PROJECT_ROOT / "apps" / "web" / "src"
    if not web_src.exists():
        pytest.skip("frontend not built yet")
    for path in web_src.rglob("*.ts*"):
        assert find_identity_language(path.read_text()) == [], str(path)
