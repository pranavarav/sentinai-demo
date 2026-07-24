"""Controlled vocabulary loader and validation.

The vocabulary lives in a versioned YAML config file (config/vocabulary.v1.yaml),
never inside application code or prompts alone. Sentinel values (unknown/other/
not_visible/uncertain) are accepted in every category so unclear observations are
never forced into precise categories.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Vocabulary:
    version: str
    sentinels: frozenset[str]
    categories: dict[str, frozenset[str]] = field(default_factory=dict)

    def is_valid(self, category: str, value: str) -> bool:
        if value in self.sentinels:
            return True
        terms = self.categories.get(category)
        if terms is None:
            raise KeyError(f"unknown vocabulary category: {category}")
        return value in terms

    def terms(self, category: str) -> list[str]:
        """All accepted terms for a category, sentinels included."""
        return sorted(self.categories[category] | self.sentinels)

    def category_names(self) -> list[str]:
        return sorted(self.categories)


def load_vocabulary(path: str | Path) -> Vocabulary:
    raw = yaml.safe_load(Path(path).read_text())
    return Vocabulary(
        version=str(raw["version"]),
        sentinels=frozenset(raw["sentinels"]),
        categories={name: frozenset(terms) for name, terms in raw["categories"].items()},
    )


@lru_cache
def get_vocabulary(path: str) -> Vocabulary:
    return load_vocabulary(path)
