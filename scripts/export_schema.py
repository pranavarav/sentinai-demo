#!/usr/bin/env python
"""Export the versioned JSON schemas to docs/schemas/ for reference.

    python scripts/export_schema.py
"""
from __future__ import annotations

import json
from pathlib import Path

from packages.schemas import canonical_json_schema, claude_output_schema
from packages.schemas.verification import verification_output_schema
from packages.settings import PROJECT_ROOT


def main() -> None:
    out = PROJECT_ROOT / "docs" / "schemas"
    out.mkdir(parents=True, exist_ok=True)
    for name, schema in (
        ("canonical_observation.schema.json", canonical_json_schema()),
        ("claude_output.schema.json", claude_output_schema()),
        ("verification.schema.json", verification_output_schema()),
    ):
        path = out / name
        path.write_text(json.dumps(schema, indent=2) + "\n")
        print(f"wrote {path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
