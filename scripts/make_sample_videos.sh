#!/usr/bin/env bash
# Generate tiny deterministic sample videos for every seed scenario using
# ffmpeg only (solid-color / testsrc clips — no real footage needed for the
# mock demo, which selects observations by filename, not pixels).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$ROOT/sample_data"
mkdir -p "$OUT"

if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "ffmpeg is required but was not found on PATH" >&2
  exit 1
fi

gen() {  # name color
  ffmpeg -v error -y -f lavfi \
    -i "color=c=$2:s=320x240:d=2:r=10" \
    -pix_fmt yuv420p "$OUT/$1.mp4"
  echo "  wrote sample_data/$1.mp4"
}

echo "Generating sample videos into $OUT ..."
gen scenario1_a slateblue     # strong plausible correlation
gen scenario1_b steelblue
gen scenario2_a darkgreen     # clear non-correlation
gen scenario2_b orange
gen scenario3_a gray          # insufficient evidence
gen scenario3_b dimgray
gen scenario4_a red           # conflicting attributes
gen scenario4_b white
gen scenario5_a teal          # missing timestamp/location
gen scenario5_b darkcyan
gen scenario6_a black         # low-quality visual evidence
gen scenario6_b darkslategray
echo "Done. Upload any A/B pair in the UI to exercise a scenario."
