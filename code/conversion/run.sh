#!/usr/bin/env bash
# Re-run the BIDS conversion of doi_10_23668_psycharchives_8306 from sourcedata/psycharchives_10.23668_psycharchives.8306/ (converter commit b37f7e9b17).
# usage: bash code/conversion/run.sh <deposit root (this dataset)> <new output dir> [work dir]
# Needs python 3.12 with code/conversion/requirements.txt. The converter reads the census record of the release
# (code/conversion/inputs/); reproduce.py points it at sourcedata/psycharchives_10.23668_psycharchives.8306/ instead of the campaign path
# (<workspace>). Archives are staged (extracted) into the work dir. Output is a new BIDS tree; compare with this one.
set -euo pipefail
ROOT=$(cd "$1" && pwd); OUT=$2; WORK=${3:-$(mktemp -d)}
HERE=$ROOT/code/conversion
cd "$HERE/scripts"
python "$HERE/reproduce.py" --id doi_10_23668_psycharchives_8306 --source "$ROOT/sourcedata/psycharchives_10.23668_psycharchives.8306" --inputs "$HERE/inputs" \
  --out "$OUT" --work "$WORK" --config "fnirs_bids/configs/doi_10_23668_psycharchives_8306.json" --commit b37f7e9b17
