#!/usr/bin/env bash
set -euo pipefail
# Set SFX_MODELS to an absolute model store if the default is unsuitable.
sfx_repo="$(cd "$(dirname "$0")/.." && pwd)"
python "$sfx_repo/scripts/download_models.py" "$@"
