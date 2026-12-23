#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CKPT_DIR="${REPO_ROOT}/models/checkpoints"
RELEASE_TAG="v1.0.0-weights"
REPO_SLUG="Gaurav-Gain/surgical-navigation-framework"
BASE_URL="https://github.com/${REPO_SLUG}/releases/download/${RELEASE_TAG}"

mkdir -p "${CKPT_DIR}"

download_asset() {
  local filename="$1"
  local dest="${CKPT_DIR}/${filename}"
  if [ -f "${dest}" ]; then
    echo "[SKIP] ${filename} already exists at ${dest}"
    return 0
  fi
  echo "[DOWNLOAD] ${filename} -> ${dest}"
  if command -v gh >/dev/null 2>&1; then
    if gh release download "${RELEASE_TAG}" -R "${REPO_SLUG}" -p "${filename}" -D "${CKPT_DIR}" 2>/dev/null; then
      return 0
    fi
  fi
  curl -fL --progress-bar "${BASE_URL}/${filename}" -o "${dest}"
}

download_asset "mask2former_endoscapes_b3_best.pth"
download_asset "yolov8_surgical_tools_best.pt"

echo ""
echo "Fine-tuned checkpoints ready in: ${CKPT_DIR}"
echo "For third-party weights (DARES, SAM2, Depth-Anything-V2), see docs/WEIGHTS_AND_DATASETS.md."
