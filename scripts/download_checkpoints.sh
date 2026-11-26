#!/usr/bin/env bash
# Download the OpenAI guided-diffusion (ADM) checkpoints used for reconstruction.
#   lsun_bedroom.pt              -> LSUN-Bedroom (DiffusionForensics)
#   256x256_diffusion_uncond.pt  -> ImageNet / LAION
# Usage: scripts/download_checkpoints.sh [lsun|imagenet|all]   (default: all)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS_DIR="${MODELS_DIR:-${ROOT}/models}"
BASE_URL="https://openaipublic.blob.core.windows.net/diffusion/jul-2021"
WHICH="${1:-all}"

mkdir -p "${MODELS_DIR}"

fetch() {
  local name="$1"
  if [[ -s "${MODELS_DIR}/${name}" ]]; then
    echo "[skip] ${MODELS_DIR}/${name} exists"
    return
  fi
  echo "[get] ${name}"
  curl -L --fail -C - -o "${MODELS_DIR}/${name}.part" "${BASE_URL}/${name}"
  mv "${MODELS_DIR}/${name}.part" "${MODELS_DIR}/${name}"
}

case "${WHICH}" in
  lsun) fetch lsun_bedroom.pt ;;
  imagenet) fetch 256x256_diffusion_uncond.pt ;;
  all) fetch lsun_bedroom.pt; fetch 256x256_diffusion_uncond.pt ;;
  *) echo "usage: $0 [lsun|imagenet|all]"; exit 1 ;;
esac
