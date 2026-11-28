#!/usr/bin/env bash
# Train + test every model on both branches (Δ = dire, Δ² = diffrecon), then run DID fusion.
# Results: runs/<model>_<branch>/test/*.csv, runs/<model>_fusion/test/*.csv, and wandb.
#
#   MODELS="resnet50 resnet50_custom" \
#   EXTRA="feature_root=features/lsun_bedroom datasets_test=[adm,ddpm,iddpm,pndm,ldm,sdv1_new,sdv2,vqdiffusion]" \
#   scripts/run_experiments.sh
#
# EXTRA holds key=value overrides applied to every run (see configs/base.yaml).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-${ROOT}/env/bin/python}"
read -r -a MODELS <<< "${MODELS:-resnet50 resnet50_custom}"
read -r -a BRANCHES <<< "${BRANCHES:-dire diffrecon}"
read -r -a EXTRA <<< "${EXTRA:-}"
cd "${ROOT}"

for MODEL in "${MODELS[@]}"; do
  CONFIG="configs/${MODEL}.yaml"
  [[ -f "${CONFIG}" ]] || { echo "[ERROR] missing ${CONFIG}"; exit 1; }
  for BRANCH in "${BRANCHES[@]}"; do
    echo "=== train ${MODEL} on ${BRANCH} ==="
    "${PYTHON}" -m project.train --config "${CONFIG}" "branch=${BRANCH}" "${EXTRA[@]}"
  done
  if [[ " ${BRANCHES[*]} " == *" dire "* && " ${BRANCHES[*]} " == *" diffrecon "* ]]; then
    echo "=== fusion ${MODEL} ==="
    "${PYTHON}" -m project.fusion --config "${CONFIG}" "${EXTRA[@]}"
  fi
done
