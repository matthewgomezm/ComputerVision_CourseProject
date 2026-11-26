#!/usr/bin/env bash
# Extract DID reconstruction features for every split x class.
# PROVENANCE: adapted from the official DID run/reconstruct_features.sbatch (commit 317b36f):
# same model/sampling flags and split x class loop, without Slurm.
#
# Output: $FEATURE_ROOT/{recons,recons2,dire,dire2,diffrecon}/<split>/<class>/
#   dire/      -> dataset_root for the first-order (DIRE) classifier
#   diffrecon/ -> dataset_root for the second-order (DIFF) classifier
#
# Example (LSUN-Bedroom, DiffusionForensics):
#   DATA_ROOT=data/lsun_bedroom FEATURE_ROOT=features/lsun_bedroom \
#   MODEL_PATH=models/lsun_bedroom.pt \
#   TEST_CLASSES="real adm ddpm iddpm pndm ldm sdv1_new sdv2 vqdiffusion" \
#   scripts/extract_features.sh
#
# Re-running is safe: already-finished images are skipped.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-${ROOT}/env/bin/python}"
DATA_ROOT="${DATA_ROOT:?set DATA_ROOT}"
FEATURE_ROOT="${FEATURE_ROOT:?set FEATURE_ROOT}"
MODEL_PATH="${MODEL_PATH:-${ROOT}/models/lsun_bedroom.pt}"
BATCH="${BATCH:-32}"
TIMESTEPS="${TIMESTEPS:-ddim20}"
USE_DDIM="${USE_DDIM:-True}"
SAVE_RECONS="${SAVE_RECONS:-True}"
FORCE_PNG="${FORCE_PNG:-False}"
SPLITS_STR="${SPLITS:-train val test}"
read -r -a SPLITS <<< "${SPLITS_STR}"
read -r -a TRAIN_CLASSES <<< "${TRAIN_CLASSES:-real adm}"
read -r -a VAL_CLASSES <<< "${VAL_CLASSES:-real adm}"
read -r -a TEST_CLASSES <<< "${TEST_CLASSES:-real adm}"

[[ -f "${MODEL_PATH}" ]] || { echo "[ERROR] MODEL_PATH not found: ${MODEL_PATH} (run scripts/download_checkpoints.sh)"; exit 1; }

cd "${ROOT}"
for SPLIT in "${SPLITS[@]}"; do
  case "${SPLIT}" in
    train) CLASSES=("${TRAIN_CLASSES[@]}") ;;
    val)   CLASSES=("${VAL_CLASSES[@]}") ;;
    *)     CLASSES=("${TEST_CLASSES[@]}") ;;
  esac
  for CLASS_NAME in "${CLASSES[@]}"; do
    IMG_DIR="${DATA_ROOT}/${SPLIT}/${CLASS_NAME}"
    if [[ ! -d "${IMG_DIR}" ]]; then
      echo "[WARN] missing ${IMG_DIR}, skipping"
      continue
    fi
    echo "=== ${SPLIT}/${CLASS_NAME} ==="
    "${PYTHON}" -m project.reconstruct \
      --images_dir "${IMG_DIR}" \
      --output_root "${FEATURE_ROOT}" \
      --split_class "${SPLIT}/${CLASS_NAME}" \
      --model_path "${MODEL_PATH}" \
      --image_size 256 \
      --num_channels 256 \
      --num_res_blocks 2 \
      --channel_mult "1,1,2,2,4,4" \
      --attention_resolutions "32,16,8" \
      --num_heads -1 \
      --num_head_channels 64 \
      --resblock_updown True \
      --use_scale_shift_norm True \
      --learn_sigma True \
      --class_cond False \
      --clip_denoised True \
      --use_ddim "${USE_DDIM}" \
      --timestep_respacing "${TIMESTEPS}" \
      --batch_size "${BATCH}" \
      --use_fp16 True \
      --use_checkpoint False \
      --vis_mode fixed \
      --save_recons "${SAVE_RECONS}" \
      --force_png "${FORCE_PNG}" \
      --wandb_group "${WANDB_GROUP:-$(basename "${FEATURE_ROOT}")}"
  done
done
echo "features: ${FEATURE_ROOT}/{dire,diffrecon}/<split>/<class>"
