#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
log_root="${LOG_ROOT:-logs}/EvB-HVS"
resume_path="${RESUME_PATH:-}"
if [ -f "PretrainedModels/EvB-HVS/model_best.pth.tar" ]; then
  default_ckpt="PretrainedModels/EvB-HVS/model_best.pth.tar"
else
  default_ckpt="../PretrainedModels/EvB-HVS/model_best.pth.tar"
fi
mode="${1:-train}"
if [ "$#" -gt 0 ]; then shift; fi
case "$mode" in
  train)
    "${PYTHON_BIN:-python}" -m seeme.main \
      --yaml_file="options/evb_hvs.yaml" \
      --log_dir="$log_root" --alsologtostderr=True \
      --RESUME_PATH="$resume_path" --RESUME_SET_EPOCH=True \
      --TEST_ONLY=False --VISUALIZE=False "$@"
    ;;
  test|vis)
    visualize=False
    if [ "$mode" = vis ]; then visualize=True; fi
    "${PYTHON_BIN:-python}" -m seeme.main \
      --yaml_file="options/evb_hvs.yaml" \
      --log_dir="$log_root/$mode" --alsologtostderr=True \
      --RESUME_PATH="${resume_path:-$default_ckpt}" \
      --TEST_ONLY=True --VISUALIZE="$visualize" --VAL_BATCH_SIZE=1 "$@"
    ;;
  *) echo "Usage: bash options/evb_hvs.sh [train|test|vis]" >&2; exit 2 ;;
esac
