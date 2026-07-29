#!/usr/bin/env bash
set -euo pipefail

: "${REMOTE_ROOT:=/scratch/${USER}/fapmatcher_3dmatch}"
: "${GMTRACKER_ROOT:=${REMOTE_ROOT}/GMTracker}"
: "${GEOTRANSFORMER_ROOT:=${REMOTE_ROOT}/external/GeoTransformer}"
: "${OUTPUT_ROOT:=${GMTRACKER_ROOT}/outputs/fgap_stage42b_linux_geotransformer_runtime_restore}"
LOG_DIR="${GMTRACKER_ROOT}/outputs/fgap_stage42_server_handoff_logs"
mkdir -p "${LOG_DIR}" "${OUTPUT_ROOT}"
LOG="${LOG_DIR}/01_check_gpu_and_modules.log"
exec > >(tee "${LOG}") 2>&1

echo "[stage42] GPU/module audit"
date
if command -v module >/dev/null 2>&1; then
  module list || true
else
  echo "INFO: environment modules command not available."
fi
command -v nvidia-smi && nvidia-smi || echo "BLOCKED: nvidia-smi not found or GPU not visible."
command -v nvcc && nvcc --version || echo "BLOCKED: nvcc not found."
python "${GMTRACKER_ROOT}/experiments/fgap_stage42_server_handoff/server_env_audit.py" \
  --output_root "${OUTPUT_ROOT}" \
  --geotransformer_root "${GEOTRANSFORMER_ROOT}" || true

