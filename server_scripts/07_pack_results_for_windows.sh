#!/usr/bin/env bash
set -euo pipefail

: "${REMOTE_ROOT:=/scratch/${USER}/fapmatcher_3dmatch}"
: "${GMTRACKER_ROOT:=${REMOTE_ROOT}/GMTracker}"
: "${OUTPUT_ROOT:=${GMTRACKER_ROOT}/outputs/fgap_stage42b_linux_geotransformer_runtime_restore}"
LOG_DIR="${GMTRACKER_ROOT}/outputs/fgap_stage42_server_handoff_logs"
mkdir -p "${LOG_DIR}" "${OUTPUT_ROOT}"
LOG="${LOG_DIR}/07_pack_results_for_windows.log"
exec > >(tee "${LOG}") 2>&1

echo "[stage42] pack server results"
date
python "${GMTRACKER_ROOT}/experiments/fgap_stage42_server_handoff/export_stage42_server_results.py" \
  --output_root "${OUTPUT_ROOT}" \
  --export_path "${OUTPUT_ROOT}/stage42b_server_results_for_windows.zip"
echo "Copy this back to Windows: ${OUTPUT_ROOT}/stage42b_server_results_for_windows.zip"

