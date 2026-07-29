#!/usr/bin/env bash
set -euo pipefail

: "${REMOTE_ROOT:=/scratch/${USER}/fapmatcher_3dmatch}"
: "${GMTRACKER_ROOT:=${REMOTE_ROOT}/GMTracker}"
: "${GEOTRANSFORMER_ROOT:=${REMOTE_ROOT}/external/GeoTransformer}"
: "${THREEDMATCH_ROOT:=${GEOTRANSFORMER_ROOT}/data/3DMatch}"
: "${OUTPUT_ROOT:=${GMTRACKER_ROOT}/outputs/fgap_stage42b_linux_geotransformer_runtime_restore}"
LOG_DIR="${GMTRACKER_ROOT}/outputs/fgap_stage42_server_handoff_logs"
mkdir -p "${LOG_DIR}" "${OUTPUT_ROOT}"
LOG="${LOG_DIR}/04_check_3dmatch_layout.log"
exec > >(tee "${LOG}") 2>&1

echo "[stage42] official 3DMatch layout check"
date
python "${GMTRACKER_ROOT}/experiments/fgap_stage42_server_handoff/server_asset_audit.py" \
  --output_root "${OUTPUT_ROOT}" \
  --geotransformer_root "${GEOTRANSFORMER_ROOT}" \
  --threedmatch_root "${THREEDMATCH_ROOT}"

