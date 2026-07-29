#!/usr/bin/env bash
set -euo pipefail

: "${REMOTE_ROOT:=/scratch/${USER}/fapmatcher_3dmatch}"
: "${GMTRACKER_ROOT:=${REMOTE_ROOT}/GMTracker}"
: "${OUTPUT_ROOT:=${GMTRACKER_ROOT}/outputs/fgap_stage42b_linux_geotransformer_runtime_restore}"
LOG_DIR="${GMTRACKER_ROOT}/outputs/fgap_stage42_server_handoff_logs"
mkdir -p "${LOG_DIR}" "${OUTPUT_ROOT}"
LOG="${LOG_DIR}/06_run_fapmatcher_if_baseline_outputs_exist.log"
exec > >(tee "${LOG}") 2>&1

echo "[stage42] FAPMatcher official-output probe"
date
python "${GMTRACKER_ROOT}/experiments/fgap_stage42_server_handoff/run_fapmatcher_on_official_outputs_if_available.py" \
  --output_root "${OUTPUT_ROOT}" || true

