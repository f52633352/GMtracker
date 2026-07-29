#!/usr/bin/env bash
set -euo pipefail

: "${REMOTE_ROOT:=/scratch/${USER}/fapmatcher_3dmatch}"
: "${GMTRACKER_ROOT:=${REMOTE_ROOT}/GMTracker}"
: "${OUTPUT_ROOT:=${GMTRACKER_ROOT}/outputs/fgap_stage42b_linux_geotransformer_runtime_restore}"
LOG_DIR="${GMTRACKER_ROOT}/outputs/fgap_stage42_server_handoff_logs"
mkdir -p "${LOG_DIR}" "${OUTPUT_ROOT}"
LOG="${LOG_DIR}/00_check_login_node.log"
exec > >(tee "${LOG}") 2>&1

echo "[stage42] login-node sanity check"
date
hostname
whoami
pwd
echo "REMOTE_ROOT=${REMOTE_ROOT}"
echo "GMTRACKER_ROOT=${GMTRACKER_ROOT}"
echo "OUTPUT_ROOT=${OUTPUT_ROOT}"
test -d "${GMTRACKER_ROOT}" || { echo "BLOCKED: GMTRACKER_ROOT missing: ${GMTRACKER_ROOT}"; exit 2; }
command -v python || { echo "BLOCKED: python missing"; exit 2; }
command -v bash || { echo "BLOCKED: bash missing"; exit 2; }
echo "OK: login-node checks completed."

