#!/usr/bin/env bash
set -euo pipefail

: "${REMOTE_ROOT:=/scratch/${USER}/fapmatcher_3dmatch}"
: "${GMTRACKER_ROOT:=${REMOTE_ROOT}/GMTracker}"
: "${CONDA_ENV_NAME:=geotransformer38}"
LOG_DIR="${GMTRACKER_ROOT}/outputs/fgap_stage42_server_handoff_logs"
mkdir -p "${LOG_DIR}"
LOG="${LOG_DIR}/02_create_conda_env_geotransformer38.log"
exec > >(tee "${LOG}") 2>&1

echo "[stage42] conda env create/check: ${CONDA_ENV_NAME}"
date
command -v conda >/dev/null 2>&1 || { echo "BLOCKED: conda not found. Load the cluster conda/anaconda module first."; exit 2; }
if conda env list | awk '{print $1}' | grep -qx "${CONDA_ENV_NAME}"; then
  echo "OK: conda env already exists: ${CONDA_ENV_NAME}"
else
  conda create -y -n "${CONDA_ENV_NAME}" python=3.8
fi
echo "Next: conda activate ${CONDA_ENV_NAME}"

