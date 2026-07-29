#!/usr/bin/env bash
set -euo pipefail

: "${REMOTE_ROOT:=/scratch/${USER}/fapmatcher_3dmatch}"
: "${GMTRACKER_ROOT:=${REMOTE_ROOT}/GMTracker}"
: "${GEOTRANSFORMER_ROOT:=${REMOTE_ROOT}/external/GeoTransformer}"
: "${CONDA_ENV_NAME:=geotransformer38}"
: "${OUTPUT_ROOT:=${GMTRACKER_ROOT}/outputs/fgap_stage42b_linux_geotransformer_runtime_restore}"
LOG_DIR="${GMTRACKER_ROOT}/outputs/fgap_stage42_server_handoff_logs"
mkdir -p "${LOG_DIR}" "${OUTPUT_ROOT}"
LOG="${LOG_DIR}/03_install_geotransformer_and_build_ext.log"
exec > >(tee "${LOG}") 2>&1

echo "[stage42] GeoTransformer install/build check"
date
test -d "${GEOTRANSFORMER_ROOT}" || { echo "BLOCKED: GEOTRANSFORMER_ROOT missing: ${GEOTRANSFORMER_ROOT}. Clone/copy official GeoTransformer there."; exit 2; }
command -v nvcc >/dev/null 2>&1 || { echo "BLOCKED: nvcc missing. Load CUDA module before building geotransformer.ext."; exit 2; }
python - <<'PY'
import torch, sys
print("python", sys.version.split()[0])
print("torch", torch.__version__)
print("torch cuda", torch.cuda.is_available(), torch.version.cuda)
raise SystemExit(0 if torch.cuda.is_available() else 2)
PY
cd "${GEOTRANSFORMER_ROOT}"
if [ -f requirements.txt ]; then
  python -m pip install -r requirements.txt
fi
if [ -f setup.py ]; then
  python setup.py build_ext --inplace
else
  echo "BLOCKED: setup.py not found in ${GEOTRANSFORMER_ROOT}"
  exit 2
fi
python - <<'PY'
import geotransformer.ext as ext
print("OK: geotransformer.ext importable", ext)
PY

