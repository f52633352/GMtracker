#!/usr/bin/env bash
#SBATCH --job-name=stage42b_3dmatch
#SBATCH --output=stage42b_3dmatch_%j.out
#SBATCH --error=stage42b_3dmatch_%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00

set -euo pipefail

: "${REMOTE_ROOT:=/scratch/${USER}/fapmatcher_3dmatch}"
: "${GMTRACKER_ROOT:=${REMOTE_ROOT}/GMTracker}"
: "${CONDA_ENV_NAME:=geotransformer38}"
: "${CUDA_VISIBLE_DEVICES:=0}"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV_NAME}"
bash "${GMTRACKER_ROOT}/server_scripts/01_check_gpu_and_modules.sh"
bash "${GMTRACKER_ROOT}/server_scripts/04_check_3dmatch_layout.sh"
bash "${GMTRACKER_ROOT}/server_scripts/05_run_official_geotransformer_baseline.sh"
bash "${GMTRACKER_ROOT}/server_scripts/06_run_fapmatcher_if_baseline_outputs_exist.sh"
bash "${GMTRACKER_ROOT}/server_scripts/07_pack_results_for_windows.sh"

