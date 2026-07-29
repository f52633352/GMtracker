# Stage42 Server Handoff Package

- zip: `D:\coding\C\GMTracker\outputs\fgap_stage42_server_handoff_package\GMTracker_3DMatch_server_handoff.zip`
- included files: `29`
- protected source diff: `CLEAN`

## First Server Commands

Beginner guide inside the zip:

```bash
cat server_scripts/QUICK_START_BEGINNER.md
```

```bash
export REMOTE_ROOT="/scratch/$USER/fapmatcher_3dmatch"
export GMTRACKER_ROOT="$REMOTE_ROOT/GMTracker"
export GEOTRANSFORMER_ROOT="$REMOTE_ROOT/external/GeoTransformer"
export THREEDMATCH_ROOT="$GEOTRANSFORMER_ROOT/data/3DMatch"
export OUTPUT_ROOT="$GMTRACKER_ROOT/outputs/fgap_stage42b_linux_geotransformer_runtime_restore"
export CONDA_ENV_NAME="geotransformer38"
export CUDA_VISIBLE_DEVICES="0"
cd "$GMTRACKER_ROOT"
ls server_scripts
ls experiments/fgap_stage42_server_handoff
bash server_scripts/00_check_login_node.sh
bash server_scripts/01_check_gpu_and_modules.sh
bash server_scripts/02_create_conda_env_geotransformer38.sh
conda activate geotransformer38
bash server_scripts/03_install_geotransformer_and_build_ext.sh
bash server_scripts/04_check_3dmatch_layout.sh
```

If either `ls` check fails, run:

```bash
find "$REMOTE_ROOT" -maxdepth 4 -name "QUICK_START_BEGINNER.md"
```

Do not run the official baseline until the asset and environment audits pass.

Required server assets remain external to the zip: official GeoTransformer repo, official 3DMatch `.pth` layout, and `geotransformer-3dmatch.pth.tar`.
