# Beginner Quick Start

This is the shortest safe path. Copy commands one block at a time.

## 1. Upload The Zip From Windows

On Windows PowerShell:

```powershell
scp D:\coding\C\GMTracker\outputs\fgap_stage42_server_handoff_package\GMTracker_3DMatch_server_handoff.zip USER@SERVER:/scratch/USER/
```

Replace:

- `USER` with your school username.
- `SERVER` with the server login address.

## 2. Log Into The Server

```bash
ssh USER@SERVER
```

## 3. Create The Work Folder And Unzip

```bash
export REMOTE_ROOT="/scratch/$USER/fapmatcher_3dmatch"
mkdir -p "$REMOTE_ROOT/GMTracker"
cd "$REMOTE_ROOT/GMTracker"
unzip /scratch/$USER/GMTracker_3DMatch_server_handoff.zip
```

## 4. Export All Required Paths

```bash
export REMOTE_ROOT="/scratch/$USER/fapmatcher_3dmatch"
export GMTRACKER_ROOT="$REMOTE_ROOT/GMTracker"
export GEOTRANSFORMER_ROOT="$REMOTE_ROOT/external/GeoTransformer"
export THREEDMATCH_ROOT="$GEOTRANSFORMER_ROOT/data/3DMatch"
export OUTPUT_ROOT="$GMTRACKER_ROOT/outputs/fgap_stage42b_linux_geotransformer_runtime_restore"
export CONDA_ENV_NAME="geotransformer38"
export CUDA_VISIBLE_DEVICES="0"
cd "$GMTRACKER_ROOT"
```

Check that the unzip location is correct:

```bash
ls server_scripts
ls experiments/fgap_stage42_server_handoff
```

If either command fails, locate the quick-start file and move to the directory that contains `server_scripts`:

```bash
find "$REMOTE_ROOT" -maxdepth 4 -name "QUICK_START_BEGINNER.md"
```

## 5. Put GeoTransformer In The Right Place

If the server has internet:

```bash
mkdir -p "$REMOTE_ROOT/external"
cd "$REMOTE_ROOT/external"
git clone <OFFICIAL_GEOTRANSFORMER_REPO_URL> GeoTransformer
cd "$GMTRACKER_ROOT"
```

If the server has no internet, upload GeoTransformer from another machine:

```powershell
scp -r path\to\GeoTransformer USER@SERVER:/scratch/USER/fapmatcher_3dmatch/external/GeoTransformer
```

## 6. Put The Checkpoint In The Right Place

Expected checkpoint:

```text
$GEOTRANSFORMER_ROOT/weights/geotransformer-3dmatch.pth.tar
```

Create the folder:

```bash
mkdir -p "$GEOTRANSFORMER_ROOT/weights"
```

Upload the checkpoint manually if needed. Do not put it into this handoff zip.

## 7. Put Official 3DMatch Data In The Right Place

Required layout:

```text
$GEOTRANSFORMER_ROOT/data/3DMatch/
  metadata/
    official metadata files
  data/
    test/
      scene_name/
        cloud_bin_0.pth
        cloud_bin_1.pth
        ...
```

Recovered local Windows 3DMatch files are not enough unless they have this official `.pth` layout.

## 8. Run Checks First

```bash
bash server_scripts/00_check_login_node.sh
bash server_scripts/01_check_gpu_and_modules.sh
bash server_scripts/02_create_conda_env_geotransformer38.sh
conda activate geotransformer38
bash server_scripts/03_install_geotransformer_and_build_ext.sh
bash server_scripts/04_check_3dmatch_layout.sh
```

Stop if any check says `BLOCKED`.

## 9. Run Official Baseline Only After Checks Pass

Direct interactive GPU node:

```bash
bash server_scripts/05_run_official_geotransformer_baseline.sh
```

Slurm GPU queue:

```bash
sbatch server_scripts/run_stage42b_geotransformer_baseline.sbatch
squeue -u $USER
```

## 10. Pack Results

```bash
bash server_scripts/06_run_fapmatcher_if_baseline_outputs_exist.sh
bash server_scripts/07_pack_results_for_windows.sh
```

Copy this file back to Windows:

```text
$OUTPUT_ROOT/stage42b_server_results_for_windows.zip
```

## Stop Immediately If

- CUDA is unavailable.
- `nvcc` is unavailable.
- `geotransformer.ext` cannot import.
- `official_test_pth_count = 0`.
- FMR/IR/RR do not appear after the baseline.
