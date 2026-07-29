# Stage42 Server Handoff: Official-route GeoTransformer 3DMatch

This package helps a junior student run the official-compatible GeoTransformer 3DMatch route on a Linux GPU server.

It does not include datasets, checkpoints, credentials, `.git`, or large outputs. It also does not make the current Windows CPU-smoke 3DMatch result official.

Read `server_scripts/QUICK_START_BEGINNER.md` first if you are not comfortable with Linux servers.

## What This Package Can And Cannot Do

Can do:

- Check whether the server has CUDA, `nvcc`, Python, PyTorch, and `geotransformer.ext`.
- Check whether the official GeoTransformer 3DMatch data layout is present.
- Run the official GeoTransformer baseline only when prerequisites are ready.
- Package logs/results so they can be copied back to Windows.

Cannot do:

- Download full 3DMatch data for you.
- Provide the GeoTransformer checkpoint.
- Turn CPU-smoke results into official results.
- Treat `PIR_proxy` as exact PIR.
- Fabricate missing FMR/IR/RR/PIR metrics.

## Default Server Layout

Use these environment variables on the server:

```bash
export REMOTE_ROOT="/scratch/$USER/fapmatcher_3dmatch"
export GMTRACKER_ROOT="$REMOTE_ROOT/GMTracker"
export GEOTRANSFORMER_ROOT="$REMOTE_ROOT/external/GeoTransformer"
export THREEDMATCH_ROOT="$GEOTRANSFORMER_ROOT/data/3DMatch"
export OUTPUT_ROOT="$GMTRACKER_ROOT/outputs/fgap_stage42b_linux_geotransformer_runtime_restore"
export CONDA_ENV_NAME="geotransformer38"
export CUDA_VISIBLE_DEVICES="0"
```

## Upload And Unpack

From your local Windows machine, upload the handoff zip:

```powershell
scp D:\coding\C\GMTracker\outputs\fgap_stage42_server_handoff_package\GMTracker_3DMatch_server_handoff.zip USER@SERVER:/scratch/USER/
```

Replace `USER` and `SERVER` with your school account and server host.

After logging into the server:

```bash
export REMOTE_ROOT="/scratch/$USER/fapmatcher_3dmatch"
mkdir -p "$REMOTE_ROOT"
cd "$REMOTE_ROOT"
unzip /scratch/$USER/GMTracker_3DMatch_server_handoff.zip
cd "$REMOTE_ROOT/GMTracker"
```

If the zip unpacks files directly without creating `GMTracker`, create it first and unzip inside it:

```bash
mkdir -p "$REMOTE_ROOT/GMTracker"
cd "$REMOTE_ROOT/GMTracker"
unzip /scratch/$USER/GMTracker_3DMatch_server_handoff.zip
```

After unzipping, verify that you are in the correct folder:

```bash
ls server_scripts
ls experiments/fgap_stage42_server_handoff
```

If either `ls` command fails, find where the package landed:

```bash
find "$REMOTE_ROOT" -maxdepth 4 -name "QUICK_START_BEGINNER.md"
```

Then `cd` to the folder that contains `server_scripts`.

## GeoTransformer Repo Placement

Expected path:

```bash
$GEOTRANSFORMER_ROOT
```

Internet option:

```bash
mkdir -p "$REMOTE_ROOT/external"
cd "$REMOTE_ROOT/external"
git clone <OFFICIAL_GEOTRANSFORMER_REPO_URL> GeoTransformer
```

Manual upload option if the server has no internet:

```powershell
scp -r path\to\GeoTransformer USER@SERVER:/scratch/USER/fapmatcher_3dmatch/external/GeoTransformer
```

Then verify:

```bash
ls "$GEOTRANSFORMER_ROOT/experiments/geotransformer.3dmatch.stage4.gse.k3.max.oacl.stage2.sinkhorn"
```

## Checkpoint Placement

The pretrained checkpoint must be placed exactly here:

```bash
$GEOTRANSFORMER_ROOT/weights/geotransformer-3dmatch.pth.tar
```

Create the folder if needed:

```bash
mkdir -p "$GEOTRANSFORMER_ROOT/weights"
```

Do not put the checkpoint inside the handoff zip.

## Required Official 3DMatch Layout

Recovered local 3DMatch data from Windows is not enough. GeoTransformer official evaluation expects the official `.pth` layout:

```text
$GEOTRANSFORMER_ROOT/
  weights/
    geotransformer-3dmatch.pth.tar
  data/
    3DMatch/
      metadata/
        3DMatch.pkl or equivalent official metadata files
        3DLoMatch.pkl or equivalent official metadata files
      data/
        test/
          7-scenes-redkitchen/
            cloud_bin_0.pth
            cloud_bin_1.pth
            ...
          sun3d-home_at-home_at_scan1_2013_jan_1/
            cloud_bin_*.pth
          ...
```

The important audit value is:

```text
official_test_pth_count > 0
```

If `official_test_pth_count = 0`, stop. Do not run CPU-smoke as a fallback.

## Step-by-step Run Order And Success Criteria

Always run from:

```bash
cd "$GMTRACKER_ROOT"
```

### 00 Login Check

```bash
bash server_scripts/00_check_login_node.sh
```

Success criteria:

- Prints server name, user, paths.
- `GMTRACKER_ROOT` exists.
- Python and bash are found.

### 01 GPU And Module Check

```bash
bash server_scripts/01_check_gpu_and_modules.sh
```

Success criteria:

- `nvidia-smi` works on a GPU node.
- `nvcc --version` works after loading CUDA module if required.
- PyTorch CUDA is available.

Stop if CUDA is unavailable on the node where you plan to run the experiment.

### 02 Conda Env Creation

```bash
bash server_scripts/02_create_conda_env_geotransformer38.sh
conda activate geotransformer38
```

Success criteria:

- Conda env exists.
- `python --version` is Python 3.8 inside the env.

### 03 GeoTransformer Extension Build

```bash
bash server_scripts/03_install_geotransformer_and_build_ext.sh
```

Success criteria:

- `torch.cuda.is_available()` is true.
- `nvcc` is found.
- `python setup.py build_ext --inplace` finishes.
- `import geotransformer.ext` succeeds.

Stop if `geotransformer.ext` cannot import.

### 04 3DMatch Layout Check

```bash
bash server_scripts/04_check_3dmatch_layout.sh
```

Success criteria:

- Checkpoint exists.
- Official scripts exist.
- Metadata exists.
- `official_test_pth_count > 0`.

Stop if `official_test_pth_count = 0`.

### 05 Official Baseline

```bash
bash server_scripts/05_run_official_geotransformer_baseline.sh
```

Success criteria:

- Official `test.py` completes.
- Official `eval.py --method=lgr` completes.
- Logs contain FMR, IR, and RR.

Stop if FMR/IR/RR are not produced.

### 06 FAPMatcher Adapter Probe

```bash
bash server_scripts/06_run_fapmatcher_if_baseline_outputs_exist.sh
```

Success criteria:

- It either identifies official output files that can be adapted, or reports that the adapter needs verified key mapping.
- Do not fabricate FAPMatcher official metrics if the adapter is blocked.

### 07 Result Packaging

```bash
bash server_scripts/07_pack_results_for_windows.sh
```

Success criteria:

- Creates `$OUTPUT_ROOT/stage42b_server_results_for_windows.zip`.
- This zip should contain logs/reports, not datasets or checkpoints.

## Direct Bash vs Slurm

Use direct `bash` commands only on an interactive GPU node or a server where long GPU jobs are allowed in the shell.

Use Slurm if the school server requires queued GPU jobs:

```bash
sbatch server_scripts/run_stage42b_geotransformer_baseline.sbatch
```

Check job status:

```bash
squeue -u $USER
```

Inspect Slurm logs after the job starts or finishes:

```bash
ls -lh stage42b_3dmatch_*.out stage42b_3dmatch_*.err
tail -n 80 stage42b_3dmatch_*.out
tail -n 80 stage42b_3dmatch_*.err
```

If the job fails immediately, read the `.err` file first.

## Official Baseline Command

When prerequisites are ready, the baseline runner executes:

```bash
cd $GEOTRANSFORMER_ROOT/experiments/geotransformer.3dmatch.stage4.gse.k3.max.oacl.stage2.sinkhorn
CUDA_VISIBLE_DEVICES=0 python test.py --snapshot=../../weights/geotransformer-3dmatch.pth.tar --benchmark=3DMatch
CUDA_VISIBLE_DEVICES=0 python eval.py --benchmark=3DMatch --method=lgr
```

## Stop Rules

Stop and ask for help if any of these happen:

- CUDA is unavailable.
- `nvcc` is unavailable.
- `geotransformer.ext` cannot import.
- `official_test_pth_count = 0`.
- Checkpoint path does not exist.
- Baseline logs do not produce FMR/IR/RR.
- The script tries to use CPU-smoke as official.
- Any script asks for credentials, API keys, or private tokens.

## Final Report Template

Send this back after running:

```text
Server name:
GPU name:
CUDA visible: yes/no
nvcc available: yes/no
Torch version:
Torch CUDA available: yes/no
geotransformer.ext importable: yes/no
official_test_pth_count:
checkpoint path exists: yes/no
baseline ran: yes/no
FMR:
IR:
RR:
PIR exact available: yes/no
output zip path:
If failed, failed script number:
If failed, blocker message:
Relevant log paths:
```

## Safety Rules

- Do not use CPU-smoke results as official.
- Do not treat `PIR_proxy` as exact PIR.
- Do not run a fallback if prerequisites are missing.
- Do not include private keys, API keys, full datasets, checkpoints, or large outputs in result packages.
