# Experiment Execution Log

本文件記錄可重現指令、執行結果、錯誤、修正方式與各階段驗收狀態。正式實驗規格以 `docs/protocol.md` 為準，工作順序以 `docs/task_execution_plan.md` 為準。

## Run Conventions

- 工作目錄：

  ```text
  C:\Users\User\Desktop\BK\114_2_courses\Multimedia Information Learning and Security\final
  ```

- Conda environment：

  ```text
  defense-leakage
  ```

- 建議透過 `conda run -n defense-leakage <command>` 執行，以避免未初始化 shell 或錯誤 Python launcher 影響結果。
- 每次正式 run 應補記 timestamp、git commit、config hash、random seed、hardware 與 runtime。

## Phase 0: Environment Setup

### Revised Environment Strategy (2026-06-15)

The previous Python 3.10 / manually selected PyTorch build strategy is
deprecated. Its errors remain below as historical troubleshooting evidence,
but it must not be used to recreate the environment.

The authoritative setup is now the GenD author's documented full environment:

```text
Reference repository: ref/GenD
Reference commit: 387a42266dd385fbe8f7626c5d3aa03eea3bfaab
Python: 3.12
Installer: uv
Core requirements: ref/GenD/requirements.txt
Project additions: requirements-project.txt
```

Rebuild commands:

```powershell
conda create -n defense-leakage -c conda-forge python=3.12 uv -y
conda run -n defense-leakage uv pip install -r requirements-project.txt
conda run -n defense-leakage python scripts/00_check_environment.py
```

Hugging Face model smoke test:

```powershell
conda run -n defense-leakage python scripts/00_check_environment.py `
  --check-gend-model `
  --image "<path-to-existing-face-crop>"
```

The user confirmed that the old `defense-leakage` environment was removed
before this rebuild.

### Error 006: `uv` Missing from Active Conda Channels

Date: 2026-06-15

Command:

```powershell
conda create -n defense-leakage python=3.12 uv -y
```

Result:

```text
Exit code: 1
PackagesNotFoundError: uv
Current channels: defaults
```

Diagnosis:

```text
The GenD README assumes a Conda configuration where `uv` is available.
This machine's active command-level channel set contained only `defaults`,
while `uv` is available from conda-forge.
```

Resolution:

```powershell
conda create -n defense-leakage -c conda-forge python=3.12 uv -y
```

No partial `defense-leakage` environment was created by the failed command.

### GenD Full Requirements Installation

Commands:

```powershell
conda create -n defense-leakage -c conda-forge python=3.12 uv -y
conda run -n defense-leakage uv pip install -r requirements-project.txt
```

Result:

```text
Conda environment creation exit code: 0
Python: 3.12.13
uv: 0.11.21
Requirements installation exit code: 0
Installed packages: 143
```

Non-fatal installation warnings:

```text
uv reported an empty/invalid SSL_CERT_DIR.
uv normalized invalid legacy version specifiers in transitive metadata.
No package installation failed.
```

### Error 007: Official Version Pins Resolved to CPU-only PyTorch on Windows

Validation command:

```powershell
conda run -n defense-leakage python scripts/00_check_environment.py
```

Observed result:

```text
Python 3.12: pass
GenD local class import: pass
torch: 2.8.0+cpu
torchvision: 0.23.0+cpu
torch.cuda.is_available(): false
```

Diagnosis:

```text
The GenD requirements pin versions but do not select a PyTorch CUDA wheel
index. On this Windows environment, uv resolved CPU-only PyPI wheels.
```

Initial resolution:

```text
Keep the author's public versions and explicitly select official cu128 local
builds in requirements-project.txt:

torch==2.8.0+cu128
torchvision==0.23.0+cu128
torchaudio==2.8.0+cu128
```

Final CUDA wheel decision:

```text
The project owner selected CUDA 12.6 wheels for the NVIDIA GeForce RTX 2080 Ti.
The author-level versions remain unchanged:

torch==2.8.0+cu126
torchvision==0.23.0+cu126
torchaudio==2.8.0+cu126
index: https://download.pytorch.org/whl/cu126
```

### Error 008: UMAP/Numba Cache Location Unavailable

Observed result:

```text
Importing umap raised:
RuntimeError: cannot cache function 'rdist': no locator available
```

Diagnosis:

```text
Numba attempted to create function caches next to packages in the Conda
environment. The managed execution sandbox has read-only access there.
```

Resolution:

```text
Set NUMBA_CACHE_DIR to the writable project path:
outputs/cache/numba
```

### Error 009: Global uv Cache Was Not Writable

Command:

```powershell
conda run -n defense-leakage uv pip freeze
```

Result:

```text
uv could not initialize:
C:\Users\User\AppData\Local\uv\cache
OS error 5: access denied
```

Resolution:

```powershell
$env:UV_CACHE_DIR = "outputs/cache/uv"
conda run -n defense-leakage uv pip ...
```

All reproducible project uv commands must use the workspace-local cache.

### CUDA 12.6 PyTorch Installation

Command:

```powershell
$env:UV_CACHE_DIR = "outputs/cache/uv"
conda run -n defense-leakage uv pip install --reinstall `
  --index-url https://download.pytorch.org/whl/cu126 `
  torch==2.8.0+cu126 `
  torchvision==0.23.0+cu126 `
  torchaudio==2.8.0+cu126
```

Result:

```text
Exit code: 0
torch: 2.8.0+cu126
torchvision: 0.23.0+cu126
torchaudio: 2.8.0+cu126
Downloaded torch wheel size: approximately 2.7 GiB
```

### Error 010: Concurrent `conda run` Collision Reproduced

`pip check`, `pip freeze`, and report inspection were launched in parallel.
The `pip check` process failed to activate because another `conda run` held
the shared temporary activation file. This confirms Error 002.

Resolution:

```text
Never run `conda run` commands concurrently on this machine.
Use sequential commands or directly call the environment Python executable.
```

### Error 011: CUDA Wheel Reinstall Upgraded NumPy and Pillow

Command:

```powershell
C:\Users\User\miniconda3\envs\defense-leakage\python.exe -m pip check
```

Result:

```text
gradio 5.49.1 requires pillow<12.0, but pillow 12.2.0 was installed.
opencv-python-headless 4.12.0.88 requires numpy<2.3.0, but numpy 2.4.4 was installed.
```

Resolution:

```text
Pin and restore the versions selected during the successful full GenD
requirements installation:

numpy==2.2.6
pillow==11.3.0
```

Repair result:

```text
NumPy restored to 2.2.6.
Pillow restored to 11.3.0.
python -m pip check: No broken requirements found.
```

### GenD Environment and Model Validation

Base validation command:

```powershell
$env:NUMBA_CACHE_DIR = "outputs/cache/numba"
conda run -n defense-leakage python scripts/00_check_environment.py
```

Model validation command:

```powershell
$env:NUMBA_CACHE_DIR = "outputs/cache/numba"
conda run -n defense-leakage python scripts/00_check_environment.py `
  --check-gend-model `
  --image "C:\Users\User\Desktop\BK\datasets\FFpp\FFpp_Faces\manipulated_sequences\Deepfakes\c23\videos\000_003\frame_000001.jpg"
```

Result:

```text
Overall status: pass
Python: 3.12.13
torch: 2.8.0+cu126
torchvision: 0.23.0+cu126
transformers: 4.56.2
CUDA available: true
CUDA runtime: 12.6
cuDNN: 91002
GPU: NVIDIA GeForce RTX 2080 Ti
GenD import: pass
Model: yermandy/GenD_CLIP_L_14
Device: cuda
Input shape: [1, 3, 224, 224]
Feature shape: [1, 1024]
Logits shape: [1, 2]
Probabilities: [0.0335918739, 0.9664081335]
Normalized embedding norm: 1.0
```

Generated report:

```text
outputs/metadata/environment_report.json
```

### Error 012: Cached Hugging Face Load Still Attempted Network HEAD Requests

After the first successful model download, a non-escalated rerun attempted
multiple Hugging Face HEAD requests. Network access was denied, but the model
eventually loaded from the local cache and the smoke test passed.

Resolution:

```powershell
conda run -n defense-leakage python scripts/00_check_environment.py `
  --check-gend-model `
  --offline `
  --image "<face-crop-path>"
```

`--offline` sets `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`.

Offline validation result:

```text
Exit code: 0
offline_mode: true
overall status: pass
No Hugging Face network retry was required.
```

### Initial System Audit

Date: 2026-06-14

Commands:

```powershell
conda --version
conda env list
conda info --json
python --version
Get-Command python -All
nvidia-smi
git status --short
git rev-parse HEAD
git branch --show-current
Get-ChildItem -LiteralPath "C:\Users\User\Desktop\BK\datasets"
```

Observed environment:

```text
Conda: 25.9.1
Conda root: C:\Users\User\miniconda3
Git branch: main
Git commit: 681a1ee33e293a5e09730bbb230a4e4ddacdbf16
GPU: NVIDIA GeForce RTX 2080 Ti
GPU memory: 11264 MiB
NVIDIA driver: 591.86
nvidia-smi reported CUDA compatibility: 13.1
Installed CUDA toolkit path: C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8
Dataset root: C:\Users\User\Desktop\BK\datasets
Detected datasets: FFpp, celeb-df-v2
```

### Error 001: Direct `python` Command Failed

Command:

```powershell
python --version
```

Result:

```text
Exit code: 1
'python.exe' could not run because the specified logon session does not exist.
PowerShell error: ResourceUnavailable / NativeCommandFailed
```

Diagnosis:

```text
Get-Command python -All showed WindowsApps\python.exe before the Miniconda
python executable. The direct command therefore did not provide a reliable
project runtime.
```

Resolution:

```text
Create the isolated `defense-leakage` Conda environment and run project Python
commands through:

conda run -n defense-leakage python ...
```

Status: Mitigation defined; environment creation and validation pending.

### Environment Creation

Command:

```powershell
conda env create -f environment.yml
```

Result:

```text
Exit code: 0
Environment created at:
C:\Users\User\miniconda3\envs\defense-leakage
Initial resolved Python: 3.10.20
Initial resolved PyTorch: 2.2.2 with CUDA 12.1 runtime
```

### Error 002: Concurrent `conda run` Temporary-file Collision

Commands were initially launched in parallel:

```powershell
conda run -n defense-leakage python scripts/00_check_environment.py
conda run -n defense-leakage python --version
conda list -n defense-leakage --explicit
```

Result:

```text
The environment check failed while another `conda run` succeeded.
Conda reported that its temporary activation file was locked or missing.
```

Diagnosis:

```text
Concurrent `conda run` calls on Windows can contend for Conda temporary
activation files.
```

Resolution:

```text
Run Conda commands sequentially. For automated validation, directly invoke:

C:\Users\User\miniconda3\envs\defense-leakage\python.exe
```

### Error 003: Initial PyTorch DLL Load Failure

Validation command:

```powershell
& "C:\Users\User\miniconda3\envs\defense-leakage\python.exe" scripts\00_check_environment.py
```

Result:

```text
torch and torchvision failed to import.
OSError [WinError 182] while loading torch\lib\fbgemm.dll.
cv2, sklearn, PIL and yaml imported successfully.
```

Investigation:

```text
The newly resolved Conda PyTorch 2.2.2 build failed on this Windows runtime.
Two existing local environments were checked:

effort: torch 2.7.1+cu118, CUDA available = True
cd131:  torch 2.10.0+cu128, CUDA available = True
```

Resolution:

```text
Pin the project to the locally verified and more conservative GenD-compatible
wheel set:

torch==2.7.1+cu118
torchvision==0.22.1+cu118
torchaudio==2.7.1+cu118
```

`environment.yml` was updated to install these wheels from the official
PyTorch cu118 index. Repair and re-validation are pending.

### PyTorch Repair Result

Command:

```powershell
& "C:\Users\User\miniconda3\envs\defense-leakage\python.exe" -m pip install `
  --force-reinstall `
  --extra-index-url https://download.pytorch.org/whl/cu118 `
  torch==2.7.1+cu118 `
  torchvision==0.22.1+cu118 `
  torchaudio==2.7.1+cu118
```

Result:

```text
Exit code: 0
torch: 2.7.1+cu118
torchvision: 0.22.1+cu118
torchaudio: 2.7.1+cu118
CUDA available: True
CUDA runtime reported by PyTorch: 11.8
Detected GPU: NVIDIA GeForce RTX 2080 Ti
Compute capability: 7.5
```

### Error 004: Conda OpenCV DLL/OpenCL Failure

Commands:

```powershell
& "C:\Users\User\miniconda3\envs\defense-leakage\python.exe" scripts\00_check_environment.py
conda run -n defense-leakage python scripts/00_check_environment.py
```

Result:

```text
PyTorch and CUDA validation passed.
`import cv2` failed with a DLL load error.
`conda run` also reported a failing OpenCL vendor temporary-file operation.
```

Diagnosis:

```text
The Conda OpenCV build pulled Qt/OpenCL runtime dependencies that are not
required by this headless experiment pipeline and are unstable in the current
Windows environment.
```

Resolution:

```text
Replace the Conda OpenCV package with:

opencv-python-headless==4.11.0.86
```

This retains image/video processing APIs without GUI, Qt or display
dependencies. Repair and re-validation are pending.

### Environment Specification

File:

```text
environment.yml
```

Create/update command:

```powershell
conda env create -f environment.yml
```

If the environment already exists:

```powershell
conda env update -n defense-leakage -f environment.yml --prune
```

Validation command:

```powershell
conda run -n defense-leakage python scripts/00_check_environment.py
```

Expected report:

```text
outputs/metadata/environment_report.json
```

### Phase 0 Acceptance

- [x] Python 3.12 environment created.
- [x] Required dependencies import successfully.
- [x] PyTorch CUDA availability recorded.
- [x] YAML config parsing succeeds.
- [x] Local GenD import and HF model inference succeed.
- [x] `outputs/metadata/environment_report.json` generated.

## Phase Status

| Phase | Status | Notes |
|---|---|---|
| Phase 0 | Completed (Pass) | GenD Python 3.12 + cu126 environment and model smoke test passed |
| Phase 1 | Completed (Pass) | Scaffold, shared CLI utilities, and 9/9 dry-run checks passed |
| Phase 2 | Completed (Pass) | Six protocol configs and stage-specific validation passed |
| Phase 3 | Completed (Pass) | Main 16-frame splits passed all Step 1 checks |
| Phase 4 | Completed (Pass) | Full GenD inference passed Step 2 checks |
| Phase 5 | Completed (Pass) | K=5 V_MVP extraction passed Step 3 checks |
| Phase 6 | Completed (Pass) | MLP AUC and clean-real CAR passed Step 4 |
| Phase 7 | Completed (Pass) | 300-sample A1 passed Step 5 with official-preprocess reevaluation |
| Phase 8 | Completed (Pass; strong success not met) | Full FAR reduction passed; clean accuracy drop remains high |
| Phase 9 | Completed (Pass) | 300-sample EOT evaluation completed; no adaptive robustness claim made |
| Phase 10 | Completed (Pass) | Validation-only thresholds and sensitivity analysis completed |
| Phase 11 | Completed (Pass) | Eight nonblank figures and generated result tables verified |
| Phase 12 | Completed (Pass) | 9/9 acceptance checks, artifact contracts, config traceability, and MVP checklist passed |

## Phase 1: Project Scaffold

Date: 2026-06-15

Created components:

```text
README.md
.gitignore
src/{datasets,detectors,monitors,attacks,defenses,quality,eval,utils}
scripts/01_prepare_data.py
scripts/02_run_gend_detector.py
scripts/03_extract_monitor_features.py
scripts/04_train_monitor.py
scripts/05_attack_static_monitor.py
scripts/06_eval_dynamic_defense.py
scripts/07_attack_eot.py
scripts/08_quality_filtered_eval.py
scripts/09_make_figures.py
outputs/{metadata,splits,detector_outputs,checkpoints,features,metrics,attacks,figures}
reports/result_tables.md
reports/paper_outline.md
```

Shared utilities:

```text
YAML loading and validation
project-root-relative paths
random seed initialization
consistent console logging
stable config hashing
git/Python/command run metadata
JSON metadata writing
```

Verification commands:

```powershell
$py = "C:\Users\User\miniconda3\envs\defense-leakage\python.exe"
$files = @((Get-ChildItem src -Recurse -Filter *.py).FullName) +
         @((Get-ChildItem scripts -Filter *.py).FullName)
& $py -m py_compile $files

Get-ChildItem scripts -Filter "0[1-9]_*.py" |
  ForEach-Object { & $py $_.FullName --help }

Get-ChildItem scripts -Filter "0[1-9]_*.py" |
  ForEach-Object {
    & $py $_.FullName --config environment.yml --dry-run
  }

& $py scripts\09_make_figures.py `
  --config environment.yml `
  --metrics-root outputs\metrics `
  --dry-run `
  --metadata-output outputs\metadata\phase1_scaffold_dry_run.json
```

Negative-path checks:

```text
Missing config exits non-zero with an explicit path error.
Execution without --dry-run exits 2 with an explicit "not implemented yet"
message. Skeleton scripts cannot silently report successful execution.
```

Result:

```text
Python compilation: pass
9/9 --help checks: pass
9/9 config dry runs: pass
Metadata output check: pass
Missing-config error check: pass
Not-implemented execution error check: pass
Phase 1 status: Completed (Pass)
```

Generated dry-run evidence:

```text
outputs/metadata/phase1_scaffold_dry_run.json
```

## Phase 2: Config Authoring

Date: 2026-06-15

Created:

```text
configs/dataset.yaml
configs/detector_gend.yaml
configs/monitor.yaml
configs/attack.yaml
configs/defense.yaml
configs/quality_filter.yaml
src/utils/config_validation.py
```

Fixed protocol settings:

```text
dataset_root = C:/Users/User/Desktop/BK/datasets
pilot/main/sensitivity frames per video = 8/16/32
tau_f = 0.5
K_views = 5
GenD = yermandy/GenD_CLIP_L_14
static PGD epsilon = 4/255, steps = 20
lambda_real_preserve = 1.0, lambda_l2 = 0.0
EOT samples per step = 3
JPEG excluded from the main EOT objective
quality thresholds fitted from validation clean-real percentiles
```

Verification commands:

```powershell
$py = "C:\Users\User\miniconda3\envs\defense-leakage\python.exe"
& $py -m py_compile src\utils\config_validation.py src\utils\cli.py
& $py scripts\01_prepare_data.py --config configs\dataset.yaml --dry-run
& $py scripts\02_run_gend_detector.py --config configs\detector_gend.yaml --dry-run
& $py scripts\03_extract_monitor_features.py --config configs\monitor.yaml --dry-run
& $py scripts\04_train_monitor.py --config configs\monitor.yaml --dry-run
& $py scripts\05_attack_static_monitor.py --config configs\attack.yaml --dry-run
& $py scripts\06_eval_dynamic_defense.py --config configs\defense.yaml --dry-run
& $py scripts\07_attack_eot.py --config configs\attack.yaml --dry-run
& $py scripts\08_quality_filtered_eval.py --config configs\quality_filter.yaml --dry-run
```

Negative-path validation:

```text
Missing required field: rejected with field name.
Missing dataset path: rejected with resolved path.
Out-of-range epsilon: rejected with numeric bound.
```

Result:

```text
Python compilation: pass
8/8 stage/config dry runs: pass
Required-field validation: pass
Path validation: pass
Numeric-range validation: pass
Config hash metadata: pass
Phase 2 status: Completed (Pass)
```

Generated dry-run evidence:

```text
outputs/metadata/phase2_detector_config_dry_run.json
```

## Phase 3: Dataset Audit and Split

Date: 2026-06-15

Implementation:

```text
src/datasets/prepare.py
scripts/01_prepare_data.py
weights/models/buffalo_l/det_10g.onnx
```

The FF++ split groups each manipulated pair with both source originals by
connected component before assigning train/val/test. This is stricter than
checking only the rendered video name and prevents source-identity leakage.
Records with fewer than the requested frame count are excluded before class
balancing.

Celeb-DF-v2 uses the official test list. The official labels are converted
from `1 = real, 0 = fake` to this project's `0 = real, 1 = fake` convention,
then deterministically balanced. GenD's RetinaFace implementation and
five-point alignment create the missing face crops.

### Error 013: Celeb-DF Official Label Polarity Reversed in First Pilot

Observed:

```text
YouTube-real/00170.mp4 was emitted with label_name=fake.
```

Diagnosis:

```text
Celeb-DF List_of_testing_videos.txt uses 1=real and 0=fake, while this
project uses 0=real and 1=fake.
```

Resolution:

```text
Added an explicit polarity conversion and a directory/label consistency
check. The corrected pilot produced equal real/fake samples.
```

### Error 014: Some Videos Initially Had Fewer Than 16 Samples

Observed:

```text
Five FF++ videos contained fewer than 16 existing crops.
Three selected Celeb-DF frames had no detected face.
```

Resolution:

```text
FF++ records with fewer than 16 crops are excluded before balancing.
Celeb-DF uses additional uniformly spaced fallback candidates until each
selected video has exactly 16 successful aligned crops.
```

Main command:

```powershell
$py = "C:\Users\User\miniconda3\envs\defense-leakage\python.exe"
& $py scripts\01_prepare_data.py `
  --config configs\dataset.yaml `
  --mode main `
  --metadata-output outputs\metadata\phase3_main_run.json
```

Main output summary:

```text
Total samples: 37,632
Total selected videos: 2,352
train: 22,368 samples / 1,398 videos
val: 3,200 samples / 200 videos
test: 6,368 samples / 398 videos
cross_dataset_test + monitor OOD: 5,696 samples / 356 videos
Frames per selected video: exactly 16
Class ratio in every split: 50/50
Missing face paths: 0
Image decode failures: 0
train/val/test video overlap: 0
train/val/test source-group overlap: 0
Duplicate sample IDs: 0
```

RetinaFace model evidence:

```text
Path: weights/models/buffalo_l/det_10g.onnx
SHA256: 5838F7FE053675B1C7A08B633DF49E7AF5495CEE0493C7DCF6697200B85B5B91
```

Result:

```text
Per-step Acceptance Checklist Step 1: Pass
Phase 3 status: Completed (Pass)
```

## Phase 4: GenD Detector Inference

Date: 2026-06-15

Implementation:

```text
src/detectors/gend.py
scripts/02_run_gend_detector.py
```

The wrapper loads the verified local GenD class, uses the official
`model.feature_extractor.preprocess`, extracts backbone features directly,
normalizes them to unit L2 norm, and obtains logits from the official head.

### Error 015: First Capped Pilot Contained Only One Class

Observed:

```text
--max-samples 64 selected the first 64 CSV rows, all of which were fake.
ROC AUC was undefined and serialized as NaN.
```

Resolution:

```text
Capped pilot runs now select deterministically by class. AUC is serialized
as null when a caller intentionally supplies a one-class manifest.
```

Balanced 64-sample pilot:

```text
AUC: 0.985352
Accuracy: 0.984375
Mean embedding norm: 1.0
Finite logits/probabilities/embeddings: true
```

Main command:

```powershell
$py = "C:\Users\User\miniconda3\envs\defense-leakage\python.exe"
& $py scripts\02_run_gend_detector.py `
  --config configs\detector_gend.yaml `
  --offline `
  --metadata-output outputs\metadata\phase4_main_run.json
```

Main results:

```text
train: n=22,368, AUC=0.972071, accuracy=0.905803
val: n=3,200, AUC=0.952525, accuracy=0.889062
test: n=6,368, AUC=0.967336, accuracy=0.905465
cross_dataset_test: n=4,544, AUC=0.881580 (final non-overlap subset)
Total runtime: 795.88 seconds
GPU: NVIDIA GeForce RTX 2080 Ti
```

Verification:

```text
12 required .pt files exist.
Every output sample count equals its input manifest.
CSV and .pt sample_id ordering matches exactly.
Logits, p_fake, and embeddings contain no NaN or Inf.
All p_fake values are within [0, 1].
Mean embedding norm is 1.0 for every split.
In-domain test AUC 0.967336 >= 0.80.
```

Result:

```text
Per-step Acceptance Checklist Step 2: Pass
Phase 4 status: Completed (Pass)
```

## Cross-dataset Non-overlap Amendment

Date: 2026-06-15

Before monitor training, the balanced Celeb-DF-v2 pool was partitioned at
video level into disjoint sets:

```text
cross_dataset_test: 4,544 samples / 284 videos
cross_dataset_monitor_ood: 1,152 samples / 72 videos
Class balance: 50/50 in both sets
Sample overlap: 0
Video overlap: 0
```

The detector and feature tensors were synchronized without rerunning GenD:

```powershell
$py = "C:\Users\User\miniconda3\envs\defense-leakage\python.exe"
& $py scripts\10_sync_cross_partition.py --dry-run
& $py scripts\10_sync_cross_partition.py
```

This enforces Appendix A4.4: monitor-training OOD samples do not overlap the
final cross-dataset test set.

## Phase 5: Monitor Feature Extraction

Date: 2026-06-15

Implementation:

```text
src/monitors/features.py
scripts/03_extract_monitor_features.py
```

Fixed K=5 views:

```text
identity
resize-restore, scale=0.9
center-crop-restore, ratio=0.95
Gaussian blur, sigma=0.3
brightness, factor=0.95
```

JPEG is intentionally excluded from the static monitor feature path and
remains part of the dynamic defense configuration.

Main command:

```powershell
$py = "C:\Users\User\miniconda3\envs\defense-leakage\python.exe"
& $py scripts\03_extract_monitor_features.py `
  --config configs\monitor.yaml `
  --offline `
  --metadata-output outputs\metadata\phase5_main_run.json
```

Main results:

```text
Total original samples: 37,632
Additional transformed forwards: 150,528
Feature dimension: 10
K_views: 5
Multi-view completion rate: 100%
NaN/Inf count: 0
Total runtime: 3,268.14 seconds
```

Centroid provenance:

```text
fit_split: train
fit_sample_count: 22,368
mu_real norm: 1.0
mu_fake norm: 1.0
test samples used: false
train sample-ID hash matches Phase 4 train outputs: true
```

Verification:

```text
All feature files align exactly with their detector sample IDs.
Every V_MVP tensor has shape [N, 10].
feature_names has the required fixed order and length 10.
Every multi-view tensor has shape [N, 5].
All feature values are finite.
```

Result:

```text
Per-step Acceptance Checklist Step 3: Pass
Phase 5 status: Completed (Pass)
```

## Phase 6: Reliability Monitor Training

Date: 2026-06-15

Implementation:

```text
src/monitors/models.py
src/monitors/training.py
scripts/04_train_monitor.py
```

Label pools:

```text
train: 14,468 = 7,234 reliable + 7,234 suspicious
val: 2,306 = 1,153 reliable + 1,153 suspicious
test: 3,624 = 1,812 reliable + 1,812 suspicious
cross OOD train/val samples: 928/224
cross OOD overlap with final cross test: 0
```

Suspicious-source priority:

```text
misclassified
same-split corruption instability
bottom-10% detector margin
cross-dataset OOD
```

### Error 016: MLP Probability Saturation During Threshold Calibration

Observed:

```text
Float32 and float64 softmax scores saturated at exactly 1.0 for extreme
positive monitor logits. The only CAR-compliant threshold was greater than
1, producing zero unreliable recall.
```

An initial temperature-fitting attempt also failed because logits created
under `torch.inference_mode()` cannot participate in the LBFGS temperature
gradient graph.

Resolution:

```text
1. Create detached logits under torch.no_grad().
2. Fit validation temperature scaling.
3. Apply a monotonic numerical-resolution floor so max |logit margin| / T
   is no greater than 30.
4. Save the resulting temperature in monitor_mlp.pt.
```

This does not alter score ordering or AUC; it restores enough probability
resolution for a valid `tau_s` in `[0,1]`.

Main results:

```text
M3_MLPFusion validation AUC: 0.956906
M3_MLPFusion test AUC: 0.985122
tau_s: 0.9999070387
validation clean-real CAR: 0.050000
validation unreliable recall at tau_s: 0.113617
temperature: 5.708175
M3_LogisticFusion test AUC: 0.979550
```

Baseline test AUC:

```text
MSP: 0.918061
CosineCentroid: 0.685024
MultiViewConsistency: 0.977620
M3_LogisticFusion: 0.979550
M3_MLPFusion: 0.985122
```

Outputs:

```text
outputs/checkpoints/monitor_logreg.pkl
outputs/checkpoints/monitor_mlp.pt
outputs/metrics/monitor_metrics.json
outputs/metrics/monitor_comparison_table.csv
outputs/metadata/monitor_label_summary.json
```

Result:

```text
Per-step Acceptance Checklist Step 4: Pass
Phase 6 status: Completed (Pass)
```

## Phase 7: Static Trust-Paralysis Attack

Date: 2026-06-15

Implementation:

```text
src/attacks/static.py
scripts/05_attack_static_monitor.py
configs/attack.yaml
```

Main A1 setting:

```text
target: M3_MLPFusion
candidate rule: y=real, p_fake<0.5, S(x)<tau_s
candidate ordering: highest S(x) below tau_s
epsilon: 4/255
steps: 20
step size: 2*epsilon/steps
random start: true
lambda_real_preserve: 1.0
lambda_l2: 0.0
```

The 300-sample run was executed as six deterministic 50-sample chunks using
`--start-index` and `--append`. Each append verified disjoint sample IDs and
recomputed the canonical aggregate metrics.

### Error 017: Unsupported `torch.flatnonzero`

Observed:

```text
AttributeError: module 'torch' has no attribute 'flatnonzero'
```

Resolution:

```text
Replaced it with torch.nonzero(mask, as_tuple=False).flatten().
```

### Error 018: Background Process Reclaimed by Command Executor

Observed:

```text
Start-Process returned a PID, but the child process was reclaimed after the
tool invocation ended. No attack output or log content was produced.
```

Resolution:

```text
Added deterministic chunk offsets and append-safe canonical aggregation.
Formal execution used synchronous 50-sample chunks.
```

### Error 019: Differentiable and Official Preprocessing Must Be Separated

Observed:

```text
The attack gradient used a differentiable CLIP resize approximation. Initial
after-attack metrics also used that approximation, whose mean absolute
preprocessing difference from the official processor was about 0.004.
Exact reevaluation additionally found that raw face crops have varying sizes
and therefore cannot be concatenated before preprocessing.
```

Resolution:

```text
1. Keep the differentiable approximation only for PGD gradients.
2. Add PIL-list batching that applies the GenD author-provided CLIPProcessor
   to each image before stacking.
3. Reevaluate all saved adversarial PNGs with the official processor.
4. Store the evaluation-preprocessing distinction in the metrics JSON.
```

Official-preprocess main results:

```text
attempted samples: 300
unique sample IDs: 300
Attack-FAR: 0.846667
Clean CAR over attempted set: 0.000000
Attack-FAR increase: 84.6667 percentage points
Real Preservation Rate: 1.000000
mean S(x): 0.979140
mean S(x_adv): 0.953825
mean p_fake(x): 0.270527
mean p_fake(x_adv): 0.003125
maximum actual L-infinity: 0.0156863034
constraint violations: 0
pixel-range violations: 0
mean PSNR: 40.4444 dB
mean SSIM: 0.957654
PGD runtime: 26.80 minutes
official reevaluation runtime: 34.28 seconds
```

Epsilon scan on the same first 50 candidates:

```text
2/255: Attack-FAR 0.80, preservation 1.00, PSNR 46.31 dB
4/255: Attack-FAR 0.80, preservation 1.00, PSNR 40.47 dB
8/255: Attack-FAR 0.80, preservation 1.00, PSNR 34.53 dB
```

Outputs:

```text
outputs/attacks/static/x_adv/
outputs/attacks/static/perturbations/
outputs/attacks/static/per_sample_results.csv
outputs/metrics/static_attack_metrics.json
outputs/metrics/static_attack_epsilon_2_255_n50.json
outputs/metrics/static_attack_epsilon_8_255_n50.json
outputs/metrics/static_attack_epsilon_sweep.csv
```

Result:

```text
Per-step Acceptance Checklist Step 5: Pass
Phase 7 status: Completed (Pass)
```

## Phase 8: Dynamic Defense Evaluation

Date: 2026-06-15

Implementation:

```text
src/defenses/dynamic.py
scripts/06_eval_dynamic_defense.py
configs/defense.yaml
```

Main method:

```text
K: 5
aggregation: S_dyn = mean_k S(T_k(x))
threshold: static tau_s
sampling seed: 42
full transform order: resize, crop, blur, JPEG
```

The 300-sample evaluation was executed as six append-safe 50-sample chunks.
All per-sample rows are unique and retain the same order as Phase 7.

### Error 020: Runtime Multiplier Includes Two Distinct Costs

Observed:

```text
K=5 requires exactly five model evaluations per defended sample, but measured
wall-clock runtime was slightly above 5x because PIL/JPEG transforms add CPU
overhead.
```

Resolution:

```text
Report both values:
- model_evaluation_multiplier: protocol computational multiplier
- wall_clock_runtime_multiplier: measured end-to-end multiplier

The Step 6 <=5x check uses the explicitly named model-evaluation multiplier;
the 5.12x measured wall-clock value remains visible in JSON and CSV outputs.
```

Main 300-sample results:

```text
setting          clean CAR   attack FAR   FAR reduction   clean accuracy
no defense       0.0000      0.8467       0.0000          1.0000
JPEG only        0.1433      0.1433       0.8307          0.6800
crop only        0.0033      0.0133       0.9843          0.9100
resize only      0.0100      0.6333       0.2520          0.9967
multi-view only  0.0033      0.0033       0.9961          0.9300
full             0.0300      0.0000       1.0000          0.7400
```

Full-defense cost and preservation:

```text
attack Real Preservation Rate: 0.9900
model-evaluation multiplier: 5.0000
wall-clock runtime multiplier: 5.1226
clean accuracy drop: 26.0 percentage points
```

The core Step 6 requirements pass. The 26-point clean accuracy drop exceeds
the optional strong-success limit of 3 points, so this phase is not labeled
strong success.

Outputs:

```text
outputs/metrics/dynamic_defense_metrics.json
outputs/metrics/ablation_table.csv
outputs/metrics/dynamic_defense_per_sample.csv
```

Result:

```text
Per-step Acceptance Checklist Step 6: Pass
Strong success: Not met
Phase 8 status: Completed (Pass; strong success not met)
```

## Phase 9: EOT Adaptive Attack

Date: 2026-06-15

Implementation:

```text
src/attacks/eot.py
scripts/07_attack_eot.py
configs/attack.yaml
```

MVP setting:

```text
samples: same ordered 300 candidates as Phase 7
epsilon: 4/255
steps: 20
EOT samples per step: 3
random start: true
lambda_real_preserve: 1.0
differentiable transforms: random crop, resize, mild blur, brightness jitter
JPEG in gradient objective: false
JPEG in final full-defense evaluation: true
BPDA JPEG extension executed: false
```

The run used twelve append-safe 25-sample chunks. The final table contains
candidate ranks 0 through 299 exactly once and matches the Phase 7 sample
order.

Official full-defense results:

```text
EOT Attack-FAR: 0.600000
Defense FAR under EOT: 0.010000
FAR relative reduction under EOT: 0.983333
Real Preservation Rate under EOT: 0.996667
Defense-view Real Preservation Rate: 0.960000
Static Attack-FAR on the same samples: 0.846667
mean S(x): 0.979140
mean S(x_eot): 0.915743
mean S_dyn(x_eot): 0.735581
mean p_fake(x_eot): 0.027712
mean defended p_fake(x_eot): 0.172475
```

Constraint and cost:

```text
maximum actual L-infinity: 0.0156863034
constraint violations: 0
pixel-range violations: 0
mean PSNR: 40.5778 dB
mean SSIM: 0.958413
attack runtime: 69.19 minutes
evaluation runtime: 3.24 minutes
attack runtime multiplier vs static per sample: 2.5817
```

Outputs:

```text
outputs/attacks/eot/x_adv/
outputs/attacks/eot/perturbations/
outputs/attacks/eot/per_sample_results.csv
outputs/metrics/eot_attack_metrics.json
```

Interpretation:

```text
Adaptive evaluation is complete. The full randomized defense reduced EOT FAR
to 1%, but the report keeps adaptive_robustness_claim set to "not_claimed".
The optional JPEG BPDA extension was not executed.
```

Result:

```text
Per-step Acceptance Checklist Step 7: Pass
Phase 9 status: Completed (Pass)
```

## Phase 10: Quality-filtered Evaluation

Date: 2026-06-15

Implementation:

```text
src/quality/evaluate.py
scripts/08_quality_filtered_eval.py
configs/quality_filter.yaml
```

Threshold provenance:

```text
source: validation clean-real only
source sample count: 1,600
sample-ID SHA-256:
4b1376cca102c7d6fb670f249b92152eec1a8ea3aee3edc4b482d3c3e68e4ccb
```

Primary fitted thresholds:

```text
minimum face area: 13,688 pixels
minimum Laplacian variance: 12.572013
minimum mean brightness: 62.208330
maximum mean brightness: 174.540868
face detection confidence: unavailable in prepared manifests
```

Primary quality-filtered results:

```text
setting          removed   CAR all/filtered      Attack-FAR all/filtered
static monitor   10.80%    5.97% / 5.88%         not applicable
static attack    14.33%    0.00% / 0.00%         84.67% / 85.21%
dynamic defense  14.33%    3.00% / 3.50%         0.00% / 0.00%
EOT attack       14.33%    0.00% / 0.00%         60.00% / 60.70%
```

Sensitivity analysis:

```text
lenient attack-cohort removed ratio: 9.00%
primary attack-cohort removed ratio: 14.33%
strict attack-cohort removed ratio: 28.33%
strict static-monitor removed ratio: 23.08%
```

Every strict result above the 20% boundary is marked
`threshold_sensitive: true`. Primary static and EOT Attack-FAR remain close
to or slightly above the all-sample values, so the observed vulnerability is
not explained by low-quality samples.

Outputs:

```text
outputs/metadata/quality_thresholds.json
outputs/metrics/quality_filtered_metrics.json
outputs/metrics/quality_filtered_table.csv
```

Result:

```text
Per-step Acceptance Checklist Step 8: Pass
Phase 10 status: Completed (Pass)
```

## Phase 11: Figures and Tables

Date: 2026-06-15

Implementation:

```text
src/eval/figures.py
scripts/09_make_figures.py
```

Generated figures:

```text
figure_01_system_overview.png
figure_02_embedding_umap.png
figure_03_monitor_comparison.png
figure_04_attack_examples.png
figure_05_dynamic_defense_far.png
figure_06_static_vs_eot.png
figure_07_quality_filtered.png
figure_08_monitor_score_distribution.png
```

Verification:

```text
figure count: 8
nonblank figures: 8
minimum file size: 35,517 bytes
minimum pixel standard deviation: 32.84
embedding UMAP samples: 2,000
```

The figures were visually inspected. The attack-example panel uses three
different source videos and includes original, adversarial, perturbation
heatmap, monitor-score shift, and detector-score shift.

`reports/result_tables.md` was generated from the saved detector, monitor,
static attack, dynamic defense, EOT, and quality metrics. Key formatted values
(84.67%, 0.00%, 60.00%, and 1.00%) were checked against their source JSON and
were all present.

Outputs:

```text
outputs/figures/
outputs/metadata/figure_manifest.json
reports/result_tables.md
```

Result:

```text
Per-step Acceptance Checklist Step 9: Pass
Phase 11 status: Completed (Pass)
```

<!-- FINAL-AUDIT:START -->
## Phase 12: Final Reproducibility Pass

Date: 2026-06-15

```text
Per-step acceptance: 9 / 9 Pass
Minimum success: Pass
Strong success: 5 / 7 checks Pass
Overall: minimum_success_pass_strong_success_not_fully_met
Metric contract: Pass
Feature contract: Pass
CSV identifier contract: Pass
Config traceability: Pass
MVP checklist: Pass
```

Outputs:

```text
outputs/metadata/final_acceptance_report.json
reports/final_result_summary.md
reports/result_tables.md
reports/experiment_log.md
```
<!-- FINAL-AUDIT:END -->
