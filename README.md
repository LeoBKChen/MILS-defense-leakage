# Defense Leakage in Deepfake Detection

This repository contains the reproducibility package for the final project:

**Defense Leakage and Trust-Paralysis Attacks in Deepfake Detection**

The project studies whether a leaked post-hoc reliability monitor can become an
attack surface. The main experiment uses a frozen GenD CLIP-L/14 deepfake
detector, trains a multi-feature suspiciousness monitor, attacks the monitor
with false-alarm-oriented PGD/EOT attacks, and evaluates randomized test-time
defense.

## Repository Contents

```text
configs/                Experiment configuration files.
scripts/                Main execution entry points, numbered by pipeline order.
src/                    Project implementation modules.
docs/                   Protocol, experiment design, and execution plan.
reports/                Human-readable experiment logs and result tables.
outputs/figures/        Final report figures.
outputs/metrics/        Saved JSON/CSV metrics used by the report.
outputs/metadata/       Lightweight acceptance and environment evidence.
outputs/splits/         Saved split manifests when available.
ref/GenD/               Read-only copy of the official GenD reference code.
paper/report.tex        IEEE-style 3-4 page report draft.
```

Heavy intermediate artifacts are intentionally excluded: cached downloads,
feature tensors, detector tensors, checkpoints, preprocessed frames, and
adversarial image dumps.

## Environment Setup

The experiment was run on Windows with an NVIDIA GeForce RTX 2080 Ti. The
environment follows the GenD author setup, with CUDA 12.6 PyTorch wheels.

```powershell
conda create -n defense-leakage -c conda-forge python=3.12 uv -y
conda run -n defense-leakage uv pip install -r requirements-project.txt
```

Optional cache locations used in the original run:

```powershell
$env:UV_CACHE_DIR = "outputs/cache/uv"
$env:NUMBA_CACHE_DIR = "outputs/cache/numba"
```

Validate the environment:

```powershell
conda run -n defense-leakage python scripts/00_check_environment.py --check-gend-model --offline --image "<face-crop-path>"
```

Remove `--offline` on the first run if the Hugging Face GenD model is not
cached locally.

## External Data and Models

The dataset files are not included. Configure `configs/dataset.yaml` before
running the full pipeline.

Expected dataset root in the original run:

```text
C:/Users/User/Desktop/BK/datasets
```

Expected datasets:

- FaceForensics++ under `FFpp`
- Celeb-DF-v2 under `celeb-df-v2`

Expected model resources:

- GenD model: `yermandy/GenD_CLIP_L_14` via Hugging Face / GenD loader.
- Optional face detector fallback: `weights/models/buffalo_l/det_10g.onnx`.

If pre-cropped face images already exist, the pipeline can prefer them and avoid
using the RetinaFace fallback.

## Main Execution Order

Run commands from the repository root.

```powershell
conda run -n defense-leakage python scripts/01_prepare_data.py --config configs/dataset.yaml
conda run -n defense-leakage python scripts/02_run_gend_detector.py --config configs/detector_gend.yaml --split train
conda run -n defense-leakage python scripts/02_run_gend_detector.py --config configs/detector_gend.yaml --split val
conda run -n defense-leakage python scripts/02_run_gend_detector.py --config configs/detector_gend.yaml --split test
conda run -n defense-leakage python scripts/02_run_gend_detector.py --config configs/detector_gend.yaml --split cross_dataset_test
conda run -n defense-leakage python scripts/03_extract_monitor_features.py --config configs/monitor.yaml --split train
conda run -n defense-leakage python scripts/03_extract_monitor_features.py --config configs/monitor.yaml --split val
conda run -n defense-leakage python scripts/03_extract_monitor_features.py --config configs/monitor.yaml --split test
conda run -n defense-leakage python scripts/04_train_monitor.py --config configs/monitor.yaml
conda run -n defense-leakage python scripts/05_attack_static_monitor.py --config configs/attack.yaml
conda run -n defense-leakage python scripts/06_eval_dynamic_defense.py --config configs/defense.yaml
conda run -n defense-leakage python scripts/07_attack_eot.py --config configs/attack.yaml
conda run -n defense-leakage python scripts/08_quality_filtered_eval.py --config configs/quality_filter.yaml
conda run -n defense-leakage python scripts/09_make_figures.py
conda run -n defense-leakage python scripts/10_finalize_experiment.py
```

Some scripts also support pilot-scale execution through their CLI flags. See
`--help` on each script and `docs/task_execution_plan.md`.

## Included Result Snapshot

The package includes the final lightweight metrics and figures used by the
report. Key results:

| Metric | Value |
|---|---:|
| GenD test AUC | 0.9673 |
| MFS monitor AUC | 0.9851 |
| Static Attack-FAR | 84.67% |
| Static real preservation | 100.00% |
| Full-defense FAR against static attack | 0.00% |
| EOT Attack-FAR | 60.00% |
| Full-defense FAR under MVP EOT | 1.00% |
| Quality-filtered static Attack-FAR | 85.21% |

Machine-readable acceptance evidence:

```text
outputs/metadata/final_acceptance_report.json
```

Human-readable logs:

```text
reports/experiment_log.md
reports/final_result_summary.md
reports/result_tables.md
```

## Report Draft

The IEEE-style two-column report draft is:

```text
paper/report.tex
```

It uses Chinese text with IEEEtran. Compile with XeLaTeX from the repository
root or from the `paper/` directory:

```powershell
cd paper
xelatex report.tex
xelatex report.tex
```

Figures are referenced from `../outputs/figures/`.

## Reproducibility Status and Limits

The code and lightweight result artifacts are included, but the package is not a
fully self-contained rerun bundle because the following items are external:

- FaceForensics++ and Celeb-DF-v2 datasets.
- Hugging Face GenD checkpoint cache or internet access for first-time download.
- Optional ONNX face detector weights for fallback face cropping.
- Large intermediate tensors and checkpoints excluded to keep the repository
  submission-sized.

Scientific claim limits:

- EOT attacks cover the differentiable transform subset.
- JPEG BPDA was not implemented, so full adaptive robustness is not claimed.
- The dynamic defense reduces false alarms but costs a 26 percentage-point clean
  accuracy drop and about 5x runtime.
- Strong success was not fully met: 5/7 criteria passed.

For exact experimental assumptions and acceptance checks, see
`docs/protocol.md` and `docs/task_execution_plan.md`.
