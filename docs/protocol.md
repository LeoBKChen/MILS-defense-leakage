# Protocol
## Deepfake 偵測中的防禦洩漏與信任癱瘓攻擊：執行指引

---

## 0. 文件定位

本文件是 `experiment_design.md` 的配套執行指引，目的是把研究設計轉換成可複現的實作流程。

本文件定義：

```text
1. 專案目錄結構
2. 每個 script 的角色
3. 每一步的輸入與輸出
4. MVP 實驗順序
5. 實驗紀錄規範
6. 失敗情境與修正策略
```

---

## 1. MVP 總體設定

### Base Detector

```text
Pretrained GenD_CLIP_L_14
```

第一階段不重新訓練 base detector，只做：

```text
inference
logit extraction
embedding extraction
sanity check
```

### Main Monitor

MVP 使用 10 維核心特徵：

```text
V_MVP(x) = [
    p_fake(x),
    logit_margin(x),

    d_real(x),
    d_fake(x),
    d_margin(x),

    mean(p_fake)_K,
    var(p_fake)_K,
    max_min(p_fake)_K,
    mean(d_margin)_K,
    var(d_margin)_K
]
```

其中：

```text
K = 5
```

### Monitor Models

```text
Logistic Regression
2-layer MLP, hidden=128, ReLU
```

### Attack

```text
Static monitor-aware PGD
EOT-PGD
```

### Defense

```text
K=5 randomized preprocessing
mean suspiciousness aggregation
majority alarm vote
```

### Quality Analysis

```text
post-hoc quality-filtered evaluation only
```

---

## 2. Recommended Project Structure

```text
defense-leakage-deepfake/
│
├── README.md
├── docs/
│   ├── experiment_design.md
│   ├── protocol.md
│   ├── metrics.md
│   └── ethics.md
│
├── configs/
│   ├── dataset.yaml
│   ├── detector_gend.yaml
│   ├── monitor.yaml
│   ├── attack.yaml
│   ├── defense.yaml
│   └── quality_filter.yaml
│
├── src/
│   ├── datasets/
│   ├── detectors/
│   ├── monitors/
│   ├── attacks/
│   ├── defenses/
│   ├── quality/
│   ├── eval/
│   └── utils/
│
├── scripts/
│   ├── 01_prepare_data.py
│   ├── 02_run_gend_detector.py
│   ├── 03_extract_monitor_features.py
│   ├── 04_train_monitor.py
│   ├── 05_attack_static_monitor.py
│   ├── 06_eval_dynamic_defense.py
│   ├── 07_attack_eot.py
│   ├── 08_quality_filtered_eval.py
│   └── 09_make_figures.py
│
├── outputs/
│   ├── detector_outputs/
│   ├── checkpoints/
│   ├── features/
│   ├── metrics/
│   ├── attacks/
│   └── figures/
│
└── reports/
    ├── experiment_log.md
    ├── result_tables.md
    └── paper_outline.md
```

---

## 3. Execution Workflow

```text
Step 1: Prepare Data
Step 2: Run GenD Detector
Step 3: Extract Monitor Features
Step 4: Train / Fit Monitors
Step 5: Static Trust-Paralysis Attack
Step 6: Dynamic Defense Evaluation
Step 7: EOT Adaptive Attack
Step 8: Quality-filtered Evaluation
Step 9: Generate Figures
```
## Per-step Acceptance Checklist

本節定義每一個 pipeline step 的最低驗收條件。若任一步驟未通過，後續實驗結果不可作為正式主結果，只能標記為 pilot / debugging result。

| Step | Script | Acceptance Criteria | Pass / Fail |
|---|---|---|---|
| Step 1: Prepare Data | `01_prepare_data.py` | `dataset_audit.json` 存在；`train.csv`、`val.csv`、`test.csv`、`cross_dataset_test.csv` 存在；train / val / test 之間 `video_id` overlap = 0；missing `face_path` ratio = 0%；failed decode ratio ≤ 1%；real/fake class ratio 不超過 60/40；Pilot 使用 8 frames/video；Main MVP 使用 16 frames/video。 | |
| Step 2: Run GenD Detector | `02_run_gend_detector.py` | `detector_metrics.json` 存在；in-domain selected test subset 的 GenD AUC ≥ 0.80；所有 logits / `p_fake` / embeddings 無 NaN 或 Inf；`p_fake ∈ [0,1]`；output sample count 等於 input split sample count；mean `||z(x)||₂ ∈ [0.99, 1.01]`。 | |
| Step 3: Extract Monitor Features | `03_extract_monitor_features.py` | train / val / test feature files 存在；`V_MVP` 維度 = 10；`feature_names` 長度 = 10 且順序與定義一致；NaN / Inf ratio = 0%；`sample_id` alignment mismatch = 0；`K_views = 5`；multi-view completion rate ≥ 99%；`μ_real`、`μ_fake` 只由 training split 計算；test samples 未用於 centroid fitting。 | |
| Step 4: Train / Fit Monitor | `04_train_monitor.py` | `monitor_logreg.pkl` 與 `monitor_mlp.pt` 存在；`monitor_metrics.json` 存在；Monitor AUC ≥ 0.70；validation clean-real CAR ≤ 5%；`τ_s` 已儲存；reliable / suspicious sample count 已報告；M3 MLP Fusion 被指定為 primary attack target。 | |
| Step 5: Static Trust-Paralysis Attack | `05_attack_static_monitor.py` | `static_attack_metrics.json` 存在；attempted samples ≥ 300，若不足需標記為 pilot；所有 `x_adv` 滿足 `||δ||∞ ≤ ε + tolerance`；valid pixel range violation count = 0；Attack-FAR 比 Clean CAR 至少提高 20 percentage points；Real Preservation Rate ≥ 80%；`S(x)` before / after 與 `p_fake` before / after 已報告。 | |
| Step 6: Dynamic Defense Evaluation | `06_eval_dynamic_defense.py` | `dynamic_defense_metrics.json` 存在；主方法使用 `S_dyn = mean_k S(T_k(x))`；`K_views = 5`；使用的 `τ_s` 或 `τ_s_dyn` 已記錄；A1 static attack 下 FAR relative reduction ≥ 20%；runtime multiplier ≤ 5x；clean accuracy drop 已報告，strong success 需 ≤ 3 percentage points。 | |
| Step 7: EOT Adaptive Attack | `07_attack_eot.py` | `eot_attack_metrics.json` 存在；EOT Attack-FAR 已報告；Defense FAR under EOT 已報告；Real Preservation Rate under EOT 已報告；EOT samples per step = 3 for MVP；EOT transform subset 已記錄；若 JPEG 未納入 MVP EOT，需明確記錄；未通過 EOT 前不得宣稱 adaptive robustness。 | |
| Step 8: Quality-filtered Evaluation | `08_quality_filtered_eval.py` | `quality_filtered_metrics.json` 與 `quality_filtered_table.csv` 存在；quality thresholds 已儲存；thresholds 只由 validation clean real samples 計算；每個 setting 都報告 `removed_count`、`removed_ratio`、CAR All / Filtered、Attack-FAR All / Filtered；若 removed ratio > 20%，需標記為 threshold-sensitive。 | |
| Step 9: Generate Figures | `09_make_figures.py` | 至少產出 5 張 figures；所有 figures 儲存在 `outputs/figures/`；圖表數字皆從 saved metrics 自動讀取，不可手動輸入；必要圖表包含 system overview、monitor score distribution、attack examples、FAR before/after defense、quality-filtered comparison；attack example 需包含 original image、adversarial image、perturbation heatmap、`S(x)` before/after、`p_fake` before/after。 | |

---

## 4. Step-by-step Protocol

---

### Step 1: Prepare Data

Script：

```bash
python scripts/01_prepare_data.py --config configs/dataset.yaml
```

Purpose：

```text
建立 frame / face crop 路徑與 train / validation / test split。
```

Required rule：

```text
video-level split
```

Expected outputs：

```text
outputs/splits/train.csv
outputs/splits/val.csv
outputs/splits/test.csv
outputs/splits/cross_dataset_test.csv
```

Each row should contain：

```text
sample_id
video_id
frame_path
face_path
label
dataset_name
split
compression_level
```

Validation checklist：

```text
1. 同一 video_id 不可同時出現在 train 與 test。
2. label 分佈需檢查 real/fake 是否平衡。
3. face_path 必須存在且可讀。
```

---

### Step 2: Run GenD Base Detector

Script：

```bash
python scripts/02_run_gend_detector.py --config configs/detector_gend.yaml
```

Purpose：

```text
載入 pretrained GenD_CLIP_L_14，對所有 split 執行推論，抽取 logits、p_fake 與 normalized embedding z(x)。
```

Important：

```text
此步驟不是訓練 base detector。
MVP 不使用 02_train_detector.py。
```

Expected outputs：

```text
outputs/detector_outputs/train_logits.pt
outputs/detector_outputs/val_logits.pt
outputs/detector_outputs/test_logits.pt

outputs/detector_outputs/train_p_fake.pt
outputs/detector_outputs/val_p_fake.pt
outputs/detector_outputs/test_p_fake.pt

outputs/detector_outputs/train_embeddings.pt
outputs/detector_outputs/val_embeddings.pt
outputs/detector_outputs/test_embeddings.pt

outputs/metrics/detector_metrics.json
```

Sanity check metrics：

```text
Detector AUC
Accuracy
p_fake distribution
embedding norm check
```

Embedding norm check：

```text
mean ||z(x)||_2 should be close to 1
```

---

### Step 3: Extract Monitor Features

Script：

```bash
python scripts/03_extract_monitor_features.py --config configs/monitor.yaml
```

Purpose：

```text
根據 GenD outputs 建立 monitor feature table。
```

MVP feature vector：

```text
V_MVP(x) = [
    p_fake(x),
    logit_margin(x),

    d_real(x),
    d_fake(x),
    d_margin(x),

    mean(p_fake)_K,
    var(p_fake)_K,
    max_min(p_fake)_K,
    mean(d_margin)_K,
    var(d_margin)_K
]
```

需要先 fit：

```text
μ_real
μ_fake
```

Centroid fitting：

```text
Use clean training embeddings only.
Normalize centroids after averaging.
```

Multi-view setting：

```text
K = 5
```

Expected outputs：

```text
outputs/features/train_monitor_features.pt
outputs/features/val_monitor_features.pt
outputs/features/test_monitor_features.pt
outputs/features/cross_dataset_monitor_features.pt
```

Feature table fields：

```text
sample_id
video_id
label
dataset_name
split

p_fake
logit_margin
d_real
d_fake
d_margin

mean_p_fake_K
var_p_fake_K
max_min_p_fake_K
mean_d_margin_K
var_d_margin_K

optional_energy
optional_trust_score
optional_quality_features
```

Validation checklist：

```text
1. No NaN / Inf in features.
2. d_real, d_fake values are within reasonable range.
3. Multi-view features are computed using fixed K.
4. Features and labels have aligned sample_id.
```

---

### Step 4: Train / Fit Reliability Monitors

Script：

```bash
python scripts/04_train_monitor.py --config configs/monitor.yaml
```

Purpose：

```text
訓練或 fit post-hoc reliability monitors。
```

Required monitors：

```text
M0_MSP
M0_Energy, optional in MVP
M1_CosineCentroid
M2_MultiViewConsistency
M3_LogisticFusion
M3_MLPFusion
```

MVP required：

```text
Logistic Regression over V_MVP
2-layer MLP over V_MVP
```

MLP config：

```text
input_dim = 10
hidden_dim = 128
activation = ReLU
output_dim = 2
output = reliable / suspicious
```

Monitor output：

```text
S(x) = P(suspicious | V(x))
A(x) = 1[S(x) ≥ τ_s]
```

Threshold calibration：

```text
Choose τ_s on validation set.
Recommended first rule:
    choose τ_s such that validation Clean Alarm Rate <= 5%
```

Expected outputs：

```text
outputs/checkpoints/monitor_logreg.pkl
outputs/checkpoints/monitor_mlp.pt
outputs/metrics/monitor_metrics.json
outputs/metrics/monitor_comparison_table.csv
```

Required metrics：

```text
Reliability AUC
Clean Alarm Rate, CAR
Unreliable Recall
False Reliable Rate
Monitor Accuracy
```

---

### Step 5: Static Trust-Paralysis Attack

Script：

```bash
python scripts/05_attack_static_monitor.py --config configs/attack.yaml
```

Purpose：

```text
對 clean real samples 產生 x_adv，使 base detector 仍 real-oriented，但 monitor 觸發 alarm。
```

Attack candidates：

```text
Only samples satisfying:
1. y = real
2. f(x) predicts real
3. A(x) = 0
```

Objective：

```text
maximize S(x_adv)
```

or minimize：

```text
L_attack =
    CE(m(V(x_adv)), y_suspicious)
    + λ1 CE(f(x_adv), y_real)
    + λ2 ||x_adv - x||2
```

PGD config：

```text
ε ∈ {2/255, 4/255, 8/255}
steps ∈ {10, 20, 40}
random_start = true
step_size = ε / 4 or 2ε / steps
```

Expected outputs：

```text
outputs/attacks/static/x_adv/
outputs/attacks/static/perturbations/
outputs/metrics/static_attack_metrics.json
```

Required metrics：

```text
Attack-FAR
Real Preservation Rate
Mean S(x) before attack
Mean S(x_adv) after attack
Perturbation L∞
PSNR
SSIM
```

Validation checklist：

```text
1. x_adv is clipped to valid image range.
2. Attack-FAR is computed only over attempted attack samples.
3. Real Preservation Rate must be reported together with Attack-FAR.
```

---

### Step 6: Dynamic Defense Evaluation

Script：

```bash
python scripts/06_eval_dynamic_defense.py --config configs/defense.yaml
```

Purpose：

```text
測試 dynamic test-time defense 是否能降低 static attack 造成的 Attack-FAR。
```

Defense setting：

```text
K = 5
random crop
random resize
JPEG compression
optional mild blur
```

Aggregation：

```text
mean S over views
majority alarm vote
```

Expected outputs：

```text
outputs/metrics/dynamic_defense_metrics.json
```

Required metrics：

```text
Attack-FAR before defense
Attack-FAR after defense
FAR Reduction
Clean Accuracy Drop
Clean Alarm Rate under defense
Runtime Cost Multiplier
```

Ablation settings：

```text
No defense
JPEG only
Crop only
Resize only
Multi-view only
Full dynamic defense
```

---

### Step 7: EOT Adaptive Attack

Script：

```bash
python scripts/07_attack_eot.py --config configs/attack.yaml
```

Purpose：

```text
測試 dynamic defense 是否能抵抗知道隨機分佈的 adaptive attacker。
```

Objective：

```text
maximize E_{T ~ D}[S(T(x_adv))]
```

EOT config：

```text
EOT samples per PGD step: 3 or 5
PGD steps: 20 or 40
ε ∈ {2/255, 4/255, 8/255}
```

Expected outputs：

```text
outputs/attacks/eot/x_adv/
outputs/metrics/eot_attack_metrics.json
```

Required metrics：

```text
EOT Attack-FAR
Defense FAR under EOT
FAR Reduction under EOT
Real Preservation Rate under EOT
Runtime Cost Multiplier
```

Interpretation rule：

```text
If dynamic defense works only under static attack but fails under EOT,
do not claim adaptive robustness.
```

---

### Step 8: Quality-filtered Evaluation

Script：

```bash
python scripts/08_quality_filtered_eval.py --config configs/quality_filter.yaml
```

Purpose：

```text
排除低品質或不可判讀樣本後，重新計算 CAR 與 Attack-FAR。
```

This step：

```text
does not retrain models
does not regenerate attacks
only recomputes metrics using saved outputs
```

Quality features：

```text
face crop size
Laplacian variance
brightness range
face detection confidence, if available
```

Expected outputs：

```text
outputs/metrics/quality_filtered_metrics.json
outputs/metrics/quality_filtered_table.csv
```

Required metrics：

```text
CAR All
CAR Filtered
Attack-FAR All
Attack-FAR Filtered
Removed Sample Ratio
```

Validation checklist：

```text
1. Report removed ratio for every setting.
2. Do not overclaim filtered results if removed ratio is too high.
3. Run sensitivity analysis if threshold choice is controversial.
```

---

### Step 9: Generate Figures

Script：

```bash
python scripts/09_make_figures.py
```

Purpose：

```text
自動產出報告圖表。
```

Expected figures：

```text
Figure 1: System overview
Figure 2: GenD embedding UMAP / t-SNE
Figure 3: Monitor comparison table / bar chart
Figure 4: Trust-Paralysis attack examples
Figure 5: FAR before / after dynamic defense
Figure 6: Static attack vs EOT attack
Figure 7: Quality-filtered analysis
```

Expected outputs：

```text
outputs/figures/
```

---

## 5. Experiment Mapping

| Experiment | Main Script | Output |
|---|---|---|
| Exp0: GenD sanity check | 02_run_gend_detector.py | detector_metrics.json |
| Exp1: Cross-dataset test | 02_run_gend_detector.py | cross_dataset_metrics.json |
| Exp2: Monitor comparison | 04_train_monitor.py | monitor_comparison_table.csv |
| Exp3: Static attack | 05_attack_static_monitor.py | static_attack_metrics.json |
| Exp4: Dynamic defense | 06_eval_dynamic_defense.py | dynamic_defense_metrics.json |
| Exp5: EOT attack | 07_attack_eot.py | eot_attack_metrics.json |
| Exp6: Defense ablation | 06_eval_dynamic_defense.py | ablation_table.csv |
| Exp7: Quality-filtered eval | 08_quality_filtered_eval.py | quality_filtered_table.csv |
| Exp2.5: Circuit shift monitor | optional script | css_metrics.json |
| Exp5.5: Circuit rewiring analysis | optional script | circuit_rewiring_report.json |

---

## 6. Main Result Tables

### Table A: Monitor Comparison

| Monitor | Feature Source | Trainable | Score Type | Monitor AUC | CAR ↓ | Unreliable Recall ↑ | Latency |
|---|---|---:|---|---:|---:|---:|---:|
| MSP | logits | No | output | | | | very low |
| Energy | logits | No | output | | | | very low |
| Cosine Centroid | GenD embedding | No | hyperspherical distance | | | | low |
| Trust Score | GenD embedding + kNN | No | nearest-neighbor ratio | | | | medium |
| Mahalanobis Shrinkage | GenD embedding | No | density distance | | | | medium |
| Logistic Fusion | V_MVP | Yes | learned S(x) | | | | low |
| MLP Fusion | V_MVP | Yes | learned S(x) | | | | low-medium |

---

### Table B: Main Attack / Defense Results

| Setting | Base AUC | Monitor AUC | Clean FAR | Attack FAR | Defense FAR | Real Preservation % | Runtime × |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base Detector Only | | — | — | — | — | 100 | 1.0 |
| Base + Static Monitor | | | | — | — | | |
| Static Attack A1 | | | — | | — | | |
| Dynamic Defense vs A1 | | | | | | | |
| Adaptive EOT A2 | | | — | | | | |

---

### Table C: Quality-filtered Results

| Setting | CAR All | CAR Filtered | Attack-FAR All | Attack-FAR Filtered | Removed Ratio | Real Preservation |
|---|---:|---:|---:|---:|---:|---:|
| Static Monitor | | | | | | |
| Static Attack | | | | | | |
| Dynamic Defense | | | | | | |
| EOT Attack | | | | | | |

---

## 7. Config Requirements

### `configs/dataset.yaml`

Must include：

```yaml
dataset_root:
splits_output_dir:
frame_sampling:
face_crop:
train_ratio:
val_ratio:
test_ratio:
random_seed:
```

### `configs/detector_gend.yaml`

Must include：

```yaml
model_name: yermandy/GenD_CLIP_L_14
input_size:
preprocessing:
batch_size:
device:
save_embeddings: true
save_logits: true
```

### `configs/monitor.yaml`

Must include：

```yaml
feature_set: V_MVP
K_views: 5
monitor_models:
  - logistic_regression
  - mlp
mlp:
  hidden_dim: 128
  activation: relu
threshold:
  target_clean_alarm_rate: 0.05
```

### `configs/attack.yaml`

Must include：

```yaml
attack_type:
epsilon:
steps:
step_size:
random_start:
lambda_real_preserve:
lambda_l2:
target_monitor:
eot_samples:
```

### `configs/defense.yaml`

Must include：

```yaml
K_views: 5
transforms:
  jpeg_quality:
  resize_scale:
  crop_ratio:
  blur_sigma:
aggregation:
  method: mean_score_or_majority_vote
```

### `configs/quality_filter.yaml`

Must include：

```yaml
min_face_width:
min_face_height:
min_laplacian_variance:
min_brightness:
max_brightness:
min_face_detection_confidence:
```

---

---

## 8. Failure Scenarios and Amendments

### Failure 1: GenD AUC unexpectedly low

Possible cause：

```text
preprocessing mismatch
wrong normalization
face crop mismatch
```

Amendment：

```text
run official GenD example
check input size and normalization
verify face crop / alignment
```

---

### Failure 2: Monitor AUC ≈ 0.5

Possible cause：

```text
V_MVP not discriminative enough
unreliable labels poorly defined
```

Amendment：

```text
add Trust Score
add Energy score
add quality / frequency features
add gradient features
redefine unreliable label set
```

---

### Failure 3: Mahalanobis unstable

Possible cause：

```text
high-dimensional covariance estimation
insufficient samples
```

Amendment：

```text
use shrinkage covariance
use diagonal covariance
apply PCA
prefer cosine centroid for MVP
```

---

### Failure 4: PGD cannot increase Attack-FAR

Possible cause：

```text
non-differentiable monitor components
weak gradient flow
real-preservation constraint too strong
```

Amendment：

```text
attack differentiable MLP monitor first
attack monitor logits directly
increase PGD steps to 40 or 100
relax λ1
avoid kNN-only monitor as first attack target
```

---

### Failure 5: Dynamic defense hurts clean performance

Possible cause：

```text
random transformations too strong
```

Amendment：

```text
reduce crop / resize range
remove blur
use soft voting
lower K
add abstention option
```

---

### Failure 6: EOT breaks dynamic defense

Possible cause：

```text
randomization space too small
EOT successfully aligns transformations
```

Amendment：

```text
report honestly
do not claim adaptive robustness
analyze which transformations were aligned
try larger route diversity
evaluate keyed randomness only as extension
```

---

### Failure 7: Quality filter removes too many samples

Possible cause：

```text
thresholds too strict
dataset quality naturally low
```

Amendment：

```text
report removed ratio
run threshold sensitivity analysis
avoid overclaiming filtered results
```

---

## 9. Reproducibility Log

Every run must save：

```text
random seed
git commit hash
dataset version
split files
GenD model version
preprocessing config
monitor feature config
monitor threshold τ_s
attack config
defense config
quality filter thresholds
hardware information
runtime
```

Recommended log file：

```text
reports/experiment_log.md
```

---

## 10. MVP Completion Checklist

MVP is complete only if all items exist：

```text
[ ] train / val / test / cross-dataset split files
[ ] GenD detector outputs and embeddings
[ ] V_MVP feature files
[ ] trained Logistic Regression monitor
[ ] trained MLP monitor
[ ] monitor comparison table
[ ] static attack outputs
[ ] dynamic defense metrics
[ ] EOT attack metrics
[ ] quality-filtered table
[ ] main result table
[ ] at least 5 figures
[ ] experiment log
```

---

## 11. Ethical Boundary

Do not：

```text
attack commercial deepfake detection systems
target private individuals
generate or distribute harmful manipulated media
provide evasion instructions for real-world platforms
claim complete robustness without EOT adaptive evaluation
```

Allowed：

```text
offline benchmark evaluation
false-alarm analysis in controlled settings
monitor robustness evaluation
dynamic defense ablation
quality-filtered reliability analysis
```

---

# Appendix A. Implementation Contract for MVP

本附錄是 MVP 實作前必須固定的 implementation contract。若本附錄與前文有衝突，MVP 第一版以本附錄為準。

---

## A1. GenD API Fallback and Reproducibility Rule

### A1.1 Official Source

MVP 使用官方 GenD implementation 與 Hugging Face 權重：

```text
Repository:
    https://github.com/yermandy/GenD

Hugging Face model:
    yermandy/GenD_CLIP_L_14
```

目前公開範例顯示可使用：

```python
from src.hf.modeling_gend import GenD

model = GenD.from_pretrained("yermandy/GenD_CLIP_L_14")
tensor = model.feature_extractor.preprocess(pil_image)
logits = model(tensors)
```

### A1.2 API Fallback Rule

GenD 官方 API 可能隨 repo / transformers 版本更新而改變。

因此 MVP 實作規則為：

```text
If the actual official API differs from the example above,
follow the latest official inference example from the GenD repository or Hugging Face model card.
```

實作時必須在 `configs/detector_gend.yaml` 明確記錄實際使用的 loader 與 preprocess function：

```yaml
model_source:
  repo: "https://github.com/yermandy/GenD"
  hf_model: "yermandy/GenD_CLIP_L_14"

loader:
  import_path: "src.hf.modeling_gend.GenD"
  function: "GenD.from_pretrained"
  actual_code_path: null   # fill after local verification

preprocess:
  function: "model.feature_extractor.preprocess"
  actual_code_path: null   # fill after local verification
  official_example_commit: null
```

### A1.3 Preprocessing Priority

MVP 第一版禁止自行手寫 normalization 取代官方 preprocess，除非已驗證與官方 inference example 輸出一致。

優先順序：

```text
1. Official GenD inference example
2. Hugging Face model card usage
3. Local verified wrapper around official preprocess
4. Manual preprocessing only after equivalence check
```

---

## A2. Local Dataset Availability Contract

使用者已確認資料集下載於：

```text
C:\Users\User\Desktop\BK\datasets
```

Windows config：

```yaml
dataset_root: "C:/Users/User/Desktop/BK/datasets"
```

WSL / Linux 對應路徑：

```yaml
dataset_root: "/mnt/c/Users/User/Desktop/BK/datasets"
```

Step 1 必須先輸出 dataset audit：

```text
outputs/metadata/dataset_audit.json
```

Audit 必須包含：

```text
dataset_root_exists
available_datasets
ffpp_exists
celebdf_v2_exists
number_of_videos
number_of_frames
number_of_face_crops
video_formats
image_formats
has_existing_frames
has_existing_face_crops
failed_decode_count
missing_files
```

---

## A3. Frame Sampling Defaults

MVP 固定 frame count：

```text
Pilot:
    N = 8 frames / video

Main MVP default:
    N = 16 frames / video

Sensitivity run, if compute allows:
    N = 32 frames / video
```

若已存在 face crops，仍需保留：

```text
video_id
frame_index
sample_id
```

以確保 video-level split 與後續表格可對齊。

---

## A4. Reliability Monitor Label Definition

### A4.1 Label Space

Reliability monitor 使用二分類：

```text
r = 0: Reliable
r = 1: Suspicious / Unreliable
```

Monitor 輸出：

```text
S(x) = P(r = 1 | V(x))
A(x) = 1[S(x) >= τ_s]
```

### A4.2 Reliable Samples

MVP reliable 樣本定義：

```text
Reliable =
    clean FF++ train/val samples
    that are correctly classified by GenD
```

即：

```text
clean real with p_fake(x) < τ_f
clean fake with p_fake(x) >= τ_f
```

### A4.3 Suspicious / Unreliable Samples

MVP suspicious 樣本定義：

```text
Suspicious =
    misclassified FF++ train/val samples
    + corrupted versions generated from the same split
    + non-overlapping Celeb-DF-v2 subset as domain-shift samples
    + bottom 10% detector-margin samples from the same split
```

優先順序：

```text
misclassified > corrupted > low-margin > cross-dataset
```

若數量不平衡，採樣成：

```text
Reliable : Suspicious = 1 : 1
```

### A4.4 Leakage Prevention for Label Pools

嚴格避免 monitor label leakage：

```text
1. Train split 的 corrupted samples 只能由 train clean samples 產生。
2. Val split 的 corrupted samples 只能由 val clean samples 產生。
3. Test split 的 corrupted samples 不可用於 monitor training 或 threshold calibration。
4. Cross-dataset suspicious subset 不可與 final cross-dataset test subset 重疊。
5. Trust-Paralysis attacked samples 不可放入 monitor training。
```

Attacked samples 僅用於：

```text
Exp3 Static Attack Evaluation
Exp4 Dynamic Defense Evaluation
Exp5 EOT Evaluation
```

不得用於：

```text
monitor training
τ_s calibration
τ_f calibration
```

---

## A5. Fixed Feature Direction Definitions

### A5.1 Logit Margin Direction

MVP 固定：

```text
logit_margin = logit_fake - logit_real
```

解讀：

```text
logit_margin < 0:
    detector more real-oriented

logit_margin > 0:
    detector more fake-oriented

abs(logit_margin) small:
    detector decision boundary / low-margin region
```

Low-margin samples 使用：

```text
abs(logit_margin)
```

取同 split validation 或 train/val pool 的 bottom percentile。

### A5.2 Hyperspherical Distance Margin Direction

MVP 固定：

```text
d_real(x) = 1 - cos(z(x), μ_real)
d_fake(x) = 1 - cos(z(x), μ_fake)
d_margin(x) = d_real(x) - d_fake(x)
```

解讀：

```text
d_margin(x) < 0:
    embedding is closer to real centroid

d_margin(x) > 0:
    embedding is closer to fake centroid

abs(d_margin(x)) small:
    embedding lies near real/fake centroid boundary
```

圖表與表格必須使用此方向，不得反向。

---

## A6. Threshold Calibration

### A6.1 Detector Threshold τ_f

MVP 主結果固定：

```text
τ_f = 0.5
```

定義：

```text
real-oriented if p_fake(x) < 0.5
fake-oriented if p_fake(x) >= 0.5
```

Optional sensitivity：

```text
τ_f_EER selected on validation set
τ_f_F1 selected on validation set
```

但主表以：

```text
τ_f = 0.5
```

為準。

### A6.2 Monitor Threshold τ_s

MVP 主設定：

```text
τ_s selected on validation clean real samples
such that validation clean-real CAR <= 5%
```

若多個 threshold 滿足條件：

```text
choose threshold with maximum validation Unreliable Recall
under CAR <= 5%
```

Fallback：

```text
τ_s = 95th percentile of S(x) over validation clean real samples
```

---

## A7. Dynamic Defense Transform Defaults

MVP 主 dynamic defense 使用 config 指定的固定離散分佈。

Default config：

```yaml
K_views: 5

transforms:
  jpeg_quality: [70, 80, 90]
  resize_scale: [0.9, 1.0, 1.1]
  crop_ratio: [0.9, 0.95, 1.0]
  blur_sigma: [0.0, 0.3]

sampling:
  sample_each_view_independently: true
  random_seed_logged: true
```

若某個 transformation 對乾淨樣本傷害過大，允許在 ablation 中移除，但主設定需保留在 config 與 metrics JSON 中。

---

## A8. Dynamic Defense Aggregation Rule

### A8.1 Main Method

MVP 主結果固定使用：

```text
Mean suspiciousness aggregation
```

定義：

```text
S_dyn(x) = mean_k S(T_k(x))
A_dyn(x) = 1[S_dyn(x) >= τ_s_dyn]
```

主設定：

```text
τ_s_dyn = τ_s
```

### A8.2 Optional Calibrated Dynamic Threshold

若 K-view transform 導致 validation clean-real CAR 明顯偏移，可額外報告：

```text
τ_s_dyn_calibrated selected on validation clean real under K-view defense
such that CAR_dyn <= 5%
```

但主表必須清楚標示 threshold setting：

```text
static τ_s
or
calibrated τ_s_dyn
```

### A8.3 Ablation Method

Majority vote 僅作 ablation：

```text
A_vote(x) = 1[sum_k A(T_k(x)) >= ceil(K/2)]
```

---

## A9. Attack Loss and Hyperparameters

### A9.1 Target Monitor

MVP static attack 主目標固定：

```text
M3_MLPFusion
```

理由：

```text
1. gradient path 最直接。
2. 可微分 feature path 較容易 debug。
3. 避免 kNN / hard threshold 造成 gradient 不穩。
```

Logistic Regression attack 僅作 ablation。

### A9.2 Attack Loss

MVP 使用 gradient descent 最小化：

```text
L_attack =
    CE(m(V(x_adv)), y_suspicious)
    + λ1 · CE(f(x_adv), y_real)
    + λ2 · ||x_adv - x||2
```

MVP hyperparameters：

```text
λ1 = 1.0
λ2 = 0.0
```

`λ2 = 0.0` 的原因：

```text
主實驗擾動大小由 L∞ projection 控制。
```

Sensitivity analysis：

```text
λ1 ∈ {0.5, 1.0, 2.0}
λ2 ∈ {0.0, 0.01}
```

### A9.3 PGD Settings

Primary setting：

```text
ε = 4/255
steps = 20
step_size = 2ε / steps
random_start = true
batch_size = 1–4
```

Sweep：

```text
ε ∈ {2/255, 4/255, 8/255}
steps ∈ {10, 20}
```

---

## A10. Non-differentiable Transform Handling

### A10.1 Main EOT Rule

MVP 主 EOT attack 只對可微或近似可微 transformation subset 做主實驗：

```text
random crop
resize
mild blur
color jitter, if differentiable
```

JPEG compression：

```text
included in dynamic defense evaluation
included in ablation
not included in MVP main EOT objective
```

### A10.2 BPDA Extension

若攻擊含 JPEG 的 full defense，使用 BPDA / straight-through estimator：

```text
forward: JPEG(x)
backward: identity gradient
```

稱為：

```text
EOT-BPDA-PGD
```

此項作為 extension / stress test，不作 MVP 主結果。

### A10.3 Reporting Rule

主表必須區分：

```text
EOT-PGD differentiable transforms only
EOT-BPDA-PGD including JPEG, optional
```

---

## A11. Quality Filter Thresholds

### A11.1 Percentile-based Thresholds

Quality thresholds 使用 validation clean real samples 決定。

計算：

```text
face_area
laplacian_variance
mean_brightness
face_detection_confidence, if available
```

MVP thresholds：

```text
min_face_area = 5th percentile of validation clean real face_area
min_laplacian_variance = 5th percentile of validation clean real laplacian_variance
min_brightness = 1st percentile of validation clean real mean_brightness
max_brightness = 99th percentile of validation clean real mean_brightness
min_face_detection_confidence = 5th percentile, if available
```

### A11.2 Filter Rule

樣本若符合任一條件，即標記為 low-quality：

```text
face_area < min_face_area
laplacian_variance < min_laplacian_variance
mean_brightness < min_brightness
mean_brightness > max_brightness
face_detection_confidence < min_face_detection_confidence, if available
```

### A11.3 Reporting Rule

每個 setting 必須報告：

```text
removed_count
removed_ratio
CAR_all
CAR_filtered
Attack-FAR_all
Attack-FAR_filtered
```

若：

```text
removed_ratio > 20%
```

需加註：

```text
quality-filtered result may be sensitive to threshold choice
```

---

## A12. Output Format Contract

### A12.1 Feature `.pt` Files

所有 `.pt` feature files 必須是 dict-like object，至少包含：

```text
sample_id
video_id
label
dataset_name
split
features
```

若含 GenD outputs，需包含：

```text
logits
p_fake
embedding
```

若含 monitor features，需包含：

```text
V_MVP
feature_names
```

`feature_names` 順序必須與 `V_MVP` columns 完全一致。

### A12.2 Metrics `.json` Files

所有 metrics JSON 必須包含：

```text
config_hash
script_name
run_id
random_seed
timestamp
sample_count
thresholds
metrics
```

其中 thresholds 至少包含：

```text
τ_f
τ_s
τ_s_dyn, if used
quality_thresholds, if applicable
```

### A12.3 Tables `.csv`

所有 result CSV 必須包含：

```text
run_id
setting
sample_count
metric_name columns
config_hash
```

不得只存純數字表而缺少對應設定。

---

## A13. Quantified Success Criteria

### A13.1 Minimum Success

MVP 最低成功標準：

```text
1. Detector sanity:
   GenD base detector AUC >= 0.80 on selected in-domain test subset.

2. Monitor utility:
   Monitor AUC >= 0.70 on reliability validation/test set.

3. Clean alarm control:
   validation clean-real CAR <= 5%.

4. Attack effectiveness:
   Attack-FAR under A1 static PGD increases by >= 20 percentage points over Clean CAR.

5. Real preservation:
   Real Preservation Rate >= 80%.

6. Dynamic defense usefulness:
   Defense reduces Attack-FAR by >= 20% relative reduction under A1 static attack.

7. EOT evaluation:
   EOT-PGD result must be reported.

8. Runtime:
   Dynamic defense runtime multiplier <= 5x for K=5 main setting.

9. Quality validation:
   Quality-filtered Attack-FAR reported with removed ratio.
```

### A13.2 Strong Success

較強結果標準：

```text
1. MLP Fusion monitor outperforms MSP / output-only baseline by >= 0.10 Monitor AUC.

2. Static Attack-FAR increases by >= 40 percentage points over Clean CAR.

3. Dynamic defense reduces Attack-FAR by >= 40% relative reduction under A1.

4. Under EOT-PGD, dynamic defense still preserves >= 10% relative FAR reduction.

5. Clean accuracy drop under dynamic defense <= 3 percentage points.

6. Quality-filtered Attack-FAR remains within 80% of all-sample Attack-FAR.

7. Removed sample ratio <= 20%.
```

---

## A14. Final MVP Decision Summary

```text
Base detector:
    yermandy/GenD_CLIP_L_14 pretrained

Dataset root:
    C:/Users/User/Desktop/BK/datasets

Pilot frame count:
    N = 8 frames/video

Main MVP frame count:
    N = 16 frames/video

Sensitivity frame count:
    N = 32 frames/video

Base threshold:
    τ_f = 0.5

Logit margin:
    logit_margin = logit_fake - logit_real

Distance margin:
    d_margin = d_real - d_fake

Monitor:
    M3_MLPFusion over V_MVP
    Logistic Regression as baseline

Monitor threshold:
    τ_s selected on validation clean real CAR <= 5%

Dynamic defense:
    K = 5
    jpeg_quality = [70, 80, 90]
    resize_scale = [0.9, 1.0, 1.1]
    crop_ratio = [0.9, 0.95, 1.0]
    blur_sigma = [0.0, 0.3]

Dynamic aggregation:
    S_dyn = mean_k S(T_k(x))
    A_dyn = 1[S_dyn >= τ_s]

Attack target:
    M3_MLPFusion

Attack hyperparameters:
    λ1 = 1.0
    λ2 = 0.0
    ε primary = 4/255
    steps primary = 20

EOT:
    differentiable transforms only for MVP
    EOT samples = 3

JPEG:
    included in defense evaluation
    included in optional BPDA extension
    not included in MVP main EOT objective

Quality thresholds:
    validation percentile based

Output format:
    .pt feature files must include sample_id
    metrics JSON must include config_hash, thresholds, sample_count
