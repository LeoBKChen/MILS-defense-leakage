# Defense Leakage Experiment Task Execution Plan

本文件將 [`protocol.md`](./protocol.md) 轉換為可執行的工程任務清單。正式實驗定義、參數與驗收規格以 `protocol.md` 為準；本文件負責工作順序、交付物、依賴關係與完成狀態。

## Execution Rules

- 依 Phase 0 至 Phase 12 順序執行；前一階段未通過驗收，不得將後續結果列為正式主結果。
- 每個 script 先以 pilot 規模執行，再進行 Main MVP。
- 每階段完成後，立即對照 `protocol.md` 的 **Per-step Acceptance Checklist**。
- 所有實驗須保存 config、random seed、sample count、threshold、runtime、hardware 與 git commit hash。
- `Pass / Fail` 只代表是否符合 protocol 的最低驗收條件；未通過的結果應標記為 `pilot` 或 `debugging`。

## Status Overview

| Phase | Deliverable | Status |
|---|---|---|
| 0 | Conda environment and dependency manifest | Completed (Pass) |
| 1 | Project scaffold and CLI script skeletons | Completed (Pass) |
| 2 | Experiment configuration files | Completed (Pass) |
| 3 | Dataset audit and split files | Completed (Pass) |
| 4 | GenD detector outputs and metrics | Completed (Pass) |
| 5 | Monitor feature files | Completed (Pass) |
| 6 | Trained reliability monitors | Completed (Pass) |
| 7 | Static Trust-Paralysis attack results | Completed (Pass) |
| 8 | Dynamic defense results and ablations | Completed (Pass; strong success not met) |
| 9 | EOT adaptive attack results | Completed (Pass) |
| 10 | Quality-filtered evaluation | Completed (Pass) |
| 11 | Figures and result tables | Completed (Pass) |
| 12 | Reproducibility log and final validation | Pending |

---

## Phase 0: Conda Environment Setup

### Goal

建立可重現且支援 GenD inference、monitor training、PGD/EOT attack 與結果視覺化的 Python 環境。

### Tasks

- [x] 確認本機 GPU、NVIDIA driver、CUDA compatibility 與可用磁碟空間。
- [x] 依 GenD 官方 README 建立 Conda environment：

  ```powershell
  conda create -n defense-leakage -c conda-forge python=3.12 uv -y
  conda run -n defense-leakage uv pip install -r requirements-project.txt
  ```

- [x] 以 `ref/GenD/requirements.txt` 作為 GenD 核心版本來源，固定：

  ```text
  torch==2.8.0
  torchvision==0.23.0
  torchaudio==2.8.0
  transformers==4.56.2
  opencv-python-headless==4.12.0.88
  onnxruntime-gpu==1.21.0
  ```

- [x] Windows / RTX 2080 Ti 環境透過 PyTorch 官方 `cu126` wheel
      index 安裝 `torch==2.8.0+cu126`、
      `torchvision==0.23.0+cu126`、`torchaudio==2.8.0+cu126`，
      避免 PyPI 解到 CPU-only wheel。
- [x] 固定 `numpy==2.2.6` 與 `pillow==11.3.0`，避免 CUDA wheel
      安裝時升級至不符合 OpenCV / Gradio constraints 的版本。
- [x] 所有 `uv` 指令設定
      `UV_CACHE_DIR=outputs/cache/uv`，避免使用者全域 cache 權限問題。

- [x] 透過 `requirements-project.txt` 補上本研究分析依賴：

  ```text
  pandas==2.3.3
  pyyaml==6.0.3
  scikit-image==0.25.2
  lpips==0.1.4
  umap-learn==0.5.12
  ```

- [x] 保持 `ref/GenD` 原始碼唯讀，使用 commit `387a42266dd385fbe8f7626c5d3aa03eea3bfaab`。
- [x] 建立基礎 smoke test，檢查 imports、固定版本、CUDA、OpenCV、ONNX Runtime 與本機 GenD import。
- [x] 使用 `yermandy/GenD_CLIP_L_14` 執行官方 preprocess 與單張 face crop forward smoke test。
- [x] 首次下載後使用 `--offline` 重跑 smoke test，避免非必要的 Hugging Face network HEAD requests。

### Expected Outputs

```text
environment.yml
requirements-project.txt
outputs/metadata/environment_report.json
```

### Acceptance Criteria

- Python version 為 3.12。
- `torch==2.8.0`、`torchvision==0.23.0`、`transformers==4.56.2`。
- `torch`、`torchvision`、`transformers`、`cv2`、`onnxruntime`、`pandas`、`sklearn`、`PIL`、`yaml` 與分析套件可成功 import。
- `torch.cuda.is_available()` 為 true，實際 GPU、CUDA 與 cuDNN 已記錄。
- Numba cache 使用 workspace 內的 `outputs/cache/numba`，不得依賴
  Conda environment 目錄的寫入權限。
- 可從 `ref/GenD` import `src.hf.modeling_gend.GenD`。
- `yermandy/GenD_CLIP_L_14` 可載入，官方 preprocess 可處理本機 face crop，forward logits shape 為 `[1, 2]` 且 probabilities 有效。

### Dependencies

無。此階段是所有後續工作的基礎。

---

## Phase 1: Project Scaffold

### Goal

建立 protocol 指定的專案結構、共用模組與九個 pipeline entrypoints。

### Tasks

- [x] 建立目錄：

  ```text
  configs/
  src/datasets/
  src/detectors/
  src/monitors/
  src/attacks/
  src/defenses/
  src/quality/
  src/eval/
  src/utils/
  scripts/
  outputs/metadata/
  outputs/splits/
  outputs/detector_outputs/
  outputs/checkpoints/
  outputs/features/
  outputs/metrics/
  outputs/attacks/
  outputs/figures/
  reports/
  ```

- [x] 建立 Python package initialization files。
- [x] 建立共用 YAML config loader、logging、random seed 與 output path utilities。
- [x] 建立以下 CLI script skeleton：

  ```text
  scripts/01_prepare_data.py
  scripts/02_run_gend_detector.py
  scripts/03_extract_monitor_features.py
  scripts/04_train_monitor.py
  scripts/05_attack_static_monitor.py
  scripts/06_eval_dynamic_defense.py
  scripts/07_attack_eot.py
  scripts/08_quality_filtered_eval.py
  scripts/09_make_figures.py
  ```

- [x] 每個 script 支援 `--config`；`09_make_figures.py` 支援明確的 metrics root。
- [x] 建立一致的 run metadata 與 error reporting 格式。

### Expected Outputs

```text
configs/
src/
scripts/
outputs/
reports/
```

### Acceptance Criteria

- 所有 scripts 可執行 `--help`。
- 所有 scripts 能載入最小 YAML config 並完成 dry run。
- import paths 在專案根目錄執行時有效。
- 尚未實作的功能須明確回報，不可靜默成功。

### Dependencies

Phase 0。

---

## Phase 2: Config Authoring

### Goal

把 `protocol.md` 的固定決策寫入版本控制下的 configuration files。

### Tasks

- [x] 建立 `configs/dataset.yaml`。
- [x] 建立 `configs/detector_gend.yaml`。
- [x] 建立 `configs/monitor.yaml`。
- [x] 建立 `configs/attack.yaml`。
- [x] 建立 `configs/defense.yaml`。
- [x] 建立 `configs/quality_filter.yaml`。
- [x] 固定 dataset root：

  ```text
  C:/Users/User/Desktop/BK/datasets
  ```

- [x] 固定 Pilot `8 frames/video`、Main MVP `16 frames/video`。
- [x] 固定 `tau_f = 0.5`、`K_views = 5`。
- [x] 固定 primary static attack：`epsilon = 4/255`、`steps = 20`、`lambda_real_preserve = 1.0`、`lambda_l2 = 0.0`。
- [x] 固定 EOT MVP：3 samples per step，並明確列出 differentiable transform subset。
- [x] 記錄 GenD repo、HF model、loader 與 preprocessing function。

### Expected Outputs

```text
configs/dataset.yaml
configs/detector_gend.yaml
configs/monitor.yaml
configs/attack.yaml
configs/defense.yaml
configs/quality_filter.yaml
```

### Acceptance Criteria

- 所有 protocol Config Requirements 欄位存在。
- Appendix A 的 MVP 固定決策均有對應 config。
- 所有 config 可被 CLI loader 驗證。
- path、numeric range 與 required field validation 能產生明確錯誤。

### Dependencies

Phase 1。

---

## Phase 3: Dataset Audit and Split

### Goal

完成資料集盤點、frame/face mapping 與無 video leakage 的資料切分。

### Tasks

- [x] 實作 `scripts/01_prepare_data.py`。
- [x] 掃描 `C:/Users/User/Desktop/BK/datasets`。
- [x] 偵測 FF++ 與 Celeb-DF-v2 的實際資料夾結構。
- [x] 統計 videos、frames、face crops、formats、missing files 與 decode failures。
- [x] 判斷是否已有 face crops；若沒有，整合指定 face detector 與 crop protocol。
- [x] 建立 Pilot 與 Main MVP frame sampling。
- [x] 使用 video-level split 建立 train、val、test。
- [x] 建立不與 monitor training OOD subset 重疊的 cross-dataset test。
- [x] 驗證每個 split 的 real/fake 比例與 video ID isolation。

### Expected Outputs

```text
outputs/metadata/dataset_audit.json
outputs/metadata/preprocessing_report.json
outputs/splits/train.csv
outputs/splits/val.csv
outputs/splits/test.csv
outputs/splits/cross_dataset_test.csv
```

### Acceptance Criteria

完全符合 `protocol.md` 的 Per-step Acceptance Checklist Step 1：

- split files 與 dataset audit 存在。
- train / val / test 的 `video_id` overlap 為 0。
- missing `face_path` ratio 為 0%。
- failed decode ratio不超過 1%。
- 每個 split 的 real/fake 比例皆介於 40% 與 60%。
- Pilot 為 8 frames/video；Main MVP 為 16 frames/video。

### Dependencies

Phase 0 至 Phase 2。

---

## Phase 4: GenD Detector Inference

### Goal

用 frozen GenD model 對所有 split 產生 logits、`p_fake`、normalized embeddings 與 detector metrics。

### Tasks

- [x] 實作 GenD detector wrapper。
- [x] 使用官方 loader 與 preprocessing interface。
- [x] 記錄實際 input shape、pixel range、dtype、device 與 model revision。
- [x] 實作 batch inference 與 sample ID alignment。
- [x] 產生 train / val / test / cross-dataset detector outputs。
- [x] 計算 Accuracy、AUC 與 `p_fake` distribution。
- [x] 驗證 embedding L2 norm。
- [x] 儲存 config hash、threshold、sample count、runtime 與 hardware metadata。

### Expected Outputs

```text
outputs/detector_outputs/*_logits.pt
outputs/detector_outputs/*_p_fake.pt
outputs/detector_outputs/*_embeddings.pt
outputs/metrics/detector_metrics.json
outputs/metrics/cross_dataset_metrics.json
```

### Acceptance Criteria

完全符合 Step 2：

- in-domain selected test subset AUC 至少為 0.80。
- logits、`p_fake`、embeddings 無 NaN 或 Inf。
- 所有 `p_fake` 介於 0 與 1。
- 每個 output sample count 等於 input split sample count。
- mean embedding norm 介於 0.99 與 1.01。

### Dependencies

Phase 3。

---

## Phase 5: Monitor Feature Extraction

### Goal

建立固定順序的 10 維 `V_MVP` feature files。

### Tasks

- [x] 實作 `scripts/03_extract_monitor_features.py`。
- [x] 計算：

  ```text
  logit_margin = logit_fake - logit_real
  d_real = 1 - cos(z, mu_real)
  d_fake = 1 - cos(z, mu_fake)
  d_margin = d_real - d_fake
  ```

- [x] 僅使用 clean training embeddings fit 並 normalize `mu_real`、`mu_fake`。
- [x] 建立 K=5 transformed views。
- [x] 計算 multi-view mean、variance、range 與 margin statistics。
- [x] 固定 `feature_names` 與 `V_MVP` 欄位順序。
- [x] 產生所有 split 的 feature files。

### Expected Outputs

```text
outputs/features/train_monitor_features.pt
outputs/features/val_monitor_features.pt
outputs/features/test_monitor_features.pt
outputs/features/cross_dataset_monitor_features.pt
outputs/features/centroids.pt
```

每個 feature file 至少包含：

```text
sample_id
features
feature_names
labels
split
metadata
```

### Acceptance Criteria

完全符合 Step 3：

- feature dimension 等於 10。
- `feature_names` 長度與順序正確。
- NaN / Inf ratio 為 0%。
- `sample_id` alignment mismatch 為 0。
- `K_views = 5`，multi-view completion rate 至少為 99%。
- centroids 只由 training split 計算，test samples 未參與 fitting。

### Dependencies

Phase 4。

---

## Phase 6: Reliability Monitor Training

### Goal

建立 monitor label pool，訓練 baseline 與 M3 MLP Fusion，並校準 alarm threshold。

### Tasks

- [x] 實作 `scripts/04_train_monitor.py`。
- [x] 依 Appendix A 建立 reliable / suspicious labels。
- [x] 避免 cross-dataset、corruption 與 sample-level data leakage。
- [x] 以 1:1 為預設平衡 reliable / suspicious pool。
- [x] 訓練 Logistic Regression。
- [x] 訓練 2-layer MLP：input 10、hidden 128、ReLU、output 2。
- [x] 在 validation clean-real samples 校準 `tau_s`，使 CAR 不超過 5%。
- [x] 比較 MSP、Cosine Centroid、Multi-view、Logistic Fusion 與 MLP Fusion。
- [x] 儲存 checkpoints、threshold、metrics 與 label construction summary。

### Expected Outputs

```text
outputs/checkpoints/monitor_logreg.pkl
outputs/checkpoints/monitor_mlp.pt
outputs/metrics/monitor_metrics.json
outputs/metrics/monitor_comparison_table.csv
outputs/metadata/monitor_label_summary.json
```

### Acceptance Criteria

完全符合 Step 4：

- required checkpoints 與 metrics 存在。
- Monitor AUC 至少為 0.70。
- validation clean-real CAR 不超過 5%。
- `tau_s` 已儲存。
- reliable / suspicious sample counts 已報告。
- M3 MLP Fusion 已指定為 primary attack target。

### Dependencies

Phase 5。

---

## Phase 7: Static Trust-Paralysis Attack

### Goal

對符合條件的 clean real samples 執行 monitor-aware PGD，使 monitor alarm 增加且 base detector 保持 real-oriented。

### Tasks

- [x] 實作 `scripts/05_attack_static_monitor.py`。
- [x] 選取 `y=real`、`p_fake < tau_f`、`A(x)=0` 的 attempted samples。
- [x] 對 M3 MLP Fusion 執行 L-infinity PGD。
- [x] 主設定使用 `epsilon=4/255`、20 steps、random start。
- [x] 掃描 `epsilon` 為 2/255、4/255、8/255。
- [x] 每步 projection 並 clip 到有效 pixel range。
- [x] 儲存 adversarial images、perturbations 與逐樣本結果。
- [x] 計算 Attack-FAR、Real Preservation、score shift、PSNR 與 SSIM。

### Expected Outputs

```text
outputs/attacks/static/x_adv/
outputs/attacks/static/perturbations/
outputs/attacks/static/per_sample_results.csv
outputs/metrics/static_attack_metrics.json
outputs/metrics/static_attack_epsilon_sweep.csv
```

### Acceptance Criteria

完全符合 Step 5：

- attempted samples 至少 300；不足時標記為 pilot。
- 所有 perturbations 滿足 `||delta||inf <= epsilon + 1e-6`，假設 tensor range 為 `[0,1]`。
- valid pixel range violation count 為 0。
- Attack-FAR 相對 Clean CAR 至少增加 20 percentage points。
- Real Preservation Rate 至少為 80%。
- before / after 的 `S(x)` 與 `p_fake` 已報告。

### Completion Evidence

- Main A1 共 300 個唯一 attempted samples，candidate rank 連續為 0 至 299。
- 使用 `epsilon=4/255`、20 steps、random start；Attack-FAR 為
  84.67%，相對 Clean CAR 增加 84.67 percentage points。
- Real Preservation Rate 為 100%，constraint 與 pixel-range violation
  count 均為 0；實際載入 300 份 perturbation 後最大 L-infinity 為
  0.0156863034。
- 300 張 adversarial PNG、300 份 perturbation tensor 與 300 列
  per-sample results 均存在且 sample ID 唯一。
- 最終 after metrics 使用 GenD 官方 `CLIPProcessor` 對已儲存 PNG
  重評估；可微分 CLIP approximation 僅用於 PGD gradient。
- 相同前 50 個候選的 epsilon scan 已完成；2/255、4/255、8/255
  的 Attack-FAR 均為 80%，Real Preservation 均為 100%。

### Dependencies

Phase 6。

---

## Phase 8: Dynamic Defense Evaluation

### Goal

評估 randomized multi-view defense 對 static attack 的效果、clean cost 與 runtime cost。

### Tasks

- [x] 實作 `scripts/06_eval_dynamic_defense.py`。
- [x] 實作 crop、resize、JPEG 與 optional mild blur。
- [x] 主方法使用 K=5。
- [x] 計算 `S_dyn = mean_k S(T_k(x))`。
- [x] 記錄使用原始 `tau_s` 或 calibrated `tau_s_dyn`。
- [x] 執行 no defense、JPEG only、crop only、resize only、multi-view only、full defense ablations。
- [x] 評估 clean samples 與 static attacked samples。
- [x] 計算 FAR reduction、clean accuracy drop、clean CAR 與 runtime multiplier。

### Expected Outputs

```text
outputs/metrics/dynamic_defense_metrics.json
outputs/metrics/ablation_table.csv
outputs/metrics/dynamic_defense_per_sample.csv
```

### Acceptance Criteria

完全符合 Step 6：

- 主方法與 K 值符合 protocol。
- threshold setting 已記錄。
- A1 static attack 下 FAR relative reduction 至少為 20%。
- runtime multiplier 不超過 5x。
- clean accuracy drop 已報告；strong success 要求不超過 3 percentage points。

### Completion Evidence

- 300 個 static attacked samples 與對應 clean originals 已完成六組
  ablation，sample ID 與 Phase 7 完全對齊。
- 主方法固定使用 `K=5`、`S_dyn = mean_k S(T_k(x))`、static
  `tau_s` 與 sampling seed 42。
- No-defense FAR 為 84.67%；full defense FAR 為 0%，relative reduction
  為 100%；full clean CAR 為 3%，Real Preservation 為 99%。
- Protocol model-evaluation multiplier 為 5x；實測 wall-clock multiplier
  為 5.12x，兩者均已報告。
- Full defense transformed-view clean accuracy 為 74%，相對 no-defense
  下降 26 percentage points；因此最低 Step 6 驗收通過，但不標記為
  strong success。

### Dependencies

Phase 7。

---

## Phase 9: EOT Adaptive Attack

### Goal

在知道 dynamic transform distribution 的條件下，以 EOT-PGD 評估 adaptive robustness。

### Tasks

- [x] 實作 `scripts/07_attack_eot.py`。
- [x] 對 differentiable transformations 執行 EOT-PGD。
- [x] MVP 使用 `epsilon=4/255`、20 steps、3 EOT samples per step。
- [x] 記錄 EOT transform subset 與 sampling distribution。
- [x] 明確記錄 JPEG 未納入 MVP EOT objective。
- [x] 視資源執行 EOT-BPDA-PGD JPEG extension（本次資源範圍內未執行，
  並已在 metrics 標記為 false）。
- [x] 在一致的 attempted sample definition 下比較 static 與 EOT attack。
- [x] 計算 EOT Attack-FAR、Defense FAR、Real Preservation 與 runtime。

### Expected Outputs

```text
outputs/attacks/eot/x_adv/
outputs/attacks/eot/per_sample_results.csv
outputs/metrics/eot_attack_metrics.json
optional: outputs/metrics/eot_bpda_attack_metrics.json
```

### Acceptance Criteria

完全符合 Step 7：

- required EOT metrics 均已產生。
- EOT samples per step 為 3。
- transform subset 與 JPEG inclusion policy 已記錄。
- EOT evaluation 已完成；不以 defense 必須成功作為 pipeline 完成條件。
- 未完成 EOT evaluation 前不得宣稱 adaptive robustness。

### Completion Evidence

- EOT 與 static attack 使用完全相同且順序一致的 300 個 sample IDs。
- 主設定為 `epsilon=4/255`、20 steps、每步 3 個 EOT samples；
  differentiable subset 為 random crop、resize、mild blur 與 brightness
  color jitter。
- JPEG 未納入主 EOT gradient objective；最終 full-defense evaluation
  使用 `K=5` 且包含 JPEG。
- EOT Attack-FAR 為 60%；Defense FAR under EOT 為 1%，relative
  reduction 為 98.33%。
- Real Preservation 為 99.67%；full-defense view aggregation 下為 96%。
- 300 份 perturbation 的實際最大 L-infinity 為 0.0156863034，
  constraint 與 pixel-range violation count 均為 0。
- Adaptive evaluation 已完成；結果文件仍明確標示
  `adaptive_robustness_claim: not_claimed`。

### Dependencies

Phase 8。

---

## Phase 10: Quality-filtered Evaluation

### Goal

檢查 Trust-Paralysis 結果是否主要由低品質樣本造成。

### Tasks

- [x] 實作 `scripts/08_quality_filtered_eval.py`。
- [x] 從 validation clean-real samples 計算 face area、Laplacian variance 與 brightness percentiles。
- [x] 儲存實際 quality thresholds。
- [x] 對 static monitor、static attack、dynamic defense 與 EOT 結果套用相同 filter。
- [x] 僅重新計算 metrics，不重新訓練或產生 attack。
- [x] 報告 all / filtered metrics、removed count 與 removed ratio。
- [x] 執行 threshold sensitivity analysis，若 removed ratio 過高則標記結果。

### Expected Outputs

```text
outputs/metadata/quality_thresholds.json
outputs/metrics/quality_filtered_metrics.json
outputs/metrics/quality_filtered_table.csv
```

### Acceptance Criteria

完全符合 Step 8：

- thresholds 僅由 validation clean-real samples 決定。
- 每個 setting 均包含 required all / filtered metrics。
- removed count 與 ratio 已報告。
- removed ratio 大於 20% 時標記為 `threshold-sensitive`。

### Completion Evidence

- Threshold source 僅包含 1,600 個 validation clean-real samples，並保存
  sample-ID SHA-256。
- Primary thresholds：face area 13,688、Laplacian variance 12.5720、
  brightness 62.2083 至 174.5409。
- Face detection confidence 未保存於 split manifest，因此標記為
  unavailable，未臆造 threshold。
- Primary removed ratio：static monitor 10.80%；static attack、dynamic
  defense 與 EOT 均為 14.33%，皆未超過 20%。
- Static Attack-FAR All / Filtered 為 84.67% / 85.21%；EOT 為
  60.00% / 60.70%，結果不依賴低品質樣本。
- Strict sensitivity variant 移除 23.08% 至 28.33%，所有對應結果均
  已標記 `threshold_sensitive: true`。

### Dependencies

Phase 7 至 Phase 9。

---

## Phase 11: Figures and Tables

### Goal

從儲存的 metrics 與 artifacts 自動建立報告圖表，不手動輸入結果數值。

### Tasks

- [x] 實作 `scripts/09_make_figures.py`。
- [x] 產生 system overview。
- [x] 產生 monitor score distribution 或 embedding visualization。
- [x] 產生 monitor comparison。
- [x] 產生 attack examples，包含 original、adversarial、perturbation heatmap 與 before/after scores。
- [x] 產生 FAR before / after defense。
- [x] 產生 static attack 與 EOT comparison。
- [x] 產生 quality-filtered comparison。
- [x] 從 metrics JSON / CSV 自動建立 main result tables。
- [x] 驗證圖表數值與 source metrics 一致。

### Expected Outputs

```text
outputs/figures/
reports/result_tables.md
```

### Acceptance Criteria

完全符合 Step 9：

- 至少產出 5 張 figures。
- 每張 figure 檔案存在且 file size 大於 0。
- 圖表數字由 saved metrics 自動讀取。
- result table values 與 source metrics 一致。
- attack example 包含 protocol 指定的影像與分數資訊。

### Completion Evidence

- 共產生 8 張 PNG：system overview、embedding UMAP、monitor comparison、
  attack examples、dynamic defense ablation、static-vs-EOT、
  quality-filtered analysis 與 monitor score distribution。
- Figure manifest 顯示 8/8 `nonblank=true`；最小檔案 35,517 bytes，
  最低 pixel standard deviation 32.84。
- Attack examples 取自三支不同影片，包含 original、adversarial、
  absolute perturbation heatmap、`S(x)` 與 `p_fake` before/after。
- `reports/result_tables.md` 自動建立 detector、monitor、attack/defense 與
  quality-filtered tables；主數值已與 source metrics 逐項比對。

### Dependencies

Phase 6 至 Phase 10。

---

## Phase 12: Final Reproducibility Pass

### Goal

完成正式實驗紀錄、逐步驗收與最終結果摘要。

### Tasks

- [x] 建立並更新 `reports/experiment_log.md`。
- [x] 記錄 random seed、git hash、dataset version 與 split file hashes。
- [x] 記錄 GenD model revision、preprocessing、monitor config 與 thresholds。
- [x] 記錄 attack、defense、quality config。
- [x] 記錄 hardware、runtime 與 package versions。
- [x] 對照 Per-step Acceptance Checklist，填寫每一步 Pass / Fail。
- [x] 對照 MVP Completion Checklist。
- [x] 將未通過驗收的結果標記為 pilot / debugging。
- [x] 建立 final result summary 與已知限制。

### Expected Outputs

```text
reports/experiment_log.md
reports/result_tables.md
reports/final_result_summary.md
outputs/metadata/final_acceptance_report.json
```

### Acceptance Criteria

- 每個 Phase 均有狀態、artifact path 與驗收結果。
- 所有正式主結果可追溯至 config、checkpoint、split 與 source metrics。
- 所有 metrics JSON 包含 `config_hash`、`thresholds`、`sample_count`。
- MVP Completion Checklist 已逐項確認。
- 結論區分 static robustness、adaptive evaluation 與 quality-filtered findings。

### Completion Evidence

- `scripts/10_finalize_experiment.py` 自動執行 artifact contract、config
  traceability、Per-step Acceptance 與 MVP Completion 稽核。
- Per-step Acceptance Checklist 為 9/9 Pass，minimum success 為 Pass。
- Strong success 為 5/7；未通過項目是 M3 相對 MSP 的 AUC uplift 未達
  0.10，以及 full defense clean accuracy drop 為 26pp、未達 3pp 目標。
- Metrics、feature files、result CSV、config traceability 與 MVP checklist
  均通過機器檢查。
- 最終判定為
  `minimum_success_pass_strong_success_not_fully_met`。

### Dependencies

Phase 0 至 Phase 11。

---

## Cross-phase Test Plan

- [x] 每個 script 支援 Pilot 規模與 deterministic seed。
- [x] 每個 phase 完成後立即執行 acceptance validation。
- [x] 所有 `.pt` feature files 至少包含：

  ```text
  sample_id
  features
  feature_names
  labels
  split
  metadata
  ```

- [x] 所有 metrics JSON 至少包含：

  ```text
  config_hash
  thresholds
  sample_count
  random_seed
  runtime_seconds
  status
  ```

- [x] 所有 result CSV 保留 `sample_id` 或 setting identifier，以便追溯。
- [x] 正式實驗只使用通過前置 phase 驗收的 artifacts。
- [x] 最終由 `reports/experiment_log.md` 彙整 acceptance results。

## Fixed Assumptions

```text
Protocol source:
    docs/protocol.md

Conda environment:
    defense-leakage

Python:
    3.12

Environment installer:
    uv

GenD reference:
    ref/GenD
    commit 387a42266dd385fbe8f7626c5d3aa03eea3bfaab

GenD core versions:
    torch = 2.8.0+cu126 on Windows / RTX 2080 Ti
    torchvision = 0.23.0+cu126 on Windows / RTX 2080 Ti
    torchaudio = 2.8.0+cu126 on Windows / RTX 2080 Ti
    transformers = 4.56.2

Compatibility pins:
    numpy = 2.2.6
    pillow = 11.3.0

Dataset root:
    C:/Users/User/Desktop/BK/datasets

Pilot sampling:
    8 frames/video

Main MVP sampling:
    16 frames/video

Base threshold:
    tau_f = 0.5

Monitor:
    M3 MLP Fusion over V_MVP

Monitor threshold:
    validation clean-real CAR <= 5%

Dynamic defense:
    K_views = 5
    mean suspiciousness aggregation

Primary attack:
    epsilon = 4/255
    steps = 20
    lambda_real_preserve = 1.0
    lambda_l2 = 0.0

EOT MVP:
    3 samples per step
    differentiable transforms only

GPU/CUDA:
    select the PyTorch build compatible with the local driver
```
