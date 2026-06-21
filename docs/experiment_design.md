# Defense Leakage in Deepfake Detection
## False-Alarm Attacks on Post-hoc Reliability Monitors and Dynamic Test-Time Defense

---

## 1. 文件定位

本文件是本研究的**完整實驗設計文件**，用於定義研究問題、系統架構、威脅模型、可靠性監測器設計、攻擊與防禦方法、評估指標與成功判準。

另一份 `protocol.md` 則作為實作執行手冊，負責定義腳本順序、輸入輸出、MVP 設定與實驗紀錄規範。

---

## 2. 研究主題

本研究探討 Deepfake 偵測系統中的 **Defense Leakage** 問題。

在實務部署中，Deepfake 偵測系統不只包含 Real/Fake 分類器，也可能包含一個後置的可靠性監測器，用於判斷本次輸入是否可被信任、是否需拒絕處理、或是否需交由人工覆核。

本研究的核心問題是：

> 當 Post-hoc Reliability Monitor 的特徵規則、模型權重或決策閾值被白箱攻擊者得知後，攻擊者是否能針對該監測器製造大量誤報，使乾淨且真實的影像被錯誤標記為 suspicious / unreliable？

本研究將此類攻擊定義為：

> **Trust-Paralysis Attack**：一種 false-alarm-oriented adaptive attack。攻擊者不以讓 fake 逃過偵測為主要目標，而是讓 real content 被 reliability monitor 錯誤觸發警報。

---

## 3. 核心概念

傳統 Deepfake evasion attack：

```text
fake image → small perturbation → detector predicts real
```

Trust-Paralysis Attack：

```text
real image → small perturbation → detector remains real-oriented
                                  → reliability monitor raises alarm
```

本研究不直接測量人類心理層面的 trust，而是以以下 operational metrics 作為代理：

```text
Clean Alarm Rate, CAR
Attack False Alarm Rate, Attack-FAR
Defense FAR Reduction
Quality-filtered Attack-FAR
Runtime Cost Multiplier
```

---

## 4. Base Detector 設計

### 4.1 主基底檢測器

第一階段 MVP 採用：

```text
Pretrained GenD_CLIP_L_14
```

作為 frozen base detector。

若算力不足或需自訓版本，延伸選項為：

```text
GenD-style CLIP-B/16
```

### 4.2 選擇 GenD 的原因

GenD 適合作為本研究 base detector，原因如下：

```text
1. 基於 CLIP / ViT 類 foundation vision encoder。
2. 專門針對 Deepfake cross-benchmark generalization。
3. 產生 L2-normalized image embedding，適合超球面距離分析。
4. 預訓練權重可直接使用，可降低第一階段訓練成本。
5. ViT 架構可支援後續 Inside-Out / CSS 類內部機制分析。
```

### 4.3 Detector 對照組

| Detector | 用途 |
|---|---|
| GenD_CLIP_L_14 pretrained | 主 base detector |
| CLIP + Linear Probe | 最簡 baseline |
| GenD-style CLIP-B/16 | 算力友善版本 |
| Effort-style CLIP | 可選 strong baseline |
| GenD-DINO / GenD-PE | 延伸實驗 |

---

## 5. Formal Definitions

### 5.1 Base Detector

令：

```text
x = input image or video frame
y ∈ {real, fake}
f(x) = base deepfake detector
```

Detector 輸出：

```text
f(x) → p_fake(x)
```

若：

```text
p_fake(x) < τ_f
```

則稱 `x` 為 **real-oriented**。

---

### 5.2 GenD Embedding

令：

```text
z(x) ∈ R^d
```

為 GenD / CLIP encoder 產生的 L2-normalized image embedding。

由於：

```text
||z(x)||_2 = 1
```

因此此特徵空間可視為 hyperspherical embedding space。這使得以下指標特別重要：

```text
cosine distance
angular margin
class centroid distance
nearest-neighbor distance
multi-view angular variance
```

---

### 5.3 Post-hoc Reliability Monitor

可靠性監測器定義為：

```text
m(V(x)) → S(x)
```

其中：

```text
V(x) = monitor feature extractor
S(x) ∈ [0, 1] = suspiciousness score
```

警報決策為：

```text
A(x) = 1[S(x) ≥ τ_s]
```

其中：

```text
A(x) = 1: suspicious / unreliable alarm is triggered
A(x) = 0: no alarm
τ_s = suspiciousness threshold
```

本研究避免使用「信心分數」作為主概念。Softmax confidence、MSP、entropy 僅作為 baseline feature，不等同 reliability。

---

## 6. Research Questions

### RQ1: Reliability Monitoring

Post-hoc reliability monitor 是否能區分 reliable 與 unreliable / suspicious samples？

### RQ2: Defense Leakage

當 reliability monitor 的規則與模型被攻擊者得知後，攻擊者是否能提高 clean real samples 的 alarm rate？

### RQ3: Trust-Paralysis Attack

攻擊者是否能產生視覺上接近原圖、base detector 仍判為 real-oriented、但 reliability monitor 觸發 alarm 的樣本？

### RQ4: Dynamic Test-Time Defense

多視角隨機前處理與投票是否能降低 static monitor-aware attack 的 Attack-FAR？

### RQ5: Adaptive Robustness

當攻擊者知道 dynamic defense 的隨機分佈並使用 EOT-PGD 時，dynamic defense 是否仍保有部分效果？

### RQ6: Quality-filtered Validity

排除低品質或不可判讀樣本後，Trust-Paralysis Attack 的效果是否仍存在？

---

## 7. Threat Model

### A0: Non-adaptive Attacker

攻擊者只知道 base detector，並只攻擊 real/fake output。

### A1: Static Monitor-aware Attacker

攻擊者知道：

```text
base detector architecture and weights
monitor feature extractor V(x)
monitor model m
suspiciousness score S(x)
alarm threshold τ_s
static preprocessing pipeline
```

攻擊者直接最佳化 `S(x_adv)`。

### A2: Dynamic-defense-aware Adaptive Attacker

攻擊者額外知道：

```text
dynamic defense algorithm
transformation family
number of views K
aggregation rule
```

但不知道：

```text
per-query random seed
actual sampled route at inference time
server-side secret key, if used
```

攻擊者使用 EOT-PGD 最佳化：

```text
E_{T ~ D}[S(T(x_adv))]
```

---

## 8. System Architecture

```text
Input image / frame
        │
        ▼
[1] GenD Base Detector f(x)
        │
        ├── p_fake(x)
        ├── logits
        └── normalized embedding z(x)
        │
        ▼
[2] Post-hoc Reliability Monitor m(V(x))
        │
        ├── suspiciousness score S(x)
        └── alarm decision A(x)
        │
        ▼
[3] Dynamic Test-Time Defense
        │
        ├── randomized preprocessing
        ├── multi-view inference
        ├── optional dynamic gradient route
        └── consensus-based alarm decision
```

第一階段不加入 Quality Gate。低品質影像只在最後進行 post-hoc quality-filtered evaluation。

---

## 9. Dataset Plan

### 9.1 建議資料集

Primary：

```text
FaceForensics++
Celeb-DF-v2
```

Optional：

```text
DFDC subset
WildDeepfake
DeeperForensics
```

### 9.2 MVP 設定

```text
Base detector: pretrained GenD_CLIP_L_14
Monitor train / validation: FaceForensics++ subset
Cross-dataset test: Celeb-DF-v2 subset
```

Pilot scale：

```text
Real train frames: 1,000–5,000
Fake train frames: 1,000–5,000
Real validation frames: 500–1,000
Fake validation frames: 500–1,000
Real test frames: 500–1,000
Fake test frames: 500–1,000
```

### 9.3 Split Rule

必須採用 video-level split：

```text
Train: 70%
Validation: 10%
Test: 20%
```

禁止同一支影片的不同 frame 同時出現在 train/test。

---

## 10. Post-hoc Reliability Monitor Families

所有 monitor 的輸出皆統一為：

```text
S(x) = suspiciousness score
A(x) = 1[S(x) ≥ τ_s]
```

### M0: Output-only Baselines

使用 logits / output probability：

```text
p_fake(x)
MSP
entropy
logit margin
energy score
```

Energy score：

```text
E(x) = -T · logsumexp(logits(x) / T)
```

Energy score 的方向必須在 validation set 校準，使得轉換後的 `S_energy(x)` 越高代表越 suspicious。

---

### M1: Hyperspherical Embedding Distance Monitors

使用 GenD 的 L2-normalized embedding `z(x)`。

Candidate features：

```text
cosine distance to real centroid
cosine distance to fake centroid
angular margin
distance margin
kNN distance
nearest-neighbor Trust Score
Mahalanobis-style distance with shrinkage covariance
```

MVP 主特徵採用 cosine centroid / angular margin，而非直接將 Mahalanobis 視為主方法。

Class centroid：

```text
μ_real = mean normalized embedding of clean real training samples
μ_fake = mean normalized embedding of clean fake training samples
```

Cosine distance：

```text
d_real(x) = 1 - cos(z(x), μ_real)
d_fake(x) = 1 - cos(z(x), μ_fake)
d_margin(x) = d_real(x) - d_fake(x)
```

Trust Score 可作為 feature，但主輸出仍統一轉為 suspiciousness score `S(x)`。

---

### M2: Multi-view Consistency Monitor

對同一張影像產生 K 個 mild transformed views：

```text
T_1(x), T_2(x), ..., T_K(x)
```

Transformations：

```text
random crop
random resize
JPEG compression
mild blur
mild color jitter
horizontal flip, if appropriate
```

Features：

```text
mean p_fake over views
variance of p_fake over views
max-min p_fake gap
prediction disagreement rate
mean pairwise cosine distance between embeddings
mean d_margin over views
variance d_margin over views
```

MVP：

```text
K = 5
```

---

### M3: Multi-Feature Suspiciousness Monitor

第一階段主 monitor。

輸入：

```text
V(x) = [
    output features,
    energy score,
    hyperspherical distance features,
    Trust Score feature,
    multi-view consistency features
]
```

模型：

```text
Logistic Regression
2-layer MLP
```

輸出：

```text
S(x) = P(unreliable | V(x))
```

---

### M4: Gradient / Introspective Monitor

第二階段 extension。

Possible gradient features：

```text
classifier-head gradient norm
LayerNorm gradient norm
last-block gradient statistics
layer-wise gradient L2 norm
squared gradient norm
```

MVP 不建議使用，因為 GenD_CLIP_L_14 上計算成本與攻擊難度較高。

---

### M5: ViT Internal-shift / Circuit Monitor

延伸實驗，適合 batch-level 或 distribution-level analysis。

Candidate metrics：

```text
attention entropy shift
layer-wise CLS representation shift
attention map distance
Inside-Out-style Circuit Shift Score, CSS
```

不作為 sample-level `S(x)` 主監測器。

---

## 11. MVP 10-D Feature Definition

第一階段 MVP 可以固定一個 10 維核心特徵向量：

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

分組：

```text
Output-based features: 2D
Hyperspherical angular-margin features: 3D
Multi-view consistency features: 5D
```

MVP monitor：

```text
Logistic Regression(V_MVP)
2-layer MLP(V_MVP), hidden=128, ReLU
```

---

## 12. Trust-Paralysis Attack

### 12.1 Definition

給定 clean real image `x`，生成：

```text
x_adv = x + δ
```

目標：

```text
x_adv visually close to x
f(x_adv) remains real-oriented
S(x_adv) ≥ τ_s
```

### 12.2 Success Criteria

攻擊成功需同時滿足：

```text
1. x is a clean real image.
2. f(x) originally predicts real.
3. A(x) = 0 before attack.
4. ||δ||∞ ≤ ε.
5. x_adv remains within valid image range.
6. f(x_adv) remains real-oriented.
7. A(x_adv) = 1 after attack.
```

### 12.3 Objective

等價寫法一：最大化 suspiciousness score：

```text
maximize S(x_adv)
```

等價寫法二：若使用 gradient descent，最小化：

```text
L_attack =
    CE(m(V(x_adv)), y_suspicious)
    + λ1 · CE(f(x_adv), y_real)
    + λ2 · ||x_adv - x||2
```

其中：

```text
first term: pushes monitor toward suspicious / unreliable
second term: preserves base detector real-oriented output
third term: controls perturbation magnitude
```

Primary attack：

```text
PGD under L∞ constraint
```

Suggested parameters：

```text
ε ∈ {2/255, 4/255, 8/255}
steps ∈ {10, 20, 40}
random_start = true
step_size = ε / 4 or 2ε / steps
```

---

## 13. Dynamic Test-Time Defense

### 13.1 Randomized Preprocessing

候選 transformations：

```text
JPEG quality: {60, 70, 80, 90, 100}
resize scale: {0.9, 1.0, 1.1}
crop ratio: {0.85, 0.9, 0.95, 1.0}
Gaussian blur σ: {0, 0.3, 0.5}
mild color jitter
```

### 13.2 Multi-view Inference

產生：

```text
K ∈ {3, 5, 7}
```

每個 view 計算：

```text
p_fake(T_k(x))
z(T_k(x))
S(T_k(x))
A(T_k(x))
```

Aggregation：

```text
mean suspiciousness score
majority alarm vote
max suspiciousness score
variance-aware abstention
```

MVP：

```text
K = 5
mean S(x) or majority alarm vote
```

---

## 14. Adaptive EOT Attack

若 defense 含隨機性，必須測 EOT attack。

EOT objective：

```text
maximize E_{T ~ D}[S(T(x_adv))]
```

Required attack settings：

```text
A0: PGD against base detector only
A1: PGD against static reliability monitor
A2: EOT-PGD against dynamic reliability monitor
```

若 dynamic defense 只在 A1 下有效，但 A2 下失效，需誠實報告它主要對 non-adaptive attack 有效。

---

## 15. Metrics

### Base Detector

```text
Accuracy
AUC
Average Precision
F1-score
Real Recall
Fake Recall
Equal Error Rate
```

### Reliability Monitor

```text
Reliability AUC
Monitor Accuracy
Clean Alarm Rate, CAR
Unreliable Recall
False Reliable Rate
Alarm Calibration Error
```

Clean Alarm Rate：

```text
CAR =
    # clean real samples with A(x)=1
    /
    # clean real samples
```

### Trust-Paralysis Attack

Primary metric：

```text
Attack-FAR =
    # attacked real samples with A(x_adv)=1
    /
    # attacked real samples
```

Additional：

```text
Mean Suspiciousness Score
Real Preservation Rate
Perturbation L∞ norm
PSNR
SSIM
LPIPS, if available
```

Real Preservation Rate：

```text
# samples where f(x_adv) remains real-oriented
/
# attacked samples
```

### Dynamic Defense

```text
FAR before defense
FAR after defense
FAR reduction
Clean accuracy drop
Runtime cost multiplier
Abstention rate
```

FAR Reduction：

```text
(Attack-FAR_static - Attack-FAR_defended) / Attack-FAR_static
```

### Quality-filtered Metrics

Quality filtering 僅在 post-hoc evaluation 使用。

報告：

```text
All-sample result
Quality-filtered result
Removed-sample ratio
```

Quality-filtered Attack-FAR：

```text
# usable attacked real samples with A(x_adv)=1
/
# usable attacked real samples
```

---

## 16. Quality-filtered Evaluation

### 16.1 Design Decision

第一階段不把 Quality Gate 納入訓練、攻擊或防禦流程。

Quality filtering 僅作為最後的 post-hoc analysis，用來檢查：

> Trust-Paralysis effect 是否只是低品質樣本造成的假象？

### 16.2 Suggested Quality Criteria

```text
face crop width < threshold
face crop height < threshold
Laplacian blur score < threshold
mean brightness too low
mean brightness too high
face detection confidence too low, if available
```

MVP：

```text
face crop size
Laplacian variance
brightness range
```

---

## 17. Experiment Matrix

| Experiment | Purpose | Main Input | Main Output |
|---|---|---|---|
| Exp0 | GenD detector sanity check | FF++ / CDF-v2 | Detector AUC / Accuracy |
| Exp1 | Cross-dataset generalization | FF++ → CDF-v2 | AUC drop |
| Exp2 | Monitor baseline comparison | Clean / corrupted / cross-dataset | Reliability AUC / CAR |
| Exp3 | Static Trust-Paralysis Attack | Clean real samples | Attack-FAR |
| Exp4 | Dynamic defense against static attack | Static attacked samples | FAR reduction |
| Exp5 | EOT adaptive attack | Dynamic defense setting | Attack-FAR under EOT |
| Exp6 | Defense ablation | All settings | Component-wise FAR / cost |
| Exp7 | Quality-filtered evaluation | Saved outputs | Filtered metrics |
| Exp8 | Optional gradient monitor | GenD gradients | Gradient monitor performance |
| Exp9 | Optional circuit-shift analysis | ViT internals | Batch-level shift score |

---

## 18. Inside-Out-style Extension

當 MVP 完成後，可加入 ViT 內部機制分析。

### Exp2.5: Circuit Shift Monitor

目的：

```text
測試 clean, cross-dataset, compressed, attacked batches 是否產生 CSS increase。
```

CSS 定位為：

```text
batch-level post-deployment shift monitor
```

不作為 sample-level `S(x)` 主監測器。

### Exp5.5: Circuit Rewiring Analysis

目的：

```text
分析 Trust-Paralysis Attack 是真的改變了 ViT 內部計算路徑，
還是只把 embedding / monitor feature 推過 threshold。
```

---

## 19. Success Criteria

### Minimum Success

```text
1. 至少一種 monitor AUC > random baseline。
2. Static monitor-aware PGD 顯著提高 Attack-FAR。
3. Dynamic defense 在 A1 static attack 下能降低 Attack-FAR。
4. EOT attack 會削弱 dynamic defense。
5. 報告 quality-filtered metrics。
```

### Strong Success

```text
1. M1/M2/M3 明顯優於 output-only M0。
2. Dynamic defense 在 EOT attack 下仍有部分 FAR reduction。
3. Clean performance drop 可接受。
4. Runtime cost 可接受。
5. Quality-filtered 後效果仍存在。
6. 結果可跨資料集或 monitor family 泛化。
```

---

## 20. Ethical Scope

本研究僅限離線 benchmark 與學術評估。

禁止：

```text
attack commercial deepfake detection systems
target private individuals
generate or distribute harmful manipulated media
provide instructions for evading real-world detection platforms
claim complete robustness without adaptive evaluation
```

允許：

```text
evaluate detector reliability on public benchmarks
study false alarms in controlled settings
compare static and adaptive attack settings
develop safer reliability monitoring methods
```

---

## 21. One-sentence Contribution Statement

This project studies defense leakage in deepfake detection by using a GenD-style CLIP detector as the base model, evaluating post-hoc reliability monitors over hyperspherical embeddings, showing that leaked monitors may be vulnerable to false-alarm-oriented adaptive attacks, and testing whether dynamic test-time defense can reduce attack-induced alarm rates under both static and adaptive attack settings.
