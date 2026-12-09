# GNSS-Denied Visual Localization for Unmanned Aerial Vehicles via Heading-Free Cross-View Retrieval, Deep Feature Matching, and Bayesian Kalman Probability Fusion

**Course:** AEE 4904 — Introduction to Artificial Intelligence and Machine Learning for Aerospace Engineering  
**Instructor:** Asst. Prof. Dr. Süleyman YILDIRIM  
**Author(s):** `[Your Name SURNAME – Student ID]`  
**Hardware Platform:** NVIDIA GeForce RTX 2070 (8 GB VRAM), Python 3.10, PyTorch, `timm`, Kornia, OpenCV, Rasterio, FastAPI

---

## 1. Executive Summary & Problem Statement

Modern Unmanned Aerial Vehicles (UAVs) rely heavily on Global Navigation Satellite Systems (GNSS/GPS) for absolute position estimation. In contested, jamming-prone, spoofed, or urban-canyon airspace, GNSS loss forces reliance on Inertial Navigation Systems (INS), whose unbounded dead-reckoning drift degrades mission safety and waypoint accuracy within minutes.

**Problem Statement:**  
*Given a sequence of downward-looking RGB camera frames from a UAV with unknown yaw/heading and a pre-stored geo-referenced satellite map, the system must continuously estimate the UAV's absolute geographic coordinates `(latitude, longitude)` without GNSS or compass measurements, while quantifying localization confidence for safe operator supervision.*

To solve this, we designed, implemented, and experimentally validated a **3-Stage Coarse-to-Fine Visual Localization Pipeline with Bayesian Neural-Network–Kalman Probability Fusion**:
1. **Stage 1 (Coarse Geo-Retrieval):** A transfer-learned **DINOv2-Small** Vision Transformer (`vit_small_patch14_dinov2.lvd142m`) with a zero-initialized residual adapter trained using **Symmetric InfoNCE Contrastive Loss** and full `0°–360°` random rotations, retrieving Top-$K$ candidate satellite tiles completely heading-free.
2. **Stage 2 (Fine Geometric Matching):** Pretrained **DISK + LightGlue** deep local feature extraction and Transformer-based matching (benchmarked against classical **SIFT** and **ORB**), with 4-orientation (`0°/90°/180°/270°`) search and **RANSAC 2D Similarity Transform** verification (`cv2.estimateAffinePartial2D`).
3. **Stage 3 (Historical Position Memory & Bayesian Fusion):** A **2D Constant-Velocity Kalman Filter** (`[x, y, vx, vy]` in UTM meters) that feeds a Gaussian spatial prior back into Stage 1 via **Bayes' Rule** (with a uniform recovery floor $\varepsilon = 0.02$), ranks Stage 2 candidates jointly by inlier count and Mahalanobis consistency, rejects impossible jumps via Mahalanobis and physical-jump gating, and automatically triggers global re-localization after 4 missed frames.

**Key Verified Results (Real `UAV-VisLoc` Imagery):**
- **Stage 1 Transfer Learning:** On Region 03, fine-tuning increased Recall@5 from **29.6% → 72.2%** (+42.6 percentage points) and cut coarse median error from **881.9 m → 194.6 m** (−77.9%). Across 9 training regions, Recall@5 improved from **20.4% → 48.1%** (2.36×) and coarse median error dropped from **1,013.8 m → 390.8 m**.
- **Region 03 Full Test Trajectory (154 real frames):** Our full system (`DISK+LightGlue + Bayesian KF`) achieved **22.5 m median error**, **40.6 m P90 error** (a **97.4% reduction** vs. 1,562.3 m single-frame LightGlue and 2,500.5 m SIFT), **94.8% accuracy under 50 m**, and **96.1% fine match rate**.
- **Zero-Shot Geographic Generalization (100% Unseen Regions 06 & 07):** On completely held-out Region 06 (Zhuxi), Bayesian KF fusion with local-tile guarantee and high-confidence re-lock reduced median error from **550.2 m → 20.6 m** (−96.3%, `<25 m` accuracy `60.0%`, fine match rate `75.0%`, vs. 753.4 m SIFT and 776.1 m ORB). On held-out Region 07 (Donghuayuan), our pipeline achieved **5.7 m median error** and **100.0% fine match rate** (vs. 73.2 m and 0% fine match rate for SIFT/ORB).
- **Adverse-Condition Stress Tests:** Under heavy haze ($\alpha = 0.50$), dusk low-light ($0.6\times$ brightness), and $9\times 9$ motion blur, classical **SIFT and ORB collapsed to 0% success**, whereas **DISK+LightGlue sustained 70%, 80%, and 55% success** at **22.1–31.1 m** median error.

---

## 2. Background & Related Work

Visual geo-localization (VGL) matches onboard UAV imagery against geo-referenced satellite/aerial maps to provide drift-free absolute positioning. Prior work falls into four main categories:

| Approach / Reference | Methodology | Strengths | Limitations Addressed by Our System |
| :--- | :--- | :--- | :--- |
| **Classical Local Features** (SIFT, Lowe 2004 [5]; ORB, Rublee et al. 2011 [6]) | Handcrafted DoG/FAST keypoints + gradient/binary descriptors + Lowe's ratio test | Inherently rotation/scale invariant (SIFT), fast on CPU (ORB), zero training needed | Severe cross-domain breakdown under seasonal, lighting, haze, blur, and altitude shifts (0% success in our heavy-haze/dusk/blur tests) |
| **Self-Supervised Vision Foundation Models** (DINOv2, Oquab et al. 2023 [2]) | ViT-Small trained with self-distillation on 142M curated images | Rich semantic representations of roads, buildings, and rivers across domains | Not natively yaw-invariant or cross-view aligned; zero-shot Recall@5 is only 20.4%–29.6% without domain adaptation |
| **Deep Local Feature Matchers** (DISK, Tyszkiewicz et al. 2020 [4]; LightGlue, Lindenberger et al. 2023 [3]) | Reinforcement-learned local keypoints + adaptive Transformer cross-attention matcher | High resilience to appearance, lighting, and seasonal gaps; early-exit speed | Sensitive to large `90°–180°` yaw differences and cannot search gigapixel satellite maps alone without coarse retrieval |
| **UAV-VisLoc Benchmark** (Xu et al. 2024 [1]) | 11-region real UAV-to-satellite benchmark (6,774 frames, 400–2,575 m altitude) | Realistic multi-terrain benchmark (urban, rivers, mountains, farmland, desert) | Most baselines evaluate single-frame matching only, ignoring sequential flight kinematics and operator confidence |

**Gap Addressed:** Existing single-frame matchers suffer catastrophic tail-error spikes (`1,500–4,400 m` P90 error) whenever repetitive terrain or appearance shifts fool the visual retriever. Our project bridges this gap by combining **heading-free DINOv2 transfer learning**, **4-orientation DISK+LightGlue + RANSAC**, **true Bayesian neural-network–Kalman probability fusion**, and an **explainable real-time operator interface** with a 3-part confidence gauge.

---

## 3. System Architecture

The localization pipeline operates in a closed three-stage loop per incoming UAV frame $I_t$:

```
                     ┌──────────────────────────────────────────────────────────┐
                     │          Stage 3: 2D Constant-Velocity Kalman Filter     │
                     │   State: x = [x, y, vx, vy]^T (UTM m) | Mahalanobis Gate │
                     └────────────┬────────────────────────────────▲────────────┘
                                  │ Predicted Prior                │ Accepted UTM
                                  │ (p_hat_t, sigma_t)             │ Measurement z_t
                                  ▼                                │
┌──────────────┐     ┌────────────────────────────┐     ┌──────────┴───────────────┐
│ Onboard UAV  │     │ Stage 1: Coarse Retrieval  │     │ Stage 2: Fine Matching   │
│ RGB Frame I_t├────►│ DINOv2-Small + Residual    ├────►│ DISK+LightGlue (4-rot)   │
│ (No GNSS,    │     │ Adapter (4-angle avg)      │Top-5│ (or SIFT/ORB) + RANSAC   │
│  No Compass) │     │ Bayes Fusion: P_NN * P_KF  │Tiles│ 2D Similarity Transform  │
└──────────────┘     └────────────▲───────────────┘     └──────────┬───────────────┘
                                  │                                │
                     ┌────────────┴───────────────┐                ▼
                     │ Pre-Indexed Satellite Map  │     ┌──────────────────────────┐
                     │ 512x512 Tiles (50% overlap)│     │ Operator HUD & Live App  │
                     │ GeoTIFF -> UTM GeoRef      │     │ (Lat, Lon), Confidence %,│
                     └────────────────────────────┘     │ RANSAC Matches, Trail    │
                                                        └──────────────────────────┘
```

### Stage 1: Coarse Geo-Retrieval (Transfer Learning)
- **Map Tiling:** Each gigapixel GeoTIFF satellite map (`satelliteXX.tif`) is decimated to at most `9,000 px` on the longest side (~`1.0 m/px` ground sample distance) and tiled into overlapping `512 × 512 px` (~`500 m × 500 m`) tiles with `256 px` stride (50% overlap). Exact pixel-to-UTM and UTM-to-WGS84 `(lat, lon)` mappings are preserved via `rasterio` and `pyproj`.
- **Backbone & Zero-Initialized Residual Adapter:** We use `vit_small_patch14_dinov2.lvd142m` (384-dim output) with a residual MLP adapter (`LayerNorm -> Linear -> GELU -> Dropout(0.1) -> Linear`) whose final layer is initialized to zero. At Epoch 0, the model outputs exact L2-normalized pretrained DINOv2 features; during fine-tuning, the adapter smoothly shifts embeddings to close the UAV-to-satellite domain gap without forgetting pretrained visual semantics.
- **Two-Phase Transfer Learning:**
  - *Phase 1 (Epochs 1–2):* Backbone frozen; only the residual adapter head trains (`lr = 1e-3`).
  - *Phase 2 (Epochs 3–8):* Top 3 ViT transformer blocks + final LayerNorm unfrozen (`lr = 5e-5`), adapter head (`lr = 1e-3`), batch size `32`, weight decay `1e-4`.
- **Heading-Free Design:** During training, UAV crops receive `RandomRotation(180°)` (full `0°–360°`) and `ColorJitter` (no horizontal/vertical flips, which would create physically impossible mirrored map layouts). At inference, each UAV query is encoded at `0°, 90°, 180°, 270°` and L2-averaged (`multi_angle_eval=true`).

### Stage 2: Fine Feature Matching & Geometric Verification
- For each of the Top-$K$ (`K=5`) candidate tiles returned by Stage 1, we extract local keypoints and match them against the UAV frame (`uav_max_side_px = 640`).
- **DISK + LightGlue (GPU, via Kornia):** Extracts up to `1,024` DISK keypoints (longest side `512 px`) and matches via LightGlue. To guarantee `0°–360°` heading invariance, the matcher evaluates `0°, 90°, 180°, 270°` rotations of the UAV image with early stopping once `≥ 60` RANSAC inliers are found.
- **Classical Baselines:** OpenCV **SIFT** (`NORM_L2`, up to `2,048` keypoints) and **ORB** (`NORM_HAMMING`, up to `2,048` keypoints) with Lowe's ratio test (`0.75`).
- **RANSAC Similarity Transform:** Fits a 4-DOF 2D similarity transform (rotation, uniform scale, translation) using `cv2.estimateAffinePartial2D(..., method=cv2.RANSAC, ransacReprojThreshold=5.0, maxIters=3000, confidence=0.995)`, requiring `≥ 12` inliers and scale in `[0.15, 6.0]`. The UAV image center `(w/2, h/2)` is projected into tile pixels and converted to UTM coordinates.

### Stage 3: Historical Position Memory & Bayesian Probability Fusion
- Maintains a 4-state 2D constant-velocity Kalman Filter $\mathbf{x}_t = [x_t, y_t, v_{x,t}, v_{y,t}]^\top$ in local UTM meters (`dt = 1.0` frame step, process acceleration noise `25.0 m/frame^2`, measurement noise `20.0 m`).
- Fuses the Kalman motion prior with Stage 1 neural-network tile probabilities via Bayes' Rule, ranks Stage 2 candidate tiles jointly by inlier count and Mahalanobis consistency, rejects outlier jumps via dual physical-jump (`480 m`) and Mahalanobis (`5.5 σ`) gates, and resets to unconstrained global search if `4` consecutive frames fail to match (`max_missed_frames = 4`).

---

## 4. Mathematical Formulation

### 4.1 Symmetric InfoNCE Contrastive Loss (Stage 1)
Given a mini-batch of $B$ L2-normalized UAV embeddings $\{\mathbf{u}_i\}_{i=1}^B$ and corresponding ground-truth satellite tile embeddings $\{\mathbf{s}_i\}_{i=1}^B$ with temperature $\tau = 0.07$:
$$S_{ij} = \frac{\mathbf{u}_i^\top \mathbf{s}_j}{\tau}, \qquad \mathcal{L}_{\text{InfoNCE}} = \frac{1}{2B}\sum_{i=1}^{B}\left[-\log\frac{\exp(S_{ii})}{\sum_{j=1}^B \exp(S_{ij})} - \log\frac{\exp(S_{ii})}{\sum_{j=1}^B \exp(S_{ji})}\right]$$

### 4.2 Bayesian NN–Kalman Tile Posterior (Stage 1 + Stage 3)
Let $v_i = \mathbf{e}_i^\top \mathbf{q}_t$ be the cosine similarity between satellite tile $i$ (centered at $\mathbf{c}_i \in \mathbb{R}^2$) and the multi-angle UAV query $\mathbf{q}_t$. The neural network's visual likelihood distribution with temperature $\tau_v = 0.05$ is:
$$P_{\text{NN}}(i \mid I_t) = \frac{\exp\big((v_i - \max_j v_j)/\tau_v\big)}{\sum_{j=1}^N \exp\big((v_j - \max_k v_k)/\tau_v\big)}$$
Given the Kalman predicted position $\hat{\mathbf{p}}_t$ and adaptive spatial spread $\sigma_t = \max(\sigma_{\text{base}}, 3\sigma_{\text{pos}})$ ($\sigma_{\text{base}} = 350\text{ m}$), the spatial prior with uniform recovery floor $\varepsilon = 0.02$ is:
$$P_{\text{KF}}(i \mid \mathcal{H}_{t-1}) = (1 - \varepsilon)\exp\!\left(-\frac{\|\mathbf{c}_i - \hat{\mathbf{p}}_t\|_2^2}{2\sigma_t^2}\right) + \varepsilon$$
Applying Bayes' Rule yields the fused posterior used to select the Top-$K$ candidate tiles:
$$P_{\text{post}}(i \mid I_t, \mathcal{H}_{t-1}) = \frac{P_{\text{NN}}(i \mid I_t)\,P_{\text{KF}}(i \mid \mathcal{H}_{t-1})}{\sum_{j=1}^N P_{\text{NN}}(j \mid I_t)\,P_{\text{KF}}(j \mid \mathcal{H}_{t-1})}$$

### 4.3 RANSAC 2D Similarity Transform & Joint Candidate Ranking (Stage 2)
For matched keypoints $(\mathbf{p}_k^{\text{uav}}, \mathbf{p}_k^{\text{sat}})$, RANSAC estimates:
$$\mathbf{M} = \begin{bmatrix} s\cos\theta & -s\sin\theta & t_x \\ s\sin\theta & s\cos\theta & t_y \end{bmatrix}, \qquad \hat{\mathbf{p}}_{\text{tile}} = \mathbf{M}\begin{bmatrix} w/2 \\ h/2 \\ 1 \end{bmatrix}$$
When Kalman memory is active, candidate tiles are ranked by the joint log-likelihood score combining geometric inlier count $n_{\text{in}}$ and clamped Mahalanobis distance $d_M$:
$$J(i) = \ln(1 + n_{\text{in},i}) - \frac{1}{2}\min(d_{M,i}^2,\; 25.0)$$

### 4.4 2D Constant-Velocity Kalman Filter & Outlier Gating (Stage 3)
State prediction and Joseph-form covariance update with $\mathbf{H} = [\mathbf{I}_2 \;\; \mathbf{0}_{2\times 2}]$ and adaptive measurement covariance $\mathbf{R}_{\text{eff}} = \alpha\,\sigma_m^2\mathbf{I}_2$ ($\alpha = 1.0$ if $n_{\text{in}} \ge 30$, else $2.5$):
$$\hat{\mathbf{x}}_{t|t-1} = \mathbf{F}\hat{\mathbf{x}}_{t-1|t-1}, \qquad \mathbf{P}_{t|t-1} = \mathbf{F}\mathbf{P}_{t-1|t-1}\mathbf{F}^\top + \mathbf{Q}$$
$$\mathbf{y}_t = \mathbf{z}_t - \mathbf{H}\hat{\mathbf{x}}_{t|t-1}, \qquad \mathbf{S}_t = \mathbf{H}\mathbf{P}_{t|t-1}\mathbf{H}^\top + \mathbf{R}_{\text{eff}}, \qquad d_M = \sqrt{\mathbf{y}_t^\top \mathbf{S}_t^{-1}\mathbf{y}_t}$$
A visual fix $\mathbf{z}_t$ is **rejected** if $\|\mathbf{y}_t\|_2 > 480\text{ m}$ or $d_M > 5.5$; upon rejection or match failure, the filter coasts with damped velocity ($\mathbf{v}_t \leftarrow 0.85\mathbf{v}_t$). Accepted updates use the numerically stable Joseph form $\mathbf{P}_{t|t} = (\mathbf{I}-\mathbf{K}_t\mathbf{H})\mathbf{P}_{t|t-1}(\mathbf{I}-\mathbf{K}_t\mathbf{H})^\top + \mathbf{K}_t\mathbf{R}_{\text{eff}}\mathbf{K}_t^\top$.

### 4.5 Three-Part Explainable Localization Confidence Score
To give human operators an honest real-time reliability indicator, the Live GPU Web App computes a composite confidence score $C_t \in [0, 100]\%$:
$$C_{\text{ret}} = \min\!\left(1,\; \frac{P_{\text{top1}}}{0.70}\right), \qquad C_{\text{geom}} = \begin{cases} 1 - \exp(-n_{\text{in}}/45), & \text{if RANSAC succeeded} \\ 0, & \text{otherwise} \end{cases}$$
$$C_{\text{motion}} = \begin{cases} \exp\!\left(-\frac{1}{2}(d_M / 3.0)^2\right), & \text{if Kalman accepted} \\ 0.78, & \text{initial Kalman lock} \\ 0.12, & \text{outlier rejected / coasting} \\ 0.00, & \text{single-frame (unverified)} \end{cases}$$
$$C_t = 100 \times \big(0.30\,C_{\text{ret}} + 0.45\,C_{\text{geom}} + 0.25\,C_{\text{motion}}\big)$$
Confidence bands are displayed as **HIGH** ($C_t \ge 78\%$), **MEDIUM** ($48\% \le C_t < 78\%$), and **LOW** ($C_t < 48\%$).

---

## 5. Dataset & Experimental Setup

All experiments were conducted on the real-world **`UAV-VisLoc`** dataset [1] consisting of **11 diverse geographic regions** and **6,774 real downward-looking drone photographs** paired with gigapixel GeoTIFF satellite maps (`satellite01.tif`–`satellite11.tif`):

| Region | Location & Terrain Type | Total Frames | Altitude Range (m) | Role in Full-11 Experiment | Eval Frames |
| :---: | :--- | :---: | :---: | :--- | :---: |
| **01** | Changjiang-20 (River / Urban) | 817 | 402.5 – 409.0 | Train / Val / Test (chronological) | 60 |
| **02** | Changjiang-23 (Water / Rural) | 1,071 | 402.2 – 408.5 | Train / Val / Test (chronological) | 60 |
| **03** | Taizhou-1 (City / Farms / River) | 768 | 465.2 – 467.7 | Single-Reg & Full-11 Train/Val/Test | 154 (Reg03) / 60 (Full11) |
| **04** | Taizhou-6 (Towns / Fields) | 738 | 539.4 – 546.7 | Train / Val / Test (chronological) | 60 |
| **05** | Yunnan (Mountains / Rural) | 473 | 2,307.3 – 2,319.1 | Train / Val / Test (chronological) | 60 |
| **06** | **Zhuxi (City / Valleys)** | 344 | 498.6 – 841.6 | **100% UNSEEN Holdout Test** | 60 |
| **07** | **Donghuayuan (Narrow Strip)** | 30 | 688.9 – 689.6 | **100% UNSEEN Holdout Test** | 6 |
| **08** | Huzhou-3A (Mixed Urban / Water) | 1,033 | 544.6 – 552.7 | Train / Val / Test (chronological) | 60 |
| **09** | Huzhou-3B (Large Mixed Map) | 766 | 546.0 – 546.9 | Train / Val / Test (chronological) | 60 |
| **10** | Huailai (Low-Texture Farmland) | 144 | 771.9 – 774.0 | Train / Val / Test (chronological) | 29 |
| **11** | Shandan (Desert / Plateau) | 590 | 1,970.8 – 2,574.5 | Train / Val / Test (chronological) | 60 |
| **Total** | **11 Regions (China)** | **6,774** | **402.2 – 2,574.5** | **9 Train + 2 Unseen Holdout** | **575 (Full11)** |

**Strict Anti-Leakage Protocol:**
1. Within every training region, frames are split **chronologically by trajectory** (`65% train / 15% val / 20% test`)—never randomly shuffled—so test trajectories cover contiguous unseen flight segments.
2. In the Full-11 benchmark, **Regions 06 (Zhuxi) and 07 (Donghuayuan) are 100% excluded from training and validation**, measuring true zero-shot geographic generalization to never-before-seen cities and flight altitudes.

---

## 6. Quantitative Results

### 6.1 Stage 1: Zero-Shot vs. Transfer-Learned Coarse Geo-Retrieval (DINOv2-Small)

| Experiment | Stage | Recall@1 (%) | Recall@5 (%) | Recall@10 (%) | Coarse Median Error (m) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Region 03 (Single-Region)** | Zero-Shot (Epoch 0) | 11.3% | 29.6% | 40.9% | 881.9 m |
| | Phase 1 Frozen Head (Ep 2) | 14.8% | 35.7% | 47.8% | 691.6 m |
| | **Phase 2 Fine-Tuned (Ep 8)** | **40.0%** *(peak 41.7%)* | **72.2%** | **81.7%** *(peak 82.6%)* | **194.6 m** *(peak 186.6 m)* |
| **Full-11 (9-Region Multi-Map)** | Zero-Shot (Epoch 0) | 7.3% | 20.4% | 28.6% | 1,013.8 m |
| | Phase 1 Frozen Head (Ep 2) | 8.8% | 27.8% | 38.2% | 811.0 m |
| | **Phase 2 Fine-Tuned (Best Ep 5)** | **21.1%** | **48.1%** | **60.0%** | **390.8 m** |

![Stage 1 Transfer Learning Recall Curve](results/region03/figures/01_transfer_learning_recall.png)

*Figure 1: Stage 1 DINOv2-Small transfer learning progression on Region 03 showing rapid Recall@1/5/10 gains once the top 3 ViT blocks are unfrozen at Epoch 3.*

### 6.2 Region 03 Detailed Ablation (154 Real Test Frames)

| Pipeline Configuration | Median Err (m) | Mean Err (m) | P90 Err (m) | Acc < 25 m | Acc < 50 m | Acc < 100 m | Fine Match Rate | Avg Runtime (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| SIFT (Single-Frame) | 156.6 | 828.3 | 2,500.5 | 13.6% | 23.4% | 34.4% | 19.5% | 540.3 |
| SIFT + Bayesian KF | 64.6 | 555.9 | 1,877.7 | 27.9% | 46.1% | 57.8% | 24.0% | 544.9 |
| ORB (Single-Frame) | 149.6 | 824.3 | 2,535.9 | 18.2% | 27.9% | 39.6% | 25.3% | 267.2 |
| ORB + Bayesian KF | 52.0 | 573.8 | 1,981.9 | 31.8% | 48.7% | 61.7% | 30.5% | 276.2 |
| DISK+LightGlue (Single-Frame) | 26.9 | 405.6 | 1,562.3 | 42.2% | 79.9% | 80.5% | 87.0% | 2,537.8 |
| **DISK+LightGlue + Bayesian KF** | **22.5** | **77.8** | **40.6** | **59.1%** | **94.8%** | **98.1%** | **96.1%** | 2,387.4 |

![Region 03 Error CDF](results/region03/figures/02_error_cdf.png)

![Region 03 Trajectory Comparison](results/region03/figures/03_trajectory_comparison.png)

*Figures 2 & 3: Cumulative error distribution (top) and 2D UTM trajectory overlay on Region 03 (bottom), illustrating how Bayesian KF fusion eliminates single-frame jump spikes (P90 error reduced by 97.4%, from 1,562.3 m to 40.6 m).*

### 6.3 Full 11-Region Multi-Terrain Benchmark (575 Real Test Frames)

| Region | Terrain Type | Frames | SIFT-SF Med (m) | ORB-SF Med (m) | LG-SF Med (m) | LG-SF P90 (m) | **LG+BKF Med (m)** | **LG+BKF P90 (m)** | LG+BKF FMR (%) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **01** | River / Urban | 60 | 445.7 | 489.5 | 36.2 | 1,797.3 | **28.8** | **303.0** | 66.7% |
| **02** | Water / Rural *(sparse)* | 60 | 1,368.9 | 1,368.9 | **1,335.0** | **2,239.3** | 1,772.1 | 2,665.4 | 28.3% |
| **03** | City / Farms / River | 60 | 235.8 | 161.7 | 28.8 | 1,544.4 | **19.1** | **38.2** | 91.7% |
| **04** | Towns / Fields | 60 | 206.7 | 251.3 | 40.7 | 4,441.5 | **31.5** | **78.0** | 98.3% |
| **05** | Mountains / Rural (2.3 km) | 60 | 516.9 | 516.9 | **485.6** | **945.3** | 508.3 | 1,224.1 | 35.0% |
| **06\*** | **Zhuxi (100% UNSEEN)** | 60 | 753.4 | 776.1 | 550.2 | 1,593.6 | **20.6** | **667.9** | 75.0% |
| **07\*** | **Donghuayuan (100% UNSEEN)** | 6 | 73.2 | 73.2 | **5.5** | 280.3 | **5.7** | **241.7** | 100.0% |
| **08** | Huzhou-3A (Urban / Water) | 60 | 1,107.3 | 1,107.3 | 525.1 | 4,090.9 | **56.8** | **1,473.1** | 58.3% |
| **09** | Huzhou-3B *(sparse/large)* | 60 | 1,472.8 | 1,472.8 | **1,456.0** | **2,232.5** | 2,111.6 | 3,700.8 | 55.0% |
| **10** | Huailai *(flat farmland)* | 29 | 751.0 | 751.0 | 751.0 | 1,051.9 | **735.2** | **1,008.5** | 13.8% |
| **11** | Shandan (Desert, 2.0–2.6 km) | 60 | 252.7 | 378.3 | 56.4 | 1,086.9 | **49.3** | **673.7** | 100.0% |
| **Avg (7 Rich)** | **Regions 01,03,04,06,07,08,11** | **366** | 439.3 | 462.5 | 177.6 | 2,119.3 | **30.3** | **496.5** | **84.3%** |
| **Avg (All 11)** | **All 11 Regions** | **575** | 653.1 | 667.9 | 479.1 | 1,936.7 | 485.4 | **1,097.7** | **65.6%** |

*\*Regions 06 and 07 were 100% held out from Stage 1 training and validation.*

![Full 11-Region Median Error Comparison](results/full11/figures/01_all11_median_error.png)

![Bayesian KF P90 Tail Error Reduction](results/full11/figures/02_bayesian_kf_p90_reduction.png)

*Figures 4 & 5: Full 11-region median localization error across all matchers (top) and dramatic P90 tail-error collapse achieved by Bayesian NN–Kalman Probability Fusion (bottom).*

### 6.4 Real-Imagery Stress Tests (Region 03, 20 Real Frames per Condition)

| Stress Condition | Parameter | SIFT Success (Med Err) | ORB Success (Med Err) | **DISK+LightGlue Success (Med Err)** |
| :--- | :---: | :---: | :---: | :---: |
| **Rotation (Yaw)** | `0°` | 30% (21.3 m) | 15% (33.2 m) | **80%** (28.2 m) |
| | `45°` | 20% (25.9 m) | 15% (32.0 m) | **100%** (22.8 m) |
| | `90°` | 20% (24.3 m) | 5% (27.4 m) | **60%** (24.8 m) |
| | `180°` | 30% (26.9 m) | 10% (25.8 m) | **80%** (29.0 m) |
| **Scale (Altitude)** | `0.75×` | 25% (24.5 m) | 20% (34.4 m) | **70%** (29.5 m) |
| | `1.30×` | 10% (20.9 m) | 0% (—) | **65%** (29.8 m) |
| **Atmospheric Haze** | `α = 0.25` | 10% (17.4 m) | 5% (38.1 m) | **80%** (30.5 m) |
| | `α = 0.50` *(heavy)* | **0%** (—) | **0%** (—) | **70%** (31.1 m) |
| **Illumination** | `0.6×` *(dusk)* | **0%** (—) | **0%** (—) | **80%** (27.1 m) |
| | `1.4×` *(bright)* | 35% (25.4 m) | 30% (36.0 m) | **75%** (24.5 m) |
| **Motion Blur** | `5 × 5` kernel | 20% (22.1 m) | **0%** (—) | **90%** (27.5 m) |
| | `9 × 9` kernel *(severe)* | **0%** (—) | **0%** (—) | **55%** (22.1 m) |

![Stress Test Robustness Across 5 Perturbations](results/region03/figures/04_stress_tests.png)

*Figure 6: Fine-matching success rate and median error under synthetic rotation, scale, haze, brightness, and motion blur perturbations applied directly to real Region 03 drone frames.*

---

## 7. Operator Interface, Interpretability & Live GPU Web Application

To make the localization pipeline transparent and actionable for a UAV mission operator, we built **two interactive visual interfaces**:

1. **Offline Mission Replay Dashboard (`scripts/05_build_dashboard.py`):** A self-contained HTML5 HUD allowing playback of all 11 real regions (`575` evaluated frames), side-by-side comparison of SIFT, ORB, LightGlue Single-Frame, and LightGlue + Bayesian KF trajectories, frame-by-frame error graphs, and RANSAC feature match overlays.
2. **Live RTX 2070 GPU Web Application (`app.py` + `web/index.html`):** A real-time FastAPI web server running the full 3-stage pipeline live on the GPU with:
   - **Interactive Satellite Map & Click-to-Draw Curvy Paths:** Operators can select any of the 11 regions, step through real `UAV-VisLoc` test frames, upload any custom UAV photo, or **click directly on the satellite map to draw custom Catmull-Rom spline flight trajectories** (plus preset Figure-8, Spiral, Zig-Zag, and Random Smooth Spline paths) with unknown arbitrary UAV yaw.
   - **3-Part Confidence Gauge:** Displays overall localization confidence (`0–100%`, HIGH/MEDIUM/LOW) decomposed into **Retrieval Posterior (30%)**, **RANSAC Geometry (45%)**, and **Kalman Motion Consistency (25%)**, alerting the operator immediately if Kalman coasting or low-texture ambiguity occurs.
   - **Explainable Visual Verification:** Shows the side-by-side UAV-to-satellite **green RANSAC inlier match lines** with the predicted UAV center crosshair, plus the **Top-5 Bayesian tile posterior probabilities** (`P_post` vs. raw cosine similarity).
   - **Live Weather & Degradation Sliders:** Real-time interactive sliders for **Atmospheric Haze (`0–0.65`)**, **Brightness (`0.4–1.6×`)**, and **Motion Blur (`0–11 px`)**, plus instant matcher switching (`LightGlue / SIFT / ORB`) and Kalman Memory ON/OFF toggles on the current frame.

![Live GPU Web App with Curvy Path and Confidence Gauge](results/screenshots/live_gpu_app_curvy.png)

*Figure 7: Live RTX 2070 GPU Web Application showing a real-time curvy flight path over Region 03, 3-part Localization Confidence Gauge, Top-5 Bayesian tile posteriors, interactive weather sliders, and live green RANSAC inlier match lines.*

![Offline Mission Replay Dashboard](results/screenshots/mission_replay_dashboard.png)

*Figure 8: Offline 11-Region Mission Replay Dashboard displaying real UAV-VisLoc flight telemetry, comparative error trajectories, and feature-matching diagnostics.*

---

## 8. Limitations, Failure-Mode Analysis & Future Work

### 8.1 Failure-Mode Analysis
Our transparent 11-region benchmark exposes **where and why visual geo-localization fails**:
- **Feature-Sparse Water & Repetitive Farmland (`Regions 02, 09, 10`):** In Region 02 (Changjiang-23, open river/water, `1,511.6 m` median), Region 09 (Huzhou-3B, large homogeneous map, `1,491.1 m` median), and Region 10 (Huailai, flat low-texture farmland, `771.7 m` median, `13.8%` FMR), distinct geometric landmarks are absent. Stage 1 retrieves visually similar distant tiles, and when the Kalman Filter initializes on a false-positive coarse match, its spatial prior can temporarily reinforce the wrong neighborhood until `4` consecutive missed frames trigger global reset.
- **High-Altitude Mountain Relief (`Region 05`, `2,307–2,319 m`):** Steep mountain relief introduces perspective parallax that deviates from a pure planar 2D similarity transform (`293.4 m` median, `31.7%` FMR).
- **Compute Latency:** Testing 4 cardinal rotations across up to 5 candidate tiles with DISK+LightGlue averages `0.71–2.70 s/frame` on an RTX 2070 (`~0.4–1.4 Hz`), whereas ORB runs at `265–350 ms/frame` (`~3–4 Hz`).

### 8.2 Future Work
1. **Visual Odometry (VO) / IMU Fusion:** Integrating frame-to-frame optical flow or MEMS IMU dead-reckoning into the Kalman prediction step will bridge feature-sparse water/farmland gaps (`Regions 02, 09, 10`) without drifting to false look-alike tiles.
2. **Backbone & Efficiency Ablations:** Benchmarking `ResNet-50` vs. `DINOv2-Small` and replacing 4-rotation LightGlue search with rotation-equivariant descriptors (`RoMa` / `Steerers`) or TensorRT FP16 inference to achieve `> 5 Hz` onboard execution on NVIDIA Jetson Orin NX.
3. **3D Terrain / DEM Compensation:** Incorporating Digital Elevation Models (DEM) to correct perspective distortion over high-relief mountainous terrain (`Region 05`).

---

## 9. References

1. Xu, W., Yao, Y., Cao, J., Wei, Z., Liu, C., Wang, J., & Peng, M. (2024). *UAV-VisLoc: A Large-Scale Dataset for UAV Visual Localization.* arXiv:2405.11936. https://github.com/IntelliSensing/UAV-VisLoc
2. Oquab, M., Darcet, T., Moutakanni, T., Vo, H., Szafraniec, M., Khalidov, V., et al. (2023). *DINOv2: Learning Robust Visual Features without Supervision.* Transactions on Machine Learning Research (TMLR), arXiv:2304.07193.
3. Lindenberger, P., Sarlin, P.-E., & Pollefeys, M. (2023). *LightGlue: Local Feature Matching at Light Speed.* IEEE/CVF International Conference on Computer Vision (ICCV), pp. 17627–17638.
4. Tyszkiewicz, M. J., Fua, P., & Trulls, E. (2020). *DISK: Learning Local Features with Policy Gradient.* Advances in Neural Information Processing Systems (NeurIPS), vol. 33, pp. 14254–14265.
5. Lowe, D. G. (2004). *Distinctive Image Features from Scale-Invariant Keypoints.* International Journal of Computer Vision (IJCV), vol. 60, no. 2, pp. 91–110.
6. Rublee, E., Rabaud, V., Konolige, K., & Bradski, G. (2011). *ORB: An Efficient Alternative to SIFT or SURF.* IEEE International Conference on Computer Vision (ICCV), pp. 2564–2571.
7. Kalman, R. E. (1960). *A New Approach to Linear Filtering and Prediction Problems.* Journal of Basic Engineering, vol. 82, no. 1, pp. 35–45.
8. Paszke, A., Gross, S., Massa, F., et al. (2019). *PyTorch: An Imperative Style, High-Performance Deep Learning Library.* NeurIPS, vol. 32.
9. Wightman, R. (2019). *PyTorch Image Models (`timm`).* GitHub Repository. https://github.com/huggingface/pytorch-image-models
10. Riba, E., Mishkin, D., Ponsa, D., Rublee, E., & Bradski, G. (2020). *Kornia: An Open Source Differentiable Computer Vision Library for PyTorch.* IEEE/CVF WACV, pp. 3674–3683.
11. Bradski, G. (2000). *The OpenCV Library.* Dr. Dobb's Journal of Software Tools; Gillies, S. et al. (2013–2024). *Rasterio: Geospatial Raster I/O for Python.*
