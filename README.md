# GNSS-Denied UAV Visual Localization System (Satellite–UAV Image Matching)

**AEE 4904 — Introduction to Artificial Intelligence and Machine Learning for Aerospace Engineering**

A heading-free, map-agnostic, history-aware **GNSS-Denied Visual Localization System** that estimates a UAV's geographic coordinates `(latitude, longitude)` by matching onboard camera imagery against geo-referenced satellite maps — evaluated across all **11 real-world regions of `UAV-VisLoc`** (`6,774` real drone photos), including **2 completely unseen cities** (`06` Zhuxi & `07` Donghuayuan), and paired with a **Live GPU Browser App**.

- **Full Technical Report:** [`PROJECT_REPORT.md`](PROJECT_REPORT.md) · [`AEE4904_Project_Report.pdf`](AEE4904_Project_Report.pdf) · [`AEE4904_Project_Report.docx`](AEE4904_Project_Report.docx)
- **Course Presentation (20 Slides):** [`AEE4904_Term_Project_Presentation.pptx`](AEE4904_Term_Project_Presentation.pptx) · [`AEE4904_Term_Project_Presentation.pdf`](AEE4904_Term_Project_Presentation.pdf)

![Live GPU Browser Localization App](docs/figures/live_gpu_app_curvy.png)

---

## System Architecture (3 Stages)

```mermaid
flowchart LR
    UAV["Onboard UAV Frame\n(Unknown Heading 0–360°)"] --> S1["Stage 1: Coarse Geo-Retrieval\nTransfer-Learned DINOv2-Small\n(Symmetric InfoNCE)"]
    KF["Stage 3: 2D CV Kalman Filter\n(Historical Position Memory)"] -- "Bayesian Motion Prior\nP_post ∝ P_NN × P_KF" --> S1
    S1 --> S2["Stage 2: Fine Feature Matching\nDISK + LightGlue / SIFT / ORB\n+ RANSAC 2D Similarity"]
    S2 -- "Kalman-Guided Joint Ranking\n+ Mahalanobis & 480 m Jump Guard" --> KF
    KF --> OUT["Estimated (Lat, Lon)\n+ 3-Part Confidence Score"]
```

1. **Stage 1 — Coarse Geo-Retrieval (Transfer Learning):** Fine-tuned **DINOv2-Small** (`vit_small_patch14_dinov2.lvd142m`) with a zero-initialized residual adapter and **Symmetric InfoNCE contrastive loss** under full `0°–360°` random rotations. Generalizes to unseen satellite maps without memorizing a single city.
2. **Stage 2 — Fine Feature Matching + RANSAC Geometry:** Compares classical **SIFT** & **ORB** against pretrained deep **DISK + LightGlue** (with 4-way 90° rotation check on GPU) + RANSAC 2D similarity transform (`cv2.estimateAffinePartial2D`) to recover exact `(lat, lon)` and UAV heading angle without a compass.
3. **Stage 3 — Bayesian NN + Kalman Probability Fusion:** Multiplies the neural network's softmax tile distribution by a 2D Constant-Velocity Kalman motion prior (with uniform floor `ε = 0.02` for wide-area recovery), ranks Top-K RANSAC candidates jointly by inliers + Mahalanobis consistency, and blocks teleportation spikes with a physical jump guard (`480 m`).

---

## Key Real-World Results (`UAV-VisLoc`, 11 Regions)

### Stage 1: Zero-Shot vs. Transfer Learning (DINOv2-Small)
| Experiment | Zero-Shot R@1 / R@5 | Transfer-Learned R@1 / R@5 | Coarse Median Error |
|---|---:|---:|---:|
| **Region 03** (`Taizhou-1`, 840 tiles) | 11.3% / 29.6% | **41.7% / 72.2%** | `881.9 m → 186.6 m` |
| **Multi-Region** (9 regions, 5,795 tiles) | 7.3% / 20.4% | **21.1% / 48.1%** | `1,013.8 m → 390.8 m` |

### End-to-End 11-Region Benchmark (`*` = 100% Unseen Region During Training)
| Region | Terrain | SIFT (Single) Med | LightGlue Single-Frame (Med / P90) | **LightGlue + Bayesian KF (Med / P90)** | `< 25 m` Acc |
|---|---|---:|---:|---:|---:|
| **01** Changjiang-20 | River / Urban | 445.7 m | 36.2 m / 1,797 m | **28.8 m / 303.0 m** *(5.9× lower P90)* | **46.7%** |
| **02** Changjiang-23 | Open Water / Rural | 1,368.9 m | 1,335 m / 2,239 m | 1,772 m / 2,665 m | 0.0% |
| **03** Taizhou-1 | City / Farms / River | 235.8 m | 28.8 m / 1,544 m | **19.1 m / 38.2 m** *(40.4× lower P90)* | **71.7%** |
| **04** Taizhou-6 | Towns / Fields | 206.7 m | 40.7 m / 4,442 m | **31.5 m / 78.0 m** *(57× lower P90)* | **38.3%** |
| **05** Yunnan | Mountains / Rural | 516.9 m | 485.6 m / 945 m | 508.3 m / 1,224 m | 21.7% |
| **06 Zhuxi\*** | **100% Unseen City** | 753.4 m | 550.2 m / 1,594 m | **20.6 m / 667.9 m** *(26.7× lower Med)* | **60.0%** |
| **07 Donghuayuan\*** | **100% Unseen Strip** | 73.2 m | 5.5 m / 280 m | **5.7 m / 241.7 m** | **66.7%** |
| **08** Huzhou-3A | Mixed Urban / Water | 1,107.3 m | 525.1 m / 4,091 m | **56.8 m / 1,473 m** *(9.2× lower Med)* | 28.3% |
| **09** Huzhou-3B | Large 1,225-Tile Map | 1,472.8 m | 1,456 m / 2,233 m | 2,112 m / 3,701 m | 0.0% |
| **10** Huailai | Low-Texture Farmland | 751.0 m | 751.0 m / 1,052 m | **735.2 m / 1,009 m** | 0.0% |
| **11** Shandan | Desert / Plateau | 252.7 m | 56.4 m / 1,087 m | **49.3 m / 673.7 m** *(100% match)* | 18.3% |

![11-Region Median Error Comparison](docs/figures/01_all11_median_error.png)
![Bayesian Kalman P90 Spike Reduction](docs/figures/02_bayesian_kf_p90_reduction.png)
![Stress Tests under Rotation, Scale, Haze, Dusk, Blur](docs/figures/04_stress_tests.png)

---

## Live Interactive Browser App & Offline Mission Replay

- **Live GPU Web App (`app.py` + `web/index.html`):** Upload any UAV photo, fly **Figure-8 / Spiral / Zig-Zag / Random / Click-to-Draw Custom Curvy Paths** or step through real `UAV-VisLoc` frames live on GPU, switch matchers (`DISK + LightGlue`, `SIFT`, `ORB`), toggle **Bayesian Kalman ON/OFF**, inspect the **3-Part Confidence Gauge**, and test live **Fog / Dusk / Motion Blur** sliders.
- **Offline Mission Replay Dashboard (`scripts/05_build_dashboard.py`):** Self-contained HTML5 Canvas flight replay comparing Ground Truth vs. Single-Frame vs. Bayesian Kalman trajectories.

![Offline Mission Replay Dashboard](docs/figures/mission_replay_dashboard.png)

---

## Quick Start

### 1. Create the Contained Conda Environment
```bash
conda create -n uav-loc python=3.11 -y
conda activate uav-loc
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

### 2. Run Unit Tests
```bash
pytest -v tests/test_pipeline.py
```

### 3. Run the Live Browser App (Works Immediately After `git clone`!)
The trained multi-region **DINOv2-Small** weights (`runs/full11_dinov2/best.pt`) are included in the repository.
```bash
python app.py
# Open http://127.0.0.1:8000 in your browser
```
- **No dataset downloaded yet?** `app.py` automatically generates a lightweight demo region (`data/smoke_dataset`) on first launch so the web app works out of the box.
- **Want real drone + satellite imagery (`UAV-VisLoc`)?**
  - **Quick 1-region download (`Region 03`, 2.04 GB):**
    ```bash
    pip install gdown
    gdown 16tY7tPZiNIoyAhknvyXnp0jAfccIcHtL -O data/uav_visloc_region03.zip
    unzip -q data/uav_visloc_region03.zip -d data/UAV-VisLoc
    ```
  - **Full 11-region download (`16.4 GB`, HuggingFace mirror):**
    ```bash
    mkdir -p data && curl -L -C - "https://huggingface.co/datasets/haiduonghuynhle/UAV_VisLoc_dataset/resolve/main/UAV_VisLoc_dataset.zip" -o data/UAV_VisLoc_dataset.zip
    unzip -q data/UAV_VisLoc_dataset.zip -d data/UAV-VisLoc_full
    ```

### 4. Re-Run Training, 11-Region Evaluation & Dashboards
Download `UAV-VisLoc` from [IntelliSensing/UAV-VisLoc](https://github.com/IntelliSensing/UAV-VisLoc) into `data/UAV-VisLoc/`, then run:
```bash
python scripts/01_train_retrieval.py --dataset-root data/UAV-VisLoc --regions 01 02 03 04 05 08 09 10 11 --out-dir runs/full11_dinov2
python scripts/02_evaluate_pipeline.py --dataset-root data/UAV-VisLoc --regions 01 02 03 04 05 06 07 08 09 10 11 --checkpoint runs/full11_dinov2/best.pt --out-dir results/full11
python scripts/03_stress_test.py --dataset-root data/UAV-VisLoc --region 03 --out results/region03/stress_test_results.json
python scripts/05_build_dashboard.py --region 03 --dataset-root data/UAV-VisLoc --results-dir results/full11 --retrieval-history runs/full11_dinov2/history.json
python scripts/06_full11_report_charts.py
```

---

## Repository Layout
```text
├── app.py                                   # Live FastAPI + GPU localization server
├── web/index.html                           # Live browser UI (upload, curvy draw, weather sliders, confidence)
├── configs/default.yaml                     # Master configuration
├── src/
│   ├── geo_utils.py                         # Pixel ↔ WGS-84 ↔ UTM & Haversine
│   ├── map_tiler.py                         # Decimated GeoTIFF reader & tile indexer
│   ├── augmentations.py                     # Rotation, scale, haze, brightness, blur
│   ├── retrieval_model.py                   # DINOv2-Small transfer learning + Bayesian retrieval
│   ├── feature_matchers.py                  # SIFT, ORB, DISK+LightGlue + RANSAC similarity
│   └── temporal_filter.py                   # 2D CV Kalman Filter + Mahalanobis & 480 m jump guard
├── scripts/                                 # End-to-end training, evaluation, dashboard & report builders
├── tests/test_pipeline.py                   # Automated pytest verification suite
├── docs/figures/                            # Showcase figures & live app screenshots
├── PROJECT_REPORT.md                        # Full technical report
├── AEE4904_Project_Report.{docx,pdf}        # Formatted Word & PDF reports
└── AEE4904_Term_Project_Presentation.{pptx,pdf}  # Official 20-slide course presentation
```
