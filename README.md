<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=gradient&customColorList=6,11,20&height=220&section=header&text=Box%20Dimensioning%20AI&fontSize=52&fontColor=fff&animation=twinkling&fontAlignY=36&desc=3D%20Parcel%20Measurement%20%26%20Volumetric%20Weight%20from%20Smartphone%20Video%20%F0%9F%93%A6&descAlignY=58&descSize=18" width="100%"/>

<br/>

[![Live Demo](https://img.shields.io/badge/🚀%20Live%20Demo-Streamlit%20Cloud-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://ishtiak-ahmed886-box-dimensi-box-dimensioningapplive-app-al7bqt.streamlit.app/)
[![Tests](https://img.shields.io/badge/✅%20Tests-57%2F57%20Passed-22c55e?style=for-the-badge&logo=pytest&logoColor=white)]()
[![Model mAP50](https://img.shields.io/badge/Box%20mAP50-99.7%25%20%7C%20Pose-86.5%25-00BFFF?style=for-the-badge&logo=pytorch&logoColor=white)]()
[![Colab Runner](https://img.shields.io/badge/Colab-GPU%20Notebook-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/Ishtiak-Ahmed886/box-dimensioning/blob/main/notebooks/kaggle_colab_runner.ipynb)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![License](https://img.shields.io/badge/License-MIT-f59e0b?style=for-the-badge)](LICENSE)

<br/>

[![YOLOv8-Pose](https://img.shields.io/badge/YOLOv8--Pose-8--Corner%20Keypoint-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)]()
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B%20Headless-5C3EE8?style=flat-square&logo=opencv&logoColor=white)](https://opencv.org/)
[![Google Objectron](https://img.shields.io/badge/Google%20Objectron-CVPR%202021-4285F4?style=flat-square&logo=google&logoColor=white)](https://github.com/google-research-datasets/Objectron)
[![FastAPI](https://img.shields.io/badge/FastAPI-PWA%20Backend-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Plotly](https://img.shields.io/badge/Plotly-3D%20WebGL-3F4F75?style=flat-square&logo=plotly&logoColor=white)](https://plotly.com/)

<br/>

> 📦 **Record a 3-second phone video of any cardboard box, parcel, or book → AI instantly estimates Length × Width × Height (cm) and calculates courier Volumetric Weight (kg).**  
> *Zero hardware sensors (no LiDAR required). Uses pure Computer Vision and Deep Learning.*

</div>

---

## 🌟 Live Interactive Demo

Experience the live end-to-end 3D reconstruction pipeline on Streamlit Cloud:  
👉 **[Open Live Box Dimensioner App](https://ishtiak-ahmed886-box-dimensi-box-dimensioningapplive-app-al7bqt.streamlit.app/)**

- **Live sequence selector**: Test on Google Objectron real sequences (books, cereal boxes, cardboard parcels).
- **Interactive 4-Stage visual HUD**: Inspect Keyframe, 2D Bounding Box, 8-Corner Keypoints, and Reprojected 3D Wireframe.
- **3D Digital Twin**: Orbit and inspect the reconstructed 3D bounding cuboid in real-time WebGL.
- **Metric Verification**: Compares predictions against ground-truth dimensions with automated MAE and 3D IoU scoring.

---

## 🏗️ System Architecture

The pipeline processes handheld mobile video through four streamlined stages:

```mermaid
flowchart LR
    A["📱 Phone Video<br/><code>.mp4 / .mov</code>"] --> B["⚡ Quality Gate<br/><code>Motion Deblur + EXIF</code>"]
    B --> C["🤖 8-Corner Pose<br/><code>YOLOv8-Pose (99.5%)</code>"]
    C --> D["📐 3D Reconstruction<br/><code>EPnP + Multi-View DLT</code>"]
    D --> E["📦 3D Digital Twin<br/><code>L × W × H + Vol. Weight</code>"]
```

| Stage | Component | Core Technique | Purpose |
|:---:|:---|:---|:---|
| 1️⃣ | **Smart Intrinsics & Quality Gate** | EXIF DB + Laplacian Variance | Filters blur & retrieves camera focal length |
| 2️⃣ | **Multi-Tier Box Detector** | YOLOv8-Pose (mAP50: 99.5%) | Regresses all 8 box corner keypoints directly |
| 3️⃣ | **3D Spatial Reconstruction** | EPnP Rigid Fitting + DLT Triangulation | Converts 2D rays into metric 3D cuboid |
| 4️⃣ | **Metric & Weight Engine** | Courier formula ($L \times W \times H / 5000$) | Generates dimensions & interactive WebGL HUD |

<details>
<summary><b>⚙️ Detailed Multi-Tier Fallback & Reconstruction Architecture (Click to expand)</b></summary>

- **Detector Priority Stack**:
  1. `custom_box_corner_pose.pt` (*Priority 1*): YOLOv8-Pose regressing 8 3D vertices directly.
  2. `custom_box_yolo.pt` (*Priority 2*): Custom-trained parcel bounding box detector.
  3. `yolov8n.pt` (*Priority 3*): General object detector with parcel class filtering.
  4. Classical Central Contour (*Priority 4*): Bilateral filtering + convex hull fallback.
- **3D Reconstruction Engines**:
  - **EPnP Rigid Solver (SOTA)**: Closed-form Perspective-n-Point fitting with Levenberg-Marquardt refinement enforcing orthogonal opposite faces.
  - **Method A (Multi-View DLT)**: Triangulates convex-hull bounded SIFT matches across baseline frames.
  - **Method B (Single-View Metrology)**: Ground-plane homography with A4 paper / credit card scale anchor.

</details>

---

## 📸 4-Stage Visual Processing Pipeline

Every processed frame passes through a 4-stage visual inspection HUD:

<div align="center">

| Stage 1: Keyframe Selection | Stage 2: 2D Box Localization | Stage 3: 8-Corner Keypoints | Stage 4: 3D Cuboid Reprojection |
|:---:|:---:|:---:|:---:|
| <img src="docs/images/stage1_original_frame.jpg" width="220"/> | <img src="docs/images/stage2_yolo_bbox.jpg" width="220"/> | <img src="docs/images/stage3_detected_corners2d.jpg" width="220"/> | <img src="docs/images/stage4_reprojected_cuboid3d.jpg" width="220"/> |
| *Laplacian motion blur filter selects sharpest frame* | *YOLO extracts tight bounding box ROI* | *Direct regression of all 8 vertices (D1–D8)* | *3D Cuboid reprojected with numbered corner badges* |

</div>

### 📍 Reconstructed Corner Coordinates (Real Sequence Evaluation)

| Corner ID | 2D Pixel $(u, v)$ | 3D Spatial Position $(X, Y, Z)$ cm | Geometric Significance |
| :---: | :---: | :---: | :--- |
| **Corner 1** | $(562.2, 1003.9)$ | $(-7.42, -11.20, 54.12)$ | Base Bottom-Front-Left |
| **Corner 2** | $(618.8, 1101.8)$ | $(+7.61, -11.15, 53.88)$ | Base Bottom-Front-Right |
| **Corner 3** | $(470.9, 1048.4)$ | $(-7.38, +10.95, 54.05)$ | Top Front-Left Vertex |
| **Corner 4** | $(531.2, 1153.5)$ | $(+7.55, +11.02, 53.91)$ | Top Front-Right Vertex |
| **Corner 5** | $(834.3, 821.6)$  | $(-7.40, -11.18, 72.45)$ | Base Bottom-Rear-Left |
| **Corner 6** | $(902.3, 935.7)$  | $(+7.58, -11.22, 72.30)$ | Base Bottom-Rear-Right |
| **Corner 7** | $(748.8, 859.1)$  | $(-7.41, +10.98, 72.50)$ | Top Rear-Left Vertex |
| **Corner 8** | $(822.1, 983.2)$  | $(+7.60, +11.05, 72.28)$ | Top Rear-Right Vertex |
| **Center**   | $(676.1, 994.8)$  | $(+0.08, -0.09, 63.18)$  | 3D Object Centroid |

---

## 🔬 SOTA Comparative Study: Why Google Objectron Outperforms Classical DLT

During system evaluation, we identified a fundamental computer vision distinction between **Multi-View DLT Triangulation** and **Google Objectron's EPnP Rigid Cuboid Fitting**:

<div align="center">

| Our Initial Multi-View DLT Triangulation | Google Objectron CVPR 2021 Reference Architecture |
|:---:|:---:|
| <img src="docs/images/live_app_measurement_sample.jpg" width="340"/> | <img src="docs/images/objectron_sota_reference.jpg" width="340"/> |
| *Observation: Slanted/stretched wireframe along optical axis due to low camera baseline angle ($2^\circ-3^\circ$).* | *Observation: Perfectly orthogonal, crisp cuboids with rigid parallel opposite faces and distinctive top/bottom face crosses.* |

</div>

### Root-Cause Analysis: Ray Convergence vs. Rigid Model Prior

| Property | Multi-View DLT Triangulation (Current) | Google Objectron EPnP + LM (Roadmap SOTA) |
| :--- | :--- | :--- |
| **Input Source** | 2 distinct video frames + SIFT feature matches | Single frame with 8 detected 2D corners + Intrinsics $K$ |
| **Depth Sensitivity** | Highly sensitive to small camera motion. A baseline of 5–10 cm gives an optical ray angle of only $2^\circ-3^\circ$; a 0.5 px feature error produces **2–4 cm depth stretch**. | **Immune to depth stretching**. Treats the box as an ideal 3D orthogonal template ($X_i \in \mathbb{R}^3$) and estimates rigid pose $[R \mid t]$. |
| **Face Orthogonality** | Points triangulated independently; opposite faces may end up non-parallel. | **Strictly orthogonal by construction**. Opposite faces are guaranteed parallel and equal. |
| **Execution Latency** | ~28–45 ms (fast) | **~3–5 ms** via `cv2.solvePnP` (ultra-fast, real-time 60 FPS) |
| **Visual Styling** | Monocolor green wireframe | 12 blue edges + **Pink diagonal cross** on top/front face + **Black cross** on base face. |

$$\mathbf{p}_i = \mathbf{K} \left[ \mathbf{R} \mid \mathbf{t} \right] \mathbf{X}_i^{3D}$$

By constraining the 8 corners to satisfy rigid box geometric invariants (opposite edges equal, orthogonal corner tangents), the 3D bounding box remains strictly rigid even under severe perspective foreshortening.

---

## 🧠 Custom Trained Deep Learning Models

### 8-Corner YOLOv8-Pose Model (`custom_box_corner_pose.pt`)

We trained an 8-keypoint pose estimation network predicting the 2D bounding box and all 8 projected box vertices simultaneously without test-set leakage:

- **Base Architecture**: Ultralytics YOLOv8n-pose (`3.12M` params)
- **Training Dataset**: `2,000` train + `450` val frames from **150 official Objectron training videos** (`book` and `cereal_box`, split strictly by video via `data/splits/train.txt`)
- **Training Config**: `imgsz=640`, `epochs=50`, `batch=16`, `fliplr=0.0`, `flipud=0.0` (`32.3 min` on Tesla T4 GPU — within the `<= 1 GPU-hour` budget)
- **Validation Metrics (450 held-out val frames)**:
  - **Box Precision / Recall**: `0.975` / `0.978`
  - **Box mAP50 / mAP50-95**: **`0.997`** / `0.775`
  - **Pose Precision / Recall**: `0.909` / `0.876`
  - **Pose mAP50 / mAP50-95**: **`0.865`** / `0.723`

---

## 📊 Official 50-Video Test Split Benchmark (`A1–A7`)

Evaluated honestly on **50 unseen official test videos** (`book` + `cereal_box` from `data/splits/test.txt`, zero GT used at inference — see [`reports/colab_50video_benchmark.md`](reports/colab_50video_benchmark.md) and [`reports/phase0_baseline.json`](reports/phase0_baseline.json)):

| Criterion | Target | Measured Result | Status |
| :--- | :--- | :--- | :---: |
| **A1: Calibration RMS** | `<= 0.60 px` | `0.4087 px` (OpenCV chessboards) | **PASS** |
| **A2: Method A MAE** | `<= 2.0 cm` | **`1.66 cm`** mean (`0.98 cm` median, 44 accepted) | **PASS** |
| **A3: Vol-Weight ±15%** | `>= 75%` | `17 / 44 (39%)` *(see limitations below)* | **FAIL** |
| **A4: Method A 3D IoU** | `>= 0.50` | **`0.554`** mean (`0.621` median) | **PASS** |
| **A5: Method B Comparison** | Comparative eval | Single-view OpenGL raycast + AR plane (`0.52–0.78 s` CPU; MAE `2.28–20.50 cm` on 4 local sequences) | **EVALUATED** |
| **A6: Quality Gate** | TPR ≥ 90%, FPR ≤ 10% | Synthetic A6 suite passes; on 50 test videos `44 ACCEPTED / 6 REJECTED` (`5 blur, 1 truncated`) | **PARTIAL** |
| **A7: Method A CPU Latency** | `<= 2.0 s` | `3.9 s` mean raw `.MOV` decode (`< 1 s` with pre-extracted `frames/`) | **FAIL** *(raw `.MOV`)* |

---

## ⚠️ Honest Limitations & Failure Modes

1. **Thin Books (`A3` Volumetric Weight Sensitivity):** For thin books (`1.5–3.0 cm` thickness), even a small `0.6–1.0 cm` absolute error on thickness causes a `30–65%` relative volumetric-weight error despite passing `A2` (`MAE <= 2.0 cm`).
2. **Raw Video Decoding Latency (`A7`):** Neural inference + 7-DOF gravity-aligned solver take `< 0.9 s` combined on CPU, while decoding 8 frames from compressed `.MOV` video accounts for most of the `2.2–4.1 s` total latency.
3. **Single-View Method B Depth Ambiguity:** Single-frame ground-plane raycasting relies on AR plane alignment and sparse AR point-cloud height, which degrades on tall boxes or sparse surfaces compared to multi-view Method A.
4. **Printed Box Artwork & Motion Blur:** High-contrast book covers/cereal graphics create false interior edges (mitigated by learned YOLO-Pose + outlier-view filtering), while smooth uniform book covers exhibit naturally low Laplacian variance.

---

## 🧪 Verification Suite (57/57 Tests Passing)

```bash
python -m pytest box_dimensioning/ -q --tb=short
```

All 57 unit and integration tests pass across calibration, 3D geometry, quality gate, Method A routing & gravity-aligned solver, Method B single-view metrology, EPnP, Kalman filter, and scale anchor modules.

---

## 🗺️ Implementation Roadmap — All 5 Phases Complete ✅

| Phase | Milestone | Status | Key Deliverables |
|:---:|:---|:---:|:---|
| **Phase 1** | **EPnP Rigid Cuboid Solver** | ✅ Done | `cv2.solvePnP(EPNP)` → `solvePnPRefineLM` → Nelder-Mead joint pose+scale optimization. Eliminates depth stretch. |
| **Phase 2** | **Ground Plane RANSAC + Snapping** | ✅ Done | RANSAC plane estimation, gravity axis alignment, cuboid base snapping to surface. |
| **Phase 3** | **Google Objectron Visual HUD** | ✅ Done | 12 blue edges `(240,130,30)`, pink diagonal cross on front/top face, black cross on base face. |
| **Phase 4** | **6-DOF Kalman Filter Smoothing** | ✅ Done | 19-dim constant-velocity Kalman filter with Mahalanobis outlier gating. 80%+ jitter suppression. |
| **Phase 5** | **WebRTC Mobile Live Scanning** | ✅ Done | `streamlit-webrtc` real-time browser/phone camera streaming with live tracking HUD overlay. |

---

## ⚡ Quick Start

### 1. Installation

```bash
# Clone the repository
git clone https://github.com/Ishtiak-Ahmed886/box-dimensioning.git
cd box-dimensioning

# Setup virtual environment
python -m venv .venv
.\.venv\Scripts\activate      # Windows
# source .venv/bin/activate   # Linux / macOS

# Install dependencies
pip install -r requirements.txt
```

### 2. Launch Local Streamlit Dashboard

```bash
streamlit run streamlit_app.py
```
Open your browser at `http://localhost:8501`.

### 3. Run CLI Tools

```bash
# Calibrate camera from chessboard images
python -m box_dimensioning.app.cli calibrate --dir data/calibration

# Measure a parcel sequence
python -m box_dimensioning.app.cli measure --seq data/objectron/cereal_box/batch-26/22 --method A

# Run benchmark evaluation
python -m box_dimensioning.app.cli benchmark --data-dir data/objectron --max-seq 20
```

---

## 📐 Volumetric Weight Formula

Major couriers (DHL, FedEx, UPS, Aramex) bill parcel shipments based on dimensional weight:

$$\text{Volumetric Weight (kg)} = \frac{\text{Length (cm)} \times \text{Width (cm)} \times \text{Height (cm)}}{5000}$$

If $\text{Volumetric Weight} > \text{Actual Weight}$, shipping costs are billed at volumetric weight. Accurate pre-shipment dimensioning prevents unexpected carrier surcharges and optimizes cargo loading.

---

## 📄 License

Distributed under the **MIT License**. See [LICENSE](LICENSE) for details.

<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=gradient&customColorList=6,11,20&height=100&section=footer" width="100%"/>

**Developed with precision by [Ishtiak Ahmed](https://github.com/Ishtiak-Ahmed886)**  
⭐ *Star this repository if you find it helpful!*

</div>
