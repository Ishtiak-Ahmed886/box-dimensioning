<div align="center">

# 📦 BoxMeasure AI

**100% Offline Android ARCore + On-Device LiteRT (`YOLOv8n-Pose v2`) 3D Parcel & Book Dimensioning for Volumetric-Weight Billing**

[![Download Signed APK](https://img.shields.io/badge/Download%20APK-v2.0.0%20(46.7%20MB)-2563EB?style=for-the-badge&logo=android&logoColor=white)](https://github.com/Ishtiak-Ahmed886/box-dimensioning/releases/latest/download/BoxMeasure-AI-v2.0.0.apk)
[![GitHub Releases](https://img.shields.io/badge/GitHub%20Releases-All%20Builds-0F172A?style=for-the-badge&logo=github&logoColor=white)](https://github.com/Ishtiak-Ahmed886/box-dimensioning/releases)

<br/>

[![Android](https://img.shields.io/badge/Android-API%2024%2B%20(ARCore)-3DDC84?style=flat-square&logo=android&logoColor=white)](android/)
[![Kotlin](https://img.shields.io/badge/Kotlin%20%7C%20Compose-Jetpack%20Material%203-7F52FF?style=flat-square&logo=kotlin&logoColor=white)](android/app/src/main/java/com/boxmeasure/ai/ui/)
[![LiteRT v2](https://img.shields.io/badge/LiteRT-YOLOv8n--Pose%20v2%20(3--Class)-FF6F00?style=flat-square)](android/app/src/main/assets/box_corner_multiclass.tflite)
[![JVM Tests](https://img.shields.io/badge/Kotlin%20Unit%20Tests-25%2F25%20Passed-16A34A?style=flat-square)](android/app/src/test/java/com/boxmeasure/ai/GeometryParityTest.kt)
[![Python Tests](https://img.shields.io/badge/pytest-81%20passed%2C%201%20skipped-16A34A?style=flat-square)](box_dimensioning/tests/)
[![Device Verified](https://img.shields.io/badge/Hardware-moto%20g96%205G%20Verified-16A34A?style=flat-square)](android/app/src/androidTest/java/com/boxmeasure/ai/DeviceRuntimeInstrumentationTest.kt)
[![License](https://img.shields.io/badge/License-MIT-64748B?style=flat-square)](LICENSE)

</div>

---

## 📲 Download & Use the Android App (No PC or Server Required)

> **Direct Signed APK Download:**
> 👉 **[BoxMeasure-AI-v2.0.0.apk (46.7 MB · v2 Signed Release)](https://github.com/Ishtiak-Ahmed886/box-dimensioning/releases/latest/download/BoxMeasure-AI-v2.0.0.apk)**
> SHA-256: `274F87F388263B0CAFCAA0303FAA43AC35ED5439FBF9A9ED7459B9282E534D4D`

### Quick Start in 3 Steps
1. **Install on Android (`7.0+` / API 24+):** Download `BoxMeasure-AI-v2.0.0.apk` on your phone and install it (**100% offline** — only `CAMERA` permission is declared; zero `INTERNET` permission).
2. **Test Immediately with Built-in Demo Videos (`Video` Tab):** Open the **Video** tab and tap any of the **4 bundled offline benchmark clips** (`Book #1`, `Book #2`, `Cereal Box`, or `Negative: Cup`) or pick any `.MOV` / `.mp4` from your phone storage to inspect frame-by-frame **8-Corner Pose Detection**, **Quality Gate**, **3D Proportions / Known-Edge Calibration**, and **JSON/CSV Exports**.
3. **Measure Physical Boxes Live (`AR Scan` Tab):** Point your phone camera at any **Book** or **Cereal Box**:
   - **View Quick 3D (`Method B` / Depth):** Instant 1-shot 3D cuboid via ARCore Depth API or detected tabletop plane.
   - **Multi-View (`Method A`):** Tap `+ Capture` from `2+` distinct angles (`>= 5 cm` sideways movement) for triangulated metric `L × W × H` (`cm`) & **Volumetric / Billable Weight** (`L × W × H / 5000` kg).

---

## 📱 App UI & Verified Output Screenshots

<div align="center">
<table>
  <tr>
    <td align="center" width="25%"><b>Home & App Guide</b><br/><img src="docs/images/app_home.png" alt="Home Screen" width="210"/></td>
    <td align="center" width="25%"><b>Built-in Test Videos</b><br/><img src="docs/images/app_video_presets.png" alt="Bundled Video Presets" width="210"/></td>
    <td align="center" width="25%"><b>Book 8-Corner Pose</b><br/><img src="docs/images/app_video_book_pose.png" alt="Book 8-Corner Wireframe" width="210"/></td>
    <td align="center" width="25%"><b>Cereal 8-Corner Pose</b><br/><img src="docs/images/app_video_cereal_pose.png" alt="Cereal Box 8-Corner Wireframe" width="210"/></td>
  </tr>
  <tr>
    <td align="center" width="25%"><b>3D Model & Billing</b><br/><img src="docs/images/app_3d_cuboid.png" alt="Interactive 3D Cuboid Model" width="210"/></td>
    <td align="center" width="25%"><b>Saved Wireframe Detail</b><br/><img src="docs/images/app_scan_detail.png" alt="Saved Scan Detail Wireframe" width="210"/></td>
    <td align="center" width="25%"><b>Offline Scan History</b><br/><img src="docs/images/app_history.png" alt="Scan History" width="210"/></td>
    <td align="center" width="25%"><b>Live ARCore Scan</b><br/><img src="docs/images/app_ar_live.png" alt="Live AR Scan" width="210"/></td>
  </tr>
</table>
</div>

---

## ✨ Key Capabilities (`F1` – `F6`)

| Module | What It Does On-Device (100% Offline) |
| :--- | :--- |
| **F1 · Camera Calibration & Intrinsics** | OpenCV chessboard calibration baseline (`RMS = 0.4087 px` across `13/13` valid chessboard images; `fx=536.07, fy=536.02, cx=342.37, cy=235.54`) + interactive **Undistort Before/After** & **Objectron 3D Sanity** image viewer + live ARCore sensor intrinsics verification in `Settings`. |
| **F2 · 8-Corner Pose vs Classical Contour** | Learned 3-class **YOLOv8n-Pose v2** (`BOOK`, `CEREAL_BOX`, `OTHER_OBJECT`) predicting bounding box + **8 semantic cuboid corners** (`12.2 MB` LiteRT `box_corner_multiclass.tflite`), plus **F2 Classical** Sobel overlay toggle & live on-device Hobbit book benchmark runner in `Settings`. |
| **F3 · Method A (Multi-View ARCore)** | Multi-angle ray triangulation from ARCore World VIO poses (configurable baseline `3–15 cm`, default `5 cm`) + 9-DOF cuboid optimization. |
| **F4 · Method B & Quick 3D Depth** | Single-view ARCore horizontal plane (`planeYWorld`) or ARCore Depth API distance (`16-bit depth`) cuboid fit + `Auto Hybrid / Multi-View A / 1-Shot B` mode switcher + interactive shaded 3D viewer & optional **Known Longest Edge (cm)** calibration. |
| **F5 · Quality Gate & Volumetric Billing** | Rejects blur (configurable Laplacian cutoff `2–24`, default `8.0`), truncated corners, occluded keypoints, small baselines, bad fits, and non-box objects (`cup`, `bottle`, `shoe` → `UNSUPPORTED_OBJECT`). Selectable volumetric divisor (`4000 Express`, `5000 Courier`, `6000 Econ`) & `max(Actual, Volumetric)` billable weight. |
| **F6 · Offline Video Test & Exports** | Native `MediaMetadataRetriever` frame extractor for both **4 bundled Objectron demo clips** and user `.MOV` / `.mp4` videos, Room offline history DB, annotated keyframe wireframes, in-app **Raw F6 JSON Inspector**, and Android SAF `JSON` / batch `CSV` exports. |

---

## 📊 Verified `v2` Benchmark & Testing Results

### Python Research Evaluation (`data/splits/test_independent_50.txt` — 50 videos / 500 frames & `test_independent_neg_15.txt`)

| Criterion | Target | Measured `v2` Result | Status |
| :--- | :--- | :--- | :--- |
| **A1 · OpenCV Calibration RMS** | `<= 0.60 px` | **`0.4087 px`** (`13/13` valid images) | **PASSED** |
| **A2 · Method A Dimension MAE** | `<= 2.0 cm` | **`0.895 cm`** mean (`0.74 cm` median, `46/50` accepted) | **PASSED** |
| **A3 · Volumetric Weight `±15%`** | `>= 75%` | `52.17%` accepted (`48.0%` all valid-GT) | **EVALUATED** |
| **A4 · Method A Mean 3D IoU** | `>= 0.50` | **`0.6248`** (`0.7031` on `cereal_box`, `0.5464` on `book`) | **PASSED** |
| **A5 · Method B Single-View** | Comparative eval | `3.046 cm` MAE (`2.18 cm` median), `0.2965` 3D IoU (`50/50` accepted) | **EVALUATED** |
| **A6 · Truncation Gate (`500` frames)** | `TPR >= 90%`, `FPR <= 10%` | `TPR = 75.8%`, **`FPR = 6.4%`** | **FPR PASSED** |
| **A7 · Method A Host Latency** | Mean `<= 2.0 s` | `2.3312 s` mean (`2.3294 s` warm CPU) | **MEASURED** |
| **Negative Control Rejection (`n=15`)** | Reject non-boxes | Method A: `14/15` rejected (`1/15` false accept on `shoe/batch-9/35`); Method B: `7/15` rejected | **EVALUATED** |

### Automated & Physical Device Checks
- **Android Kotlin JVM Tests ([GeometryParityTest.kt](android/app/src/test/java/com/boxmeasure/ai/GeometryParityTest.kt)):** **`25 / 25 passed`** (`0 failed, 0 skipped`).
- **On-Device Instrumentation (`DeviceRuntimeInstrumentationTest` on Motorola `moto g96 5G`, Android 16 / SDK 36):** **`5 / 5 passed`** (`3,352 ms`: `BOOK conf=0.922`, `CEREAL_BOX conf=0.936`, `cup/bottle/shoe -> OTHER_OBJECT`, Room DB migration, YUV 90° conversion & CSV export).
- **Real Video Verification on Phone:** Bundled presets verified end-to-end on `moto g96 5G` (`Book #1`: `8/8 ACCEPTED`, `Cereal Box`: `8/8 ACCEPTED`, `Negative Cup`: `0/8 REJECTED UNSUPPORTED_OBJECT`, `0` logcat crashes).
- **Python Test Suite (`pytest box_dimensioning/tests`):** **`81 passed, 1 skipped`** (`test_mobile_api.py:6` skipped when optional `fastapi` is omitted).

---

## 🛠️ Build from Source

### Android Studio / Gradle (`android/`)
```powershell
cd android
.\gradlew.bat testDebugUnitTest lintDebug assembleRelease
```
- **Model Assets:** `android/app/src/main/assets/box_corner_multiclass.tflite` (`12,833,466 B`, NCHW `[1, 3, 640, 640]`) & 4 demo clips in `android/app/src/main/assets/test_videos/`.
- **Release Signing:** Provide `android/keystore.properties` (gitignored) or `BOXMEASURE_KEYSTORE_*` environment variables.

### Python Research Pipeline (`box_dimensioning/`)
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest box_dimensioning/tests -q --tb=short -rs
```

---

## 📂 Clean Repository Structure

```text
├── android/                     # Standalone native Android app (Kotlin + Jetpack Compose + ARCore + LiteRT)
│   └── app/src/main/assets/     #   Bundled v2 TFLite model + 4 built-in offline Objectron test videos
├── box_dimensioning/            # Python geometry, calibration, Objectron parser, Method A/B, & pytest suite
├── data/                        # Chessboard calibration set, zero-leakage splits, and v2 benchmark reports
├── docs/images/                 # Verified Android app & pipeline visualization screenshots
├── models/                      # PyTorch YOLOv8n-Pose v2 checkpoint (custom_box_corner_pose.pt)
├── notebooks/                   # Colab / Kaggle GPU training runners
├── scripts/                     # Calibration diagnostics & deliverable generation scripts
├── shared_fixtures/             # Cross-language Python <-> Kotlin geometry parity fixtures
├── ASSIGNMENT.md                # Original problem specification & F1-F6 / A1-A7 criteria
└── README.md
```

---

## 📄 License

Released under the [MIT License](LICENSE).
