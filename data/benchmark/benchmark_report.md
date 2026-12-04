# Box Dimensioning & Volumetric-Weight Billing: Benchmark Report

**Generated:** 2026-12-04T16:34:59Z
**Evaluation Split:** `data/splits/test_independent_50.txt` (50 videos, 500 A6 frames)

## Acceptance Criteria Compliance (A1 - A7)

| Criterion | Target Requirement | Measured Result | Status |
| :--- | :--- | :--- | :--- |
| **A1: Calibration RMS** | <= 0.60 px | 0.4087 px | PASSED |
| **A2: Method A MAE** | <= 2.0 cm per dim | 0.895 cm | PASSED |
| **A3: Vol-Weight Accuracy** | >= 75% within +-15% | 52.17% accepted (48.0% all valid-GT) | FAILED |
| **A4: Method A 3D IoU** | Mean IoU >= 0.50 | 0.6248 | PASSED |
| **A5: Method B Comparison** | Full comparative eval | MAE 3.046 cm, IoU 0.2965 | EVALUATED |
| **A6: Quality Gate** | TPR >= 90%, FPR <= 10% | TPR: 75.8%, FPR: 6.4% (500 frames) | FAILED |
| **A7: Method A Latency** | <= 2.0 s per meas | mean 2.3312 s (warm: 2.3294 s, cold: 2.4183 s) | FAILED |

## Method Comparison (Method A vs. Method B — Accepted Sequences)

| Metric | Method A (Multi-View) | Method B (Single-View) |
| :--- | :--- | :--- |
| **Acceptance Rate** | 92.0% (46/50) | 100.0% (50/50) |
| **Mean / Median MAE** | 0.895 / 0.74 cm (std 0.62) | 3.046 / 2.18 cm (std 2.651) |
| **Vol-Weight Within 15%** | 52.17% | 18.0% |
| **Mean 3D IoU** | 0.6248 | 0.2965 |
| **Mean / Warm Latency (CPU)** | 2.3312 / 2.3294 s | 2.0956 / 2.0898 s |

## Data-Driven Per-Category & Solver-Path Breakdown (Method A)

- **`book`**: 23/25 accepted | Mean MAE = 0.909 cm | VW <= 15% = 39.13% | Mean 3D IoU = 0.5464
- **`cereal_box`**: 23/25 accepted | Mean MAE = 0.881 cm | VW <= 15% = 65.22% | Mean 3D IoU = 0.7031
- **Solver paths executed (Method A):** {'direct_8_corner_pose_multiview': 45, '2d_bbox_multiview': 1, 'direct_8_corner_pose_rejected': 1, 'sift_dlt_triangulation': 2, 'unsupported_object_rejected': 1}
- **Rejection reasons (Method A):** {'INCONSISTENT_CORNERS': 1, 'BOX_TRUNCATED': 2, 'UNSUPPORTED_OBJECT': 1}
- **Solver paths executed (Method B):** {'singleview_ar_plane': 50}
- **Rejection reasons (Method B):** {}