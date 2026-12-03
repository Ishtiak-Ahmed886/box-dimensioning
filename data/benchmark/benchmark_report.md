# Box Dimensioning & Volumetric-Weight Billing: Benchmark Report

**Generated:** 2026-12-03T03:28:51Z
**Evaluation Split:** `data/splits/test_untouched_50.txt` (50 videos, 500 A6 frames)

## Acceptance Criteria Compliance (A1 - A7)

| Criterion | Target Requirement | Measured Result | Status |
| :--- | :--- | :--- | :--- |
| **A1: Calibration RMS** | <= 0.60 px | 0.4087 px | PASSED |
| **A2: Method A MAE** | <= 2.0 cm per dim | 1.388 cm | PASSED |
| **A3: Vol-Weight Accuracy** | >= 75% within +-15% | 46.51% | FAILED |
| **A4: Method A 3D IoU** | Mean IoU >= 0.50 | 0.6465 | PASSED |
| **A5: Method B Comparison** | Full comparative eval | MAE 16.561 cm, IoU 0.0449 | EVALUATED |
| **A6: Quality Gate** | TPR >= 90%, FPR <= 10% | TPR: 85.5%, FPR: 7.0% (500 frames) | FAILED |
| **A7: Method A Latency** | <= 2.0 s per meas | mean 1.5994 s (warm: 1.546 s, cold: 4.1613 s) | PASSED |

## Method Comparison (Method A vs. Method B — Accepted Sequences)

| Metric | Method A (Multi-View) | Method B (Single-View) |
| :--- | :--- | :--- |
| **Acceptance Rate** | 87.76% (43/49) | 48.98% (24/49) |
| **Mean / Median MAE** | 1.388 / 0.83 cm (std 3.737) | 16.561 / 11.715 cm (std 13.556) |
| **Vol-Weight Within 15%** | 46.51% | 4.17% |
| **Mean 3D IoU** | 0.6465 | 0.0449 |
| **Mean / Warm Latency (CPU)** | 1.5994 / 1.546 s | 0.19 / 0.1908 s |

## Data-Driven Per-Category & Solver-Path Breakdown (Method A)

- **`book`**: 22/24 accepted | Mean MAE = 0.805 cm | VW <= 15% = 40.91% | Mean 3D IoU = 0.6068
- **`cereal_box`**: 21/25 accepted | Mean MAE = 2.0 cm | VW <= 15% = 52.38% | Mean 3D IoU = 0.688
- **Solver paths executed (Method A):** {'2d_bbox_multiview': 49}
- **Rejection reasons (Method A):** {'FRAME_TOO_BLURRY': 1, 'BOX_TRUNCATED': 5}
- **Solver paths executed (Method B):** {'singleview_ar_plane': 48, 'singleview_ransac_plane': 1}
- **Rejection reasons (Method B):** {'INVALID_CUBOID_FIT': 12, 'FRAME_TOO_BLURRY': 1, 'BOX_TRUNCATED': 11, 'CORNER_DETECTION_FAILED': 1}