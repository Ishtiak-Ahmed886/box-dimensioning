# Box Dimensioning & Volumetric-Weight Billing: Benchmark Report

**Generated:** 2026-12-02T14:52:17Z

## Acceptance Criteria Compliance (A1 - A7)

| Criterion | Target Requirement | Measured Result | Status |
| :--- | :--- | :--- | :--- |
| **A1: Calibration RMS** | <= 0.60 px | 0.4087 px | PASSED |
| **A2: Method A MAE** | <= 2.0 cm per dim | 1.438 cm | PASSED |
| **A3: Vol-Weight Accuracy** | >= 75% within +-15% | 30.0% | FAILED |
| **A4: Method A 3D IoU** | Mean IoU >= 0.50 | 0.5643 | PASSED |
| **A5: Method B Comparison** | Full comparative eval | MAE 15.608 cm, IoU 0.052 | EVALUATED |
| **A6: Quality Gate** | TPR >= 90%, FPR <= 10% | TPR: 11.8%, FPR: 1.7% (199 frames) | FAILED |
| **A7: Method A Latency** | <= 2.0 s per meas | mean 5.4115 s (warm: 4.1568 s, cold: 29.2514 s) | FAILED |

## Method Comparison (Method A vs. Method B — Accepted Sequences)

| Metric | Method A (Multi-View) | Method B (Single-View) |
| :--- | :--- | :--- |
| **Acceptance Rate** | 100.0% (20/20) | 55.0% (11/20) |
| **Mean / Median MAE** | 1.438 / 1.055 cm (std 0.871) | 15.608 / 11.76 cm (std 15.695) |
| **Vol-Weight Within 15%** | 30.0% | 0.0% |
| **Mean 3D IoU** | 0.5643 | 0.052 |
| **Mean / Warm Latency (CPU)** | 5.4115 / 4.1568 s | 0.5484 / 0.5441 s |

## Data-Driven Per-Category & Solver-Path Breakdown (Method A)

- **`book`**: 11/11 accepted | Mean MAE = 1.205 cm | VW <= 15% = 18.18% | Mean 3D IoU = 0.5462
- **`cereal_box`**: 9/9 accepted | Mean MAE = 1.722 cm | VW <= 15% = 44.44% | Mean 3D IoU = 0.5865
- **Solver paths executed (Method A):** {'2d_bbox_multiview': 20}
- **Rejection reasons (Method A):** {}
- **Solver paths executed (Method B):** {'singleview_ar_plane': 20}
- **Rejection reasons (Method B):** {'INVALID_CUBOID_FIT': 7, 'BOX_TRUNCATED': 2}