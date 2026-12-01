# 50-Video Official Test Split Benchmark (Colab T4 GPU Training + Evaluation)

**Date:** 2026-12-01  
**Model trained:** YOLOv8n-Pose (`imgsz=640`, `epochs=50`, `fliplr=0.0`, `flipud=0.0`) on official train split (`150` videos -> `2,000` train + `450` val frames, split strictly by video).  
**Validation metrics:** Box `mAP50 = 0.997` (`mAP50-95 = 0.775`), Pose `mAP50 = 0.865` (`mAP50-95 = 0.723`).

## Summary (50 Official Test Videos — Method A)
- **Evaluated:** 50 (`48 ACCEPTED`, `2 REJECTED`, `0 ERRORS`)
- **Rejection reasons:** `BOX_TRUNCATED: 1` (`cereal_box/batch-32/48`), `CORNER_DETECTION_FAILED: 1` (`cereal_box/batch-37/17` — classical fallback properly rejected)
- **A2 (MAE <= 2.0 cm):** `mean = 1.71 cm`, `median = 0.90 cm`, `max = 8.83 cm` -> **PASS**
- **A4 (Mean 3D IoU >= 0.50):** `mean = 0.553`, `median = 0.636` -> **PASS**
- **A3 (Volumetric Weight within +-15% >= 75%):** `20/48 (42%)` -> **FAIL** (driven mainly by thin `book` thicknesses where ~0.6-1.0 cm absolute error causes >40% relative volume error)
- **A7 (Latency <= 2.0s):** `mean = 8.0s`, `max = 17.0s` -> **FAIL**

> Note: The Colab runtime disconnected during the ~4.5h wait on the browser download prompt before `models/custom_box_corner_pose.pt` and `reports/phase0_baseline.json` were downloaded to disk.
