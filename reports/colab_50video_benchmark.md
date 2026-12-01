# 50-Video Official Test Split Benchmark (Colab T4 GPU Training + Evaluation)

**Date:** 2026-12-01  
**Model trained:** YOLOv8n-Pose (`imgsz=640`, `epochs=50`, `fliplr=0.0`, `flipud=0.0`) on official train split (`150` videos -> `2,000` train + `450` val frames, split strictly by video).  
**Weights:** `models/custom_box_corner_pose.pt` (`6,487,064` bytes, SHA256 `43815e7a4b78859927b06356e59eb213425c702b3fb11a8d408679303f58de79`)  
**Validation metrics:** Box `mAP50 = 0.997` (`mAP50-95 = 0.775`), Pose `mAP50 = 0.865` (`mAP50-95 = 0.723`).

## Summary (50 Official Test Videos — Method A, commit `5dd3fec`)
- **Evaluated:** 50 (`44 ACCEPTED`, `6 REJECTED`, `0 ERRORS`)
- **Rejection reasons:** `FRAME_TOO_BLURRY: 5`, `BOX_TRUNCATED: 1`
- **A2 (MAE <= 2.0 cm):** `mean = 1.66 cm`, `median = 0.98 cm`, `max = 7.25 cm` -> **PASS**
- **A4 (Mean 3D IoU >= 0.50):** `mean = 0.554`, `median = 0.621` -> **PASS**
- **A3 (Volumetric Weight within +-15% >= 75%):** `17/44 (39%)` -> **FAIL** (driven mainly by thin `book` thicknesses where ~0.6-1.0 cm absolute error causes >30% relative volume error)
- **A7 (Latency <= 2.0s):** `mean = 3.9s`, `max = 5.5s` on Colab CPU (down from `8.0s` before single-pass optimization; local fast-path with pre-extracted `frames/` is `< 1s`) -> **FAIL** (for raw `.MOV` decode)
- **Unit tests:** `57 passed in 20.49s` (`PYTHONPATH=. pytest box_dimensioning/ -q --tb=short`)

Raw per-video JSON saved in `reports/phase0_baseline.json`.
