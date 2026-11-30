# Project 3: Box Dimensioning from Phone Video for Volumetric-Weight Billing

## Industry context
Couriers and e-commerce logistics companies bill by the greater of actual weight and volumetric weight (commonly `L × W × H in cm ÷ 5000`). Tape-measuring parcels at intake is slow and error-prone; camera-based dimensioning removes that step.

## Problem statement
Measure the length, width and height of cuboid packages from phone video frames with known camera geometry, compute volumetric weight, and refuse unreliable frames. Results are evaluated against metric-scale 3D box annotations.

## Data requirements (public datasets)
- **Objectron (Google Research):** object-centric phone videos with AR camera poses, intrinsics, detected planes, sparse point clouds and metric-scale 3D bounding boxes. Use the cuboid categories `cereal_box` (1,609 videos) and `book` (2,024 videos): `>= 150` training and `>= 50` test videos taken from the official train/test index files. https://github.com/google-research-datasets/Objectron
- **OpenCV sample chessboard images** (`left01–left14.jpg`) for the calibration exercise. https://github.com/opencv/opencv/tree/4.x/samples/data
- **Ground truth:** `L, W, H` from the annotated box scale; volumetric weight = `L × W × H (cm) ÷ 5000` (kg).

## Functional requirements
- **F1:** Calibration exercise: calibrate from the OpenCV chessboard set (RMS reprojection error, undistortion before/after), then sanity-check Objectron intrinsics by reprojecting one annotated box.
- **F2:** Box segmentation and corner localisation: a classical pipeline (edges, contours / Hough lines, morphology or GrabCut) compared with one learned option (e.g., a promptable segmenter or a keypoint model trained on Objectron training frames).
- **F3:** Method A (multi-view geometric): select `>= 2` frames with enough baseline using the AR poses, match corners or local features (SIFT/ORB) across frames, triangulate and fit a cuboid.
- **F4:** Method B (single-view): one frame + ground plane (AR plane metadata or estimated) -> single-view metrology, or a monocular depth model scaled with the sparse AR points; fit an oriented 3D box.
- **F5:** Quality gate: reject with a reason code when the box is truncated, blur is too high (variance of Laplacian), baseline is too small (Method A) or the cuboid fit residual is too high.
- **F6:** Output: frame with the measured box reprojected as a wireframe; JSON (`L, W, H` in cm, volumetric weight in kg, method, quality flags).

## Acceptance criteria (measured on the test split)
- **A1:** Calibration RMS reprojection error `<= 0.6 px` on the OpenCV sample set.
- **A2:** Method A: mean absolute error `<= 2.0 cm` per dimension on the test videos.
- **A3:** Method A: volumetric weight within `±15%` of ground truth for `>= 75%` of test videos.
- **A4:** Method A: mean 3D IoU `>= 0.50` with the ground-truth box (Objectron's 3D IoU code).
- **A5:** Method B evaluated with the same metrics and compared with Method A (accuracy, failure modes, runtime).
- **A6:** Quality gate rejects `>= 90%` of truncated frames (any ground-truth corner outside the image, used for evaluation only) with `<= 10%` false rejections of fully visible frames.
- **A7:** Method A latency `<= 2 s` per measurement on a laptop CPU.

## Project-specific constraints
- Ground-truth box annotations are never used at inference; only images, intrinsics, AR poses, planes and point clouds.
- Training (if any) `<= 1 GPU-hour`.
- **Live viva change:** The instructor picks an unseen Objectron test video; the team measures the box live and compares the result with the annotated dimensions.
- **Where the real work is:** Precise corner localisation; printed box artwork that creates false edges; AR pose drift; choosing good frame pairs; thin books where small absolute errors become large relative errors; honest rejection of bad frames.
