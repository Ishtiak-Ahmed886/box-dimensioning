"""Generate all F1, F2, F6 saved deliverables and run the full clean benchmark."""
import os
import sys
import json
import glob
import time
import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from box_dimensioning.calibration.camera_calibrator import CameraCalibrator
from box_dimensioning.dataset.objectron_parser import load_sequence
from box_dimensioning.dataset.box_geometry import EDGES
from box_dimensioning.segmentation.classical import ClassicalBoxSegmenter
from box_dimensioning.segmentation.deep_detector import DeepBoxDetector
from box_dimensioning.pipeline.dimensioner import BoxDimensioner
from box_dimensioning.evaluation.benchmark import run_benchmark

OUT_DIR = os.path.join(ROOT, "data", "output")
os.makedirs(OUT_DIR, exist_ok=True)


def generate_f1():
    print("--- Generating F1 Calibration & Intrinsics Artifacts ---")
    calib_imgs = sorted(glob.glob(os.path.join(ROOT, "data", "calibration", "left*.jpg")))
    cal = CameraCalibrator()
    c_res = cal.calibrate(calib_imgs)
    cal.save_calibration(os.path.join(ROOT, "data", "calibration", "calibration_result.json"))

    # Side-by-side before/after undistort on left01.jpg
    sample = cv2.imread(calib_imgs[0])
    undist = cal.undistort(sample)
    cv2.putText(sample, "Before Undistort", (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    cv2.putText(undist, "After cv2.undistort", (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    combo = np.hstack([sample, undist])
    cv2.imwrite(os.path.join(OUT_DIR, "f1_undistort_before_after.jpg"), combo)

    # Objectron intrinsics sanity-check reprojection on cereal_box/batch-26/22 frame 0
    seq = load_sequence(os.path.join(ROOT, "data", "objectron", "cereal_box", "batch-26", "22"), "cereal_box/batch-26/22")
    fg0 = seq.get_frame(0)
    im0 = seq.get_image(0)
    pts_proj = seq.ground_truth.box_3d.project_to_image(
        fg0.projection_matrix, fg0.view_matrix, fg0.image_width, fg0.image_height
    )
    vis = im0.copy()
    verts = pts_proj[1:9]
    for i, j in EDGES:
        p1, p2 = tuple(pts_proj[i].astype(int)), tuple(pts_proj[j].astype(int))
        cv2.line(vis, p1, p2, (255, 130, 30), 3, cv2.LINE_AA)
    cv2.imwrite(os.path.join(OUT_DIR, "f1_objectron_reprojection.jpg"), vis)

    f1_report = {
        "rms_reprojection_error_px": round(c_res["rms_reprojection_error_px"], 4),
        "meets_A1": bool(c_res["meets_acceptance_criterion_A1"]),
        "valid_images_count": c_res["valid_images_count"],
        "objectron_sequence": "cereal_box/batch-26/22",
        "reprojected_corners_count": int(len(verts)),
        "in_frame_corners": int(np.sum((verts[:, 0] >= 0) & (verts[:, 0] <= fg0.image_width) & (verts[:, 1] >= 0) & (verts[:, 1] <= fg0.image_height))),
    }
    with open(os.path.join(OUT_DIR, "f1_intrinsics_report.json"), "w", encoding="utf-8") as f:
        json.dump(f1_report, f, indent=2)
    print(f"F1 saved: RMS={f1_report['rms_reprojection_error_px']} px")


def generate_f2_and_f6():
    print("--- Generating F2 (Classical vs Learned) & F6 (Wireframe + JSON) Artifacts ---")
    classical = ClassicalBoxSegmenter()
    learned = DeepBoxDetector()
    dim = BoxDimensioner()

    demos = [
        "book/batch-18/31",
        "book/batch-11/2",
        "cereal_box/batch-5/28",
        "cereal_box/batch-26/22",
    ]
    f2_records = []
    for idx, sid in enumerate(demos):
        seq_dir = os.path.join(ROOT, "data", "objectron", *sid.split("/"))
        seq = load_sequence(seq_dir, sid)
        im0 = seq.get_image(0)
        fg0 = seq.get_frame(0)
        gt_pts = seq.ground_truth.box_3d.project_to_image(
            fg0.projection_matrix, fg0.view_matrix, fg0.image_width, fg0.image_height
        )[1:9]
        gx1, gy1 = float(np.min(gt_pts[:, 0])), float(np.min(gt_pts[:, 1]))
        gx2, gy2 = float(np.max(gt_pts[:, 0])), float(np.max(gt_pts[:, 1]))

        t0 = time.perf_counter()
        c_res = classical.detect_corners(im0)
        t_c = time.perf_counter() - t0

        t1 = time.perf_counter()
        l_res = learned.detect(im0)
        t_l = time.perf_counter() - t1

        def bbox_iou(b):
            bx, by, bw, bh = b
            bx2, by2 = bx + bw, by + bh
            ix1, iy1 = max(bx, gx1), max(by, gy1)
            ix2, iy2 = min(bx2, gx2), min(by2, gy2)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            union = max(1e-6, bw * bh + (gx2 - gx1) * (gy2 - gy1) - inter)
            return round(inter / union, 4)

        f2_records.append({
            "sequence_id": sid,
            "classical": {
                "corners": int(len(c_res.get("corners_2d", []))),
                "bbox_iou_vs_gt": bbox_iou(c_res.get("bounding_rect", (0, 0, 0, 0))),
                "latency_ms": round(t_c * 1000, 1),
            },
            "learned_yolo_pose": {
                "method": l_res.get("method"),
                "confidence": round(float(l_res.get("confidence", 0.0)), 4),
                "corners": int(len(l_res.get("corners_8_2d", l_res.get("corners_2d", [])))),
                "bbox_iou_vs_gt": bbox_iou(l_res.get("bounding_box", (0, 0, 0, 0))),
                "latency_ms": round(t_l * 1000, 1),
            },
        })

        if idx == 3:
            # Save side-by-side F2 comparison visual on cereal_box/batch-26/22
            vis_c = im0.copy()
            for pt in c_res.get("corners_2d", []):
                cv2.circle(vis_c, (int(pt[0]), int(pt[1])), 8, (0, 165, 255), -1)
            cv2.putText(vis_c, "Classical (Canny/Contours)", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 165, 255), 3)

            vis_l = im0.copy()
            bx, by, bw, bh = l_res.get("bounding_box", (0, 0, 0, 0))
            cv2.rectangle(vis_l, (bx, by), (bx + bw, by + bh), (0, 255, 0), 3)
            for pt in l_res.get("corners_8_2d", l_res.get("corners_2d", [])):
                cv2.circle(vis_l, (int(pt[0]), int(pt[1])), 8, (0, 255, 255), -1)
            cv2.putText(vis_l, "Learned (YOLOv8n-Pose 640)", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
            cv2.imwrite(os.path.join(OUT_DIR, "f2_classical_vs_learned.jpg"), np.hstack([vis_c, vis_l]))

        # F6 output: wireframe + JSON
        safe = sid.replace("/", "_")
        out_img = os.path.join(OUT_DIR, f"f6_{safe}_wireframe.jpg")
        res = dim.dimension_sequence(seq, method="A", output_image_path=out_img)
        with open(os.path.join(OUT_DIR, f"f6_{safe}_result.json"), "w", encoding="utf-8") as jf:
            json.dump(res, jf, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))

    with open(os.path.join(OUT_DIR, "f2_comparison.json"), "w", encoding="utf-8") as f:
        json.dump(f2_records, f, indent=2)
    print(f"F2 & F6 artifacts saved in {OUT_DIR}")


if __name__ == "__main__":
    generate_f1()
    generate_f2_and_f6()
    print("--- Running Full Clean Benchmark on All Local Official Test Videos ---")
    rep = run_benchmark(
        data_dir=os.path.join(ROOT, "data", "objectron"),
        calibration_dir=os.path.join(ROOT, "data", "calibration"),
        output_dir=os.path.join(ROOT, "data", "benchmark"),
        max_sequences=100,
    )
    print("Benchmark Summary:")
    print(json.dumps(rep.get("benchmark_summary", {}), indent=2))
    print("Criteria:")
    print(json.dumps(rep.get("criteria_results", {}), indent=2))
