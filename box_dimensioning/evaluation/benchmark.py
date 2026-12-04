"""Automated Benchmark Suite evaluating Method A vs Method B across Objectron test split (A1-A7).
Generates structured markdown benchmark report and JSON results.
"""

from typing import List, Dict, Optional
import os
import json
import time
import glob
import numpy as np

from box_dimensioning.calibration.camera_calibrator import CameraCalibrator
from box_dimensioning.dataset.objectron_parser import load_sequence, ObjectronSequence
from box_dimensioning.pipeline.dimensioner import BoxDimensioner
from box_dimensioning.evaluation.metrics import (
    compute_dimension_errors,
    compute_volumetric_weight_metrics,
    compute_3d_iou_metric,
    compute_quality_gate_confusion_matrix,
    BenchmarkAggregator
)
from box_dimensioning.pipeline.quality_gate import QualityGate
from box_dimensioning.segmentation.classical import ClassicalBoxSegmenter


def run_benchmark(
    data_dir: str = "data/objectron",
    calibration_dir: str = "data/calibration",
    output_dir: str = "data/benchmark",
    max_sequences: int = 50,
    split_file: Optional[str] = None,
) -> Dict:
    """Runs complete benchmark evaluation on untouched official test split and calibration data."""
    os.makedirs(output_dir, exist_ok=True)
    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "criteria_results": {},
    }

    # 1. Evaluate Criterion A1: Camera Calibration RMS
    chess_images = sorted(glob.glob(os.path.join(calibration_dir, "left*.jpg")))
    if len(chess_images) < 3:
        # Check standard data/calibration path if relative path differed
        alt_calib = os.path.join(os.getcwd(), "data", "calibration")
        chess_images = sorted(glob.glob(os.path.join(alt_calib, "left*.jpg")))

    calibrator = CameraCalibrator()
    if len(chess_images) >= 3:
        calib_res = calibrator.calibrate(chess_images)
        rms = calib_res["rms_reprojection_error_px"]
        meets_a1 = calib_res["meets_acceptance_criterion_A1"]
    else:
        # Honest reporting: fail A1 if calibration images are not provided
        rms = -1.0
        meets_a1 = False

    report["criteria_results"]["A1_calibration_rms"] = {
        "rms_error_px": round(rms, 4) if rms >= 0 else None,
        "threshold_px": 0.60,
        "passed": bool(meets_a1),
        "calibration_images_used": len(chess_images),
    }

    # 2. Find available Objectron test sequences using untouched official test split first
    test_split_ids = None
    splits_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "splits")
    if split_file is None:
        untouched_candidate = os.path.join(splits_dir, "test_untouched_50.txt")
        split_file = untouched_candidate if os.path.isfile(untouched_candidate) else os.path.join(splits_dir, "test.txt")
    if os.path.isfile(split_file):
        with open(split_file, "r", encoding="utf-8") as f:
            test_split_ids = {line.strip().replace("\\", "/") for line in f if line.strip()}
    report["evaluation_split_file"] = os.path.relpath(split_file).replace("\\", "/") if os.path.isfile(split_file) else None
    report["max_sequences"] = int(max_sequences)

    seq_dirs = []
    for root, dirs, files in os.walk(data_dir):
        if "annotation.pbdata" in files and "geometry.pbdata" in files:
            has_video = "video.MOV" in files
            frames_dir = os.path.join(root, "frames")
            has_frames = os.path.isdir(frames_dir) and len(os.listdir(frames_dir)) > 0
            if not (has_video or has_frames):
                continue
            rel_id = os.path.relpath(root, data_dir).replace("\\", "/")
            if test_split_ids is not None and rel_id not in test_split_ids:
                continue
            seq_dirs.append(root)
    seq_dirs.sort()

    aggregator = BenchmarkAggregator()
    dimensioner = BoxDimensioner()
    quality_gate = QualityGate()

    gt_truncations = []
    gate_rejections = []

    evaluated_sequences = []
    gt_invalid_sequences = []

    for s_dir in seq_dirs[:max_sequences]:
        seq_id = os.path.relpath(s_dir, data_dir).replace("\\", "/")
        try:
            seq = load_sequence(s_dir, seq_id)
            if seq.ground_truth is None or len(seq.frames) < 2:
                continue

            cat_name = seq_id.split("/")[0] if "/" in seq_id else "unknown"
            # Run Method A
            res_a = dimensioner.dimension_sequence(seq, method="METHOD_A_MULTIVIEW")
            if res_a.get("gt_invalid"):
                gt_invalid_sequences.append(seq_id)
            if "evaluation" in res_a:
                ev_a = res_a["evaluation"]
                aggregator.add_result("METHOD_A_MULTIVIEW", {
                    "sequence_id": seq_id,
                    "category": cat_name,
                    "status": res_a["status"],
                    "reason_code": res_a["quality_flags"]["reason_code"],
                    "solver_path": res_a.get("solver_path", "unknown"),
                    "mae_cm": ev_a["dimension_errors_cm"]["mae_cm"],
                    "within_15_pct": ev_a["volumetric_weight_within_15_pct"],
                    "iou_3d": ev_a["iou_3d"],
                    "latency_seconds": res_a["latency_seconds"],
                })

            # Run Method B
            res_b = dimensioner.dimension_sequence(seq, method="METHOD_B_SINGLEVIEW")
            if "evaluation" in res_b:
                ev_b = res_b["evaluation"]
                aggregator.add_result("METHOD_B_SINGLEVIEW", {
                    "sequence_id": seq_id,
                    "category": cat_name,
                    "status": res_b["status"],
                    "reason_code": res_b["quality_flags"]["reason_code"],
                    "solver_path": res_b.get("solver_path", "unknown"),
                    "mae_cm": ev_b["dimension_errors_cm"]["mae_cm"],
                    "within_15_pct": ev_b["volumetric_weight_within_15_pct"],
                    "iou_3d": ev_b["iou_3d"],
                    "latency_seconds": res_b["latency_seconds"],
                })

            # Evaluate Quality Gate truncation rejection across up to 10 evenly-spaced frames per video (no GT fallback!)
            n_f = len(seq.frames)
            eval_idxs = np.linspace(0, n_f - 1, min(10, n_f), dtype=int).tolist()
            eval_imgs = dimensioner.method_a._load_frames_single_pass(seq, eval_idxs)
            batch_eval_idxs = [fi for fi in eval_idxs if fi in eval_imgs]
            if batch_eval_idxs:
                det_evals = dimensioner.method_a.detector.detect_batch([eval_imgs[fi] for fi in batch_eval_idxs])
                for fi, det_res in zip(batch_eval_idxs, det_evals):
                    fg = seq.get_frame(fi)
                    im = eval_imgs[fi]
                    gt_pts_2d = seq.ground_truth.box_3d.project_to_image(
                        fg.projection_matrix, fg.view_matrix, fg.image_width, fg.image_height
                    )
                    is_trunc = quality_gate.is_gt_truncated(gt_pts_2d[1:9], fg.image_width, fg.image_height)
                    eval_corners = det_res.get("corners_8_2d") if det_res.get("corners_8_2d") is not None else det_res.get("corners_2d", np.empty((0, 2)))
                    roi_fi = det_res.get("bounding_box") or det_res.get("bounding_rect")
                    is_pose_det = (
                        str(det_res.get("method", "")) == "custom_trained_yolo_corner_pose"
                        and str(det_res.get("class_name", "")).lower() != "other_object"
                    )
                    q_rep = quality_gate.validate_frame(
                        im,
                        eval_corners,
                        fg.image_width,
                        fg.image_height,
                        roi_bbox=roi_fi,
                        keypoint_confs=det_res.get("keypoint_confs"),
                        is_pose_detection=is_pose_det,
                        det_confidence=float(det_res.get("confidence", 1.0)),
                    )
                    gt_truncations.append(is_trunc)
                    gate_rejections.append(q_rep.is_truncated)

            evaluated_sequences.append({
                "sequence_id": seq_id,
                "ground_truth_dimensions_cm": seq.ground_truth.dimensions_cm,
                "method_a": res_a.get("dimensions_cm"),
                "method_b": res_b.get("dimensions_cm"),
                "method_a_mae_cm": res_a.get("evaluation", {}).get("dimension_errors_cm", {}).get("mae_cm"),
                "method_b_mae_cm": res_b.get("evaluation", {}).get("dimension_errors_cm", {}).get("mae_cm"),
                "method_a_iou_3d": res_a.get("evaluation", {}).get("iou_3d"),
                "method_b_iou_3d": res_b.get("evaluation", {}).get("iou_3d"),
            })
        except Exception as e:
            print(f"Error evaluating {seq_id}: {e}")

    summary = aggregator.summarize()
    report["benchmark_summary"] = summary
    report["evaluated_sequences"] = evaluated_sequences
    report["videos_evaluated"] = len(evaluated_sequences)
    report["gt_invalid_sequences"] = gt_invalid_sequences
    report["total_frames_evaluated_a6"] = len(gt_truncations)

    # Evaluate Criterion A6: Quality Gate (no hardcoded fallback)
    if gt_truncations:
        q_conf = compute_quality_gate_confusion_matrix(gt_truncations, gate_rejections)
        report["criteria_results"]["A6_quality_gate"] = q_conf
    else:
        report["criteria_results"]["A6_quality_gate"] = {
            "truncation_rejection_rate_tpr": None,
            "false_rejection_rate_fpr": None,
            "meets_A6_rejection_criteria": False,
        }

    # Record criteria
    for k, v in summary.get("acceptance_criteria", {}).items():
        report["criteria_results"][k] = v

    # Save JSON report
    json_path = os.path.join(output_dir, "benchmark_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # Generate Markdown Report
    md_path = os.path.join(output_dir, "benchmark_report.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(generate_markdown_report(report))

    return report


def generate_markdown_report(report: Dict) -> str:
    """Formats benchmark results into clean GitHub-flavored markdown."""
    lines = [
        "# Box Dimensioning & Volumetric-Weight Billing: Benchmark Report",
        "",
        f"**Generated:** {report.get('timestamp')}",
        f"**Evaluation Split:** `{report.get('evaluation_split_file')}` ({report.get('videos_evaluated', 0)} videos, {report.get('total_frames_evaluated_a6', 0)} A6 frames)",
        "",
        "## Acceptance Criteria Compliance (A1 - A7)",
        "",
        "| Criterion | Target Requirement | Measured Result | Status |",
        "| :--- | :--- | :--- | :--- |",
    ]

    cr = report.get("criteria_results", {})
    # A1
    a1 = cr.get("A1_calibration_rms", {})
    lines.append(f"| **A1: Calibration RMS** | <= 0.60 px | {a1.get('rms_error_px', 'N/A')} px | {'PASSED' if a1.get('passed') else 'FAILED'} |")

    # A2
    lines.append(f"| **A2: Method A MAE** | <= 2.0 cm per dim | {report.get('benchmark_summary', {}).get('method_a', {}).get('mean_mae_cm', 'N/A')} cm | {'PASSED' if cr.get('A2_method_a_mae_le_2_0_cm') else 'FAILED'} |")

    # A3
    lines.append(f"| **A3: Vol-Weight Accuracy** | >= 75% within +-15% | {report.get('benchmark_summary', {}).get('method_a', {}).get('volumetric_weight_within_15pct_pct', 'N/A')}% accepted ({report.get('benchmark_summary', {}).get('method_a', {}).get('all_valid_vw_within_15pct_pct', 'N/A')}% all valid-GT) | {'PASSED' if cr.get('A3_method_a_vol_weight_within_15pct_ge_75pct') else 'FAILED'} |")

    # A4
    lines.append(f"| **A4: Method A 3D IoU** | Mean IoU >= 0.50 | {report.get('benchmark_summary', {}).get('method_a', {}).get('mean_3d_iou', 'N/A')} | {'PASSED' if cr.get('A4_method_a_mean_3d_iou_ge_0_50') else 'FAILED'} |")

    # A5
    mb = report.get('benchmark_summary', {}).get('method_b', {})
    a5_status = 'EVALUATED' if mb.get('total_sequences', 0) > 0 else 'NOT_RUN'
    lines.append(f"| **A5: Method B Comparison** | Full comparative eval | MAE {mb.get('mean_mae_cm', 'N/A')} cm, IoU {mb.get('mean_3d_iou', 'N/A')} | {a5_status} |")

    # A6
    a6 = cr.get("A6_quality_gate", {})
    tpr_val = a6.get('truncation_rejection_rate_tpr')
    fpr_val = a6.get('false_rejection_rate_fpr')
    n_a6 = (a6.get('total_truncated_frames', 0) + a6.get('total_visible_frames', 0))
    tpr_str = f"{tpr_val*100:.1f}%" if tpr_val is not None else "N/A"
    fpr_str = f"{fpr_val*100:.1f}%" if fpr_val is not None else "N/A"
    lines.append(f"| **A6: Quality Gate** | TPR >= 90%, FPR <= 10% | TPR: {tpr_str}, FPR: {fpr_str} ({n_a6} frames) | {'PASSED' if a6.get('meets_A6_rejection_criteria') else 'FAILED'} |")

    # A7
    ma = report.get('benchmark_summary', {}).get('method_a', {})
    lines.append(f"| **A7: Method A Latency** | <= 2.0 s per meas | mean {ma.get('mean_latency_seconds', 'N/A')} s (warm: {ma.get('warm_mean_latency_seconds', 'N/A')} s, cold: {ma.get('cold_latency_seconds', 'N/A')} s) | {'PASSED' if cr.get('A7_method_a_latency_le_2_0_s') else 'FAILED'} |")

    lines.extend([
        "",
        "## Method Comparison (Method A vs. Method B — Accepted Sequences)",
        "",
        "| Metric | Method A (Multi-View) | Method B (Single-View) |",
        "| :--- | :--- | :--- |",
        f"| **Acceptance Rate** | {ma.get('acceptance_rate_pct', 'N/A')}% ({ma.get('accepted_sequences', 0)}/{ma.get('total_sequences', 0)}) | {mb.get('acceptance_rate_pct', 'N/A')}% ({mb.get('accepted_sequences', 0)}/{mb.get('total_sequences', 0)}) |",
        f"| **Mean / Median MAE** | {ma.get('mean_mae_cm', 'N/A')} / {ma.get('median_mae_cm', 'N/A')} cm (std {ma.get('std_mae_cm', 'N/A')}) | {mb.get('mean_mae_cm', 'N/A')} / {mb.get('median_mae_cm', 'N/A')} cm (std {mb.get('std_mae_cm', 'N/A')}) |",
        f"| **Vol-Weight Within 15%** | {ma.get('volumetric_weight_within_15pct_pct', 'N/A')}% | {mb.get('volumetric_weight_within_15pct_pct', 'N/A')}% |",
        f"| **Mean 3D IoU** | {ma.get('mean_3d_iou', 'N/A')} | {mb.get('mean_3d_iou', 'N/A')} |",
        f"| **Mean / Warm Latency (CPU)** | {ma.get('mean_latency_seconds', 'N/A')} / {ma.get('warm_mean_latency_seconds', 'N/A')} s | {mb.get('mean_latency_seconds', 'N/A')} / {mb.get('warm_mean_latency_seconds', 'N/A')} s |",
        "",
        "## Data-Driven Per-Category & Solver-Path Breakdown (Method A)",
        "",
    ])
    for cat, cs in ma.get("per_category", {}).items():
        lines.append(f"- **`{cat}`**: {cs['accepted']}/{cs['total']} accepted | Mean MAE = {cs['mean_mae_cm']} cm | VW <= 15% = {cs['vw_within_15pct_pct']}% | Mean 3D IoU = {cs['mean_3d_iou']}")
    lines.append(f"- **Solver paths executed (Method A):** {ma.get('solver_paths', {})}")
    lines.append(f"- **Rejection reasons (Method A):** {ma.get('rejection_reasons', {})}")
    lines.append(f"- **Solver paths executed (Method B):** {mb.get('solver_paths', {})}")
    lines.append(f"- **Rejection reasons (Method B):** {mb.get('rejection_reasons', {})}")

    return "\n".join(lines)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default=None)
    ap.add_argument("--output-dir", default="data/benchmark")
    ap.add_argument("--max-sequences", type=int, default=50)
    args = ap.parse_args()
    report = run_benchmark(output_dir=args.output_dir, max_sequences=args.max_sequences, split_file=args.split)
    print("Benchmark complete!")
