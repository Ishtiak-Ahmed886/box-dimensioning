"""Phase 0 baseline: Run current pipeline on test videos and record honest metrics."""
import os
import sys
import json
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from box_dimensioning.dataset.objectron_parser import load_sequence
from box_dimensioning.dataset.box_geometry import compute_volumetric_weight
from box_dimensioning.pipeline.method_a_multiview import MethodAMultiView
from box_dimensioning.pipeline.quality_gate import QualityGate
from box_dimensioning.evaluation.metrics import (
    compute_dimension_errors,
    compute_volumetric_weight_metrics,
    compute_3d_iou_metric,
)

OBJECTRON_DIR = os.path.join(ROOT, "data", "objectron")
SPLITS_DIR = os.path.join(ROOT, "data", "splits")
REPORTS_DIR = os.path.join(ROOT, "reports")


def run_baseline():
    os.makedirs(REPORTS_DIR, exist_ok=True)

    # Load test videos that have video.MOV
    test_list_path = os.path.join(SPLITS_DIR, "test_with_video.txt")
    if not os.path.isfile(test_list_path):
        print("ERROR: data/splits/test_with_video.txt not found. Run phase0_setup.py first.")
        return

    with open(test_list_path) as f:
        test_ids = [line.strip() for line in f if line.strip()]

    print(f"Test videos with video.MOV: {len(test_ids)}")

    # Init pipeline (Method A)
    qg = QualityGate()
    pipeline_a = MethodAMultiView(quality_gate=qg, num_views=8)

    results = []
    for i, vid_id in enumerate(test_ids):
        seq_dir = os.path.join(OBJECTRON_DIR, vid_id)
        vid_path = os.path.join(seq_dir, "video.MOV")
        geom_path = os.path.join(seq_dir, "geometry.pbdata")

        if not os.path.isfile(geom_path):
            print(f"[{i+1}/{len(test_ids)}] SKIP {vid_id}: no geometry.pbdata")
            continue
        if not os.path.isfile(vid_path):
            print(f"[{i+1}/{len(test_ids)}] SKIP {vid_id}: no video.MOV")
            continue

        print(f"[{i+1}/{len(test_ids)}] {vid_id}...", end=" ", flush=True)

        try:
            seq = load_sequence(seq_dir, vid_id)
            if len(seq) < 2:
                print("SKIP (too few frames)")
                continue

            # Run pipeline
            t0 = time.perf_counter()
            result = pipeline_a.measure(seq)
            latency = time.perf_counter() - t0

            # GT comparison (evaluation only, never at inference)
            gt = seq.ground_truth
            entry = {
                "video_id": vid_id,
                "category": vid_id.split("/")[0],
                "status": result.status,
                "reason": result.quality_report.reason_code,
                "measured_dims": result.dimensions_cm,
                "volumetric_weight_kg": result.volumetric_weight_kg,
                "latency_s": round(latency, 2),
                "fit_residual": result.fit_residual,
                "blur_score": round(result.quality_report.blur_score, 1),
            }

            if gt is not None:
                gt_l, gt_w, gt_h = gt.dimensions_cm
                gt_dims = {"length": round(gt_l, 2), "width": round(gt_w, 2), "height": round(gt_h, 2)}
                gt_vw = gt.volumetric_weight_kg
                entry["gt_dims"] = gt_dims
                entry["gt_vw_kg"] = round(gt_vw, 4)

                dim_err = compute_dimension_errors(result.dimensions_cm, gt_dims)
                entry["mae_cm"] = dim_err["mae_cm"]

                vw_metrics = compute_volumetric_weight_metrics(result.volumetric_weight_kg, gt_vw)
                entry["vw_error_pct"] = vw_metrics["error_pct"]

                if result.measured_box_3d and gt.box_3d:
                    try:
                        iou_metrics = compute_3d_iou_metric(result.measured_box_3d, gt.box_3d)
                        entry["iou_3d"] = iou_metrics["iou_3d"]
                    except Exception:
                        entry["iou_3d"] = None
                else:
                    entry["iou_3d"] = None

            results.append(entry)
            status_str = entry["status"]
            mae_str = f"MAE={entry.get('mae_cm', '?')}"
            iou_str = f"IoU={entry.get('iou_3d', '?')}"
            print(f"{status_str} | {mae_str} | {iou_str} | {latency:.1f}s")

        except Exception as e:
            print(f"ERROR: {e}")
            results.append({"video_id": vid_id, "status": "ERROR", "error": str(e)})

    # Save results
    results_path = os.path.join(REPORTS_DIR, "phase0_baseline.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved baseline results to {results_path}")

    # Print summary
    print_summary(results)


def print_summary(results):
    accepted = [r for r in results if r.get("status") == "ACCEPTED"]
    rejected = [r for r in results if r.get("status") == "REJECTED"]
    errors = [r for r in results if r.get("status") == "ERROR"]

    print(f"\n{'='*70}")
    print(f"PHASE 0 BASELINE SUMMARY")
    print(f"{'='*70}")
    print(f"Total test videos evaluated: {len(results)}")
    print(f"  ACCEPTED: {len(accepted)}")
    print(f"  REJECTED: {len(rejected)}")
    print(f"  ERRORS:   {len(errors)}")

    if rejected:
        from collections import Counter
        reasons = Counter(r.get("reason", "?") for r in rejected)
        print(f"\nRejection reasons:")
        for reason, cnt in reasons.most_common():
            print(f"  {reason}: {cnt}")

    if accepted:
        maes = [r["mae_cm"] for r in accepted if "mae_cm" in r]
        ious = [r["iou_3d"] for r in accepted if r.get("iou_3d") is not None]
        vw_errs = [r["vw_error_pct"] for r in accepted if "vw_error_pct" in r]
        lats = [r["latency_s"] for r in accepted if "latency_s" in r]

        if maes:
            print(f"\nAccepted-only metrics:")
            print(f"  MAE (cm):  mean={sum(maes)/len(maes):.2f}, median={sorted(maes)[len(maes)//2]:.2f}, max={max(maes):.2f}")
        if ious:
            print(f"  3D IoU:    mean={sum(ious)/len(ious):.3f}, median={sorted(ious)[len(ious)//2]:.3f}")
        if vw_errs:
            within_15 = sum(1 for e in vw_errs if e <= 15.0)
            print(f"  VW <=15%:  {within_15}/{len(vw_errs)} ({100*within_15/len(vw_errs):.0f}%)")
        if lats:
            print(f"  Latency:   mean={sum(lats)/len(lats):.1f}s, max={max(lats):.1f}s")

    # Per-video table
    print(f"\n{'Video ID':<35} {'Status':<12} {'MAE':>6} {'IoU':>6} {'VW%':>7} {'Lat':>5}")
    print("-" * 75)
    for r in results:
        vid = r["video_id"]
        st = r.get("status", "?")
        mae = f"{r['mae_cm']:.2f}" if "mae_cm" in r else "-"
        iou = f"{r['iou_3d']:.3f}" if r.get("iou_3d") is not None else "-"
        vw = f"{r['vw_error_pct']:.1f}" if "vw_error_pct" in r else "-"
        lat = f"{r['latency_s']:.1f}" if "latency_s" in r else "-"
        print(f"{vid:<35} {st:<12} {mae:>6} {iou:>6} {vw:>7} {lat:>5}")


if __name__ == "__main__":
    run_baseline()
