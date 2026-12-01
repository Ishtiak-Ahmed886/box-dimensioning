"""Phase 1 Diagnostics: Oracle test, Detector bbox edge bias, provenance, orientation, and latency profiling."""
import os
import sys
import time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from box_dimensioning.dataset.objectron_parser import load_sequence
from box_dimensioning.pipeline.method_a_multiview import MethodAMultiView
from box_dimensioning.pipeline.multiview_bbox_solver import solve_multiview_cuboid_from_bboxes
from box_dimensioning.evaluation.metrics import (
    compute_dimension_errors,
    compute_volumetric_weight_metrics,
    compute_3d_iou_metric,
)


def main():
    ma = MethodAMultiView(num_views=8)
    # Warm up YOLO once
    _ = ma.detector.detect(np.zeros((480, 360, 3), dtype=np.uint8))

    # Find all local test sequences with video.MOV
    obj_root = os.path.join(ROOT, "data", "objectron")
    seqs = []
    for cat in ("book", "cereal_box"):
        cat_dir = os.path.join(obj_root, cat)
        if not os.path.isdir(cat_dir):
            continue
        for batch in sorted(os.listdir(cat_dir)):
            b_dir = os.path.join(cat_dir, batch)
            if not os.path.isdir(b_dir):
                continue
            for vid in sorted(os.listdir(b_dir)):
                s_dir = os.path.join(b_dir, vid)
                if os.path.isfile(os.path.join(s_dir, "video.MOV")) and os.path.isfile(os.path.join(s_dir, "geometry.pbdata")):
                    seqs.append(f"{cat}/{batch}/{vid}")

    print(f"Found {len(seqs)} local sequences with video.MOV\n")

    ora_maes, ora_vws, ora_ious = [], [], []
    real_maes, real_vws, real_ious, real_lats = [], [], [], []
    edge_biases = []  # [dx1/w, dy1/h, dx2/w, dy2/h]
    method_counts = {}
    shape_mismatches = 0

    for sid in seqs:
        seq = load_sequence(os.path.join(obj_root, sid), sid)
        gt = seq.ground_truth
        if gt is None or len(seq.frames) < 4:
            continue

        gt_l, gt_w, gt_h = gt.dimensions_cm
        gt_d = {"length": gt_l, "width": gt_w, "height": gt_h}
        gt_vw = gt.volumetric_weight_kg

        # 1. Real pipeline timing & accuracy
        t0 = time.perf_counter()
        res = ma.measure(seq)
        t_real = time.perf_counter() - t0
        mae_r = compute_dimension_errors(res.dimensions_cm, gt_d)["mae_cm"]
        vw_r = compute_volumetric_weight_metrics(res.volumetric_weight_kg, gt_vw)["error_pct"]
        iou_r = compute_3d_iou_metric(res.measured_box_3d, gt.box_3d)["iou_3d"] if res.measured_box_3d else 0.0
        if res.status == "ACCEPTED":
            real_maes.append(mae_r)
            real_vws.append(vw_r)
            real_ious.append(iou_r)
        real_lats.append(t_real)

        # 2. Oracle test + detector edge bias on 8 sampled frames
        idxs = np.linspace(0, len(seq.frames) - 1, 8, dtype=int).tolist()
        imgs = ma._load_frames_single_pass(seq, idxs)
        mv_b, mv_p, mv_v, mv_w, mv_h = [], [], [], [], []
        for idx in idxs:
            fg = seq.get_frame(idx)
            im = imgs.get(idx)
            if im is not None:
                ih, iw = im.shape[:2]
                if ih != fg.image_height or iw != fg.image_width:
                    shape_mismatches += 1
            pts = gt.box_3d.project_to_image(fg.projection_matrix, fg.view_matrix, fg.image_width, fg.image_height)[1:9]
            gx1, gy1 = float(np.min(pts[:, 0])), float(np.min(pts[:, 1]))
            gx2, gy2 = float(np.max(pts[:, 0])), float(np.max(pts[:, 1]))
            mv_b.append((gx1, gy1, gx2, gy2))
            mv_p.append(fg.projection_matrix)
            mv_v.append(fg.view_matrix)
            mv_w.append(fg.image_width)
            mv_h.append(fg.image_height)

            if im is not None:
                det = ma.detector.detect(im)
                dm = det.get("method", "unknown")
                method_counts[dm] = method_counts.get(dm, 0) + 1
                bx, by, bw, bh = det.get("bounding_box", (0, 0, 0, 0))
                gw, gh = max(1.0, gx2 - gx1), max(1.0, gy2 - gy1)
                if bw > 15 and bh > 15:
                    # Edge bias: positive = loose outside GT (left shifted left, right shifted right)
                    edge_biases.append([
                        (gx1 - bx) / gw,          # left expansion %
                        (gy1 - by) / gh,          # top expansion %
                        ((bx + bw) - gx2) / gw,   # right expansion %
                        ((by + bh) - gy2) / gh,   # bottom expansion %
                    ])

        gp_n = seq.get_frame(idxs[0]).planes[0].normal if seq.get_frame(idxs[0]).planes else None
        obox, _ = solve_multiview_cuboid_from_bboxes(mv_b, mv_p, mv_v, mv_w, mv_h, ground_normal=gp_n)
        ol, ow, oh = obox.dimensions_cm
        od = {"length": ol, "width": ow, "height": oh}
        mae_o = compute_dimension_errors(od, gt_d)["mae_cm"]
        vw_o = compute_volumetric_weight_metrics(ol * ow * oh / 5000.0, gt_vw)["error_pct"]
        iou_o = compute_3d_iou_metric(obox, gt.box_3d)["iou_3d"]
        ora_maes.append(mae_o)
        ora_vws.append(vw_o)
        ora_ious.append(iou_o)

        rl, rw, rh = res.dimensions_cm["length"], res.dimensions_cm["width"], res.dimensions_cm["height"]
        print(f"{sid:24s} | GT=({gt_l:4.1f},{gt_w:4.1f},{gt_h:4.1f})")
        print(f"  REAL [{res.status:8s}]: ({rl:4.1f},{rw:4.1f},{rh:4.1f}) MAE={mae_r:4.2f} VW%={vw_r:5.1f}% IoU={iou_r:.3f} t={t_real:.2f}s")
        print(f"  ORACLE:          ({ol:4.1f},{ow:4.1f},{oh:4.1f}) MAE={mae_o:4.2f} VW%={vw_o:5.1f}% IoU={iou_o:.3f}")

    print("\n" + "=" * 70)
    print("DIAGNOSTIC SUMMARY")
    print("=" * 70)
    print(f"ORACLE (GT bboxes -> Solver, n={len(ora_maes)}):")
    print(f"  MAE mean={np.mean(ora_maes):.2f}cm | IoU mean={np.mean(ora_ious):.3f} | VW<=15%: {sum(v<=15 for v in ora_vws)}/{len(ora_vws)} ({100*sum(v<=15 for v in ora_vws)/max(1,len(ora_vws)):.0f}%)")
    print(f"REAL (YOLO bboxes -> Solver, accepted={len(real_maes)}/{len(seqs)}):")
    print(f"  MAE mean={np.mean(real_maes):.2f}cm | IoU mean={np.mean(real_ious):.3f} | VW<=15%: {sum(v<=15 for v in real_vws)}/{len(real_vws)} ({100*sum(v<=15 for v in real_vws)/max(1,len(real_vws)):.0f}%)")
    print(f"  Latency mean={np.mean(real_lats):.2f}s, median={np.median(real_lats):.2f}s")
    if edge_biases:
        eb = np.mean(edge_biases, axis=0) * 100.0
        print(f"Detector edge expansion bias (% of GT box size): left={eb[0]:+.2f}%, top={eb[1]:+.2f}%, right={eb[2]:+.2f}%, bottom={eb[3]:+.2f}%")
    print(f"Detector methods used: {method_counts}")
    print(f"Image shape vs FrameGeometry mismatches: {shape_mismatches}")


if __name__ == "__main__":
    main()
