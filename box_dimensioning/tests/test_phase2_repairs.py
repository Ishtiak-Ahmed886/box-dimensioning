"""Regression tests for Phase 2 repairs: evaluation accounting, 24-symmetry pose, support grounding, and A6 truncation."""

import os
import numpy as np
from scipy.spatial.transform import Rotation

from box_dimensioning.dataset.box_geometry import Box, UNIT_BOX
from box_dimensioning.dataset.objectron_parser import FrameGeometry, GroundTruthBox, ObjectronSequence
from box_dimensioning.evaluation.benchmark import BenchmarkAggregator
from box_dimensioning.pipeline.dimensioner import BoxDimensioner
from box_dimensioning.pipeline.multiview_bbox_solver import (
    _CUBOID_24_PERMS,
    _project_corners_batch,
    solve_multiview_cuboid_from_pose_corners,
)
from box_dimensioning.pipeline.quality_gate import QualityGate


def _make_opengl_proj(fx: float, fy: float, w: int, h: int, near: float = 0.1, far: float = 10.0) -> np.ndarray:
    P = np.zeros((4, 4), dtype=np.float64)
    P[0, 0] = 2.0 * fy / h
    P[1, 1] = 2.0 * fx / w
    P[2, 2] = -(far + near) / (far - near)
    P[2, 3] = -2.0 * far * near / (far - near)
    P[3, 2] = -1.0
    return P


def _make_look_at_view(cam_pos: np.ndarray, target: np.ndarray) -> np.ndarray:
    forward = target - cam_pos
    forward = forward / np.linalg.norm(forward)
    up = np.array([0.0, 1.0, 0.0])
    right = np.cross(forward, up)
    right = right / np.linalg.norm(right)
    true_up = np.cross(right, forward)
    R = np.vstack([right, true_up, -forward])
    V = np.eye(4, dtype=np.float64)
    V[:3, :3] = R
    V[:3, 3] = -R @ cam_pos
    return V


def test_pose_solver_handles_24_cuboid_symmetry_flips():
    """Verifies 180/90-deg symmetric corner label swaps across views recover exact 3D box without rejection."""
    center = np.array([0.0, 0.05, -0.75])
    scale = np.array([0.22, 0.04, 0.15])  # Thin 4 cm book-like slab
    rot = Rotation.from_euler("y", 20.0, degrees=True).as_matrix()
    gt_box = Box.from_transformation(rot, center, scale)

    w, h = 720, 960
    P = _make_opengl_proj(800.0, 800.0, w, h)
    angles = np.linspace(-50.0, 50.0, 8)

    kpts_list, confs_list, bboxes, ps, vs, ws, hs = [], [], [], [], [], [], []
    # Swap symmetric front/back/side permutations on half the views
    perm_choices = [0, 3, 7, 11, 14, 18, 2, 0]
    for i, ang in enumerate(angles):
        rad = np.radians(ang)
        cam_pos = np.array([0.65 * np.sin(rad), 0.35, -0.75 + 0.65 * np.cos(rad)])
        V = _make_look_at_view(cam_pos, center)
        mvp = (P @ V)[None, :, :]
        proj = _project_corners_batch(gt_box.vertices[1:], mvp, np.array([w]), np.array([h]))[0]
        x1, y1 = float(np.min(proj[:, 0])), float(np.min(proj[:, 1]))
        x2, y2 = float(np.max(proj[:, 0])), float(np.max(proj[:, 1]))

        perm = _CUBOID_24_PERMS[perm_choices[i] % len(_CUBOID_24_PERMS)]
        kpts_list.append(proj[perm])
        confs_list.append(np.full(8, 0.90, dtype=np.float64))
        bboxes.append((x1, y1, x2, y2))
        ps.append(P)
        vs.append(V)
        ws.append(w)
        hs.append(h)

    fitted, err_px, mean_iou = solve_multiview_cuboid_from_pose_corners(
        kpts_list, confs_list, bboxes, ps, vs, ws, hs, class_name="book"
    )
    pred_dims = sorted(fitted.dimensions_cm, reverse=True)
    gt_dims = sorted(gt_box.dimensions_cm, reverse=True)
    mae = float(np.mean(np.abs(np.array(pred_dims) - np.array(gt_dims))))
    assert err_px < 10.0
    assert mean_iou >= 0.92
    assert mae <= 0.8, f"Expected MAE <= 0.8 cm with 24-perm symmetry swaps, got {mae:.2f} cm"


def test_benchmark_denominator_counts_rejected_valid_gt_sequences():
    """Verifies rejected valid-GT sequences remain in all_valid denominator rather than disappearing."""
    agg = BenchmarkAggregator()
    agg.add_result("METHOD_A_MULTIVIEW", {
        "sequence_id": "seq_ok",
        "category": "book",
        "status": "ACCEPTED",
        "reason_code": "ACCEPT",
        "solver_path": "direct_8_corner_pose_multiview",
        "mae_cm": 0.5,
        "within_15_pct": True,
        "iou_3d": 0.72,
        "latency_seconds": 1.2,
    })
    agg.add_result("METHOD_A_MULTIVIEW", {
        "sequence_id": "seq_rej",
        "category": "book",
        "status": "REJECTED",
        "reason_code": "INCONSISTENT_CORNERS",
        "solver_path": "direct_8_corner_pose_rejected",
        "mae_cm": None,
        "within_15_pct": False,
        "iou_3d": 0.0,
        "latency_seconds": 1.1,
    })
    summary = agg.summarize()["method_a"]
    assert summary["accepted_sequences"] == 1
    assert summary["rejected_sequences"] == 1
    assert summary["total_sequences"] == 2
    assert summary["volumetric_weight_within_15pct_pct"] == 100.0
    assert summary["all_valid_vw_within_15pct_pct"] == 50.0


def test_quality_gate_suppresses_loose_bbox_and_outlier_keypoint_fps():
    """Verifies padded YOLO bbox / outlier keypoint FP suppression without hurting true clipping."""
    qg = QualityGate()
    w, h = 1440, 1920
    # Valid interior 8-corner pose (>= 4.5% interior) with slightly padded YOLO roi_bbox near border (14 px)
    pts_interior = np.array([
        [300, 300], [1100, 300], [1100, 1600], [300, 1600],
        [340, 340], [1060, 340], [1060, 1560], [340, 1560],
    ], dtype=np.float64)
    padded_roi = (290, 14, 820, 1892)  # y=14 < 0.02*1440=28.8, > 0.004*1440=5.76
    assert qg.check_truncation(pts_interior, w, h, roi_bbox=padded_roi) is False

    # Single stray outlier keypoint jumping to x=0 outside tight interior bbox
    pts_stray = pts_interior.copy()
    pts_stray[0] = [0.0, 900.0]
    tight_roi = (280, 280, 840, 1340)
    assert qg.check_truncation(pts_stray, w, h, roi_bbox=tight_roi) is False

    # Genuine boundary truncation (< 28.8 px on real pose corners)
    pts_trunc = pts_interior.copy()
    pts_trunc[1] = [1430.0, 300.0]
    assert qg.check_truncation(pts_trunc, w, h, roi_bbox=(280, 280, 1152, 1340)) is True


def test_dimensioner_populates_evaluation_on_rejected_valid_gt_sequence():
    """Verifies BoxDimensioner populates evaluation dict with within_15_pct=False even on rejected valid-GT scans."""
    dim = BoxDimensioner()
    box_gt = Box.from_transformation(np.eye(3), np.array([0.0, 0.0, -0.8]), np.array([0.20, 0.15, 0.05]))
    gt = GroundTruthBox(
        object_id=1,
        category="book",
        rotation=np.eye(3),
        translation=np.array([0.0, 0.0, -0.8]),
        scale=np.array([0.20, 0.15, 0.05]),
        box_3d=box_gt,
    )
    f0 = FrameGeometry(
        frame_id=0, timestamp=0.0, transform=np.eye(4), projection_matrix=_make_opengl_proj(800, 800, 640, 480),
        view_matrix=np.eye(4), intrinsics=np.eye(3), image_width=640, image_height=480,
        planes=[], point_cloud=np.empty((0, 3)),
    )
    f1 = FrameGeometry(
        frame_id=1, timestamp=0.1, transform=np.eye(4), projection_matrix=_make_opengl_proj(800, 800, 640, 480),
        view_matrix=np.eye(4), intrinsics=np.eye(3), image_width=640, image_height=480,
        planes=[], point_cloud=np.empty((0, 3)),
    )
    blank = np.full((480, 640, 3), 128, dtype=np.uint8)
    seq = ObjectronSequence("book/synthetic_rej", [f0, f1], ground_truth=gt, sequence_dir="")
    res = dim.dimension_sequence(seq, method="METHOD_B_SINGLEVIEW", images={0: blank, 1: blank})
    assert res["status"] == "REJECTED"
    assert res["evaluation"]["measured_valid"] is False
    assert res["evaluation"]["volumetric_weight_within_15_pct"] is False


def test_support_plane_keeps_box_grounded_when_sparse_points_cluster_on_top():
    """Verifies in_slack does not float a supported box off table_y when AR points only cover its top face."""
    from box_dimensioning.dataset.objectron_parser import PlaneInfo
    from box_dimensioning.pipeline.multiview_bbox_solver import solve_multiview_cuboid_from_bboxes

    center = np.array([0.0, 0.05, -0.75])  # bottom y = 0.05 - 0.05 = 0.00, top y = 0.10
    scale = np.array([0.24, 0.10, 0.16])
    gt_box = Box.from_transformation(np.eye(3), center, scale)

    w, h = 720, 960
    P = _make_opengl_proj(800.0, 800.0, w, h)
    bboxes, ps, vs, ws, hs, frames = [], [], [], [], [], []
    plane = PlaneInfo(transform=np.eye(4), alignment=1, center=np.array([0.0, 0.0, -0.75]), extent=np.array([1.0, 0.0, 1.0]), normal=np.array([0.0, 1.0, 0.0]))
    # AR points strictly near top face (y in [0.08, 0.10]), simulating occluded bottom face!
    rng = np.random.default_rng(7)
    top_pts = np.column_stack([rng.uniform(-0.10, 0.10, 50), rng.uniform(0.08, 0.10, 50), rng.uniform(-0.81, -0.69, 50)])

    for idx, ang in enumerate(np.linspace(-50.0, 50.0, 8)):
        rad = np.radians(ang)
        cam_pos = np.array([0.65 * np.sin(rad), 0.35, -0.75 + 0.65 * np.cos(rad)])
        V = _make_look_at_view(cam_pos, center)
        proj = _project_corners_batch(gt_box.vertices[1:], (P @ V)[None, :, :], np.array([w]), np.array([h]))[0]
        bboxes.append((float(proj[:, 0].min()), float(proj[:, 1].min()), float(proj[:, 0].max()), float(proj[:, 1].max())))
        ps.append(P); vs.append(V); ws.append(w); hs.append(h)
        frames.append(FrameGeometry(frame_id=idx, timestamp=0.1 * idx, transform=np.linalg.inv(V), projection_matrix=P, view_matrix=V, intrinsics=np.eye(3), image_width=w, image_height=h, planes=[plane], point_cloud=top_pts))

    fitted, _ = solve_multiview_cuboid_from_bboxes(bboxes, ps, vs, ws, hs, ground_normal=np.array([0.0, 1.0, 0.0]), sampled_frames=frames)
    dims = sorted(fitted.dimensions_cm, reverse=True)
    assert abs(dims[2] - 10.0) <= 1.2, f"Expected grounded height ~10 cm, got {dims}"


def test_train_192_manifest_meets_150_supported_and_zero_leakage():
    """Verifies train_official_192.txt has >=150 supported positives and 0 overlap with dev/untouched splits."""
    def _load(p):
        with open(p, "r", encoding="utf-8") as f:
            return {l.strip().replace("\\", "/") for l in f if l.strip()}

    tr192 = _load(os.path.join("data", "splits", "train_official_192.txt"))
    sup_pos = [s for s in tr192 if s.startswith("book/") or s.startswith("cereal_box/")]
    assert len(tr192) == 192
    assert len(sup_pos) >= 150, f"Expected >=150 supported positives, found {len(sup_pos)}"

    for other in ("dev_tuned_20.txt", "dev_extra_20.txt", "test_untouched_50.txt", "test_untouched_neg_15.txt"):
        assert tr192.isdisjoint(_load(os.path.join("data", "splits", other))), f"Leakage vs {other}"


def test_primary_object_selector_skips_dummy_unit_origin_anchor():
    """Verifies parser skips upstream [1,1,1] origin dummy objects and selects genuine metric cuboid."""
    from types import SimpleNamespace
    from box_dimensioning.dataset.objectron_parser import _select_primary_object
    from box_dimensioning.segmentation.deep_detector import _yolo_preprocess

    dummy = SimpleNamespace(
        id=0, category="chair",
        rotation=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        translation=[0.0, 0.0, 0.0],
        scale=[1.0, 1.0, 1.0],
    )
    real = SimpleNamespace(
        id=1, category="chair",
        rotation=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        translation=[1.5, -0.9, -5.1],
        scale=[0.14, 0.17, 0.05],
    )
    chosen = _select_primary_object([dummy, real])
    assert chosen is real

    # Verify _yolo_preprocess places image centered at (pad_h, pad_w) matching postprocess offset
    img = np.full((320, 640, 3), 255, dtype=np.uint8)
    blob, scale, pad_h, pad_w = _yolo_preprocess(img, 640)
    assert scale == 1.0 and pad_h == 160 and pad_w == 0
    # Top padding region must be 114/255 (~0.447), NOT 1.0!
    assert abs(float(blob[0, 0, 10, 10]) - (114.0 / 255.0)) < 0.02
    assert float(blob[0, 0, 320, 320]) > 0.99
