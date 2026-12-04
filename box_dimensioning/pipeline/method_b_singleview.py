"""Method B: Single-view Metrology and Plane-Guided Cuboid Fitting (F4, A5).
Uses a single frame + ground plane (from AR plane metadata or RANSAC estimated)
to perform single-view metrology, scaled with sparse AR feature points to fit an oriented 3D box.
Evaluated on the same metrics as Method A (accuracy, failure modes, runtime) for Criterion A5.
"""

from typing import Tuple, Dict, Optional, List, Any
import time
import cv2
import numpy as np
from scipy.optimize import least_squares

from box_dimensioning.dataset.box_geometry import Box, UNIT_BOX, compute_volumetric_weight
from box_dimensioning.dataset.objectron_parser import FrameGeometry, ObjectronSequence
from box_dimensioning.segmentation.deep_detector import DeepBoxDetector
from box_dimensioning.segmentation.classical import ClassicalBoxSegmenter
from box_dimensioning.pipeline.quality_gate import QualityGate, QualityReport, QualityReason
from box_dimensioning.pipeline.method_a_multiview import MeasurementResult, MethodAMultiView
from box_dimensioning.pipeline.scale_anchor import detect_reference_rectangle


def _fit_singleview_grounded_cuboid(
    frame: FrameGeometry,
    normal: np.ndarray,
    d: float,
    e_x: np.ndarray,
    e_z: np.ndarray,
    roi_bbox: Tuple[int, int, int, int],
    sparse_pts: np.ndarray,
    kpts_8: Optional[np.ndarray] = None,
    kpt_confs: Optional[np.ndarray] = None,
    kpts_valid: bool = False,
) -> Optional[Tuple[Box, float]]:
    """Fits a 6-DOF cuboid grounded flush on plane normal*X+d=0 using single-view rays + sparse points."""
    from box_dimensioning.pipeline.multiview_bbox_solver import (
        _CUBOID_24_PERMS,
        _project_corners_batch,
        _ray_from_pixel,
    )

    bx, by, bw, bh = [float(v) for v in roi_bbox]
    if bw < 16 or bh < 16:
        return None
    gt_box = np.array([[bx, by, bx + bw, by + bh]], dtype=np.float64)
    w_arr = np.array([float(frame.image_width)], dtype=np.float64)
    h_arr = np.array([float(frame.image_height)], dtype=np.float64)
    norm_box = np.array([[w_arr[0], h_arr[0], w_arr[0], h_arr[0]]], dtype=np.float64)
    mvp = (frame.projection_matrix @ frame.view_matrix)[None, :, :]
    unit_8 = UNIT_BOX[1:]

    # Intersect lower-center pixel ray with ground plane or foreground point-cloud support surface
    cam_o, ray_bc = _ray_from_pixel(
        bx + 0.5 * bw, by + 0.85 * bh,
        frame.projection_matrix, frame.view_matrix,
        int(frame.image_width), int(frame.image_height),
    )

    # First locate sparse AR points projecting inside the detected 2D bbox to prevent using a distant floor plane on elevated shelves
    fg_pts = np.empty((0, 3), dtype=np.float64)
    if sparse_pts is not None and len(sparse_pts) >= 4:
        pts_h = np.hstack([sparse_pts, np.ones((len(sparse_pts), 1), dtype=np.float64)])
        ph = mvp[0] @ pts_h.T
        wc = ph[3]
        valid = np.abs(wc) > 1e-5
        pu = (ph[1] / np.where(valid, wc, 1.0) + 1.0) * 0.5 * w_arr[0]
        pv = (ph[0] / np.where(valid, wc, 1.0) + 1.0) * 0.5 * h_arr[0]
        depths = np.linalg.norm(sparse_pts - cam_o.reshape(1, 3), axis=1)
        mask_2d = (
            valid
            & (pu >= bx + 0.06 * bw) & (pu <= bx + 0.94 * bw)
            & (pv >= by + 0.06 * bh) & (pv <= by + 0.94 * bh)
            & (depths >= 0.15) & (depths <= 4.0)
        )
        if int(np.sum(mask_2d)) >= 3:
            pts_cand = sparse_pts[mask_2d]
            med_d = float(np.median(np.linalg.norm(pts_cand - cam_o.reshape(1, 3), axis=1)))
            in_depth = np.abs(np.linalg.norm(pts_cand - cam_o.reshape(1, 3), axis=1) - med_d) <= 0.35
            fg_pts = pts_cand[in_depth] if int(np.sum(in_depth)) >= 3 else pts_cand

    # Use local foreground support plane if AR plane sits far below elevated shelf object
    eff_normal = normal
    eff_d = d
    if len(fg_pts) >= 3:
        fg_bot_proj = float(np.percentile(fg_pts @ eff_normal, 5))
        fg_bot_y_plane_d = -(fg_bot_proj - 0.005)
        plane_gap = abs((-eff_d) - fg_bot_proj)
        if plane_gap > 0.18:
            eff_d = fg_bot_y_plane_d

    denom = float(np.dot(ray_bc, eff_normal))
    if abs(denom) < 1e-4:
        return None
    t_hit = (-eff_d - float(np.dot(eff_normal, cam_o))) / denom
    if t_hit <= 0.08 or t_hit > 4.5:
        if len(fg_pts) >= 3:
            t_hit = float(np.median(np.linalg.norm(fg_pts - cam_o.reshape(1, 3), axis=1)))
        else:
            return None
    if len(fg_pts) >= 3:
        med_d = float(np.median(np.linalg.norm(fg_pts - cam_o.reshape(1, 3), axis=1)))
        if t_hit < 0.55 * med_d or t_hit > 1.55 * med_d:
            eff_d = -(float(np.percentile(fg_pts @ eff_normal, 5)) - 0.005)
            t_hit = med_d

    hit = cam_o + t_hit * ray_bc
    p_origin = -eff_d * eff_normal
    u0 = float(np.dot(hit - p_origin, e_x))
    w0 = float(np.dot(hit - p_origin, e_z))

    fx = max(100.0, abs(float(frame.projection_matrix[0, 0])) * w_arr[0] * 0.5)
    fy = max(100.0, abs(float(frame.projection_matrix[1, 1])) * h_arr[0] * 0.5)
    sx0 = float(np.clip(bw * t_hit / fx * 0.85, 0.03, 0.70))
    sy0 = float(np.clip(bh * t_hit / fy * 0.75, 0.015, 0.60))
    sz0 = float(np.clip(min(sx0, sy0) * 0.65, 0.02, 0.60))

    if len(fg_pts) >= 3:
        top_h = float(np.percentile(fg_pts @ eff_normal + eff_d, 90))
        if 0.015 <= top_h <= 0.60:
            sy0 = float(np.clip(top_h, 0.015, 0.60))

    base_R = np.column_stack([e_x, eff_normal, e_z])
    if np.linalg.det(base_R) < 0:
        base_R[:, 2] *= -1

    best_perm = None
    best_kpt_w = np.zeros(8, dtype=np.float64)
    if kpts_valid and kpts_8 is not None and len(kpts_8) == 8:
        seed_c = p_origin + u0 * e_x + w0 * e_z + (sy0 * 0.5) * eff_normal
        seed_proj = _project_corners_batch((unit_8 * np.array([[sx0, sy0, sz0]])) @ base_R.T + seed_c, mvp, w_arr, h_arr)[0]
        best_perm = min(_CUBOID_24_PERMS, key=lambda pr: float(np.mean(np.linalg.norm(kpts_8[pr] - seed_proj, axis=1))))
        kpt_arr = kpts_8[best_perm]
        if kpt_confs is not None and len(kpt_confs) == 8:
            c_ord = np.asarray(kpt_confs, dtype=np.float64)[best_perm]
            best_kpt_w = np.where(c_ord >= 0.40, np.sqrt(np.clip(c_ord, 0.0, 1.0)), 0.0) * 0.65
        else:
            best_kpt_w = np.full(8, 0.65)
        wh_norm = np.array([[w_arr[0], h_arr[0]]], dtype=np.float64)
    else:
        kpt_arr = None
        wh_norm = None

    def make_box(params: np.ndarray) -> Box:
        u, w_p, yaw, sx, sy, sz = params
        cy, sy_r = np.cos(yaw), np.sin(yaw)
        R_yaw = np.array([[cy, 0.0, sy_r], [0.0, 1.0, 0.0], [-sy_r, 0.0, cy]], dtype=np.float64)
        R = base_R @ R_yaw
        s = np.maximum([sx, sy, sz], [0.02, 0.015, 0.02])
        c = p_origin + u * e_x + w_p * e_z + (s[1] * 0.5) * eff_normal
        return Box.from_transformation(R, c, s)

    def residuals_6dof(params: np.ndarray) -> np.ndarray:
        box = make_box(params)
        proj = _project_corners_batch(box.vertices[1:], mvp, w_arr, h_arr)
        pb = np.array([[proj[0, :, 0].min(), proj[0, :, 1].min(), proj[0, :, 0].max(), proj[0, :, 1].max()]])
        parts = [((pb - gt_box) / norm_box).ravel() * 2.5]
        if kpt_arr is not None and wh_norm is not None:
            parts.append((((proj[0] - kpt_arr) / wh_norm) * best_kpt_w[:, None]).ravel())
        if len(fg_pts) > 0:
            q_loc = (box.rotation.T @ (fg_pts - box.translation.reshape(1, 3)).T).T
            abs_q = np.abs(q_loc)
            hs = 0.5 * box.scale.reshape(1, 3)
            out_n = np.linalg.norm(np.maximum(0.0, abs_q - hs), axis=1)
            in_s = np.min(np.maximum(0.0, hs - abs_q), axis=1)
            parts.append(np.where(out_n <= 1e-5, in_s * 0.20, out_n * 1.40) * 0.50)
        return np.concatenate(parts)

    lb = np.array([u0 - 0.35, w0 - 0.35, -np.pi, 0.02, 0.015, 0.02])
    ub = np.array([u0 + 0.35, w0 + 0.35, np.pi, 0.90, 0.90, 0.90])
    best_sol = None
    best_cost = float("inf")
    for yaw_deg in (0.0, 45.0):
        x0 = np.clip([u0, w0, np.deg2rad(yaw_deg), sx0, sy0, sz0], lb + 1e-4, ub - 1e-4)
        sol = least_squares(residuals_6dof, x0, bounds=(lb, ub), loss="soft_l1", f_scale=0.02, max_nfev=35)
        if sol.cost < best_cost:
            best_cost = sol.cost
            best_sol = sol

    fitted = make_box(best_sol.x)
    proj_final = _project_corners_batch(fitted.vertices[1:], mvp, w_arr, h_arr)[0]
    px1, py1, px2, py2 = proj_final[:, 0].min(), proj_final[:, 1].min(), proj_final[:, 0].max(), proj_final[:, 1].max()
    inter = max(0.0, min(px2, gt_box[0, 2]) - max(px1, gt_box[0, 0])) * max(0.0, min(py2, gt_box[0, 3]) - max(py1, gt_box[0, 1]))
    iou2d = inter / max(1e-6, (px2 - px1) * (py2 - py1) + bw * bh - inter)
    residual = max(0.0, (1.0 - iou2d) * 0.12)
    return fitted, residual


class MethodBSingleView:
    """Single-view metrology dimensioning pipeline."""

    def __init__(self, quality_gate: Optional[QualityGate] = None, detector: Optional[Any] = None):
        self.quality_gate = quality_gate or QualityGate()
        self.detector = detector or DeepBoxDetector()
        self.segmenter = self.detector  # polymorphic alias
        if getattr(self.detector, "use_deep", False) and hasattr(self.detector, "_load_custom_pose"):
            self.detector._load_custom_pose()

    def _select_best_frame_and_det(
        self,
        sequence: ObjectronSequence,
        images: Optional[Dict[int, np.ndarray]] = None,
    ) -> Tuple[int, Optional[np.ndarray], Optional[Dict]]:
        """Selects the sharpest non-truncated interior frame in a single pass."""
        n_frames = len(sequence.frames)
        if n_frames == 0:
            return 0, None, None

        if images:
            avail = sorted(images.keys())
            pick = np.linspace(0, len(avail) - 1, min(6, len(avail)), dtype=int)
            cands = sorted({avail[p] for p in pick})
            loaded = {k: images[k] for k in cands if images.get(k) is not None}
        else:
            cands = sorted(set(np.linspace(0, n_frames - 1, min(6, n_frames), dtype=int).tolist()))
            loaded = MethodAMultiView._load_frames_single_pass(sequence, cands)

        det_map: Dict[int, Dict] = {}
        det_idxs = [k for k in cands if k in loaded]
        if det_idxs:
            if hasattr(self.detector, "detect_batch"):
                det_list = self.detector.detect_batch([loaded[k] for k in det_idxs])
            elif hasattr(self.detector, "detect"):
                det_list = [self.detector.detect(loaded[k]) for k in det_idxs]
            else:
                det_list = [self.detector.detect_corners(loaded[k]) for k in det_idxs]
            for k, d in zip(det_idxs, det_list):
                det_map[k] = d

        best_idx = det_idxs[len(det_idxs) // 2] if det_idxs else n_frames // 2
        best_score = -1e9
        for i in cands:
            fg = sequence.get_frame(i)
            im = loaded.get(i)
            det_d = det_map.get(i)
            roi = (det_d.get("bounding_box") or det_d.get("bounding_rect")) if isinstance(det_d, dict) else None
            blur = self.quality_gate.compute_blur_score(im, roi_bbox=roi) if im is not None else 50.0
            plane_bonus = 60.0 if len(fg.planes) > 0 else 0.0
            pt_bonus = min(30.0, float(len(fg.point_cloud)))
            trunc_penalty = 0.0
            if isinstance(det_d, dict):
                c2d = det_d.get("corners_8_2d") if det_d.get("corners_8_2d") is not None else det_d.get("corners_2d")
                is_p = str(det_d.get("method", "")) == "custom_trained_yolo_corner_pose" and str(det_d.get("class_name", "")).lower() != "other_object"
                if self.quality_gate.check_truncation(
                    c2d, fg.image_width, fg.image_height,
                    roi_bbox=roi, keypoint_confs=det_d.get("keypoint_confs"),
                    is_pose_detection=is_p, det_confidence=float(det_d.get("confidence", 1.0)),
                ):
                    trunc_penalty = 5000.0
                if str(det_d.get("class_name", "")).lower() == "other_object":
                    trunc_penalty += 2000.0
            score = blur + plane_bonus + pt_bonus - trunc_penalty
            if score > best_score:
                best_score = score
                best_idx = i

        return best_idx, loaded.get(best_idx), det_map.get(best_idx)

    def select_best_frame(
        self,
        sequence: ObjectronSequence,
        images: Optional[Dict[int, np.ndarray]] = None
    ) -> int:
        """Selects the single clearest, most centered frame in the sequence."""
        best_idx, _, _ = self._select_best_frame_and_det(sequence, images)
        return best_idx

    def estimate_ground_plane(self, frame: FrameGeometry) -> Tuple[np.ndarray, float]:
        """Retrieves AR detected plane in world coordinates or estimates ground plane via RANSAC.
        Returns: (normal_3d, d) such that n.T * X + d = 0.
        """
        # Prefer horizontal ARKit plane (alignment == 1) using full 4x4 world transform
        if frame.planes:
            horiz = [p for p in frame.planes if p.alignment == 1]
            p = horiz[0] if horiz else frame.planes[0]
            normal = p.transform[:3, 1]
            n_norm = float(np.linalg.norm(normal))
            normal = normal / n_norm if n_norm > 1e-6 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
            # ARPlaneAnchor.center is in plane-local coords; transform to world coords
            center_local = np.array([p.center[0], p.center[1], p.center[2], 1.0], dtype=np.float64)
            center_world = (p.transform @ center_local)[:3]
            d = -float(np.dot(normal, center_world))
            return normal, d

        # Fallback: RANSAC plane estimation from sparse 3D point cloud
        pts = frame.point_cloud
        if len(pts) >= 6:
            rng = np.random.default_rng(42)
            best_inliers = 0
            best_plane = (np.array([0.0, 1.0, 0.0]), 0.0)
            for _ in range(60):
                sample_idx = rng.choice(len(pts), 3, replace=False)
                p1, p2, p3 = pts[sample_idx]
                n = np.cross(p2 - p1, p3 - p1)
                norm = float(np.linalg.norm(n))
                if norm < 1e-6:
                    continue
                n = n / norm
                if n[1] < 0:
                    n = -n  # orient toward ARKit Y-up
                d = -float(np.dot(n, p1))
                inliers = int(np.sum(np.abs(pts @ n + d) < 0.03))
                if inliers > best_inliers:
                    best_inliers = inliers
                    best_plane = (n, d)
            if best_inliers >= 4:
                return best_plane

        # Do NOT invent a 0.4 m camera-to-floor height when neither AR plane nor RANSAC plane exists
        return None, None

    def raycast_to_plane(
        self,
        pts_2d: np.ndarray,
        frame: FrameGeometry,
        plane_normal: np.ndarray,
        plane_d: float
    ) -> np.ndarray:
        """Projects 2D image coordinates onto 3D ground plane using validated OpenGL rays."""
        if len(pts_2d) == 0:
            return np.empty((0, 3), dtype=np.float64)

        from box_dimensioning.pipeline.multiview_bbox_solver import _ray_from_pixel

        pts_out = []
        for u, v in np.asarray(pts_2d, dtype=np.float64).reshape(-1, 2):
            cam_origin, ray_dir = _ray_from_pixel(
                float(u), float(v),
                frame.projection_matrix, frame.view_matrix,
                int(frame.image_width), int(frame.image_height),
            )
            denom = float(np.dot(ray_dir, plane_normal))
            if abs(denom) < 1e-6:
                continue
            t = (-plane_d - float(np.dot(plane_normal, cam_origin))) / denom
            if 0.05 < t < 5.0:
                pts_out.append(cam_origin + t * ray_dir)

        return np.asarray(pts_out, dtype=np.float64) if pts_out else np.empty((0, 3), dtype=np.float64)

    def measure(
        self,
        sequence: ObjectronSequence,
        images: Optional[Dict[int, np.ndarray]] = None
    ) -> MeasurementResult:
        """Executes Method B single-view dimensioning on an Objectron video sequence."""
        t_start = time.perf_counter()

        frame_idx, pre_img, res_c = self._select_best_frame_and_det(sequence, images)
        frame = sequence.get_frame(frame_idx)
        img = pre_img if pre_img is not None else (images.get(frame_idx) if (images and frame_idx in images) else sequence.get_image(frame_idx))

        # Detect 2D corners and bounding box using cached detection
        corners = np.empty((0, 2))
        roi_bbox = None
        det_method = None
        det_class_name = None
        kpt_confs = None
        kpts_valid = False
        det_conf = 1.0
        if res_c is None and img is not None:
            res_c = self.detector.detect(img) if hasattr(self.detector, 'detect') else self.detector.detect_corners(img)
        if isinstance(res_c, dict):
            corners = res_c.get("corners_8_2d") if res_c.get("corners_8_2d") is not None else res_c.get("corners_2d", np.empty((0, 2)))
            roi_bbox = res_c.get("bounding_box") or res_c.get("bounding_rect")
            det_method = res_c.get("method")
            det_class_name = res_c.get("class_name")
            kpt_confs = res_c.get("keypoint_confs")
            kpts_valid = bool(res_c.get("pose_keypoints_valid", False))
            det_conf = float(res_c.get("confidence", 1.0))
        if len(corners) < 4 and str(det_class_name or "").lower() != "other_object":
            corners = sequence.get_corners_2d(frame_idx, self.detector)

        # Unsupported-object safety gate matching Method A
        if str(det_class_name or "").lower() == "other_object":
            q_unsup = QualityReport(
                status="REJECTED",
                reason_code=QualityReason.UNSUPPORTED_OBJECT,
                blur_score=self.quality_gate.compute_blur_score(img, roi_bbox=roi_bbox) if img is not None else 100.0,
                is_blurry=False,
                is_truncated=False,
                details={"class_name": "other_object"},
            )
            return MeasurementResult(
                status="REJECTED",
                method="METHOD_B_SINGLEVIEW",
                dimensions_cm={"length": 0.0, "width": 0.0, "height": 0.0},
                volumetric_weight_kg=0.0,
                measured_box_3d=None,
                quality_report=q_unsup,
                latency_seconds=round(float(time.perf_counter() - t_start), 4),
                selected_frame_indices=[frame_idx],
                fit_residual=0.0,
                reprojected_frame_index=frame_idx,
                reprojected_wireframe_2d=None,
                solver_path="unsupported_object_rejected",
            )

        # Quality gate validation (ROI blur + truncation)
        is_pose_det = str(det_method or "") == "custom_trained_yolo_corner_pose"
        q_report = self.quality_gate.validate_frame(
            img,
            corners,
            frame.image_width,
            frame.image_height,
            roi_bbox=roi_bbox,
            keypoint_confs=kpt_confs,
            is_pose_detection=is_pose_det,
            det_confidence=det_conf,
        )

        # Check for scale anchor (reference card or A4 paper)
        ref_match = None
        if img is not None:
            ref_match = detect_reference_rectangle(img)

        # Honest scale check: If no reference card, no AR plane, and no sparse point cloud exist:
        if ref_match is None and len(frame.planes) == 0 and len(frame.point_cloud) < 4:
            q_scale = QualityReport(
                status="REJECTED",
                reason_code=QualityReason.SCALE_UNAVAILABLE,
                blur_score=q_report.blur_score,
                is_blurry=q_report.is_blurry,
                is_truncated=q_report.is_truncated,
                details={"message": "Scale unavailable for single-view metrology. Place an ISO ID-1 credit card or A4 reference sheet in view."}
            )
            lat_sec = float(time.perf_counter() - t_start)
            return MeasurementResult(
                status="REJECTED",
                method="METHOD_B_SINGLEVIEW",
                dimensions_cm={"length": 0.0, "width": 0.0, "height": 0.0},
                volumetric_weight_kg=0.0,
                measured_box_3d=None,
                quality_report=q_scale,
                latency_seconds=round(lat_sec, 4),
                selected_frame_indices=[frame_idx],
                fit_residual=0.999,
                reprojected_frame_index=frame_idx,
                reprojected_wireframe_2d=None
            )

        # Ground plane metrology using validated OpenGL rays (no invented 0.4m fallback)
        normal, d = self.estimate_ground_plane(frame)
        sparse_pts = frame.point_cloud if len(frame.point_cloud) > 0 else np.empty((0, 3))
        if normal is None or d is None:
            if ref_match is None and len(sparse_pts) < 6:
                q_scale = QualityReport(
                    status="REJECTED",
                    reason_code=QualityReason.SCALE_UNAVAILABLE,
                    blur_score=q_report.blur_score,
                    is_blurry=q_report.is_blurry,
                    is_truncated=q_report.is_truncated,
                    details={"message": "No AR plane, sparse point-cloud plane, or fiducial scale anchor available."},
                )
                return MeasurementResult(
                    status="REJECTED",
                    method="METHOD_B_SINGLEVIEW",
                    dimensions_cm={"length": 0.0, "width": 0.0, "height": 0.0},
                    volumetric_weight_kg=0.0,
                    measured_box_3d=None,
                    quality_report=q_scale,
                    latency_seconds=round(float(time.perf_counter() - t_start), 4),
                    selected_frame_indices=[frame_idx],
                    fit_residual=0.999,
                    reprojected_frame_index=frame_idx,
                    reprojected_wireframe_2d=None,
                    solver_path="none_scale_unavailable",
                )
            normal = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            d = 0.0
            solver_path = "singleview_scale_anchor" if ref_match is not None else "singleview_sparse_points"
        else:
            solver_path = "singleview_ar_plane" if frame.planes else "singleview_ransac_plane"

        # Build gravity-aligned orthonormal basis [e_x, normal, e_z]
        ref_vec = np.array([1.0, 0.0, 0.0]) if abs(normal[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
        e_x = np.cross(normal, ref_vec)
        e_x = e_x / (np.linalg.norm(e_x) + 1e-9)
        e_z = np.cross(e_x, normal)
        e_z = e_z / (np.linalg.norm(e_z) + 1e-9)

        fitted_box = None
        fit_residual = 0.999
        if roi_bbox is not None and (frame.planes or len(sparse_pts) >= 6):
            pose_kpts = res_c.get("pose_keypoints_xy") if isinstance(res_c, dict) else None
            sv_fit = _fit_singleview_grounded_cuboid(
                frame=frame,
                normal=normal,
                d=d,
                e_x=e_x,
                e_z=e_z,
                roi_bbox=roi_bbox,
                sparse_pts=sparse_pts,
                kpts_8=np.asarray(pose_kpts, dtype=np.float64) if pose_kpts is not None and len(pose_kpts) == 8 else None,
                kpt_confs=kpt_confs,
                kpts_valid=kpts_valid,
            )
            if sv_fit is not None:
                fitted_box, fit_residual = sv_fit

        if fitted_box is None:
            # Use bottom-region 2D points (contact with ground plane)
            pts_2d = np.asarray(corners, dtype=np.float64).reshape(-1, 2) if len(corners) > 0 else np.empty((0, 2))
            if roi_bbox is not None and roi_bbox[2] > 10 and roi_bbox[3] > 10:
                bx, by, bw, bh = roi_bbox
                y_cut = by + 0.65 * bh
                bottom_pts = pts_2d[pts_2d[:, 1] >= y_cut] if len(pts_2d) > 0 else np.empty((0, 2))
                if len(bottom_pts) < 2:
                    bottom_pts = np.array([
                        [bx, by + bh],
                        [bx + bw, by + bh],
                        [bx + 0.5 * bw, by + bh],
                    ], dtype=np.float64)
            else:
                bottom_pts = pts_2d

            base_pts_3d = self.raycast_to_plane(bottom_pts, frame, normal, d)
            if len(base_pts_3d) >= 2:
                center_base = np.median(base_pts_3d, axis=0)
                rel_base = base_pts_3d - center_base
                rel_base = rel_base - np.outer(rel_base @ normal, normal)
                coords_2d_plane = np.column_stack([rel_base @ e_x, rel_base @ e_z])
                if len(coords_2d_plane) >= 3:
                    _, _, vh = np.linalg.svd(coords_2d_plane, full_matrices=False)
                    ax1 = vh[0, 0] * e_x + vh[0, 1] * e_z
                    ax2 = np.cross(normal, ax1)
                    ax2 = ax2 / (np.linalg.norm(ax2) + 1e-9)
                else:
                    ax1, ax2 = e_x, e_z

                rot = np.column_stack([ax1, normal, ax2])
                if np.linalg.det(rot) < 0:
                    rot[:, 2] *= -1

                proj_x = rel_base @ rot[:, 0]
                proj_z = rel_base @ rot[:, 2]
                dim_x = float(np.max(proj_x) - np.min(proj_x))
                dim_z = float(np.max(proj_z) - np.min(proj_z))
                dim_y = 0.0
                if len(sparse_pts) >= 4:
                    horiz_dist = np.linalg.norm((sparse_pts - center_base) - np.outer((sparse_pts - center_base) @ normal, normal), axis=1)
                    near_pts = sparse_pts[horiz_dist < max(0.30, max(dim_x, dim_z) * 1.2)]
                    if len(near_pts) >= 2:
                        heights = near_pts @ normal + d
                        valid_h = heights[(heights > 0.01) & (heights < 0.60)]
                        if len(valid_h) >= 2:
                            dim_y = float(np.percentile(valid_h, 90))
                if ref_match is not None and len(frame.planes) == 0 and roi_bbox is not None:
                    px_per_m = ref_match.pixels_per_cm * 100.0
                    if px_per_m > 10.0:
                        dim_x = max(dim_x, roi_bbox[2] / px_per_m)
                        dim_y = max(dim_y, roi_bbox[3] / px_per_m)

                scale = np.maximum([dim_x, dim_y, dim_z], [0.02, 0.015, 0.02])
                center_3d = center_base + normal * (scale[1] / 2.0)
                fitted_box = Box.from_transformation(rot, center_3d, scale)
                half_x, half_z = scale[0] / 2.0, scale[2] / 2.0
                res_x = np.maximum(0.0, np.abs(proj_x) - half_x)
                res_z = np.maximum(0.0, np.abs(proj_z) - half_z)
                fit_residual = float(np.sqrt(np.mean(res_x**2 + res_z**2)))
            elif len(sparse_pts) >= 6:
                center_3d = np.median(sparse_pts, axis=0)
                diffs = np.percentile(sparse_pts, 90, axis=0) - np.percentile(sparse_pts, 10, axis=0)
                scale = np.maximum(diffs, [0.04, 0.02, 0.02])
                rot = np.column_stack([e_x, normal, e_z])
                fitted_box = Box.from_transformation(rot, center_3d, scale)
                dists = np.linalg.norm(sparse_pts - center_3d, axis=1)
                fit_residual = float(np.std(dists))
            else:
                cam_pos = np.linalg.inv(frame.view_matrix)[:3, 3]
                center_3d = cam_pos + frame.transform[:3, 2] * 0.5
                scale = np.array([0.01, 0.01, 0.01])
                rot = np.eye(3)
                fitted_box = Box.from_transformation(rot, center_3d, scale)
                fit_residual = 0.999

        l, w, h = fitted_box.dimensions_cm
        dims_dict = {"length": round(l, 2), "width": round(w, 2), "height": round(h, 2)}
        final_quality = self.quality_gate.validate_measurement(
            q_report,
            fit_residual=fit_residual,
            detector_method=det_method,
            dimensions_cm=dims_dict,
            class_name=det_class_name,
        )
        lat_sec = float(time.perf_counter() - t_start)

        reproj_wireframe = fitted_box.project_to_image(
            projection_matrix=frame.projection_matrix,
            view_matrix=frame.view_matrix,
            width=frame.image_width,
            height=frame.image_height
        )

        return MeasurementResult(
            status=final_quality.status,
            method="METHOD_B_SINGLEVIEW",
            dimensions_cm=dims_dict,
            volumetric_weight_kg=round(compute_volumetric_weight(l, w, h), 4),
            measured_box_3d=fitted_box,
            quality_report=final_quality,
            latency_seconds=round(lat_sec, 4),
            selected_frame_indices=[frame_idx],
            fit_residual=round(fit_residual, 4),
            reprojected_frame_index=frame_idx,
            reprojected_wireframe_2d=reproj_wireframe,
            solver_path=solver_path,
        )
