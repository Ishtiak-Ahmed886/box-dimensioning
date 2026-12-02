"""Method B: Single-view Metrology and Plane-Guided Cuboid Fitting (F4, A5).
Uses a single frame + ground plane (from AR plane metadata or RANSAC estimated)
to perform single-view metrology, scaled with sparse AR feature points to fit an oriented 3D box.
Evaluated on the same metrics as Method A (accuracy, failure modes, runtime) for Criterion A5.
"""

from typing import Tuple, Dict, Optional, List, Any
import time
import cv2
import numpy as np

from box_dimensioning.dataset.box_geometry import Box, compute_volumetric_weight
from box_dimensioning.dataset.objectron_parser import FrameGeometry, ObjectronSequence
from box_dimensioning.segmentation.deep_detector import DeepBoxDetector
from box_dimensioning.segmentation.classical import ClassicalBoxSegmenter
from box_dimensioning.pipeline.quality_gate import QualityGate, QualityReport, QualityReason
from box_dimensioning.pipeline.method_a_multiview import MeasurementResult
from box_dimensioning.pipeline.scale_anchor import detect_reference_rectangle


class MethodBSingleView:
    """Single-view metrology dimensioning pipeline."""

    def __init__(self, quality_gate: Optional[QualityGate] = None, detector: Optional[Any] = None):
        self.quality_gate = quality_gate or QualityGate()
        self.detector = detector or DeepBoxDetector()
        self.segmenter = self.detector  # polymorphic alias

    def select_best_frame(
        self,
        sequence: ObjectronSequence,
        images: Optional[Dict[int, np.ndarray]] = None
    ) -> int:
        """Selects the single clearest, most centered frame in the sequence."""
        n_frames = len(sequence.frames)
        if n_frames == 0:
            return 0

        # Pick frame near center of trajectory with good tracking
        center_idx = n_frames // 2
        best_idx = center_idx
        best_score = -1.0

        stride = max(1, n_frames // 20)
        for i in range(0, n_frames, stride):
            frame = sequence.get_frame(i)
            img = images.get(i) if images else None
            blur_score = self.quality_gate.compute_blur_score(img) if img is not None else 100.0

            # Prefer frames with detected planes and good feature points
            plane_bonus = 50.0 if len(frame.planes) > 0 else 0.0
            pt_bonus = min(30.0, float(len(frame.point_cloud)))

            score = blur_score + plane_bonus + pt_bonus
            if score > best_score:
                best_score = score
                best_idx = i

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

        frame_idx = self.select_best_frame(sequence, images)
        frame = sequence.get_frame(frame_idx)
        img = images.get(frame_idx) if (images and frame_idx in images) else sequence.get_image(frame_idx)

        # Detect 2D corners and bounding box using deep detector
        corners = np.empty((0, 2))
        roi_bbox = None
        det_method = None
        if img is not None:
            res_c = self.detector.detect(img) if hasattr(self.detector, 'detect') else self.detector.detect_corners(img)
            corners = res_c.get("corners_8_2d") if res_c.get("corners_8_2d") is not None else res_c.get("corners_2d", np.empty((0, 2)))
            roi_bbox = res_c.get("bounding_box") or res_c.get("bounding_rect")
            det_method = res_c.get("method")
        if len(corners) < 4:
            corners = sequence.get_corners_2d(frame_idx, self.detector)

        # Quality gate validation (ROI blur + truncation)
        q_report = self.quality_gate.validate_frame(
            img, corners, frame.image_width, frame.image_height, roi_bbox=roi_bbox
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

        # Use bottom-region 2D points (contact with ground plane) instead of top corners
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

        # Build gravity-aligned orthonormal basis [e_x, normal, e_z]
        ref_vec = np.array([1.0, 0.0, 0.0]) if abs(normal[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
        e_x = np.cross(normal, ref_vec)
        e_x = e_x / (np.linalg.norm(e_x) + 1e-9)
        e_z = np.cross(e_x, normal)
        e_z = e_z / (np.linalg.norm(e_z) + 1e-9)

        if len(base_pts_3d) >= 2:
            center_base = np.median(base_pts_3d, axis=0)

            # In-plane SVD on base footprint (projected onto plane orthogonal to normal)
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

            # Estimate height (along normal) from sparse AR points above plane or vertical ray span
            dim_y = 0.0
            if len(sparse_pts) >= 4:
                # Filter sparse points near the base center horizontally
                horiz_dist = np.linalg.norm((sparse_pts - center_base) - np.outer((sparse_pts - center_base) @ normal, normal), axis=1)
                near_pts = sparse_pts[horiz_dist < max(0.30, max(dim_x, dim_z) * 1.2)]
                if len(near_pts) >= 2:
                    heights = near_pts @ normal + d
                    valid_h = heights[(heights > 0.01) & (heights < 0.60)]
                    if len(valid_h) >= 2:
                        dim_y = float(np.percentile(valid_h, 90))

            if dim_y <= 0.01 and roi_bbox is not None and roi_bbox[3] > 10:
                # Raycast top-center of bbox onto vertical plane facing camera at center_base
                from box_dimensioning.pipeline.multiview_bbox_solver import _ray_from_pixel
                bx, by, bw, bh = roi_bbox
                cam_o, ray_top = _ray_from_pixel(
                    bx + 0.5 * bw, by,
                    frame.projection_matrix, frame.view_matrix,
                    int(frame.image_width), int(frame.image_height),
                )
                view_horiz = center_base - cam_o
                view_horiz = view_horiz - np.dot(view_horiz, normal) * normal
                vh_norm = float(np.linalg.norm(view_horiz))
                if vh_norm > 1e-4:
                    plane_n_vert = view_horiz / vh_norm
                    denom_v = float(np.dot(ray_top, plane_n_vert))
                    if abs(denom_v) > 1e-4:
                        t_v = float(np.dot(center_base - cam_o, plane_n_vert)) / denom_v
                        if t_v > 0.05:
                            p_top = cam_o + t_v * ray_top
                            dim_y = float(max(0.01, np.dot(p_top - center_base, normal)))

            # If a reference card/A4 is detected and AR plane was absent, refine scale using pixels_per_cm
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
        else:
            # Fallback based on sparse point cloud bounds if available
            if len(sparse_pts) >= 6:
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
                fit_residual = 0.999  # Triggers Quality Gate rejection for insufficient geometry

        l, w, h = fitted_box.dimensions_cm
        dims_dict = {"length": round(l, 2), "width": round(w, 2), "height": round(h, 2)}
        final_quality = self.quality_gate.validate_measurement(
            q_report,
            fit_residual=fit_residual,
            detector_method=det_method,
            dimensions_cm=dims_dict,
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
