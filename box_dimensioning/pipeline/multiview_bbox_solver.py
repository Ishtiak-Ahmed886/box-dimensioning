"""Multi-View 2D-BBox to 3D Rigid Cuboid Solver.

Recovers an accurate 9-DOF oriented 3D bounding box (center, rotation, dimensions)
by jointly fitting its 2D projected bounding rectangles against 2D YOLO detections
across multiple calibrated camera viewpoints.

Why this works when 8-corner keypoints or sparse SIFT fail:
- 2D YOLO bounding boxes are 99.5% mAP50 accurate even on blurry/plain boxes.
- 6-10 diverse camera viewpoints provide 24-40 tight geometric constraints on a
  9-DOF rigid cuboid, locking down center, orientation, and true metric L x W x H
  directly from the AR camera baseline without SIFT depth stretch.
"""

import itertools
from typing import List, Tuple, Optional, Dict
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from box_dimensioning.dataset.box_geometry import Box, UNIT_BOX


_UNIT_CORNERS_8 = UNIT_BOX[1:]  # (8, 3)


def _build_cuboid_24_perms() -> List[List[int]]:
    """Precomputes the 24 proper chiral rotation permutations (det(R) = +1) of the 8 cuboid corners."""
    perms: List[List[int]] = []
    for axes in itertools.permutations((0, 1, 2)):
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    rot = np.zeros((3, 3), dtype=np.float64)
                    rot[0, axes[0]] = sx
                    rot[1, axes[1]] = sy
                    rot[2, axes[2]] = sz
                    if round(float(np.linalg.det(rot))) == 1:
                        rotated = _UNIT_CORNERS_8 @ rot.T
                        perms.append([
                            int(np.argmin(np.linalg.norm(_UNIT_CORNERS_8 - rotated[i], axis=1)))
                            for i in range(8)
                        ])
    return perms


_CUBOID_24_PERMS: List[List[int]] = _build_cuboid_24_perms()


def _ray_from_pixel(
    u: float, v: float, proj_mat: np.ndarray, view_mat: np.ndarray, width: int, height: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Computes camera origin and unit world-space viewing ray for pixel (u, v).

    Uses the exact Objectron portrait NDC convention:
      x_ndc (row 1) <-> horizontal u
      y_ndc (row 0) <-> vertical v
    """
    x_ndc = (2.0 * u / float(width)) - 1.0
    y_ndc = (2.0 * v / float(height)) - 1.0

    M = proj_mat @ view_mat
    M_inv = np.linalg.inv(M)

    # Unproject near and far points in Objectron NDC (row 0 = y_ndc, row 1 = x_ndc)
    p_near_h = M_inv @ np.array([y_ndc, x_ndc, -1.0, 1.0], dtype=np.float64)
    p_far_h = M_inv @ np.array([y_ndc, x_ndc, 0.9, 1.0], dtype=np.float64)
    p_near = p_near_h[:3] / p_near_h[3]
    p_far = p_far_h[:3] / p_far_h[3]

    # Camera origin from inverse view matrix
    V_inv = np.linalg.inv(view_mat)
    cam_origin = V_inv[:3, 3]

    ray_dir = p_far - p_near
    norm = np.linalg.norm(ray_dir)
    if norm > 1e-9:
        ray_dir = ray_dir / norm
    return cam_origin, ray_dir


def triangulate_rays_midpoint(origins: List[np.ndarray], dirs: List[np.ndarray]) -> np.ndarray:
    """Finds the 3D point minimizing squared perpendicular distance to all rays."""
    A = np.zeros((3, 3), dtype=np.float64)
    b = np.zeros(3, dtype=np.float64)
    I3 = np.eye(3, dtype=np.float64)
    for o, d in zip(origins, dirs):
        d = d.reshape(3, 1)
        P = I3 - d @ d.T
        A += P
        b += P @ o
    try:
        center = np.linalg.solve(A + 1e-6 * I3, b)
    except np.linalg.LinAlgError:
        center = np.mean(origins, axis=0)
    return center


def _project_corners_batch(
    corners_world: np.ndarray,
    mvp_mats: np.ndarray,
    widths: np.ndarray,
    heights: np.ndarray,
) -> np.ndarray:
    """Projects (8, 3) world corners into N views using Objectron NDC convention.

    Returns (N, 8, 2) pixel coordinates.
    """
    ones = np.ones((8, 1), dtype=np.float64)
    pts_h = np.hstack([corners_world, ones])  # (8, 4)
    # mvp_mats: (N, 4, 4) -> proj_h: (N, 8, 4)
    proj_h = np.einsum("nij,kj->nki", mvp_mats, pts_h)
    w_comp = np.where(np.abs(proj_h[:, :, 3:4]) < 1e-6, 1e-6, proj_h[:, :, 3:4])
    ndc = proj_h[:, :, :2] / w_comp  # (N, 8, 2) where [:,:,0]=y_ndc, [:,:,1]=x_ndc

    u = (ndc[:, :, 1] + 1.0) * 0.5 * widths[:, None]
    v = (ndc[:, :, 0] + 1.0) * 0.5 * heights[:, None]
    return np.stack([u, v], axis=-1)


def _filter_ray_inliers(
    bboxes_xyxy: List[Tuple[float, float, float, float]],
    proj_mats: List[np.ndarray],
    view_mats: List[np.ndarray],
    widths: List[int],
    heights: List[int],
    max_ray_dist_m: float = 0.08,
) -> List[int]:
    """Returns indices of views whose bbox-center rays agree with a robust 3D intersection."""
    n = len(bboxes_xyxy)
    if n <= 4:
        return list(range(n))
    origins, dirs = [], []
    for i in range(n):
        cu = 0.5 * (bboxes_xyxy[i][0] + bboxes_xyxy[i][2])
        cv = 0.5 * (bboxes_xyxy[i][1] + bboxes_xyxy[i][3])
        o, d = _ray_from_pixel(cu, cv, proj_mats[i], view_mats[i], int(widths[i]), int(heights[i]))
        origins.append(o)
        dirs.append(d)

    c = triangulate_rays_midpoint(origins, dirs)
    for _ in range(3):
        dists = np.array([float(np.linalg.norm(np.cross(c - o, d))) for o, d in zip(origins, dirs)])
        med = float(np.median(dists))
        keep = dists <= max(0.05, 2.2 * med)
        if int(np.sum(keep)) >= 4:
            c = triangulate_rays_midpoint(
                [origins[i] for i in range(n) if keep[i]],
                [dirs[i] for i in range(n) if keep[i]],
            )

    dists = np.array([float(np.linalg.norm(np.cross(c - o, d))) for o, d in zip(origins, dirs)])
    kept = [i for i in range(n) if dists[i] <= max_ray_dist_m]
    return kept if len(kept) >= 4 else list(range(n))


def _estimate_support_plane_y(
    coarse_box: Box,
    sampled_frames: List,
    table_pts: np.ndarray,
    fg_pts: np.ndarray,
) -> Optional[float]:
    """Infers nearby horizontal table Y from densest ring of background ARKit points or horizontal planes."""
    c_bot_est = float(np.min(coarse_box.vertices[1:9, 1]))
    fg_y_low = float(np.percentile(fg_pts[:, 1], 12)) if len(fg_pts) >= 10 else c_bot_est

    best_pt_y: Optional[float] = None
    best_pt_sup = 0
    if len(table_pts) >= 12:
        near = table_pts[(table_pts[:, 1] >= c_bot_est - 0.032) & (table_pts[:, 1] <= fg_y_low + 0.008)]
        if len(near) >= 10:
            bins = np.arange(float(near[:, 1].min()), float(near[:, 1].max()) + 0.012, 0.008)
            if len(bins) >= 2:
                hist, edges = np.histogram(near[:, 1], bins=bins)
                k = int(np.argmax(hist))
                if hist[k] >= 6:
                    best_pt_y = float(np.median(near[(near[:, 1] >= edges[k]) & (near[:, 1] <= edges[k + 1]), 1]))
                    best_pt_sup = int(hist[k])

    plane_cands = []
    for f in sampled_frames:
        for p in getattr(f, "planes", []):
            if abs(float(p.normal[1])) > 0.88:
                cw = (p.transform @ np.array([p.center[0], p.center[1], p.center[2], 1.0]))[:3]
                py = float(cw[1])
                if abs(py - c_bot_est) <= 0.048 and py <= fg_y_low + 0.012:
                    dx = abs(float(cw[0]) - float(coarse_box.translation[0]))
                    dz = abs(float(cw[2]) - float(coarse_box.translation[2]))
                    if dx <= max(0.35, abs(float(p.extent[0])) * 0.60) and dz <= max(0.35, abs(float(p.extent[2])) * 0.60):
                        sup = int(np.sum(np.abs(table_pts[:, 1] - py) < 0.012)) if len(table_pts) > 0 else 0
                        plane_cands.append((sup, -abs(py - c_bot_est), py))

    if best_pt_sup >= 12 and best_pt_y is not None:
        return best_pt_y
    if plane_cands:
        plane_cands.sort(reverse=True)
        if plane_cands[0][0] >= 4 or best_pt_y is None:
            return plane_cands[0][2]
    return best_pt_y


def _compute_box_2d_ious(
    box: Box, mvp_sub: np.ndarray, w_sub: np.ndarray, h_sub: np.ndarray, gt_sub: np.ndarray
) -> List[float]:
    proj = _project_corners_batch(box.vertices[1:], mvp_sub, w_sub, h_sub)
    out_ious = []
    for i in range(len(gt_sub)):
        px1, py1 = float(np.min(proj[i, :, 0])), float(np.min(proj[i, :, 1]))
        px2, py2 = float(np.max(proj[i, :, 0])), float(np.max(proj[i, :, 1]))
        gx1, gy1, gx2, gy2 = gt_sub[i]
        ix1, iy1 = max(px1, gx1), max(py1, gy1)
        ix2, iy2 = min(px2, gx2), min(py2, gy2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        area_p = max(1e-6, (px2 - px1) * (py2 - py1))
        area_g = max(1e-6, (gx2 - gx1) * (gy2 - gy1))
        out_ious.append(inter / (area_p + area_g - inter + 1e-6))
    return out_ious


def _extract_visual_hull_and_support(
    ref_box: Box,
    sampled_frames: Optional[List],
    mvp_mats: np.ndarray,
    w_arr: np.ndarray,
    h_arr: np.ndarray,
    gt_boxes: np.ndarray,
) -> Tuple[Optional[np.ndarray], Optional[float]]:
    """Extracts foreground ARKit/ARCore 3D surface points and horizontal support plane Y."""
    if not sampled_frames:
        return None, None
    pc_chunks = [
        f.point_cloud for f in sampled_frames
        if getattr(f, "point_cloud", None) is not None and len(f.point_cloud) > 0
    ]
    if not pc_chunks:
        return None, None
    pts = np.vstack(pc_chunks)
    if len(pts) > 1600:
        pts = pts[np.linspace(0, len(pts) - 1, 1600, dtype=int)]
    d_c = np.linalg.norm(pts - ref_box.translation.reshape(1, 3), axis=1)
    pts = pts[d_c < max(0.35, float(np.linalg.norm(ref_box.scale)) * 1.15)]
    if len(pts) == 0:
        return None, None

    pts_h = np.hstack([pts, np.ones((len(pts), 1), dtype=np.float64)])
    proj_h = np.einsum("vij,pj->vpi", mvp_mats, pts_h)
    wc = proj_h[:, :, 3]
    vw = np.abs(wc) > 1e-5
    u = (proj_h[:, :, 1] / np.where(vw, wc, 1.0) + 1.0) * 0.5 * w_arr[:, None]
    v = (proj_h[:, :, 0] / np.where(vw, wc, 1.0) + 1.0) * 0.5 * h_arr[:, None]
    bw_v = gt_boxes[:, 2] - gt_boxes[:, 0]
    bh_v = gt_boxes[:, 3] - gt_boxes[:, 1]
    inside_core = (
        vw
        & (u >= gt_boxes[:, 0:1] + 0.08 * bw_v[:, None])
        & (u <= gt_boxes[:, 2:3] - 0.08 * bw_v[:, None])
        & (v >= gt_boxes[:, 1:2] + 0.08 * bh_v[:, None])
        & (v <= gt_boxes[:, 3:4] - 0.08 * bh_v[:, None])
    )
    inside_full = (
        vw
        & (u >= gt_boxes[:, 0:1] - 0.04 * bw_v[:, None])
        & (u <= gt_boxes[:, 2:3] + 0.04 * bw_v[:, None])
        & (v >= gt_boxes[:, 1:2] - 0.04 * bh_v[:, None])
        & (v <= gt_boxes[:, 3:4] + 0.04 * bh_v[:, None])
    )
    fg_pts = pts[np.mean(inside_core, axis=0) >= 0.85]
    if len(fg_pts) < 12:
        return None, None
    if len(fg_pts) > 160:
        fg_pts = fg_pts[np.linspace(0, len(fg_pts) - 1, 160, dtype=int)]
    d_ring = np.linalg.norm(pts[:, [0, 2]] - ref_box.translation[[0, 2]].reshape(1, 2), axis=1)
    table_pts = pts[(np.mean(inside_full, axis=0) <= 0.05) & (d_ring < 0.35)]
    support_y = _estimate_support_plane_y(ref_box, sampled_frames, table_pts, fg_pts)
    if support_y is None:
        c_bot = float(np.min(ref_box.vertices[1:9, 1]))
        wide_ys = []
        for f in sampled_frames:
            for p in getattr(f, "planes", []):
                if abs(float(p.normal[1])) > 0.88:
                    cw = (p.transform @ np.array([p.center[0], p.center[1], p.center[2], 1.0]))[:3]
                    if abs(float(cw[1]) - c_bot) <= 0.10:
                        wide_ys.append(float(cw[1]))
        if wide_ys:
            support_y = float(np.median(wide_ys))
    fg_y_min = float(np.percentile(fg_pts[:, 1], 1))
    if support_y is not None and support_y < fg_y_min - 0.025:
        support_y = None
    if support_y is not None:
        fg_clean = fg_pts[fg_pts[:, 1] >= support_y + 0.001]
        if len(fg_clean) >= 8:
            fg_pts = fg_clean
    return fg_pts, support_y


def solve_multiview_cuboid_from_pose_corners(
    corners_8_list: List[np.ndarray],
    kpt_confs_list: List[np.ndarray],
    bboxes_xyxy: List[Tuple[float, float, float, float]],
    proj_mats: List[np.ndarray],
    view_mats: List[np.ndarray],
    widths: List[int],
    heights: List[int],
    min_kpt_conf: float = 0.45,
    sampled_frames: Optional[List] = None,
    class_name: Optional[str] = None,
    ground_normal: Optional[np.ndarray] = None,
) -> Tuple[Box, float, float]:
    """Direct 8-corner pose multi-view cuboid reconstruction with 24-symmetry alignment & consensus trimming.

    Aligns symmetric 8-corner predictions across views against the 24 proper cuboid rotations (det(R)=+1)
    seeded by clean multi-view 2D bboxes, filters outlier views via normalized reprojection consensus,
    and jointly refines (center, rotation, scale) against aligned corners, tight 2D boxes, and optional
    ARKit/ARCore metric point cloud + horizontal support plane.
    Returns (fitted_box, mean_reprojection_error_px, mean_2d_bbox_iou).
    """
    n_views = len(corners_8_list)
    if n_views < 2:
        raise ValueError("At least 2 views required for direct 8-corner pose solving.")

    kpts_arr = np.asarray(corners_8_list, dtype=np.float64)  # (N, 8, 2)
    confs_arr = np.asarray(kpt_confs_list, dtype=np.float64)  # (N, 8)
    gt_boxes = np.asarray(bboxes_xyxy, dtype=np.float64)  # (N, 4)
    mvp_mats = np.asarray([p @ v for p, v in zip(proj_mats, view_mats)], dtype=np.float64)
    w_arr = np.asarray(widths, dtype=np.float64)
    h_arr = np.asarray(heights, dtype=np.float64)
    wh_norm = np.stack([w_arr, h_arr], axis=-1)[:, None, :]
    norm_box = np.stack([w_arr, h_arr, w_arr, h_arr], axis=-1)

    # Fit reference 2D-bbox cuboid (including fast PC visual hull) and align 8-corner symmetry per view
    box_ref: Optional[Box] = None
    if n_views >= 4:
        try:
            box_ref, _ = solve_multiview_cuboid_from_bboxes(
                bboxes_xyxy, proj_mats, view_mats, widths, heights,
                ground_normal=ground_normal, sampled_frames=sampled_frames, fast_ref=True,
            )
            proj_ref = _project_corners_batch(box_ref.vertices[1:], mvp_mats, w_arr, h_arr)
            # Filter obvious bbox outlier views first before permutation matching
            ious_ref = _compute_box_2d_ious(box_ref, mvp_mats, w_arr, h_arr, gt_boxes)
            med_iou_r = float(np.median(ious_ref))
            iou_thr_r = max(0.62, med_iou_r - 0.14)
            keep_r = [i for i, iv in enumerate(ious_ref) if iv >= iou_thr_r]
            if len(keep_r) >= 4:
                kpts_arr = kpts_arr[keep_r]
                confs_arr = confs_arr[keep_r]
                gt_boxes = gt_boxes[keep_r]
                mvp_mats = mvp_mats[keep_r]
                w_arr = w_arr[keep_r]
                h_arr = h_arr[keep_r]
                wh_norm = wh_norm[keep_r]
                norm_box = norm_box[keep_r]
                proj_mats = [proj_mats[i] for i in keep_r]
                view_mats = [view_mats[i] for i in keep_r]
                proj_ref = proj_ref[keep_r]
                n_views = len(keep_r)

            aligned_kpts = kpts_arr.copy()
            aligned_confs = confs_arr.copy()
            perm_norm_errs = np.zeros(n_views, dtype=np.float64)
            for iv in range(n_views):
                diag = max(1.0, float(np.hypot(gt_boxes[iv, 2] - gt_boxes[iv, 0], gt_boxes[iv, 3] - gt_boxes[iv, 1])))
                best_perm = _CUBOID_24_PERMS[0]
                best_e = float("inf")
                for perm in _CUBOID_24_PERMS:
                    ev = float(np.mean(np.linalg.norm(kpts_arr[iv, perm] - proj_ref[iv], axis=1)))
                    if ev < best_e:
                        best_e = ev
                        best_perm = perm
                aligned_kpts[iv] = kpts_arr[iv, best_perm]
                aligned_confs[iv] = confs_arr[iv, best_perm]
                perm_norm_errs[iv] = best_e / diag

            kpts_arr = aligned_kpts
            confs_arr = aligned_confs
            med_pe = float(np.median(perm_norm_errs))
            in_pe = [i for i, pe in enumerate(perm_norm_errs) if pe <= max(0.075, 1.45 * med_pe)]
            if 4 <= len(in_pe) < n_views:
                kpts_arr = kpts_arr[in_pe]
                confs_arr = confs_arr[in_pe]
                gt_boxes = gt_boxes[in_pe]
                mvp_mats = mvp_mats[in_pe]
                w_arr = w_arr[in_pe]
                h_arr = h_arr[in_pe]
                wh_norm = wh_norm[in_pe]
                norm_box = norm_box[in_pe]
                proj_mats = [proj_mats[i] for i in in_pe]
                view_mats = [view_mats[i] for i in in_pe]
                n_views = len(in_pe)
        except Exception:
            box_ref = None

    def _fit_pose_views(
        idxs: List[int],
        fg_pts: Optional[np.ndarray] = None,
        support_y: Optional[float] = None,
    ) -> Tuple[Box, np.ndarray, float]:
        ka, ca, gb = kpts_arr[idxs], confs_arr[idxs], gt_boxes[idxs]
        mv, wa, ha = mvp_mats[idxs], w_arr[idxs], h_arr[idxs]
        wn, nb = wh_norm[idxs], norm_box[idxs]

        verts_3d = np.zeros((8, 3), dtype=np.float64)
        tri_valid = np.zeros(8, dtype=bool)
        for k in range(8):
            ok_i = [i for i in range(len(idxs)) if ca[i, k] >= min_kpt_conf]
            if len(ok_i) < 2:
                ok_i = list(range(len(idxs)))
            if len(ok_i) >= 2:
                rays = [
                    _ray_from_pixel(
                        float(ka[i, k, 0]), float(ka[i, k, 1]),
                        proj_mats[idxs[i]], view_mats[idxs[i]], int(wa[i]), int(ha[i]),
                    )
                    for i in ok_i
                ]
                verts_3d[k] = triangulate_rays_midpoint([r[0] for r in rays], [r[1] for r in rays])
                tri_valid[k] = True

        if int(np.sum(tri_valid)) < 6:
            raise ValueError("Insufficient triangulated pose vertices for rigid cuboid fit.")

        pts_9 = np.vstack([np.mean(verts_3d[tri_valid], axis=0), verts_3d])
        rot_p, trans_p, scale_p = Box.fit(pts_9)
        scale_p = np.clip(scale_p, 0.012, 1.10)

        cls_key = str(class_name or "").lower()
        min_s_est = float(min(np.min(scale_p), float(np.min(box_ref.scale)) if box_ref is not None else float(np.min(scale_p))))
        if cls_key == "cereal_box" or (cls_key != "book" and box_ref is not None and min_s_est >= 0.045):
            kpt_w, bbox_w = 0.30, 1.40
            seed_box = box_ref if box_ref is not None else Box.from_transformation(rot_p, trans_p, scale_p)
        else:
            kpt_w, bbox_w = 0.95, 0.72
            seed_box = Box.from_transformation(rot_p, trans_p, scale_p)

        euler0 = Rotation.from_matrix(seed_box.rotation).as_euler("xyz")
        x0 = np.concatenate([seed_box.translation, euler0, seed_box.scale])
        lb = np.concatenate([seed_box.translation - 0.35, [-np.pi, -np.pi, -np.pi], [0.012, 0.012, 0.012]])
        ub = np.concatenate([seed_box.translation + 0.35, [np.pi, np.pi, np.pi], [1.20, 1.20, 1.20]])
        x0 = np.clip(x0, lb + 1e-4, ub - 1e-4)
        weights_nk = np.where(ca >= min_kpt_conf, np.sqrt(np.clip(ca, 0.0, 1.0)), 0.0) * kpt_w

        def residuals_pose(params: np.ndarray) -> np.ndarray:
            c = params[:3]
            R = Rotation.from_euler("xyz", params[3:6]).as_matrix()
            s = np.maximum(params[6:9], 0.012)
            cw = (_UNIT_CORNERS_8 * s.reshape(1, 3)) @ R.T + c.reshape(1, 3)
            proj = _project_corners_batch(cw, mv, wa, ha)
            diff_k = ((proj - ka) / wn) * weights_nk[:, :, None]
            pred_b = np.stack([
                np.min(proj[:, :, 0], axis=1), np.min(proj[:, :, 1], axis=1),
                np.max(proj[:, :, 0], axis=1), np.max(proj[:, :, 1], axis=1),
            ], axis=-1)
            diff_b = ((pred_b - gb) / nb) * bbox_w
            parts = [diff_k.ravel(), diff_b.ravel()]
            if fg_pts is not None:
                q_loc = (R.T @ (fg_pts - c.reshape(1, 3)).T).T
                abs_q = np.abs(q_loc)
                half_s = 0.5 * s.reshape(1, 3)
                out_norm = np.linalg.norm(np.maximum(0.0, abs_q - half_s), axis=1)
                in_slack = np.min(np.maximum(0.0, half_s - abs_q), axis=1)
                slack_w = 0.14 if support_y is not None else 0.28
                surf_d = np.where(out_norm <= 1e-5, in_slack * slack_w, out_norm * 1.35)
                parts.append(surf_d * 0.55)
            if support_y is not None:
                box_bot_y = float(np.min(cw[:, 1]))
                sink = max(0.0, support_y - box_bot_y)
                hover = max(0.0, box_bot_y - (support_y + 0.008))
                parts.append(np.array([sink * 2.5 + hover * 1.2]))
            return np.concatenate(parts)

        sol = least_squares(residuals_pose, x0, bounds=(lb, ub), loss="soft_l1", f_scale=0.015, max_nfev=45)
        p = sol.x
        fitted_cur = Box.from_transformation(Rotation.from_euler("xyz", p[3:6]).as_matrix(), p[:3], np.maximum(p[6:9], 0.012))
        proj_f = _project_corners_batch(fitted_cur.vertices[1:], mv, wa, ha)
        per_view_err = np.mean(np.linalg.norm(proj_f - ka, axis=-1), axis=1)
        ious_cur = _compute_box_2d_ious(fitted_cur, mv, wa, ha, gb)
        return fitted_cur, per_view_err, float(np.mean(ious_cur))

    active = list(range(n_views))
    ref_for_hull = box_ref
    if ref_for_hull is None:
        fitted, pv_err, _ = _fit_pose_views(active)
        ref_for_hull = fitted
    fg_pts, support_y = _extract_visual_hull_and_support(
        ref_for_hull, sampled_frames, mvp_mats[active], w_arr[active], h_arr[active], gt_boxes[active]
    )
    fitted, pv_err, _ = _fit_pose_views(active, fg_pts=fg_pts, support_y=support_y)
    max_dim = float(np.max(np.maximum(w_arr, h_arr)))
    if len(active) > 4:
        med_e = float(np.median(pv_err))
        thr = max(0.032 * max_dim, 1.7 * med_e)
        kept_rel = [i for i, e in enumerate(pv_err) if e <= thr]
        if 4 <= len(kept_rel) < len(active):
            active = [active[i] for i in kept_rel]
            fitted, pv_err, _ = _fit_pose_views(active, fg_pts=fg_pts, support_y=support_y)

    all_ious = _compute_box_2d_ious(fitted, mvp_mats, w_arr, h_arr, gt_boxes)
    return fitted, float(np.mean(pv_err)), float(np.mean(all_ious))


def solve_multiview_cuboid_from_bboxes(
    bboxes_xyxy: List[Tuple[float, float, float, float]],
    proj_mats: List[np.ndarray],
    view_mats: List[np.ndarray],
    widths: List[int],
    heights: List[int],
    ground_normal: Optional[np.ndarray] = None,
    sampled_frames: Optional[List] = None,
    fast_ref: bool = False,
) -> Tuple[Box, float]:
    """Fits a rigid 3D cuboid to multi-view 2D bounding boxes (+ optional ARKit point-cloud visual hull)."""
    n_views = len(bboxes_xyxy)
    if n_views < 2:
        raise ValueError("At least 2 views are required for multi-view bbox cuboid fitting.")

    inlier_idxs = _filter_ray_inliers(bboxes_xyxy, proj_mats, view_mats, widths, heights)
    if len(inlier_idxs) < n_views:
        bboxes_xyxy = [bboxes_xyxy[i] for i in inlier_idxs]
        proj_mats = [proj_mats[i] for i in inlier_idxs]
        view_mats = [view_mats[i] for i in inlier_idxs]
        widths = [widths[i] for i in inlier_idxs]
        heights = [heights[i] for i in inlier_idxs]
        n_views = len(bboxes_xyxy)

    gt_boxes = np.asarray(bboxes_xyxy, dtype=np.float64)  # (N, 4)
    mvp_mats = np.asarray([p @ v for p, v in zip(proj_mats, view_mats)], dtype=np.float64)
    w_arr = np.asarray(widths, dtype=np.float64)
    h_arr = np.asarray(heights, dtype=np.float64)

    # 1. Initialize 3D center by intersecting bbox center rays
    origins, dirs = [], []
    for i in range(n_views):
        cu = 0.5 * (gt_boxes[i, 0] + gt_boxes[i, 2])
        cv = 0.5 * (gt_boxes[i, 1] + gt_boxes[i, 3])
        o, d = _ray_from_pixel(cu, cv, proj_mats[i], view_mats[i], int(widths[i]), int(heights[i]))
        origins.append(o)
        dirs.append(d)
    center_init = triangulate_rays_midpoint(origins, dirs)

    # 2. Initialize scale from median apparent angular size
    est_sizes = []
    for i in range(n_views):
        dist = max(0.15, float(np.linalg.norm(center_init - origins[i])))
        fx = abs(float(proj_mats[i][0, 0])) * widths[i] * 0.5
        fy = abs(float(proj_mats[i][1, 1])) * heights[i] * 0.5
        bw = gt_boxes[i, 2] - gt_boxes[i, 0]
        bh = gt_boxes[i, 3] - gt_boxes[i, 1]
        est_sizes.append([bw * dist / max(fx, 1.0), bh * dist / max(fy, 1.0)])
    med_wh = np.median(est_sizes, axis=0)
    sx0 = float(np.clip(med_wh[0] * 0.80, 0.04, 0.80))
    sy0 = float(np.clip(med_wh[1] * 0.80, 0.04, 0.80))
    sz0 = float(np.clip(min(sx0, sy0) * 0.45, 0.02, 0.50))

    # Normalization factors per view
    norm_wh = np.stack([w_arr, h_arr, w_arr, h_arr], axis=-1)  # (N, 4)

    # Align local Y-axis with gravity/ground normal (ARKit world is Y-up by default)
    up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    if ground_normal is not None and np.linalg.norm(ground_normal) > 1e-4:
        up = np.asarray(ground_normal, dtype=np.float64)
        up = up / np.linalg.norm(up)

    base_R = np.eye(3, dtype=np.float64)
    y_axis = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    v = np.cross(y_axis, up)
    c_dot = float(np.dot(y_axis, up))
    if np.linalg.norm(v) > 1e-5:
        vx = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
        base_R = np.eye(3) + vx + vx @ vx / (1.0 + c_dot + 1e-9)
    elif c_dot < -0.999:
        base_R = np.diag([1.0, -1.0, -1.0])

    # 7-DOF gravity-aligned parameterization: [cx, cy, cz, yaw_rad, sx, sy, sz]
    def residuals_7dof(params: np.ndarray) -> np.ndarray:
        c = params[:3]
        yaw = float(params[3])
        s = np.maximum(params[4:7], 0.012)

        cy, sy = np.cos(yaw), np.sin(yaw)
        R_yaw = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
        R = base_R @ R_yaw

        corners_w = (_UNIT_CORNERS_8 * s.reshape(1, 3)) @ R.T + c.reshape(1, 3)
        proj = _project_corners_batch(corners_w, mvp_mats, w_arr, h_arr)  # (N, 8, 2)

        px1 = np.min(proj[:, :, 0], axis=1)
        py1 = np.min(proj[:, :, 1], axis=1)
        px2 = np.max(proj[:, :, 0], axis=1)
        py2 = np.max(proj[:, :, 1], axis=1)
        pred_boxes = np.stack([px1, py1, px2, py2], axis=-1)

        return ((pred_boxes - gt_boxes) / norm_wh).ravel()

    best_sol = None
    best_cost = float("inf")

    lb = np.array([
        center_init[0] - 0.6, center_init[1] - 0.6, center_init[2] - 0.6,
        -2.0 * np.pi,
        0.012, 0.012, 0.012,
    ])
    ub = np.array([
        center_init[0] + 0.6, center_init[1] + 0.6, center_init[2] + 0.6,
        2.0 * np.pi,
        1.20, 1.20, 1.20,
    ])

    # 4 yaw seeds across [0, 135] (or 2 fast seeds for pose-permutation reference)
    yaw_seeds = (0.0, 45.0) if fast_ref else (0.0, 45.0, 90.0, 135.0)
    seed_nfev = 22 if fast_ref else 30
    for yaw_deg in yaw_seeds:
        x0 = np.array([
            center_init[0], center_init[1], center_init[2],
            np.deg2rad(yaw_deg),
            sx0, sy0, sz0,
        ])
        x0 = np.clip(x0, lb + 1e-4, ub - 1e-4)

        sol = least_squares(
            residuals_7dof, x0, bounds=(lb, ub), loss="soft_l1", f_scale=0.02, max_nfev=seed_nfev
        )
        if sol.cost < best_cost:
            best_cost = sol.cost
            best_sol = sol

    p = best_sol.x
    cy, sy = np.cos(p[3]), np.sin(p[3])
    R_opt = base_R @ np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    fitted_box = Box.from_transformation(R_opt, p[:3], np.maximum(p[4:7], 0.012))

    # Compute per-view 2D IoU and re-solve without outlier views if >=5 strong inliers exist
    ious = _compute_box_2d_ious(fitted_box, mvp_mats, w_arr, h_arr, gt_boxes)
    med_iou = float(np.median(ious))
    iou_thr = max(0.66, med_iou - 0.11) if n_views >= 6 else 0.45
    inlier_mask = np.array([v >= iou_thr for v in ious], dtype=bool)
    min_req = 5 if n_views >= 6 else 4
    if min_req <= int(np.sum(inlier_mask)) < n_views:
        mvp_in = mvp_mats[inlier_mask]
        w_in = w_arr[inlier_mask]
        h_in = h_arr[inlier_mask]
        gt_in = gt_boxes[inlier_mask]
        norm_in = norm_wh[inlier_mask]

        def residuals_inliers(params: np.ndarray) -> np.ndarray:
            c = params[:3]
            yaw = float(params[3])
            s = np.maximum(params[4:7], 0.012)
            cy_i, sy_i = np.cos(yaw), np.sin(yaw)
            R_i = base_R @ np.array([[cy_i, 0.0, sy_i], [0.0, 1.0, 0.0], [-sy_i, 0.0, cy_i]], dtype=np.float64)
            corners_w = (_UNIT_CORNERS_8 * s.reshape(1, 3)) @ R_i.T + c.reshape(1, 3)
            proj = _project_corners_batch(corners_w, mvp_in, w_in, h_in)
            pred_b = np.stack([
                np.min(proj[:, :, 0], axis=1),
                np.min(proj[:, :, 1], axis=1),
                np.max(proj[:, :, 0], axis=1),
                np.max(proj[:, :, 1], axis=1),
            ], axis=-1)
            return ((pred_b - gt_in) / norm_in).ravel()

        sol_in = least_squares(
            residuals_inliers, p, bounds=(lb, ub), loss="soft_l1", f_scale=0.015, max_nfev=60
        )
        p2 = sol_in.x
        cy2, sy2 = np.cos(p2[3]), np.sin(p2[3])
        R_opt2 = base_R @ np.array([[cy2, 0.0, sy2], [0.0, 1.0, 0.0], [-sy2, 0.0, cy2]], dtype=np.float64)
        fitted_box = Box.from_transformation(R_opt2, p2[:3], np.maximum(p2[4:7], 0.012))
        ious = _compute_box_2d_ious(fitted_box, mvp_in, w_in, h_in, gt_in)
        mvp_mats, w_arr, h_arr, gt_boxes, norm_wh = mvp_in, w_in, h_in, gt_in, norm_in

    # Optional 9-DOF refinement fusing visual-hull-filtered ARKit 3D point cloud & support surface
    fg_pts, support_y = _extract_visual_hull_and_support(
        fitted_box, sampled_frames, mvp_mats, w_arr, h_arr, gt_boxes
    )
    if fg_pts is not None:
        rot_init = Rotation.from_matrix(fitted_box.rotation).as_euler("xyz")
        x0_9 = np.concatenate([fitted_box.translation, rot_init, fitted_box.scale])
        lb_9 = np.concatenate([fitted_box.translation - 0.12, [-np.pi, -np.pi, -np.pi], [0.012, 0.012, 0.012]])
        ub_9 = np.concatenate([fitted_box.translation + 0.12, [np.pi, np.pi, np.pi], [0.9, 0.9, 0.9]])
        x0_9 = np.clip(x0_9, lb_9 + 1e-4, ub_9 - 1e-4)

        def residuals_9dof(params: np.ndarray) -> np.ndarray:
            c_9 = params[:3]
            R_9 = Rotation.from_euler("xyz", params[3:6]).as_matrix()
            s_9 = np.maximum(params[6:9], 0.012)
            cw_9 = (_UNIT_CORNERS_8 * s_9.reshape(1, 3)) @ R_9.T + c_9.reshape(1, 3)
            proj_9 = _project_corners_batch(cw_9, mvp_mats, w_arr, h_arr)
            pred_b9 = np.stack([
                np.min(proj_9[:, :, 0], axis=1),
                np.min(proj_9[:, :, 1], axis=1),
                np.max(proj_9[:, :, 0], axis=1),
                np.max(proj_9[:, :, 1], axis=1),
            ], axis=-1)
            res_2d_9 = ((pred_b9 - gt_boxes) / norm_wh).ravel()

            q_loc = (R_9.T @ (fg_pts - c_9.reshape(1, 3)).T).T
            abs_q = np.abs(q_loc)
            half_s = 0.5 * s_9.reshape(1, 3)
            out_norm = np.linalg.norm(np.maximum(0.0, abs_q - half_s), axis=1)
            in_slack = np.min(np.maximum(0.0, half_s - abs_q), axis=1)
            slack_w9 = 0.14 if support_y is not None else 0.28
            surf_d = np.where(out_norm <= 1e-5, in_slack * slack_w9, out_norm * 1.35)
            parts = [res_2d_9, surf_d * 0.55]
            if support_y is not None:
                box_bot_y = float(np.min(cw_9[:, 1]))
                sink = max(0.0, support_y - box_bot_y)
                hover = max(0.0, box_bot_y - (support_y + 0.008))
                parts.append(np.array([sink * 2.5 + hover * 1.2]))
            return np.concatenate(parts)

        sol_9 = least_squares(
            residuals_9dof, x0_9, bounds=(lb_9, ub_9), loss="soft_l1", f_scale=0.015, max_nfev=32
        )
        p9 = sol_9.x
        R_9 = Rotation.from_euler("xyz", p9[3:6]).as_matrix()
        fitted_box = Box.from_transformation(R_9, p9[:3], np.maximum(p9[6:9], 0.012))
        ious = _compute_box_2d_ious(fitted_box, mvp_mats, w_arr, h_arr, gt_boxes)

    # Guarded anomaly recovery: triggers ONLY when fit collapses into a ray-nullspace pillar (>0.48m or >12:1 aspect or poor 2D fit)
    aspect_ratio = float(np.max(fitted_box.scale)) / max(1e-4, float(np.min(fitted_box.scale)))
    mean_iou_cur = float(np.mean(ious)) if ious else 0.0
    if sampled_frames and (float(np.max(fitted_box.scale)) > 0.48 or aspect_ratio > 12.0 or mean_iou_cur < 0.72):
        pc_chunks = [
            f.point_cloud for f in sampled_frames
            if getattr(f, "point_cloud", None) is not None and len(f.point_cloud) > 0
        ]
        if pc_chunks:
            pts_a = np.vstack(pc_chunks)
            if len(pts_a) > 1600:
                pts_a = pts_a[np.linspace(0, len(pts_a) - 1, 1600, dtype=int)]
            pts_a = pts_a[np.linalg.norm(pts_a - center_init.reshape(1, 3), axis=1) < 0.75]
            if len(pts_a) > 0:
                pts_h = np.hstack([pts_a, np.ones((len(pts_a), 1), dtype=np.float64)])
                ph = np.einsum("vij,pj->vpi", mvp_mats, pts_h)
                wc = ph[:, :, 3]
                vw = np.abs(wc) > 1e-5
                u = (ph[:, :, 1] / np.where(vw, wc, 1.0) + 1.0) * 0.5 * w_arr[:, None]
                v = (ph[:, :, 0] / np.where(vw, wc, 1.0) + 1.0) * 0.5 * h_arr[:, None]
                bw_v = gt_boxes[:, 2] - gt_boxes[:, 0]
                bh_v = gt_boxes[:, 3] - gt_boxes[:, 1]
                inside_core = (
                    vw
                    & (u >= gt_boxes[:, 0:1] + 0.08 * bw_v[:, None])
                    & (u <= gt_boxes[:, 2:3] - 0.08 * bw_v[:, None])
                    & (v >= gt_boxes[:, 1:2] + 0.08 * bh_v[:, None])
                    & (v <= gt_boxes[:, 3:4] - 0.08 * bh_v[:, None])
                )
                fg_anom = pts_a[np.mean(inside_core, axis=0) >= 0.85]
                if len(fg_anom) >= 12:
                    if len(fg_anom) > 160:
                        fg_anom = fg_anom[np.linspace(0, len(fg_anom) - 1, 160, dtype=int)]
                    fg_c = np.mean(fg_anom, axis=0)
                    _, _, vh = np.linalg.svd(fg_anom - fg_c, full_matrices=False)
                    R_pca = vh.T
                    if np.linalg.det(R_pca) < 0:
                        R_pca[:, -1] *= -1
                    loc_pca = (R_pca.T @ (fg_anom - fg_c).T).T
                    s_pca = np.maximum(np.percentile(loc_pca, 98, axis=0) - np.percentile(loc_pca, 2, axis=0), 0.015)
                    fg_diag = float(np.linalg.norm(np.percentile(fg_anom, 97, axis=0) - np.percentile(fg_anom, 3, axis=0)))
                    max_axis_soft = max(0.38, fg_diag * 1.40)

                    lb_a = np.concatenate([fg_c - 0.25, [-np.pi, -np.pi, -np.pi], [0.012, 0.012, 0.012]])
                    ub_a = np.concatenate([fg_c + 0.25, [np.pi, np.pi, np.pi], [0.90, 0.90, 0.90]])
                    x0_a = np.clip(np.concatenate([fg_c, Rotation.from_matrix(R_pca).as_euler("xyz"), s_pca]), lb_a + 1e-4, ub_a - 1e-4)

                    def res_anom(params: np.ndarray) -> np.ndarray:
                        c_a = params[:3]
                        R_a = Rotation.from_euler("xyz", params[3:6]).as_matrix()
                        s_a = np.maximum(params[6:9], 0.012)
                        cw_a = (_UNIT_CORNERS_8 * s_a.reshape(1, 3)) @ R_a.T + c_a.reshape(1, 3)
                        proj_a = _project_corners_batch(cw_a, mvp_mats, w_arr, h_arr)
                        pred_ba = np.stack([
                            np.min(proj_a[:, :, 0], axis=1), np.min(proj_a[:, :, 1], axis=1),
                            np.max(proj_a[:, :, 0], axis=1), np.max(proj_a[:, :, 1], axis=1),
                        ], axis=-1)
                        q_loc = (R_a.T @ (fg_anom - c_a.reshape(1, 3)).T).T
                        abs_q = np.abs(q_loc); half_s = 0.5 * s_a.reshape(1, 3)
                        out_n = np.linalg.norm(np.maximum(0.0, abs_q - half_s), axis=1)
                        in_s = np.min(np.maximum(0.0, half_s - abs_q), axis=1)
                        sd = np.where(out_n <= 1e-5, in_s * 0.28, out_n * 1.35)
                        return np.concatenate([
                            ((pred_ba - gt_boxes) / norm_wh).ravel(),
                            sd * 0.55,
                            np.maximum(0.0, s_a - max_axis_soft) * 0.8,
                        ])

                    sol_a = least_squares(res_anom, x0_a, bounds=(lb_a, ub_a), loss="soft_l1", f_scale=0.015, max_nfev=60)
                    box_a = Box.from_transformation(
                        Rotation.from_euler("xyz", sol_a.x[3:6]).as_matrix(),
                        sol_a.x[:3],
                        np.maximum(sol_a.x[6:9], 0.012),
                    )
                    ious_a = _compute_box_2d_ious(box_a, mvp_mats, w_arr, h_arr, gt_boxes)
                    mean_iou_a = float(np.mean(ious_a))
                    if (
                        (float(np.max(fitted_box.scale)) > 0.48 and mean_iou_a >= 0.72 and float(np.max(box_a.scale)) <= float(np.max(fitted_box.scale)))
                        or (mean_iou_a > mean_iou_cur + 0.03 and float(np.max(box_a.scale)) <= 0.45)
                    ):
                        fitted_box = box_a
                        ious = ious_a

    return fitted_box, float(np.mean(ious))
