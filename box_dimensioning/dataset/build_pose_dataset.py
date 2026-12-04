"""Builds 8-Corner Keypoint (Pose) Dataset for Box Dimensioning from Objectron sequences.
Extracts >1000 annotated samples with 8 corner vertices (1-8) and tight bounding boxes.
"""

import itertools
import os
import shutil
import cv2
import glob
import random
import numpy as np
from typing import Dict, List, Optional, Tuple
from box_dimensioning.dataset.box_geometry import UNIT_BOX
from box_dimensioning.dataset.objectron_parser import load_sequence

_UNIT_CORNERS_8 = UNIT_BOX[1:]


def _build_cuboid_24_perms() -> List[List[int]]:
    """Precomputes the 24 proper chiral rotation permutations (det(R) = +1) of UNIT_BOX[1:]."""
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


_CUBOID_24_PERMS = _build_cuboid_24_perms()


def canonicalize_view_corners_2d(verts_2d: np.ndarray) -> np.ndarray:
    """Reorders 8 cuboid vertices via the proper chiral symmetry aligning +X right and +Y up in screen space."""
    pts = np.asarray(verts_2d, dtype=np.float64)
    if pts.shape != (8, 2):
        return pts

    def _score(perm: List[int]) -> float:
        p = pts[perm]
        vx = p[4:].mean(axis=0) - p[:4].mean(axis=0)
        vy = p[[2, 3, 6, 7]].mean(axis=0) - p[[0, 1, 4, 5]].mean(axis=0)
        nx = float(np.linalg.norm(vx))
        ny = float(np.linalg.norm(vy))
        sx = float(vx[0] / nx) if nx > 1e-6 else 0.0
        sy = float(-vy[1] / ny) if ny > 1e-6 else 0.0
        return sx + sy

    best_perm = max(_CUBOID_24_PERMS, key=_score)
    return pts[best_perm]


def build_pose_dataset(
    objectron_root: str = "data/objectron",
    output_dir: str = "data/dataset_box_pose",
    target_count: int = 1200,
    val_split: float = 0.20,
    seed: int = 42,
    train_ids_file: str = "data/splits/train.txt",
    multiclass: bool = False,
    negative_train_ids_file: Optional[str] = None,
    max_frames_per_seq: int = 15,
    clear_existing: bool = False,
    extra_roots: Optional[List[str]] = None,
    canonicalize_view_corners: bool = True,
) -> Dict[str, object]:
    """Builds 8-Corner Pose dataset split strictly by VIDEO using official train index."""
    random.seed(seed)
    np.random.seed(seed)

    if clear_existing and os.path.isdir(output_dir):
        for sub in ("images", "labels"):
            sub_p = os.path.join(output_dir, sub)
            if os.path.isdir(sub_p):
                shutil.rmtree(sub_p)

    train_img_dir = os.path.join(output_dir, "images", "train")
    val_img_dir = os.path.join(output_dir, "images", "val")
    train_lbl_dir = os.path.join(output_dir, "labels", "train")
    val_lbl_dir = os.path.join(output_dir, "labels", "val")

    for d in [train_img_dir, val_img_dir, train_lbl_dir, val_lbl_dir]:
        os.makedirs(d, exist_ok=True)

    # Load official train video IDs (positive + optional negative non-target Objectron IDs) to prevent test leakage
    allowed_ids = None
    if train_ids_file and os.path.isfile(train_ids_file):
        with open(train_ids_file, "r", encoding="utf-8") as f:
            allowed_ids = {line.strip().replace("\\", "/") for line in f if line.strip()}
        if negative_train_ids_file and os.path.isfile(negative_train_ids_file):
            with open(negative_train_ids_file, "r", encoding="utf-8") as nf:
                allowed_ids.update(line.strip().replace("\\", "/") for line in nf if line.strip())
        print(f"Using official train split ({len(allowed_ids)} video IDs) from {train_ids_file}")

    search_roots = [objectron_root] + [r for r in (extra_roots or []) if r and r != objectron_root]
    seq_dirs = []
    seen_rel_ids = set()
    for base_root in search_roots:
        if not os.path.isdir(base_root):
            continue
        for root, dirs, files in os.walk(base_root):
            if "geometry.pbdata" in files:
                has_vid = (
                    ("video.MOV" in files and os.path.getsize(os.path.join(root, "video.MOV")) > 0)
                    or os.path.isdir(os.path.join(root, "frames"))
                )
                rel_id = os.path.relpath(root, base_root).replace("\\", "/")
                if allowed_ids is not None and rel_id not in allowed_ids:
                    continue
                if rel_id in seen_rel_ids:
                    continue
                if not has_vid and any(os.path.isdir(os.path.join(alt, rel_id.replace("/", os.sep))) for alt in search_roots if alt != base_root):
                    continue
                seen_rel_ids.add(rel_id)
                seq_dirs.append((rel_id, root))

    seq_dirs.sort(key=lambda x: x[0])
    random.shuffle(seq_dirs)
    print(f"Found {len(seq_dirs)} eligible training Objectron sequences.")

    if len(seq_dirs) == 0:
        return {"train": 0, "val": 0, "total": 0}

    # Split strictly by VIDEO, stratified by class so every class is represented in train & val without test leakage
    by_class: Dict[int, List[Tuple[str, str]]] = {0: [], 1: [], 2: []}
    for rel_id, root in seq_dirs:
        if multiclass:
            if rel_id.startswith("book/"):
                by_class[0].append((rel_id, root))
            elif rel_id.startswith("cereal_box/"):
                by_class[1].append((rel_id, root))
            else:
                by_class[2].append((rel_id, root))
        else:
            by_class[0].append((rel_id, root))

    val_seq_dirs: List[Tuple[str, str]] = []
    train_seq_dirs: List[Tuple[str, str]] = []
    for cid_list in by_class.values():
        if not cid_list:
            continue
        random.shuffle(cid_list)
        if len(cid_list) >= 2:
            n_v = max(1, int(round(len(cid_list) * val_split)))
            n_v = min(n_v, len(cid_list) - 1)
            val_seq_dirs.extend(cid_list[:n_v])
            train_seq_dirs.extend(cid_list[n_v:])
        else:
            train_seq_dirs.extend(cid_list)

    excluded: Dict[str, List[str]] = {
        "missing_video": [],
        "no_or_invalid_gt": [],
        "no_valid_frames": [],
        "parse_error": [],
    }

    def extract_and_save_split(seq_list, img_dir, lbl_dir, split_name, max_frames_per_seq=15):
        """Streams frames directly to disk per sequence to keep RAM usage < 100 MB."""
        saved_paths = []
        used_videos: Dict[int, set] = {0: set(), 1: set(), 2: set()}
        for seq_id, s_dir in seq_list:
            try:
                seq = load_sequence(s_dir, seq_id)
                n_frames = len(seq.frames)
                if (
                    n_frames == 0
                    or seq.ground_truth is None
                    or any(not np.isfinite(s) or s <= 0.0 for s in seq.ground_truth.scale)
                ):
                    excluded["no_or_invalid_gt"].append(seq_id)
                    continue

                has_video = os.path.isfile(os.path.join(s_dir, "video.MOV")) and os.path.getsize(os.path.join(s_dir, "video.MOV")) > 0
                frames_dir = os.path.join(s_dir, "frames")
                has_extracted = os.path.isdir(frames_dir) and len(os.listdir(frames_dir)) > 0
                if not (has_video or has_extracted):
                    excluded["missing_video"].append(seq_id)
                    continue

                step = max(1, n_frames // max_frames_per_seq)
                sample_indices = list(range(0, n_frames, step))[:max_frames_per_seq]
                decoded_frames = {}
                if not has_extracted and has_video and sample_indices:
                    cap = cv2.VideoCapture(os.path.join(s_dir, "video.MOV"))
                    if cap.isOpened():
                        target_set = set(sample_indices)
                        max_t = sample_indices[-1]
                        cur_f = 0
                        while cur_f <= max_t:
                            if not cap.grab():
                                break
                            if cur_f in target_set:
                                ret, fr = cap.retrieve()
                                if ret and fr is not None:
                                    decoded_frames[cur_f] = fr
                            cur_f += 1
                        cap.release()

                seq_saved = 0
                for f_idx in sample_indices:
                    if f_idx >= n_frames:
                        break
                    img = decoded_frames.get(f_idx)
                    if img is None and has_extracted:
                        for name in [f"frame_{f_idx:03d}.jpg", f"frame_{f_idx:04d}.jpg", f"frame_{f_idx}.jpg", f"{f_idx}.jpg"]:
                            fp = os.path.join(frames_dir, name)
                            if os.path.isfile(fp):
                                img = cv2.imread(fp)
                                break
                    if img is None:
                        continue

                    h_img, w_img = img.shape[:2]
                    frame_geom = seq.get_frame(f_idx)
                    pts_2d = seq.ground_truth.box_3d.project_to_image(
                        projection_matrix=frame_geom.projection_matrix,
                        view_matrix=frame_geom.view_matrix,
                        width=w_img,
                        height=h_img
                    )
                    if not np.all(np.isfinite(pts_2d)):
                        continue
                    verts_2d = pts_2d[1:9]
                    if canonicalize_view_corners:
                        verts_2d = canonicalize_view_corners_2d(verts_2d)
                    x_min, x_max = float(np.min(verts_2d[:, 0])), float(np.max(verts_2d[:, 0]))
                    y_min, y_max = float(np.min(verts_2d[:, 1])), float(np.max(verts_2d[:, 1]))
                    x_min_c, y_min_c = max(0.0, x_min), max(0.0, y_min)
                    x_max_c, y_max_c = min(float(w_img), x_max), min(float(h_img), y_max)
                    bw, bh = x_max_c - x_min_c, y_max_c - y_min_c

                    if bw >= 20.0 and bh >= 20.0 and (bw * bh) / float(w_img * h_img) > 0.005:
                        xc = (x_min_c + x_max_c) / (2.0 * float(w_img))
                        yc = (y_min_c + y_max_c) / (2.0 * float(h_img))
                        wn = bw / float(w_img)
                        hn = bh / float(h_img)
                        kpts = []
                        for k_idx in range(8):
                            kx = verts_2d[k_idx, 0] / float(w_img)
                            ky = verts_2d[k_idx, 1] / float(h_img)
                            # Supervise ONLY true in-frame vertices (v=2); set out-of-frame corners v=0 so border clipping never corrupts keypoint geometry
                            if kx < 0.0 or kx > 1.0 or ky < 0.0 or ky > 1.0:
                                kpts.append((0.0, 0.0, 0))
                            else:
                                kpts.append((float(kx), float(ky), 2))
                        if 0.0 < xc < 1.0 and 0.0 < yc < 1.0 and 0.0 < wn <= 1.0 and 0.0 < hn <= 1.0:
                            cls_id = 0
                            if multiclass:
                                if seq_id.startswith("cereal_box/"):
                                    cls_id = 1
                                elif seq_id.startswith("book/"):
                                    cls_id = 0
                                else:
                                    cls_id = 2

                            n_vis_kpts = sum(1 for _, _, v in kpts if v > 0)
                            is_target_cls = (not multiclass) or cls_id in (0, 1)
                            # Skip degenerate labels where clamped off-screen box yielded 0 visible corners or saturated bbox
                            if is_target_cls and (n_vis_kpts == 0 or (wn >= 0.99 and hn >= 0.99 and n_vis_kpts < 4)):
                                continue

                            src_name = f"{seq_id.replace('/', '_')}_{f_idx}"
                            # Downscale proportionally to max_side=960 for fast YOLO I/O (normalized labels unchanged)
                            max_side = max(h_img, w_img)
                            if max_side > 960:
                                sc = 960.0 / float(max_side)
                                img_out = cv2.resize(img, (int(round(w_img * sc)), int(round(h_img * sc))))
                            else:
                                img_out = img
                            img_path = os.path.join(img_dir, f"{src_name}.jpg")
                            lbl_path = os.path.join(lbl_dir, f"{src_name}.txt")
                            cv2.imwrite(img_path, img_out, [cv2.IMWRITE_JPEG_QUALITY, 90])
                            if cls_id == 2:
                                # Real non-target Objectron categories (e.g. cup/, bottle/, shoe/) have genuine 2D bboxes
                                # without fabricating box corners -> set keypoints visibility=0
                                kpts_str = " ".join("0.000000 0.000000 0" for _ in range(8))
                            else:
                                kpts_str = " ".join(f"{kx:.6f} {ky:.6f} {v}" for kx, ky, v in kpts)
                            with open(lbl_path, "w") as lf:
                                lf.write(f"{cls_id} {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f} {kpts_str}\n")
                            saved_paths.append((img_path, lbl_path, src_name, cls_id))
                            used_videos.setdefault(cls_id, set()).add(seq_id)
                            seq_saved += 1
                if seq_saved == 0:
                    excluded["no_valid_frames"].append(seq_id)
                # Frame stream already released after single-pass read
            except Exception:
                excluded["parse_error"].append(seq_id)
                continue
        n_vids = sum(len(s) for s in used_videos.values())
        print(f"Saved {len(saved_paths)} samples for {split_name} ({n_vids}/{len(seq_list)} decoded videos).")
        return saved_paths, {k: sorted(v) for k, v in used_videos.items()}

    train_saved, train_vids_by_cls = extract_and_save_split(train_seq_dirs, train_img_dir, train_lbl_dir, "train", max_frames_per_seq=max_frames_per_seq)
    val_saved, val_vids_by_cls = extract_and_save_split(val_seq_dirs, val_img_dir, val_lbl_dir, "val", max_frames_per_seq=max_frames_per_seq)

    class_counts = {0: 0, 1: 0, 2: 0}
    for _, _, _, cid in train_saved + val_saved:
        class_counts[cid] = class_counts.get(cid, 0) + 1

    # Augment ONLY inside train_saved on disk if still below target_count (val stays untouched!)
    n_tr = len(train_saved)
    n_va = len(val_saved)
    if n_tr < target_count and n_tr > 0:
        needed = target_count - n_tr
        print(f"Augmenting {needed} train samples on disk (val stays untouched)...")
        idx = 0
        while n_tr < target_count:
            img_p, lbl_p, src_name, cid = train_saved[idx % len(train_saved)]
            img = cv2.imread(img_p)
            if img is None:
                idx += 1
                continue
            with open(lbl_p, "r") as lf:
                lbl_line = lf.read()
            mode = (idx // len(train_saved)) % 3
            if mode == 0:
                aug_img = cv2.convertScaleAbs(img, alpha=random.uniform(0.8, 1.2), beta=random.randint(-20, 20))
                tag = f"b{idx}"
            elif mode == 1:
                aug_img = cv2.GaussianBlur(img, (3, 3), 0)
                tag = f"g{idx}"
            else:
                inv_gamma = 1.0 / random.uniform(0.7, 1.3)
                table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
                aug_img = cv2.LUT(img, table)
                tag = f"lut{idx}"
            cv2.imwrite(os.path.join(train_img_dir, f"{src_name}_{tag}.jpg"), aug_img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            with open(os.path.join(train_lbl_dir, f"{src_name}_{tag}.txt"), "w") as lf:
                lf.write(lbl_line)
            class_counts[cid] = class_counts.get(cid, 0) + 1
            n_tr += 1
            idx += 1

    # Generate data.yaml
    yaml_path = os.path.join(output_dir, "data.yaml")
    abs_output = os.path.abspath(output_dir).replace("\\", "/")
    if multiclass:
        names_block = "names:\n  0: book\n  1: cereal_box\n  2: other_object\n"
    else:
        names_block = "names:\n  0: box\n"

    yaml_content = f"""# 8-Corner Box Keypoint Pose Dataset
path: {abs_output}
train: images/train
val: images/val

# Keypoint configuration: 8 corners of 3D cuboid
kpt_shape: [8, 3] # [number of keypoints, number of dims (x, y, visibility)]
flip_idx: [0, 1, 2, 3, 4, 5, 6, 7]

{names_block}"""
    with open(yaml_path, "w") as f:
        f.write(yaml_content)

    unique_tr = {v for vs in train_vids_by_cls.values() for v in vs}
    unique_va = {v for vs in val_vids_by_cls.values() for v in vs}
    assert unique_tr.isdisjoint(unique_va), "Train/val video overlap detected!"

    print(f"Dataset YAML written to {yaml_path}")
    print(f"Total: {n_tr + n_va} samples ({n_tr} train, {n_va} val) | Videos: {len(unique_tr)} train, {len(unique_va)} val. Class counts: {class_counts}")
    return {
        "train": n_tr,
        "val": n_va,
        "raw_train": len(train_saved),
        "augmented_train": max(0, n_tr - len(train_saved)),
        "total": n_tr + n_va,
        "class_counts": class_counts,
        "unique_train_videos": len(unique_tr),
        "unique_val_videos": len(unique_va),
        "unique_total_videos": len(unique_tr | unique_va),
        "train_per_class_videos": {k: len(v) for k, v in train_vids_by_cls.items()},
        "val_per_class_videos": {k: len(v) for k, v in val_vids_by_cls.items()},
        "excluded": excluded,
    }


if __name__ == "__main__":
    build_pose_dataset()
