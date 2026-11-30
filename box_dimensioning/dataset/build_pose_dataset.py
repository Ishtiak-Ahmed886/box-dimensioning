"""Builds 8-Corner Keypoint (Pose) Dataset for Box Dimensioning from Objectron sequences.
Extracts >1000 annotated samples with 8 corner vertices (1-8) and tight bounding boxes.
"""

import os
import cv2
import glob
import random
import numpy as np
from typing import Dict, List, Tuple
from box_dimensioning.dataset.objectron_parser import load_sequence


def build_pose_dataset(
    objectron_root: str = "data/objectron",
    output_dir: str = "data/dataset_box_pose",
    target_count: int = 1200,
    val_split: float = 0.20,
    seed: int = 42,
    train_ids_file: str = "data/splits/train.txt",
) -> Dict[str, int]:
    """Builds 8-Corner Pose dataset split strictly by VIDEO using official train index."""
    random.seed(seed)
    np.random.seed(seed)

    train_img_dir = os.path.join(output_dir, "images", "train")
    val_img_dir = os.path.join(output_dir, "images", "val")
    train_lbl_dir = os.path.join(output_dir, "labels", "train")
    val_lbl_dir = os.path.join(output_dir, "labels", "val")

    for d in [train_img_dir, val_img_dir, train_lbl_dir, val_lbl_dir]:
        os.makedirs(d, exist_ok=True)

    # Load official train video IDs to prevent any test-set leakage
    allowed_ids = None
    if train_ids_file and os.path.isfile(train_ids_file):
        with open(train_ids_file, "r", encoding="utf-8") as f:
            allowed_ids = {line.strip().replace("\\", "/") for line in f if line.strip()}
        print(f"Using official train split ({len(allowed_ids)} video IDs) from {train_ids_file}")

    seq_dirs = []
    for root, dirs, files in os.walk(objectron_root):
        if "geometry.pbdata" in files:
            rel_id = os.path.relpath(root, objectron_root).replace("\\", "/")
            if allowed_ids is not None and rel_id not in allowed_ids:
                continue
            seq_dirs.append((rel_id, root))

    seq_dirs.sort(key=lambda x: x[0])
    random.shuffle(seq_dirs)
    print(f"Found {len(seq_dirs)} eligible training Objectron sequences.")

    if len(seq_dirs) == 0:
        return {"train": 0, "val": 0, "total": 0}

    # Split strictly by VIDEO before extracting frames or augmenting
    n_val_seqs = max(1, int(round(len(seq_dirs) * val_split))) if len(seq_dirs) >= 2 else 0
    val_seq_dirs = seq_dirs[:n_val_seqs]
    train_seq_dirs = seq_dirs[n_val_seqs:] if len(seq_dirs) >= 2 else seq_dirs

    def extract_and_save_split(seq_list, img_dir, lbl_dir, split_name, max_frames_per_seq=15):
        """Streams frames directly to disk per sequence to keep RAM usage < 100 MB."""
        saved_paths = []
        for seq_id, s_dir in seq_list:
            try:
                seq = load_sequence(s_dir, seq_id)
                n_frames = len(seq.frames)
                if n_frames == 0 or seq.ground_truth is None:
                    continue

                has_video = os.path.isfile(os.path.join(s_dir, "video.MOV"))
                frames_dir = os.path.join(s_dir, "frames")
                has_extracted = os.path.isdir(frames_dir) and len(os.listdir(frames_dir)) > 0
                if not (has_video or has_extracted):
                    continue

                step = max(1, n_frames // max_frames_per_seq)
                sample_indices = list(range(0, n_frames, step))[:max_frames_per_seq]
                cap = cv2.VideoCapture(os.path.join(s_dir, "video.MOV")) if has_video else None

                for f_idx in sample_indices:
                    if f_idx >= n_frames:
                        break
                    img = None
                    if has_extracted:
                        for name in [f"frame_{f_idx:03d}.jpg", f"frame_{f_idx:04d}.jpg", f"frame_{f_idx}.jpg", f"{f_idx}.jpg"]:
                            fp = os.path.join(frames_dir, name)
                            if os.path.isfile(fp):
                                img = cv2.imread(fp)
                                break
                    if img is None and cap is not None and cap.isOpened():
                        cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
                        ret, fr = cap.read()
                        if ret and fr is not None:
                            img = fr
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
                    verts_2d = pts_2d[1:9]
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
                            v = 2
                            if kx < 0.0 or kx > 1.0 or ky < 0.0 or ky > 1.0:
                                v = 1
                                kx = float(np.clip(kx, 0.0, 1.0))
                                ky = float(np.clip(ky, 0.0, 1.0))
                            kpts.append((kx, ky, v))
                        if 0.0 < xc < 1.0 and 0.0 < yc < 1.0 and 0.0 < wn <= 1.0 and 0.0 < hn <= 1.0:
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
                            kpts_str = " ".join(f"{kx:.6f} {ky:.6f} {v}" for kx, ky, v in kpts)
                            with open(lbl_path, "w") as lf:
                                lf.write(f"0 {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f} {kpts_str}\n")
                            saved_paths.append((img_path, lbl_path, src_name))
                if cap is not None:
                    cap.release()
            except Exception:
                continue
        print(f"Saved {len(saved_paths)} samples for {split_name} ({len(seq_list)} videos).")
        return saved_paths

    train_saved = extract_and_save_split(train_seq_dirs, train_img_dir, train_lbl_dir, "train", max_frames_per_seq=15)
    val_saved = extract_and_save_split(val_seq_dirs, val_img_dir, val_lbl_dir, "val", max_frames_per_seq=15)

    # Augment ONLY inside train_saved on disk if still below target_count (val stays untouched!)
    n_tr = len(train_saved)
    n_va = len(val_saved)
    if n_tr < target_count and n_tr > 0:
        needed = target_count - n_tr
        print(f"Augmenting {needed} train samples on disk (val stays untouched)...")
        idx = 0
        while n_tr < target_count:
            img_p, lbl_p, src_name = train_saved[idx % len(train_saved)]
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
            n_tr += 1
            idx += 1

    # Generate data.yaml
    yaml_path = os.path.join(output_dir, "data.yaml")
    abs_output = os.path.abspath(output_dir).replace("\\", "/")
    yaml_content = f"""# 8-Corner Box Keypoint Pose Dataset
path: {abs_output}
train: images/train
val: images/val

# Keypoint configuration: 8 corners of 3D cuboid
kpt_shape: [8, 3] # [number of keypoints, number of dims (x, y, visibility)]
flip_idx: [0, 1, 2, 3, 4, 5, 6, 7]

names:
  0: box
"""
    with open(yaml_path, "w") as f:
        f.write(yaml_content)

    print(f"Dataset YAML written to {yaml_path}")
    print(f"Total: {n_tr + n_va} samples ({n_tr} train, {n_va} val).")
    return {"train": n_tr, "val": n_va, "total": n_tr + n_va}


if __name__ == "__main__":
    build_pose_dataset()
