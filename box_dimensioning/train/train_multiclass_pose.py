"""Multi-class YOLOv8n-Pose training script for BoxMeasure AI Android.

Classes:
  0: book
  1: cereal_box
  2: other_object (negative/unsupported objects with zeroed keypoints)

Prevents video-level leakage by consuming `data/splits/train.txt` only.
"""

import os
from typing import Optional


MULTICLASS_NAMES = {
    0: "book",
    1: "cereal_box",
    2: "other_object",
}


def write_multiclass_data_yaml(dataset_dir: str) -> str:
    yaml_path = os.path.join(dataset_dir, "data.yaml")
    os.makedirs(dataset_dir, exist_ok=True)
    content = (
        f"path: {os.path.abspath(dataset_dir).replace(chr(92), '/')}\n"
        "train: images/train\n"
        "val: images/val\n"
        "kpt_shape: [8, 3]\n"
        "flip_idx: [0, 1, 2, 3, 4, 5, 6, 7]\n"
        "names:\n"
        "  0: book\n"
        "  1: cereal_box\n"
        "  2: other_object\n"
    )
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(content)
    return yaml_path


def train_multiclass_pose(
    data_yaml: str,
    model_name: str = "yolov8n-pose.pt",
    epochs: int = 75,
    imgsz: int = 640,
    batch: int = 16,
    project: str = "runs/pose",
    name: str = "box_corner_multiclass",
    pose_gain: float = 18.0,
) -> Optional[str]:
    from ultralytics import YOLO

    abs_project = os.path.abspath(project)
    model = YOLO(model_name)
    model.train(
        data=os.path.abspath(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        workers=(0 if os.name == "nt" else 2),
        fliplr=0.0,
        flipud=0.0,
        mosaic=0.0,
        mixup=0.0,
        erasing=0.0,
        scale=0.25,
        translate=0.05,
        pose=pose_gain,
        cos_lr=True,
        patience=25,
        project=abs_project,
        name=name,
        exist_ok=True,
        verbose=True,
    )
    save_dir = str(getattr(getattr(model, "trainer", None), "save_dir", "") or os.path.join(abs_project, name))
    best_pt = os.path.join(save_dir, "weights", "best.pt")
    return best_pt if os.path.isfile(best_pt) else None
