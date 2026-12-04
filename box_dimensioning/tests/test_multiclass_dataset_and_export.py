"""Tests for multi-class YOLOv8n-Pose dataset YAML, negative Objectron contract, and billable weight."""

import os
import tempfile
import numpy as np

from box_dimensioning.dataset.box_geometry import compute_volumetric_weight, compute_billable_weight
from box_dimensioning.dataset.build_pose_dataset import build_pose_dataset
from box_dimensioning.dataset.downloader import INDEX_NAMES
from box_dimensioning.train.train_multiclass_pose import MULTICLASS_NAMES, write_multiclass_data_yaml


def test_multiclass_yaml_contract():
    assert MULTICLASS_NAMES == {0: "book", 1: "cereal_box", 2: "other_object"}
    with tempfile.TemporaryDirectory() as tmpdir:
        yaml_path = write_multiclass_data_yaml(tmpdir)
        assert os.path.isfile(yaml_path)
        content = open(yaml_path, "r", encoding="utf-8").read()
        assert "kpt_shape: [8, 3]" in content
        assert "0: book" in content
        assert "1: cereal_box" in content
        assert "2: other_object" in content


def test_negative_objectron_indices_configured():
    for key in ("cup_train", "bottle_train", "shoe_train", "cup_test", "bottle_test", "shoe_test"):
        assert key in INDEX_NAMES


def test_billable_weight_greater_of_actual_and_volumetric():
    vw = compute_volumetric_weight(30.0, 20.0, 10.0)  # 1.2 kg
    assert np.isclose(vw, 1.2)
    assert compute_billable_weight(vw, None) is None
    assert compute_billable_weight(vw, 0.0) is None
    assert np.isclose(compute_billable_weight(vw, 0.8), 1.2)
    assert np.isclose(compute_billable_weight(vw, 2.5), 2.5)


def test_trained_checkpoint_is_multiclass_and_legacy_staging_rejected():
    weights = os.path.join("models", "custom_box_corner_pose.pt")
    legacy_weights = os.path.join("models", "custom_box_yolo.pt")
    assert os.path.isfile(weights) and os.path.isfile(legacy_weights)
    from ultralytics import YOLO
    import pytest
    from box_dimensioning.train.export_mobile_model import export_pose_model

    model = YOLO(weights)
    assert model.names == {0: "book", 1: "cereal_box", 2: "other_object"}
    with pytest.raises(ValueError, match="non-multiclass"):
        export_pose_model(weights_path=legacy_weights, export_format="tflite", stage_android_asset=True)


def test_150_train_and_50_untouched_test_manifests_leakage_free():
    def _load(p):
        with open(p, "r", encoding="utf-8") as f:
            return [line.strip().replace("\\", "/") for line in f if line.strip()]

    tr160 = _load(os.path.join("data", "splits", "train_official_160.txt"))
    te50 = _load(os.path.join("data", "splits", "test_untouched_50.txt"))
    dev20 = _load(os.path.join("data", "splits", "dev_tuned_20.txt"))
    te_neg15 = _load(os.path.join("data", "splits", "test_untouched_neg_15.txt"))
    assert len(tr160) >= 150
    assert len(te50) == 50
    assert len(dev20) == 20
    assert len(te_neg15) == 15
    assert set(tr160).isdisjoint(te50)
    assert set(tr160).isdisjoint(dev20)
    assert set(tr160).isdisjoint(te_neg15)
    assert set(te50).isdisjoint(dev20)


def test_official_splits_zero_train_test_leakage():
    def _load(p):
        with open(p, "r", encoding="utf-8") as f:
            return {line.strip().replace("\\", "/") for line in f if line.strip()}

    tr = _load(os.path.join("data", "splits", "train.txt"))
    te = _load(os.path.join("data", "splits", "test.txt"))
    ntr = _load(os.path.join("data", "splits", "negatives_train.txt"))
    nte = _load(os.path.join("data", "splits", "negatives_test.txt"))
    assert len(tr) > 0 and len(te) > 0
    assert len(ntr) > 0 and len(nte) > 0
    assert tr.isdisjoint(te)
    assert ntr.isdisjoint(nte)
    assert tr.isdisjoint(nte)
    assert ntr.isdisjoint(te)


def test_build_multiclass_dataset_validates_all_3_classes_and_zero_leakage():
    with open(os.path.join("data", "splits", "test.txt"), "r", encoding="utf-8") as f:
        forbidden_Prefixes = {line.strip().replace("\\", "_").replace("/", "_") + "_" for line in f if line.strip()}
    with open(os.path.join("data", "splits", "negatives_test.txt"), "r", encoding="utf-8") as f:
        forbidden_Prefixes.update(line.strip().replace("\\", "_").replace("/", "_") + "_" for line in f if line.strip())

    with tempfile.TemporaryDirectory() as tmpdir:
        stats = build_pose_dataset(
            objectron_root=os.path.join("data", "objectron"),
            output_dir=tmpdir,
            target_count=120,
            val_split=0.25,
            seed=42,
            train_ids_file=os.path.join("data", "splits", "train.txt"),
            negative_train_ids_file=os.path.join("data", "splits", "negatives_train.txt"),
            multiclass=True,
            max_frames_per_seq=4,
        )
        counts = stats.get("class_counts", {})
        assert counts.get(0, 0) > 0, "Expected real BOOK samples"
        assert counts.get(1, 0) > 0, "Expected real CEREAL_BOX samples"
        assert counts.get(2, 0) > 0, "Expected real OTHER_OBJECT (cup/bottle) samples"

        train_lbls = sorted(os.listdir(os.path.join(tmpdir, "labels", "train")))
        val_lbls = sorted(os.listdir(os.path.join(tmpdir, "labels", "val")))
        assert len(train_lbls) > 0 and len(val_lbls) > 0

        def _seq_prefix(fname: str) -> str:
            # Example: cup_batch-25_25_0 -> cup_batch-25_25_
            parts = fname.split("_")
            # Strip trailing _frameIdx or aug tag + extension
            if any(fname.endswith(s) for s in (".txt", ".jpg")):
                parts[-1] = ""
            for i in range(len(parts)):
                if parts[i].startswith("batch-"):
                    return "_".join(parts[:i + 2]) + "_"
            return fname

        train_seqs = {_seq_prefix(fn) for fn in train_lbls}
        val_seqs = {_seq_prefix(fn) for fn in val_lbls}
        assert train_seqs.isdisjoint(val_seqs), "Video leakage between train and val!"
        assert train_seqs.isdisjoint(forbidden_Prefixes), "Test sequence leaked into train!"
        assert val_seqs.isdisjoint(forbidden_Prefixes), "Test sequence leaked into val!"

        saw_neg = False
        for split in ("train", "val"):
            lbl_dir = os.path.join(tmpdir, "labels", split)
            for fn in os.listdir(lbl_dir):
                with open(os.path.join(lbl_dir, fn), "r", encoding="utf-8") as lf:
                    for line in lf:
                        tokens = line.strip().split()
                        assert len(tokens) == 29
                        cid = int(tokens[0])
                        assert cid in (0, 1, 2)
                        xc, yc, bw, bh = map(float, tokens[1:5])
                        assert 0.0 < xc < 1.0 and 0.0 < yc < 1.0
                        assert 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0
                        kpt_tokens = tokens[5:]
                        if cid == 2:
                            saw_neg = True
                            for k in range(8):
                                assert float(kpt_tokens[k * 3]) == 0.0
                                assert float(kpt_tokens[k * 3 + 1]) == 0.0
                                assert int(kpt_tokens[k * 3 + 2]) == 0
                        else:
                            for k in range(8):
                                assert int(kpt_tokens[k * 3 + 2]) in (0, 2)
        assert saw_neg
        assert stats["unique_train_videos"] >= 1 and stats["unique_val_videos"] >= 1
        assert stats["unique_total_videos"] == stats["unique_train_videos"] + stats["unique_val_videos"]


def test_direct_8_corner_pose_solver_and_unsupported_rejection():
    from box_dimensioning.dataset.box_geometry import Box
    from box_dimensioning.dataset.objectron_parser import ObjectronSequence, load_sequence
    from box_dimensioning.pipeline.method_a_multiview import MethodAMultiView
    from box_dimensioning.pipeline.quality_gate import QualityReason

    seq_real = load_sequence(os.path.join("data", "objectron", "book", "batch-11", "2"), "book/batch-11/2")
    frames_sub = [fg for fg in seq_real.frames[::15][:12] if len(fg.planes) >= 0]
    # Place synthetic cuboid centered at the scene's observed Objectron anchor so all views frame it cleanly
    gt_real = seq_real.ground_truth.box_3d
    gt_box = Box.from_transformation(gt_real.rotation, gt_real.translation, np.array([0.28, 0.05, 0.21]))

    imgs = {}
    det_map = {}
    visible_frames = []
    for fg in frames_sub:
        proj = gt_box.project_to_image(fg.projection_matrix, fg.view_matrix, fg.image_width, fg.image_height)[1:9]
        if (
            np.min(proj[:, 0]) > 20 and np.min(proj[:, 1]) > 20
            and np.max(proj[:, 0]) < fg.image_width - 20 and np.max(proj[:, 1]) < fg.image_height - 20
        ):
            idx = len(visible_frames)
            visible_frames.append(fg)
            imgs[idx] = np.full((fg.image_height, fg.image_width, 3), 180, dtype=np.uint8)
            imgs[idx][200:800:20, 200:800:4] = 20
            x1, y1 = int(np.min(proj[:, 0])) - 4, int(np.min(proj[:, 1])) - 4
            x2, y2 = int(np.max(proj[:, 0])) + 4, int(np.max(proj[:, 1])) + 4
            det_map[idx] = {
                "corners_2d": proj.astype(np.float32),
                "corners_8_2d": proj.astype(np.float32),
                "pose_keypoints_xy": proj.astype(np.float32),
                "keypoint_confs": np.full(8, 0.92, dtype=np.float32),
                "pose_keypoints_valid": True,
                "bounding_box": (x1, y1, x2 - x1, y2 - y1),
                "bounding_rect": (x1, y1, x2 - x1, y2 - y1),
                "confidence": 0.95,
                "class_id": 0,
                "class_name": "book",
                "method": "custom_trained_yolo_corner_pose",
            }
    assert len(visible_frames) >= 6

    class _FakePoseDet:
        use_deep = True
        def detect_batch(self, im_list):
            return [det_map[i] for i in range(len(im_list))]
        def detect(self, im):
            return det_map[0]

    seq_synth = ObjectronSequence("book/synthetic_test", visible_frames, sequence_dir="")
    ma = MethodAMultiView(detector=_FakePoseDet(), num_views=len(visible_frames))
    res_pose = ma.measure(seq_synth, images=imgs)
    assert res_pose.status == "ACCEPTED"
    assert res_pose.solver_path == "direct_8_corner_pose_multiview"
    assert abs(res_pose.dimensions_cm["length"] - 28.0) < 0.8
    assert abs(res_pose.dimensions_cm["width"] - 21.0) < 0.8
    assert abs(res_pose.dimensions_cm["height"] - 5.0) < 0.8

    # Now switch detector outputs to OTHER_OBJECT (cup/bottle/shoe) and verify zero cuboid / billing leakage
    for idx in det_map:
        det_map[idx]["class_id"] = 2
        det_map[idx]["class_name"] = "other_object"
        det_map[idx]["corners_2d"] = np.empty((0, 2), dtype=np.float32)
        det_map[idx]["corners_8_2d"] = np.empty((0, 2), dtype=np.float32)
        det_map[idx]["pose_keypoints_xy"] = np.empty((0, 2), dtype=np.float32)
        det_map[idx]["pose_keypoints_valid"] = False
    res_other = ma.measure(seq_synth, images=imgs)
    assert res_other.status == "REJECTED"
    assert res_other.quality_report.reason_code == QualityReason.UNSUPPORTED_OBJECT
    assert res_other.solver_path == "unsupported_object_rejected"
    assert res_other.volumetric_weight_kg == 0.0
    assert res_other.dimensions_cm == {"length": 0.0, "width": 0.0, "height": 0.0}


def test_inconsistent_8_corner_pose_rejected_without_unrestricted_fallback():
    from box_dimensioning.dataset.objectron_parser import ObjectronSequence, load_sequence
    from box_dimensioning.pipeline.method_a_multiview import MethodAMultiView
    from box_dimensioning.pipeline.quality_gate import QualityReason

    seq_real = load_sequence(os.path.join("data", "objectron", "book", "batch-11", "2"), "book/batch-11/2")
    frames_sub = seq_real.frames[::15][:8]
    imgs = {}
    det_map = {}
    for idx, fg in enumerate(frames_sub):
        w, h = fg.image_width, fg.image_height
        imgs[idx] = np.full((h, w, 3), 180, dtype=np.uint8)
        imgs[idx][200:800:20, 200:800:4] = 20
        # Deliberately scrambled/contradictory 8 corners across views despite plausible 2D bbox
        rng = np.random.default_rng(100 + idx)
        pts = np.column_stack([
            rng.uniform(w * 0.25, w * 0.75, 8),
            rng.uniform(h * 0.25, h * 0.75, 8),
        ]).astype(np.float32)
        det_map[idx] = {
            "corners_2d": pts,
            "corners_8_2d": pts,
            "pose_keypoints_xy": pts,
            "keypoint_confs": np.full(8, 0.90, dtype=np.float32),
            "pose_keypoints_valid": True,
            "bounding_box": (int(w * 0.22), int(h * 0.22), int(w * 0.56), int(h * 0.56)),
            "bounding_rect": (int(w * 0.22), int(h * 0.22), int(w * 0.56), int(h * 0.56)),
            "confidence": 0.92,
            "class_id": 0,
            "class_name": "book",
            "method": "custom_trained_yolo_corner_pose",
        }

    class _ScrambledDet:
        use_deep = True
        def detect_batch(self, im_list):
            return [det_map[i] for i in range(len(im_list))]
        def detect(self, im):
            return det_map[0]

    seq_synth = ObjectronSequence("book/scrambled_pose", frames_sub, sequence_dir="")
    ma = MethodAMultiView(detector=_ScrambledDet(), num_views=len(frames_sub))
    res = ma.measure(seq_synth, images=imgs)
    assert res.status == "REJECTED"
    assert res.quality_report.reason_code == QualityReason.INCONSISTENT_CORNERS
    assert res.solver_path == "direct_8_corner_pose_rejected"
    assert res.volumetric_weight_kg == 0.0


