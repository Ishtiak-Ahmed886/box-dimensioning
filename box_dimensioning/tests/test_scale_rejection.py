"""Regression tests verifying unreliable metric scale is rejected rather than guessed."""

import os
import tempfile
import cv2
import numpy as np
import pytest

from box_dimensioning.pipeline.custom_video_processor import process_custom_mobile_video
from box_dimensioning.pipeline.scale_anchor import scale_dimensions_to_cm


def _make_test_video(num_frames: int = 6, textured: bool = False) -> str:
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        vid_path = tmp.name

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(vid_path, fourcc, 10.0, (320, 240))
    for i in range(num_frames):
        frame = np.full((240, 320, 3), 220, dtype=np.uint8)
        shift = i * 4 if textured else 0
        cv2.rectangle(frame, (80 + shift, 60), (240 + shift, 180), (120, 120, 120), -1)
        if textured:
            for k in range(15):
                cv2.circle(frame, (95 + shift + (k * 9) % 130, 75 + (k * 17) % 90), 3, (20, 20, 20), -1)
        writer.write(frame)
    writer.release()
    return vid_path


def test_scale_dimensions_rejects_unscaled_pixels():
    with pytest.raises(ValueError, match="Metric scale unavailable"):
        scale_dimensions_to_cm(raw_dims=(200.0, 150.0, 100.0), scale_mm_per_px=None, raw_unit="px")


def test_scale_dimensions_rejects_zero_and_negative_scale_for_pixels():
    with pytest.raises(ValueError):
        scale_dimensions_to_cm(raw_dims=(200.0, 150.0, 100.0), scale_mm_per_px=0.0, raw_unit="px")
    with pytest.raises(ValueError):
        scale_dimensions_to_cm(raw_dims=(200.0, 150.0, 100.0), scale_mm_per_px=-1.5, raw_unit="px")


def test_scale_dimensions_rejects_2d_pixel_dims_without_depth():
    with pytest.raises(ValueError, match="All 3 pixel dimensions"):
        scale_dimensions_to_cm(raw_dims=(200.0, 150.0, 0.0), scale_mm_per_px=0.5, pixel_dims=(200.0, 150.0), raw_unit="px")


def test_scale_dimensions_accepts_valid_3d_metric_scale():
    l, w, h = scale_dimensions_to_cm(
        raw_dims=(30.0, 20.0, 10.0),
        scale_mm_per_px=1.0,
        pixel_dims=(300.0, 200.0, 100.0),
        raw_unit="px",
    )
    assert np.isclose(l, 30.0)
    assert np.isclose(w, 20.0)
    assert np.isclose(h, 10.0)


def test_custom_video_rejects_without_scale_or_triangulation():
    vid_path = _make_test_video(num_frames=6, textured=False)
    try:
        res = process_custom_mobile_video(vid_path, reference_object=None, use_deep_detector=False)
        assert res["status"] == "REJECTED"
        assert res["reason_code"] in {"SCALE_UNAVAILABLE", "UNRELIABLE_METRIC_SCALE"}
        assert res["volumetric_weight_kg"] == 0.0
        assert res["dimensions_cm"] == {"length": 0.0, "width": 0.0, "height": 0.0}
    finally:
        if os.path.exists(vid_path):
            os.unlink(vid_path)


def test_custom_video_rejects_assumed_baseline_when_not_calibrated():
    vid_path = _make_test_video(num_frames=6, textured=True)
    try:
        # Even if baseline_cm is passed, calibrated_baseline=False must not treat it as metric scale
        res = process_custom_mobile_video(
            vid_path,
            baseline_cm=12.0,
            calibrated_baseline=False,
            reference_object=None,
            use_deep_detector=False,
        )
        assert res["status"] == "REJECTED"
        assert res["reason_code"] in {"SCALE_UNAVAILABLE", "UNRELIABLE_METRIC_SCALE"}
        assert res["volumetric_weight_kg"] == 0.0
    finally:
        if os.path.exists(vid_path):
            os.unlink(vid_path)


def test_custom_video_rejects_insufficient_frames():
    vid_path = _make_test_video(num_frames=1, textured=False)
    try:
        res = process_custom_mobile_video(vid_path, reference_object=None, use_deep_detector=False)
        assert res["status"] == "REJECTED"
        assert res["reason_code"] == "INSUFFICIENT_FRAMES"
        assert res["volumetric_weight_kg"] == 0.0
    finally:
        if os.path.exists(vid_path):
            os.unlink(vid_path)
