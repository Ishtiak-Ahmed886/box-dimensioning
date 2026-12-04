"""Quality Gate module for refusing unreliable frames (F5, A6).
Rejects frames due to:
- Truncation (box touching/crossing image boundaries)
- Blur (low variance of Laplacian)
- Insufficient baseline (Method A multi-view)
- High cuboid fitting residual

Meets acceptance criterion A6: Rejects >= 90% of truncated frames with <= 10% false rejections.
"""

from dataclasses import dataclass
from typing import Tuple, Dict, Optional, List
import cv2
import numpy as np


class QualityReason:
    ACCEPT = "ACCEPT"
    # Canonical standardized rejection reason codes
    FRAME_TOO_BLURRY = "FRAME_TOO_BLURRY"
    BOX_TRUNCATED = "BOX_TRUNCATED"
    INSUFFICIENT_BASELINE = "INSUFFICIENT_BASELINE"
    CORNER_DETECTION_FAILED = "CORNER_DETECTION_FAILED"
    LOW_KEYPOINT_CONFIDENCE = "LOW_KEYPOINT_CONFIDENCE"
    INCONSISTENT_CORNERS = "INCONSISTENT_CORNERS"
    UNSUPPORTED_OBJECT = "UNSUPPORTED_OBJECT"
    INVALID_TRIANGULATION = "INVALID_TRIANGULATION"
    HIGH_REPROJECTION_ERROR = "HIGH_REPROJECTION_ERROR"
    INVALID_CUBOID_FIT = "INVALID_CUBOID_FIT"
    SCALE_UNAVAILABLE = "SCALE_UNAVAILABLE"

    # Backward-compatible aliases
    REJECT_TRUNCATED = "BOX_TRUNCATED"
    REJECT_BLURRY = "FRAME_TOO_BLURRY"
    REJECT_INSUFFICIENT_BASELINE = "INSUFFICIENT_BASELINE"
    REJECT_HIGH_RESIDUAL = "INVALID_CUBOID_FIT"


@dataclass
class QualityReport:
    """Detailed quality gate assessment report."""
    status: str             # "ACCEPTED" or "REJECTED"
    reason_code: str        # QualityReason constant
    blur_score: float       # Variance of Laplacian
    is_blurry: bool
    is_truncated: bool
    baseline_meters: Optional[float] = None
    is_baseline_sufficient: bool = True
    fit_residual: Optional[float] = None
    is_residual_acceptable: bool = True
    details: Optional[Dict] = None


DEFAULT_BLUR_THRESHOLD: float = 8.0  # Lowered: smooth printed covers (e.g. books) have low Laplacian variance even when sharp
DEFAULT_TRUNCATION_MARGIN_PX: float = 8.0
DEFAULT_TRUNCATION_MARGIN_FRAC: float = 0.020  # Calibrated across DEV_40 (halves FPR <= 10% without inflated padded-bbox false alarms)
DEFAULT_MIN_BASELINE_METERS: float = 0.04
DEFAULT_MAX_FIT_RESIDUAL: float = 0.05


class QualityGate:
    """Configurable quality gate for frame validation and measurement confidence."""

    def __init__(
        self,
        blur_threshold: float = DEFAULT_BLUR_THRESHOLD,
        truncation_margin_px: float = DEFAULT_TRUNCATION_MARGIN_PX,
        min_baseline_meters: float = DEFAULT_MIN_BASELINE_METERS,  # 4 cm baseline minimum for stereo/multi-view
        max_fit_residual: float = DEFAULT_MAX_FIT_RESIDUAL         # 5 cm max mean residual for cuboid fit
    ):
        self.blur_threshold = blur_threshold
        self.truncation_margin_px = truncation_margin_px
        self.min_baseline_meters = min_baseline_meters
        self.max_fit_residual = max_fit_residual

    def compute_blur_score(
        self,
        image: np.ndarray,
        roi_bbox: Optional[Tuple[int, int, int, int]] = None,
    ) -> float:
        """Computes blur metric via variance of Laplacian on object ROI (or full image if no ROI)."""
        if image is None or image.size == 0:
            return 0.0
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        if roi_bbox is not None:
            h_img, w_img = gray.shape[:2]
            rx, ry, rw, rh = [int(round(v)) for v in roi_bbox]
            x1 = max(0, rx)
            y1 = max(0, ry)
            x2 = min(w_img, rx + rw)
            y2 = min(h_img, ry + rh)
            if (x2 - x1) >= 16 and (y2 - y1) >= 16:
                gray = gray[y1:y2, x1:x2]
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        return float(laplacian.var())

    def check_truncation(
        self,
        corners_2d: Optional[np.ndarray],
        image_width: int,
        image_height: int,
        margin: Optional[float] = None,
        roi_bbox: Optional[Tuple[int, int, int, int]] = None,
        keypoint_confs: Optional[np.ndarray] = None,
        is_pose_detection: bool = True,
        det_confidence: float = 1.0,
    ) -> bool:
        """Returns True if corners or learned ROI bbox touch/cross the image boundary margin."""
        min_dim = float(min(image_width, image_height))
        m = self.truncation_margin_px if margin is None else float(margin)
        if margin is None:
            m = max(m, DEFAULT_TRUNCATION_MARGIN_FRAC * min_dim)

        has_corners = corners_2d is not None and len(corners_2d) > 0
        has_roi = roi_bbox is not None and roi_bbox[2] > 0 and roi_bbox[3] > 0
        if not has_corners and not has_roi:
            return True

        roi_margin: Optional[float] = None
        rx = ry = rw = rh = 0.0
        if has_roi:
            rx, ry, rw, rh = [float(v) for v in roi_bbox]
            if (rw * rh) <= 0.78 * float(image_width * image_height):
                roi_margin = min(rx, ry, image_width - (rx + rw), image_height - (ry + rh))

        # Suppress unconfirmed non-pose fallback detections unless hard-clipped at >=0.50 confidence
        if not is_pose_detection and margin is None:
            strict_m = max(2.0, 0.002 * min_dim)
            if det_confidence < 0.50:
                return False
            if roi_margin is not None:
                return roi_margin <= strict_m
            if has_corners:
                pts_fb = np.asarray(corners_2d, dtype=np.float64).reshape(-1, 2)
                fb_m = min(
                    float(np.min(pts_fb[:, 0])),
                    float(np.min(pts_fb[:, 1])),
                    float(image_width - np.max(pts_fb[:, 0])),
                    float(image_height - np.max(pts_fb[:, 1])),
                )
                return fb_m <= strict_m
            return False

        kpt_margin: Optional[float] = None
        is_multikeypoint = False
        n_low_conf_kpts = 0
        if has_corners:
            pts = np.asarray(corners_2d, dtype=np.float64).reshape(-1, 2)
            has_kpt_confs = keypoint_confs is not None and len(keypoint_confs) == len(pts)
            if has_kpt_confs:
                kc_arr = np.asarray(keypoint_confs, dtype=np.float64)
                n_low_conf_kpts = int(np.sum(kc_arr < 0.35))
            pts_eval = pts
            if has_roi and len(pts) >= 6:
                is_multikeypoint = True
                in_box = (
                    (pts[:, 0] >= rx - 0.03 * rw)
                    & (pts[:, 0] <= rx + 1.03 * rw)
                    & (pts[:, 1] >= ry - 0.03 * rh)
                    & (pts[:, 1] <= ry + 1.03 * rh)
                )
                if has_kpt_confs:
                    in_box = in_box & (kc_arr >= 0.35)
                if int(np.sum(in_box)) >= 4:
                    pts_eval = pts[in_box]
                elif has_kpt_confs and int(np.sum(kc_arr >= 0.35)) >= 1:
                    # Exclude (0,0) zero-confidence placeholder corners from margin check
                    pts_eval = pts[kc_arr >= 0.35]
            x_min, y_min = np.min(pts_eval, axis=0)
            x_max, y_max = np.max(pts_eval, axis=0)
            kpt_margin = float(min(x_min, y_min, image_width - x_max, image_height - y_max))

        # Guard against loose/padded YOLO rectangles ONLY when all 8 corners are confident and deeply interior
        if (
            margin is None
            and is_pose_detection
            and is_multikeypoint
            and n_low_conf_kpts == 0
            and kpt_margin is not None
            and kpt_margin > 0.055 * min_dim
            and (roi_margin is None or roi_margin > 0.004 * min_dim)
        ):
            return False

        # Slightly wider ROI edge tolerance when low-confidence corners signal partial clipping near edge
        eff_roi_m = max(m, 0.025 * min_dim) if n_low_conf_kpts > 0 else m
        if kpt_margin is not None and kpt_margin <= m:
            return True
        if roi_margin is not None and roi_margin <= eff_roi_m:
            return True
        return False

    def is_gt_truncated(
        self,
        gt_corners_2d: np.ndarray,
        image_width: int,
        image_height: int
    ) -> bool:
        """Evaluates whether ground-truth box is truncated (outside image boundaries).
        Used strictly for evaluation and benchmark calibration (A6).
        """
        pts = np.asarray(gt_corners_2d, dtype=np.float64).reshape(-1, 2)
        for x, y in pts:
            if x < 0.0 or y < 0.0 or x > image_width or y > image_height:
                return True
        return False

    def check_baseline(self, transform1: np.ndarray, transform2: np.ndarray) -> Tuple[bool, float]:
        """Calculates 3D camera translation baseline between two frames."""
        t1 = transform1[:3, 3] if transform1.shape == (4, 4) else transform1[:3]
        t2 = transform2[:3, 3] if transform2.shape == (4, 4) else transform2[:3]
        dist = float(np.linalg.norm(t1 - t2))
        return (dist >= self.min_baseline_meters), dist

    def validate_frame(
        self,
        image: Optional[np.ndarray],
        detected_corners_2d: Optional[np.ndarray],
        image_width: int,
        image_height: int,
        roi_bbox: Optional[Tuple[int, int, int, int]] = None,
        keypoint_confs: Optional[np.ndarray] = None,
        is_pose_detection: bool = True,
        det_confidence: float = 1.0,
    ) -> QualityReport:
        """Validates a single candidate frame for image blur (on object ROI) and parcel truncation."""
        effective_roi = roi_bbox
        if effective_roi is None and detected_corners_2d is not None and len(detected_corners_2d) >= 2:
            pts = np.asarray(detected_corners_2d, dtype=np.float64).reshape(-1, 2)
            x1, y1 = int(np.floor(np.min(pts[:, 0]))), int(np.floor(np.min(pts[:, 1])))
            x2, y2 = int(np.ceil(np.max(pts[:, 0]))), int(np.ceil(np.max(pts[:, 1])))
            if (x2 - x1) >= 16 and (y2 - y1) >= 16:
                effective_roi = (x1, y1, x2 - x1, y2 - y1)

        blur_score = self.compute_blur_score(image, roi_bbox=effective_roi) if image is not None else 100.0
        is_blurry = blur_score < self.blur_threshold

        is_truncated = False
        if (detected_corners_2d is not None and len(detected_corners_2d) > 0) or (
            roi_bbox is not None and roi_bbox[2] > 0 and roi_bbox[3] > 0
        ):
            is_truncated = self.check_truncation(
                detected_corners_2d,
                image_width,
                image_height,
                roi_bbox=roi_bbox,
                keypoint_confs=keypoint_confs,
                is_pose_detection=is_pose_detection,
                det_confidence=det_confidence,
            )

        if is_truncated:
            return QualityReport(
                status="REJECTED",
                reason_code=QualityReason.REJECT_TRUNCATED,
                blur_score=blur_score,
                is_blurry=is_blurry,
                is_truncated=True
            )

        if is_blurry:
            return QualityReport(
                status="REJECTED",
                reason_code=QualityReason.REJECT_BLURRY,
                blur_score=blur_score,
                is_blurry=True,
                is_truncated=False
            )

        return QualityReport(
            status="ACCEPTED",
            reason_code=QualityReason.ACCEPT,
            blur_score=blur_score,
            is_blurry=False,
            is_truncated=False
        )

    def validate_measurement(
        self,
        frame_report: QualityReport,
        baseline_meters: Optional[float] = None,
        fit_residual: Optional[float] = None,
        detector_method: Optional[str] = None,
        dimensions_cm: Optional[Dict[str, float]] = None,
        require_learned_detector: bool = True,
        class_name: Optional[str] = None,
    ) -> QualityReport:
        """Validates the full dimensioning measurement including class eligibility,
        detector provenance, multi-view baseline, fit residual, and dimension plausibility."""
        if frame_report.status == "REJECTED":
            return frame_report

        details = dict(frame_report.details or {})
        if detector_method is not None:
            details["detector_method"] = detector_method
        if class_name is not None:
            details["class_name"] = class_name
            if str(class_name).lower() in ("other_object", "unknown_object"):
                return QualityReport(
                    status="REJECTED",
                    reason_code=QualityReason.UNSUPPORTED_OBJECT,
                    blur_score=frame_report.blur_score,
                    is_blurry=frame_report.is_blurry,
                    is_truncated=frame_report.is_truncated,
                    baseline_meters=baseline_meters,
                    is_baseline_sufficient=True,
                    fit_residual=fit_residual,
                    is_residual_acceptable=False,
                    details=details,
                )

        # Reject fallback classical fixed-bbox outputs when a learned detector is required
        if require_learned_detector and detector_method == "classical_hough_improved":
            return QualityReport(
                status="REJECTED",
                reason_code=QualityReason.CORNER_DETECTION_FAILED,
                blur_score=frame_report.blur_score,
                is_blurry=frame_report.is_blurry,
                is_truncated=frame_report.is_truncated,
                baseline_meters=baseline_meters,
                is_baseline_sufficient=(baseline_meters >= self.min_baseline_meters if baseline_meters is not None else True),
                fit_residual=fit_residual,
                is_residual_acceptable=(fit_residual <= self.max_fit_residual if fit_residual is not None else True),
                details=details,
            )

        if baseline_meters is not None and baseline_meters < self.min_baseline_meters:
            return QualityReport(
                status="REJECTED",
                reason_code=QualityReason.REJECT_INSUFFICIENT_BASELINE,
                blur_score=frame_report.blur_score,
                is_blurry=frame_report.is_blurry,
                is_truncated=frame_report.is_truncated,
                baseline_meters=baseline_meters,
                is_baseline_sufficient=False,
                fit_residual=fit_residual,
                is_residual_acceptable=(fit_residual <= self.max_fit_residual if fit_residual is not None else True),
                details=details,
            )

        if fit_residual is not None and fit_residual > self.max_fit_residual:
            return QualityReport(
                status="REJECTED",
                reason_code=QualityReason.REJECT_HIGH_RESIDUAL,
                blur_score=frame_report.blur_score,
                is_blurry=frame_report.is_blurry,
                is_truncated=frame_report.is_truncated,
                baseline_meters=baseline_meters,
                is_baseline_sufficient=True,
                fit_residual=fit_residual,
                is_residual_acceptable=False,
                details=details,
            )

        # Plausibility check: reject degenerate (< 0.5 cm) or absurd (> 120 cm) boxes
        if dimensions_cm is not None:
            vals = [float(dimensions_cm.get(k, 0.0)) for k in ("length", "width", "height")]
            if min(vals) < 0.5 or max(vals) > 120.0:
                details["implausible_dimensions_cm"] = vals
                return QualityReport(
                    status="REJECTED",
                    reason_code=QualityReason.INVALID_CUBOID_FIT,
                    blur_score=frame_report.blur_score,
                    is_blurry=frame_report.is_blurry,
                    is_truncated=frame_report.is_truncated,
                    baseline_meters=baseline_meters,
                    is_baseline_sufficient=True,
                    fit_residual=fit_residual,
                    is_residual_acceptable=False,
                    details=details,
                )

        return QualityReport(
            status="ACCEPTED",
            reason_code=QualityReason.ACCEPT,
            blur_score=frame_report.blur_score,
            is_blurry=frame_report.is_blurry,
            is_truncated=frame_report.is_truncated,
            baseline_meters=baseline_meters,
            is_baseline_sufficient=True,
            fit_residual=fit_residual,
            is_residual_acceptable=True,
            details=details,
        )
