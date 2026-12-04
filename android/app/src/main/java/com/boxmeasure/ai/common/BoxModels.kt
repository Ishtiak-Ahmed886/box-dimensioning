package com.boxmeasure.ai.common

import kotlinx.serialization.Serializable

@Serializable
enum class ObjectCategory {
    BOOK,
    CEREAL_BOX,
    OTHER_OBJECT,
    UNKNOWN_OBJECT;

    fun isSupported(): Boolean = this == BOOK || this == CEREAL_BOX
}

enum class ScanState(val userMessage: String) {
    SEARCHING("Searching for a book or cereal box..."),
    OBJECT_DETECTED("Object detected — capture views while moving slowly"),
    MOVE_PHONE_SLOWLY("Move phone slowly sideways (at least 5 cm baseline)"),
    KEEP_OBJECT_VISIBLE("Keep all 8 corners fully inside the frame"),
    TRACKING_LOST("AR tracking lost — point at a textured surface"),
    UNSUPPORTED_OBJECT("Unsupported object — only books and cereal boxes are supported"),
    MEASUREMENT_COMPLETE("Measurement complete"),
    MEASUREMENT_REJECTED("Measurement rejected — see reason below")
}

enum class QualityReason(val description: String, val correctiveAction: String) {
    ACCEPT("Measurement quality verified", "No action required."),
    UNSUPPORTED_OBJECT(
        "Object category is not a supported book or cereal box",
        "Point the camera at a book or cereal box."
    ),
    LOW_CLASS_CONFIDENCE(
        "Object classification confidence too low",
        "Improve lighting and frame the object more clearly."
    ),
    LOW_KEYPOINT_CONFIDENCE(
        "One or more cuboid corner keypoints have low confidence",
        "Move slightly closer and keep all faces evenly lit."
    ),
    MISSING_CORNERS(
        "Fewer than 8 cuboid corners detected",
        "Keep the entire object unobstructed in view."
    ),
    INCONSISTENT_CORNERS(
        "Detected 8 corners fail cuboid geometric consistency",
        "Recapture from two distinct angles with all corners visible."
    ),
    FRAME_TOO_BLURRY(
        "Camera frame is too blurry",
        "Hold the phone steadier when capturing views."
    ),
    BOX_TRUNCATED(
        "Object extends too close to or outside frame boundary",
        "Step back slightly so the whole box stays inside the frame."
    ),
    EXCESSIVE_OCCLUSION(
        "Too many corners are occluded",
        "Remove hands or clutter blocking the corners."
    ),
    INSUFFICIENT_BASELINE(
        "Move phone further sideways for multi-view baseline (>= 5 cm)",
        "Capture at least 2 views separated by >= 5 cm lateral movement."
    ),
    AR_TRACKING_LOST(
        "ARCore world tracking unavailable",
        "Sweep phone over a well-lit textured tabletop."
    ),
    LOW_TRACKING_QUALITY(
        "ARCore pose jump or tracking instability detected",
        "Move the phone smoothly without sudden jerks."
    ),
    STALE_OBSERVATIONS(
        "Captured views are stale or out of temporal order",
        "Reset and capture views consecutively within 15 seconds."
    ),
    SCALE_UNAVAILABLE(
        "Accurate metric scale unavailable — improve ARCore tracking before measuring.",
        "Move slowly over textured surfaces in good lighting until ARCore tracking stabilizes."
    ),
    INVALID_CUBOID_FIT(
        "3D cuboid fit residual or triangulation conditioning exceeds threshold",
        "Capture cleaner multi-angle views with wider parallax."
    ),
    EXCESSIVE_UNCERTAINTY(
        "Estimated dimension uncertainty exceeds tolerance",
        "Add another view from a cleaner oblique angle."
    )
}

@Serializable
data class Vec2(val x: Float, val y: Float)

@Serializable
data class Vec3(val x: Float, val y: Float, val z: Float)

@Serializable
data class Corner2D(
    val index: Int,
    val x: Float,
    val y: Float,
    val confidence: Float,
    val isOccluded: Boolean = false
)

data class DetectionResult(
    val category: ObjectCategory,
    val classConfidence: Float,
    val bboxLeft: Float,
    val bboxTop: Float,
    val bboxRight: Float,
    val bboxBottom: Float,
    val corners: List<Corner2D>,
    val modelVariant: String = "yolov8n_pose_multiclass"
)

data class ArFramePose(
    val timestampNs: Long,
    val isTracking: Boolean,
    val cameraPositionWorld: Vec3,
    val cameraToWorldMatrix4x4: FloatArray,
    val fx: Float,
    val fy: Float,
    val cx: Float,
    val cy: Float,
    val planeYWorld: Float? = null,
    val hasMetricScale: Boolean = false,
    val depthCenterMeters: Float? = null,
    val depthMethodTag: String? = null
)

@Serializable
data class QualityReport(
    val accepted: Boolean,
    val reason: QualityReason,
    val blurScore: Float,
    val isBlurry: Boolean,
    val isTruncated: Boolean,
    val baselineMeters: Float,
    val fitResidualMeters: Float,
    val meanKeypointConfidence: Float,
    val uncertaintyCm: Float
)

@Serializable
data class MethodComparisonSummary(
    val methodName: String,
    val accepted: Boolean,
    val reasonCode: String,
    val lengthCm: Float = 0f,
    val widthCm: Float = 0f,
    val heightCm: Float = 0f,
    val volumetricWeightKg: Float = 0f,
    val latencyMs: Long = 0L
)

@Serializable
data class DetectorComparisonSummary(
    val learnedCategory: String,
    val learnedConfidence: Float,
    val learnedLatencyMs: Long,
    val classicalDetected: Boolean,
    val classicalCornerCount: Int,
    val classicalBboxWidthPx: Int,
    val classicalBboxHeightPx: Int,
    val classicalMeanCornerDeltaPx: Float? = null,
    val classicalLatencyMs: Long,
    val summaryNote: String,
    val classicalBboxLeft: Int = 0,
    val classicalBboxTop: Int = 0,
    val classicalBboxRight: Int = 0,
    val classicalBboxBottom: Int = 0
)

@Serializable
data class MeasurementResult(
    val id: String,
    val timestampMs: Long,
    val category: ObjectCategory,
    val classConfidence: Float,
    val lengthCm: Float,
    val widthCm: Float,
    val heightCm: Float,
    val volumeCm3: Float,
    val volumetricWeightKg: Float,
    val actualWeightKg: Float? = null,
    val billableWeightKg: Float? = null,
    val measurementMethod: String = "METHOD_A_ARCORE_MULTIVIEW",
    val uncertaintyCm: Float,
    val qualityReport: QualityReport,
    val corners3dWorld: List<Vec3>,
    val center3dWorld: Vec3,
    val framesUsed: Int,
    val previewImagePath: String? = null,
    val previewWidth: Int = 0,
    val previewHeight: Int = 0,
    val reprojectedCorners2d: List<Corner2D> = emptyList(),
    val methodBComparison: MethodComparisonSummary? = null,
    val detectorComparison: DetectorComparisonSummary? = null,
    val scaleSource: String = "ARCORE_VIO",
    val depthEstimateMeters: Float? = null,
    val visibleCornersCount: Int = 8,
    val reprojectionRmsPx: Float? = null
)

enum class ProcessingStage(val label: String, val progress: Float) {
    IDLE("Ready", 0f),
    ACQUIRING_FRAMES("Acquiring AR frames", 0.25f),
    DETECTING_CORNERS("Detecting class & 8 corners", 0.50f),
    FITTING_CUBOID("Fitting metric 3D cuboid", 0.75f),
    VERIFYING_QUALITY("Running quality gate", 0.90f),
    DONE("Done", 1.0f)
}
