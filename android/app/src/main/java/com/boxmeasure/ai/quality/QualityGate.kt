package com.boxmeasure.ai.quality

import com.boxmeasure.ai.common.ArFramePose
import com.boxmeasure.ai.common.DetectionResult
import com.boxmeasure.ai.common.ObjectCategory
import com.boxmeasure.ai.common.QualityReason
import com.boxmeasure.ai.common.QualityReport
import com.boxmeasure.ai.geometry.CuboidGeometry
import kotlin.math.max

class QualityGate(
    private val minClassConfidence: Float = 0.55f,
    private val minKeypointConfidence: Float = 0.45f,
    private val minBlurScore: Float = 8.0f,
    private val minBaselineMeters: Float = 0.05f,
    private val maxFitResidualMeters: Float = 0.05f,
    private val maxUncertaintyCm: Float = 7.5f,
    private val maxOccludedCorners: Int = 3,
    private val minDimCm: Float = 0.5f,
    private val maxDimCm: Float = 120.0f
) {
    fun isTruncated(
        detection: DetectionResult,
        imageWidth: Int,
        imageHeight: Int
    ): Boolean {
        val minDim = minOf(imageWidth, imageHeight)
        val margin = max(8f, 0.020f * minDim)
        if (detection.bboxLeft <= margin ||
            detection.bboxTop <= margin ||
            detection.bboxRight >= imageWidth - margin ||
            detection.bboxBottom >= imageHeight - margin
        ) {
            return true
        }
        return detection.corners.any { c ->
            c.x <= margin || c.y <= margin || c.x >= imageWidth - margin || c.y >= imageHeight - margin
        }
    }

    fun checkDimensionBounds(lengthCm: Float, widthCm: Float, heightCm: Float): Boolean {
        val vals = listOf(lengthCm, widthCm, heightCm)
        if (vals.any { !it.isFinite() }) return false
        val lo = vals.minOrNull() ?: 0f
        val hi = vals.maxOrNull() ?: 0f
        return lo >= minDimCm && hi <= maxDimCm
    }

    fun evaluate(
        detection: DetectionResult,
        pose: ArFramePose,
        imageWidth: Int,
        imageHeight: Int,
        blurScore: Float,
        baselineMeters: Float,
        fitResidualMeters: Float = 0f,
        uncertaintyCm: Float = 0f,
        requireBaseline: Boolean = true,
        dimensionsCm: Triple<Float, Float, Float>? = null
    ): QualityReport {
        val blurry = blurScore < minBlurScore
        val truncated = isTruncated(detection, imageWidth, imageHeight)
        val meanKpConf = if (detection.corners.isNotEmpty()) {
            detection.corners.map { it.confidence }.average().toFloat()
        } else 0f

        fun reject(reason: QualityReason) = QualityReport(
            accepted = false,
            reason = reason,
            blurScore = blurScore,
            isBlurry = blurry,
            isTruncated = truncated,
            baselineMeters = baselineMeters,
            fitResidualMeters = fitResidualMeters,
            meanKeypointConfidence = meanKpConf,
            uncertaintyCm = uncertaintyCm
        )

        if (!pose.isTracking) return reject(QualityReason.AR_TRACKING_LOST)
        if (!pose.hasMetricScale) return reject(QualityReason.SCALE_UNAVAILABLE)
        if (!detection.category.isSupported() || detection.category == ObjectCategory.UNKNOWN_OBJECT) {
            return reject(QualityReason.UNSUPPORTED_OBJECT)
        }
        if (detection.classConfidence < minClassConfidence) return reject(QualityReason.LOW_CLASS_CONFIDENCE)
        if (detection.corners.size != 8) return reject(QualityReason.MISSING_CORNERS)
        if (detection.corners.count { it.isOccluded } > maxOccludedCorners) {
            return reject(QualityReason.EXCESSIVE_OCCLUSION)
        }
        if (meanKpConf < minKeypointConfidence) return reject(QualityReason.LOW_KEYPOINT_CONFIDENCE)
        if (!CuboidGeometry.validateCornerTopology(detection.corners)) {
            return reject(QualityReason.INCONSISTENT_CORNERS)
        }
        if (blurry) return reject(QualityReason.FRAME_TOO_BLURRY)
        if (truncated) return reject(QualityReason.BOX_TRUNCATED)
        if (requireBaseline && baselineMeters < minBaselineMeters) return reject(QualityReason.INSUFFICIENT_BASELINE)
        if (fitResidualMeters > maxFitResidualMeters) return reject(QualityReason.INVALID_CUBOID_FIT)
        if (dimensionsCm != null && !checkDimensionBounds(dimensionsCm.first, dimensionsCm.second, dimensionsCm.third)) {
            return reject(QualityReason.INVALID_CUBOID_FIT)
        }
        if (uncertaintyCm > maxUncertaintyCm) return reject(QualityReason.EXCESSIVE_UNCERTAINTY)

        return QualityReport(
            accepted = true,
            reason = QualityReason.ACCEPT,
            blurScore = blurScore,
            isBlurry = false,
            isTruncated = false,
            baselineMeters = baselineMeters,
            fitResidualMeters = fitResidualMeters,
            meanKeypointConfidence = meanKpConf,
            uncertaintyCm = uncertaintyCm
        )
    }
}
