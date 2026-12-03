package com.boxmeasure.ai.measurement

import com.boxmeasure.ai.common.ArFramePose
import com.boxmeasure.ai.common.DetectionResult
import com.boxmeasure.ai.common.MeasurementResult
import com.boxmeasure.ai.common.QualityReason
import com.boxmeasure.ai.common.QualityReport
import com.boxmeasure.ai.common.Vec3
import com.boxmeasure.ai.geometry.CuboidGeometry
import com.boxmeasure.ai.quality.QualityGate
import java.util.UUID
import kotlin.math.sqrt

data class TrackedObservation(
    val detection: DetectionResult,
    val pose: ArFramePose,
    val imageWidth: Int,
    val imageHeight: Int,
    val blurScore: Float
)

/**
 * Multi-view metric 3D cuboid measurement engine.
 * Validates timestamp freshness, pose continuity, baseline, ARCore tracking,
 * ray conditioning, and cuboid consistency before accepting dimensions.
 */
class MetricMeasurementEngine(
    private val qualityGate: QualityGate = QualityGate(),
    private val maxObservationSpanNs: Long = 15_000_000_000L,
    private val maxPoseJumpMeters: Float = 2.0f
) {
    fun computeBaselineMeters(observations: List<TrackedObservation>): Float {
        if (observations.size < 2) return 0f
        var maxDist = 0f
        for (i in observations.indices) {
            for (j in i + 1 until observations.size) {
                val d = CuboidGeometry.distance3d(
                    observations[i].pose.cameraPositionWorld,
                    observations[j].pose.cameraPositionWorld
                )
                if (d > maxDist) maxDist = d
            }
        }
        return maxDist
    }

    fun measure(observations: List<TrackedObservation>): MeasurementResult {
        require(observations.isNotEmpty()) { "At least one observation is required" }
        val latest = observations.last()
        val baseline = computeBaselineMeters(observations)

        if (!latest.pose.isTracking) {
            return rejectedResult(latest, baseline, QualityReason.AR_TRACKING_LOST)
        }
        if (!latest.pose.hasMetricScale) {
            return rejectedResult(latest, baseline, QualityReason.SCALE_UNAVAILABLE)
        }
        if (observations.size < 2 || baseline < 0.05f) {
            return rejectedResult(latest, baseline, QualityReason.INSUFFICIENT_BASELINE)
        }

        // Validate monotonic timestamps & freshness (reject stale/out-of-order observations)
        for (i in 1 until observations.size) {
            val prev = observations[i - 1]
            val cur = observations[i]
            if (cur.pose.timestampNs < prev.pose.timestampNs) {
                return rejectedResult(latest, baseline, QualityReason.STALE_OBSERVATIONS)
            }
            val jump = CuboidGeometry.distance3d(prev.pose.cameraPositionWorld, cur.pose.cameraPositionWorld)
            if (jump > maxPoseJumpMeters) {
                return rejectedResult(latest, baseline, QualityReason.LOW_TRACKING_QUALITY)
            }
        }
        val spanNs = observations.last().pose.timestampNs - observations.first().pose.timestampNs
        if (spanNs > maxObservationSpanNs) {
            return rejectedResult(latest, baseline, QualityReason.STALE_OBSERVATIONS)
        }

        val reconstructed = CuboidGeometry.reconstructWorldCuboid(observations)
            ?: return rejectedResult(latest, baseline, QualityReason.INVALID_CUBOID_FIT)

        return measureFromObservations(observations, reconstructed.first, reconstructed.second)
    }

    fun measureFromObservations(
        observations: List<TrackedObservation>,
        reconstructedVerticesWorld: List<Vec3>?,
        fitResidualMeters: Float
    ): MeasurementResult {
        val latest = observations.last()
        val baseline = computeBaselineMeters(observations)

        if (reconstructedVerticesWorld == null || reconstructedVerticesWorld.size != 8 || !latest.pose.hasMetricScale) {
            return rejectedResult(latest, baseline, QualityReason.SCALE_UNAVAILABLE, fitResidualMeters)
        }

        val (lCm, wCm, hCm) = CuboidGeometry.dimensionsCmFromVertices(reconstructedVerticesWorld)
        val volumeCm3 = CuboidGeometry.computeVolumeCm3(lCm, wCm, hCm)
        val volWeightKg = CuboidGeometry.computeVolumetricWeightKg(lCm, wCm, hCm)
        val uncertaintyCm = (fitResidualMeters * 100f) * sqrt(3f)

        val report = qualityGate.evaluate(
            detection = latest.detection,
            pose = latest.pose,
            imageWidth = latest.imageWidth,
            imageHeight = latest.imageHeight,
            blurScore = latest.blurScore,
            baselineMeters = baseline,
            fitResidualMeters = fitResidualMeters,
            uncertaintyCm = uncertaintyCm
        )

        if (!report.accepted) {
            return MeasurementResult(
                id = UUID.randomUUID().toString(),
                timestampMs = System.currentTimeMillis(),
                category = latest.detection.category,
                classConfidence = latest.detection.classConfidence,
                lengthCm = 0f,
                widthCm = 0f,
                heightCm = 0f,
                volumeCm3 = 0f,
                volumetricWeightKg = 0f,
                uncertaintyCm = uncertaintyCm,
                qualityReport = report,
                corners3dWorld = emptyList(),
                center3dWorld = Vec3(0f, 0f, 0f),
                framesUsed = observations.size
            )
        }

        return MeasurementResult(
            id = UUID.randomUUID().toString(),
            timestampMs = System.currentTimeMillis(),
            category = latest.detection.category,
            classConfidence = latest.detection.classConfidence,
            lengthCm = lCm,
            widthCm = wCm,
            heightCm = hCm,
            volumeCm3 = volumeCm3,
            volumetricWeightKg = volWeightKg,
            uncertaintyCm = uncertaintyCm,
            qualityReport = report,
            corners3dWorld = reconstructedVerticesWorld,
            center3dWorld = CuboidGeometry.centroid(reconstructedVerticesWorld),
            framesUsed = observations.size
        )
    }

    private fun rejectedResult(
        latest: TrackedObservation,
        baseline: Float,
        reason: QualityReason,
        fitResidualMeters: Float = 0f
    ): MeasurementResult {
        val meanKpConf = if (latest.detection.corners.isNotEmpty()) {
            latest.detection.corners.map { it.confidence }.average().toFloat()
        } else 0f
        val rejected = QualityReport(
            accepted = false,
            reason = reason,
            blurScore = latest.blurScore,
            isBlurry = latest.blurScore < 8.0f,
            isTruncated = qualityGate.isTruncated(latest.detection, latest.imageWidth, latest.imageHeight),
            baselineMeters = baseline,
            fitResidualMeters = fitResidualMeters,
            meanKeypointConfidence = meanKpConf,
            uncertaintyCm = Float.POSITIVE_INFINITY
        )
        return MeasurementResult(
            id = UUID.randomUUID().toString(),
            timestampMs = System.currentTimeMillis(),
            category = latest.detection.category,
            classConfidence = latest.detection.classConfidence,
            lengthCm = 0f,
            widthCm = 0f,
            heightCm = 0f,
            volumeCm3 = 0f,
            volumetricWeightKg = 0f,
            uncertaintyCm = Float.POSITIVE_INFINITY,
            qualityReport = rejected,
            corners3dWorld = emptyList(),
            center3dWorld = Vec3(0f, 0f, 0f),
            framesUsed = 1
        )
    }
}
