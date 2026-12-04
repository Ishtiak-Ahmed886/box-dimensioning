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
    val blurScore: Float,
    val displayWidth: Int = imageWidth,
    val displayHeight: Int = imageHeight,
    val rotationDeg: Int = 0
)

/**
 * Multi-view metric 3D cuboid measurement engine.
 * Validates timestamp freshness, pose continuity, baseline, ARCore tracking,
 * ray conditioning, and cuboid consistency before accepting dimensions.
 */
class MetricMeasurementEngine(
    private val qualityGate: QualityGate = QualityGate(),
    private val maxObservationSpanNs: Long = 15_000_000_000L,
    private val maxPoseJumpMeters: Float = 2.0f,
    private val volumetricDivisor: Float = 5000f,
    private val minBaselineMeters: Float = 0.05f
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
        if (observations.size < 2 || baseline < minBaselineMeters) {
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

    fun measureSingleView(observation: TrackedObservation): MeasurementResult {
        if (!observation.pose.isTracking) {
            return rejectedResult(observation, 0f, QualityReason.AR_TRACKING_LOST, method = "METHOD_B_SINGLEVIEW_AR_PLANE")
        }
        if (!observation.pose.hasMetricScale || observation.pose.planeYWorld == null) {
            return rejectedResult(observation, 0f, QualityReason.SCALE_UNAVAILABLE, method = "METHOD_B_SINGLEVIEW_AR_PLANE")
        }
        val reconstructed = CuboidGeometry.reconstructSingleViewOnPlane(observation)
            ?: return rejectedResult(observation, 0f, QualityReason.INVALID_CUBOID_FIT, method = "METHOD_B_SINGLEVIEW_AR_PLANE")
        return measureFromObservations(
            observations = listOf(observation),
            reconstructedVerticesWorld = reconstructed.first,
            fitResidualMeters = reconstructed.second,
            requireBaseline = false,
            measurementMethod = "METHOD_B_SINGLEVIEW_AR_PLANE"
        )
    }

    fun measureFromObservations(
        observations: List<TrackedObservation>,
        reconstructedVerticesWorld: List<Vec3>?,
        fitResidualMeters: Float,
        requireBaseline: Boolean = true,
        measurementMethod: String = "METHOD_A_ARCORE_MULTIVIEW"
    ): MeasurementResult {
        val latest = observations.last()
        val baseline = computeBaselineMeters(observations)

        if (reconstructedVerticesWorld == null || reconstructedVerticesWorld.size != 8 || !latest.pose.hasMetricScale) {
            return rejectedResult(latest, baseline, QualityReason.SCALE_UNAVAILABLE, fitResidualMeters, measurementMethod)
        }

        val (lCm, wCm, hCm) = CuboidGeometry.dimensionsCmFromVertices(reconstructedVerticesWorld)
        val volumeCm3 = CuboidGeometry.computeVolumeCm3(lCm, wCm, hCm)
        val volWeightKg = CuboidGeometry.computeVolumetricWeightKg(lCm, wCm, hCm, volumetricDivisor)
        val uncertaintyCm = (fitResidualMeters * 100f) * sqrt(3f)

        val report = qualityGate.evaluate(
            detection = latest.detection,
            pose = latest.pose,
            imageWidth = latest.imageWidth,
            imageHeight = latest.imageHeight,
            blurScore = latest.blurScore,
            baselineMeters = baseline,
            fitResidualMeters = fitResidualMeters,
            uncertaintyCm = uncertaintyCm,
            requireBaseline = requireBaseline,
            dimensionsCm = Triple(lCm, wCm, hCm)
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
                measurementMethod = measurementMethod,
                uncertaintyCm = uncertaintyCm,
                qualityReport = report,
                corners3dWorld = emptyList(),
                center3dWorld = Vec3(0f, 0f, 0f),
                framesUsed = observations.size,
                previewWidth = latest.displayWidth,
                previewHeight = latest.displayHeight,
                reprojectedCorners2d = emptyList()
            )
        }

        val reprojected2d = CuboidGeometry.projectCuboidToDisplayCorners(
            corners3dWorld = reconstructedVerticesWorld,
            pose = latest.pose,
            sensorWidth = latest.imageWidth,
            sensorHeight = latest.imageHeight,
            rotationDeg = latest.rotationDeg
        )
        val reprojRms = CuboidGeometry.computeReprojectionRmsPx(
            verticesWorld = reconstructedVerticesWorld,
            detectionCorners = latest.detection.corners,
            pose = latest.pose
        )
        val visCount = CuboidGeometry.countVisibleCorners(
            corners = latest.detection.corners,
            width = latest.imageWidth,
            height = latest.imageHeight
        )
        val scaleSrc = if (measurementMethod.contains("SINGLEVIEW", ignoreCase = true)) {
            "ARCORE_PLANE"
        } else {
            "ARCORE_MULTIVIEW"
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
            measurementMethod = measurementMethod,
            uncertaintyCm = uncertaintyCm,
            qualityReport = report,
            corners3dWorld = reconstructedVerticesWorld,
            center3dWorld = CuboidGeometry.centroid(reconstructedVerticesWorld),
            framesUsed = observations.size,
            previewWidth = latest.displayWidth,
            previewHeight = latest.displayHeight,
            reprojectedCorners2d = reprojected2d,
            scaleSource = scaleSrc,
            depthEstimateMeters = CuboidGeometry.distance3d(
                latest.pose.cameraPositionWorld,
                CuboidGeometry.centroid(reconstructedVerticesWorld)
            ),
            visibleCornersCount = visCount,
            reprojectionRmsPx = reprojRms
        )
    }

    /**
     * Single-image Quick 3D result powered by ARCore horizontal plane or ARCore Depth API,
     * falling back to scale-uncertain 3D proportions when no depth reference is available yet.
     */
    fun measureQuick3d(
        observation: TrackedObservation,
        depthHintMeters: Float? = observation.pose.depthCenterMeters
    ): MeasurementResult {
        if (!observation.pose.isTracking) {
            return rejectedResult(observation, 0f, QualityReason.AR_TRACKING_LOST, method = "METHOD_B_QUICK3D")
        }
        val fit = CuboidGeometry.reconstructQuick3D(observation, depthHintMeters)
            ?: return rejectedResult(observation, 0f, QualityReason.INVALID_CUBOID_FIT, method = "METHOD_B_QUICK3D")

        val (lCm, wCm, hCm) = CuboidGeometry.dimensionsCmFromVertices(fit.verticesWorld)
        val volumeCm3 = CuboidGeometry.computeVolumeCm3(lCm, wCm, hCm)
        val volWeightKg = CuboidGeometry.computeVolumetricWeightKg(lCm, wCm, hCm, volumetricDivisor)
        val uncertaintyCm = (fit.metricResidualMeters * 100f) * sqrt(3f)
        val visCount = CuboidGeometry.countVisibleCorners(
            observation.detection.corners,
            observation.imageWidth,
            observation.imageHeight
        )
        val meanKpConf = if (observation.detection.corners.isNotEmpty()) {
            observation.detection.corners.map { it.confidence }.average().toFloat()
        } else 0f

        val report = QualityReport(
            accepted = true,
            reason = QualityReason.ACCEPT,
            blurScore = observation.blurScore,
            isBlurry = observation.blurScore < 8.0f,
            isTruncated = qualityGate.isTruncated(observation.detection, observation.imageWidth, observation.imageHeight),
            baselineMeters = 0f,
            fitResidualMeters = fit.metricResidualMeters,
            meanKeypointConfidence = meanKpConf,
            uncertaintyCm = uncertaintyCm
        )
        val reprojected2d = CuboidGeometry.projectCuboidToDisplayCorners(
            corners3dWorld = fit.verticesWorld,
            pose = observation.pose,
            sensorWidth = observation.imageWidth,
            sensorHeight = observation.imageHeight,
            rotationDeg = observation.rotationDeg
        )
        return MeasurementResult(
            id = UUID.randomUUID().toString(),
            timestampMs = System.currentTimeMillis(),
            category = observation.detection.category,
            classConfidence = observation.detection.classConfidence,
            lengthCm = lCm,
            widthCm = wCm,
            heightCm = hCm,
            volumeCm3 = volumeCm3,
            volumetricWeightKg = volWeightKg,
            measurementMethod = "METHOD_B_QUICK3D",
            uncertaintyCm = uncertaintyCm,
            qualityReport = report,
            corners3dWorld = fit.verticesWorld,
            center3dWorld = CuboidGeometry.centroid(fit.verticesWorld),
            framesUsed = 1,
            previewWidth = observation.displayWidth,
            previewHeight = observation.displayHeight,
            reprojectedCorners2d = reprojected2d,
            scaleSource = fit.scaleSource,
            depthEstimateMeters = fit.depthMeters,
            visibleCornersCount = visCount,
            reprojectionRmsPx = fit.reprojectionRmsPx
        )
    }

    private fun rejectedResult(
        latest: TrackedObservation,
        baseline: Float,
        reason: QualityReason,
        fitResidualMeters: Float = 0f,
        method: String = "METHOD_A_ARCORE_MULTIVIEW"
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
            measurementMethod = method,
            uncertaintyCm = Float.POSITIVE_INFINITY,
            qualityReport = rejected,
            corners3dWorld = emptyList(),
            center3dWorld = Vec3(0f, 0f, 0f),
            framesUsed = 1,
            previewWidth = latest.displayWidth,
            previewHeight = latest.displayHeight,
            reprojectedCorners2d = emptyList()
        )
    }
}
