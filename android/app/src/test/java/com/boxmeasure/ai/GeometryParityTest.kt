package com.boxmeasure.ai

import com.boxmeasure.ai.ar.ArCoreManager
import com.boxmeasure.ai.ar.SensorToViewTransform
import com.boxmeasure.ai.camera.CameraAnalyzer
import com.boxmeasure.ai.common.ArFramePose
import com.boxmeasure.ai.common.Corner2D
import com.boxmeasure.ai.common.DetectionResult
import com.boxmeasure.ai.common.MeasurementResult
import com.boxmeasure.ai.common.ObjectCategory
import com.boxmeasure.ai.common.QualityReason
import com.boxmeasure.ai.common.QualityReport
import com.boxmeasure.ai.common.Vec3
import kotlinx.serialization.json.Json
import com.boxmeasure.ai.detection.OnDeviceBoxDetector
import com.boxmeasure.ai.export.JsonExporter
import com.boxmeasure.ai.geometry.CuboidGeometry
import com.boxmeasure.ai.history.ScanEntity
import com.boxmeasure.ai.measurement.MetricMeasurementEngine
import com.boxmeasure.ai.measurement.TrackedObservation
import com.boxmeasure.ai.quality.QualityGate
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class GeometryParityTest {

    private fun identityPose(
        tx: Float,
        ty: Float,
        tz: Float,
        hasScale: Boolean = true,
        isTracking: Boolean = true,
        tsNs: Long = 1_000_000_000L
    ): ArFramePose {
        val m = floatArrayOf(
            1f, 0f, 0f, 0f,
            0f, 1f, 0f, 0f,
            0f, 0f, 1f, 0f,
            tx, ty, tz, 1f
        )
        return ArFramePose(
            timestampNs = tsNs,
            isTracking = isTracking,
            cameraPositionWorld = Vec3(tx, ty, tz),
            cameraToWorldMatrix4x4 = m,
            fx = 500f,
            fy = 500f,
            cx = 320f,
            cy = 240f,
            planeYWorld = -0.2f,
            hasMetricScale = hasScale
        )
    }

    private fun projectWorldCorners(vertsWorld: List<Vec3>, pose: ArFramePose, kpConf: Float = 0.95f): List<Corner2D> {
        return vertsWorld.mapIndexed { idx, v ->
            val dx = v.x - pose.cameraPositionWorld.x
            val dy = v.y - pose.cameraPositionWorld.y
            val dz = -(v.z - pose.cameraPositionWorld.z)
            val u = pose.fx * (dx / dz) + pose.cx
            val vv = pose.fy * (-dy / dz) + pose.cy
            Corner2D(idx, u, vv, kpConf, isOccluded = kpConf < 0.40f)
        }
    }

    @Test
    fun parityCerealBox20x30x8() {
        val verts = listOf(
            Vec3(-0.10f, -0.15f, -0.04f),
            Vec3(-0.10f, -0.15f, +0.04f),
            Vec3(-0.10f, +0.15f, -0.04f),
            Vec3(-0.10f, +0.15f, +0.04f),
            Vec3(+0.10f, -0.15f, -0.04f),
            Vec3(+0.10f, -0.15f, +0.04f),
            Vec3(+0.10f, +0.15f, -0.04f),
            Vec3(+0.10f, +0.15f, +0.04f)
        )
        val (l, w, h) = CuboidGeometry.dimensionsCmFromVertices(verts)
        assertEquals(30.0f, l, 1e-3f)
        assertEquals(20.0f, w, 1e-3f)
        assertEquals(8.0f, h, 1e-3f)
        assertEquals(4800.0f, CuboidGeometry.computeVolumeCm3(l, w, h), 1e-2f)
        assertEquals(0.96f, CuboidGeometry.computeVolumetricWeightKg(l, w, h), 1e-4f)
        assertNull(CuboidGeometry.computeBillableWeightKg(0.96f, null))
        assertNull(CuboidGeometry.computeBillableWeightKg(0.96f, 0.0f))
        assertEquals(0.96f, CuboidGeometry.computeBillableWeightKg(0.96f, 0.50f)!!, 1e-4f)
        assertEquals(1.80f, CuboidGeometry.computeBillableWeightKg(0.96f, 1.80f)!!, 1e-4f)
    }

    @Test
    fun twoViewAndMultiViewTriangulationRecoverExactMetricCuboid() {
        val vertsWorld = CuboidGeometry.UNIT_CUBOID_8.map { u ->
            Vec3(u.x * 0.20f, u.y * 0.30f, -0.80f + u.z * 0.08f)
        }
        val pose1 = identityPose(-0.15f, 0.05f, 0.0f, tsNs = 1_000_000_000L)
        val pose2 = identityPose(+0.15f, -0.05f, 0.0f, tsNs = 2_000_000_000L)
        val pose3 = identityPose(0.0f, +0.12f, 0.05f, tsNs = 3_000_000_000L)

        val det1 = DetectionResult(ObjectCategory.CEREAL_BOX, 0.94f, 100f, 100f, 500f, 400f, projectWorldCorners(vertsWorld, pose1))
        val det2 = DetectionResult(ObjectCategory.CEREAL_BOX, 0.95f, 100f, 100f, 500f, 400f, projectWorldCorners(vertsWorld, pose2))
        val det3 = DetectionResult(ObjectCategory.CEREAL_BOX, 0.96f, 100f, 100f, 500f, 400f, projectWorldCorners(vertsWorld, pose3))

        val engine = MetricMeasurementEngine()
        val twoView = engine.measure(
            listOf(
                TrackedObservation(det1, pose1, 640, 480, 40f),
                TrackedObservation(det2, pose2, 640, 480, 40f)
            )
        )
        assertTrue(twoView.qualityReport.accepted)
        assertEquals(30.0f, twoView.lengthCm, 0.2f)

        val multiView = engine.measure(
            listOf(
                TrackedObservation(det1, pose1, 640, 480, 40f),
                TrackedObservation(det2, pose2, 640, 480, 40f),
                TrackedObservation(det3, pose3, 640, 480, 40f)
            )
        )
        assertTrue(multiView.qualityReport.accepted)
        assertEquals(30.0f, multiView.lengthCm, 0.2f)
        assertEquals(20.0f, multiView.widthCm, 0.2f)
        assertEquals(8.0f, multiView.heightCm, 0.2f)
        assertEquals(0.96f, multiView.volumetricWeightKg, 0.02f)
    }

    @Test
    fun handlesModeratePixelNoiseAndRejectsHighRayResidual() {
        val vertsWorld = CuboidGeometry.UNIT_CUBOID_8.map { u ->
            Vec3(u.x * 0.20f, u.y * 0.30f, -0.80f + u.z * 0.08f)
        }
        val pose1 = identityPose(-0.20f, 0.0f, 0.0f, tsNs = 1_000_000_000L)
        val pose2 = identityPose(+0.20f, 0.0f, 0.0f, tsNs = 2_000_000_000L)
        val noisyCorners1 = projectWorldCorners(vertsWorld, pose1).mapIndexed { i, c ->
            c.copy(x = c.x + if (i % 2 == 0) 1.5f else -1.5f)
        }
        val corners2 = projectWorldCorners(vertsWorld, pose2)
        val engine = MetricMeasurementEngine()
        val noisyRes = engine.measure(
            listOf(
                TrackedObservation(DetectionResult(ObjectCategory.BOOK, 0.9f, 100f, 100f, 500f, 400f, noisyCorners1), pose1, 640, 480, 40f),
                TrackedObservation(DetectionResult(ObjectCategory.BOOK, 0.9f, 100f, 100f, 500f, 400f, corners2), pose2, 640, 480, 40f)
            )
        )
        assertTrue(noisyRes.qualityReport.accepted)
        assertEquals(30.0f, noisyRes.lengthCm, 1.5f)

        // Extreme residual observation in 2-view must be rejected
        val corruptedCorners = corners2.map { it.copy(y = it.y + 120f) }
        val rejectedRes = engine.measure(
            listOf(
                TrackedObservation(DetectionResult(ObjectCategory.BOOK, 0.9f, 100f, 100f, 500f, 400f, noisyCorners1), pose1, 640, 480, 40f),
                TrackedObservation(DetectionResult(ObjectCategory.BOOK, 0.9f, 100f, 100f, 500f, 400f, corruptedCorners), pose2, 640, 480, 40f)
            )
        )
        assertFalse(rejectedRes.qualityReport.accepted)
        assertEquals(QualityReason.INVALID_CUBOID_FIT, rejectedRes.qualityReport.reason)
    }

    @Test
    fun outlierViewRejectionRecoversFrom3ViewsWhen1ViewIsCorrupted() {
        val vertsWorld = CuboidGeometry.UNIT_CUBOID_8.map { u ->
            Vec3(u.x * 0.20f, u.y * 0.30f, -0.80f + u.z * 0.08f)
        }
        val pose1 = identityPose(-0.20f, 0.05f, 0.0f, tsNs = 1_000_000_000L)
        val pose2 = identityPose(+0.20f, -0.05f, 0.0f, tsNs = 2_000_000_000L)
        val poseOutlier = identityPose(0.0f, +0.20f, 0.0f, tsNs = 3_000_000_000L)

        val det1 = DetectionResult(ObjectCategory.CEREAL_BOX, 0.95f, 100f, 100f, 500f, 400f, projectWorldCorners(vertsWorld, pose1))
        val det2 = DetectionResult(ObjectCategory.CEREAL_BOX, 0.95f, 100f, 100f, 500f, 400f, projectWorldCorners(vertsWorld, pose2))
        val badCorners = projectWorldCorners(vertsWorld, poseOutlier).map { it.copy(x = it.x + 150f) }
        val detOutlier = DetectionResult(ObjectCategory.CEREAL_BOX, 0.95f, 100f, 100f, 500f, 400f, badCorners)

        val fit = CuboidGeometry.reconstructWorldCuboid(
            listOf(
                TrackedObservation(det1, pose1, 640, 480, 40f),
                TrackedObservation(det2, pose2, 640, 480, 40f),
                TrackedObservation(detOutlier, poseOutlier, 640, 480, 40f)
            )
        )
        assertNotNull(fit)
        val (l, w, h) = CuboidGeometry.dimensionsCmFromVertices(fit!!.first)
        assertEquals(30.0f, l, 0.3f)
        assertEquals(20.0f, w, 0.3f)
        assertEquals(8.0f, h, 0.3f)
    }

    @Test
    fun rejectsNearlyParallelRaysNegativeDepthAndSkewedHexahedron() {
        val parallel = CuboidGeometry.triangulatePointFromRays(
            origins = listOf(Vec3(0f, 0f, 0f), Vec3(0.001f, 0f, 0f)),
            dirs = listOf(Vec3(0f, 0f, -1f), Vec3(0f, 0f, -1f))
        )
        assertNull(parallel)

        val behindCamera = CuboidGeometry.triangulatePointFromRays(
            origins = listOf(Vec3(-0.2f, 0f, 0f), Vec3(0.2f, 0f, 0f)),
            dirs = listOf(Vec3(-0.5f, 0f, -0.866f), Vec3(0.5f, 0f, -0.866f))
        )
        assertNull(behindCamera)

        val skewed = listOf(
            Vec3(-0.10f, -0.10f, -0.10f),
            Vec3(-0.10f, -0.10f, +0.10f),
            Vec3(+0.15f, +0.10f, -0.10f),
            Vec3(+0.15f, +0.10f, +0.10f),
            Vec3(+0.10f, -0.10f, -0.10f),
            Vec3(+0.10f, -0.10f, +0.10f),
            Vec3(+0.35f, +0.10f, -0.10f),
            Vec3(+0.35f, +0.10f, +0.10f)
        )
        assertNull(CuboidGeometry.validateCuboidConsistency(skewed))
    }

    @Test
    fun qualityGateRejectsAllUnsafeScenarios() {
        val gate = QualityGate()
        val corners = (0 until 8).map { i ->
            Corner2D(i, 120f + (i % 4) * 80f, 120f + (i / 4) * 100f, 0.9f)
        }
        val validPose = identityPose(0f, 0f, 0f, hasScale = true, isTracking = true)

        val otherObj = DetectionResult(ObjectCategory.OTHER_OBJECT, 0.92f, 100f, 100f, 400f, 350f, corners)
        assertEquals(QualityReason.UNSUPPORTED_OBJECT, gate.evaluate(otherObj, validPose, 640, 480, 30f, 0.12f, 0.01f, 1.0f).reason)

        val unknownObj = otherObj.copy(category = ObjectCategory.UNKNOWN_OBJECT)
        assertEquals(QualityReason.UNSUPPORTED_OBJECT, gate.evaluate(unknownObj, validPose, 640, 480, 30f, 0.12f, 0.01f, 1.0f).reason)

        val book = otherObj.copy(category = ObjectCategory.BOOK)
        assertEquals(QualityReason.LOW_CLASS_CONFIDENCE, gate.evaluate(book.copy(classConfidence = 0.25f), validPose, 640, 480, 30f, 0.12f, 0.01f, 1.0f).reason)
        assertEquals(QualityReason.MISSING_CORNERS, gate.evaluate(book.copy(corners = corners.take(6)), validPose, 640, 480, 30f, 0.12f, 0.01f, 1.0f).reason)

        val lowKpCorners = corners.map { it.copy(confidence = 0.20f) }
        assertEquals(QualityReason.EXCESSIVE_OCCLUSION, gate.evaluate(book.copy(corners = lowKpCorners.map { it.copy(isOccluded = true) }), validPose, 640, 480, 30f, 0.12f, 0.01f, 1.0f).reason)
        assertEquals(QualityReason.LOW_KEYPOINT_CONFIDENCE, gate.evaluate(book.copy(corners = lowKpCorners), validPose, 640, 480, 30f, 0.12f, 0.01f, 1.0f).reason)

        assertEquals(QualityReason.FRAME_TOO_BLURRY, gate.evaluate(book, validPose, 640, 480, 2.0f, 0.12f, 0.01f, 1.0f).reason)
        assertEquals(QualityReason.INSUFFICIENT_BASELINE, gate.evaluate(book, validPose, 640, 480, 30f, 0.01f, 0.01f, 1.0f).reason)
        assertEquals(QualityReason.AR_TRACKING_LOST, gate.evaluate(book, validPose.copy(isTracking = false), 640, 480, 30f, 0.12f, 0.01f, 1.0f).reason)
        assertEquals(QualityReason.SCALE_UNAVAILABLE, gate.evaluate(book, validPose.copy(hasMetricScale = false), 640, 480, 30f, 0.12f, 0.01f, 1.0f).reason)
        assertEquals(QualityReason.BOX_TRUNCATED, gate.evaluate(book.copy(bboxLeft = 2f), validPose, 640, 480, 30f, 0.12f, 0.01f, 1.0f).reason)
        assertEquals(QualityReason.EXCESSIVE_UNCERTAINTY, gate.evaluate(book, validPose, 640, 480, 30f, 0.12f, 0.01f, 9.0f).reason)

        // Stale timestamp check in MetricMeasurementEngine
        val engine = MetricMeasurementEngine()
        val staleRes = engine.measure(
            listOf(
                TrackedObservation(book, identityPose(-0.1f, 0f, 0f, tsNs = 1_000_000_000L), 640, 480, 30f),
                TrackedObservation(book, identityPose(+0.1f, 0f, 0f, tsNs = 20_000_000_000L), 640, 480, 30f)
            )
        )
        assertEquals(QualityReason.STALE_OBSERVATIONS, staleRes.qualityReport.reason)
    }

    @Test
    fun decodeYoloPoseOutputExtractsClassAnd8Corners() {
        val raw = Array(31) { FloatArray(2) }
        raw[0][1] = 320f; raw[1][1] = 320f; raw[2][1] = 200f; raw[3][1] = 200f
        raw[5][1] = 0.91f
        for (k in 0 until 8) {
            raw[7 + k * 3][1] = 250f + k * 10f
            raw[7 + k * 3 + 1][1] = 260f + k * 5f
            raw[7 + k * 3 + 2][1] = 0.88f
        }
        val det = OnDeviceBoxDetector.decodeYoloPoseOutput(raw, origW = 640, origH = 640)
        assertNotNull(det)
        assertEquals(ObjectCategory.CEREAL_BOX, det!!.category)
        assertEquals(8, det.corners.size)
        assertEquals(0.91f, det.classConfidence, 1e-4f)

        // Transposed [N, 31] + normalized [0..1] on portrait 1080x1920 (scale = 640/1920 = 1/3, padW = 140)
        val transposedNorm = Array(2) { FloatArray(31) }
        transposedNorm[0][0] = 0.5f; transposedNorm[0][1] = 0.5f; transposedNorm[0][2] = 0.25f; transposedNorm[0][3] = 0.5f
        transposedNorm[0][4] = 0.89f // BOOK (class 0)
        for (k in 0 until 8) {
            transposedNorm[0][7 + k * 3] = (140f + 180f) / 640f // x = 180px in 640 -> (180-0)/scale = 540px in 1080x1920
            transposedNorm[0][7 + k * 3 + 1] = 0.5f // y = 320px -> 960px
            transposedNorm[0][7 + k * 3 + 2] = 0.92f
        }
        val portraitDet = OnDeviceBoxDetector.decodeYoloPoseTensor(transposedNorm, origW = 1080, origH = 1920)
        assertNotNull(portraitDet)
        assertEquals(ObjectCategory.BOOK, portraitDet!!.category)
        assertEquals(540f, portraitDet.corners[0].x, 1.0f)
        assertEquals(960f, portraitDet.corners[0].y, 1.0f)

        // Verify portrait & landscape 640x640 letterbox padding (pad value = 114) and coordinate restoration
        val lbPortrait = OnDeviceBoxDetector.computeLetterboxParams(1080, 1920, 640)
        assertEquals(114, lbPortrait.padRgb)
        assertEquals(640f / 1920f, lbPortrait.scale, 1e-5f)
        assertEquals(140f, lbPortrait.padW, 0.5f)
        assertEquals(0f, lbPortrait.padH, 0.5f)

        val lbLandscape = OnDeviceBoxDetector.computeLetterboxParams(1920, 1080, 640)
        assertEquals(114, lbLandscape.padRgb)
        assertEquals(640f / 1920f, lbLandscape.scale, 1e-5f)
        assertEquals(0f, lbLandscape.padW, 0.5f)
        assertEquals(140f, lbLandscape.padH, 0.5f)

        // Verify planar NCHW [1, 3, H, W] vs interleaved NHWC [1, H, W, 3] ByteBuffer packing
        val px0 = (255 shl 16) or (51 shl 8) or 0
        val px1 = (0 shl 16) or (102 shl 8) or 255
        val pixels2 = intArrayOf(px0, px1)
        val nchwBuf = java.nio.ByteBuffer.allocateDirect(4 * 2 * 3).order(java.nio.ByteOrder.nativeOrder())
        OnDeviceBoxDetector.packRgbPixels(pixels2, isNchw = true, dst = nchwBuf)
        assertEquals(1.0f, nchwBuf.getFloat(0), 1e-5f) // R0
        assertEquals(0.0f, nchwBuf.getFloat(4), 1e-5f) // R1
        assertEquals(0.2f, nchwBuf.getFloat(8), 1e-5f) // G0
        assertEquals(0.4f, nchwBuf.getFloat(12), 1e-5f) // G1
        assertEquals(0.0f, nchwBuf.getFloat(16), 1e-5f) // B0
        assertEquals(1.0f, nchwBuf.getFloat(20), 1e-5f) // B1
        val nhwcBuf = java.nio.ByteBuffer.allocateDirect(4 * 2 * 3).order(java.nio.ByteOrder.nativeOrder())
        OnDeviceBoxDetector.packRgbPixels(pixels2, isNchw = false, dst = nhwcBuf)
        assertEquals(1.0f, nhwcBuf.getFloat(0), 1e-5f) // R0
        assertEquals(0.2f, nhwcBuf.getFloat(4), 1e-5f) // G0
        assertEquals(0.0f, nhwcBuf.getFloat(8), 1e-5f) // B0

        // Landscape [1, N, 31] pixel coordinates restore cleanly to 1920x1080 image coordinates
        val landscapeRaw = Array(1) { FloatArray(31) }
        landscapeRaw[0][0] = 320f; landscapeRaw[0][1] = 320f; landscapeRaw[0][2] = 300f; landscapeRaw[0][3] = 200f
        landscapeRaw[0][5] = 0.90f // CEREAL_BOX
        for (k in 0 until 8) {
            landscapeRaw[0][7 + k * 3] = 320f // center X -> 960px
            landscapeRaw[0][7 + k * 3 + 1] = 140f + 180f // Y = 320px in 640 -> 540px in 1920x1080
            landscapeRaw[0][7 + k * 3 + 2] = 0.85f
        }
        val landscapeDet = OnDeviceBoxDetector.decodeYoloPoseTensor(landscapeRaw, origW = 1920, origH = 1080)
        assertNotNull(landscapeDet)
        assertEquals(960f, landscapeDet!!.corners[0].x, 1.0f)
        assertEquals(540f, landscapeDet.corners[0].y, 1.0f)

        // Below confidence threshold returns null
        val lowConf = Array(31) { FloatArray(1) }
        lowConf[0][0] = 320f; lowConf[1][0] = 320f; lowConf[2][0] = 100f; lowConf[3][0] = 100f
        lowConf[4][0] = 0.20f
        assertNull(OnDeviceBoxDetector.decodeYoloPoseOutput(lowConf, origW = 640, origH = 640))

        // OTHER_OBJECT returns empty corners and is rejected by QualityGate
        val otherRaw = Array(31) { FloatArray(1) }
        otherRaw[0][0] = 320f; otherRaw[1][0] = 320f; otherRaw[2][0] = 120f; otherRaw[3][0] = 180f
        otherRaw[6][0] = 0.94f // class 2 = OTHER_OBJECT
        val otherDet = OnDeviceBoxDetector.decodeYoloPoseOutput(otherRaw, origW = 640, origH = 640)
        assertNotNull(otherDet)
        assertEquals(ObjectCategory.OTHER_OBJECT, otherDet!!.category)
        assertTrue(otherDet.corners.isEmpty())

        val qGate = QualityGate()
        val poseOk = identityPose(0f, 0f, 0f)
        assertEquals(QualityReason.UNSUPPORTED_OBJECT, qGate.evaluate(otherDet, poseOk, 640, 480, 40f, 0.20f).reason)
        assertEquals(QualityReason.UNSUPPORTED_OBJECT, qGate.evaluate(otherDet.copy(category = ObjectCategory.UNKNOWN_OBJECT), poseOk, 640, 480, 40f, 0.20f).reason)

        // NaN keypoint is sanitized to occluded/0 conf and rejected cleanly (not accepted)
        val nanRaw = Array(31) { FloatArray(1) }
        nanRaw[0][0] = 320f; nanRaw[1][0] = 320f; nanRaw[2][0] = 200f; nanRaw[3][0] = 200f
        nanRaw[4][0] = 0.90f
        for (k in 0 until 8) {
            nanRaw[7 + k * 3][0] = if (k == 0) Float.NaN else 260f + k * 10f
            nanRaw[7 + k * 3 + 1][0] = 260f + k * 10f
            nanRaw[7 + k * 3 + 2][0] = 0.90f
        }
        val nanDet = OnDeviceBoxDetector.decodeYoloPoseOutput(nanRaw, origW = 640, origH = 640)!!
        assertEquals(0f, nanDet.corners[0].confidence, 1e-6f)
        assertTrue(nanDet.corners[0].isOccluded)
        assertFalse(qGate.evaluate(nanDet, poseOk, 640, 480, 40f, 0.20f).accepted)

        // Collapsed / degenerate corners are rejected as INCONSISTENT_CORNERS
        val collapsedCorners = List(8) { idx -> Corner2D(idx, 300f + idx * 0.5f, 240f + idx * 0.5f, 0.90f) }
        val collapsedDet = nanDet.copy(corners = collapsedCorners)
        assertEquals(QualityReason.INCONSISTENT_CORNERS, qGate.evaluate(collapsedDet, poseOk, 640, 480, 40f, 0.20f).reason)

        // Direct non-finite corner coordinates fail topology validation
        val directNanDet = nanDet.copy(corners = listOf(Corner2D(0, Float.NaN, 200f, 0.9f)) + nanDet.corners.drop(1))
        assertEquals(QualityReason.INCONSISTENT_CORNERS, qGate.evaluate(directNanDet, poseOk, 640, 480, 40f, 0.20f).reason)

        // Excessive occluded corners (>3) rejected cleanly
        val occludedCorners = (0 until 8).map { idx -> Corner2D(idx, 200f + idx * 15f, 180f + (idx % 3) * 40f, if (idx < 4) 0.1f else 0.9f, isOccluded = idx < 4) }
        assertEquals(QualityReason.EXCESSIVE_OCCLUSION, qGate.evaluate(nanDet.copy(corners = occludedCorners), poseOk, 640, 480, 40f, 0.20f).reason)
    }

    @Test
    fun jsonAndCsvExportsPreserveSchemaHeaderUnicodeAndEscaping() {
        assertEquals("\"a,b\"", JsonExporter.escapeCsvField("a,b"))
        assertEquals("\"say \"\"hi\"\"\"", JsonExporter.escapeCsvField("say \"hi\""))
        assertEquals("\"line1\nline2\"", JsonExporter.escapeCsvField("line1\nline2"))

        val report = QualityReport(true, QualityReason.ACCEPT, 35f, false, false, 0.25f, 0.01f, 0.92f, 0.4f)
        val flagsJson = JsonExporter.encodeQualityFlags(report)

        val entity = ScanEntity(
            id = "scan-বাংলা,1",
            timestampMs = 1700000000L,
            category = "BOOK",
            classConfidence = 0.9f,
            lengthCm = 24f,
            widthCm = 16f,
            heightCm = 3f,
            volumeCm3 = 1152f,
            volumetricWeightKg = 0.2304f,
            actualWeightKg = null,
            billableWeightKg = null,
            measurementMethod = "METHOD_A_ARCORE_MULTIVIEW",
            qualityFlags = flagsJson,
            uncertaintyCm = 0.5f,
            qualityAccepted = true,
            qualityReason = "ACCEPT",
            framesUsed = 3,
            metadataJson = "{}"
        )
        val csv = JsonExporter.toCsv(entity)
        val lines = csv.trimEnd('\n').split("\n")
        assertEquals(2, lines.size)
        assertEquals(JsonExporter.CSV_HEADER, lines[0])
        assertTrue(lines[1].startsWith("\"scan-বাংলা,1\""))
        assertTrue(lines[1].contains("UNKNOWN,UNKNOWN,METHOD_A_ARCORE_MULTIVIEW"))

        // Verify supplied actual weight & Room Migration(1, 2) contract
        val entityWithWeight = entity.copy(
            id = "scan-2",
            actualWeightKg = 1.50f,
            billableWeightKg = CuboidGeometry.computeBillableWeightKg(entity.volumetricWeightKg, 1.50f)
        )
        val csv2 = JsonExporter.toCsv(entityWithWeight)
        assertTrue(csv2.contains(",1.5000,1.5000,METHOD_A_ARCORE_MULTIVIEW,"))
        assertEquals(1, com.boxmeasure.ai.history.BoxMeasureDatabase.MIGRATION_1_2.startVersion)
        assertEquals(2, com.boxmeasure.ai.history.BoxMeasureDatabase.MIGRATION_1_2.endVersion)

        // Verify @Serializable MeasurementResult JSON round-trip with null and populated billing fields
        val res = MeasurementResult(
            id = "m-1",
            timestampMs = 1700000000L,
            category = ObjectCategory.CEREAL_BOX,
            classConfidence = 0.93f,
            lengthCm = 30f,
            widthCm = 20f,
            heightCm = 8f,
            volumeCm3 = 4800f,
            volumetricWeightKg = 0.96f,
            actualWeightKg = null,
            billableWeightKg = null,
            measurementMethod = "METHOD_A_ARCORE_MULTIVIEW",
            uncertaintyCm = 0.4f,
            qualityReport = report,
            corners3dWorld = CuboidGeometry.UNIT_CUBOID_8,
            center3dWorld = Vec3(0f, 0f, -0.8f),
            framesUsed = 3
        )
        val jsonStr = JsonExporter.toJson(res)
        assertTrue(jsonStr.contains("\"actualWeightKg\": null"))
        assertTrue(jsonStr.contains("\"billableWeightKg\": null"))
        val decoded = Json.decodeFromString<MeasurementResult>(jsonStr)
        assertEquals(res.id, decoded.id)
        assertEquals(res.category, decoded.category)
        assertNull(decoded.actualWeightKg)
        assertNull(decoded.billableWeightKg)
        assertEquals("METHOD_A_ARCORE_MULTIVIEW", decoded.measurementMethod)
        assertEquals(res.volumetricWeightKg, decoded.volumetricWeightKg, 1e-4f)
    }

    @Test
    fun sensorRotationUnrotationAndViewTransformStayAligned() {
        val sensorW = 640
        val sensorH = 480
        val testPoints = listOf(112.5f to 73.25f, 510f to 390f)
        for (rot in listOf(0, 90, 180, 270)) {
            for ((sx, sy) in testPoints) {
                val (dx, dy) = CameraAnalyzer.rotateSensorPointToDisplay(sx, sy, sensorW, sensorH, rot)
                val (rx, ry) = CameraAnalyzer.unrotateDisplayPointToSensor(dx, dy, sensorW, sensorH, rot)
                assertEquals("X roundtrip failed for rot=$rot", sx, rx, 1e-3f)
                assertEquals("Y roundtrip failed for rot=$rot", sy, ry, 1e-3f)
            }
        }

        // Portrait 90-deg CW sensor (640x480) centered on 1080x1920 view:
        // Sensor (0,0) -> top-right view (1080, 0); (W,0) -> bottom-right (1080, 1920); (0,H) -> top-left (-180, 0) (center-cropped)
        val viewTf = SensorToViewTransform(
            originX = 1260f,
            originY = 0f,
            axisXx = 0f,
            axisXy = 1920f,
            axisYx = -1440f,
            axisYy = 0f,
            sensorWidth = 640,
            sensorHeight = 480,
            viewWidth = 1080,
            viewHeight = 1920
        )
        // Display-rotated upright frame has size 480x640; pick center (240, 320) -> sensor (320, 239) approx
        val dispDet = DetectionResult(
            category = ObjectCategory.BOOK,
            classConfidence = 0.91f,
            bboxLeft = 100f,
            bboxTop = 120f,
            bboxRight = 380f,
            bboxBottom = 520f,
            corners = (0 until 8).map { i -> Corner2D(i, 240f, 320f, 0.9f) }
        )
        val sensorDet = ArCoreManager.unrotateDetectionToSensor(dispDet, sensorW, sensorH, rotationDeg = 90)
        assertEquals(320f, sensorDet.corners[0].x, 1.0f)
        assertEquals(239f, sensorDet.corners[0].y, 1.0f)
        val overlayDet = ArCoreManager.mapSensorDetectionToView(sensorDet, viewTf)
        assertEquals(543f, overlayDet.corners[0].x, 5.0f)
        assertEquals(960f, overlayDet.corners[0].y, 5.0f)
    }

    private fun makeLookAtPose(
        camPos: Vec3,
        target: Vec3,
        timestampNs: Long,
        planeYWorld: Float? = null,
        fx: Float = 620f,
        fy: Float = 620f,
        cx: Float = 320f,
        cy: Float = 240f
    ): ArFramePose {
        // OpenGL camera axes: col2 (+Z_cam) points from target toward camera, col0 = right, col1 = up
        fun norm3(x: Float, y: Float, z: Float): Vec3 {
            val l = kotlin.math.sqrt(x * x + y * y + z * z)
            return Vec3(x / l, y / l, z / l)
        }
        val forwardToCam = norm3(camPos.x - target.x, camPos.y - target.y, camPos.z - target.z)
        val upWorld = Vec3(0f, 1f, 0f)
        val rx = upWorld.y * forwardToCam.z - upWorld.z * forwardToCam.y
        val ry = upWorld.z * forwardToCam.x - upWorld.x * forwardToCam.z
        val rz = upWorld.x * forwardToCam.y - upWorld.y * forwardToCam.x
        val right = norm3(rx, ry, rz)
        val ux = forwardToCam.y * right.z - forwardToCam.z * right.y
        val uy = forwardToCam.z * right.x - forwardToCam.x * right.z
        val uz = forwardToCam.x * right.y - forwardToCam.y * right.x
        val up = norm3(ux, uy, uz)

        val mat = floatArrayOf(
            right.x, right.y, right.z, 0f,
            up.x, up.y, up.z, 0f,
            forwardToCam.x, forwardToCam.y, forwardToCam.z, 0f,
            camPos.x, camPos.y, camPos.z, 1f
        )
        return ArFramePose(
            timestampNs = timestampNs,
            isTracking = true,
            cameraPositionWorld = camPos,
            cameraToWorldMatrix4x4 = mat,
            fx = fx,
            fy = fy,
            cx = cx,
            cy = cy,
            planeYWorld = planeYWorld,
            hasMetricScale = true
        )
    }

    private fun buildRotatedCuboidVertices(
        center: Vec3,
        sxMeters: Float,
        syMeters: Float,
        szMeters: Float,
        yawRad: Float,
        pitchRad: Float
    ): List<Vec3> {
        val cy = kotlin.math.cos(yawRad); val sy = kotlin.math.sin(yawRad)
        val cp = kotlin.math.cos(pitchRad); val sp = kotlin.math.sin(pitchRad)
        val ax0 = Vec3(cy, 0f, -sy)
        val ax1 = Vec3(sy * sp, cp, cy * sp)
        val ax2 = Vec3(sy * cp, -sp, cy * cp)
        val unit = arrayOf(
            floatArrayOf(-0.5f, -0.5f, -0.5f),
            floatArrayOf(-0.5f, -0.5f, 0.5f),
            floatArrayOf(-0.5f, 0.5f, -0.5f),
            floatArrayOf(-0.5f, 0.5f, 0.5f),
            floatArrayOf(0.5f, -0.5f, -0.5f),
            floatArrayOf(0.5f, -0.5f, 0.5f),
            floatArrayOf(0.5f, 0.5f, -0.5f),
            floatArrayOf(0.5f, 0.5f, 0.5f)
        )
        return (0 until 8).map { i ->
            val lx = unit[i][0] * sxMeters
            val ly = unit[i][1] * syMeters
            val lz = unit[i][2] * szMeters
            Vec3(
                center.x + ax0.x * lx + ax1.x * ly + ax2.x * lz,
                center.y + ax0.y * lx + ax1.y * ly + ax2.y * lz,
                center.z + ax0.z * lx + ax1.z * ly + ax2.z * lz
            )
        }
    }

    private fun projectDet(
        vertsWorld: List<Vec3>,
        pose: ArFramePose,
        perm: IntArray? = null,
        noisePx: List<Pair<Float, Float>>? = null
    ): DetectionResult {
        val projected = (0 until 8).map { i ->
            val srcIdx = perm?.get(i) ?: i
            val p = CuboidGeometry.projectWorldPoint(vertsWorld[srcIdx], pose)!!
            val dx = noisePx?.get(srcIdx)?.first ?: 0f
            val dy = noisePx?.get(srcIdx)?.second ?: 0f
            Corner2D(index = i, x = p.x + dx, y = p.y + dy, confidence = 0.94f)
        }
        return DetectionResult(
            category = ObjectCategory.CEREAL_BOX,
            classConfidence = 0.93f,
            bboxLeft = projected.minOf { it.x },
            bboxTop = projected.minOf { it.y },
            bboxRight = projected.maxOf { it.x },
            bboxBottom = projected.maxOf { it.y },
            corners = projected
        )
    }

    @Test
    fun arCoreRescalePoseIntrinsicsScalesProportionally() {
        val basePose = makeLookAtPose(Vec3(0f, 0f, 0.6f), Vec3(0f, 0f, 0f), 1_000L)
        val same = ArCoreManager.rescalePoseIntrinsicsIfNeeded(basePose, 640, 480, 640, 480)
        assertEquals(620f, same.fx, 1e-4f)
        assertEquals(320f, same.cx, 1e-4f)

        val scaled = ArCoreManager.rescalePoseIntrinsicsIfNeeded(basePose, 640, 480, 1280, 960)
        assertEquals(1240f, scaled.fx, 1e-3f)
        assertEquals(1240f, scaled.fy, 1e-3f)
        assertEquals(640f, scaled.cx, 1e-3f)
        assertEquals(480f, scaled.cy, 1e-3f)
    }

    @Test
    fun rotated3DCameraPoseAnd24PermSymmetryAlignmentRecoversExactDimensions() {
        assertEquals(24, CuboidGeometry.CUBOID_24_PERMS.size)
        val center = Vec3(0.05f, -0.05f, -0.10f)
        val gtVerts = buildRotatedCuboidVertices(center, 0.30f, 0.20f, 0.08f, yawRad = 0.45f, pitchRad = 0.22f)

        val pose0 = makeLookAtPose(Vec3(-0.22f, 0.14f, 0.55f), center, 1_000_000_000L)
        val pose1 = makeLookAtPose(Vec3(0.06f, 0.22f, 0.60f), center, 1_500_000_000L)
        val pose2 = makeLookAtPose(Vec3(0.28f, 0.10f, 0.52f), center, 2_000_000_000L)

        // Permute corners across views using distinct proper cube symmetries
        val perm1 = CuboidGeometry.CUBOID_24_PERMS[5]
        val perm2 = CuboidGeometry.CUBOID_24_PERMS[11]
        val obs = listOf(
            TrackedObservation(projectDet(gtVerts, pose0), pose0, 640, 480, 35f),
            TrackedObservation(projectDet(gtVerts, pose1, perm = perm1), pose1, 640, 480, 35f),
            TrackedObservation(projectDet(gtVerts, pose2, perm = perm2), pose2, 640, 480, 35f)
        )

        val reconstructed = CuboidGeometry.reconstructWorldCuboid(obs)
        assertNotNull(reconstructed)
        val (verts3d, residual) = reconstructed!!
        assertTrue(residual < 0.01f)
        val dims = CuboidGeometry.dimensionsCmFromVertices(verts3d)
        assertEquals(30.0f, dims.first, 0.35f)
        assertEquals(20.0f, dims.second, 0.35f)
        assertEquals(8.0f, dims.third, 0.35f)
    }

    @Test
    fun conditionalPlaneYGroundingAppliesOnlyWithin35MmThreshold() {
        // Case A: Cuboid resting near table planeY = -0.20m (minY = -0.20f), perturbed upward by +2.5cm noise on some corners
        val tableCenter = Vec3(0f, -0.10f, 0f)
        val tableVerts = buildRotatedCuboidVertices(tableCenter, 0.28f, 0.20f, 0.08f, yawRad = 0.15f, pitchRad = 0f)
        val poseA0 = makeLookAtPose(Vec3(-0.18f, 0.15f, 0.55f), tableCenter, 1_000_000_000L, planeYWorld = -0.20f)
        val poseA1 = makeLookAtPose(Vec3(0.20f, 0.18f, 0.58f), tableCenter, 1_500_000_000L, planeYWorld = -0.20f)
        val obsTable = listOf(
            TrackedObservation(projectDet(tableVerts, poseA0), poseA0, 640, 480, 35f),
            TrackedObservation(projectDet(tableVerts, poseA1), poseA1, 640, 480, 35f)
        )
        val fittedTable = CuboidGeometry.reconstructWorldCuboid(obsTable)!!
        assertTrue(kotlin.math.abs(fittedTable.first.minOf { it.y } - (-0.20f)) < 0.015f)

        // Case B: Cuboid floating 5 cm above planeY = -0.20m (minY = -0.15f); grounding must NOT pull it down to -0.20m
        val floatCenter = Vec3(0f, -0.05f, 0f)
        val floatVerts = buildRotatedCuboidVertices(floatCenter, 0.28f, 0.20f, 0.08f, yawRad = 0f, pitchRad = 0f)
        val poseB0 = makeLookAtPose(Vec3(-0.18f, 0.15f, 0.55f), floatCenter, 1_000_000_000L, planeYWorld = -0.20f)
        val poseB1 = makeLookAtPose(Vec3(0.20f, 0.18f, 0.58f), floatCenter, 1_500_000_000L, planeYWorld = -0.20f)
        val obsFloat = listOf(
            TrackedObservation(projectDet(floatVerts, poseB0), poseB0, 640, 480, 35f),
            TrackedObservation(projectDet(floatVerts, poseB1), poseB1, 640, 480, 35f)
        )
        val fittedFloat = CuboidGeometry.reconstructWorldCuboid(obsFloat)!!
        assertEquals(-0.15f, fittedFloat.first.minOf { it.y }, 0.01f)
    }

    @Test
    fun jsonExporterBatchCsvHandlesMultipleScansAndQuotedFields() {
        val scan1 = com.boxmeasure.ai.history.ScanEntity(
            id = "s-1",
            timestampMs = 1000L,
            category = "CEREAL_BOX",
            classConfidence = 0.91f,
            lengthCm = 30.0f,
            widthCm = 20.0f,
            heightCm = 8.0f,
            volumeCm3 = 4800.0f,
            volumetricWeightKg = 0.96f,
            actualWeightKg = null,
            billableWeightKg = null,
            measurementMethod = "METHOD_A_ARCORE_MULTIVIEW",
            qualityFlags = "{\"note\":\"line1, comma\"}",
            uncertaintyCm = 0.8f,
            qualityAccepted = true,
            qualityReason = "ACCEPT",
            framesUsed = 3,
            metadataJson = "{}"
        )
        val scan2 = scan1.copy(id = "s-2", category = "BOOK", actualWeightKg = 0.75f, billableWeightKg = 0.96f)
        val batchCsv = com.boxmeasure.ai.export.JsonExporter.toBatchCsv(listOf(scan1, scan2))
        val nonEmptyLines = batchCsv.trimEnd('\n').split('\n')
        assertEquals(3, nonEmptyLines.size)
        assertTrue(nonEmptyLines[0].startsWith("id,timestamp_ms,category"))
        assertTrue(nonEmptyLines[1].contains("CEREAL_BOX") && nonEmptyLines[1].contains("UNKNOWN,UNKNOWN"))
        assertTrue(nonEmptyLines[2].contains("BOOK") && nonEmptyLines[2].contains("0.7500,0.9600"))
    }

    @Test
    fun cameraAnalyzerUnrotateDisplayPointHandlesAllOrientations() {
        val w = 640
        val h = 480
        val p0 = com.boxmeasure.ai.camera.CameraAnalyzer.unrotateDisplayPointToSensor(100f, 200f, w, h, 0)
        assertEquals(100f, p0.first, 1e-3f)
        assertEquals(200f, p0.second, 1e-3f)

        val p180 = com.boxmeasure.ai.camera.CameraAnalyzer.unrotateDisplayPointToSensor(100f, 200f, w, h, 180)
        assertEquals(539f, p180.first, 1.0f)
        assertEquals(279f, p180.second, 1.0f)

        val p270 = com.boxmeasure.ai.camera.CameraAnalyzer.unrotateDisplayPointToSensor(100f, 200f, w, h, 270)
        assertTrue(p270.first in 0f..639f && p270.second in 0f..479f)
    }

    @Test
    fun projectCuboidToDisplayCornersMatchesRotatedDisplayCoordinatesForAllOrientations() {
        val vertsWorld = CuboidGeometry.UNIT_CUBOID_8.map { u ->
            Vec3(u.x * 0.22f, u.y * 0.14f, -0.75f + u.z * 0.06f)
        }
        val pose = identityPose(-0.08f, 0.04f, 0f)
        val sensorW = 640
        val sensorH = 480
        for (rotDeg in listOf(0, 90, 180, 270)) {
            val dispW = if (rotDeg == 90 || rotDeg == 270) sensorH else sensorW
            val dispH = if (rotDeg == 90 || rotDeg == 270) sensorW else sensorH
            val dispCorners = CuboidGeometry.projectCuboidToDisplayCorners(vertsWorld, pose, sensorW, sensorH, rotDeg)
            assertEquals(8, dispCorners.size)
            dispCorners.forEachIndexed { idx, c ->
                val expectedSensor = CuboidGeometry.projectWorldPoint(vertsWorld[idx], pose)!!
                val roundTrip = CameraAnalyzer.unrotateDisplayPointToSensor(c.x, c.y, sensorW, sensorH, rotDeg)
                assertEquals(expectedSensor.x, roundTrip.first, 1e-3f)
                assertEquals(expectedSensor.y, roundTrip.second, 1e-3f)
                assertTrue(c.x in 0f..dispW.toFloat() && c.y in 0f..dispH.toFloat())
            }
        }
    }

    @Test
    fun onDeviceDetectorNmsSuppressesDuplicateAnchorsAndPreservesDistinctBoxes() {
        val raw = Array(31) { FloatArray(3) { 0f } }
        // Anchor 0: CEREAL_BOX conf=0.92 centered at (320, 320) 200x260
        raw[0][0] = 320f; raw[1][0] = 320f; raw[2][0] = 200f; raw[3][0] = 260f; raw[5][0] = 0.92f
        // Anchor 1: overlapping duplicate BOOK/CEREAL box conf=0.78 shifted by 10px (IoU > 0.85 -> suppressed)
        raw[0][1] = 330f; raw[1][1] = 325f; raw[2][1] = 198f; raw[3][1] = 258f; raw[4][1] = 0.78f
        // Anchor 2: spatially distinct BOOK conf=0.65 at (110, 140) 80x90 (IoU == 0 -> preserved)
        raw[0][2] = 110f; raw[1][2] = 140f; raw[2][2] = 80f; raw[3][2] = 90f; raw[4][2] = 0.65f
        for (a in 0 until 3) {
            for (k in 0 until 8) {
                raw[7 + k * 3][a] = raw[0][a] + (k - 4) * 5f
                raw[8 + k * 3][a] = raw[1][a] + (k - 4) * 5f
                raw[9 + k * 3][a] = 0.9f
            }
        }
        val dets = OnDeviceBoxDetector.decodeYoloPoseDetections(raw, origW = 640, origH = 640, minClassConf = 0.35f)
        assertEquals(2, dets.size)
        assertEquals(ObjectCategory.CEREAL_BOX, dets[0].category)
        assertEquals(0.92f, dets[0].classConfidence, 1e-4f)
        assertEquals(ObjectCategory.BOOK, dets[1].category)
        assertEquals(0.65f, dets[1].classConfidence, 1e-4f)
    }

    @Test
    fun rejectedMeasurementProducesEmptyReprojectedWireframeAndJsonRoundTripsPreview() {
        val vertsWorld = CuboidGeometry.UNIT_CUBOID_8.map { u -> Vec3(u.x * 0.24f, u.y * 0.16f, -0.80f + u.z * 0.06f) }
        val p1 = identityPose(-0.01f, 0f, 0f, tsNs = 1_000_000_000L) // < 5cm baseline -> REJECTED
        val p2 = identityPose(+0.01f, 0f, 0f, tsNs = 2_000_000_000L)
        val rejRes = MetricMeasurementEngine().measure(
            listOf(
                TrackedObservation(DetectionResult(ObjectCategory.BOOK, 0.9f, 100f, 100f, 400f, 380f, projectWorldCorners(vertsWorld, p1)), p1, 640, 480, 40f, 480, 640, 90),
                TrackedObservation(DetectionResult(ObjectCategory.BOOK, 0.9f, 100f, 100f, 400f, 380f, projectWorldCorners(vertsWorld, p2)), p2, 640, 480, 40f, 480, 640, 90)
            )
        )
        assertFalse(rejRes.qualityReport.accepted)
        assertEquals(0f, rejRes.lengthCm, 1e-6f)
        assertEquals(0f, rejRes.volumetricWeightKg, 1e-6f)
        assertTrue(rejRes.reprojectedCorners2d.isEmpty())
        assertTrue(JsonExporter.toJson(rejRes).isNotBlank())

        val acceptedStub = rejRes.copy(
            uncertaintyCm = 0.4f,
            qualityReport = rejRes.qualityReport.copy(accepted = true, reason = QualityReason.ACCEPT, uncertaintyCm = 0.4f),
            previewImagePath = "/data/user/0/com.boxmeasure.ai/files/scan_previews/test.jpg",
            previewWidth = 480,
            previewHeight = 640,
            reprojectedCorners2d = projectWorldCorners(vertsWorld, p2)
        )
        val roundTrip = JsonExporter.decodeMeasurementResultOrNull(JsonExporter.toJson(acceptedStub))
        assertNotNull(roundTrip)
        assertEquals(480, roundTrip!!.previewWidth)
        assertEquals(8, roundTrip.reprojectedCorners2d.size)
        assertEquals(acceptedStub.previewImagePath, roundTrip.previewImagePath)
    }

    @Test
    fun singleViewMethodBReconstructsGroundedCuboidAndRejectsMissingPlane() {
        val center = Vec3(0.04f, -0.10f, 0.0f) // box height 20cm resting on planeY = -0.20m
        val vertsWorld = buildRotatedCuboidVertices(center, 0.28f, 0.20f, 0.08f, yawRad = 0.25f, pitchRad = 0f)
        val poseWithPlane = makeLookAtPose(Vec3(0.05f, 0.16f, 0.58f), center, 1_000_000_000L, planeYWorld = -0.20f)
        val det = projectDet(vertsWorld, poseWithPlane)
        val engine = MetricMeasurementEngine()

        val resB = engine.measureSingleView(TrackedObservation(det, poseWithPlane, 640, 480, 40f))
        assertTrue(resB.qualityReport.accepted)
        assertEquals("METHOD_B_SINGLEVIEW_AR_PLANE", resB.measurementMethod)
        assertEquals(28.0f, resB.lengthCm, 2.0f)
        assertEquals(20.0f, resB.widthCm, 2.0f)
        assertEquals(8.0f, resB.heightCm, 2.0f)

        val poseNoPlane = poseWithPlane.copy(planeYWorld = null)
        val rejNoPlane = engine.measureSingleView(TrackedObservation(det, poseNoPlane, 640, 480, 40f))
        assertFalse(rejNoPlane.qualityReport.accepted)
        assertEquals(QualityReason.SCALE_UNAVAILABLE, rejNoPlane.qualityReport.reason)
    }

    @Test
    fun qualityGateRejectsImplausibleDimensionsAndCalibratedTruncationMargin() {
        val gate = QualityGate()
        val pose = identityPose(0f, 0f, 0f)
        assertFalse(gate.checkDimensionBounds(0.3f, 10f, 10f))
        assertFalse(gate.checkDimensionBounds(135f, 20f, 10f))
        assertTrue(gate.checkDimensionBounds(20f, 14f, 3f))

        // Calibrated 0.020 * 480 = 9.6px margin: corners safely at >= 20px are clean interior
        val cleanCorners = listOf(
            Corner2D(0, 140f, 90f, 0.9f),
            Corner2D(1, 150f, 100f, 0.9f),
            Corner2D(2, 480f, 100f, 0.9f),
            Corner2D(3, 480f, 380f, 0.9f),
            Corner2D(4, 150f, 380f, 0.9f),
            Corner2D(5, 170f, 120f, 0.9f),
            Corner2D(6, 460f, 120f, 0.9f),
            Corner2D(7, 460f, 360f, 0.9f)
        )
        val detCleanInterior = DetectionResult(
            ObjectCategory.BOOK, 0.92f, 140f, 90f, 490f, 390f, cleanCorners
        )
        assertFalse(gate.isTruncated(detCleanInterior, 640, 480))
        val rep = gate.evaluate(detCleanInterior, pose, 640, 480, blurScore = 35f, baselineMeters = 0.10f)
        assertTrue(rep.accepted)

        // Corner near edge (y = 9.0 <= 0.020 * 480 = 9.6) triggers truncation cleanly
        val nearEdge = cleanCorners.toMutableList().apply { set(0, Corner2D(0, 140f, 9.0f, 0.9f)) }
        assertTrue(gate.isTruncated(detCleanInterior.copy(corners = nearEdge), 640, 480))

        // Out-of-bounds dimensions trigger INVALID_CUBOID_FIT
        val tinyRep = gate.evaluate(
            detCleanInterior, pose, 640, 480, blurScore = 35f, baselineMeters = 0.10f,
            dimensionsCm = Triple(5f, 5f, 0.3f)
        )
        assertFalse(tinyRep.accepted)
        assertEquals(QualityReason.INVALID_CUBOID_FIT, tinyRep.reason)
    }

    @Test
    fun calibrationF1UndistortSanityAndClassicalF2EdgeGridWorkCleanly() {
        val pose = identityPose(0f, 0f, 0f)
        val sanity = CuboidGeometry.evaluateIntrinsicsSanity(pose, 640, 480)
        assertTrue(sanity.isPlausible)
        assertTrue(sanity.hFovDeg in 40f..90f)

        val calib = CuboidGeometry.CalibrationBenchmarkSummary()
        val centerUndist = CuboidGeometry.undistortPixel(calib.cx, calib.cy, calib.fx, calib.fy, calib.cx, calib.cy, calib.distCoeffs)
        assertEquals(calib.cx, centerUndist.x, 1e-3f)
        assertEquals(calib.cy, centerUndist.y, 1e-3f)

        // Synthetic crisp bright rectangle in center of dark luma grid for F2 classical detector
        val w = 80
        val h = 60
        val luma = IntArray(w * h) { 20 }
        for (y in 12 until 48) {
            for (x in 16 until 64) {
                luma[y * w + x] = 220
            }
        }
        val clsDet = com.boxmeasure.ai.detection.ClassicalBoxDetector.analyzeLumaGrid(
            luma = luma, targetW = w, targetH = h, scaleToOrig = 1f, origW = w, origH = h
        )
        assertTrue(clsDet.detected)
        assertEquals(4, clsDet.corners.size)
        assertTrue((clsDet.bboxRight - clsDet.bboxLeft) >= 40)
    }

    @Test
    fun cameraRotationPointRoundTripMatchesAllOrientations() {
        val sw = 640
        val sh = 480
        val sx = 123.5f
        val sy = 317.25f
        for (rot in listOf(0, 90, 180, 270)) {
            val (dx, dy) = com.boxmeasure.ai.camera.CameraAnalyzer.rotateSensorPointToDisplay(sx, sy, sw, sh, rot)
            val (rx, ry) = com.boxmeasure.ai.camera.CameraAnalyzer.unrotateDisplayPointToSensor(dx, dy, sw, sh, rot)
            assertEquals("rot=$rot x", sx, rx, 1e-4f)
            assertEquals("rot=$rot y", sy, ry, 1e-4f)
        }
        assertEquals(480 to 640, com.boxmeasure.ai.camera.CameraAnalyzer.rotatedDimensions(sw, sh, 90))
        assertEquals(640 to 480, com.boxmeasure.ai.camera.CameraAnalyzer.rotatedDimensions(sw, sh, 180))
    }

    @Test
    fun portraitHandheldWorkflowProducesNonRotated3dAndDisplayCorners() {
        val sw = 640
        val sh = 480
        val rot = 90
        val (dw, dh) = com.boxmeasure.ai.camera.CameraAnalyzer.rotatedDimensions(sw, sh, rot)
        assertEquals(480, dw)
        assertEquals(640, dh)

        // Book resting on AR plane y = -0.35f -> height = 0.06f => centerY = -0.32f
        val vertsWorld = CuboidGeometry.UNIT_CUBOID_8.map { u ->
            Vec3(u.x * 0.24f, -0.32f + u.y * 0.06f, -0.75f + u.z * 0.18f)
        }
        val pitchRad = Math.toRadians(-25.0)
        val cp = kotlin.math.cos(pitchRad).toFloat()
        val sp = kotlin.math.sin(pitchRad).toFloat()
        fun tiltedPose(tx: Float, ty: Float, tz: Float, tsNs: Long): ArFramePose {
            val m = floatArrayOf(
                1f, 0f, 0f, 0f,
                0f, cp, sp, 0f,
                0f, -sp, cp, 0f,
                tx, ty, tz, 1f
            )
            return ArFramePose(
                timestampNs = tsNs,
                isTracking = true,
                cameraPositionWorld = Vec3(tx, ty, tz),
                cameraToWorldMatrix4x4 = m,
                fx = 520f,
                fy = 520f,
                cx = 320f,
                cy = 240f,
                planeYWorld = -0.35f,
                hasMetricScale = true
            )
        }

        val p1 = tiltedPose(-0.09f, 0.0f, 0.0f, 1_000_000_000L)
        val p2 = tiltedPose(+0.09f, 0.0f, 0.0f, 3_000_000_000L)

        fun simulatePortraitDetector(pose: ArFramePose, jitterPx: Float = 0f): Pair<DetectionResult, DetectionResult> {
            val rawSensor = vertsWorld.mapIndexed { idx, v ->
                val pt = CuboidGeometry.projectWorldPoint(v, pose)!!
                val dx = if (idx % 2 == 0) jitterPx else -jitterPx
                val dy = if (idx < 4) -jitterPx * 0.5f else jitterPx * 0.5f
                Corner2D(idx, pt.x + dx, pt.y + dy, 0.88f, false)
            }
            val sensorDetClean = DetectionResult(
                category = ObjectCategory.BOOK,
                classConfidence = 0.89f,
                bboxLeft = rawSensor.minOf { it.x } - 4f,
                bboxTop = rawSensor.minOf { it.y } - 4f,
                bboxRight = rawSensor.maxOf { it.x } + 4f,
                bboxBottom = rawSensor.maxOf { it.y } + 4f,
                corners = rawSensor
            )
            val uprightDispDet = com.boxmeasure.ai.ar.ArCoreManager.rotateSensorDetectionToDisplay(sensorDetClean, sw, sh, rot)
            val recoveredSensor = com.boxmeasure.ai.ar.ArCoreManager.unrotateDetectionToSensor(uprightDispDet, sw, sh, rot)
            return recoveredSensor to uprightDispDet
        }

        val (obs1SensorDet, obs1DispDet) = simulatePortraitDetector(p1)
        val (obs2SensorDet, obs2DispDet) = simulatePortraitDetector(p2, jitterPx = 3.0f)

        val engine = MetricMeasurementEngine(maxObservationSpanNs = 45_000_000_000L)
        val obs1 = TrackedObservation(obs1SensorDet, p1, sw, sh, blurScore = 45f, displayWidth = dw, displayHeight = dh, rotationDeg = rot)
        val obs2 = TrackedObservation(obs2SensorDet, p2, sw, sh, blurScore = 45f, displayWidth = dw, displayHeight = dh, rotationDeg = rot)

        // Single-View Method B returns upright 480x640 display reprojectedCorners2d directly (no extra rotation needed)
        val svRes = engine.measureSingleView(obs1)
        assertTrue("Single-View should accept: ${svRes.qualityReport.reason}", svRes.qualityReport.accepted)
        assertEquals(dw, svRes.previewWidth)
        assertEquals(dh, svRes.previewHeight)
        assertEquals(8, svRes.reprojectedCorners2d.size)
        for (i in 0 until 8) {
            val rp = svRes.reprojectedCorners2d[i]
            val gt = obs1DispDet.corners[i]
            assertTrue("reproj corner $i x=${rp.x} should stay inside [0,$dw]", rp.x in 0f..dw.toFloat())
            assertTrue("reproj corner $i y=${rp.y} should stay inside [0,$dh]", rp.y in 0f..dh.toFloat())
            assertEquals("reproj x corner $i", gt.x, rp.x, 4.0f)
            assertEquals("reproj y corner $i", gt.y, rp.y, 4.0f)
        }

        // Multi-View Method A handles moderate v1 pixel jitter within relaxed uncertainty tolerance and keeps upright display coords
        val mvRes = engine.measure(listOf(obs1, obs2))
        assertTrue("Multi-View should accept: ${mvRes.qualityReport.reason}", mvRes.qualityReport.accepted)
        assertEquals(24.0f, mvRes.lengthCm, 2.0f)
        assertEquals(18.0f, mvRes.widthCm, 2.0f)
        assertEquals(6.0f, mvRes.heightCm, 2.0f)
        assertEquals(dw, mvRes.previewWidth)
        assertEquals(dh, mvRes.previewHeight)
        assertEquals(8, mvRes.reprojectedCorners2d.size)
        for (i in 0 until 8) {
            val rp = mvRes.reprojectedCorners2d[i]
            val gt = obs2DispDet.corners[i]
            assertTrue("MV reproj corner $i x=${rp.x} should stay inside [0,$dw]", rp.x in 0f..dw.toFloat())
            assertTrue("MV reproj corner $i y=${rp.y} should stay inside [0,$dh]", rp.y in 0f..dh.toFloat())
            assertEquals("MV reproj x corner $i", gt.x, rp.x, 8.0f)
            assertEquals("MV reproj y corner $i", gt.y, rp.y, 8.0f)
        }
    }

    @Test
    fun quick3dDepthAndScaleFreeProportionsRecoverCuboidAndMetadata() {
        assertEquals(6, CuboidGeometry.FACES_6.size)
        val sw = 640
        val sh = 480
        // Book of 28 x 20 x 4 cm centered at depth 0.55 m with tilted pose and NO horizontal plane
        val vertsWorld = CuboidGeometry.UNIT_CUBOID_8.map { u ->
            Vec3(u.x * 0.28f, -0.15f + u.y * 0.04f, -0.55f + u.z * 0.20f)
        }
        val pitchRad = Math.toRadians(-16.0)
        val cp = kotlin.math.cos(pitchRad).toFloat()
        val sp = kotlin.math.sin(pitchRad).toFloat()
        val poseNoPlane = ArFramePose(
            timestampNs = 2_000_000_000L,
            isTracking = true,
            cameraPositionWorld = Vec3(0f, 0f, 0f),
            cameraToWorldMatrix4x4 = floatArrayOf(
                1f, 0f, 0f, 0f,
                0f, cp, sp, 0f,
                0f, -sp, cp, 0f,
                0f, 0f, 0f, 1f
            ),
            fx = 520f,
            fy = 520f,
            cx = 320f,
            cy = 240f,
            planeYWorld = null,
            hasMetricScale = true
        )
        val corners = vertsWorld.mapIndexed { idx, v ->
            val pt = CuboidGeometry.projectWorldPoint(v, poseNoPlane)!!
            Corner2D(idx, pt.x, pt.y, 0.90f, false)
        }
        val det = DetectionResult(
            category = ObjectCategory.BOOK,
            classConfidence = 0.91f,
            bboxLeft = corners.minOf { it.x },
            bboxTop = corners.minOf { it.y },
            bboxRight = corners.maxOf { it.x },
            bboxBottom = corners.maxOf { it.y },
            corners = corners
        )

        // Verify DepthFrameSnapshot median filter ignores zero/invalid margins
        val dw = 160
        val dh = 120
        val depthMm = ShortArray(dw * dh) { 0 }
        for (y in 10 until dh - 10) {
            for (x in 10 until dw - 10) {
                depthMm[y * dw + x] = 550.toShort()
            }
        }
        val depthSnap = com.boxmeasure.ai.ar.DepthFrameSnapshot(depthMm, dw, dh)
        val sampledM = depthSnap.sampleMedianMeters(det.bboxLeft, det.bboxTop, det.bboxRight, det.bboxBottom, sw, sh)
        assertNotNull(sampledM)
        assertEquals(0.55f, sampledM!!, 0.01f)

        val engine = MetricMeasurementEngine()
        val obs = TrackedObservation(det, poseNoPlane, sw, sh, blurScore = 40f, displayWidth = 480, displayHeight = 640, rotationDeg = 90)
        val depthRes = engine.measureQuick3d(obs, sampledM)
        assertTrue(depthRes.qualityReport.accepted)
        assertEquals("ARCORE_DEPTH_API", depthRes.scaleSource)
        assertEquals(8, depthRes.visibleCornersCount)
        assertEquals(8, depthRes.reprojectedCorners2d.size)
        assertTrue(depthRes.lengthCm in 18f..38f)
        assertTrue(depthRes.widthCm in 12f..28f)

        // Verify fallback without depth returns SCALE_UNCERTAIN with finite proportions
        val ratioRes = engine.measureQuick3d(obs, depthHintMeters = null)
        assertTrue(ratioRes.qualityReport.accepted)
        assertEquals("SCALE_UNCERTAIN", ratioRes.scaleSource)
        assertTrue(ratioRes.lengthCm > ratioRes.widthCm)
        assertTrue(ratioRes.widthCm >= ratioRes.heightCm)
    }

    @Test
    fun offlineVideoProcessorEvaluatesPositiveAndNegativeKeyframes() {
        val timestamps = com.boxmeasure.ai.video.OfflineVideoProcessor.buildSampleTimestampsMs(4000L, targetSamples = 8)
        assertEquals(8, timestamps.size)
        assertTrue(timestamps.zipWithNext().all { (a, b) -> b > a })

        val w = 640
        val h = 480
        // Sharp high-contrast pattern vs uniform blurry pattern
        val sharpLuma = IntArray(w * h) { idx -> if (((idx % w) / 4 + (idx / w) / 4) % 2 == 0) 230 else 30 }
        val flatLuma = IntArray(w * h) { 128 }
        assertTrue(com.boxmeasure.ai.video.OfflineVideoProcessor.computeLumaSharpness(sharpLuma, w, h) > 20f)
        assertEquals(0f, com.boxmeasure.ai.video.OfflineVideoProcessor.computeLumaSharpness(flatLuma, w, h), 0.01f)

        // Synthetic 24 x 16 x 6 cm book projected through scaled video intrinsics
        val videoPose = com.boxmeasure.ai.video.OfflineVideoProcessor.buildScaledVideoPose(w, h, 1_000_000_000L)
        val rotRad = Math.toRadians(22.0)
        val cr = kotlin.math.cos(rotRad).toFloat()
        val sr = kotlin.math.sin(rotRad).toFloat()
        val vertsWorld = CuboidGeometry.UNIT_CUBOID_8.map { u ->
            val sx = u.x * 0.24f
            val sy = u.y * 0.16f
            val sz = u.z * 0.06f
            Vec3(
                sx * cr - sz * sr,
                sy * cr - sz * sr * 0.5f,
                -0.55f + sx * sr + sz * cr
            )
        }
        val corners = vertsWorld.mapIndexed { idx, v ->
            val pt = CuboidGeometry.projectWorldPoint(v, videoPose)!!
            Corner2D(idx, pt.x, pt.y, 0.92f, false)
        }
        val bookDet = DetectionResult(
            category = ObjectCategory.BOOK,
            classConfidence = 0.93f,
            bboxLeft = corners.minOf { it.x },
            bboxTop = corners.minOf { it.y },
            bboxRight = corners.maxOf { it.x },
            bboxBottom = corners.maxOf { it.y },
            corners = corners
        )

        val f0 = com.boxmeasure.ai.video.OfflineVideoProcessor.evaluateVideoFrame(0, 300L, w, h, 85f, 18L, bookDet)
        val f1 = com.boxmeasure.ai.video.OfflineVideoProcessor.evaluateVideoFrame(1, 900L, w, h, 92f, 19L, bookDet)
        val f2Blurry = com.boxmeasure.ai.video.OfflineVideoProcessor.evaluateVideoFrame(2, 1500L, w, h, 2.0f, 18L, bookDet)
        assertTrue(f0.qualityReport.accepted)
        assertTrue(f1.qualityReport.accepted)
        assertFalse(f2Blurry.qualityReport.accepted)
        assertEquals(com.boxmeasure.ai.common.QualityReason.FRAME_TOO_BLURRY, f2Blurry.qualityReport.reason)

        val report = com.boxmeasure.ai.video.OfflineVideoProcessor.summarizeVideoFrames(
            sourceLabel = "test_book_viva.MOV",
            durationMs = 2000L,
            videoWidth = w,
            videoHeight = h,
            evaluated = listOf(f0, f1, f2Blurry)
        )
        assertTrue(report.isAccepted)
        assertEquals(2, report.acceptedCount)
        assertEquals(1, report.rejectedCount)
        assertEquals(ObjectCategory.BOOK, report.dominantCategory)
        assertNotNull(report.bestResult)
        assertEquals(com.boxmeasure.ai.video.OfflineVideoProcessor.VIDEO_SCALE_SOURCE, report.bestResult!!.scaleSource)
        assertEquals(8, report.bestResult!!.reprojectedCorners2d.size)

        // Negative test video containing OTHER_OBJECT must be rejected
        val otherDet = bookDet.copy(category = ObjectCategory.OTHER_OBJECT)
        val neg0 = com.boxmeasure.ai.video.OfflineVideoProcessor.evaluateVideoFrame(0, 300L, w, h, 90f, 18L, otherDet)
        val negReport = com.boxmeasure.ai.video.OfflineVideoProcessor.summarizeVideoFrames(
            sourceLabel = "test_shoe_neg.MOV",
            durationMs = 1500L,
            videoWidth = w,
            videoHeight = h,
            evaluated = listOf(neg0)
        )
        assertFalse(negReport.isAccepted)
        assertEquals(0, negReport.acceptedCount)
        assertNull(negReport.bestResult)
        assertEquals(com.boxmeasure.ai.common.QualityReason.UNSUPPORTED_OBJECT, negReport.failureCounts.first().first)

        // Verify bundled presets integrity and asset names
        val presets = com.boxmeasure.ai.video.OfflineVideoProcessor.bundledPresets
        assertTrue(presets.size >= 4)
        assertEquals(presets.size, presets.map { it.id }.toSet().size)
        assertTrue(presets.any { !it.isNegativeControl && it.badgeText == "BOOK" })
        assertTrue(presets.any { !it.isNegativeControl && it.badgeText == "CEREAL_BOX" })
        assertTrue(presets.any { it.isNegativeControl })

        // Verify in-plane 45-degree rolled box converges with low reprojection RMS via rzDeg seed sweep
        val rollRad = Math.toRadians(45.0)
        val cz = kotlin.math.cos(rollRad).toFloat()
        val sz = kotlin.math.sin(rollRad).toFloat()
        val rolledVerts = CuboidGeometry.UNIT_CUBOID_8.map { u ->
            val sx = u.x * 0.24f
            val sy = u.y * 0.16f
            val szv = u.z * 0.05f
            Vec3(
                sx * cz - sy * sz,
                sx * sz + sy * cz,
                -0.55f + szv
            )
        }
        val rolledCorners = rolledVerts.mapIndexed { idx, v ->
            val pt = CuboidGeometry.projectWorldPoint(v, videoPose)!!
            Corner2D(idx, pt.x, pt.y, 0.94f, false)
        }
        val rolledDet = DetectionResult(
            category = ObjectCategory.CEREAL_BOX,
            classConfidence = 0.95f,
            bboxLeft = rolledCorners.minOf { it.x },
            bboxTop = rolledCorners.minOf { it.y },
            bboxRight = rolledCorners.maxOf { it.x },
            bboxBottom = rolledCorners.maxOf { it.y },
            corners = rolledCorners
        )
        val rolledEval = com.boxmeasure.ai.video.OfflineVideoProcessor.evaluateVideoFrame(1, 500L, w, h, 95f, 17L, rolledDet)
        assertTrue(rolledEval.qualityReport.accepted)
        assertNotNull(rolledEval.fitResult)
        assertTrue("Expected low RMS for 45-deg rolled cuboid", rolledEval.fitResult!!.reprojectionRmsPx < 10f)
    }

    @Test
    fun appSettingsConfigureQualityGateBaselineBlurAndDivisor() {
        val strictSettings = com.boxmeasure.ai.common.AppSettings(
            volumetricDivisor = 4000f,
            minBlurScore = 20.0f,
            minBaselineCm = 10.0f,
            minClassConfidence = 0.70f,
            preferredCaptureMode = "METHOD_A",
            autoSaveHistory = true,
            showLiveClassicalF2 = true
        )
        val gate = strictSettings.toQualityGate()
        val w = 640
        val h = 480
        val videoPose = com.boxmeasure.ai.video.OfflineVideoProcessor.buildScaledVideoPose(w, h, 1_000_000_000L)
        val vertsWorld = CuboidGeometry.UNIT_CUBOID_8.map { u ->
            Vec3(u.x * 0.24f, u.y * 0.16f, -0.55f + u.z * 0.06f)
        }
        val corners = vertsWorld.mapIndexed { idx, v ->
            val pt = CuboidGeometry.projectWorldPoint(v, videoPose)!!
            Corner2D(idx, pt.x, pt.y, 0.90f, false)
        }
        val det = DetectionResult(
            category = ObjectCategory.BOOK,
            classConfidence = 0.85f,
            bboxLeft = corners.minOf { it.x },
            bboxTop = corners.minOf { it.y },
            bboxRight = corners.maxOf { it.x },
            bboxBottom = corners.maxOf { it.y },
            corners = corners
        )

        // Blur 14 passes default (8.0) but fails custom strict threshold (20.0)
        val strictEval = com.boxmeasure.ai.video.OfflineVideoProcessor.evaluateVideoFrame(
            0, 200L, w, h, blurScore = 14f, latencyMs = 15L, detection = det, qualityGate = gate
        )
        assertFalse(strictEval.qualityReport.accepted)
        assertEquals(com.boxmeasure.ai.common.QualityReason.FRAME_TOO_BLURRY, strictEval.qualityReport.reason)

        // Sharp frame with custom divisor 4000 calculates F5 volumetric weight accurately
        val sharpEval = com.boxmeasure.ai.video.OfflineVideoProcessor.evaluateVideoFrame(
            1, 400L, w, h, blurScore = 40f, latencyMs = 15L, detection = det, qualityGate = gate
        )
        assertTrue(sharpEval.qualityReport.accepted)
        val rep = com.boxmeasure.ai.video.OfflineVideoProcessor.summarizeVideoFrames(
            "custom_div_test.mp4", 1000L, w, h, listOf(sharpEval), volumetricDivisor = 4000f
        )
        assertNotNull(rep.bestResult)
        assertEquals(rep.bestResult!!.volumeCm3 / 4000f, rep.bestResult!!.volumetricWeightKg, 1e-3f)
    }
}
