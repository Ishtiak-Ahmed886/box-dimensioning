package com.boxmeasure.ai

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
}
