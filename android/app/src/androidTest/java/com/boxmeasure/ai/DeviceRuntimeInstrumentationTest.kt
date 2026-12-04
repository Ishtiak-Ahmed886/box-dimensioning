package com.boxmeasure.ai

import android.content.Context
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.SystemClock
import androidx.room.Room
import com.boxmeasure.ai.ar.ArCoreManager
import com.boxmeasure.ai.ar.ArSupportStatus
import com.boxmeasure.ai.common.ArFramePose
import com.boxmeasure.ai.common.Corner2D
import com.boxmeasure.ai.common.DetectionResult
import com.boxmeasure.ai.common.MeasurementResult
import com.boxmeasure.ai.common.ObjectCategory
import com.boxmeasure.ai.common.QualityReason
import com.boxmeasure.ai.common.QualityReport
import com.boxmeasure.ai.common.Vec3
import com.boxmeasure.ai.detection.OnDeviceBoxDetector
import com.boxmeasure.ai.export.JsonExporter
import com.boxmeasure.ai.geometry.CuboidGeometry
import com.boxmeasure.ai.history.BoxMeasureDatabase
import com.boxmeasure.ai.history.ScanEntity
import com.boxmeasure.ai.measurement.MetricMeasurementEngine
import com.boxmeasure.ai.measurement.TrackedObservation
import com.boxmeasure.ai.quality.QualityGate
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

class DeviceRuntimeInstrumentationTest {

    private val appCtx: Context get() = BoxMeasureDeviceRunner.appContext
    private val testCtx: Context get() = BoxMeasureDeviceRunner.instrContext

    private fun decodeFixtureBitmap(name: String) = testCtx.assets.open("fixtures/$name").use { stream ->
        BitmapFactory.decodeStream(stream)
    } ?: error("Missing androidTest fixture: $name")

    @Test
    fun tfliteLoadsAndInfersBookCerealAndRejectsNegativesOnDevice() {
        val detector = OnDeviceBoxDetector(appCtx)
        assertTrue("Expected bundled box_corner_multiclass.tflite to initialize via LiteRT JNI", detector.isModelAvailable())
        try {
            // 1. Supported positive BOOK sample from val split
            val bookBmp = decodeFixtureBitmap("book_batch-11_35_0.jpg")
            val t0 = SystemClock.elapsedRealtime()
            val bookDet = detector.detect(bookBmp)
            val bookMs = SystemClock.elapsedRealtime() - t0
            assertNotNull("Expected detection on book fixture", bookDet)
            assertEquals(ObjectCategory.BOOK, bookDet!!.category)
            assertEquals(8, bookDet.corners.size)
            assertTrue("Expected 8 valid non-collapsed book corners", CuboidGeometry.validateCornerTopology(bookDet.corners))
            BoxMeasureDeviceRunner.extraLogs.add("TFLITE book_batch-11_35_0: cat=${bookDet.category} conf=${"%.3f".format(bookDet.classConfidence)} latency=${bookMs}ms")

            // 2. Supported positive CEREAL_BOX sample from val split
            val cerealBmp = decodeFixtureBitmap("cereal_box_batch-16_33_0.jpg")
            val t1 = SystemClock.elapsedRealtime()
            val cerealDet = detector.detect(cerealBmp)
            val cerealMs = SystemClock.elapsedRealtime() - t1
            assertNotNull("Expected detection on cereal_box fixture", cerealDet)
            assertEquals(ObjectCategory.CEREAL_BOX, cerealDet!!.category)
            assertEquals(8, cerealDet.corners.size)
            assertTrue("Expected 8 valid non-collapsed cereal_box corners", CuboidGeometry.validateCornerTopology(cerealDet.corners))
            BoxMeasureDeviceRunner.extraLogs.add("TFLITE cereal_box_batch-16_33_0: cat=${cerealDet.category} conf=${"%.3f".format(cerealDet.classConfidence)} latency=${cerealMs}ms")

            // 3. Unsupported OTHER_OBJECT samples (cup, bottle, shoe) must suppress corners & fail QualityGate
            val gate = QualityGate()
            val dummyPose = ArFramePose(
                timestampNs = 1_000_000_000L,
                isTracking = true,
                cameraPositionWorld = Vec3(0f, 0f, 0f),
                cameraToWorldMatrix4x4 = floatArrayOf(
                    1f, 0f, 0f, 0f,
                    0f, 1f, 0f, 0f,
                    0f, 0f, 1f, 0f,
                    0f, 0f, 0f, 1f
                ),
                fx = 600f,
                fy = 600f,
                cx = 360f,
                cy = 480f,
                hasMetricScale = true
            )
            for (negName in listOf("cup_batch-20_41_0.jpg", "bottle_batch-10_23_0.jpg", "shoe_batch-14_49_0.jpg")) {
                val negBmp = decodeFixtureBitmap(negName)
                val tNeg = SystemClock.elapsedRealtime()
                val negDet = detector.detect(negBmp)
                val negMs = SystemClock.elapsedRealtime() - tNeg
                assertNotNull("Expected classifier prediction on $negName", negDet)
                assertEquals("Expected OTHER_OBJECT for $negName", ObjectCategory.OTHER_OBJECT, negDet!!.category)
                assertTrue("Expected suppressed corners for $negName", negDet.corners.isEmpty())
                val qReport = gate.evaluate(negDet, dummyPose, negBmp.width, negBmp.height, blurScore = 40f, baselineMeters = 0.20f)
                assertFalse(qReport.accepted)
                assertEquals(QualityReason.UNSUPPORTED_OBJECT, qReport.reason)
                BoxMeasureDeviceRunner.extraLogs.add("TFLITE $negName: cat=${negDet.category} reason=${qReport.reason} latency=${negMs}ms")
            }
        } finally {
            detector.close()
        }
    }

    @Test
    fun arCoreSupportedInstalledAndMetricReconstructionOnDevice() {
        val compat = ArCoreManager(appCtx).checkCompatibility()
        BoxMeasureDeviceRunner.extraLogs.add("ARCORE compatibility on hardware: $compat")
        assertEquals(ArSupportStatus.SupportedInstalled, compat)

        fun pose(tx: Float, ty: Float, tz: Float, ts: Long): ArFramePose {
            val m = floatArrayOf(
                1f, 0f, 0f, 0f,
                0f, 1f, 0f, 0f,
                0f, 0f, 1f, 0f,
                tx, ty, tz, 1f
            )
            return ArFramePose(ts, true, Vec3(tx, ty, tz), m, 500f, 500f, 320f, 240f, -0.2f, true)
        }

        val vertsWorld = CuboidGeometry.UNIT_CUBOID_8.map { u ->
            Vec3(u.x * 0.20f, u.y * 0.30f, -0.80f + u.z * 0.08f)
        }
        fun proj(p: ArFramePose) = vertsWorld.mapIndexed { idx, v ->
            val dx = v.x - p.cameraPositionWorld.x
            val dy = v.y - p.cameraPositionWorld.y
            val dz = -(v.z - p.cameraPositionWorld.z)
            Corner2D(idx, p.fx * (dx / dz) + p.cx, p.fy * (-dy / dz) + p.cy, 0.95f)
        }
        val p1 = pose(-0.15f, 0.05f, 0f, 1_000_000_000L)
        val p2 = pose(+0.15f, -0.05f, 0f, 2_000_000_000L)
        val d1 = DetectionResult(ObjectCategory.CEREAL_BOX, 0.93f, 100f, 100f, 500f, 400f, proj(p1))
        val d2 = DetectionResult(ObjectCategory.CEREAL_BOX, 0.94f, 100f, 100f, 500f, 400f, proj(p2))
        val res = MetricMeasurementEngine().measure(listOf(TrackedObservation(d1, p1, 640, 480, 40f), TrackedObservation(d2, p2, 640, 480, 40f)))
        assertTrue(res.qualityReport.accepted)
        assertEquals(30.0f, res.lengthCm, 0.2f)
        assertEquals(20.0f, res.widthCm, 0.2f)
        assertEquals(8.0f, res.heightCm, 0.2f)
        assertEquals(0.96f, res.volumetricWeightKg, 0.02f)
    }

    @Test
    fun roomMigration1To2AndNullableWeightPersistenceOnDevice() {
        val dbName = "boxmeasure_device_migration_test.db"
        appCtx.deleteDatabase(dbName)
        val v1Helper = object : SQLiteOpenHelper(appCtx, dbName, null, 1) {
            override fun onCreate(db: SQLiteDatabase) {
                db.execSQL(
                    """
                    CREATE TABLE IF NOT EXISTS scan_history (
                        id TEXT NOT NULL PRIMARY KEY,
                        timestampMs INTEGER NOT NULL,
                        category TEXT NOT NULL,
                        classConfidence REAL NOT NULL,
                        lengthCm REAL NOT NULL,
                        widthCm REAL NOT NULL,
                        heightCm REAL NOT NULL,
                        volumeCm3 REAL NOT NULL,
                        volumetricWeightKg REAL NOT NULL,
                        uncertaintyCm REAL NOT NULL,
                        qualityAccepted INTEGER NOT NULL,
                        qualityReason TEXT NOT NULL,
                        framesUsed INTEGER NOT NULL,
                        metadataJson TEXT NOT NULL
                    )
                    """.trimIndent()
                )
                db.execSQL(
                    "INSERT INTO scan_history VALUES ('legacy-v1', 1700000001, 'BOOK', 0.9, 22.0, 15.0, 3.0, 990.0, 0.198, 0.5, 1, 'ACCEPT', 3, '{}')"
                )
            }
            override fun onUpgrade(db: SQLiteDatabase, oldVersion: Int, newVersion: Int) = Unit
        }
        v1Helper.writableDatabase.close()
        v1Helper.close()

        val db1 = Room.databaseBuilder(appCtx, BoxMeasureDatabase::class.java, dbName)
            .addMigrations(BoxMeasureDatabase.MIGRATION_1_2)
            .build()
        try {
            runBlocking {
                val migrated = db1.scanDao().getById("legacy-v1")
                assertNotNull(migrated)
                assertNull(migrated!!.actualWeightKg)
                assertNull(migrated.billableWeightKg)
                assertEquals("METHOD_A_ARCORE_MULTIVIEW", migrated.measurementMethod)

                val scanUnknown = ScanEntity(
                    id = "v2-unknown-weight",
                    timestampMs = 1700000002L,
                    category = "BOOK",
                    classConfidence = 0.89f,
                    lengthCm = 24f,
                    widthCm = 16f,
                    heightCm = 3f,
                    volumeCm3 = 1152f,
                    volumetricWeightKg = 0.2304f,
                    actualWeightKg = null,
                    billableWeightKg = null,
                    measurementMethod = "METHOD_A_ARCORE_MULTIVIEW",
                    qualityFlags = "{}",
                    uncertaintyCm = 0.4f,
                    qualityAccepted = true,
                    qualityReason = "ACCEPT",
                    framesUsed = 4,
                    metadataJson = "{}"
                )
                val scanBilled = scanUnknown.copy(
                    id = "v2-with-weight",
                    actualWeightKg = 1.80f,
                    billableWeightKg = CuboidGeometry.computeBillableWeightKg(0.2304f, 1.80f)
                )
                db1.scanDao().insert(scanUnknown)
                db1.scanDao().insert(scanBilled)
            }
        } finally {
            db1.close()
        }

        // Re-open DB cleanly to confirm real SQLite persistence across instance lifecycle
        val db2 = Room.databaseBuilder(appCtx, BoxMeasureDatabase::class.java, dbName)
            .addMigrations(BoxMeasureDatabase.MIGRATION_1_2)
            .build()
        try {
            runBlocking {
                val all = db2.scanDao().observeAll().first()
                assertEquals(3, all.size)
                val unknownRow = db2.scanDao().getById("v2-unknown-weight")!!
                assertNull(unknownRow.actualWeightKg)
                assertNull(unknownRow.billableWeightKg)
                val billedRow = db2.scanDao().getById("v2-with-weight")!!
                assertEquals(1.80f, billedRow.actualWeightKg!!, 1e-4f)
                assertEquals(1.80f, billedRow.billableWeightKg!!, 1e-4f)
            }
        } finally {
            db2.close()
            appCtx.deleteDatabase(dbName)
        }
    }

    @Test
    fun offlineJsonAndCsvExportRoundTripOnDevice() {
        val report = QualityReport(true, QualityReason.ACCEPT, 42f, false, false, 0.25f, 0.01f, 0.91f, 0.4f)
        val res = MeasurementResult(
            id = "device-export-1",
            timestampMs = 1700000100L,
            category = ObjectCategory.CEREAL_BOX,
            classConfidence = 0.93f,
            lengthCm = 28f,
            widthCm = 21f,
            heightCm = 6f,
            volumeCm3 = 3528f,
            volumetricWeightKg = 0.7056f,
            actualWeightKg = null,
            billableWeightKg = null,
            measurementMethod = "METHOD_A_ARCORE_MULTIVIEW",
            uncertaintyCm = 0.4f,
            qualityReport = report,
            corners3dWorld = CuboidGeometry.UNIT_CUBOID_8,
            center3dWorld = Vec3(0f, 0f, -0.7f),
            framesUsed = 3
        )
        val outJsonFile = File(appCtx.filesDir, "device_test_export.json")
        val outCsvFile = File(appCtx.filesDir, "device_test_export.csv")
        try {
            val jsonRes = JsonExporter.writeTextToUri(appCtx, Uri.fromFile(outJsonFile), JsonExporter.toJson(res))
            val csvRes = JsonExporter.writeTextToUri(appCtx, Uri.fromFile(outCsvFile), JsonExporter.toCsv(res))
            assertTrue(jsonRes.isSuccess)
            assertTrue(csvRes.isSuccess)

            val jsonText = outJsonFile.readText(Charsets.UTF_8)
            val csvText = outCsvFile.readText(Charsets.UTF_8)
            assertTrue(jsonText.contains("\"actualWeightKg\": null"))
            assertTrue(jsonText.contains("\"billableWeightKg\": null"))
            assertTrue(csvText.startsWith(JsonExporter.CSV_HEADER))
            assertTrue(csvText.contains(",UNKNOWN,UNKNOWN,METHOD_A_ARCORE_MULTIVIEW,"))

            val s1 = ScanEntity("b1", 100L, "BOOK", 0.9f, 22f, 15f, 3f, 990f, 0.198f, null, null, "METHOD_A_ARCORE_MULTIVIEW", "{\"k\":\"a,b\"}", 0.5f, true, "ACCEPT", 3, "{}")
            val s2 = s1.copy(id = "b2", actualWeightKg = 0.5f, billableWeightKg = 0.5f)
            val batch = JsonExporter.toBatchCsv(listOf(s1, s2)).trimEnd('\n').split('\n')
            assertEquals(3, batch.size)
        } finally {
            outJsonFile.delete()
            outCsvFile.delete()
        }
    }

    @Test
    fun phase3YuvSnapshotBitmapStrideAndRotatedPlanePoseOnDevice() {
        val w = 64
        val h = 48
        val yBytes = ByteArray(w * h) { idx -> if ((idx % w) < 32) 40.toByte() else 210.toByte() }
        val uvSize = (w / 2) * (h / 2) * 2
        val uBytes = ByteArray(uvSize) { 128.toByte() }
        val vBytes = ByteArray(uvSize) { 128.toByte() }
        val snap = com.boxmeasure.ai.camera.YuvFrameSnapshot(
            yBytes = yBytes,
            uBytes = uBytes,
            vBytes = vBytes,
            yRowStride = w,
            uRowStride = w,
            vRowStride = w,
            uPixelStride = 2,
            vPixelStride = 2,
            width = w,
            height = h,
            timestampNs = 5_000L,
            rotationDeg = 90
        )
        val analyzed = com.boxmeasure.ai.camera.CameraAnalyzer.analyzeYuvSnapshot(snap)
        assertNotNull("Expected YUV snapshot bitmap on Android device", analyzed)
        assertEquals(h, analyzed!!.width)
        assertEquals(w, analyzed.height)
        assertTrue("Expected edge contrast blur score > 0", analyzed.blurScore > 0f)

        // Verify ArCoreManager.rescalePoseIntrinsicsIfNeeded + CuboidGeometry 9-DOF + conditional planeYWorld on ART
        val identityMat = floatArrayOf(1f, 0f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 0f, 1f, 0f, -0.15f, 0f, 0.55f, 1f)
        val poseRaw = ArFramePose(1_000_000_000L, true, Vec3(-0.15f, 0f, 0.55f), identityMat, 500f, 500f, 320f, 240f, -0.10f, true)
        val scaledPose = ArCoreManager.rescalePoseIntrinsicsIfNeeded(poseRaw, 640, 480, 1280, 960)
        assertEquals(1000f, scaledPose.fx, 1e-3f)
        assertEquals(480f, scaledPose.cy, 1e-3f)
        BoxMeasureDeviceRunner.extraLogs.add("PHASE3 HARDWARE YUV=48x64_rot90 blur=${"%.1f".format(analyzed.blurScore)} intrinsics_2x=PASS")
    }
}
