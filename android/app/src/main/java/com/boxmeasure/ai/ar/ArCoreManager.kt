package com.boxmeasure.ai.ar

import android.content.Context
import com.boxmeasure.ai.camera.AnalyzedFrame
import com.boxmeasure.ai.camera.CameraAnalyzer
import com.boxmeasure.ai.camera.YuvFrameSnapshot
import com.boxmeasure.ai.common.ArFramePose
import com.boxmeasure.ai.common.Corner2D
import com.boxmeasure.ai.common.DetectionResult
import com.boxmeasure.ai.common.Vec3
import com.google.ar.core.ArCoreApk
import com.google.ar.core.Config
import com.google.ar.core.Coordinates2d
import com.google.ar.core.DepthPoint
import com.google.ar.core.Frame
import com.google.ar.core.Plane
import com.google.ar.core.Point
import com.google.ar.core.Session
import com.google.ar.core.TrackingState
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

sealed class ArSupportStatus {
    data object SupportedInstalled : ArSupportStatus()
    data object SupportedNeedsInstall : ArSupportStatus()
    data class Unsupported(val reason: String) : ArSupportStatus()
}

data class SensorToViewTransform(
    val originX: Float,
    val originY: Float,
    val axisXx: Float,
    val axisXy: Float,
    val axisYx: Float,
    val axisYy: Float,
    val sensorWidth: Int,
    val sensorHeight: Int,
    val viewWidth: Int,
    val viewHeight: Int
) {
    fun mapSensorPoint(xSensor: Float, ySensor: Float): Pair<Float, Float> {
        val nx = xSensor / max(1, sensorWidth).toFloat()
        val ny = ySensor / max(1, sensorHeight).toFloat()
        return (originX + nx * axisXx + ny * axisYx) to (originY + nx * axisXy + ny * axisYy)
    }

    companion object {
        fun identity(w: Int, h: Int): SensorToViewTransform = SensorToViewTransform(
            originX = 0f,
            originY = 0f,
            axisXx = w.toFloat(),
            axisXy = 0f,
            axisYx = 0f,
            axisYy = h.toFloat(),
            sensorWidth = w,
            sensorHeight = h,
            viewWidth = w,
            viewHeight = h
        )
    }
}

data class AcquiredArFrame(
    val pose: ArFramePose,
    val analyzed: AnalyzedFrame,
    val viewTransform: SensorToViewTransform
)

data class DepthFrameSnapshot(
    val depthMm: ShortArray,
    val width: Int,
    val height: Int
) {
    /** Computes robust median depth in meters over the inner 50% of [bboxLeft..bboxRight, bboxTop..bboxBottom]. */
    fun sampleMedianMeters(
        bboxLeft: Float,
        bboxTop: Float,
        bboxRight: Float,
        bboxBottom: Float,
        sensorWidth: Int,
        sensorHeight: Int
    ): Float? {
        if (width <= 0 || height <= 0 || sensorWidth <= 0 || sensorHeight <= 0 || depthMm.isEmpty()) {
            return null
        }
        val bw = (bboxRight - bboxLeft).coerceAtLeast(1f)
        val bh = (bboxBottom - bboxTop).coerceAtLeast(1f)
        val u0 = ((bboxLeft + bw * 0.25f) / sensorWidth.toFloat()).coerceIn(0.02f, 0.96f)
        val u1 = ((bboxLeft + bw * 0.75f) / sensorWidth.toFloat()).coerceIn(u0 + 0.02f, 0.98f)
        val v0 = ((bboxTop + bh * 0.25f) / sensorHeight.toFloat()).coerceIn(0.02f, 0.96f)
        val v1 = ((bboxTop + bh * 0.75f) / sensorHeight.toFloat()).coerceIn(v0 + 0.02f, 0.98f)

        val samples = FloatArray(49)
        var count = 0
        for (iy in 0 until 7) {
            val v = v0 + (v1 - v0) * (iy / 6f)
            val py = (v * (height - 1)).toInt().coerceIn(0, height - 1)
            val rowOff = py * width
            for (ix in 0 until 7) {
                val u = u0 + (u1 - u0) * (ix / 6f)
                val px = (u * (width - 1)).toInt().coerceIn(0, width - 1)
                val mm = depthMm[rowOff + px].toInt() and 0xFFFF
                if (mm in 100..5000) {
                    samples[count++] = mm / 1000f
                }
            }
        }
        if (count < 3) return null
        samples.sort(0, count)
        return samples[count / 2]
    }
}

data class AcquiredRawArFrame(
    val pose: ArFramePose,
    val yuvSnapshot: YuvFrameSnapshot,
    val viewTransform: SensorToViewTransform,
    val depthSnapshot: DepthFrameSnapshot? = null,
    val hitDepthMeters: Float? = null
)

/**
 * Manages ARCore session lifecycle, display geometry, and synchronized frame/pose extraction.
 * Metric scale is valid when ARCore visual-inertial odometry is in TrackingState.TRACKING
 * and the session is actively resumed (plane detection is tracked separately as an optional anchor).
 */
class ArCoreManager(private val context: Context) {

    @Volatile
    private var session: Session? = null

    @Volatile
    private var isResumed: Boolean = false

    private var lastTextureId: Int = -1
    @Volatile
    private var viewportWidth: Int = 0
    @Volatile
    private var viewportHeight: Int = 0

    fun checkCompatibility(): ArSupportStatus {
        return when (val availability = ArCoreApk.getInstance().checkAvailability(context)) {
            ArCoreApk.Availability.SUPPORTED_INSTALLED -> ArSupportStatus.SupportedInstalled
            ArCoreApk.Availability.SUPPORTED_APK_TOO_OLD,
            ArCoreApk.Availability.SUPPORTED_NOT_INSTALLED -> ArSupportStatus.SupportedNeedsInstall
            else -> ArSupportStatus.Unsupported("ARCore unsupported on this device ($availability)")
        }
    }

    @Volatile
    var isDepthSupported: Boolean = false
        private set

    @Volatile
    var isTorchEnabled: Boolean = false
        private set

    @Synchronized
    private fun buildConfig(s: Session): Config {
        return Config(s).apply {
            planeFindingMode = Config.PlaneFindingMode.HORIZONTAL
            updateMode = Config.UpdateMode.LATEST_CAMERA_IMAGE
            focusMode = Config.FocusMode.AUTO
            if (isDepthSupported) {
                depthMode = Config.DepthMode.AUTOMATIC
            }
            runCatching {
                flashMode = if (isTorchEnabled) Config.FlashMode.TORCH else Config.FlashMode.OFF
            }
        }
    }

    @Synchronized
    fun setTorchEnabled(enabled: Boolean): Boolean {
        isTorchEnabled = enabled
        val s = session ?: return false
        return runCatching {
            s.configure(buildConfig(s))
            isTorchEnabled
        }.getOrElse {
            isTorchEnabled = false
            false
        }
    }

    @Synchronized
    fun initializeSession(cameraTextureId: Int): Result<Session> = runCatching {
        val s = session ?: Session(context).also { created ->
            isDepthSupported = runCatching {
                created.isDepthModeSupported(Config.DepthMode.AUTOMATIC)
            }.getOrDefault(false)
            created.configure(buildConfig(created))
            session = created
        }
        if (cameraTextureId > 0 && cameraTextureId != lastTextureId) {
            s.setCameraTextureName(cameraTextureId)
            lastTextureId = cameraTextureId
        }
        s
    }

    @Synchronized
    fun setDisplayGeometry(displayRotation: Int, width: Int, height: Int) {
        if (width > 0 && height > 0) {
            viewportWidth = width
            viewportHeight = height
            session?.setDisplayGeometry(displayRotation, width, height)
        }
    }

    @Synchronized
    fun resume(): Result<Unit> = runCatching {
        val s = session ?: return@runCatching
        if (!isResumed) {
            s.resume()
            isResumed = true
        }
    }

    @Synchronized
    fun pause() {
        if (isResumed) {
            session?.pause()
            isResumed = false
        }
    }

    @Synchronized
    fun close() {
        if (isResumed) {
            try {
                session?.pause()
            } catch (_: Exception) {
            }
            isResumed = false
        }
        session?.close()
        session = null
        lastTextureId = -1
    }

    fun updateFrame(): Frame? {
        val s = session ?: return null
        if (!isResumed) return null
        return try {
            s.update()
        } catch (_: Exception) {
            null
        }
    }

    fun computeSensorToDisplayRotationDeg(frame: Frame): Int {
        return try {
            val viewAxis = FloatArray(4)
            frame.transformCoordinates2d(
                Coordinates2d.IMAGE_NORMALIZED,
                floatArrayOf(0f, 0f, 1f, 0f),
                Coordinates2d.VIEW,
                viewAxis
            )
            val dx = viewAxis[2] - viewAxis[0]
            val dy = viewAxis[3] - viewAxis[1]
            if (abs(dx) >= abs(dy)) {
                if (dx >= 0f) 0 else 180
            } else {
                if (dy >= 0f) 90 else 270
            }
        } catch (_: Exception) {
            0
        }
    }

    fun acquirePoseAndRawFrame(frame: Frame): AcquiredRawArFrame? {
        val rawPose = extractPose(frame)
        var snapshot: YuvFrameSnapshot? = null
        var depthSnapshot: DepthFrameSnapshot? = null
        var hitDepthMeters: Float? = rawPose.depthCenterMeters
        var pose = rawPose
        var viewTransform = SensorToViewTransform.identity(viewportWidth.coerceAtLeast(1), viewportHeight.coerceAtLeast(1))
        var mediaImage: android.media.Image? = null
        try {
            mediaImage = frame.acquireCameraImage()
            val rotDeg = computeSensorToDisplayRotationDeg(frame)
            val sensorW = mediaImage.width
            val sensorH = mediaImage.height
            val intrinsicDims = frame.camera.imageIntrinsics.imageDimensions
            val intW = if (intrinsicDims.size >= 2) intrinsicDims[0] else sensorW
            val intH = if (intrinsicDims.size >= 2) intrinsicDims[1] else sensorH
            pose = rescalePoseIntrinsicsIfNeeded(rawPose, intW, intH, sensorW, sensorH)

            snapshot = CameraAnalyzer.copyYuvSnapshot(mediaImage, frame.timestamp, rotDeg)
            if (isDepthSupported) {
                var depthImg: android.media.Image? = null
                try {
                    depthImg = frame.acquireDepthImage16Bits()
                    val dw = depthImg.width
                    val dh = depthImg.height
                    val plane = depthImg.planes.firstOrNull()
                    if (plane != null && dw > 0 && dh > 0) {
                        val buf = plane.buffer.duplicate().order(ByteOrder.LITTLE_ENDIAN)
                        val rowStride = plane.rowStride
                        val pixStride = plane.pixelStride.coerceAtLeast(2)
                        val shorts = ShortArray(dw * dh)
                        val cap = buf.limit()
                        for (y in 0 until dh) {
                            val rowOff = y * rowStride
                            val dstRow = y * dw
                            for (x in 0 until dw) {
                                val pos = rowOff + x * pixStride
                                if (pos + 1 < cap) {
                                    shorts[dstRow + x] = buf.getShort(pos)
                                }
                            }
                        }
                        depthSnapshot = DepthFrameSnapshot(shorts, dw, dh)
                        val centerDepth = depthSnapshot.sampleMedianMeters(
                            bboxLeft = sensorW * 0.25f,
                            bboxTop = sensorH * 0.25f,
                            bboxRight = sensorW * 0.75f,
                            bboxBottom = sensorH * 0.75f,
                            sensorWidth = sensorW,
                            sensorHeight = sensorH
                        )
                        if (centerDepth != null) {
                            hitDepthMeters = centerDepth
                            pose = pose.copy(
                                depthCenterMeters = centerDepth,
                                depthMethodTag = "ARCore Depth API"
                            )
                        }
                    }
                } catch (_: Exception) {
                    // Depth map not yet ready on early frames; fallback gracefully
                } finally {
                    depthImg?.close()
                }
            }
            if (snapshot != null && viewportWidth > 0 && viewportHeight > 0) {
                val srcPts = floatArrayOf(0f, 0f, sensorW.toFloat(), 0f, 0f, sensorH.toFloat())
                val dstPts = FloatArray(6)
                frame.transformCoordinates2d(Coordinates2d.IMAGE_PIXELS, srcPts, Coordinates2d.VIEW, dstPts)
                viewTransform = SensorToViewTransform(
                    originX = dstPts[0],
                    originY = dstPts[1],
                    axisXx = dstPts[2] - dstPts[0],
                    axisXy = dstPts[3] - dstPts[1],
                    axisYx = dstPts[4] - dstPts[0],
                    axisYy = dstPts[5] - dstPts[1],
                    sensorWidth = sensorW,
                    sensorHeight = sensorH,
                    viewWidth = viewportWidth,
                    viewHeight = viewportHeight
                )
            } else if (snapshot != null) {
                viewTransform = SensorToViewTransform.identity(sensorW, sensorH)
            }
        } catch (_: Exception) {
            snapshot = null
        } finally {
            mediaImage?.close()
        }
        val validSnapshot = snapshot ?: return null
        return AcquiredRawArFrame(
            pose = pose,
            yuvSnapshot = validSnapshot,
            viewTransform = viewTransform,
            depthSnapshot = depthSnapshot,
            hitDepthMeters = hitDepthMeters
        )
    }

    fun acquirePoseAndFrame(frame: Frame): AcquiredArFrame? {
        val raw = acquirePoseAndRawFrame(frame) ?: return null
        val analyzed = CameraAnalyzer.analyzeYuvSnapshot(raw.yuvSnapshot) ?: return null
        return AcquiredArFrame(pose = raw.pose, analyzed = analyzed, viewTransform = raw.viewTransform)
    }

    fun extractPose(frame: Frame): ArFramePose {
        val cam = frame.camera
        val isTracking = isResumed && cam.trackingState == TrackingState.TRACKING
        // cam.pose (physical sensor camera frame) matches cam.imageIntrinsics and acquireCameraImage() pixels
        val pose = cam.pose
        val matrix = FloatArray(16)
        pose.toMatrix(matrix, 0)

        val intrinsics = cam.imageIntrinsics
        val focal = intrinsics.focalLength
        val principal = intrinsics.principalPoint

        val horizPlanes = session
            ?.getAllTrackables(Plane::class.java)
            ?.filter {
                it.type == Plane.Type.HORIZONTAL_UPWARD_FACING &&
                    it.trackingState == TrackingState.TRACKING &&
                    it.subsumedBy == null
            }
            .orEmpty()

        var hitDepth: Float? = null
        val hitPlaneY = if (viewportWidth > 0 && viewportHeight > 0) {
            try {
                val hits = frame.hitTest(viewportWidth * 0.5f, viewportHeight * 0.5f)
                hitDepth = hits.firstOrNull { hit ->
                    val t = hit.trackable
                    hit.distance in 0.10f..5.0f && (t is DepthPoint || t is Point || t is Plane)
                }?.distance
                if (horizPlanes.isNotEmpty()) {
                    hits.firstNotNullOfOrNull { hit ->
                        val p = hit.trackable as? Plane ?: return@firstNotNullOfOrNull null
                        if (p.type == Plane.Type.HORIZONTAL_UPWARD_FACING &&
                            p.trackingState == TrackingState.TRACKING &&
                            p.subsumedBy == null
                        ) {
                            hit.hitPose.ty()
                        } else {
                            null
                        }
                    }
                } else {
                    null
                }
            } catch (_: Exception) {
                null
            }
        } else {
            null
        }

        val horizPlaneY = hitPlaneY
            ?: horizPlanes
                .filter { it.centerPose.ty() <= pose.ty() - 0.04f }
                .maxByOrNull { it.centerPose.ty() }
                ?.centerPose
                ?.ty()
            ?: horizPlanes.firstOrNull()?.centerPose?.ty()

        return ArFramePose(
            timestampNs = frame.timestamp,
            isTracking = isTracking,
            cameraPositionWorld = Vec3(pose.tx(), pose.ty(), pose.tz()),
            cameraToWorldMatrix4x4 = matrix,
            fx = focal[0],
            fy = focal[1],
            cx = principal[0],
            cy = principal[1],
            planeYWorld = horizPlaneY,
            hasMetricScale = isTracking, // ARCore VIO provides metric world scale whenever TrackingState == TRACKING
            depthCenterMeters = hitDepth,
            depthMethodTag = if (hitDepth != null) "ARCore Point/Plane Hit" else null
        )
    }

    companion object {
        /** Rescales intrinsics when CPU image resolution differs from ARCore imageIntrinsics.imageDimensions. */
        fun rescalePoseIntrinsicsIfNeeded(
            pose: ArFramePose,
            intrinsicsWidth: Int,
            intrinsicsHeight: Int,
            imageWidth: Int,
            imageHeight: Int
        ): ArFramePose {
            if (intrinsicsWidth <= 0 || intrinsicsHeight <= 0 || imageWidth <= 0 || imageHeight <= 0) {
                return pose
            }
            if (intrinsicsWidth == imageWidth && intrinsicsHeight == imageHeight) {
                return pose
            }
            val sx = imageWidth.toFloat() / intrinsicsWidth.toFloat()
            val sy = imageHeight.toFloat() / intrinsicsHeight.toFloat()
            return pose.copy(
                fx = pose.fx * sx,
                fy = pose.fy * sy,
                cx = pose.cx * sx,
                cy = pose.cy * sy
            )
        }

        /** Transforms a DetectionResult from upright display-rotated detector pixels back into CPU IMAGE_PIXELS. */
        fun unrotateDetectionToSensor(
            det: DetectionResult,
            sensorWidth: Int,
            sensorHeight: Int,
            rotationDeg: Int
        ): DetectionResult {
            val normRot = ((rotationDeg % 360) + 360) % 360
            if (normRot == 0) return det
            val (lx0, ly0) = CameraAnalyzer.unrotateDisplayPointToSensor(det.bboxLeft, det.bboxTop, sensorWidth, sensorHeight, normRot)
            val (rx0, ry0) = CameraAnalyzer.unrotateDisplayPointToSensor(det.bboxRight, det.bboxBottom, sensorWidth, sensorHeight, normRot)
            val sensorCorners = det.corners.map { c ->
                val (sx, sy) = CameraAnalyzer.unrotateDisplayPointToSensor(c.x, c.y, sensorWidth, sensorHeight, normRot)
                c.copy(x = sx, y = sy)
            }
            return det.copy(
                bboxLeft = min(lx0, rx0),
                bboxTop = min(ly0, ry0),
                bboxRight = max(lx0, rx0),
                bboxBottom = max(ly0, ry0),
                corners = sensorCorners
            )
        }

        /** Maps a sensor-space DetectionResult onto exact GLSurfaceView pixels via ARCore IMAGE_PIXELS -> VIEW transform. */
        fun mapSensorDetectionToView(
            sensorDet: DetectionResult,
            viewTransform: SensorToViewTransform
        ): DetectionResult {
            val (lx0, ly0) = viewTransform.mapSensorPoint(sensorDet.bboxLeft, sensorDet.bboxTop)
            val (rx0, ry0) = viewTransform.mapSensorPoint(sensorDet.bboxRight, sensorDet.bboxBottom)
            val viewCorners = sensorDet.corners.map { c ->
                val (vx, vy) = viewTransform.mapSensorPoint(c.x, c.y)
                c.copy(x = vx, y = vy)
            }
            return sensorDet.copy(
                bboxLeft = min(lx0, rx0),
                bboxTop = min(ly0, ry0),
                bboxRight = max(lx0, rx0),
                bboxBottom = max(ly0, ry0),
                corners = viewCorners
            )
        }

        /** Maps a sensor-space DetectionResult onto upright display bitmap pixels matching [CameraAnalyzer.yuvSnapshotToBitmapDirect]. */
        fun rotateSensorDetectionToDisplay(
            sensorDet: DetectionResult,
            sensorWidth: Int,
            sensorHeight: Int,
            rotationDeg: Int
        ): DetectionResult {
            val normRot = ((rotationDeg % 360) + 360) % 360
            if (normRot == 0) return sensorDet
            val (lx0, ly0) = CameraAnalyzer.rotateSensorPointToDisplay(sensorDet.bboxLeft, sensorDet.bboxTop, sensorWidth, sensorHeight, normRot)
            val (rx0, ry0) = CameraAnalyzer.rotateSensorPointToDisplay(sensorDet.bboxRight, sensorDet.bboxBottom, sensorWidth, sensorHeight, normRot)
            val dispCorners = rotateCornersSensorToDisplay(sensorDet.corners, sensorWidth, sensorHeight, normRot)
            return sensorDet.copy(
                bboxLeft = min(lx0, rx0),
                bboxTop = min(ly0, ry0),
                bboxRight = max(lx0, rx0),
                bboxBottom = max(ly0, ry0),
                corners = dispCorners
            )
        }

        /** Rotates sensor-space 2D cuboid corners into upright display pixels matching [CameraAnalyzer.yuvSnapshotToBitmapDirect]. */
        fun rotateCornersSensorToDisplay(
            corners: List<Corner2D>,
            sensorWidth: Int,
            sensorHeight: Int,
            rotationDeg: Int
        ): List<Corner2D> {
            val normRot = ((rotationDeg % 360) + 360) % 360
            if (normRot == 0) return corners
            return corners.map { c ->
                val (dx, dy) = CameraAnalyzer.rotateSensorPointToDisplay(c.x, c.y, sensorWidth, sensorHeight, normRot)
                c.copy(x = dx, y = dy)
            }
        }
    }
}
