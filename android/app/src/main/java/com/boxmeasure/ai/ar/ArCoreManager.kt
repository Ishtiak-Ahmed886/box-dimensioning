package com.boxmeasure.ai.ar

import android.content.Context
import com.boxmeasure.ai.camera.AnalyzedFrame
import com.boxmeasure.ai.camera.CameraAnalyzer
import com.boxmeasure.ai.common.ArFramePose
import com.boxmeasure.ai.common.Vec3
import com.google.ar.core.ArCoreApk
import com.google.ar.core.Config
import com.google.ar.core.Frame
import com.google.ar.core.Plane
import com.google.ar.core.Session
import com.google.ar.core.TrackingState

sealed class ArSupportStatus {
    data object SupportedInstalled : ArSupportStatus()
    data object SupportedNeedsInstall : ArSupportStatus()
    data class Unsupported(val reason: String) : ArSupportStatus()
}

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

    fun checkCompatibility(): ArSupportStatus {
        return when (val availability = ArCoreApk.getInstance().checkAvailability(context)) {
            ArCoreApk.Availability.SUPPORTED_INSTALLED -> ArSupportStatus.SupportedInstalled
            ArCoreApk.Availability.SUPPORTED_APK_TOO_OLD,
            ArCoreApk.Availability.SUPPORTED_NOT_INSTALLED -> ArSupportStatus.SupportedNeedsInstall
            else -> ArSupportStatus.Unsupported("ARCore unsupported on this device ($availability)")
        }
    }

    @Synchronized
    fun initializeSession(cameraTextureId: Int): Result<Session> = runCatching {
        val s = session ?: Session(context).also { created ->
            val cfg = Config(created).apply {
                planeFindingMode = Config.PlaneFindingMode.HORIZONTAL
                updateMode = Config.UpdateMode.LATEST_CAMERA_IMAGE
                focusMode = Config.FocusMode.AUTO
            }
            created.configure(cfg)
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

    fun acquirePoseAndFrame(frame: Frame): Pair<ArFramePose, AnalyzedFrame?> {
        val pose = extractPose(frame)
        var analyzed: AnalyzedFrame? = null
        var mediaImage: android.media.Image? = null
        try {
            mediaImage = frame.acquireCameraImage()
            analyzed = CameraAnalyzer.analyzeMediaImage(mediaImage, frame.timestamp)
        } catch (_: Exception) {
            analyzed = null
        } finally {
            mediaImage?.close()
        }
        return pose to analyzed
    }

    fun extractPose(frame: Frame): ArFramePose {
        val cam = frame.camera
        val isTracking = isResumed && cam.trackingState == TrackingState.TRACKING
        val pose = cam.displayOrientedPose
        val matrix = FloatArray(16)
        pose.toMatrix(matrix, 0)

        val intrinsics = cam.imageIntrinsics
        val focal = intrinsics.focalLength
        val principal = intrinsics.principalPoint

        val horizPlaneY = session
            ?.getAllTrackables(Plane::class.java)
            ?.firstOrNull { it.type == Plane.Type.HORIZONTAL_UPWARD_FACING && it.trackingState == TrackingState.TRACKING }
            ?.centerPose
            ?.ty()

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
            hasMetricScale = isTracking // ARCore VIO provides metric world scale whenever TrackingState == TRACKING
        )
    }
}
