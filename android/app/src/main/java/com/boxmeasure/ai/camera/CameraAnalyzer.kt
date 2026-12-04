package com.boxmeasure.ai.camera

import android.graphics.Bitmap
import android.media.Image
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import kotlin.math.abs

data class AnalyzedFrame(
    val bitmap: Bitmap,
    val width: Int,
    val height: Int,
    val blurScore: Float,
    val timestampNs: Long,
    val sensorWidth: Int = width,
    val sensorHeight: Int = height,
    val rotationDeg: Int = 0
)

/**
 * Lightweight YUV_420_888 byte snapshot copied quickly off ARCore MediaImage so the
 * GL render thread closes the hardware Image immediately while YUV->ARGB conversion
 * and sharpness estimation execute asynchronously on the inference worker thread.
 */
data class YuvFrameSnapshot(
    val yBytes: ByteArray,
    val uBytes: ByteArray,
    val vBytes: ByteArray,
    val yRowStride: Int,
    val uRowStride: Int,
    val vRowStride: Int,
    val uPixelStride: Int,
    val vPixelStride: Int,
    val width: Int,
    val height: Int,
    val timestampNs: Long,
    val rotationDeg: Int
)

class CameraAnalyzer(
    private val minIntervalMs: Long = 100L,
    private val onFrame: (AnalyzedFrame) -> Unit
) : ImageAnalysis.Analyzer {

    @Volatile
    private var lastProcessedMs: Long = 0L

    @androidx.annotation.OptIn(androidx.camera.core.ExperimentalGetImage::class)
    override fun analyze(imageProxy: ImageProxy) {
        try {
            val now = System.currentTimeMillis()
            if (now - lastProcessedMs < minIntervalMs) return
            lastProcessedMs = now

            val mediaImage = imageProxy.image ?: return
            val analyzed = analyzeMediaImage(mediaImage, imageProxy.imageInfo.timestamp) ?: return
            onFrame(analyzed)
        } finally {
            imageProxy.close()
        }
    }

    companion object {
        private var pooledArgb: IntArray? = null
        private var pooledBitmap: Bitmap? = null

        @Synchronized
        private fun obtainArgbBuffer(size: Int): IntArray {
            val existing = pooledArgb
            if (existing != null && existing.size == size) return existing
            return IntArray(size).also { pooledArgb = it }
        }

        @Synchronized
        private fun obtainBitmap(width: Int, height: Int): Bitmap {
            val existing = pooledBitmap
            if (existing != null && !existing.isRecycled && existing.width == width && existing.height == height) {
                return existing
            }
            return Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888).also { pooledBitmap = it }
        }

        fun rotateSensorPointToDisplay(
            xSensor: Float,
            ySensor: Float,
            sensorW: Int,
            sensorH: Int,
            rotationDeg: Int
        ): Pair<Float, Float> {
            return when (((rotationDeg % 360) + 360) % 360) {
                90 -> (sensorH - 1f - ySensor) to xSensor
                180 -> (sensorW - 1f - xSensor) to (sensorH - 1f - ySensor)
                270 -> ySensor to (sensorW - 1f - xSensor)
                else -> xSensor to ySensor
            }
        }

        fun unrotateDisplayPointToSensor(
            xDisplay: Float,
            yDisplay: Float,
            sensorW: Int,
            sensorH: Int,
            rotationDeg: Int
        ): Pair<Float, Float> {
            return when (((rotationDeg % 360) + 360) % 360) {
                90 -> yDisplay to (sensorH - 1f - xDisplay)
                180 -> (sensorW - 1f - xDisplay) to (sensorH - 1f - yDisplay)
                270 -> (sensorW - 1f - yDisplay) to xDisplay
                else -> xDisplay to yDisplay
            }
        }

        /** Returns upright `(displayWidth, displayHeight)` after applying [rotationDeg] clockwise. */
        fun rotatedDimensions(sensorW: Int, sensorH: Int, rotationDeg: Int): Pair<Int, Int> {
            val normRot = ((rotationDeg % 360) + 360) % 360
            return if (normRot == 90 || normRot == 270) sensorH to sensorW else sensorW to sensorH
        }

        fun copyYuvSnapshot(image: Image, timestampNs: Long, rotationDeg: Int = 0): YuvFrameSnapshot? {
            if (image.planes.size < 3) return null
            val w = image.width
            val h = image.height
            if (w <= 0 || h <= 0) return null
            val yPlane = image.planes[0]
            val uPlane = image.planes[1]
            val vPlane = image.planes[2]
            val yBuf = yPlane.buffer.duplicate().apply { rewind() }
            val uBuf = uPlane.buffer.duplicate().apply { rewind() }
            val vBuf = vPlane.buffer.duplicate().apply { rewind() }
            val yBytes = ByteArray(yBuf.remaining()).also { yBuf.get(it) }
            val uBytes = ByteArray(uBuf.remaining()).also { uBuf.get(it) }
            val vBytes = ByteArray(vBuf.remaining()).also { vBuf.get(it) }
            return YuvFrameSnapshot(
                yBytes = yBytes,
                uBytes = uBytes,
                vBytes = vBytes,
                yRowStride = yPlane.rowStride,
                uRowStride = uPlane.rowStride,
                vRowStride = vPlane.rowStride,
                uPixelStride = uPlane.pixelStride,
                vPixelStride = vPlane.pixelStride,
                width = w,
                height = h,
                timestampNs = timestampNs,
                rotationDeg = ((rotationDeg % 360) + 360) % 360
            )
        }

        fun analyzeYuvSnapshot(snap: YuvFrameSnapshot): AnalyzedFrame? {
            val blurScore = computeYPlaneSharpness(snap.yBytes, snap.yRowStride, snap.width, snap.height)
            val bmp = yuvSnapshotToBitmapDirect(snap) ?: return null
            return AnalyzedFrame(
                bitmap = bmp,
                width = bmp.width,
                height = bmp.height,
                blurScore = blurScore,
                timestampNs = snap.timestampNs,
                sensorWidth = snap.width,
                sensorHeight = snap.height,
                rotationDeg = snap.rotationDeg
            )
        }

        fun analyzeMediaImage(image: Image, timestampNs: Long, rotationDeg: Int = 0): AnalyzedFrame? {
            val snap = copyYuvSnapshot(image, timestampNs, rotationDeg) ?: return null
            return analyzeYuvSnapshot(snap)
        }

        fun computeYPlaneSharpness(image: Image): Float {
            val snap = copyYuvSnapshot(image, 0L, 0) ?: return 0f
            return computeYPlaneSharpness(snap.yBytes, snap.yRowStride, snap.width, snap.height)
        }

        fun computeYPlaneSharpness(yBytes: ByteArray, stride: Int, w: Int, h: Int): Float {
            return computeRoiSharpness(yBytes, stride, w, h, 0, 0, w, h)
        }

        fun computeRoiSharpness(
            yBytes: ByteArray,
            stride: Int,
            w: Int,
            h: Int,
            roiLeft: Int,
            roiTop: Int,
            roiRight: Int,
            roiBottom: Int
        ): Float {
            if (w < 4 || h < 4 || stride < w || yBytes.isEmpty()) return 0f

            val x1 = roiLeft.coerceIn(0, w - 4)
            val y1 = roiTop.coerceIn(0, h - 4)
            val x2 = roiRight.coerceIn(x1 + 4, w)
            val y2 = roiBottom.coerceIn(y1 + 4, h)
            val useFull = (x2 - x1) < 16 || (y2 - y1) < 16
            val startX = if (useFull) 2 else maxOf(2, x1)
            val endX = if (useFull) w - 2 else minOf(w - 2, x2)
            val startY = if (useFull) 2 else maxOf(2, y1)
            val endY = if (useFull) h - 2 else minOf(h - 2, y2)

            var sum = 0.0
            var sumSq = 0.0
            var count = 0
            val step = if ((endX - startX) > 200) 4 else 2
            var y = startY
            while (y < endY) {
                val rowOff = y * stride
                if ((y + 1) * stride + endX >= yBytes.size) break
                var x = startX
                while (x < endX) {
                    val c = yBytes[rowOff + x].toInt() and 0xFF
                    val l = yBytes[rowOff + x - 1].toInt() and 0xFF
                    val r = yBytes[rowOff + x + 1].toInt() and 0xFF
                    val u = yBytes[(y - 1) * stride + x].toInt() and 0xFF
                    val d = yBytes[(y + 1) * stride + x].toInt() and 0xFF
                    val lap = (l + r + u + d - 4 * c).toDouble()
                    sum += lap
                    sumSq += lap * lap
                    count++
                    x += step
                }
                y += step
            }
            if (count == 0) return 0f
            val mean = sum / count
            return abs((sumSq / count) - (mean * mean)).toFloat()
        }

        fun yuv420ToBitmapDirect(image: Image, rotationDeg: Int = 0): Bitmap? {
            val snap = copyYuvSnapshot(image, 0L, rotationDeg) ?: return null
            return yuvSnapshotToBitmapDirect(snap)
        }

        /**
         * Direct YUV_420_888 snapshot -> upright ARGB_8888 conversion without JPEG round-trip or per-frame heap churn.
         * Supports distinct U/V row/pixel strides and 0/90/180/270 clockwise display rotation.
         */
        fun yuvSnapshotToBitmapDirect(snap: YuvFrameSnapshot, reusePooled: Boolean = true): Bitmap? {
            val width = snap.width
            val height = snap.height
            if (width <= 0 || height <= 0 || snap.yBytes.isEmpty() || snap.uBytes.isEmpty() || snap.vBytes.isEmpty()) {
                return null
            }

            val normRot = ((snap.rotationDeg % 360) + 360) % 360
            val outW = if (normRot == 90 || normRot == 270) height else width
            val outH = if (normRot == 90 || normRot == 270) width else height

            val yLast = snap.yBytes.size - 1
            val uLast = snap.uBytes.size - 1
            val vLast = snap.vBytes.size - 1
            val argb = if (reusePooled) obtainArgbBuffer(width * height) else IntArray(width * height)

            for (y in 0 until height) {
                val yRowOffset = y * snap.yRowStride
                val uRowOffset = (y shr 1) * snap.uRowStride
                val vRowOffset = (y shr 1) * snap.vRowStride
                for (x in 0 until width) {
                    val yVal = (snap.yBytes[(yRowOffset + x).coerceIn(0, yLast)].toInt() and 0xFF) - 16
                    val uOff = (uRowOffset + (x shr 1) * snap.uPixelStride).coerceIn(0, uLast)
                    val vOff = (vRowOffset + (x shr 1) * snap.vPixelStride).coerceIn(0, vLast)
                    val uVal = (snap.uBytes[uOff].toInt() and 0xFF) - 128
                    val vVal = (snap.vBytes[vOff].toInt() and 0xFF) - 128

                    val y1192 = 1192 * (if (yVal < 0) 0 else yVal)
                    var r = (y1192 + 1634 * vVal) shr 10
                    var g = (y1192 - 833 * vVal - 400 * uVal) shr 10
                    var b = (y1192 + 2066 * uVal) shr 10

                    if (r < 0) r = 0 else if (r > 255) r = 255
                    if (g < 0) g = 0 else if (g > 255) g = 255
                    if (b < 0) b = 0 else if (b > 255) b = 255

                    val outIdx = when (normRot) {
                        90 -> x * outW + (height - 1 - y)
                        180 -> (height - 1 - y) * outW + (width - 1 - x)
                        270 -> (width - 1 - x) * outW + y
                        else -> y * outW + x
                    }
                    argb[outIdx] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
                }
            }

            val bmp = if (reusePooled) obtainBitmap(outW, outH) else Bitmap.createBitmap(outW, outH, Bitmap.Config.ARGB_8888)
            bmp.setPixels(argb, 0, outW, 0, 0, outW, outH)
            return bmp
        }
    }
}
