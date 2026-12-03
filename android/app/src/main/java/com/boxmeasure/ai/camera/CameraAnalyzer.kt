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
    val timestampNs: Long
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
        fun analyzeMediaImage(image: Image, timestampNs: Long): AnalyzedFrame? {
            val blurScore = computeYPlaneSharpness(image)
            val bmp = yuv420ToBitmapDirect(image) ?: return null
            return AnalyzedFrame(
                bitmap = bmp,
                width = bmp.width,
                height = bmp.height,
                blurScore = blurScore,
                timestampNs = timestampNs
            )
        }

        fun computeYPlaneSharpness(image: Image): Float {
            val yPlane = image.planes.firstOrNull() ?: return 0f
            val buf = yPlane.buffer
            val stride = yPlane.rowStride
            val w = image.width
            val h = image.height
            if (w < 4 || h < 4) return 0f

            var sum = 0.0
            var sumSq = 0.0
            var count = 0
            val step = 4
            for (y in step until h - step step step) {
                for (x in step until w - step step step) {
                    val c = buf.get(y * stride + x).toInt() and 0xFF
                    val l = buf.get(y * stride + x - 1).toInt() and 0xFF
                    val r = buf.get(y * stride + x + 1).toInt() and 0xFF
                    val u = buf.get((y - 1) * stride + x).toInt() and 0xFF
                    val d = buf.get((y + 1) * stride + x).toInt() and 0xFF
                    val lap = (l + r + u + d - 4 * c).toDouble()
                    sum += lap
                    sumSq += lap * lap
                    count++
                }
            }
            if (count == 0) return 0f
            val mean = sum / count
            return abs((sumSq / count) - (mean * mean)).toFloat()
        }

        /**
         * Direct YUV_420_888 -> ARGB_8888 conversion without any JPEG compression/decode round-trip.
         * Supports arbitrary rowStride and pixelStride across Android hardware decoders/cameras.
         */
        fun yuv420ToBitmapDirect(image: Image): Bitmap? {
            if (image.planes.size < 3) return null
            val width = image.width
            val height = image.height
            if (width <= 0 || height <= 0) return null

            val yPlane = image.planes[0]
            val uPlane = image.planes[1]
            val vPlane = image.planes[2]

            val yBuf = yPlane.buffer
            val uBuf = uPlane.buffer
            val vBuf = vPlane.buffer

            val yRowStride = yPlane.rowStride
            val uvRowStride = uPlane.rowStride
            val uvPixelStride = uPlane.pixelStride

            val argb = IntArray(width * height)
            var outIdx = 0

            for (y in 0 until height) {
                val yRowOffset = y * yRowStride
                val uvRowOffset = (y shr 1) * uvRowStride
                for (x in 0 until width) {
                    val yVal = (yBuf.get(yRowOffset + x).toInt() and 0xFF) - 16
                    val uvOffset = uvRowOffset + (x shr 1) * uvPixelStride
                    val uVal = (uBuf.get(uvOffset).toInt() and 0xFF) - 128
                    val vVal = (vBuf.get(uvOffset).toInt() and 0xFF) - 128

                    val y1192 = 1192 * (if (yVal < 0) 0 else yVal)
                    var r = (y1192 + 1634 * vVal) shr 10
                    var g = (y1192 - 833 * vVal - 400 * uVal) shr 10
                    var b = (y1192 + 2066 * uVal) shr 10

                    if (r < 0) r = 0 else if (r > 255) r = 255
                    if (g < 0) g = 0 else if (g > 255) g = 255
                    if (b < 0) b = 0 else if (b > 255) b = 255

                    argb[outIdx++] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
                }
            }

            val bmp = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
            bmp.setPixels(argb, 0, width, 0, 0, width, height)
            return bmp
        }
    }
}
