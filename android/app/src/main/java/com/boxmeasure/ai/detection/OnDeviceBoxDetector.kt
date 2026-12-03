package com.boxmeasure.ai.detection

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.RectF
import com.boxmeasure.ai.common.Corner2D
import com.boxmeasure.ai.common.DetectionResult
import com.boxmeasure.ai.common.ObjectCategory
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import kotlin.math.max
import kotlin.math.min

/**
 * On-device LiteRT / TensorFlow Lite multi-class YOLOv8-Pose detector.
 * Expected model classes: 0 = BOOK, 1 = CEREAL_BOX, 2 = OTHER_OBJECT.
 * Expected keypoints: 8 cuboid corners (x, y, conf).
 */
class OnDeviceBoxDetector(
    private val context: Context,
    private val modelAssetName: String = "box_corner_multiclass.tflite",
    private val inputSize: Int = 640,
    private val minClassConf: Float = 0.35f
) {
    private var interpreter: Interpreter? = null
    private var loadAttempted: Boolean = false
    private var letterboxBitmap: Bitmap? = null
    private var letterboxCanvas: Canvas? = null
    private val dstRect = RectF()
    private val pixelBuffer = IntArray(inputSize * inputSize)
    private val inputBuffer: ByteBuffer =
        ByteBuffer.allocateDirect(4 * inputSize * inputSize * 3).order(ByteOrder.nativeOrder())
    private var outputBuffer: Array<Array<FloatArray>>? = null
    private var outputShapeCache: IntArray = intArrayOf()

    fun isModelAvailable(): Boolean {
        if (interpreter != null) return true
        if (loadAttempted) return false
        loadAttempted = true
        return try {
            val buffer = loadModelFile(modelAssetName)
            val opts = Interpreter.Options().apply { setNumThreads(4) }
            interpreter = Interpreter(buffer, opts)
            true
        } catch (_: Exception) {
            false
        }
    }

    @Synchronized
    fun detect(bitmap: Bitmap): DetectionResult? {
        val interp = interpreter ?: if (isModelAvailable()) interpreter else null
        if (interp == null) return null

        val input = preprocessBitmap(bitmap)
        val outShape = interp.getOutputTensor(0).shape() // [1, 31, N] or [1, N, 31]
        val output = if (outputBuffer != null && outputShapeCache.contentEquals(outShape)) {
            outputBuffer!!
        } else {
            val allocated = Array(outShape[0]) { Array(outShape[1]) { FloatArray(outShape[2]) } }
            outputShapeCache = outShape.copyOf()
            outputBuffer = allocated
            allocated
        }
        interp.run(input, output)

        return decodeYoloPoseTensor(output[0], bitmap.width, bitmap.height, inputSize, minClassConf)
    }

    private fun preprocessBitmap(bitmap: Bitmap): ByteBuffer {
        val lb = computeLetterboxParams(bitmap.width, bitmap.height, inputSize)

        val targetBitmap = letterboxBitmap ?: Bitmap.createBitmap(inputSize, inputSize, Bitmap.Config.ARGB_8888).also {
            letterboxBitmap = it
            letterboxCanvas = Canvas(it)
        }
        val canvas = letterboxCanvas!!
        canvas.drawColor(Color.rgb(LETTERBOX_PAD_RGB, LETTERBOX_PAD_RGB, LETTERBOX_PAD_RGB))
        dstRect.set(lb.padW, lb.padH, lb.padW + lb.scaledW, lb.padH + lb.scaledH)
        canvas.drawBitmap(bitmap, null, dstRect, null)

        targetBitmap.getPixels(pixelBuffer, 0, inputSize, 0, 0, inputSize, inputSize)
        inputBuffer.rewind()
        for (px in pixelBuffer) {
            inputBuffer.putFloat(((px shr 16) and 0xFF) / 255f)
            inputBuffer.putFloat(((px shr 8) and 0xFF) / 255f)
            inputBuffer.putFloat((px and 0xFF) / 255f)
        }
        inputBuffer.rewind()
        return inputBuffer
    }

    private fun loadModelFile(assetName: String): MappedByteBuffer {
        val fd = context.assets.openFd(assetName)
        FileInputStream(fd.fileDescriptor).use { input ->
            return input.channel.map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength)
        }
    }

    fun close() {
        interpreter?.close()
        interpreter = null
        letterboxCanvas = null
        letterboxBitmap?.recycle()
        letterboxBitmap = null
        outputBuffer = null
    }

    data class LetterboxParams(
        val scale: Float,
        val scaledW: Float,
        val scaledH: Float,
        val padW: Float,
        val padH: Float,
        val padRgb: Int = LETTERBOX_PAD_RGB
    )

    companion object {
        const val LETTERBOX_PAD_RGB: Int = 114

        fun computeLetterboxParams(origW: Int, origH: Int, inputSize: Int = 640): LetterboxParams {
            val safeW = max(1, origW)
            val safeH = max(1, origH)
            val scale = min(inputSize.toFloat() / safeW, inputSize.toFloat() / safeH)
            val scaledW = (safeW * scale).coerceAtLeast(1f)
            val scaledH = (safeH * scale).coerceAtLeast(1f)
            val padW = (inputSize - scaledW) / 2f
            val padH = (inputSize - scaledH) / 2f
            return LetterboxParams(scale = scale, scaledW = scaledW, scaledH = scaledH, padW = padW, padH = padH)
        }

        fun decodeYoloPoseTensor(
            raw: Array<FloatArray>,
            origW: Int,
            origH: Int,
            inputSize: Int = 640,
            minClassConf: Float = 0.35f
        ): DetectionResult? {
            if (raw.isEmpty() || raw[0].isEmpty()) return null
            // Normalize either [channels, anchors] (PyTorch/ONNX) or [anchors, channels] (onnx2tf NHWC)
            val normalized = if (raw.size >= 31 && raw.size <= 64 && raw[0].size > raw.size) {
                raw
            } else if (raw[0].size in 31..64) {
                val nAnchors = raw.size
                val nCh = raw[0].size
                Array(nCh) { c -> FloatArray(nAnchors) { a -> raw[a][c] } }
            } else {
                raw
            }
            return decodeYoloPoseOutput(normalized, origW, origH, inputSize, minClassConf)
        }

        fun decodeYoloPoseOutput(
            raw: Array<FloatArray>,
            origW: Int,
            origH: Int,
            inputSize: Int = 640,
            minClassConf: Float = 0.35f
        ): DetectionResult? {
            val numChannels = raw.size
            val numAnchors = raw.firstOrNull()?.size ?: 0
            if (numChannels < 31 || numAnchors == 0 || origW <= 0 || origH <= 0) return null

            var bestAnchor = -1
            var bestClass = 2
            var bestConf = 0f

            for (a in 0 until numAnchors) {
                for (c in 0 until 3) {
                    val conf = raw[4 + c][a]
                    if (conf.isFinite() && conf > bestConf) {
                        bestConf = conf
                        bestClass = c
                        bestAnchor = a
                    }
                }
            }
            if (bestAnchor < 0 || bestConf < minClassConf) {
                return null
            }

            var cxRaw = raw[0][bestAnchor]
            var cyRaw = raw[1][bestAnchor]
            var bwRaw = raw[2][bestAnchor]
            var bhRaw = raw[3][bestAnchor]
            if (!cxRaw.isFinite() || !cyRaw.isFinite() || !bwRaw.isFinite() || !bhRaw.isFinite()) {
                return null
            }

            // Detect normalized [0..1] TFLite output coordinates vs [0..inputSize] pixel coordinates
            val coordScaleToPx = if (maxOf(cxRaw, cyRaw, bwRaw, bhRaw) <= 1.5f) inputSize.toFloat() else 1f
            cxRaw *= coordScaleToPx
            cyRaw *= coordScaleToPx
            bwRaw *= coordScaleToPx
            bhRaw *= coordScaleToPx

            val scale = min(inputSize.toFloat() / origW, inputSize.toFloat() / origH)
            val padW = (inputSize - origW * scale) / 2f
            val padH = (inputSize - origH * scale) / 2f

            val cx = (cxRaw - padW) / scale
            val cy = (cyRaw - padH) / scale
            val bw = bwRaw / scale
            val bh = bhRaw / scale
            val left = max(0f, cx - bw / 2f)
            val top = max(0f, cy - bh / 2f)
            val right = min(origW.toFloat(), cx + bw / 2f)
            val bottom = min(origH.toFloat(), cy + bh / 2f)
            if (right <= left || bottom <= top) return null

            val category = when (bestClass) {
                0 -> ObjectCategory.BOOK
                1 -> ObjectCategory.CEREAL_BOX
                2 -> ObjectCategory.OTHER_OBJECT
                else -> ObjectCategory.UNKNOWN_OBJECT
            }

            // Unsupported classes must never expose 8-corner cuboid geometry for reconstruction
            val corners = if (!category.isSupported()) {
                emptyList()
            } else {
                (0 until 8).map { k ->
                    val base = 7 + k * 3
                    val rawKx = raw[base][bestAnchor]
                    val rawKy = raw[base + 1][bestAnchor]
                    val rawKc = raw[base + 2][bestAnchor]
                    if (!rawKx.isFinite() || !rawKy.isFinite() || !rawKc.isFinite() || rawKc <= 0f) {
                        Corner2D(index = k, x = 0f, y = 0f, confidence = 0f, isOccluded = true)
                    } else {
                        val kx = (rawKx * coordScaleToPx - padW) / scale
                        val ky = (rawKy * coordScaleToPx - padH) / scale
                        val kc = rawKc.coerceIn(0f, 1f)
                        Corner2D(
                            index = k,
                            x = kx,
                            y = ky,
                            confidence = kc,
                            isOccluded = kc < 0.40f
                        )
                    }
                }
            }

            return DetectionResult(
                category = category,
                classConfidence = bestConf,
                bboxLeft = left,
                bboxTop = top,
                bboxRight = right,
                bboxBottom = bottom,
                corners = corners
            )
        }
    }
}
