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
    private val minClassConf: Float = 0.35f,
    private val nmsIouThreshold: Float = 0.45f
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
            val created = Interpreter(buffer, opts)
            val inShape = created.getInputTensor(0).shape()
            val outShape = created.getOutputTensor(0).shape()
            val validIn = inShape.size == 4 && inShape[0] == 1 && (
                (inShape[1] == 3 && inShape[2] == inputSize && inShape[3] == inputSize) ||
                (inShape[3] == 3 && inShape[1] == inputSize && inShape[2] == inputSize)
            )
            val validOut = outShape.size == 3 && (outShape[1] >= 31 || outShape[2] >= 31)
            if (!validIn || !validOut) {
                created.close()
                return false
            }
            interpreter = created
            true
        } catch (_: Exception) {
            false
        }
    }

    @Synchronized
    fun detectAll(bitmap: Bitmap): List<DetectionResult> {
        val interp = interpreter ?: if (isModelAvailable()) interpreter else null
        if (interp == null) return emptyList()

        val inShape = interp.getInputTensor(0).shape()
        val isNchw = inShape.size == 4 && inShape[1] == 3
        val input = preprocessBitmap(bitmap, isNchw)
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

        return decodeYoloPoseDetections(
            raw = output[0],
            origW = bitmap.width,
            origH = bitmap.height,
            inputSize = inputSize,
            minClassConf = minClassConf,
            nmsIouThreshold = nmsIouThreshold
        )
    }

    @Synchronized
    fun detect(bitmap: Bitmap): DetectionResult? = detectAll(bitmap).firstOrNull()

    private fun preprocessBitmap(bitmap: Bitmap, isNchw: Boolean): ByteBuffer {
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
        packRgbPixels(pixelBuffer, isNchw, inputBuffer)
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

        fun packRgbPixels(pixels: IntArray, isNchw: Boolean, dst: ByteBuffer) {
            dst.rewind()
            if (isNchw) {
                for (px in pixels) dst.putFloat(((px shr 16) and 0xFF) / 255f)
                for (px in pixels) dst.putFloat(((px shr 8) and 0xFF) / 255f)
                for (px in pixels) dst.putFloat((px and 0xFF) / 255f)
            } else {
                for (px in pixels) {
                    dst.putFloat(((px shr 16) and 0xFF) / 255f)
                    dst.putFloat(((px shr 8) and 0xFF) / 255f)
                    dst.putFloat((px and 0xFF) / 255f)
                }
            }
            dst.rewind()
        }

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

        private data class CandidateBox(
            val anchor: Int,
            val classId: Int,
            val conf: Float,
            val left: Float,
            val top: Float,
            val right: Float,
            val bottom: Float,
            val coordScale: Float
        )

        private fun bboxIoU(a: CandidateBox, b: CandidateBox): Float {
            val ix1 = max(a.left, b.left)
            val iy1 = max(a.top, b.top)
            val ix2 = min(a.right, b.right)
            val iy2 = min(a.bottom, b.bottom)
            val iw = max(0f, ix2 - ix1)
            val ih = max(0f, iy2 - iy1)
            val inter = iw * ih
            if (inter <= 0f) return 0f
            val areaA = (a.right - a.left) * (a.bottom - a.top)
            val areaB = (b.right - b.left) * (b.bottom - b.top)
            return inter / max(1e-6f, areaA + areaB - inter)
        }

        fun decodeYoloPoseDetections(
            raw: Array<FloatArray>,
            origW: Int,
            origH: Int,
            inputSize: Int = 640,
            minClassConf: Float = 0.35f,
            nmsIouThreshold: Float = 0.45f,
            maxDetections: Int = 10
        ): List<DetectionResult> {
            if (raw.isEmpty() || raw[0].isEmpty() || origW <= 0 || origH <= 0) return emptyList()
            val normalized = if (raw.size >= 31 && raw.size <= 64 && raw[0].size > raw.size) {
                raw
            } else if (raw[0].size in 31..64) {
                val nAnchors = raw.size
                val nCh = raw[0].size
                Array(nCh) { c -> FloatArray(nAnchors) { a -> raw[a][c] } }
            } else {
                raw
            }
            val numChannels = normalized.size
            val numAnchors = normalized.firstOrNull()?.size ?: 0
            if (numChannels < 31 || numAnchors == 0) return emptyList()

            val scale = min(inputSize.toFloat() / origW, inputSize.toFloat() / origH)
            val padW = (inputSize - origW * scale) / 2f
            val padH = (inputSize - origH * scale) / 2f

            val candidates = ArrayList<CandidateBox>()
            for (a in 0 until numAnchors) {
                var bestClass = -1
                var bestConf = minClassConf
                for (c in 0 until 3) {
                    val conf = normalized[4 + c][a]
                    if (conf.isFinite() && conf >= bestConf) {
                        bestConf = conf
                        bestClass = c
                    }
                }
                if (bestClass < 0) continue

                val cxRaw = normalized[0][a]
                val cyRaw = normalized[1][a]
                val bwRaw = normalized[2][a]
                val bhRaw = normalized[3][a]
                if (!cxRaw.isFinite() || !cyRaw.isFinite() || !bwRaw.isFinite() || !bhRaw.isFinite()) continue

                val coordScaleToPx = if (maxOf(cxRaw, cyRaw, bwRaw, bhRaw) <= 1.5f) inputSize.toFloat() else 1f
                val cx = (cxRaw * coordScaleToPx - padW) / scale
                val cy = (cyRaw * coordScaleToPx - padH) / scale
                val bw = (bwRaw * coordScaleToPx) / scale
                val bh = (bhRaw * coordScaleToPx) / scale
                val left = max(0f, cx - bw / 2f)
                val top = max(0f, cy - bh / 2f)
                val right = min(origW.toFloat(), cx + bw / 2f)
                val bottom = min(origH.toFloat(), cy + bh / 2f)
                if (right <= left || bottom <= top) continue

                candidates.add(CandidateBox(a, bestClass, bestConf, left, top, right, bottom, coordScaleToPx))
            }
            if (candidates.isEmpty()) return emptyList()

            candidates.sortByDescending { it.conf }
            val kept = ArrayList<CandidateBox>(min(maxDetections, candidates.size))
            for (cand in candidates) {
                var suppressed = false
                for (prev in kept) {
                    if (bboxIoU(cand, prev) > nmsIouThreshold) {
                        suppressed = true
                        break
                    }
                }
                if (!suppressed) {
                    kept.add(cand)
                    if (kept.size >= maxDetections) break
                }
            }

            return kept.map { cand ->
                val category = when (cand.classId) {
                    0 -> ObjectCategory.BOOK
                    1 -> ObjectCategory.CEREAL_BOX
                    2 -> ObjectCategory.OTHER_OBJECT
                    else -> ObjectCategory.UNKNOWN_OBJECT
                }
                val corners = if (!category.isSupported()) {
                    emptyList()
                } else {
                    (0 until 8).map { k ->
                        val base = 7 + k * 3
                        val rawKx = normalized[base][cand.anchor]
                        val rawKy = normalized[base + 1][cand.anchor]
                        val rawKc = normalized[base + 2][cand.anchor]
                        if (!rawKx.isFinite() || !rawKy.isFinite() || !rawKc.isFinite() || rawKc <= 0f) {
                            Corner2D(index = k, x = 0f, y = 0f, confidence = 0f, isOccluded = true)
                        } else {
                            val kx = (rawKx * cand.coordScale - padW) / scale
                            val ky = (rawKy * cand.coordScale - padH) / scale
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
                DetectionResult(
                    category = category,
                    classConfidence = cand.conf,
                    bboxLeft = cand.left,
                    bboxTop = cand.top,
                    bboxRight = cand.right,
                    bboxBottom = cand.bottom,
                    corners = corners
                )
            }
        }

        fun decodeYoloPoseTensor(
            raw: Array<FloatArray>,
            origW: Int,
            origH: Int,
            inputSize: Int = 640,
            minClassConf: Float = 0.35f
        ): DetectionResult? = decodeYoloPoseDetections(raw, origW, origH, inputSize, minClassConf).firstOrNull()

        fun decodeYoloPoseOutput(
            raw: Array<FloatArray>,
            origW: Int,
            origH: Int,
            inputSize: Int = 640,
            minClassConf: Float = 0.35f
        ): DetectionResult? = decodeYoloPoseDetections(raw, origW, origH, inputSize, minClassConf).firstOrNull()
    }
}
