package com.boxmeasure.ai.detection

import android.graphics.Bitmap
import com.boxmeasure.ai.common.Corner2D
import com.boxmeasure.ai.common.DetectorComparisonSummary
import com.boxmeasure.ai.common.DetectionResult
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

/**
 * Lightweight native F2 classical edge-and-contour parcel detector for on-device
 * comparison against the learned YOLOv8n-Pose TFLite detector.
 */
object ClassicalBoxDetector {

    data class ClassicalDetection(
        val detected: Boolean,
        val bboxLeft: Int,
        val bboxTop: Int,
        val bboxRight: Int,
        val bboxBottom: Int,
        val corners: List<Corner2D>,
        val latencyMs: Long
    )

    fun analyzeLumaGrid(
        luma: IntArray,
        targetW: Int,
        targetH: Int,
        scaleToOrig: Float,
        origW: Int,
        origH: Int
    ): ClassicalDetection {
        val t0 = System.nanoTime()
        if (targetW < 8 || targetH < 8 || luma.size < targetW * targetH) {
            return ClassicalDetection(false, 0, 0, 0, 0, emptyList(), 1L)
        }
        val mags = IntArray(targetW * targetH)
        var magSum = 0L
        var edgeSamples = 0
        for (y in 1 until targetH - 1) {
            for (x in 1 until targetW - 1) {
                val tl = luma[(y - 1) * targetW + x - 1]
                val tc = luma[(y - 1) * targetW + x]
                val tr = luma[(y - 1) * targetW + x + 1]
                val ml = luma[y * targetW + x - 1]
                val mr = luma[y * targetW + x + 1]
                val bl = luma[(y + 1) * targetW + x - 1]
                val bc = luma[(y + 1) * targetW + x]
                val br = luma[(y + 1) * targetW + x + 1]
                val gx = -tl + tr - 2 * ml + 2 * mr - bl + br
                val gy = -tl - 2 * tc - tr + bl + 2 * bc + br
                val m = abs(gx) + abs(gy)
                mags[y * targetW + x] = m
                magSum += m
                edgeSamples++
            }
        }
        val thr = max(45, ((magSum / max(1, edgeSamples)) * 2L).toInt())

        var minX = targetW
        var minY = targetH
        var maxX = 0
        var maxY = 0
        var strongCount = 0
        val marginX = (targetW * 0.08f).toInt()
        val marginY = (targetH * 0.08f).toInt()
        for (y in marginY until targetH - marginY) {
            for (x in marginX until targetW - marginX) {
                if (mags[y * targetW + x] >= thr) {
                    strongCount++
                    if (x < minX) minX = x
                    if (x > maxX) maxX = x
                    if (y < minY) minY = y
                    if (y > maxY) maxY = y
                }
            }
        }

        val detected = strongCount >= 24 && (maxX - minX) >= 12 && (maxY - minY) >= 12
        val invS = 1f / max(1e-4f, scaleToOrig)
        val bx1 = if (detected) (minX * invS).toInt().coerceIn(0, origW) else 0
        val by1 = if (detected) (minY * invS).toInt().coerceIn(0, origH) else 0
        val bx2 = if (detected) (maxX * invS).toInt().coerceIn(bx1, origW) else 0
        val by2 = if (detected) (maxY * invS).toInt().coerceIn(by1, origH) else 0
        val classicalCorners = if (detected) {
            listOf(
                Corner2D(0, bx1.toFloat(), by1.toFloat(), 0.5f),
                Corner2D(1, bx2.toFloat(), by1.toFloat(), 0.5f),
                Corner2D(2, bx1.toFloat(), by2.toFloat(), 0.5f),
                Corner2D(3, bx2.toFloat(), by2.toFloat(), 0.5f)
            )
        } else {
            emptyList()
        }
        val elapsedMs = max(1L, (System.nanoTime() - t0) / 1_000_000L)
        return ClassicalDetection(detected, bx1, by1, bx2, by2, classicalCorners, elapsedMs)
    }

    fun detectForComparison(
        bitmap: Bitmap,
        learnedDetection: DetectionResult?,
        learnedLatencyMs: Long = 0L
    ): DetectorComparisonSummary {
        val w = bitmap.width
        val h = bitmap.height
        val targetW = 160
        val scale = targetW.toFloat() / max(1, w).toFloat()
        val targetH = max(24, (h * scale).toInt())
        val scaled = Bitmap.createScaledBitmap(bitmap, targetW, targetH, true)
        val pixels = IntArray(targetW * targetH)
        scaled.getPixels(pixels, 0, targetW, 0, 0, targetW, targetH)
        if (scaled !== bitmap) scaled.recycle()

        val luma = IntArray(targetW * targetH)
        for (i in pixels.indices) {
            val px = pixels[i]
            val r = (px shr 16) and 0xFF
            val g = (px shr 8) and 0xFF
            val b = px and 0xFF
            luma[i] = (306 * r + 601 * g + 117 * b) shr 10
        }

        val cRes = analyzeLumaGrid(luma, targetW, targetH, scale, w, h)
        var meanDeltaPx: Float? = null
        if (cRes.detected && learnedDetection != null && learnedDetection.corners.isNotEmpty()) {
            var dSum = 0.0
            for (lc in learnedDetection.corners) {
                val best = cRes.corners.minOf { cc -> hypot((lc.x - cc.x).toDouble(), (lc.y - cc.y).toDouble()) }
                dSum += best
            }
            meanDeltaPx = (dSum / learnedDetection.corners.size).toFloat()
        }

        val note = if (!cRes.detected) {
            "Classical Sobel contour found insufficient clean parcel bounds; learned TFLite pose supplies 8 semantic corners."
        } else {
            "Classical Sobel finds 2D outer edges quickly (${cRes.latencyMs} ms) but is sensitive to background clutter/printed artwork; learned YOLOv8n-Pose locates all 8 semantic cuboid corners."
        }
        return DetectorComparisonSummary(
            learnedCategory = learnedDetection?.category?.name ?: "NONE",
            learnedConfidence = learnedDetection?.classConfidence ?: 0f,
            learnedLatencyMs = learnedLatencyMs,
            classicalDetected = cRes.detected,
            classicalCornerCount = cRes.corners.size,
            classicalBboxWidthPx = max(0, cRes.bboxRight - cRes.bboxLeft),
            classicalBboxHeightPx = max(0, cRes.bboxBottom - cRes.bboxTop),
            classicalMeanCornerDeltaPx = meanDeltaPx,
            classicalLatencyMs = cRes.latencyMs,
            summaryNote = note,
            classicalBboxLeft = cRes.bboxLeft,
            classicalBboxTop = cRes.bboxTop,
            classicalBboxRight = cRes.bboxRight,
            classicalBboxBottom = cRes.bboxBottom
        )
    }
}
