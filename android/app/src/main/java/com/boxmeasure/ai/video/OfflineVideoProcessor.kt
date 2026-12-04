package com.boxmeasure.ai.video

import android.content.Context
import android.graphics.Bitmap
import android.media.MediaMetadataRetriever
import android.net.Uri
import android.provider.OpenableColumns
import com.boxmeasure.ai.common.ArFramePose
import com.boxmeasure.ai.common.Corner2D
import com.boxmeasure.ai.common.DetectionResult
import com.boxmeasure.ai.common.DetectorComparisonSummary
import com.boxmeasure.ai.common.MeasurementResult
import com.boxmeasure.ai.common.ObjectCategory
import com.boxmeasure.ai.common.QualityReason
import com.boxmeasure.ai.common.QualityReport
import com.boxmeasure.ai.common.Vec3
import com.boxmeasure.ai.detection.ClassicalBoxDetector
import com.boxmeasure.ai.detection.OnDeviceBoxDetector
import com.boxmeasure.ai.geometry.CuboidGeometry
import com.boxmeasure.ai.measurement.TrackedObservation
import com.boxmeasure.ai.quality.QualityGate
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import java.util.UUID
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

data class EvaluatedVideoFrame(
    val frameIndex: Int,
    val timestampMs: Long,
    val width: Int,
    val height: Int,
    val blurScore: Float,
    val latencyMs: Long,
    val detection: DetectionResult?,
    val qualityReport: QualityReport,
    val fitResult: CuboidGeometry.Quick3dFitResult?,
    val reprojectedCorners2d: List<Corner2D>,
    val detectorComparison: DetectorComparisonSummary? = null,
    val previewImagePath: String? = null
)

data class VideoFrameSummary(
    val frameIndex: Int,
    val timestampMs: Long,
    val width: Int,
    val height: Int,
    val blurScore: Float,
    val latencyMs: Long,
    val category: ObjectCategory,
    val classConfidence: Float,
    val detection: DetectionResult?,
    val qualityReport: QualityReport,
    val reprojectedCorners2d: List<Corner2D>,
    val ratioLwh: Triple<Float, Float, Float>?,
    val reprojectionRmsPx: Float?,
    val detectorComparison: DetectorComparisonSummary?,
    val previewImagePath: String?
)

data class VideoAnalysisReport(
    val sourceLabel: String,
    val durationMs: Long,
    val videoWidth: Int,
    val videoHeight: Int,
    val frames: List<VideoFrameSummary>,
    val acceptedCount: Int,
    val rejectedCount: Int,
    val dominantCategory: ObjectCategory,
    val medianRatioLwh: Triple<Float, Float, Float>?,
    val failureCounts: List<Pair<QualityReason, Int>>,
    val bestFrameIndex: Int,
    val bestResult: MeasurementResult?,
    val isAccepted: Boolean
)

data class BundledTestPreset(
    val id: String,
    val assetPath: String,
    val title: String,
    val subtitle: String,
    val badgeText: String,
    val isNegativeControl: Boolean = false
)

/**
 * 100% offline test-video decoder and inspector using Android's native
 * MediaMetadataRetriever + OnDeviceBoxDetector (v2 TFLite) + ClassicalBoxDetector (F2)
 * + QualityGate + CuboidGeometry perspective reconstruction.
 */
object OfflineVideoProcessor {

    const val VIDEO_METHOD_TAG = "VIDEO_OFFLINE_KEYFRAMES"
    const val VIDEO_SCALE_SOURCE = "VIDEO_SINGLE_FRAME_PROPORTIONS"

    val bundledPresets: List<BundledTestPreset> = listOf(
        BundledTestPreset(
            id = "book_23_4",
            assetPath = "test_videos/book_batch23_4.mp4",
            title = "Book #1 (batch-23/4)",
            subtitle = "Objectron Test Split · Genuine Book",
            badgeText = "BOOK"
        ),
        BundledTestPreset(
            id = "book_44_48",
            assetPath = "test_videos/book_batch44_48.mp4",
            title = "Book #2 (batch-44/48)",
            subtitle = "Objectron Test Split · Hardcover Book",
            badgeText = "BOOK"
        ),
        BundledTestPreset(
            id = "cereal_31_32",
            assetPath = "test_videos/cereal_batch31_32.mp4",
            title = "Cereal Box (batch-31/32)",
            subtitle = "Objectron Test Split · Tall Parcel",
            badgeText = "CEREAL_BOX"
        ),
        BundledTestPreset(
            id = "cup_neg_34_25",
            assetPath = "test_videos/cup_batch34_25_neg.mp4",
            title = "Negative: Cup (batch-34/25)",
            subtitle = "Non-Box Rejection Test (OTHER_OBJECT)",
            badgeText = "REJECT CHECK",
            isNegativeControl = true
        )
    )

    fun buildSampleTimestampsMs(durationMs: Long, targetSamples: Int = 8): List<Long> {
        val safeDur = max(0L, durationMs)
        val n = targetSamples.coerceIn(1, 20)
        if (safeDur <= 300L || n == 1) return listOf(safeDur / 2L)
        val startMs = min(safeDur / 4L, max(200L, (safeDur * 0.06).toLong()))
        val endMs = max(startMs + 100L, safeDur - max(200L, (safeDur * 0.06).toLong())).coerceAtMost(safeDur)
        if (endMs <= startMs) return listOf(safeDur / 2L)
        val step = (endMs - startMs).toDouble() / max(1, n - 1).toDouble()
        return (0 until n).map { i ->
            (startMs + i * step).toLong().coerceIn(0L, safeDur)
        }.distinct()
    }

    /**
     * Scales OpenCV F1 calibrated intrinsics (calibrated at 640x480) to any uploaded video
     * frame dimensions while marking pose as synthetic for single-frame QA + proportion fit.
     */
    fun buildScaledVideoPose(width: Int, height: Int, timestampNs: Long): ArFramePose {
        val w = max(16, width)
        val h = max(16, height)
        val calib = CuboidGeometry.CalibrationBenchmarkSummary()
        val baseFocal = (calib.fx + calib.fy) * 0.5f
        val scale = max(w, h).toFloat() / 640f
        val focal = max(200f, baseFocal * scale)
        val cx = if (w >= h) w * (calib.cx / 640f) else w * 0.5f
        val cy = if (w >= h) h * (calib.cy / 480f) else h * 0.5f
        return ArFramePose(
            timestampNs = timestampNs,
            isTracking = true,
            cameraPositionWorld = Vec3(0f, 0f, 0f),
            cameraToWorldMatrix4x4 = floatArrayOf(
                1f, 0f, 0f, 0f,
                0f, 1f, 0f, 0f,
                0f, 0f, 1f, 0f,
                0f, 0f, 0f, 1f
            ),
            fx = focal,
            fy = focal,
            cx = cx,
            cy = cy,
            planeYWorld = null,
            hasMetricScale = true,
            depthCenterMeters = null,
            depthMethodTag = VIDEO_SCALE_SOURCE
        )
    }

    /**
     * Computes center-70% discrete Laplacian variance matching CameraAnalyzer.computeYPlaneSharpness.
     */
    fun computeLumaSharpness(luma: IntArray, width: Int, height: Int): Float {
        if (width < 12 || height < 12 || luma.size < width * height) return 0f
        val startX = (width * 0.15f).toInt().coerceAtLeast(1)
        val endX = (width * 0.85f).toInt().coerceAtMost(width - 2)
        val startY = (height * 0.15f).toInt().coerceAtLeast(1)
        val endY = (height * 0.85f).toInt().coerceAtMost(height - 2)
        if (endX <= startX || endY <= startY) return 0f

        var sum = 0.0
        var sumSq = 0.0
        var count = 0
        val step = if ((endX - startX) > 200) 4 else 2
        var y = startY
        while (y < endY) {
            val rowOff = y * width
            var x = startX
            while (x < endX) {
                val c = luma[rowOff + x]
                val l = luma[rowOff + x - 1]
                val r = luma[rowOff + x + 1]
                val u = luma[(y - 1) * width + x]
                val d = luma[(y + 1) * width + x]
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

    fun computeBitmapSharpness(bitmap: Bitmap): Float {
        val w = bitmap.width
        val h = bitmap.height
        if (w < 12 || h < 12) return 0f
        val pixels = IntArray(w * h)
        bitmap.getPixels(pixels, 0, w, 0, 0, w, h)
        val luma = IntArray(w * h)
        for (i in pixels.indices) {
            val px = pixels[i]
            val r = (px shr 16) and 0xFF
            val g = (px shr 8) and 0xFF
            val b = px and 0xFF
            luma[i] = (306 * r + 601 * g + 117 * b) shr 10
        }
        return computeLumaSharpness(luma, w, h)
    }

    fun evaluateVideoFrame(
        frameIndex: Int,
        timestampMs: Long,
        width: Int,
        height: Int,
        blurScore: Float,
        latencyMs: Long,
        detection: DetectionResult?,
        qualityGate: QualityGate = QualityGate(),
        detectorComparison: DetectorComparisonSummary? = null,
        previewImagePath: String? = null
    ): EvaluatedVideoFrame {
        if (detection == null) {
            val emptyReport = QualityReport(
                accepted = false,
                reason = QualityReason.MISSING_CORNERS,
                blurScore = blurScore,
                isBlurry = blurScore < 8.0f,
                isTruncated = false,
                baselineMeters = 0f,
                fitResidualMeters = 0f,
                meanKeypointConfidence = 0f,
                uncertaintyCm = 0f
            )
            return EvaluatedVideoFrame(
                frameIndex = frameIndex,
                timestampMs = timestampMs,
                width = width,
                height = height,
                blurScore = blurScore,
                latencyMs = latencyMs,
                detection = null,
                qualityReport = emptyReport,
                fitResult = null,
                reprojectedCorners2d = emptyList(),
                detectorComparison = detectorComparison,
                previewImagePath = previewImagePath
            )
        }

        val pose = buildScaledVideoPose(width, height, timestampMs * 1_000_000L)
        var report = qualityGate.evaluate(
            detection = detection,
            pose = pose,
            imageWidth = width,
            imageHeight = height,
            blurScore = blurScore,
            baselineMeters = 0f,
            fitResidualMeters = 0f,
            uncertaintyCm = 0f,
            requireBaseline = false
        )

        var fit: CuboidGeometry.Quick3dFitResult? = null
        var reproj2d: List<Corner2D> = emptyList()
        if (report.accepted) {
            val obs = TrackedObservation(
                detection = detection,
                pose = pose,
                imageWidth = width,
                imageHeight = height,
                blurScore = blurScore,
                displayWidth = width,
                displayHeight = height,
                rotationDeg = 0
            )
            fit = CuboidGeometry.reconstructQuick3D(obs, depthHintMeters = null)
            if (fit == null) {
                report = report.copy(accepted = false, reason = QualityReason.INVALID_CUBOID_FIT)
            } else {
                reproj2d = CuboidGeometry.projectCuboidToDisplayCorners(
                    corners3dWorld = fit.verticesWorld,
                    pose = pose,
                    sensorWidth = width,
                    sensorHeight = height,
                    rotationDeg = 0
                )
                val (lCm, wCm, hCm) = CuboidGeometry.dimensionsCmFromVertices(fit.verticesWorld)
                if (!qualityGate.checkDimensionBounds(lCm, wCm, hCm)) {
                    fit = null
                    reproj2d = emptyList()
                    report = report.copy(accepted = false, reason = QualityReason.INVALID_CUBOID_FIT)
                } else {
                    report = report.copy(
                        fitResidualMeters = fit.metricResidualMeters,
                        uncertaintyCm = (fit.metricResidualMeters * 100f) * sqrt(3f)
                    )
                }
            }
        }

        return EvaluatedVideoFrame(
            frameIndex = frameIndex,
            timestampMs = timestampMs,
            width = width,
            height = height,
            blurScore = blurScore,
            latencyMs = latencyMs,
            detection = detection,
            qualityReport = report,
            fitResult = fit,
            reprojectedCorners2d = reproj2d,
            detectorComparison = detectorComparison,
            previewImagePath = previewImagePath
        )
    }

    fun summarizeVideoFrames(
        sourceLabel: String,
        durationMs: Long,
        videoWidth: Int,
        videoHeight: Int,
        evaluated: List<EvaluatedVideoFrame>,
        volumetricDivisor: Float = 5000f
    ): VideoAnalysisReport {
        val acceptedFrames = evaluated.filter { it.qualityReport.accepted && it.fitResult != null && it.detection != null }
        val acceptedCount = acceptedFrames.size
        val rejectedCount = evaluated.size - acceptedCount

        val failureCounts = evaluated
            .filter { !it.qualityReport.accepted }
            .groupingBy { it.qualityReport.reason }
            .eachCount()
            .entries
            .sortedByDescending { it.value }
            .map { it.key to it.value }

        val dominantCategory = when {
            acceptedFrames.isNotEmpty() -> {
                acceptedFrames
                    .groupBy { it.detection!!.category }
                    .maxByOrNull { (_, list) -> list.size * 10.0 + list.sumOf { it.detection!!.classConfidence.toDouble() } }
                    ?.key ?: ObjectCategory.UNKNOWN_OBJECT
            }
            evaluated.any { it.detection != null } -> {
                evaluated
                    .mapNotNull { it.detection }
                    .groupBy { it.category }
                    .maxByOrNull { (_, list) -> list.size * 10.0 + list.sumOf { it.classConfidence.toDouble() } }
                    ?.key ?: ObjectCategory.UNKNOWN_OBJECT
            }
            else -> ObjectCategory.UNKNOWN_OBJECT
        }

        val acceptedDominant = acceptedFrames.filter { it.detection!!.category == dominantCategory }
        val poolForMedian = if (acceptedDominant.isNotEmpty()) acceptedDominant else acceptedFrames

        val medianRatio: Triple<Float, Float, Float>? = if (poolForMedian.isNotEmpty()) {
            val ratiosW = poolForMedian.map { it.fitResult!!.ratioLwh.second }.sorted()
            val ratiosH = poolForMedian.map { it.fitResult!!.ratioLwh.third }.sorted()
            val mid = ratiosW.size / 2
            Triple(1f, ratiosW[mid], ratiosH[mid])
        } else null

        val bestFrame = if (poolForMedian.isNotEmpty()) {
            poolForMedian.maxBy { ef ->
                val det = ef.detection!!
                val rms = max(1f, ef.fitResult!!.reprojectionRmsPx)
                (det.classConfidence * ef.qualityReport.meanKeypointConfidence) / rms
            }
        } else {
            evaluated.maxByOrNull { it.detection?.classConfidence ?: -1f } ?: evaluated.firstOrNull()
        }

        val summaries = evaluated.map { ef ->
            VideoFrameSummary(
                frameIndex = ef.frameIndex,
                timestampMs = ef.timestampMs,
                width = ef.width,
                height = ef.height,
                blurScore = ef.blurScore,
                latencyMs = ef.latencyMs,
                category = ef.detection?.category ?: ObjectCategory.UNKNOWN_OBJECT,
                classConfidence = ef.detection?.classConfidence ?: 0f,
                detection = ef.detection,
                qualityReport = ef.qualityReport,
                reprojectedCorners2d = ef.reprojectedCorners2d,
                ratioLwh = ef.fitResult?.ratioLwh,
                reprojectionRmsPx = ef.fitResult?.reprojectionRmsPx,
                detectorComparison = ef.detectorComparison,
                previewImagePath = ef.previewImagePath
            )
        }

        val bestResult = if (bestFrame != null && bestFrame.qualityReport.accepted && bestFrame.fitResult != null && bestFrame.detection != null) {
            val fit = bestFrame.fitResult
            val det = bestFrame.detection
            val (rawLCm, _, _) = CuboidGeometry.dimensionsCmFromVertices(fit.verticesWorld)
            val lCm = max(1f, rawLCm)
            val ratio = medianRatio ?: fit.ratioLwh
            val wCm = lCm * ratio.second
            val hCm = lCm * ratio.third
            val volumeCm3 = CuboidGeometry.computeVolumeCm3(lCm, wCm, hCm)
            val volWeightKg = CuboidGeometry.computeVolumetricWeightKg(lCm, wCm, hCm, volumetricDivisor)
            val visCount = CuboidGeometry.countVisibleCorners(det.corners, bestFrame.width, bestFrame.height)
            MeasurementResult(
                id = UUID.randomUUID().toString(),
                timestampMs = System.currentTimeMillis(),
                category = det.category,
                classConfidence = det.classConfidence,
                lengthCm = lCm,
                widthCm = wCm,
                heightCm = hCm,
                volumeCm3 = volumeCm3,
                volumetricWeightKg = volWeightKg,
                measurementMethod = VIDEO_METHOD_TAG,
                uncertaintyCm = bestFrame.qualityReport.uncertaintyCm,
                qualityReport = bestFrame.qualityReport,
                corners3dWorld = fit.verticesWorld,
                center3dWorld = CuboidGeometry.centroid(fit.verticesWorld),
                framesUsed = acceptedCount,
                previewImagePath = bestFrame.previewImagePath,
                previewWidth = bestFrame.width,
                previewHeight = bestFrame.height,
                reprojectedCorners2d = bestFrame.reprojectedCorners2d,
                detectorComparison = bestFrame.detectorComparison,
                scaleSource = VIDEO_SCALE_SOURCE,
                depthEstimateMeters = fit.depthMeters,
                visibleCornersCount = visCount,
                reprojectionRmsPx = fit.reprojectionRmsPx
            )
        } else null

        val isAccepted = bestResult != null && dominantCategory.isSupported()
        return VideoAnalysisReport(
            sourceLabel = sourceLabel,
            durationMs = durationMs,
            videoWidth = videoWidth,
            videoHeight = videoHeight,
            frames = summaries,
            acceptedCount = acceptedCount,
            rejectedCount = rejectedCount,
            dominantCategory = dominantCategory,
            medianRatioLwh = medianRatio,
            failureCounts = failureCounts,
            bestFrameIndex = bestFrame?.frameIndex ?: 0,
            bestResult = bestResult,
            isAccepted = isAccepted
        )
    }

    fun resolveDisplayName(context: Context, uri: Uri): String {
        runCatching {
            context.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { cursor ->
                if (cursor.moveToFirst()) {
                    val idx = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                    if (idx >= 0) {
                        val name = cursor.getString(idx)
                        if (!name.isNullOrBlank()) return name
                    }
                }
            }
        }
        return uri.lastPathSegment?.substringAfterLast('/')?.takeIf { it.isNotBlank() } ?: "Uploaded Video"
    }

    fun persistPreviewForSavedScan(context: Context, sourcePath: String?, scanId: String): String? {
        if (sourcePath.isNullOrBlank()) return null
        val src = File(sourcePath)
        if (!src.isFile) return null
        return runCatching {
            val dir = File(context.filesDir, "scan_previews").apply { mkdirs() }
            val dst = File(dir, "$scanId.jpg")
            src.copyTo(dst, overwrite = true)
            dst.absolutePath
        }.getOrNull()
    }

    suspend fun analyzeBundledPreset(
        context: Context,
        preset: BundledTestPreset,
        detector: OnDeviceBoxDetector,
        targetSamples: Int = 8,
        qualityGate: QualityGate = QualityGate(),
        volumetricDivisor: Float = 5000f,
        onProgress: (completed: Int, total: Int, statusHint: String?) -> Unit = { _, _, _ -> }
    ): Result<VideoAnalysisReport> = withContext(Dispatchers.IO) {
        runCatching {
            val cacheDir = File(context.cacheDir, "builtin_videos").apply { mkdirs() }
            val outFile = File(cacheDir, "${preset.id}.mp4")
            if (!outFile.isFile || outFile.length() == 0L) {
                context.assets.open(preset.assetPath).use { input ->
                    FileOutputStream(outFile).use { output -> input.copyTo(output) }
                }
            }
            outFile
        }.fold(
            onSuccess = { videoFile ->
                analyzeWithDataSource(
                    context = context,
                    detector = detector,
                    sourceLabel = preset.title,
                    targetSamples = targetSamples,
                    qualityGate = qualityGate,
                    volumetricDivisor = volumetricDivisor,
                    onProgress = onProgress
                ) { retriever ->
                    retriever.setDataSource(videoFile.absolutePath)
                }
            },
            onFailure = { err -> Result.failure(err) }
        )
    }

    suspend fun analyzeVideoUri(
        context: Context,
        uri: Uri,
        detector: OnDeviceBoxDetector,
        sourceLabel: String = resolveDisplayName(context, uri),
        targetSamples: Int = 8,
        qualityGate: QualityGate = QualityGate(),
        volumetricDivisor: Float = 5000f,
        onProgress: (completed: Int, total: Int, statusHint: String?) -> Unit = { _, _, _ -> }
    ): Result<VideoAnalysisReport> = analyzeWithDataSource(
        context = context,
        detector = detector,
        sourceLabel = sourceLabel,
        targetSamples = targetSamples,
        qualityGate = qualityGate,
        volumetricDivisor = volumetricDivisor,
        onProgress = onProgress
    ) { retriever ->
        retriever.setDataSource(context, uri)
    }

    private suspend fun analyzeWithDataSource(
        context: Context,
        detector: OnDeviceBoxDetector,
        sourceLabel: String,
        targetSamples: Int,
        qualityGate: QualityGate,
        volumetricDivisor: Float,
        onProgress: (completed: Int, total: Int, statusHint: String?) -> Unit,
        bindSource: (MediaMetadataRetriever) -> Unit
    ): Result<VideoAnalysisReport> = withContext(Dispatchers.IO) {
        if (!detector.isModelAvailable()) {
            return@withContext Result.failure(IllegalStateException("Offline YOLOv8-Pose TFLite model is unavailable."))
        }
        val retriever = MediaMetadataRetriever()
        try {
            bindSource(retriever)
            val durationMs = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)?.toLongOrNull() ?: 0L
            val rawW = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_WIDTH)?.toIntOrNull() ?: 0
            val rawH = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_HEIGHT)?.toIntOrNull() ?: 0
            val timestamps = buildSampleTimestampsMs(durationMs, targetSamples)

            val rootCache = File(context.cacheDir, "video_previews").apply { mkdirs() }
            pruneOldPreviewDirs(rootCache, keepMax = 4)
            val sessionDir = File(rootCache, UUID.randomUUID().toString()).apply { mkdirs() }

            val evaluated = mutableListOf<EvaluatedVideoFrame>()
            var resolvedW = rawW
            var resolvedH = rawH

            for ((idx, tsMs) in timestamps.withIndex()) {
                val tsUs = tsMs * 1000L
                val rawBmp = retriever.getFrameAtTime(tsUs, MediaMetadataRetriever.OPTION_CLOSEST)
                    ?: retriever.getFrameAtTime(tsUs, MediaMetadataRetriever.OPTION_CLOSEST_SYNC)
                if (rawBmp == null) {
                    val emptyEval = evaluateVideoFrame(
                        frameIndex = idx,
                        timestampMs = tsMs,
                        width = max(1, resolvedW),
                        height = max(1, resolvedH),
                        blurScore = 0f,
                        latencyMs = 0L,
                        detection = null,
                        qualityGate = qualityGate
                    )
                    evaluated.add(emptyEval)
                    onProgress(idx + 1, timestamps.size, "Frame unreadable")
                    continue
                }

                val procBmp = scaleBitmapMaxEdge(rawBmp, maxEdge = 960)
                if (procBmp !== rawBmp) rawBmp.recycle()

                val w = procBmp.width
                val h = procBmp.height
                resolvedW = w
                resolvedH = h

                val blurScore = computeBitmapSharpness(procBmp)
                val t0 = System.nanoTime()
                val det = detector.detect(procBmp)
                val latencyMs = max(1L, (System.nanoTime() - t0) / 1_000_000L)
                val f2Comp = runCatching {
                    ClassicalBoxDetector.detectForComparison(procBmp, det, latencyMs)
                }.getOrNull()

                val previewFile = File(sessionDir, "frame_$idx.jpg")
                val previewPath = runCatching {
                    FileOutputStream(previewFile).use { fos ->
                        procBmp.compress(Bitmap.CompressFormat.JPEG, 88, fos)
                    }
                    previewFile.absolutePath
                }.getOrNull()

                procBmp.recycle()

                val eval = evaluateVideoFrame(
                    frameIndex = idx,
                    timestampMs = tsMs,
                    width = w,
                    height = h,
                    blurScore = blurScore,
                    latencyMs = latencyMs,
                    detection = det,
                    qualityGate = qualityGate,
                    detectorComparison = f2Comp,
                    previewImagePath = previewPath
                )
                evaluated.add(eval)
                val hint = det?.let { "${it.category.name} (${(it.classConfidence * 100).toInt()}%)" } ?: "No box"
                onProgress(idx + 1, timestamps.size, hint)
            }

            if (evaluated.isEmpty()) {
                return@withContext Result.failure(IllegalStateException("No video frames could be decoded from this file."))
            }

            Result.success(
                summarizeVideoFrames(
                    sourceLabel = sourceLabel,
                    durationMs = durationMs,
                    videoWidth = resolvedW,
                    videoHeight = resolvedH,
                    evaluated = evaluated,
                    volumetricDivisor = volumetricDivisor
                )
            )
        } catch (t: Throwable) {
            Result.failure(t)
        } finally {
            runCatching { retriever.release() }
        }
    }

    private fun scaleBitmapMaxEdge(src: Bitmap, maxEdge: Int): Bitmap {
        val w = src.width
        val h = src.height
        val curMax = max(w, h)
        if (curMax <= maxEdge || w <= 0 || h <= 0) return src
        val ratio = maxEdge.toFloat() / curMax.toFloat()
        val dstW = max(16, (w * ratio).toInt())
        val dstH = max(16, (h * ratio).toInt())
        return Bitmap.createScaledBitmap(src, dstW, dstH, true)
    }

    private fun pruneOldPreviewDirs(root: File, keepMax: Int) {
        val children = root.listFiles()?.filter { it.isDirectory }?.sortedByDescending { it.lastModified() } ?: return
        if (children.size > keepMax) {
            for (old in children.drop(keepMax)) {
                old.deleteRecursively()
            }
        }
    }
}
