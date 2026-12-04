package com.boxmeasure.ai.ui

import android.graphics.BitmapFactory
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.boxmeasure.ai.common.AppSettings
import com.boxmeasure.ai.common.DetectionResult
import com.boxmeasure.ai.common.MeasurementResult
import com.boxmeasure.ai.detection.OnDeviceBoxDetector
import com.boxmeasure.ai.export.JsonExporter
import com.boxmeasure.ai.geometry.CuboidGeometry
import com.boxmeasure.ai.video.BundledTestPreset
import com.boxmeasure.ai.video.OfflineVideoProcessor
import com.boxmeasure.ai.video.VideoAnalysisReport
import com.boxmeasure.ai.visualization.Cuboid3DViewer
import com.boxmeasure.ai.visualization.WireframeOverlay
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

@Composable
internal fun VideoTestScreen(
    detector: OnDeviceBoxDetector,
    report: VideoAnalysisReport?,
    settings: AppSettings = AppSettings(),
    onReportUpdated: (VideoAnalysisReport?) -> Unit,
    onSaveMeasurement: (MeasurementResult) -> Unit
) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val modelReady = remember { detector.isModelAvailable() }

    var isAnalyzing by remember { mutableStateOf(false) }
    var progressPair by remember { mutableStateOf(0 to 8) }
    var progressHint by remember { mutableStateOf<String?>(null) }
    var errorMsg by remember { mutableStateOf<String?>(null) }

    var selectedFrameIdx by remember(report) { mutableIntStateOf(report?.bestFrameIndex ?: 0) }
    var knownEdgeInput by remember(report) { mutableStateOf("") }
    var manualScaleFactor by remember(report) { mutableFloatStateOf(1f) }
    var actualWeightInput by remember(report) { mutableStateOf("") }
    var wireframeOnly by remember { mutableStateOf(false) }
    var overlayMode by remember(report) { mutableIntStateOf(if (settings.showLiveClassicalF2) 2 else 0) }
    var showRawJson by remember(report) { mutableStateOf(false) }
    var resetViewerCounter by remember { mutableIntStateOf(0) }
    var savedFeedback by remember(report?.bestResult?.id) { mutableStateOf(report?.isAccepted == true && settings.autoSaveHistory) }
    var exportStatus by remember(report) { mutableStateOf<Pair<Boolean, String>?>(null) }

    LaunchedEffect(report) {
        if (report != null && report.frames.isNotEmpty()) {
            selectedFrameIdx = report.bestFrameIndex.coerceIn(0, report.frames.lastIndex)
        }
    }

    val startAnalysisJob: (String, suspend ((Int, Int, String?) -> Unit) -> Result<VideoAnalysisReport>) -> Unit = { startMsg, runner ->
        isAnalyzing = true
        progressPair = 0 to 8
        progressHint = startMsg
        errorMsg = null
        savedFeedback = false
        exportStatus = null
        scope.launch {
            val res = runner { done, total, hint ->
                progressPair = done to total
                progressHint = hint
            }
            isAnalyzing = false
            res.onSuccess { rep ->
                val baseRes = rep.bestResult
                if (baseRes != null && rep.isAccepted && settings.autoSaveHistory) {
                    val persistedBest = withContext(Dispatchers.IO) {
                        val permPath = OfflineVideoProcessor.persistPreviewForSavedScan(
                            context = context,
                            sourcePath = baseRes.previewImagePath,
                            scanId = baseRes.id
                        )
                        baseRes.copy(previewImagePath = permPath ?: baseRes.previewImagePath)
                    }
                    val finalRep = rep.copy(bestResult = persistedBest)
                    onReportUpdated(finalRep)
                    onSaveMeasurement(persistedBest)
                    savedFeedback = true
                    selectedFrameIdx = finalRep.bestFrameIndex
                } else {
                    onReportUpdated(rep)
                    selectedFrameIdx = rep.bestFrameIndex
                }
            }.onFailure { err ->
                errorMsg = err.message ?: "Failed to decode video."
            }
        }
    }

    val pickVideoLauncher = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) {
            startAnalysisJob("Opening video container...") { progressCb ->
                OfflineVideoProcessor.analyzeVideoUri(
                    context = context,
                    uri = uri,
                    detector = detector,
                    targetSamples = 8,
                    qualityGate = settings.toQualityGate(),
                    volumetricDivisor = settings.volumetricDivisor,
                    onProgress = progressCb
                )
            }
        }
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(BoxMeasureColors.BgCanvas)
            .verticalScroll(rememberScrollState())
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        // 1. Offline Video Upload Card + Built-in Demo Test Data (Sir's Benchmark Clips)
        AppCard(
            containerColor = if (report == null) BoxMeasureColors.PrimarySoft else BoxMeasureColors.CardSurface,
            borderColor = if (report == null) Color(0xFFBFDBFE) else BoxMeasureColors.CardBorder
        ) {
            SectionTitleBar(
                eyebrow = "Offline Test Video Analyzer",
                title = report?.sourceLabel ?: "Bundled & Local Test Videos",
                trailing = {
                    StatusChipPill(
                        text = if (modelReady) "v2 TFLITE READY" else "MODEL MISSING",
                        bgColor = if (modelReady) BoxMeasureColors.SuccessBg else BoxMeasureColors.ErrorBg,
                        textColor = if (modelReady) BoxMeasureColors.SuccessText else BoxMeasureColors.ErrorText
                    )
                }
            )
            if (report == null) {
                Text(
                    "Tap any bundled Objectron test sample below or pick your own .MOV / .mp4 video. Runs real v2 YOLOv8n-Pose corner detection, Quality Gate, and 3D wireframe analysis 100% offline.",
                    style = MaterialTheme.typography.bodySmall,
                    color = BoxMeasureColors.SlateBody
                )
            } else {
                Text(
                    "Resolution: ${report.videoWidth}\u00D7${report.videoHeight} \u00B7 Duration: %.1fs \u00B7 Sampled: ${report.frames.size} keyframes".format(
                        report.durationMs / 1000f
                    ),
                    style = MaterialTheme.typography.bodySmall,
                    color = BoxMeasureColors.SlateMuted
                )
            }

            Text(
                "Quick Test Presets (Bundled Offline Samples):",
                style = MaterialTheme.typography.labelMedium,
                fontWeight = FontWeight.Bold,
                color = BoxMeasureColors.SlateDark
            )
            Column(
                modifier = Modifier.fillMaxWidth(),
                verticalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                for (rowItems in OfflineVideoProcessor.bundledPresets.chunked(2)) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        for (preset in rowItems) {
                            val activePreset = report?.sourceLabel == preset.title
                            Surface(
                                enabled = modelReady && !isAnalyzing,
                                onClick = {
                                    startAnalysisJob("Loading ${preset.title}...") { progressCb ->
                                        OfflineVideoProcessor.analyzeBundledPreset(
                                            context = context,
                                            preset = preset,
                                            detector = detector,
                                            targetSamples = 8,
                                            qualityGate = settings.toQualityGate(),
                                            volumetricDivisor = settings.volumetricDivisor,
                                            onProgress = progressCb
                                        )
                                    }
                                },
                                shape = RoundedCornerShape(14.dp),
                                color = if (activePreset) BoxMeasureColors.PrimaryBlue else Color.White,
                                border = BorderStroke(
                                    1.dp,
                                    when {
                                        activePreset -> BoxMeasureColors.PrimaryBlue
                                        preset.isNegativeControl -> Color(0xFFFCA5A5)
                                        else -> Color(0xFFBFDBFE)
                                    }
                                ),
                                modifier = Modifier.weight(1f)
                            ) {
                                Column(
                                    modifier = Modifier.padding(horizontal = 10.dp, vertical = 9.dp),
                                    verticalArrangement = Arrangement.spacedBy(2.dp)
                                ) {
                                    Text(
                                        preset.badgeText,
                                        fontSize = 10.sp,
                                        fontWeight = FontWeight.Bold,
                                        maxLines = 1,
                                        color = when {
                                            activePreset -> Color(0xFFDBEAFE)
                                            preset.isNegativeControl -> BoxMeasureColors.ErrorText
                                            else -> BoxMeasureColors.PrimaryBlue
                                        }
                                    )
                                    Text(
                                        preset.title,
                                        fontSize = 12.sp,
                                        fontWeight = FontWeight.Bold,
                                        maxLines = 1,
                                        overflow = TextOverflow.Ellipsis,
                                        color = if (activePreset) Color.White else BoxMeasureColors.SlateDark
                                    )
                                }
                            }
                        }
                        if (rowItems.size == 1) {
                            Spacer(Modifier.weight(1f))
                        }
                    }
                }
            }

            Button(
                onClick = { pickVideoLauncher.launch(arrayOf("video/*")) },
                enabled = modelReady && !isAnalyzing,
                shape = RoundedCornerShape(24.dp),
                colors = ButtonDefaults.buttonColors(containerColor = BoxMeasureColors.PrimaryBlue),
                modifier = Modifier.fillMaxWidth().height(48.dp)
            ) {
                Text(
                    if (report == null) "Choose Test Video from Storage (.MOV / .mp4)" else "Upload Another Video from Storage",
                    fontWeight = FontWeight.SemiBold,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
            }
        }

        // Progress Indicator Card
        if (isAnalyzing) {
            AppCard {
                val (done, total) = progressPair
                val frac = if (total > 0) done.toFloat() / total.toFloat() else 0f
                Text(
                    "Analyzing Video Keyframe $done / $total",
                    style = MaterialTheme.typography.titleSmall,
                    fontWeight = FontWeight.Bold,
                    color = BoxMeasureColors.SlateDark
                )
                LinearProgressIndicator(
                    progress = { frac.coerceIn(0f, 1f) },
                    modifier = Modifier.fillMaxWidth(),
                    color = BoxMeasureColors.PrimaryBlue
                )
                progressHint?.let {
                    Text("Latest frame: $it", style = MaterialTheme.typography.bodySmall, color = BoxMeasureColors.SlateMuted)
                }
            }
        }

        errorMsg?.let { err ->
            AppCard(
                containerColor = BoxMeasureColors.ErrorBg,
                borderColor = Color(0xFFFCA5A5)
            ) {
                Text("Video Analysis Error", fontWeight = FontWeight.Bold, color = BoxMeasureColors.ErrorText)
                Text(err, style = MaterialTheme.typography.bodySmall, color = BoxMeasureColors.ErrorText)
            }
        }

        if (report != null && !isAnalyzing) {
            // 2. Overall Video Summary Verdict Card
            AppCard {
                SectionTitleBar(
                    eyebrow = "Sequence QA Summary",
                    title = "${report.dominantCategory} \u00B7 ${report.acceptedCount}/${report.frames.size} Frames Passed",
                    trailing = {
                        StatusChipPill(
                            text = if (report.isAccepted) "ACCEPTED \u00B7 SAVED" else "REJECTED",
                            bgColor = if (report.isAccepted) BoxMeasureColors.SuccessBg else BoxMeasureColors.ErrorBg,
                            textColor = if (report.isAccepted) BoxMeasureColors.SuccessText else BoxMeasureColors.ErrorText
                        )
                    }
                )
                if (report.medianRatioLwh != null) {
                    Text(
                        "Median 3D Proportions (L : W : H) = 1.00 : %.2f : %.2f".format(
                            report.medianRatioLwh.second,
                            report.medianRatioLwh.third
                        ),
                        style = MaterialTheme.typography.bodyMedium,
                        fontWeight = FontWeight.SemiBold,
                        color = BoxMeasureColors.PrimaryBlue
                    )
                } else {
                    Text(
                        "No keyframe passed the Quality Gate & cuboid consistency check.",
                        style = MaterialTheme.typography.bodySmall,
                        color = BoxMeasureColors.ErrorText
                    )
                }
                if (report.failureCounts.isNotEmpty()) {
                    val breakdown = report.failureCounts.joinToString(" \u00B7 ") { (reason, cnt) ->
                        "${reason.name} ($cnt)"
                    }
                    Text(
                        "Rejected frames breakdown: $breakdown",
                        style = MaterialTheme.typography.bodySmall,
                        color = BoxMeasureColors.SlateMuted
                    )
                    val topReason = report.failureCounts.first().first
                    if (!report.isAccepted) {
                        Text(
                            "Action: ${topReason.correctiveAction}",
                            style = MaterialTheme.typography.bodySmall,
                            color = BoxMeasureColors.WarnText,
                            fontWeight = FontWeight.Medium
                        )
                    }
                }
            }

            // 3. Keyframe Inspector + Wireframe Overlay Card
            if (report.frames.isNotEmpty()) {
                val activeFrame = report.frames.getOrNull(selectedFrameIdx) ?: report.frames.first()
                AppCard {
                    SectionTitleBar(
                        eyebrow = "Keyframe Inspector",
                        title = "Frame #${activeFrame.frameIndex + 1} (${ "%.2f".format(activeFrame.timestampMs / 1000f) }s)",
                        trailing = {
                            StatusChipPill(
                                text = if (activeFrame.qualityReport.accepted) "PASS" else activeFrame.qualityReport.reason.name,
                                bgColor = if (activeFrame.qualityReport.accepted) BoxMeasureColors.SuccessBg else BoxMeasureColors.ErrorBg,
                                textColor = if (activeFrame.qualityReport.accepted) BoxMeasureColors.SuccessText else BoxMeasureColors.ErrorText
                            )
                        }
                    )

                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .horizontalScroll(rememberScrollState()),
                        horizontalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        for (frame in report.frames) {
                            val selected = frame.frameIndex == activeFrame.frameIndex
                            val isBest = frame.frameIndex == report.bestFrameIndex && report.isAccepted
                            Surface(
                                onClick = { selectedFrameIdx = frame.frameIndex },
                                shape = RoundedCornerShape(14.dp),
                                color = if (selected) BoxMeasureColors.PrimaryBlue else BoxMeasureColors.CardSubtle,
                                border = BorderStroke(
                                    1.dp,
                                    if (selected) BoxMeasureColors.PrimaryBlue else BoxMeasureColors.CardBorder
                                )
                            ) {
                                Row(
                                    modifier = Modifier.padding(horizontal = 10.dp, vertical = 7.dp),
                                    verticalAlignment = Alignment.CenterVertically,
                                    horizontalArrangement = Arrangement.spacedBy(5.dp)
                                ) {
                                    Box(
                                        modifier = Modifier
                                            .size(8.dp)
                                            .clip(CircleShape)
                                            .background(
                                                if (frame.qualityReport.accepted) Color(0xFF22C55E) else Color(0xFFEF4444)
                                            )
                                    )
                                    Text(
                                        "#${frame.frameIndex + 1}${if (isBest) " \u2605" else ""}",
                                        color = if (selected) Color.White else BoxMeasureColors.SlateDark,
                                        fontSize = 12.sp,
                                        fontWeight = FontWeight.Bold
                                    )
                                }
                            }
                        }
                    }

                    val frameBitmap = remember(activeFrame.previewImagePath) {
                        activeFrame.previewImagePath?.let { path ->
                            if (File(path).isFile) BitmapFactory.decodeFile(path) else null
                        }
                    }
                    if (frameBitmap != null) {
                        val hasRawCorners = activeFrame.detection?.corners?.size == 8
                        val has3dFitCorners = activeFrame.qualityReport.accepted && activeFrame.reprojectedCorners2d.size == 8
                        val hasClassical = activeFrame.detectorComparison?.classicalDetected == true
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.spacedBy(6.dp)
                        ) {
                            Surface(
                                onClick = { overlayMode = 0 },
                                shape = RoundedCornerShape(12.dp),
                                color = if (overlayMode == 0) BoxMeasureColors.PrimaryBlue else BoxMeasureColors.CardSubtle,
                                modifier = Modifier.weight(1f)
                            ) {
                                Text(
                                    "8-Corner Pose",
                                    fontSize = 10.sp,
                                    fontWeight = FontWeight.Bold,
                                    maxLines = 1,
                                    color = if (overlayMode == 0) Color.White else BoxMeasureColors.SlateDark,
                                    modifier = Modifier.padding(horizontal = 8.dp, vertical = 7.dp)
                                )
                            }
                            if (has3dFitCorners) {
                                Surface(
                                    onClick = { overlayMode = 1 },
                                    shape = RoundedCornerShape(12.dp),
                                    color = if (overlayMode == 1) BoxMeasureColors.PrimaryBlue else BoxMeasureColors.CardSubtle,
                                    modifier = Modifier.weight(1f)
                                ) {
                                    Text(
                                        "3D Fit",
                                        fontSize = 10.sp,
                                        fontWeight = FontWeight.Bold,
                                        maxLines = 1,
                                        color = if (overlayMode == 1) Color.White else BoxMeasureColors.SlateDark,
                                        modifier = Modifier.padding(horizontal = 8.dp, vertical = 7.dp)
                                    )
                                }
                            }
                            if (hasClassical) {
                                Surface(
                                    onClick = { overlayMode = 2 },
                                    shape = RoundedCornerShape(12.dp),
                                    color = if (overlayMode == 2) Color(0xFFD97706) else BoxMeasureColors.CardSubtle,
                                    modifier = Modifier.weight(1f)
                                ) {
                                    Text(
                                        "F2 Classical",
                                        fontSize = 10.sp,
                                        fontWeight = FontWeight.Bold,
                                        maxLines = 1,
                                        color = if (overlayMode == 2) Color.White else BoxMeasureColors.SlateDark,
                                        modifier = Modifier.padding(horizontal = 8.dp, vertical = 7.dp)
                                    )
                                }
                            }
                        }

                        val imgW = activeFrame.width.takeIf { it > 0 } ?: frameBitmap.width
                        val imgH = activeFrame.height.takeIf { it > 0 } ?: frameBitmap.height
                        val aspect = (imgW.toFloat() / imgH.coerceAtLeast(1).toFloat()).coerceIn(0.25f, 4.0f)
                        Box(
                            modifier = Modifier
                                .fillMaxWidth()
                                .aspectRatio(aspect)
                                .clip(RoundedCornerShape(14.dp))
                                .background(Color(0xFF0F172A))
                        ) {
                            Image(
                                bitmap = frameBitmap.asImageBitmap(),
                                contentDescription = "Extracted video keyframe",
                                contentScale = ContentScale.FillBounds,
                                modifier = Modifier.fillMaxSize()
                            )
                            val cornersToDraw = when {
                                overlayMode == 1 && has3dFitCorners -> activeFrame.reprojectedCorners2d
                                hasRawCorners -> activeFrame.detection!!.corners
                                has3dFitCorners -> activeFrame.reprojectedCorners2d
                                else -> activeFrame.detection?.corners ?: emptyList()
                            }
                            val classicalToDraw = if (overlayMode == 2) activeFrame.detectorComparison else null
                            if (cornersToDraw.size == 8 || classicalToDraw != null) {
                                WireframeOverlay(
                                    detection = if (cornersToDraw.size == 8) {
                                        DetectionResult(
                                            category = activeFrame.category,
                                            classConfidence = activeFrame.classConfidence,
                                            bboxLeft = 0f,
                                            bboxTop = 0f,
                                            bboxRight = imgW.toFloat(),
                                            bboxBottom = imgH.toFloat(),
                                            corners = cornersToDraw
                                        )
                                    } else null,
                                    imageWidth = imgW,
                                    imageHeight = imgH,
                                    overrideEdgeColor = when {
                                        !activeFrame.qualityReport.accepted -> Color(0xFFF59E0B)
                                        overlayMode == 1 -> Color(0xFF60A5FA)
                                        else -> Color(0xFF22D3EE)
                                    },
                                    strokeWidthPx = 4.5f,
                                    classicalComparison = classicalToDraw,
                                    modifier = Modifier.matchParentSize()
                                )
                            }
                            Surface(
                                modifier = Modifier.align(Alignment.TopStart).padding(8.dp),
                                shape = RoundedCornerShape(10.dp),
                                color = Color(0xBF0F172A)
                            ) {
                                val modeTag = when (overlayMode) {
                                    1 -> "3D Fit"
                                    2 -> "F2 Sobel + Pose"
                                    else -> "8-Corner Pose"
                                }
                                val badgeLabel = if (activeFrame.qualityReport.accepted) {
                                    "${activeFrame.category} ${(activeFrame.classConfidence * 100).toInt()}% \u00B7 $modeTag"
                                } else {
                                    "${activeFrame.category} ${(activeFrame.classConfidence * 100).toInt()}% \u00B7 ${activeFrame.qualityReport.reason.name}"
                                }
                                Text(
                                    badgeLabel,
                                    color = if (activeFrame.qualityReport.accepted) Color(0xFF22D3EE) else Color(0xFFFBBF24),
                                    style = MaterialTheme.typography.labelSmall,
                                    modifier = Modifier.padding(horizontal = 8.dp, vertical = 4.dp)
                                )
                            }
                        }
                    }

                    Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        MetricValueTile(
                            label = "CLASS CONF",
                            value = if (activeFrame.detection != null) "${(activeFrame.classConfidence * 100).toInt()}%" else "None",
                            modifier = Modifier.weight(1f)
                        )
                        MetricValueTile(
                            label = "SHARPNESS",
                            value = "%.1f".format(activeFrame.blurScore),
                            modifier = Modifier.weight(1f),
                            valueColor = if (activeFrame.qualityReport.isBlurry) BoxMeasureColors.ErrorText else BoxMeasureColors.SuccessText
                        )
                        MetricValueTile(
                            label = "TFLITE TIME",
                            value = "${activeFrame.latencyMs} ms",
                            modifier = Modifier.weight(1f)
                        )
                    }

                    if (!activeFrame.qualityReport.accepted) {
                        Text(
                            "QA Reason: ${activeFrame.qualityReport.reason.description}",
                            style = MaterialTheme.typography.bodySmall,
                            color = BoxMeasureColors.ErrorText
                        )
                    } else if (activeFrame.reprojectionRmsPx != null) {
                        Text(
                            "3D Perspective Fit RMS: %.2f px | Keypoint Conf: %.2f".format(
                                activeFrame.reprojectionRmsPx,
                                activeFrame.qualityReport.meanKeypointConfidence
                            ),
                            style = MaterialTheme.typography.bodySmall,
                            color = BoxMeasureColors.SlateMuted
                        )
                    }

                    activeFrame.detectorComparison?.let { f2 ->
                        Surface(
                            shape = RoundedCornerShape(12.dp),
                            color = BoxMeasureColors.CardSubtle,
                            modifier = Modifier.fillMaxWidth()
                        ) {
                            Column(modifier = Modifier.padding(10.dp), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                                Text("F2 Learned vs Classical Edge Check", fontSize = 11.sp, fontWeight = FontWeight.Bold, color = BoxMeasureColors.SlateDark)
                                Text(
                                    if (f2.classicalDetected) {
                                        "Learned: ${f2.learnedCategory} (${f2.learnedLatencyMs} ms) | Classical Sobel: ${f2.classicalBboxWidthPx}\u00D7${f2.classicalBboxHeightPx} px (${f2.classicalLatencyMs} ms)"
                                    } else {
                                        "Learned: ${f2.learnedCategory} (${f2.learnedLatencyMs} ms) | Classical Sobel: No clean contour (${f2.classicalLatencyMs} ms)"
                                    },
                                    fontSize = 11.sp,
                                    color = BoxMeasureColors.SlateBody
                                )
                            }
                        }
                    }
                }
            }

            // 4. Interactive 3D Cuboid Model + Optional Known-Edge Calibration + F5 Billing + Export
            report.bestResult?.let { baseRes ->
                val scaledLength = baseRes.lengthCm * manualScaleFactor
                val scaledWidth = baseRes.widthCm * manualScaleFactor
                val scaledHeight = baseRes.heightCm * manualScaleFactor
                val scaledVolume = CuboidGeometry.computeVolumeCm3(scaledLength, scaledWidth, scaledHeight)
                val scaledVw = CuboidGeometry.computeVolumetricWeightKg(
                    scaledLength,
                    scaledWidth,
                    scaledHeight,
                    divisor = settings.volumetricDivisor
                )
                val actualKg = actualWeightInput.toFloatOrNull()?.takeIf { it > 0f }
                val billableKg = CuboidGeometry.computeBillableWeightKg(scaledVw, actualKg)
                val hasKnownEdgeScale = manualScaleFactor != 1f
                val activeScaleSrc = if (hasKnownEdgeScale) "KNOWN_EDGE" else OfflineVideoProcessor.VIDEO_SCALE_SOURCE
                val effectiveResult = baseRes.copy(
                    lengthCm = scaledLength,
                    widthCm = scaledWidth,
                    heightCm = scaledHeight,
                    volumeCm3 = scaledVolume,
                    volumetricWeightKg = scaledVw,
                    actualWeightKg = actualKg,
                    billableWeightKg = billableKg,
                    scaleSource = activeScaleSrc
                )

                LaunchedEffect(baseRes.id, manualScaleFactor, actualKg) {
                    if (manualScaleFactor != 1f || actualKg != baseRes.actualWeightKg) {
                        onSaveMeasurement(effectiveResult)
                        savedFeedback = true
                    }
                }

                val jsonLauncher = rememberLauncherForActivityResult(ActivityResultContracts.CreateDocument("application/json")) { uri ->
                    if (uri != null) {
                        JsonExporter.writeTextToUri(context, uri, JsonExporter.toJson(effectiveResult))
                            .onSuccess { exportStatus = true to "Exported video analysis JSON report." }
                            .onFailure { err -> exportStatus = false to "JSON export failed: ${err.message ?: "I/O error"}" }
                    }
                }
                val csvLauncher = rememberLauncherForActivityResult(ActivityResultContracts.CreateDocument("text/csv")) { uri ->
                    if (uri != null) {
                        JsonExporter.writeTextToUri(context, uri, JsonExporter.toCsv(effectiveResult))
                            .onSuccess { exportStatus = true to "Exported video analysis CSV report." }
                            .onFailure { err -> exportStatus = false to "CSV export failed: ${err.message ?: "I/O error"}" }
                    }
                }

                AppCard {
                    SectionTitleBar(
                        eyebrow = "3D Geometry & Proportions",
                        title = if (hasKnownEdgeScale) "Calibrated 3D Model" else "Relative 3D Cuboid Model",
                        trailing = {
                            Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                                Surface(
                                    onClick = { wireframeOnly = !wireframeOnly },
                                    shape = RoundedCornerShape(14.dp),
                                    color = if (wireframeOnly) BoxMeasureColors.PrimaryContainer else BoxMeasureColors.CardSubtle
                                ) {
                                    Text(
                                        if (wireframeOnly) "Shaded" else "Wireframe",
                                        fontSize = 11.sp,
                                        fontWeight = FontWeight.SemiBold,
                                        color = BoxMeasureColors.SlateDark,
                                        modifier = Modifier.padding(horizontal = 10.dp, vertical = 6.dp)
                                    )
                                }
                                Surface(
                                    onClick = { resetViewerCounter++ },
                                    shape = RoundedCornerShape(14.dp),
                                    color = BoxMeasureColors.CardSubtle
                                ) {
                                    Text(
                                        "Reset",
                                        fontSize = 11.sp,
                                        fontWeight = FontWeight.SemiBold,
                                        color = BoxMeasureColors.SlateDark,
                                        modifier = Modifier.padding(horizontal = 10.dp, vertical = 6.dp)
                                    )
                                }
                            }
                        }
                    )

                    Cuboid3DViewer(
                        lengthCm = scaledLength,
                        widthCm = scaledWidth,
                        heightCm = scaledHeight,
                        wireframeOnly = wireframeOnly,
                        resetTrigger = resetViewerCounter,
                        modifier = Modifier.fillMaxWidth().height(220.dp)
                    )

                    Text(
                        if (hasKnownEdgeScale) {
                            "Metric scale calibrated from Known Longest Edge = %.1f cm".format(scaledLength)
                        } else {
                            "Uploaded videos have no ARCore VIO pose stream. Proportions (L:W:H) are accurate; enter a known longest edge (cm) below to convert to true metric dimensions."
                        },
                        style = MaterialTheme.typography.bodySmall,
                        color = if (hasKnownEdgeScale) BoxMeasureColors.PrimaryBlue else BoxMeasureColors.SlateMuted,
                        fontWeight = if (hasKnownEdgeScale) FontWeight.SemiBold else FontWeight.Normal
                    )

                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        OutlinedTextField(
                            value = knownEdgeInput,
                            onValueChange = { knownEdgeInput = it },
                            singleLine = true,
                            keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Decimal),
                            placeholder = { Text("Known longest edge (cm)", fontSize = 13.sp) },
                            shape = RoundedCornerShape(24.dp),
                            modifier = Modifier.weight(1f)
                        )
                        Button(
                            onClick = {
                                val target = knownEdgeInput.toFloatOrNull()
                                if (target != null && target in 1f..250f && baseRes.lengthCm > 0.1f) {
                                    manualScaleFactor = target / baseRes.lengthCm
                                    savedFeedback = false
                                }
                            },
                            shape = RoundedCornerShape(24.dp),
                            colors = ButtonDefaults.buttonColors(containerColor = BoxMeasureColors.SlateDark),
                            contentPadding = PaddingValues(horizontal = 16.dp, vertical = 14.dp)
                        ) {
                            Text("Apply Scale", maxLines = 1, overflow = TextOverflow.Ellipsis)
                        }
                    }

                    val prefix = if (hasKnownEdgeScale) "" else "~"
                    Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        MetricValueTile("LENGTH", "$prefix%.1f cm".format(scaledLength), Modifier.weight(1f))
                        MetricValueTile("WIDTH", "$prefix%.1f cm".format(scaledWidth), Modifier.weight(1f))
                        MetricValueTile("HEIGHT", "$prefix%.1f cm".format(scaledHeight), Modifier.weight(1f))
                    }

                    Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        MetricValueTile("VOLUME", "$prefix%,.0f cm\u00B3".format(scaledVolume), Modifier.weight(1f))
                        MetricValueTile(
                            "VOL. WT (/${settings.volumetricDivisor.toInt()})",
                            "$prefix%.2f kg".format(scaledVw),
                            Modifier.weight(1f),
                            valueColor = BoxMeasureColors.PrimaryBlue
                        )
                    }

                    OutlinedTextField(
                        value = actualWeightInput,
                        onValueChange = {
                            actualWeightInput = it
                            savedFeedback = false
                        },
                        singleLine = true,
                        keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Decimal),
                        label = { Text("Actual Scale Weight (kg, optional)") },
                        modifier = Modifier.fillMaxWidth()
                    )
                    val billableStr = billableKg?.let { "%.3f kg (max of actual & volumetric)".format(it) }
                        ?: "$prefix%.3f kg (volumetric only; enter actual scale weight above)".format(scaledVw)
                    Text("Billable Weight (F5): $billableStr", fontWeight = FontWeight.SemiBold, style = MaterialTheme.typography.bodySmall)

                    if (savedFeedback) {
                        Text("Saved video analysis offline to Scan History.", color = BoxMeasureColors.SuccessText, fontWeight = FontWeight.SemiBold, style = MaterialTheme.typography.bodySmall)
                    }
                    exportStatus?.let { (ok, msg) ->
                        Text(
                            msg,
                            color = if (ok) BoxMeasureColors.SuccessText else BoxMeasureColors.ErrorText,
                            style = MaterialTheme.typography.bodySmall
                        )
                    }

                    Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        Button(
                            modifier = Modifier.weight(1.35f),
                            shape = RoundedCornerShape(24.dp),
                            contentPadding = PaddingValues(horizontal = 10.dp, vertical = 12.dp),
                            onClick = {
                                val permanentPreview = OfflineVideoProcessor.persistPreviewForSavedScan(
                                    context = context,
                                    sourcePath = effectiveResult.previewImagePath,
                                    scanId = effectiveResult.id
                                )
                                onSaveMeasurement(
                                    effectiveResult.copy(previewImagePath = permanentPreview ?: effectiveResult.previewImagePath)
                                )
                                savedFeedback = true
                            }
                        ) {
                            Text(if (savedFeedback) "Saved \u2713" else "Save Offline", maxLines = 1, overflow = TextOverflow.Ellipsis)
                        }
                        OutlinedButton(
                            modifier = Modifier.weight(1f),
                            shape = RoundedCornerShape(24.dp),
                            onClick = { jsonLauncher.launch("video_boxmeasure_${effectiveResult.id}.json") }
                        ) { Text("JSON", maxLines = 1) }
                        OutlinedButton(
                            modifier = Modifier.weight(1f),
                            shape = RoundedCornerShape(24.dp),
                            onClick = { csvLauncher.launch("video_boxmeasure_${effectiveResult.id}.csv") }
                        ) { Text("CSV", maxLines = 1) }
                    }

                    OutlinedButton(
                        modifier = Modifier.fillMaxWidth(),
                        shape = RoundedCornerShape(20.dp),
                        onClick = { showRawJson = !showRawJson }
                    ) {
                        Text(if (showRawJson) "Hide Raw F6 JSON Output" else "Inspect Raw F6 JSON Output", fontSize = 12.sp)
                    }
                    if (showRawJson) {
                        Surface(
                            shape = RoundedCornerShape(12.dp),
                            color = BoxMeasureColors.SlateDark,
                            modifier = Modifier.fillMaxWidth()
                        ) {
                            Text(
                                text = JsonExporter.toJson(effectiveResult),
                                color = Color(0xFFE2E8F0),
                                fontSize = 10.sp,
                                fontFamily = FontFamily.Monospace,
                                modifier = Modifier.padding(12.dp)
                            )
                        }
                    }
                }
            }
        }
    }
}
