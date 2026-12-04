package com.boxmeasure.ai.ui

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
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
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.SwitchDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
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
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.boxmeasure.ai.ar.ArSupportStatus
import com.boxmeasure.ai.common.AppSettings
import com.boxmeasure.ai.common.ArFramePose
import com.boxmeasure.ai.common.DetectionResult
import com.boxmeasure.ai.common.DetectorComparisonSummary
import com.boxmeasure.ai.detection.ClassicalBoxDetector
import com.boxmeasure.ai.detection.OnDeviceBoxDetector
import com.boxmeasure.ai.geometry.CuboidGeometry
import com.boxmeasure.ai.visualization.WireframeOverlay
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlin.math.max
import kotlin.math.roundToInt

private data class LiveF2BenchmarkRun(
    val bitmap: Bitmap,
    val detection: DetectionResult?,
    val comparison: DetectorComparisonSummary
)

@Composable
internal fun SettingsScreen(
    settings: AppSettings,
    onSettingsChanged: (AppSettings) -> Unit,
    onResetSettings: () -> Unit,
    arSupport: ArSupportStatus,
    modelReady: Boolean,
    hasCameraPermission: Boolean,
    latestPose: ArFramePose?,
    sensorWidth: Int,
    sensorHeight: Int,
    detector: OnDeviceBoxDetector
) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val calib = remember { CuboidGeometry.CalibrationBenchmarkSummary() }
    val sanity = remember(latestPose, sensorWidth, sensorHeight) {
        latestPose?.let { CuboidGeometry.evaluateIntrinsicsSanity(it, sensorWidth, sensorHeight) }
    }

    var f1TabIndex by remember { mutableIntStateOf(0) }
    val f1UndistortBmp = remember {
        runCatching {
            context.assets.open("visuals/f1_undistort_before_after.jpg").use { BitmapFactory.decodeStream(it) }
        }.getOrNull()
    }
    val f1ReprojBmp = remember {
        runCatching {
            context.assets.open("visuals/f1_objectron_reprojection.jpg").use { BitmapFactory.decodeStream(it) }
        }.getOrNull()
    }

    var f2Running by remember { mutableStateOf(false) }
    var f2Result by remember { mutableStateOf<LiveF2BenchmarkRun?>(null) }
    var f2Error by remember { mutableStateOf<String?>(null) }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(BoxMeasureColors.BgCanvas)
            .verticalScroll(rememberScrollState())
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        // 1. F5 Volumetric Billing & Quality Gate Interactive Configuration
        AppCard {
            SectionTitleBar(
                eyebrow = "F5 Billing & Quality Gate Config",
                title = "Measurement & Rejection Thresholds",
                trailing = {
                    Surface(
                        onClick = onResetSettings,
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
            )

            Text(
                "Volumetric Weight Divisor (L \u00D7 W \u00D7 H / divisor)",
                style = MaterialTheme.typography.labelMedium,
                fontWeight = FontWeight.Bold,
                color = BoxMeasureColors.SlateDark
            )
            Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                for ((divVal, label) in listOf(4000f to "4000 Express", 5000f to "5000 Courier", 6000f to "6000 Econ")) {
                    val active = settings.volumetricDivisor.roundToInt() == divVal.roundToInt()
                    Surface(
                        onClick = { onSettingsChanged(settings.copy(volumetricDivisor = divVal)) },
                        shape = RoundedCornerShape(14.dp),
                        color = if (active) BoxMeasureColors.PrimaryBlue else BoxMeasureColors.CardSubtle,
                        modifier = Modifier.weight(1f)
                    ) {
                        Text(
                            label,
                            fontSize = 11.sp,
                            fontWeight = FontWeight.Bold,
                            color = if (active) Color.White else BoxMeasureColors.SlateDark,
                            modifier = Modifier.padding(horizontal = 8.dp, vertical = 10.dp)
                        )
                    }
                }
            }

            Spacer(Modifier.height(2.dp))
            Text(
                "Preferred AR Capture Mode (F3 / F4)",
                style = MaterialTheme.typography.labelMedium,
                fontWeight = FontWeight.Bold,
                color = BoxMeasureColors.SlateDark
            )
            Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                for ((modeKey, modeLabel) in listOf(
                    "AUTO" to "Auto Hybrid",
                    "METHOD_A" to "Multi-View A",
                    "METHOD_B" to "1-Shot B"
                )) {
                    val active = settings.preferredCaptureMode == modeKey
                    Surface(
                        onClick = { onSettingsChanged(settings.copy(preferredCaptureMode = modeKey)) },
                        shape = RoundedCornerShape(14.dp),
                        color = if (active) BoxMeasureColors.PrimaryBlue else BoxMeasureColors.CardSubtle,
                        modifier = Modifier.weight(1f)
                    ) {
                        Box(
                            contentAlignment = Alignment.Center,
                            modifier = Modifier.fillMaxWidth().padding(horizontal = 6.dp, vertical = 9.dp)
                        ) {
                            Text(
                                modeLabel,
                                fontSize = 11.sp,
                                fontWeight = FontWeight.Bold,
                                maxLines = 1,
                                color = if (active) Color.White else BoxMeasureColors.SlateDark
                            )
                        }
                    }
                }
            }

            HorizontalDivider(color = BoxMeasureColors.CardBorder)

            SettingSliderRow(
                label = "Laplacian Blur Cutoff (F5)",
                valueText = "%.1f".format(settings.minBlurScore),
                value = settings.minBlurScore,
                range = 2f..24f,
                onValueChange = { onSettingsChanged(settings.copy(minBlurScore = it)) }
            )
            SettingSliderRow(
                label = "Multi-View Min Baseline (F3)",
                valueText = "%.0f cm".format(settings.minBaselineCm),
                value = settings.minBaselineCm,
                range = 3f..15f,
                onValueChange = { onSettingsChanged(settings.copy(minBaselineCm = it.roundToInt().toFloat())) }
            )
            SettingSliderRow(
                label = "Class Confidence Cutoff (F2)",
                valueText = "${(settings.minClassConfidence * 100).roundToInt()}%",
                value = settings.minClassConfidence,
                range = 0.40f..0.85f,
                onValueChange = { onSettingsChanged(settings.copy(minClassConfidence = it)) }
            )

            HorizontalDivider(color = BoxMeasureColors.CardBorder)

            SettingSwitchRow(
                title = "Auto-Save Completed Scans",
                subtitle = "Automatically add accepted AR & Video scans to History",
                checked = settings.autoSaveHistory,
                onCheckedChange = { onSettingsChanged(settings.copy(autoSaveHistory = it)) }
            )
            SettingSwitchRow(
                title = "Overlay F2 Classical Bounds on Results",
                subtitle = "Draw dashed amber Sobel contour box on saved result frames",
                checked = settings.showLiveClassicalF2,
                onCheckedChange = { onSettingsChanged(settings.copy(showLiveClassicalF2 = it)) }
            )
        }

        // 2. F1 Camera Calibration & Undistortion Visual Inspector
        AppCard {
            SectionTitleBar(
                eyebrow = "F1 Camera Calibration & Sanity",
                title = "OpenCV & Objectron Check",
                trailing = {
                    StatusChipPill(
                        text = "A1 PASS \u00B7 0.41px",
                        bgColor = BoxMeasureColors.SuccessBg,
                        textColor = BoxMeasureColors.SuccessText
                    )
                }
            )
            Text(
                "Chessboard RMS (${calib.validImagesCount} images): %.4f px (<= 0.60 px PASS)".format(calib.rmsErrorPx),
                style = MaterialTheme.typography.bodySmall,
                color = BoxMeasureColors.SuccessText,
                fontWeight = FontWeight.SemiBold
            )
            Text(
                "Intrinsics K (640\u00D7480): fx=%.1f, fy=%.1f, cx=%.1f, cy=%.1f".format(calib.fx, calib.fy, calib.cx, calib.cy),
                style = MaterialTheme.typography.bodySmall,
                color = BoxMeasureColors.SlateBody
            )
            Text(
                "Distortion [k1..k3]: [%.4f, %.4f, %.4f, %.4f, %.4f]".format(
                    calib.distCoeffs[0], calib.distCoeffs[1], calib.distCoeffs[2], calib.distCoeffs[3], calib.distCoeffs[4]
                ),
                style = MaterialTheme.typography.bodySmall,
                color = BoxMeasureColors.SlateMuted
            )
            Text(
                "Objectron Reprojection Sanity: Book %.2f px | Cereal %.2f px (< 5 px PASS)".format(
                    calib.objectronBookReprojPx,
                    calib.objectronCerealReprojPx
                ),
                style = MaterialTheme.typography.bodySmall,
                color = BoxMeasureColors.SlateBody
            )

            Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                Surface(
                    onClick = { f1TabIndex = 0 },
                    shape = RoundedCornerShape(12.dp),
                    color = if (f1TabIndex == 0) BoxMeasureColors.PrimaryBlue else BoxMeasureColors.CardSubtle,
                    modifier = Modifier.weight(1f)
                ) {
                    Text(
                        "Undistort Before/After",
                        fontSize = 11.sp,
                        fontWeight = FontWeight.Bold,
                        color = if (f1TabIndex == 0) Color.White else BoxMeasureColors.SlateDark,
                        modifier = Modifier.padding(horizontal = 10.dp, vertical = 8.dp)
                    )
                }
                Surface(
                    onClick = { f1TabIndex = 1 },
                    shape = RoundedCornerShape(12.dp),
                    color = if (f1TabIndex == 1) BoxMeasureColors.PrimaryBlue else BoxMeasureColors.CardSubtle,
                    modifier = Modifier.weight(1f)
                ) {
                    Text(
                        "Objectron 3D Sanity",
                        fontSize = 11.sp,
                        fontWeight = FontWeight.Bold,
                        color = if (f1TabIndex == 1) Color.White else BoxMeasureColors.SlateDark,
                        modifier = Modifier.padding(horizontal = 10.dp, vertical = 8.dp)
                    )
                }
            }

            val activeF1Bmp = if (f1TabIndex == 0) f1UndistortBmp else f1ReprojBmp
            if (activeF1Bmp != null) {
                val aspect = (activeF1Bmp.width.toFloat() / max(1, activeF1Bmp.height).toFloat()).coerceIn(0.4f, 3.0f)
                Image(
                    bitmap = activeF1Bmp.asImageBitmap(),
                    contentDescription = if (f1TabIndex == 0) "OpenCV undistortion comparison" else "Objectron reprojection check",
                    contentScale = ContentScale.FillBounds,
                    modifier = Modifier
                        .fillMaxWidth()
                        .aspectRatio(aspect)
                        .clip(RoundedCornerShape(12.dp))
                )
            }

            if (sanity != null) {
                Text(
                    "Live Phone ARCore Intrinsics (${sanity.widthPx}\u00D7${sanity.heightPx}): fx=%.1f, fy=%.1f, FOV=%.1f\u00B0\u00D7%.1f\u00B0 (%s)".format(
                        sanity.fx, sanity.fy, sanity.hFovDeg, sanity.vFovDeg, if (sanity.isPlausible) "PASS" else "WARN"
                    ),
                    style = MaterialTheme.typography.bodySmall,
                    color = BoxMeasureColors.PrimaryBlue,
                    fontWeight = FontWeight.Medium
                )
            } else {
                Text(
                    "Live Phone Sensor Check: Open AR Scan tab once to populate active sensor intrinsics.",
                    style = MaterialTheme.typography.bodySmall,
                    color = BoxMeasureColors.SlateMuted
                )
            }
        }

        // 3. F2 Interactive Learned Pose vs Classical Sobel Live Self-Test
        AppCard {
            SectionTitleBar(
                eyebrow = "F2 Classical vs Learned Detector",
                title = "Live Comparison Benchmark",
                trailing = {
                    StatusChipPill(
                        text = if (modelReady) "RUNNABLE" else "NO MODEL",
                        bgColor = if (modelReady) BoxMeasureColors.PrimaryContainer else BoxMeasureColors.ErrorBg,
                        textColor = if (modelReady) BoxMeasureColors.PrimaryBlue else BoxMeasureColors.ErrorText
                    )
                }
            )
            Text(
                "Compare Classical Sobel edge contour extraction against our 3-class YOLOv8n-Pose v2 LiteRT detector directly on your phone CPU using the bundled Objectron book sample.",
                style = MaterialTheme.typography.bodySmall,
                color = BoxMeasureColors.SlateBody
            )

            Button(
                onClick = {
                    f2Running = true
                    f2Error = null
                    scope.launch {
                        val runRes = withContext(Dispatchers.Default) {
                            runCatching {
                                val bmp = context.assets.open("visuals/f2_book_sample.jpg").use {
                                    BitmapFactory.decodeStream(it)
                                } ?: error("Unable to open visuals/f2_book_sample.jpg")
                                val t0 = System.nanoTime()
                                val det = detector.detect(bmp)
                                val learnedMs = max(1L, (System.nanoTime() - t0) / 1_000_000L)
                                val comp = ClassicalBoxDetector.detectForComparison(bmp, det, learnedMs)
                                LiveF2BenchmarkRun(bmp, det, comp)
                            }
                        }
                        f2Running = false
                        runRes.onSuccess { f2Result = it }.onFailure { f2Error = it.message ?: "F2 self-test failed" }
                    }
                },
                enabled = modelReady && !f2Running,
                shape = RoundedCornerShape(24.dp),
                colors = ButtonDefaults.buttonColors(containerColor = BoxMeasureColors.PrimaryBlue),
                modifier = Modifier.fillMaxWidth()
            ) {
                Text(if (f2Running) "Running F2 Classical vs Pose..." else "Run Live F2 Benchmark on Book Sample", maxLines = 1)
            }

            f2Error?.let {
                Text(it, color = BoxMeasureColors.ErrorText, style = MaterialTheme.typography.bodySmall)
            }

            f2Result?.let { run ->
                val bmp = run.bitmap
                val aspect = (bmp.width.toFloat() / max(1, bmp.height).toFloat()).coerceIn(0.4f, 2.5f)
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .aspectRatio(aspect)
                        .clip(RoundedCornerShape(12.dp))
                        .background(BoxMeasureColors.SlateDark)
                ) {
                    Image(
                        bitmap = bmp.asImageBitmap(),
                        contentDescription = "F2 live comparison sample",
                        contentScale = ContentScale.FillBounds,
                        modifier = Modifier.fillMaxSize()
                    )
                    WireframeOverlay(
                        detection = run.detection,
                        imageWidth = bmp.width,
                        imageHeight = bmp.height,
                        overrideEdgeColor = Color(0xFF22D3EE),
                        strokeWidthPx = 4.5f,
                        classicalComparison = run.comparison,
                        modifier = Modifier.matchParentSize()
                    )
                }
                Text(
                    "Cyan = Learned YOLOv8n-Pose v2 (${run.comparison.learnedCategory}, ${(run.comparison.learnedConfidence * 100).toInt()}%, 8 corners, ${run.comparison.learnedLatencyMs} ms)",
                    style = MaterialTheme.typography.bodySmall,
                    color = BoxMeasureColors.PrimaryBlue,
                    fontWeight = FontWeight.SemiBold
                )
                Text(
                    "Amber Dashed = Classical Sobel (${run.comparison.classicalBboxWidthPx}\u00D7${run.comparison.classicalBboxHeightPx} px box, ${run.comparison.classicalCornerCount} corners, ${run.comparison.classicalLatencyMs} ms)",
                    style = MaterialTheme.typography.bodySmall,
                    color = BoxMeasureColors.WarnText,
                    fontWeight = FontWeight.Medium
                )
                Text(run.comparison.summaryNote, style = MaterialTheme.typography.bodySmall, color = BoxMeasureColors.SlateMuted)
            }
        }

        // 4. Device Runtime Readiness
        AppCard {
            SectionTitleBar(
                eyebrow = "Runtime Environment",
                title = "Device & Offline Readiness",
                trailing = {
                    StatusChipPill(
                        text = if (modelReady) "ALL LOCAL" else "CHECK ASSETS",
                        bgColor = if (modelReady) BoxMeasureColors.SuccessBg else BoxMeasureColors.WarnBg,
                        textColor = if (modelReady) BoxMeasureColors.SuccessText else BoxMeasureColors.WarnText
                    )
                }
            )
            StatusRow("Offline Network Mode", "Zero INTERNET permission", true)
            StatusRow("Camera Permission", if (hasCameraPermission) "Granted" else "Denied", hasCameraPermission)
            val arStatusLabel = when (arSupport) {
                is ArSupportStatus.SupportedInstalled -> "Supported & Installed"
                else -> arSupport.toString().replace(Regex("([a-z])([A-Z])"), "$1 $2")
            }
            StatusRow("ARCore Runtime", arStatusLabel, arSupport is ArSupportStatus.SupportedInstalled)
            StatusRow("YOLOv8n-Pose v2 TFLite", if (modelReady) "Loaded (12.2 MB NCHW)" else "Missing", modelReady)
        }

        // 5. A1-A7 Holdout Acceptance Scorecard
        AppCard {
            SectionTitleBar(
                eyebrow = "Holdout Evaluation (test_independent_50)",
                title = "Acceptance Criteria A1 \u2013 A7 Scorecard"
            )
            BenchmarkRow("A1 Calibration RMS", "<= 0.60 px", "0.4087 px", passed = true)
            BenchmarkRow("A2 Method A MAE", "<= 2.0 cm", "0.895 cm", passed = true)
            BenchmarkRow("A3 Vol-Weight +-15%", ">= 75%", "52.17% acc", passed = false)
            BenchmarkRow("A4 Method A 3D IoU", ">= 0.50", "0.6248", passed = true)
            BenchmarkRow("A5 Method B Single", "Compare", "3.046 cm / 0.297 IoU", passed = true)
            BenchmarkRow("A6 Gate TPR / FPR", ">=90% / <=10%", "75.8% / 6.4% FPR", passed = false)
            BenchmarkRow("A7 Host Latency", "<= 2.0 s", "2.3312 s host CPU", passed = false)
        }
    }
}

@Composable
private fun SettingSliderRow(
    label: String,
    valueText: String,
    value: Float,
    range: ClosedFloatingPointRange<Float>,
    onValueChange: (Float) -> Unit
) {
    Column(modifier = Modifier.fillMaxWidth()) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Text(label, style = MaterialTheme.typography.bodySmall, fontWeight = FontWeight.SemiBold, color = BoxMeasureColors.SlateDark)
            Text(valueText, style = MaterialTheme.typography.bodySmall, fontWeight = FontWeight.Bold, color = BoxMeasureColors.PrimaryBlue)
        }
        Slider(
            value = value.coerceIn(range.start, range.endInclusive),
            onValueChange = onValueChange,
            valueRange = range,
            colors = SliderDefaults.colors(
                thumbColor = BoxMeasureColors.PrimaryBlue,
                activeTrackColor = BoxMeasureColors.PrimaryBlue
            )
        )
    }
}

@Composable
private fun SettingSwitchRow(
    title: String,
    subtitle: String,
    checked: Boolean,
    onCheckedChange: (Boolean) -> Unit
) {
    Row(
        modifier = Modifier.fillMaxWidth().padding(vertical = 2.dp),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically
    ) {
        Column(modifier = Modifier.weight(1f).padding(end = 12.dp)) {
            Text(title, style = MaterialTheme.typography.bodySmall, fontWeight = FontWeight.Bold, color = BoxMeasureColors.SlateDark)
            Text(subtitle, style = MaterialTheme.typography.labelSmall, color = BoxMeasureColors.SlateMuted)
        }
        Switch(
            checked = checked,
            onCheckedChange = onCheckedChange,
            colors = SwitchDefaults.colors(checkedTrackColor = BoxMeasureColors.PrimaryBlue)
        )
    }
}

@Composable
private fun BenchmarkRow(metric: String, target: String, measured: String, passed: Boolean) {
    Row(
        modifier = Modifier.fillMaxWidth().padding(vertical = 3.dp),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically
    ) {
        Column(modifier = Modifier.weight(1f)) {
            Text(metric, style = MaterialTheme.typography.bodySmall, fontWeight = FontWeight.SemiBold, color = BoxMeasureColors.SlateDark)
            Text("Target: $target", style = MaterialTheme.typography.labelSmall, color = BoxMeasureColors.SlateMuted)
        }
        StatusChipPill(
            text = measured,
            bgColor = if (passed) BoxMeasureColors.SuccessBg else BoxMeasureColors.WarnBg,
            textColor = if (passed) BoxMeasureColors.SuccessText else BoxMeasureColors.WarnText
        )
    }
}
