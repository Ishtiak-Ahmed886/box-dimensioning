package com.boxmeasure.ai.ui

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.opengl.GLES20
import android.opengl.GLSurfaceView
import android.os.Handler
import android.os.Looper
import android.view.Surface
import android.view.WindowManager
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraSelector
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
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
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.sp
import kotlin.math.roundToInt
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.NavigationBarItemDefaults
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.material3.lightColorScheme
import androidx.compose.ui.draw.clip
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import com.boxmeasure.ai.ar.ArCoreBackgroundRenderer
import com.boxmeasure.ai.ar.ArCoreManager
import com.boxmeasure.ai.ar.ArSupportStatus
import com.boxmeasure.ai.camera.CameraAnalyzer
import com.boxmeasure.ai.camera.YuvFrameSnapshot
import com.boxmeasure.ai.common.AppSettings
import com.boxmeasure.ai.common.AppSettingsStore
import com.boxmeasure.ai.common.ArFramePose
import com.boxmeasure.ai.common.Corner2D
import com.boxmeasure.ai.common.DetectionResult
import com.boxmeasure.ai.common.DetectorComparisonSummary
import com.boxmeasure.ai.common.MeasurementResult
import com.boxmeasure.ai.common.MethodComparisonSummary
import com.boxmeasure.ai.common.ObjectCategory
import com.boxmeasure.ai.common.ProcessingStage
import com.boxmeasure.ai.common.ScanState
import com.boxmeasure.ai.common.Vec3
import com.boxmeasure.ai.detection.ClassicalBoxDetector
import com.boxmeasure.ai.detection.OnDeviceBoxDetector
import com.boxmeasure.ai.export.JsonExporter
import com.boxmeasure.ai.geometry.CuboidGeometry
import com.boxmeasure.ai.history.BoxMeasureDatabase
import com.boxmeasure.ai.history.ScanEntity
import com.boxmeasure.ai.measurement.MetricMeasurementEngine
import com.boxmeasure.ai.measurement.TrackedObservation
import com.boxmeasure.ai.quality.QualityGate
import com.boxmeasure.ai.video.OfflineVideoProcessor
import com.boxmeasure.ai.video.VideoAnalysisReport
import com.boxmeasure.ai.visualization.Cuboid3DViewer
import com.boxmeasure.ai.visualization.WireframeOverlay
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10

sealed class Screen {
    data object Home : Screen()
    data object Scan : Screen()
    data object VideoTest : Screen()
    data class Result(val measurement: MeasurementResult) : Screen()
    data object History : Screen()
    data class ScanDetail(val scan: ScanEntity) : Screen()
    data object Settings : Screen()
}

data class LiveScanUiSnapshot(
    val detection: DetectionResult? = null,
    val overlayDetection: DetectionResult? = null,
    val live3dOverlayDetection: DetectionResult? = null,
    val liveDimensionsCm: Triple<Float, Float, Float>? = null,
    val liveRatioLwh: Triple<Float, Float, Float>? = null,
    val liveHasMetricScale: Boolean = false,
    val liveDepthMeters: Float? = null,
    val liveVolWeightKg: Float? = null,
    val live3dMethod: String? = null,
    val liveModeChip: String = "QUICK 3D",
    val liveBannerText: String = "Point at a book or box for instant 3D",
    val liveIsTruncated: Boolean = false,
    val livePlaneObservation: TrackedObservation? = null,
    val livePlaneYuvSnapshot: YuvFrameSnapshot? = null,
    val liveQuickObservation: TrackedObservation? = null,
    val liveQuickYuvSnapshot: YuvFrameSnapshot? = null,
    val liveQuickDepthMeters: Float? = null,
    val pose: ArFramePose? = null,
    val blurScore: Float = 0f,
    val learnedLatencyMs: Long = 0L,
    val frameWidth: Int = 640,
    val frameHeight: Int = 480,
    val displayWidth: Int = 640,
    val displayHeight: Int = 480,
    val rotationDeg: Int = 0,
    val viewWidth: Int = 640,
    val viewHeight: Int = 480,
    val scanState: ScanState = ScanState.SEARCHING,
    val stage: ProcessingStage = ProcessingStage.IDLE,
    val timestampNs: Long = 0L,
    val errorMessage: String? = null,
    val captureYuvSnapshot: YuvFrameSnapshot? = null
)

private fun deleteScanPreviewIfExists(scan: ScanEntity) {
    val path = JsonExporter.decodeMeasurementResultOrNull(scan.metadataJson)?.previewImagePath ?: return
    runCatching {
        val f = File(path)
        if (f.isFile) f.delete()
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun BoxMeasureApp(hasCameraPermission: Boolean, onRequestPermission: () -> Unit) {
    val context = LocalContext.current
    val arCoreManager = remember { ArCoreManager(context) }
    val arSupport = remember { arCoreManager.checkCompatibility() }
    val detector = remember { OnDeviceBoxDetector(context) }
    val settingsStore = remember { AppSettingsStore(context) }
    var appSettings by remember { mutableStateOf(settingsStore.load()) }
    val measurementEngine = remember(appSettings) {
        MetricMeasurementEngine(
            qualityGate = appSettings.toQualityGate(),
            maxObservationSpanNs = 45_000_000_000L,
            volumetricDivisor = appSettings.volumetricDivisor,
            minBaselineMeters = appSettings.minBaselineCm / 100f
        )
    }
    val db = remember { BoxMeasureDatabase.getInstance(context) }
    val scans by db.scanDao().observeAll().collectAsState(initial = emptyList())
    val scope = rememberCoroutineScope()

    var currentScreen by remember { mutableStateOf<Screen>(Screen.Home) }
    var videoReport by remember { mutableStateOf<VideoAnalysisReport?>(null) }
    var latestTrackedPose by remember { mutableStateOf<ArFramePose?>(null) }
    var latestSensorSize by remember { mutableStateOf(640 to 480) }

    val saveMeasurementToRoom: (MeasurementResult) -> Unit = { r ->
        scope.launch(Dispatchers.IO) {
            db.scanDao().insert(
                ScanEntity(
                    id = r.id,
                    timestampMs = r.timestampMs,
                    category = r.category.name,
                    classConfidence = r.classConfidence,
                    lengthCm = r.lengthCm,
                    widthCm = r.widthCm,
                    heightCm = r.heightCm,
                    volumeCm3 = r.volumeCm3,
                    volumetricWeightKg = r.volumetricWeightKg,
                    actualWeightKg = r.actualWeightKg,
                    billableWeightKg = r.billableWeightKg,
                    measurementMethod = r.measurementMethod,
                    qualityFlags = JsonExporter.encodeQualityFlags(r.qualityReport),
                    uncertaintyCm = r.uncertaintyCm,
                    qualityAccepted = r.qualityReport.accepted,
                    qualityReason = r.qualityReport.reason.name,
                    framesUsed = r.framesUsed,
                    metadataJson = JsonExporter.toJson(r)
                )
            )
        }
    }

    val navigateBack: () -> Unit = {
        currentScreen = when (currentScreen) {
            is Screen.ScanDetail -> Screen.History
            is Screen.Result -> Screen.Scan
            is Screen.Scan, is Screen.VideoTest, is Screen.History, is Screen.Settings -> Screen.Home
            is Screen.Home -> Screen.Home
        }
    }

    BackHandler(enabled = currentScreen !is Screen.Home) {
        navigateBack()
    }

    DisposableEffect(Unit) {
        onDispose {
            detector.close()
            arCoreManager.close()
        }
    }

    val showBottomBar = currentScreen is Screen.Home ||
        currentScreen is Screen.VideoTest ||
        currentScreen is Screen.History ||
        currentScreen is Screen.Settings

    val appColorScheme = lightColorScheme(
        primary = BoxMeasureColors.PrimaryBlue,
        onPrimary = Color.White,
        primaryContainer = BoxMeasureColors.PrimaryContainer,
        onPrimaryContainer = BoxMeasureColors.SlateDark,
        background = BoxMeasureColors.BgCanvas,
        onBackground = BoxMeasureColors.SlateDark,
        surface = BoxMeasureColors.CardSurface,
        onSurface = BoxMeasureColors.SlateDark,
        surfaceVariant = BoxMeasureColors.CardSubtle,
        onSurfaceVariant = BoxMeasureColors.SlateMuted,
        outline = BoxMeasureColors.CardBorder
    )

    MaterialTheme(colorScheme = appColorScheme) {
        Scaffold(
            containerColor = BoxMeasureColors.BgCanvas,
            topBar = {
                if (currentScreen !is Screen.Scan) {
                    TopAppBar(
                        colors = TopAppBarDefaults.topAppBarColors(
                            containerColor = Color.White,
                            titleContentColor = BoxMeasureColors.SlateDark
                        ),
                        navigationIcon = {
                            if (currentScreen is Screen.Result || currentScreen is Screen.ScanDetail) {
                                TextButton(onClick = navigateBack) {
                                    Text("\u2190 Back", fontWeight = FontWeight.SemiBold)
                                }
                            }
                        },
                        title = {
                            Text(
                                when (currentScreen) {
                                    is Screen.Home -> "BoxMeasure AI"
                                    is Screen.Scan -> "Live AR 3D Scan"
                                    is Screen.VideoTest -> "Test Video Inspector"
                                    is Screen.Result -> "3D Measurement Result"
                                    is Screen.History -> "Scan History (${scans.size})"
                                    is Screen.ScanDetail -> "Saved Scan Detail"
                                    is Screen.Settings -> "Calibration & Diagnostics"
                                },
                                fontWeight = FontWeight.Bold,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis
                            )
                        },
                        actions = {
                            if (showBottomBar) {
                                StatusChipPill(
                                    text = "100% OFFLINE",
                                    bgColor = BoxMeasureColors.SuccessBg,
                                    textColor = BoxMeasureColors.SuccessText,
                                    modifier = Modifier.padding(end = 12.dp)
                                )
                            }
                        }
                    )
                }
            },
            bottomBar = {
                if (showBottomBar) {
                    NavigationBar(
                        containerColor = Color.White,
                        tonalElevation = 2.dp
                    ) {
                        val navColors = NavigationBarItemDefaults.colors(
                            selectedIconColor = BoxMeasureColors.PrimaryBlue,
                            selectedTextColor = BoxMeasureColors.PrimaryBlue,
                            indicatorColor = BoxMeasureColors.PrimaryContainer,
                            unselectedIconColor = BoxMeasureColors.SlateMuted,
                            unselectedTextColor = BoxMeasureColors.SlateMuted
                        )
                        val tabLabel: @Composable (String) -> Unit = { txt ->
                            Text(txt, fontSize = 10.sp, maxLines = 1, overflow = TextOverflow.Ellipsis)
                        }

                        NavigationBarItem(
                            selected = currentScreen is Screen.Home,
                            onClick = { currentScreen = Screen.Home },
                            icon = {
                                NavGlyphIcon(
                                    NavGlyph.HOME,
                                    if (currentScreen is Screen.Home) BoxMeasureColors.PrimaryBlue else BoxMeasureColors.SlateMuted
                                )
                            },
                            label = { tabLabel("Home") },
                            colors = navColors
                        )
                        NavigationBarItem(
                            selected = false,
                            onClick = { currentScreen = Screen.Scan },
                            icon = { NavGlyphIcon(NavGlyph.AR_CUBE, BoxMeasureColors.SlateMuted) },
                            label = { tabLabel("AR Scan") },
                            colors = navColors
                        )
                        NavigationBarItem(
                            selected = currentScreen is Screen.VideoTest,
                            onClick = { currentScreen = Screen.VideoTest },
                            icon = {
                                NavGlyphIcon(
                                    NavGlyph.VIDEO,
                                    if (currentScreen is Screen.VideoTest) BoxMeasureColors.PrimaryBlue else BoxMeasureColors.SlateMuted
                                )
                            },
                            label = { tabLabel("Video") },
                            colors = navColors
                        )
                        NavigationBarItem(
                            selected = currentScreen is Screen.History,
                            onClick = { currentScreen = Screen.History },
                            icon = {
                                NavGlyphIcon(
                                    NavGlyph.HISTORY,
                                    if (currentScreen is Screen.History) BoxMeasureColors.PrimaryBlue else BoxMeasureColors.SlateMuted
                                )
                            },
                            label = { tabLabel("History") },
                            colors = navColors
                        )
                        NavigationBarItem(
                            selected = currentScreen is Screen.Settings,
                            onClick = { currentScreen = Screen.Settings },
                            icon = {
                                NavGlyphIcon(
                                    NavGlyph.CALIBRATION,
                                    if (currentScreen is Screen.Settings) BoxMeasureColors.PrimaryBlue else BoxMeasureColors.SlateMuted
                                )
                            },
                            label = { tabLabel("Settings") },
                            colors = navColors
                        )
                    }
                }
            }
        ) { padding ->
            val contentModifier = if (currentScreen is Screen.Scan) {
                Modifier.fillMaxSize()
            } else {
                Modifier.fillMaxSize().padding(padding)
            }
            Box(modifier = contentModifier) {
                when (val scr = currentScreen) {
                    is Screen.Home -> {
                        HomeScreen(
                            arSupport = arSupport,
                            modelReady = detector.isModelAvailable(),
                            hasCameraPermission = hasCameraPermission,
                            historyCount = scans.size,
                            onStartScan = { currentScreen = Screen.Scan },
                            onOpenVideoTest = { currentScreen = Screen.VideoTest },
                            onOpenHistory = { currentScreen = Screen.History },
                            onOpenSettings = { currentScreen = Screen.Settings }
                        )
                    }
                    is Screen.Scan -> {
                        if (!hasCameraPermission) {
                            PermissionPrompt(onRequestPermission)
                        } else {
                            LiveScanScreen(
                                arCoreManager = arCoreManager,
                                arSupport = arSupport,
                                detector = detector,
                                measurementEngine = measurementEngine,
                                settings = appSettings,
                                onPoseObserved = { p, w, h ->
                                    latestTrackedPose = p
                                    latestSensorSize = w to h
                                },
                                onOpenHistory = { currentScreen = Screen.History },
                                onBackHome = { currentScreen = Screen.Home },
                                onMeasured = { res ->
                                    if (res.qualityReport.accepted && appSettings.autoSaveHistory) {
                                        saveMeasurementToRoom(res)
                                    }
                                    currentScreen = Screen.Result(res)
                                }
                            )
                        }
                    }
                    is Screen.VideoTest -> {
                        VideoTestScreen(
                            detector = detector,
                            report = videoReport,
                            settings = appSettings,
                            onReportUpdated = { videoReport = it },
                            onSaveMeasurement = saveMeasurementToRoom
                        )
                    }
                    is Screen.Result -> {
                        ResultScreen(
                            result = scr.measurement,
                            settings = appSettings,
                            onSave = saveMeasurementToRoom,
                            onBack = { currentScreen = Screen.Scan }
                        )
                    }
                    is Screen.History -> {
                        HistoryScreen(
                            scans = scans,
                            onSelect = { entity -> currentScreen = Screen.ScanDetail(entity) },
                            onDelete = { entity ->
                                scope.launch(Dispatchers.IO) {
                                    deleteScanPreviewIfExists(entity)
                                    db.scanDao().delete(entity)
                                }
                            },
                            onStartScan = { currentScreen = Screen.Scan },
                            onOpenVideoTest = { currentScreen = Screen.VideoTest }
                        )
                    }
                    is Screen.ScanDetail -> {
                        ScanDetailScreen(
                            scan = scr.scan,
                            settings = appSettings,
                            onDelete = { entity ->
                                scope.launch(Dispatchers.IO) {
                                    deleteScanPreviewIfExists(entity)
                                    db.scanDao().delete(entity)
                                    withContext(Dispatchers.Main) { currentScreen = Screen.History }
                                }
                            },
                            onBack = { currentScreen = Screen.History }
                        )
                    }
                    is Screen.Settings -> {
                        SettingsScreen(
                            settings = appSettings,
                            onSettingsChanged = { updated ->
                                appSettings = updated
                                settingsStore.save(updated)
                            },
                            onResetSettings = {
                                appSettings = settingsStore.reset()
                            },
                            arSupport = arSupport,
                            modelReady = detector.isModelAvailable(),
                            hasCameraPermission = hasCameraPermission,
                            latestPose = latestTrackedPose,
                            sensorWidth = latestSensorSize.first,
                            sensorHeight = latestSensorSize.second,
                            detector = detector
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun HomeScreen(
    arSupport: ArSupportStatus,
    modelReady: Boolean,
    hasCameraPermission: Boolean,
    historyCount: Int,
    onStartScan: () -> Unit,
    onOpenVideoTest: () -> Unit,
    onOpenHistory: () -> Unit,
    onOpenSettings: () -> Unit
) {
    val arReady = arSupport is ArSupportStatus.SupportedInstalled
    val allReady = modelReady && hasCameraPermission
    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(BoxMeasureColors.BgCanvas)
            .verticalScroll(rememberScrollState())
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        // 1. Hero Action Card
        AppCard(
            containerColor = BoxMeasureColors.PrimarySoft,
            borderColor = Color(0xFFBFDBFE)
        ) {
            SectionTitleBar(
                eyebrow = "Offline 3D Parcel & Book Metrology",
                title = "Choose How to Measure",
                trailing = {
                    StatusChipPill(
                        text = if (allReady) "ENGINE READY" else "CHECK SETUP",
                        bgColor = if (allReady) BoxMeasureColors.SuccessBg else BoxMeasureColors.WarnBg,
                        textColor = if (allReady) BoxMeasureColors.SuccessText else BoxMeasureColors.WarnText
                    )
                }
            )
            Text(
                "Measure boxes using live ARCore depth & multi-view geometry, or upload recorded .MOV / .mp4 test videos for keyframe QA & 3D inspection.",
                style = MaterialTheme.typography.bodySmall,
                color = BoxMeasureColors.SlateBody
            )

            Button(
                onClick = onStartScan,
                shape = RoundedCornerShape(24.dp),
                colors = ButtonDefaults.buttonColors(containerColor = BoxMeasureColors.PrimaryBlue),
                modifier = Modifier.fillMaxWidth().height(50.dp)
            ) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    NavGlyphIcon(NavGlyph.AR_CUBE, Color.White, Modifier.size(18.dp))
                    Text("Start Live AR Scan", fontWeight = FontWeight.Bold, fontSize = 15.sp)
                }
            }

            OutlinedButton(
                onClick = onOpenVideoTest,
                shape = RoundedCornerShape(24.dp),
                border = BorderStroke(1.5.dp, BoxMeasureColors.PrimaryBlue),
                colors = ButtonDefaults.outlinedButtonColors(
                    containerColor = Color.White,
                    contentColor = BoxMeasureColors.PrimaryBlue
                ),
                modifier = Modifier.fillMaxWidth().height(48.dp)
            ) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    NavGlyphIcon(NavGlyph.VIDEO, BoxMeasureColors.PrimaryBlue, Modifier.size(18.dp))
                    Text("Upload & Test Recorded Video", fontWeight = FontWeight.Bold, fontSize = 14.sp)
                }
            }
        }

        // 2. Quick Stats Row
        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            MetricValueTile(
                label = "POSE MODEL",
                value = if (modelReady) "v2 LiteRT" else "Missing",
                modifier = Modifier.weight(1f),
                valueColor = if (modelReady) BoxMeasureColors.SuccessText else BoxMeasureColors.ErrorText
            )
            MetricValueTile(
                label = "ARCORE",
                value = if (arReady) "Installed" else "Check AR",
                modifier = Modifier.weight(1f),
                valueColor = if (arReady) BoxMeasureColors.PrimaryBlue else BoxMeasureColors.WarnText
            )
            MetricValueTile(
                label = "SAVED SCANS",
                value = "$historyCount",
                modifier = Modifier.weight(1f)
            )
        }

        // 3. Organized Feature Directory ("Where everything lives")
        AppCard {
            SectionTitleBar(
                eyebrow = "App Guide",
                title = "What Each Section Does"
            )
            FeatureGuideRow(
                glyph = NavGlyph.AR_CUBE,
                title = "AR Scan (Live Camera)",
                description = "Detects 8 box corners live. Use View Quick 3D for instant depth/plane box, or + Capture (2+ views, >= 5 cm) for metric Multi-View.",
                onClick = onStartScan
            )
            FeatureGuideRow(
                glyph = NavGlyph.VIDEO,
                title = "Video Test (Offline Upload)",
                description = "Pick recorded .MOV / .mp4 test videos, scrub analyzed keyframes with 3D wireframes, calibrate known edge, and export.",
                onClick = onOpenVideoTest
            )
            FeatureGuideRow(
                glyph = NavGlyph.HISTORY,
                title = "History & Exports ($historyCount)",
                description = "Browse offline Room database records with saved thumbnails, replay 3D boxes, and export JSON / CSV.",
                onClick = onOpenHistory
            )
            FeatureGuideRow(
                glyph = NavGlyph.CALIBRATION,
                title = "Settings & Calibration (F1)",
                description = "Inspect OpenCV chessboard calibration, live camera intrinsics, Method A vs B precision & F5 weight rules.",
                onClick = onOpenSettings
            )
        }

        // 4. Supported Objects & Readiness Card
        AppCard {
            SectionTitleBar(
                eyebrow = "Quality Gate & Readiness",
                title = "Supported Objects & Diagnostics"
            )
            Text(
                "Accepted Categories: BOOK, CEREAL_BOX. Clutter & other objects (cups, bottles, shoes) or truncated/blurry views are rejected automatically.",
                style = MaterialTheme.typography.bodySmall,
                color = BoxMeasureColors.SlateBody
            )
            StatusRow("Camera Permission", if (hasCameraPermission) "Granted" else "Required", hasCameraPermission)
            StatusRow("ARCore Runtime", if (arReady) "Supported & Installed" else arSupport.toString(), arReady)
            StatusRow("YOLOv8n-Pose v2 TFLite", if (modelReady) "Loaded (12.2 MB offline)" else "MODEL_NOT_AVAILABLE", modelReady)
        }
    }
}

@Composable
private fun FeatureGuideRow(
    glyph: NavGlyph,
    title: String,
    description: String,
    onClick: () -> Unit
) {
    Surface(
        onClick = onClick,
        shape = RoundedCornerShape(14.dp),
        color = BoxMeasureColors.CardSubtle,
        modifier = Modifier.fillMaxWidth()
    ) {
        Row(
            modifier = Modifier.fillMaxWidth().padding(12.dp),
            horizontalArrangement = Arrangement.spacedBy(12.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            Surface(
                shape = RoundedCornerShape(12.dp),
                color = BoxMeasureColors.PrimaryContainer,
                modifier = Modifier.size(38.dp)
            ) {
                Box(contentAlignment = Alignment.Center) {
                    NavGlyphIcon(glyph, BoxMeasureColors.PrimaryBlue, Modifier.size(20.dp))
                }
            }
            Column(modifier = Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                Text(title, fontWeight = FontWeight.Bold, fontSize = 13.sp, color = BoxMeasureColors.SlateDark)
                Text(description, style = MaterialTheme.typography.bodySmall, color = BoxMeasureColors.SlateMuted)
            }
            Text("\u203A", fontSize = 20.sp, fontWeight = FontWeight.Bold, color = BoxMeasureColors.SlateMuted)
        }
    }
}

@Composable
internal fun StatusRow(label: String, value: String, ok: Boolean) {
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically
    ) {
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Box(
                modifier = Modifier
                    .size(9.dp)
                    .clip(CircleShape)
                    .background(if (ok) Color(0xFF22C55E) else Color(0xFFF59E0B))
            )
            Text(label, style = MaterialTheme.typography.bodyMedium)
        }
        Text(
            value,
            style = MaterialTheme.typography.bodySmall,
            color = if (ok) Color(0xFF16A34A) else Color(0xFFD97706),
            fontWeight = FontWeight.Medium
        )
    }
}

@Composable
private fun PermissionPrompt(onRequest: () -> Unit) {
    Column(
        modifier = Modifier.fillMaxSize().padding(24.dp),
        verticalArrangement = Arrangement.Center,
        horizontalAlignment = Alignment.CenterHorizontally
    ) {
        Text("Camera permission is required for live box scanning.")
        Spacer(Modifier.height(12.dp))
        Button(onClick = onRequest) { Text("Grant Camera Permission") }
    }
}

@Suppress("DEPRECATION")
private fun getDisplayRotation(context: Context): Int {
    val wm = context.getSystemService(Context.WINDOW_SERVICE) as? WindowManager
    return wm?.defaultDisplay?.rotation ?: Surface.ROTATION_0
}

@Composable
private fun LiveScanScreen(
    arCoreManager: ArCoreManager,
    arSupport: ArSupportStatus,
    detector: OnDeviceBoxDetector,
    measurementEngine: MetricMeasurementEngine,
    settings: AppSettings = AppSettings(),
    onPoseObserved: (ArFramePose, Int, Int) -> Unit,
    onOpenHistory: () -> Unit,
    onBackHome: () -> Unit,
    onMeasured: (MeasurementResult) -> Unit
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val mainHandler = remember { Handler(Looper.getMainLooper()) }
    val inferenceExecutor = remember { Executors.newSingleThreadExecutor() }
    val isInferring = remember { AtomicBoolean(false) }
    val lastPublishedTs = remember { AtomicLong(0L) }
    val backgroundRenderer = remember { ArCoreBackgroundRenderer() }
    val measureScope = rememberCoroutineScope()

    var uiSnapshot by remember { mutableStateOf(LiveScanUiSnapshot()) }
    val observations = remember { mutableStateListOf<TrackedObservation>() }
    val capturedObsRef = remember { AtomicReference<List<TrackedObservation>>(emptyList()) }
    val liveQualityGate = remember(settings) { settings.toQualityGate() }
    val minBaselineMeters = settings.minBaselineCm / 100f
    val smoothedLiveDimsRef = remember { AtomicReference<Triple<Float, Float, Float>?>(null) }
    var lastCapturedYuv by remember { mutableStateOf<YuvFrameSnapshot?>(null) }
    var lastCapturedDetection by remember { mutableStateOf<DetectionResult?>(null) }
    var lastPlaneYuv by remember { mutableStateOf<YuvFrameSnapshot?>(null) }
    var lastPlaneDetection by remember { mutableStateOf<DetectionResult?>(null) }
    var captureBanner by remember { mutableStateOf<String?>(null) }
    var isMeasuring by remember { mutableStateOf(false) }
    var torchOn by remember { mutableStateOf(false) }
    var containerSize by remember { mutableStateOf(IntSize.Zero) }
    var glSurfaceViewRef by remember { mutableStateOf<GLSurfaceView?>(null) }
    val modelAvailable = remember { detector.isModelAvailable() }

    val triggerQuickOrPlane3d: () -> Unit = {
        val obsCopy = observations.toList()
        val planeObs = obsCopy.lastOrNull { it.pose.planeYWorld != null } ?: uiSnapshot.livePlaneObservation
        val quickObs = uiSnapshot.liveQuickObservation ?: obsCopy.lastOrNull()
        val targetObs = planeObs ?: quickObs
        if (targetObs != null) {
            val targetYuv = when {
                planeObs != null && obsCopy.any { it === planeObs } && lastPlaneYuv != null -> lastPlaneYuv
                planeObs != null && uiSnapshot.livePlaneYuvSnapshot != null -> uiSnapshot.livePlaneYuvSnapshot
                uiSnapshot.liveQuickYuvSnapshot != null -> uiSnapshot.liveQuickYuvSnapshot
                else -> lastCapturedYuv
            }
            val depthHint = uiSnapshot.liveQuickDepthMeters ?: targetObs.pose.depthCenterMeters
            val learnedLatency = uiSnapshot.learnedLatencyMs
            isMeasuring = true
            captureBanner = null
            uiSnapshot = uiSnapshot.copy(stage = ProcessingStage.FITTING_CUBOID)
            measureScope.launch {
                val finalResult = withContext(Dispatchers.Default) {
                    val strictB = if (targetObs.pose.planeYWorld != null) {
                        measurementEngine.measureSingleView(targetObs)
                    } else {
                        null
                    }
                    val primary = if (strictB != null && strictB.qualityReport.accepted) {
                        strictB
                    } else {
                        measurementEngine.measureQuick3d(targetObs, depthHint)
                    }
                    val previewPair = saveCapturedPreviewAndCompare(
                        context = context,
                        scanId = primary.id,
                        yuv = targetYuv,
                        learnedDet = targetObs.detection,
                        learnedLatencyMs = learnedLatency
                    )
                    val (fallbackDispW, fallbackDispH) = targetYuv?.let {
                        CameraAnalyzer.rotatedDimensions(it.width, it.height, it.rotationDeg)
                    } ?: (primary.previewWidth to primary.previewHeight)
                    primary.copy(
                        previewImagePath = previewPair.first,
                        previewWidth = if (primary.previewWidth > 0) primary.previewWidth else fallbackDispW,
                        previewHeight = if (primary.previewHeight > 0) primary.previewHeight else fallbackDispH,
                        reprojectedCorners2d = primary.reprojectedCorners2d,
                        detectorComparison = previewPair.second
                    )
                }
                isMeasuring = false
                uiSnapshot = uiSnapshot.copy(stage = ProcessingStage.DONE)
                onMeasured(finalResult)
            }
        }
    }

    val triggerMultiView: () -> Unit = {
        val obsCopy = observations.toList()
        if (obsCopy.size >= 2) {
            val planeObs = obsCopy.lastOrNull { it.pose.planeYWorld != null }
            val yuvCopy = lastCapturedYuv
            val detCopy = lastCapturedDetection
            val learnedLatency = uiSnapshot.learnedLatencyMs
            isMeasuring = true
            captureBanner = null
            uiSnapshot = uiSnapshot.copy(stage = ProcessingStage.FITTING_CUBOID)
            measureScope.launch {
                val finalResult = withContext(Dispatchers.Default) {
                    val primary = measurementEngine.measure(obsCopy)
                    var methodBSummary: MethodComparisonSummary? = null
                    if (planeObs != null) {
                        val tB0 = System.nanoTime()
                        val resB = measurementEngine.measureSingleView(planeObs)
                        val latB = maxOf(1L, (System.nanoTime() - tB0) / 1_000_000L)
                        methodBSummary = MethodComparisonSummary(
                            methodName = resB.measurementMethod,
                            accepted = resB.qualityReport.accepted,
                            reasonCode = resB.qualityReport.reason.name,
                            lengthCm = resB.lengthCm,
                            widthCm = resB.widthCm,
                            heightCm = resB.heightCm,
                            volumetricWeightKg = resB.volumetricWeightKg,
                            latencyMs = latB
                        )
                    }
                    val previewPair = saveCapturedPreviewAndCompare(
                        context = context,
                        scanId = primary.id,
                        yuv = yuvCopy,
                        learnedDet = detCopy,
                        learnedLatencyMs = learnedLatency
                    )
                    val (fallbackDispW, fallbackDispH) = yuvCopy?.let {
                        CameraAnalyzer.rotatedDimensions(it.width, it.height, it.rotationDeg)
                    } ?: (primary.previewWidth to primary.previewHeight)
                    primary.copy(
                        previewImagePath = previewPair.first,
                        previewWidth = if (primary.previewWidth > 0) primary.previewWidth else fallbackDispW,
                        previewHeight = if (primary.previewHeight > 0) primary.previewHeight else fallbackDispH,
                        reprojectedCorners2d = primary.reprojectedCorners2d,
                        methodBComparison = methodBSummary,
                        detectorComparison = previewPair.second
                    )
                }
                isMeasuring = false
                uiSnapshot = uiSnapshot.copy(stage = ProcessingStage.DONE)
                onMeasured(finalResult)
            }
        }
    }

    DisposableEffect(lifecycleOwner) {
        val observer = LifecycleEventObserver { _, event ->
            when (event) {
                Lifecycle.Event.ON_RESUME -> {
                    val res = arCoreManager.resume()
                    if (res.isFailure) {
                        val msg = res.exceptionOrNull()?.message ?: "ARCore resume failed"
                        mainHandler.post { uiSnapshot = uiSnapshot.copy(errorMessage = "ARCore error: $msg") }
                    }
                    glSurfaceViewRef?.onResume()
                }
                Lifecycle.Event.ON_PAUSE -> {
                    torchOn = false
                    arCoreManager.setTorchEnabled(false)
                    glSurfaceViewRef?.onPause()
                    arCoreManager.pause()
                }
                Lifecycle.Event.ON_DESTROY -> {
                    arCoreManager.setTorchEnabled(false)
                    arCoreManager.pause()
                }
                else -> Unit
            }
        }
        lifecycleOwner.lifecycle.addObserver(observer)
        onDispose {
            lifecycleOwner.lifecycle.removeObserver(observer)
            arCoreManager.setTorchEnabled(false)
            arCoreManager.pause()
            glSurfaceViewRef?.queueEvent { backgroundRenderer.release() }
            inferenceExecutor.shutdownNow()
        }
    }

    Box(modifier = Modifier.fillMaxSize().onSizeChanged { containerSize = it }) {
        if (arSupport is ArSupportStatus.SupportedInstalled) {
            AndroidView(
                modifier = Modifier.fillMaxSize(),
                factory = { ctx ->
                    GLSurfaceView(ctx).apply {
                        preserveEGLContextOnPause = true
                        setEGLContextClientVersion(2)
                        setRenderer(object : GLSurfaceView.Renderer {
                            override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
                                backgroundRenderer.createOnGlThread()
                                val initRes = arCoreManager.initializeSession(backgroundRenderer.textureId)
                                if (initRes.isFailure) {
                                    val msg = initRes.exceptionOrNull()?.message ?: "ARCore session initialization failed"
                                    mainHandler.post { uiSnapshot = uiSnapshot.copy(errorMessage = "ARCore error: $msg") }
                                    return
                                }
                                val resRes = arCoreManager.resume()
                                if (resRes.isFailure) {
                                    val msg = resRes.exceptionOrNull()?.message ?: "ARCore camera resume failed"
                                    mainHandler.post { uiSnapshot = uiSnapshot.copy(errorMessage = "ARCore error: $msg") }
                                }
                            }

                            override fun onSurfaceChanged(gl: GL10?, width: Int, height: Int) {
                                GLES20.glViewport(0, 0, width, height)
                                arCoreManager.setDisplayGeometry(getDisplayRotation(ctx), width, height)
                            }

                            override fun onDrawFrame(gl: GL10?) {
                                GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT or GLES20.GL_DEPTH_BUFFER_BIT)
                                val frame = arCoreManager.updateFrame() ?: return
                                backgroundRenderer.draw(frame)

                                if (!isInferring.compareAndSet(false, true)) return
                                val acquired = arCoreManager.acquirePoseAndRawFrame(frame)
                                if (acquired == null) {
                                    isInferring.set(false)
                                    return
                                }

                                inferenceExecutor.execute {
                                    try {
                                        val analyzed = CameraAnalyzer.analyzeYuvSnapshot(acquired.yuvSnapshot) ?: return@execute
                                        val tDet0 = System.nanoTime()
                                        val displayDet = detector.detect(analyzed.bitmap)
                                        val learnedMs = maxOf(1L, (System.nanoTime() - tDet0) / 1_000_000L)
                                        val sensorDet = displayDet?.let {
                                            ArCoreManager.unrotateDetectionToSensor(
                                                det = it,
                                                sensorWidth = analyzed.sensorWidth,
                                                sensorHeight = analyzed.sensorHeight,
                                                rotationDeg = analyzed.rotationDeg
                                            )
                                        }
                                        val roiBlur = if (sensorDet != null) {
                                            CameraAnalyzer.computeRoiSharpness(
                                                yBytes = acquired.yuvSnapshot.yBytes,
                                                stride = acquired.yuvSnapshot.yRowStride,
                                                w = analyzed.sensorWidth,
                                                h = analyzed.sensorHeight,
                                                roiLeft = sensorDet.bboxLeft.toInt(),
                                                roiTop = sensorDet.bboxTop.toInt(),
                                                roiRight = sensorDet.bboxRight.toInt(),
                                                roiBottom = sensorDet.bboxBottom.toInt()
                                            )
                                        } else {
                                            analyzed.blurScore
                                        }
                                        val overlayDet = sensorDet?.let {
                                            ArCoreManager.mapSensorDetectionToView(it, acquired.viewTransform)
                                        }
                                        val rawPose = acquired.pose
                                        val boxDepthMeters = if (sensorDet != null) {
                                            acquired.depthSnapshot?.sampleMedianMeters(
                                                bboxLeft = sensorDet.bboxLeft,
                                                bboxTop = sensorDet.bboxTop,
                                                bboxRight = sensorDet.bboxRight,
                                                bboxBottom = sensorDet.bboxBottom,
                                                sensorWidth = analyzed.sensorWidth,
                                                sensorHeight = analyzed.sensorHeight
                                            ) ?: acquired.hitDepthMeters ?: rawPose.depthCenterMeters
                                        } else {
                                            acquired.hitDepthMeters ?: rawPose.depthCenterMeters
                                        }
                                        val pose = if (boxDepthMeters != null) {
                                            rawPose.copy(depthCenterMeters = boxDepthMeters)
                                        } else {
                                            rawPose
                                        }
                                        val liveTruncated = sensorDet?.let {
                                            liveQualityGate.isTruncated(it, analyzed.sensorWidth, analyzed.sensorHeight)
                                        } ?: false
                                        val validTopo = sensorDet != null &&
                                            sensorDet.category.isSupported() &&
                                            sensorDet.corners.size == 8 &&
                                            CuboidGeometry.validateCornerTopology(sensorDet.corners)
                                        val capList = capturedObsRef.get()
                                        val hasMvReady = capList.size >= 2 && measurementEngine.computeBaselineMeters(capList) >= minBaselineMeters
                                        val liveBanner = when {
                                            !pose.isTracking -> "Move slowly over a lit textured surface"
                                            sensorDet == null -> "Point camera at a book or cereal box"
                                            !sensorDet.category.isSupported() -> "Unsupported (${sensorDet.category.name}) — point at book or box"
                                            hasMvReady -> "Multi-View AR ready (${capList.size} views) · Tap Multi-View (A)"
                                            validTopo && settings.preferredCaptureMode == "METHOD_A" ->
                                                "Tap + Capture (${capList.size}) & move %.0f cm for Method A".format(settings.minBaselineCm)
                                            validTopo -> "Single-View 3D ready · View now or move for AR Multi-View"
                                            else -> "Keep the entire box clearly visible"
                                        }

                                        var live3dOverlay: DetectionResult? = null
                                        var liveDims: Triple<Float, Float, Float>? = null
                                        var liveRatio: Triple<Float, Float, Float>? = null
                                        var liveHasMetric = false
                                        var liveDepth: Float? = boxDepthMeters
                                        var liveVw: Float? = null
                                        var liveMethodTag: String? = null
                                        var liveModeBadge = "QUICK 3D"
                                        var livePlaneObs: TrackedObservation? = null
                                        var livePlaneYuv: YuvFrameSnapshot? = null
                                        var liveQuickObs: TrackedObservation? = null
                                        var liveQuickYuv: YuvFrameSnapshot? = null

                                        if (pose.isTracking && validTopo) {
                                            val curObs = TrackedObservation(
                                                detection = sensorDet,
                                                pose = pose,
                                                imageWidth = analyzed.sensorWidth,
                                                imageHeight = analyzed.sensorHeight,
                                                blurScore = roiBlur,
                                                displayWidth = analyzed.width,
                                                displayHeight = analyzed.height,
                                                rotationDeg = analyzed.rotationDeg
                                            )
                                            liveQuickObs = curObs
                                            liveQuickYuv = acquired.yuvSnapshot
                                            if (pose.planeYWorld != null && !liveTruncated && roiBlur >= settings.minBlurScore) {
                                                livePlaneObs = curObs
                                                livePlaneYuv = acquired.yuvSnapshot
                                            }
                                            val combinedObs = capList + curObs
                                            val mvBaseline = measurementEngine.computeBaselineMeters(combinedObs)
                                            val mvSpanOk = combinedObs.size >= 2 &&
                                                (combinedObs.last().pose.timestampNs - combinedObs.first().pose.timestampNs) <= 45_000_000_000L
                                            val mvFit = if (mvSpanOk && mvBaseline >= minBaselineMeters && !liveTruncated && roiBlur >= settings.minBlurScore) {
                                                CuboidGeometry.reconstructWorldCuboid(combinedObs)
                                            } else {
                                                null
                                            }

                                            var fitVerts: List<Vec3>? = null
                                            if (mvFit != null && mvFit.second <= 0.05f) {
                                                fitVerts = mvFit.first
                                                liveMethodTag = "AR MULTI-VIEW"
                                                liveModeBadge = "AR 6-DoF"
                                                liveHasMetric = true
                                                liveDepth = CuboidGeometry.distance3d(
                                                    pose.cameraPositionWorld,
                                                    CuboidGeometry.centroid(mvFit.first)
                                                )
                                            } else {
                                                val quickFit = CuboidGeometry.reconstructQuick3D(curObs, boxDepthMeters)
                                                if (quickFit != null) {
                                                    fitVerts = quickFit.verticesWorld
                                                    liveHasMetric = quickFit.hasMetricScale
                                                    liveDepth = quickFit.depthMeters
                                                    liveRatio = quickFit.ratioLwh
                                                    when (quickFit.scaleSource) {
                                                        "ARCORE_PLANE" -> {
                                                            liveMethodTag = "PLANE 3D"
                                                            liveModeBadge = "AR 6-DoF"
                                                        }
                                                        "ARCORE_DEPTH_API" -> {
                                                            liveMethodTag = "AR DEPTH"
                                                            liveModeBadge = "QUICK 3D"
                                                        }
                                                        else -> {
                                                            liveMethodTag = "QUICK 3D (SCALE UNCERTAIN)"
                                                            liveModeBadge = "QUICK 3D"
                                                        }
                                                    }
                                                }
                                            }

                                            if (fitVerts != null) {
                                                val rawDims = CuboidGeometry.dimensionsCmFromVertices(fitVerts)
                                                val maxD = maxOf(1f, rawDims.first)
                                                if (liveRatio == null) {
                                                    liveRatio = Triple(1f, rawDims.second / maxD, rawDims.third / maxD)
                                                }
                                                if (liveQualityGate.checkDimensionBounds(rawDims.first, rawDims.second, rawDims.third)) {
                                                    val prev = smoothedLiveDimsRef.get()
                                                    val smoothed = if (prev != null &&
                                                        kotlin.math.abs(rawDims.first - prev.first) / maxOf(1f, prev.first) <= 0.35f &&
                                                        kotlin.math.abs(rawDims.second - prev.second) / maxOf(1f, prev.second) <= 0.35f &&
                                                        kotlin.math.abs(rawDims.third - prev.third) / maxOf(1f, prev.third) <= 0.35f
                                                    ) {
                                                        Triple(
                                                            prev.first * 0.65f + rawDims.first * 0.35f,
                                                            prev.second * 0.65f + rawDims.second * 0.35f,
                                                            prev.third * 0.65f + rawDims.third * 0.35f
                                                        )
                                                    } else {
                                                        rawDims
                                                    }
                                                    smoothedLiveDimsRef.set(smoothed)
                                                    liveDims = smoothed
                                                    liveVw = CuboidGeometry.computeVolumetricWeightKg(
                                                        smoothed.first,
                                                        smoothed.second,
                                                        smoothed.third,
                                                        divisor = settings.volumetricDivisor
                                                    )

                                                    val projViewCorners = ArrayList<Corner2D>(8)
                                                    var allVisible = true
                                                    for (i in 0 until 8) {
                                                        val sp = CuboidGeometry.projectWorldPoint(fitVerts[i], pose)
                                                        if (sp == null) {
                                                            allVisible = false
                                                            break
                                                        }
                                                        val (vx, vy) = acquired.viewTransform.mapSensorPoint(sp.x, sp.y)
                                                        if (!vx.isFinite() || !vy.isFinite()) {
                                                            allVisible = false
                                                            break
                                                        }
                                                        projViewCorners.add(Corner2D(i, vx, vy, 1f, false))
                                                    }
                                                    if (allVisible && projViewCorners.size == 8) {
                                                        live3dOverlay = DetectionResult(
                                                            category = sensorDet.category,
                                                            classConfidence = sensorDet.classConfidence,
                                                            bboxLeft = projViewCorners.minOf { it.x },
                                                            bboxTop = projViewCorners.minOf { it.y },
                                                            bboxRight = projViewCorners.maxOf { it.x },
                                                            bboxBottom = projViewCorners.maxOf { it.y },
                                                            corners = projViewCorners
                                                        )
                                                    }
                                                }
                                            }
                                        } else if (!pose.isTracking || sensorDet == null) {
                                            smoothedLiveDimsRef.set(null)
                                        }

                                        val nextState = when {
                                            !pose.isTracking -> ScanState.TRACKING_LOST
                                            sensorDet == null -> ScanState.SEARCHING
                                            !sensorDet.category.isSupported() -> ScanState.UNSUPPORTED_OBJECT
                                            liveTruncated -> ScanState.KEEP_OBJECT_VISIBLE
                                            else -> ScanState.OBJECT_DETECTED
                                        }
                                        val ts = analyzed.timestampNs
                                        if (ts >= lastPublishedTs.get()) {
                                            lastPublishedTs.set(ts)
                                            val snap = LiveScanUiSnapshot(
                                                detection = sensorDet,
                                                overlayDetection = if (pose.isTracking) overlayDet else null,
                                                live3dOverlayDetection = if (pose.isTracking) live3dOverlay else null,
                                                liveDimensionsCm = liveDims,
                                                liveRatioLwh = liveRatio,
                                                liveHasMetricScale = liveHasMetric,
                                                liveDepthMeters = liveDepth,
                                                liveVolWeightKg = liveVw,
                                                live3dMethod = liveMethodTag,
                                                liveModeChip = liveModeBadge,
                                                liveBannerText = liveBanner,
                                                liveIsTruncated = liveTruncated,
                                                livePlaneObservation = livePlaneObs,
                                                livePlaneYuvSnapshot = livePlaneYuv,
                                                liveQuickObservation = liveQuickObs,
                                                liveQuickYuvSnapshot = liveQuickYuv,
                                                liveQuickDepthMeters = boxDepthMeters,
                                                pose = pose,
                                                blurScore = roiBlur,
                                                learnedLatencyMs = learnedMs,
                                                frameWidth = analyzed.sensorWidth,
                                                frameHeight = analyzed.sensorHeight,
                                                displayWidth = analyzed.width,
                                                displayHeight = analyzed.height,
                                                rotationDeg = analyzed.rotationDeg,
                                                viewWidth = acquired.viewTransform.viewWidth,
                                                viewHeight = acquired.viewTransform.viewHeight,
                                                scanState = nextState,
                                                stage = if (isMeasuring) uiSnapshot.stage else ProcessingStage.IDLE,
                                                timestampNs = ts,
                                                captureYuvSnapshot = acquired.yuvSnapshot
                                            )
                                            mainHandler.post {
                                                if (pose.isTracking) {
                                                    onPoseObserved(pose, analyzed.sensorWidth, analyzed.sensorHeight)
                                                }
                                                uiSnapshot = snap
                                            }
                                        }
                                    } finally {
                                        isInferring.set(false)
                                    }
                                }
                            }
                        })
                        renderMode = GLSurfaceView.RENDERMODE_CONTINUOUSLY
                        glSurfaceViewRef = this
                    }
                }
            )
        } else {
            // ARCore unsupported fallback: camera preview only, metric measurement disabled
            AndroidView(
                modifier = Modifier.fillMaxSize(),
                factory = { ctx ->
                    val previewView = PreviewView(ctx)
                    val future = ProcessCameraProvider.getInstance(ctx)
                    future.addListener({
                        val provider = future.get()
                        val preview = Preview.Builder().build().also {
                            it.surfaceProvider = previewView.surfaceProvider
                        }
                        provider.unbindAll()
                        provider.bindToLifecycle(lifecycleOwner, CameraSelector.DEFAULT_BACK_CAMERA, preview)
                    }, ContextCompat.getMainExecutor(ctx))
                    previewView
                }
            )
        }

        val activeWireframeDet = if (uiSnapshot.pose?.isTracking == true) {
            uiSnapshot.live3dOverlayDetection ?: uiSnapshot.overlayDetection
        } else {
            null
        }
        WireframeOverlay(
            detection = activeWireframeDet,
            imageWidth = uiSnapshot.viewWidth,
            imageHeight = uiSnapshot.viewHeight,
            overrideEdgeColor = when {
                activeWireframeDet == null -> null
                !activeWireframeDet.category.isSupported() -> Color(0xFFEF4444)
                else -> Color(0xFF4F46E5)
            },
            strokeWidthPx = 4.5f,
            drawCornerDots = true,
            modifier = Modifier.fillMaxSize()
        )

        val topDet = uiSnapshot.detection
        val topTracking = uiSnapshot.pose?.isTracking == true

        // Floating white label badge anchored directly above the detected 3D box
        val labelTarget = if (topTracking) (uiSnapshot.live3dOverlayDetection ?: uiSnapshot.overlayDetection) else null
        if (labelTarget != null && topDet != null && containerSize.width > 0 && containerSize.height > 0 && uiSnapshot.viewWidth > 0 && uiSnapshot.viewHeight > 0) {
            val scaleX = containerSize.width.toFloat() / uiSnapshot.viewWidth.toFloat()
            val scaleY = containerSize.height.toFloat() / uiSnapshot.viewHeight.toFloat()
            val boxCenterX = ((labelTarget.bboxLeft + labelTarget.bboxRight) * 0.5f * scaleX).roundToInt()
            val boxTopY = (labelTarget.bboxTop * scaleY).roundToInt()
            val cardWApprox = (containerSize.width * 0.62f).roundToInt()
            val clampedX = (boxCenterX - cardWApprox / 2).coerceIn(24, maxOf(24, containerSize.width - cardWApprox - 24))
            val minY = (containerSize.height * 0.16f).roundToInt()
            val maxY = (containerSize.height * 0.72f).roundToInt()
            val clampedY = (boxTopY - 110).coerceIn(minY, maxOf(minY, maxY))

            Surface(
                modifier = Modifier
                    .offset { IntOffset(clampedX, clampedY) }
                    .width(236.dp),
                shape = RoundedCornerShape(14.dp),
                color = Color(0xF5FFFFFF),
                shadowElevation = 6.dp
            ) {
                Column(modifier = Modifier.padding(horizontal = 12.dp, vertical = 8.dp)) {
                    val headerText = if (topDet.category.isSupported()) {
                        "${topDet.category.name} \u00B7 ${uiSnapshot.live3dMethod ?: "QUICK 3D"}"
                    } else {
                        "${topDet.category.name} \u00B7 UNSUPPORTED"
                    }
                    Text(
                        headerText,
                        color = if (topDet.category.isSupported()) Color(0xFF4338CA) else Color(0xFFDC2626),
                        fontSize = 11.sp,
                        fontWeight = FontWeight.Bold,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                    val ratio = uiSnapshot.liveRatioLwh
                    val dims = uiSnapshot.liveDimensionsCm
                    val detailText = when {
                        !topDet.category.isSupported() -> "Only BOOK & CEREAL_BOX supported"
                        uiSnapshot.liveHasMetricScale && dims != null ->
                            "~%.1f \u00D7 %.1f \u00D7 %.1f cm".format(dims.first, dims.second, dims.third)
                        ratio != null ->
                            "Ratio 1.00 : %.2f : %.2f".format(ratio.second, ratio.third)
                        else ->
                            "Estimating 3D pose..."
                    }
                    Text(
                        detailText,
                        color = Color(0xFF0F172A),
                        fontSize = 13.sp,
                        fontWeight = FontWeight.Bold,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                }
            }
        }

        // Top floating pill header matching modern AR Measure look
        Column(
            modifier = Modifier
                .align(Alignment.TopCenter)
                .fillMaxWidth()
                .statusBarsPadding()
                .padding(horizontal = 14.dp, vertical = 10.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Surface(
                    shape = RoundedCornerShape(24.dp),
                    color = Color(0xECFFFFFF),
                    shadowElevation = 4.dp
                ) {
                    Row(
                        modifier = Modifier.padding(horizontal = 12.dp, vertical = 8.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(7.dp)
                    ) {
                        Box(
                            modifier = Modifier
                                .size(8.dp)
                                .clip(CircleShape)
                                .background(if (topTracking) Color(0xFF4F46E5) else Color(0xFFF59E0B))
                        )
                        Text(
                            "BoxMeasure AR",
                            color = Color(0xFF0F172A),
                            fontSize = 13.sp,
                            fontWeight = FontWeight.SemiBold
                        )
                        Text(
                            uiSnapshot.liveModeChip,
                            color = Color(0xFF4338CA),
                            fontSize = 11.sp,
                            fontWeight = FontWeight.Bold
                        )
                    }
                }

                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    Surface(
                        onClick = { torchOn = arCoreManager.setTorchEnabled(!torchOn) },
                        shape = CircleShape,
                        color = if (torchOn) Color(0xFFFEF08A) else Color(0xECFFFFFF),
                        shadowElevation = 4.dp
                    ) {
                        Box(modifier = Modifier.size(38.dp), contentAlignment = Alignment.Center) {
                            Text("\u26A1", fontSize = 15.sp, color = Color(0xFF0F172A))
                        }
                    }
                    Surface(
                        onClick = onOpenHistory,
                        shape = CircleShape,
                        color = Color(0xECFFFFFF),
                        shadowElevation = 4.dp
                    ) {
                        Box(modifier = Modifier.size(38.dp), contentAlignment = Alignment.Center) {
                            NavGlyphIcon(NavGlyph.HISTORY, BoxMeasureColors.SlateDark, Modifier.size(18.dp))
                        }
                    }
                    Surface(
                        onClick = onBackHome,
                        shape = CircleShape,
                        color = Color(0xECFFFFFF),
                        shadowElevation = 4.dp
                    ) {
                        Box(modifier = Modifier.size(38.dp), contentAlignment = Alignment.Center) {
                            Text("\u2715", fontSize = 14.sp, fontWeight = FontWeight.Bold, color = Color(0xFF0F172A))
                        }
                    }
                }
            }

            Surface(
                shape = RoundedCornerShape(18.dp),
                color = Color(0xECFFFFFF),
                shadowElevation = 3.dp
            ) {
                Text(
                    captureBanner ?: uiSnapshot.liveBannerText,
                    color = Color(0xFF1E293B),
                    fontSize = 12.sp,
                    fontWeight = FontWeight.Medium,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                    modifier = Modifier.padding(horizontal = 14.dp, vertical = 7.dp)
                )
            }
        }

        // Compact floating bottom action dock
        val curBaselineM = measurementEngine.computeBaselineMeters(observations)
        val hasSupportedBox = uiSnapshot.detection?.category?.isSupported() == true && uiSnapshot.pose?.isTracking == true
        val quickReady = !isMeasuring && (uiSnapshot.liveQuickObservation != null || uiSnapshot.livePlaneObservation != null || observations.isNotEmpty())
        Column(
            modifier = Modifier
                .align(Alignment.BottomCenter)
                .fillMaxWidth()
                .navigationBarsPadding()
                .padding(horizontal = 16.dp, vertical = 16.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            if (arSupport !is ArSupportStatus.SupportedInstalled) {
                Surface(shape = RoundedCornerShape(12.dp), color = Color(0xD90F172A)) {
                    Text(
                        "ARCore unavailable — metric measurement disabled",
                        color = Color(0xFFFBBF24),
                        fontSize = 12.sp,
                        modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp)
                    )
                }
            } else if (!modelAvailable) {
                Surface(shape = RoundedCornerShape(12.dp), color = Color(0xD90F172A)) {
                    Text(
                        "MODEL_NOT_AVAILABLE — add assets/box_corner_multiclass.tflite",
                        color = Color(0xFFFBBF24),
                        fontSize = 12.sp,
                        modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp)
                    )
                }
            }
            uiSnapshot.errorMessage?.let { err ->
                Surface(shape = RoundedCornerShape(12.dp), color = Color(0xD97F1D1D)) {
                    Text(err, color = Color.White, fontSize = 12.sp, modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp))
                }
            }
            if (isMeasuring || uiSnapshot.stage != ProcessingStage.IDLE) {
                Surface(shape = RoundedCornerShape(12.dp), color = Color(0xCC0F172A)) {
                    Column(modifier = Modifier.padding(horizontal = 14.dp, vertical = 8.dp), horizontalAlignment = Alignment.CenterHorizontally) {
                        LinearProgressIndicator(progress = { uiSnapshot.stage.progress }, modifier = Modifier.width(180.dp))
                        Spacer(Modifier.height(4.dp))
                        Text(uiSnapshot.stage.label, color = Color.White, fontSize = 11.sp)
                    }
                }
            }

            // Primary floating dock matching screenshot: Reset circle + cobalt blue "View Quick 3D" pill
            Row(
                horizontalArrangement = Arrangement.spacedBy(12.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                Surface(
                    onClick = {
                        if (observations.isNotEmpty() && !isMeasuring) {
                            observations.clear()
                            capturedObsRef.set(emptyList())
                            lastCapturedYuv = null
                            lastCapturedDetection = null
                            lastPlaneYuv = null
                            lastPlaneDetection = null
                            captureBanner = null
                        }
                    },
                    shape = CircleShape,
                    color = if (observations.isNotEmpty()) Color(0xF5FFFFFF) else Color(0xBFFFFFFF),
                    shadowElevation = 4.dp
                ) {
                    Box(modifier = Modifier.size(48.dp), contentAlignment = Alignment.Center) {
                        Text(
                            "\u21BB",
                            fontSize = 20.sp,
                            fontWeight = FontWeight.Bold,
                            color = if (observations.isNotEmpty()) Color(0xFF0F172A) else Color(0xFF94A3B8)
                        )
                    }
                }

                Button(
                    onClick = triggerQuickOrPlane3d,
                    enabled = quickReady,
                    shape = RoundedCornerShape(28.dp),
                    colors = ButtonDefaults.buttonColors(
                        containerColor = Color(0xFF2563EB),
                        contentColor = Color.White,
                        disabledContainerColor = Color(0xBF334155),
                        disabledContentColor = Color(0xFFCBD5E1)
                    ),
                    contentPadding = PaddingValues(horizontal = 26.dp, vertical = 14.dp)
                ) {
                    Text("View Quick 3D", fontSize = 15.sp, fontWeight = FontWeight.SemiBold, maxLines = 1)
                }
            }

            // Compact Multi-View AR bar for Method A billing accuracy
            Surface(
                shape = RoundedCornerShape(22.dp),
                color = Color(0xD90F172A)
            ) {
                Row(
                    modifier = Modifier.padding(horizontal = 10.dp, vertical = 6.dp),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    OutlinedButton(
                        enabled = !isMeasuring && modelAvailable && hasSupportedBox,
                        onClick = {
                            val det = uiSnapshot.detection ?: return@OutlinedButton
                            val pose = uiSnapshot.pose ?: return@OutlinedButton
                            val snapYuv = uiSnapshot.captureYuvSnapshot
                            observations.add(
                                TrackedObservation(
                                    detection = det,
                                    pose = pose,
                                    imageWidth = uiSnapshot.frameWidth,
                                    imageHeight = uiSnapshot.frameHeight,
                                    blurScore = uiSnapshot.blurScore,
                                    displayWidth = uiSnapshot.displayWidth,
                                    displayHeight = uiSnapshot.displayHeight,
                                    rotationDeg = uiSnapshot.rotationDeg
                                )
                            )
                            capturedObsRef.set(observations.toList())
                            lastCapturedYuv = snapYuv
                            lastCapturedDetection = det
                            if (pose.planeYWorld != null) {
                                lastPlaneYuv = snapYuv
                                lastPlaneDetection = det
                            }
                            val nextBaseline = measurementEngine.computeBaselineMeters(observations)
                            captureBanner = when {
                                observations.size == 1 -> "View #1 captured · move sideways >= %.0f cm for View #2".format(settings.minBaselineCm)
                                nextBaseline < minBaselineMeters -> "View #${observations.size} saved (%.2f / %.2f m — move slightly more)".format(nextBaseline, minBaselineMeters)
                                else -> "Baseline %.2f m ready · tap Multi-View (A)!".format(nextBaseline)
                            }
                        },
                        contentPadding = PaddingValues(horizontal = 12.dp, vertical = 4.dp),
                        colors = ButtonDefaults.outlinedButtonColors(
                            contentColor = Color.White,
                            disabledContentColor = Color(0xFF64748B)
                        )
                    ) {
                        Text("+ Capture (${observations.size})", fontSize = 12.sp, maxLines = 1)
                    }

                    Button(
                        enabled = !isMeasuring && observations.size >= 2,
                        onClick = triggerMultiView,
                        contentPadding = PaddingValues(horizontal = 14.dp, vertical = 4.dp),
                        colors = ButtonDefaults.buttonColors(
                            containerColor = Color(0xFF16A34A),
                            contentColor = Color.White,
                            disabledContainerColor = Color(0xFF334155),
                            disabledContentColor = Color(0xFF94A3B8)
                        )
                    ) {
                        Text(
                            "Multi-View %.2fm".format(curBaselineM),
                            fontSize = 12.sp,
                            maxLines = 1
                        )
                    }
                }
            }
        }
    }
}

private fun saveCapturedPreviewAndCompare(
    context: Context,
    scanId: String,
    yuv: YuvFrameSnapshot?,
    learnedDet: DetectionResult?,
    learnedLatencyMs: Long
): Pair<String?, com.boxmeasure.ai.common.DetectorComparisonSummary?> {
    if (yuv == null) return null to null
    val bmp = CameraAnalyzer.yuvSnapshotToBitmapDirect(yuv, reusePooled = false) ?: return null to null
    val displayDet = learnedDet?.let {
        ArCoreManager.rotateSensorDetectionToDisplay(it, yuv.width, yuv.height, yuv.rotationDeg)
    }
    return try {
        val f2Comp = runCatching {
            ClassicalBoxDetector.detectForComparison(bmp, displayDet, learnedLatencyMs)
        }.getOrNull()
        val dir = File(context.filesDir, "scan_previews").apply { mkdirs() }
        val outFile = File(dir, "$scanId.jpg")
        FileOutputStream(outFile).use { fos ->
            bmp.compress(Bitmap.CompressFormat.JPEG, 92, fos)
        }
        outFile.absolutePath to f2Comp
    } catch (_: Exception) {
        null to null
    } finally {
        bmp.recycle()
    }
}

@Composable
private fun MeasuredPhotoOverlayCard(
    previewImagePath: String?,
    previewWidth: Int,
    previewHeight: Int,
    accepted: Boolean,
    category: ObjectCategory,
    classConfidence: Float,
    reprojectedCorners2d: List<Corner2D>,
    classicalComparison: DetectorComparisonSummary? = null
) {
    val bitmap = remember(previewImagePath) {
        previewImagePath?.let { p -> if (File(p).isFile) BitmapFactory.decodeFile(p) else null }
    }
    if (bitmap != null) {
        val imgW = previewWidth.takeIf { it > 0 } ?: bitmap.width
        val imgH = previewHeight.takeIf { it > 0 } ?: bitmap.height
        val aspect = (imgW.toFloat() / imgH.coerceAtLeast(1).toFloat()).coerceIn(0.25f, 4.0f)
        Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
            Text(
                if (accepted) "F6 Reprojected Frame & 3D AR Wireframe" else "Captured View (Rejected \u2014 No Wireframe)",
                style = MaterialTheme.typography.labelLarge
            )
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .aspectRatio(aspect)
                    .background(Color(0xFF0F172A))
            ) {
                Image(
                    bitmap = bitmap.asImageBitmap(),
                    contentDescription = "Captured camera view",
                    contentScale = ContentScale.FillBounds,
                    modifier = Modifier.fillMaxSize()
                )
                if ((accepted && reprojectedCorners2d.size == 8) || classicalComparison != null) {
                    val overlayDet = if (accepted && reprojectedCorners2d.size == 8) {
                        DetectionResult(
                            category = category,
                            classConfidence = classConfidence,
                            bboxLeft = 0f,
                            bboxTop = 0f,
                            bboxRight = imgW.toFloat(),
                            bboxBottom = imgH.toFloat(),
                            corners = reprojectedCorners2d
                        )
                    } else null
                    WireframeOverlay(
                        detection = overlayDet,
                        imageWidth = imgW,
                        imageHeight = imgH,
                        overrideEdgeColor = Color(0xFF06B6D4),
                        strokeWidthPx = 5f,
                        classicalComparison = classicalComparison,
                        modifier = Modifier.matchParentSize()
                    )
                    Surface(
                        modifier = Modifier.align(Alignment.TopStart).padding(8.dp),
                        shape = RoundedCornerShape(10.dp),
                        color = Color(0xBF0F172A)
                    ) {
                        Text(
                            "3D AR Wireframe",
                            color = Color(0xFF22D3EE),
                            style = MaterialTheme.typography.labelSmall,
                            modifier = Modifier.padding(horizontal = 8.dp, vertical = 4.dp)
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun ResultScreen(
    result: MeasurementResult,
    settings: AppSettings = AppSettings(),
    onSave: (MeasurementResult) -> Unit,
    onBack: () -> Unit
) {
    val context = LocalContext.current
    var knownEdgeInput by remember(result.id) { mutableStateOf("") }
    var manualScaleFactor by remember(result.id) { mutableStateOf(1f) }
    var actualWeightInput by remember(result.id) { mutableStateOf(result.actualWeightKg?.toString() ?: "") }
    var savedFeedback by remember(result.id) { mutableStateOf(result.qualityReport.accepted && settings.autoSaveHistory) }
    var wireframeOnly by remember(result.id) { mutableStateOf(false) }
    var resetViewerCounter by remember(result.id) { mutableIntStateOf(0) }
    var showPhotoOverlay by remember(result.id) { mutableStateOf(!result.previewImagePath.isNullOrBlank()) }
    var showRawJson by remember(result.id) { mutableStateOf(false) }
    var exportStatus by remember(result.id) { mutableStateOf<Pair<Boolean, String>?>(null) }

    val scaledLength = result.lengthCm * manualScaleFactor
    val scaledWidth = result.widthCm * manualScaleFactor
    val scaledHeight = result.heightCm * manualScaleFactor
    val scaledVolume = CuboidGeometry.computeVolumeCm3(scaledLength, scaledWidth, scaledHeight)
    val scaledVw = CuboidGeometry.computeVolumetricWeightKg(
        scaledLength,
        scaledWidth,
        scaledHeight,
        divisor = settings.volumetricDivisor
    )
    val actualWeightKg = actualWeightInput.toFloatOrNull()?.takeIf { it > 0f }
    val billableWeightKg = CuboidGeometry.computeBillableWeightKg(scaledVw, actualWeightKg)
    val activeScaleSource = if (manualScaleFactor != 1f) "KNOWN_EDGE" else result.scaleSource
    val effectiveResult = result.copy(
        lengthCm = scaledLength,
        widthCm = scaledWidth,
        heightCm = scaledHeight,
        volumeCm3 = scaledVolume,
        volumetricWeightKg = scaledVw,
        actualWeightKg = actualWeightKg,
        billableWeightKg = billableWeightKg,
        scaleSource = activeScaleSource
    )

    androidx.compose.runtime.LaunchedEffect(result.id, manualScaleFactor, actualWeightKg, settings.volumetricDivisor) {
        if (result.qualityReport.accepted && settings.autoSaveHistory &&
            (manualScaleFactor != 1f || actualWeightKg != result.actualWeightKg || settings.volumetricDivisor != 5000f)
        ) {
            onSave(effectiveResult)
            savedFeedback = true
        }
    }

    val jsonLauncher = rememberLauncherForActivityResult(ActivityResultContracts.CreateDocument("application/json")) { uri ->
        if (uri != null) {
            JsonExporter.writeTextToUri(context, uri, JsonExporter.toJson(effectiveResult))
                .onSuccess { exportStatus = true to "Exported JSON report successfully." }
                .onFailure { err -> exportStatus = false to "JSON export failed: ${err.message ?: "I/O error"}" }
        }
    }
    val csvLauncher = rememberLauncherForActivityResult(ActivityResultContracts.CreateDocument("text/csv")) { uri ->
        if (uri != null) {
            JsonExporter.writeTextToUri(context, uri, JsonExporter.toCsv(effectiveResult))
                .onSuccess { exportStatus = true to "Exported CSV report successfully." }
                .onFailure { err -> exportStatus = false to "CSV export failed: ${err.message ?: "I/O error"}" }
        }
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(Color(0xFFF8FAFC))
            .verticalScroll(rememberScrollState())
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        if (result.qualityReport.accepted) {
            val methodEyebrow = when {
                result.scaleSource == OfflineVideoProcessor.VIDEO_SCALE_SOURCE -> "${result.category} \u00B7 OFFLINE VIDEO TEST"
                result.measurementMethod.contains("MULTIVIEW") -> "${result.category} \u00B7 MODE A MULTI-VIEW (F3)"
                result.scaleSource == "ARCORE_PLANE" -> "${result.category} \u00B7 MODE B PLANE (F4)"
                else -> "${result.category} \u00B7 MODE B SINGLE-VIEW (F4)"
            }
            val modelHeading = when {
                result.scaleSource == OfflineVideoProcessor.VIDEO_SCALE_SOURCE -> "Video 3D Model (${result.framesUsed} Keyframes)"
                result.framesUsed <= 1 -> "Quick 3D Model (1 Image)"
                else -> "Verified 3D Model (${result.framesUsed} Views)"
            }
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Column(modifier = Modifier.weight(1f).padding(end = 8.dp)) {
                    Text(
                        methodEyebrow,
                        color = Color(0xFF2563EB),
                        style = MaterialTheme.typography.labelSmall,
                        fontWeight = FontWeight.Bold
                    )
                    Text(
                        modelHeading,
                        color = Color(0xFF0F172A),
                        style = MaterialTheme.typography.titleLarge,
                        fontWeight = FontWeight.Bold
                    )
                    if (savedFeedback) {
                        Spacer(Modifier.height(4.dp))
                        StatusChipPill(
                            text = "SAVED TO HISTORY \u2713",
                            bgColor = BoxMeasureColors.SuccessBg,
                            textColor = BoxMeasureColors.SuccessText
                        )
                    }
                }
                Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    Surface(
                        onClick = { wireframeOnly = !wireframeOnly },
                        shape = RoundedCornerShape(16.dp),
                        color = if (wireframeOnly) Color(0xFFDBEAFE) else Color(0xFFE2E8F0)
                    ) {
                        Text(
                            if (wireframeOnly) "Shaded" else "Wireframe",
                            color = Color(0xFF0F172A),
                            fontSize = 12.sp,
                            fontWeight = FontWeight.Medium,
                            modifier = Modifier.padding(horizontal = 12.dp, vertical = 7.dp)
                        )
                    }
                    Surface(
                        onClick = { resetViewerCounter++ },
                        shape = RoundedCornerShape(16.dp),
                        color = Color(0xFFE2E8F0)
                    ) {
                        Text(
                            "Reset",
                            color = Color(0xFF0F172A),
                            fontSize = 12.sp,
                            fontWeight = FontWeight.Medium,
                            modifier = Modifier.padding(horizontal = 12.dp, vertical = 7.dp)
                        )
                    }
                }
            }

            Cuboid3DViewer(
                lengthCm = scaledLength,
                widthCm = scaledWidth,
                heightCm = scaledHeight,
                wireframeOnly = wireframeOnly,
                resetTrigger = resetViewerCounter,
                modifier = Modifier.fillMaxWidth().height(236.dp)
            )

            // Scale / Depth API Calibration card matching screenshot
            Surface(
                shape = RoundedCornerShape(16.dp),
                color = Color.White,
                border = BorderStroke(1.dp, Color(0xFFE2E8F0)),
                modifier = Modifier.fillMaxWidth()
            ) {
                Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    val scaleHeader = when {
                        manualScaleFactor != 1f -> "User Calibrated Edge (Longest = %.1f cm)".format(scaledLength)
                        result.scaleSource == "ARCORE_DEPTH_API" ->
                            "ARCore Depth API Estimate (d = %.2f m)".format(result.depthEstimateMeters ?: 0.45f)
                        result.scaleSource == "ARCORE_PLANE" ->
                            "ARCore Horizontal Plane (d = %.2f m)".format(result.depthEstimateMeters ?: 0.50f)
                        result.scaleSource == "ARCORE_MULTIVIEW" ->
                            "ARCore Multi-View Metric (baseline %.2f m)".format(result.qualityReport.baselineMeters)
                        result.scaleSource == OfflineVideoProcessor.VIDEO_SCALE_SOURCE ->
                            "Relative Proportions (Recorded Video)"
                        else -> "Scale Uncertain (Single Image Proportions)"
                    }
                    Text(scaleHeader, color = Color(0xFF2563EB), style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.Bold)
                    Text(
                        if (result.framesUsed <= 1) {
                            "Estimated from 1 image + ARCore Depth/Plane. Enter a known longest edge or scan multi-view for billing-grade precision."
                        } else {
                            "Metric dimensions triangulated across ${result.framesUsed} ARCore views (uncertainty \u00B1%.1f cm).".format(result.uncertaintyCm)
                        },
                        color = Color(0xFF475569),
                        style = MaterialTheme.typography.bodySmall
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
                                if (target != null && target in 1f..200f && result.lengthCm > 0.1f) {
                                    manualScaleFactor = target / result.lengthCm
                                    savedFeedback = false
                                }
                            },
                            shape = RoundedCornerShape(24.dp),
                            colors = ButtonDefaults.buttonColors(containerColor = Color(0xFF1E293B))
                        ) { Text("Apply Scale", maxLines = 1) }
                    }
                }
            }

            // Proportions + Quality strip
            val maxAxis = maxOf(0.1f, scaledLength)
            val rmsText = result.reprojectionRmsPx?.let { "%.1f px".format(it) } ?: "N/A"
            val visPct = ((result.visibleCornersCount / 8f) * 100).roundToInt().coerceIn(0, 100)
            Surface(
                shape = RoundedCornerShape(16.dp),
                color = Color.White,
                border = BorderStroke(1.dp, Color(0xFFE2E8F0)),
                modifier = Modifier.fillMaxWidth()
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth().padding(14.dp),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Column {
                        Text("ESTIMATED 3D PROPORTIONS (L : W : H)", fontSize = 10.sp, color = Color(0xFF64748B), fontWeight = FontWeight.SemiBold)
                        Spacer(Modifier.height(2.dp))
                        Text(
                            "1.00 : %.2f : %.2f".format(scaledWidth / maxAxis, scaledHeight / maxAxis),
                            color = Color(0xFF0F172A),
                            fontSize = 16.sp,
                            fontWeight = FontWeight.Bold
                        )
                    }
                    Column(horizontalAlignment = Alignment.End) {
                        Text("QUALITY", fontSize = 10.sp, color = Color(0xFF64748B), fontWeight = FontWeight.SemiBold)
                        Spacer(Modifier.height(2.dp))
                        Text(
                            "$rmsText \u00B7 vis $visPct%",
                            color = Color(0xFF2563EB),
                            fontSize = 13.sp,
                            fontWeight = FontWeight.Bold
                        )
                    }
                }
            }

            // 3-Column L / W / H Metric Tiles
            val prefix = if (manualScaleFactor == 1f && result.framesUsed <= 1) "~" else ""
            Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                MetricValueTile("LENGTH", "$prefix%.1f cm".format(scaledLength), Modifier.weight(1f))
                MetricValueTile("WIDTH", "$prefix%.1f cm".format(scaledWidth), Modifier.weight(1f))
                MetricValueTile("HEIGHT", "$prefix%.1f cm".format(scaledHeight), Modifier.weight(1f))
            }

            // 2-Column Volume & Volumetric Weight Tiles
            Surface(
                shape = RoundedCornerShape(16.dp),
                color = Color.White,
                border = BorderStroke(1.dp, Color(0xFFE2E8F0)),
                modifier = Modifier.fillMaxWidth()
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth().padding(14.dp),
                    horizontalArrangement = Arrangement.SpaceBetween
                ) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text("VOLUME", fontSize = 10.sp, color = Color(0xFF64748B), fontWeight = FontWeight.SemiBold)
                        Spacer(Modifier.height(2.dp))
                        Text(
                            "$prefix%,.0f cm\u00B3".format(scaledVolume),
                            color = Color(0xFF0F172A),
                            fontSize = 17.sp,
                            fontWeight = FontWeight.Bold
                        )
                    }
                    Column(modifier = Modifier.weight(1f)) {
                        Text("VOL. WEIGHT (/${settings.volumetricDivisor.toInt()})", fontSize = 10.sp, color = Color(0xFF64748B), fontWeight = FontWeight.SemiBold)
                        Spacer(Modifier.height(2.dp))
                        Text(
                            "$prefix%.2f kg".format(scaledVw),
                            color = Color(0xFF2563EB),
                            fontSize = 17.sp,
                            fontWeight = FontWeight.Bold
                        )
                    }
                }
            }

            // Actual Scale Weight & Billable Weight (F5)
            Surface(
                shape = RoundedCornerShape(16.dp),
                color = Color.White,
                border = BorderStroke(1.dp, Color(0xFFE2E8F0)),
                modifier = Modifier.fillMaxWidth()
            ) {
                Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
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
                    val billableStr = billableWeightKg?.let { "%.3f kg (max of actual & volumetric)".format(it) }
                        ?: "%.3f kg (volumetric only; enter actual scale weight above)".format(scaledVw)
                    Text("Billable Weight (F5): $billableStr", fontWeight = FontWeight.SemiBold, style = MaterialTheme.typography.bodySmall)
                }
            }

            OutlinedButton(onClick = { showPhotoOverlay = !showPhotoOverlay }, modifier = Modifier.fillMaxWidth()) {
                Text(if (showPhotoOverlay) "Hide Captured Photo & Wireframe" else "Show Captured Photo & 3D AR Wireframe")
            }
            if (showPhotoOverlay) {
                MeasuredPhotoOverlayCard(
                    previewImagePath = result.previewImagePath,
                    previewWidth = result.previewWidth,
                    previewHeight = result.previewHeight,
                    accepted = result.qualityReport.accepted,
                    category = result.category,
                    classConfidence = result.classConfidence,
                    reprojectedCorners2d = result.reprojectedCorners2d,
                    classicalComparison = if (settings.showLiveClassicalF2) result.detectorComparison else null
                )
            }
            result.methodBComparison?.let { mb ->
                Card(modifier = Modifier.fillMaxWidth()) {
                    Column(modifier = Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                        Text("Method A vs Method B (F4 / A5 Comparison)", style = MaterialTheme.typography.titleSmall)
                        if (mb.accepted) {
                            Text(
                                "Single-View (B): %.1f \u00D7 %.1f \u00D7 %.1f cm | VW: %.3f kg (%d ms)".format(
                                    mb.lengthCm, mb.widthCm, mb.heightCm, mb.volumetricWeightKg, mb.latencyMs
                                )
                            )
                        } else {
                            Text("Single-View (B): REJECTED (${mb.reasonCode}, ${mb.latencyMs} ms)")
                        }
                    }
                }
            }
            result.detectorComparison?.let { f2 ->
                Card(modifier = Modifier.fillMaxWidth()) {
                    Column(modifier = Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                        Text("F2: Learned YOLOv8-Pose vs Classical Edge Contour", style = MaterialTheme.typography.titleSmall)
                        Text("Learned: ${f2.learnedCategory} (${(f2.learnedConfidence * 100).toInt()}%, 8 corners, ${f2.learnedLatencyMs} ms)")
                        Text(
                            if (f2.classicalDetected) {
                                val dStr = f2.classicalMeanCornerDeltaPx?.let { " | Mean corner delta: %.1f px".format(it) } ?: ""
                                "Classical Sobel: ${f2.classicalBboxWidthPx}\u00D7${f2.classicalBboxHeightPx} px (${f2.classicalCornerCount} corners, ${f2.classicalLatencyMs} ms)$dStr"
                            } else {
                                "Classical Sobel: No clean contour (${f2.classicalLatencyMs} ms)"
                            }
                        )
                        Text(f2.summaryNote, style = MaterialTheme.typography.bodySmall)
                    }
                }
            }
        } else {
            MeasuredPhotoOverlayCard(
                previewImagePath = result.previewImagePath,
                previewWidth = result.previewWidth,
                previewHeight = result.previewHeight,
                accepted = false,
                category = result.category,
                classConfidence = result.classConfidence,
                reprojectedCorners2d = emptyList()
            )
            Card(modifier = Modifier.fillMaxWidth()) {
                Column(modifier = Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                    Text("Measurement Rejected (${result.qualityReport.reason.name})", style = MaterialTheme.typography.titleMedium, color = Color(0xFFEF4444), fontWeight = FontWeight.Bold)
                    Text("Dimensions: N/A | Volume: N/A | Vol. Weight: N/A")
                    Text("Reason: ${result.qualityReport.reason.description}")
                    Text("Corrective Action: ${result.qualityReport.reason.correctiveAction}")
                    Text("Detected Class: ${result.category} (${(result.classConfidence * 100).toInt()}%) | Baseline: %.2f m".format(result.qualityReport.baselineMeters))
                }
            }
        }

        if (savedFeedback) {
            Text("Saved offline to Scan History.", color = Color(0xFF16A34A), fontWeight = FontWeight.Medium)
        }
        exportStatus?.let { (ok, msg) ->
            Text(msg, color = if (ok) Color(0xFF16A34A) else Color(0xFFEF4444))
        }
        Column(modifier = Modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            if (result.qualityReport.accepted) {
                Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    Button(
                        modifier = Modifier.weight(1.25f),
                        shape = RoundedCornerShape(24.dp),
                        contentPadding = PaddingValues(horizontal = 10.dp, vertical = 12.dp),
                        onClick = {
                            onSave(effectiveResult)
                            savedFeedback = true
                        }
                    ) { Text(if (savedFeedback) "Saved \u2713" else "Save Offline", maxLines = 1, overflow = TextOverflow.Ellipsis) }
                    OutlinedButton(modifier = Modifier.weight(1f), onClick = { jsonLauncher.launch("boxmeasure_${result.id}.json") }) {
                        Text("JSON")
                    }
                    OutlinedButton(modifier = Modifier.weight(1f), onClick = { csvLauncher.launch("boxmeasure_${result.id}.csv") }) {
                        Text("CSV")
                    }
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
            } else {
                OutlinedButton(
                    modifier = Modifier.fillMaxWidth(),
                    shape = RoundedCornerShape(24.dp),
                    onClick = {
                        onSave(effectiveResult)
                        savedFeedback = true
                    }
                ) {
                    Text(if (savedFeedback) "Logged Rejected Scan \u2713" else "Save Rejected Attempt to History")
                }
            }
            Button(
                onClick = onBack,
                modifier = Modifier.fillMaxWidth(),
                shape = RoundedCornerShape(24.dp),
                colors = ButtonDefaults.buttonColors(containerColor = Color(0xFFE0F2FE), contentColor = Color(0xFF0369A1))
            ) {
                Text(
                    if (result.framesUsed <= 1) "Continue Scanning for AR Multi-View Metric Accuracy" else "Scan Another Box",
                    fontWeight = FontWeight.SemiBold,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
            }
        }
    }
}

@Composable
private fun HistoryScreen(
    scans: List<ScanEntity>,
    onSelect: (ScanEntity) -> Unit,
    onDelete: (ScanEntity) -> Unit,
    onStartScan: () -> Unit,
    onOpenVideoTest: () -> Unit
) {
    val context = LocalContext.current
    var exportStatus by remember { mutableStateOf<Pair<Boolean, String>?>(null) }
    val batchCsvLauncher = rememberLauncherForActivityResult(ActivityResultContracts.CreateDocument("text/csv")) { uri ->
        if (uri != null && scans.isNotEmpty()) {
            val allRows = buildString {
                append(JsonExporter.CSV_HEADER).append("\n")
                for (s in scans) {
                    val dataRows = JsonExporter.toCsv(s).lines().drop(1).filter { it.isNotBlank() }
                    for (row in dataRows) append(row).append("\n")
                }
            }
            JsonExporter.writeTextToUri(context, uri, allRows)
                .onSuccess { exportStatus = true to "Exported ${scans.size} scans to CSV." }
                .onFailure { err -> exportStatus = false to "Batch CSV export failed: ${err.message ?: "I/O error"}" }
        }
    }

    val acceptedCount = remember(scans) { scans.count { it.qualityAccepted } }
    val billableCount = remember(scans) { scans.count { it.billableWeightKg != null } }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(BoxMeasureColors.BgCanvas)
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(10.dp)
    ) {
        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            MetricValueTile("TOTAL SCANS", "${scans.size}", Modifier.weight(1f))
            MetricValueTile("ACCEPTED", "$acceptedCount", Modifier.weight(1f), valueColor = BoxMeasureColors.SuccessText)
            MetricValueTile("WITH WEIGHT", "$billableCount", Modifier.weight(1f), valueColor = BoxMeasureColors.PrimaryBlue)
        }

        if (scans.isNotEmpty()) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    "Tap any record for 3D viewer, wireframe photo & export",
                    style = MaterialTheme.typography.bodySmall,
                    color = BoxMeasureColors.SlateMuted,
                    modifier = Modifier.weight(1f).padding(end = 8.dp)
                )
                OutlinedButton(
                    onClick = { batchCsvLauncher.launch("boxmeasure_history.csv") },
                    shape = RoundedCornerShape(20.dp),
                    contentPadding = PaddingValues(horizontal = 14.dp, vertical = 6.dp)
                ) {
                    Text("Export All CSV", fontSize = 12.sp, maxLines = 1)
                }
            }
        }

        exportStatus?.let { (ok, msg) ->
            Text(
                msg,
                color = if (ok) BoxMeasureColors.SuccessText else BoxMeasureColors.ErrorText,
                style = MaterialTheme.typography.bodySmall,
                fontWeight = FontWeight.Medium
            )
        }

        if (scans.isEmpty()) {
            Box(modifier = Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
                AppCard(containerColor = BoxMeasureColors.CardSurface) {
                    SectionTitleBar(
                        eyebrow = "Empty History",
                        title = "No Saved Measurements Yet"
                    )
                    Text(
                        "Run a Live AR Scan or inspect an offline Video Test and tap \"Save Offline\" to store dimensions, 3D cuboid data, and exports.",
                        style = MaterialTheme.typography.bodySmall,
                        color = BoxMeasureColors.SlateMuted
                    )
                    Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        Button(
                            onClick = onStartScan,
                            shape = RoundedCornerShape(24.dp),
                            modifier = Modifier.weight(1f)
                        ) { Text("AR Scan", maxLines = 1) }
                        OutlinedButton(
                            onClick = onOpenVideoTest,
                            shape = RoundedCornerShape(24.dp),
                            modifier = Modifier.weight(1f)
                        ) { Text("Video Test", maxLines = 1) }
                    }
                }
            }
        } else {
            LazyColumn(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                items(scans, key = { it.id }) { scan ->
                    val decoded = remember(scan.id, scan.metadataJson) {
                        JsonExporter.decodeMeasurementResultOrNull(scan.metadataJson)
                    }
                    val thumbBmp = remember(decoded?.previewImagePath) {
                        decoded?.previewImagePath?.let { p ->
                            if (File(p).isFile) BitmapFactory.decodeFile(p) else null
                        }
                    }
                    Surface(
                        onClick = { onSelect(scan) },
                        shape = RoundedCornerShape(16.dp),
                        color = Color.White,
                        border = BorderStroke(1.dp, BoxMeasureColors.CardBorder),
                        modifier = Modifier.fillMaxWidth()
                    ) {
                        Row(
                            modifier = Modifier.fillMaxWidth().padding(12.dp),
                            horizontalArrangement = Arrangement.spacedBy(10.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Box(
                                modifier = Modifier
                                    .size(56.dp)
                                    .clip(RoundedCornerShape(12.dp))
                                    .background(BoxMeasureColors.SlateDark),
                                contentAlignment = Alignment.Center
                            ) {
                                if (thumbBmp != null) {
                                    Image(
                                        bitmap = thumbBmp.asImageBitmap(),
                                        contentDescription = scan.category,
                                        contentScale = ContentScale.Crop,
                                        modifier = Modifier.fillMaxSize()
                                    )
                                } else {
                                    Text(
                                        if (scan.category.contains("BOOK")) "BK" else "BX",
                                        color = Color.White,
                                        fontWeight = FontWeight.Bold,
                                        fontSize = 15.sp
                                    )
                                }
                            }

                            Column(
                                modifier = Modifier.weight(1f),
                                verticalArrangement = Arrangement.spacedBy(3.dp)
                            ) {
                                val dateStr = java.text.SimpleDateFormat("MMM dd, HH:mm", java.util.Locale.US)
                                    .format(java.util.Date(scan.timestampMs))
                                val sourceTag = when {
                                    scan.measurementMethod.contains("VIDEO") -> "Video"
                                    scan.measurementMethod.contains("MULTIVIEW") -> "AR Multi"
                                    else -> "AR Quick"
                                }
                                Row(
                                    verticalAlignment = Alignment.CenterVertically,
                                    horizontalArrangement = Arrangement.spacedBy(6.dp)
                                ) {
                                    Text(
                                        "${scan.category} \u00B7 %.1f\u00D7%.1f\u00D7%.1f cm".format(
                                            scan.lengthCm,
                                            scan.widthCm,
                                            scan.heightCm
                                        ),
                                        fontWeight = FontWeight.Bold,
                                        fontSize = 13.sp,
                                        color = BoxMeasureColors.SlateDark,
                                        maxLines = 1,
                                        overflow = TextOverflow.Ellipsis,
                                        modifier = Modifier.weight(1f, fill = false)
                                    )
                                    StatusChipPill(
                                        text = sourceTag,
                                        bgColor = BoxMeasureColors.PrimarySoft,
                                        textColor = BoxMeasureColors.PrimaryBlue
                                    )
                                }
                                val billStr = scan.billableWeightKg?.let { "%.2f kg bill".format(it) }
                                    ?: "%.2f kg VW".format(scan.volumetricWeightKg)
                                Text(
                                    "$dateStr \u00B7 $billStr \u00B7 ${if (scan.qualityAccepted) "ACCEPTED" else scan.qualityReason}",
                                    style = MaterialTheme.typography.bodySmall,
                                    color = if (scan.qualityAccepted) BoxMeasureColors.SuccessText else BoxMeasureColors.ErrorText,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis
                                )
                            }

                            OutlinedButton(
                                onClick = { onDelete(scan) },
                                shape = RoundedCornerShape(16.dp),
                                contentPadding = PaddingValues(horizontal = 10.dp, vertical = 4.dp)
                            ) {
                                Text("Delete", fontSize = 11.sp, color = BoxMeasureColors.ErrorText, maxLines = 1)
                            }
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun ScanDetailScreen(
    scan: ScanEntity,
    settings: AppSettings = AppSettings(),
    onDelete: (ScanEntity) -> Unit,
    onBack: () -> Unit
) {
    val context = LocalContext.current
    var wireframeOnly by remember { mutableStateOf(false) }
    var resetViewerCounter by remember { mutableIntStateOf(0) }
    var showPhotoOverlay by remember { mutableStateOf(true) }
    var showF2SobelOnPhoto by remember { mutableStateOf(settings.showLiveClassicalF2) }
    var showRawJson by remember { mutableStateOf(false) }
    var exportStatus by remember { mutableStateOf<Pair<Boolean, String>?>(null) }
    val decodedResult = remember(scan.id, scan.metadataJson) {
        JsonExporter.decodeMeasurementResultOrNull(scan.metadataJson)
    }
    val jsonLauncher = rememberLauncherForActivityResult(ActivityResultContracts.CreateDocument("application/json")) { uri ->
        if (uri != null) {
            JsonExporter.writeTextToUri(context, uri, scan.metadataJson)
                .onSuccess { exportStatus = true to "Exported JSON report successfully." }
                .onFailure { err -> exportStatus = false to "JSON export failed: ${err.message ?: "I/O error"}" }
        }
    }
    val csvLauncher = rememberLauncherForActivityResult(ActivityResultContracts.CreateDocument("text/csv")) { uri ->
        if (uri != null) {
            JsonExporter.writeTextToUri(context, uri, JsonExporter.toCsv(scan))
                .onSuccess { exportStatus = true to "Exported CSV report successfully." }
                .onFailure { err -> exportStatus = false to "CSV export failed: ${err.message ?: "I/O error"}" }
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
        if (scan.qualityAccepted) {
            AppCard {
                SectionTitleBar(
                    eyebrow = "${scan.measurementMethod} \u00B7 ${(scan.classConfidence * 100).toInt()}% Conf",
                    title = "${scan.category} \u2014 Interactive 3D",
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
                                    modifier = Modifier.padding(horizontal = 10.dp, vertical = 6.dp)
                                )
                            }
                        }
                    }
                )

                Cuboid3DViewer(
                    lengthCm = scan.lengthCm,
                    widthCm = scan.widthCm,
                    heightCm = scan.heightCm,
                    wireframeOnly = wireframeOnly,
                    resetTrigger = resetViewerCounter,
                    modifier = Modifier.fillMaxWidth().height(220.dp)
                )

                Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    MetricValueTile("LENGTH", "%.1f cm".format(scan.lengthCm), Modifier.weight(1f))
                    MetricValueTile("WIDTH", "%.1f cm".format(scan.widthCm), Modifier.weight(1f))
                    MetricValueTile("HEIGHT", "%.1f cm".format(scan.heightCm), Modifier.weight(1f))
                }
                Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    MetricValueTile("VOLUME", "%,.0f cm\u00B3".format(scan.volumeCm3), Modifier.weight(1f))
                    MetricValueTile(
                        "VOL. WEIGHT",
                        "%.3f kg".format(scan.volumetricWeightKg),
                        Modifier.weight(1f),
                        valueColor = BoxMeasureColors.PrimaryBlue
                    )
                }
                val actualText = scan.actualWeightKg?.let { "%.3f kg".format(it) } ?: "Not supplied"
                val billableText = scan.billableWeightKg?.let { "%.3f kg".format(it) } ?: "Volumetric only (%.3f kg)".format(scan.volumetricWeightKg)
                Text("Actual Weight: $actualText | Billable (F5): $billableText", style = MaterialTheme.typography.bodySmall, fontWeight = FontWeight.SemiBold)
                Text("Quality: ACCEPTED (${scan.qualityReason}) \u00B7 Frames: ${scan.framesUsed}", style = MaterialTheme.typography.bodySmall, color = BoxMeasureColors.SuccessText)
            }
        } else {
            AppCard(containerColor = BoxMeasureColors.ErrorBg, borderColor = Color(0xFFFCA5A5)) {
                Text("${scan.category} \u2014 REJECTED (${scan.qualityReason})", fontWeight = FontWeight.Bold, color = BoxMeasureColors.ErrorText)
                Text("Dimensions: N/A | Method: ${scan.measurementMethod}", style = MaterialTheme.typography.bodySmall, color = BoxMeasureColors.ErrorText)
            }
        }

        if (decodedResult != null && !decodedResult.previewImagePath.isNullOrBlank()) {
            OutlinedButton(
                onClick = { showPhotoOverlay = !showPhotoOverlay },
                shape = RoundedCornerShape(24.dp),
                modifier = Modifier.fillMaxWidth()
            ) {
                Text(if (showPhotoOverlay) "Hide Captured Photo & Wireframe" else "Show Captured Photo & 3D Wireframe")
            }
            if (showPhotoOverlay) {
                AppCard {
                    if (decodedResult.detectorComparison?.classicalDetected == true) {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Text("F6 Wireframe Overlay", style = MaterialTheme.typography.labelLarge)
                            Surface(
                                onClick = { showF2SobelOnPhoto = !showF2SobelOnPhoto },
                                shape = RoundedCornerShape(14.dp),
                                color = if (showF2SobelOnPhoto) BoxMeasureColors.WarnBg else BoxMeasureColors.CardSubtle
                            ) {
                                Text(
                                    if (showF2SobelOnPhoto) "Hide F2 Classical" else "Show F2 Classical",
                                    fontSize = 11.sp,
                                    fontWeight = FontWeight.SemiBold,
                                    color = if (showF2SobelOnPhoto) BoxMeasureColors.WarnText else BoxMeasureColors.SlateDark,
                                    modifier = Modifier.padding(horizontal = 10.dp, vertical = 5.dp)
                                )
                            }
                        }
                    }
                    MeasuredPhotoOverlayCard(
                        previewImagePath = decodedResult.previewImagePath,
                        previewWidth = decodedResult.previewWidth,
                        previewHeight = decodedResult.previewHeight,
                        accepted = scan.qualityAccepted,
                        category = decodedResult.category,
                        classConfidence = scan.classConfidence,
                        reprojectedCorners2d = decodedResult.reprojectedCorners2d,
                        classicalComparison = if (showF2SobelOnPhoto) decodedResult.detectorComparison else null
                    )
                }
            }
        }

        decodedResult?.methodBComparison?.let { mb ->
            AppCard {
                SectionTitleBar(eyebrow = "F4 / A5 Comparison", title = "Method A vs Method B")
                Text(
                    if (mb.accepted) {
                        "Single-View (B): %.1f \u00D7 %.1f \u00D7 %.1f cm | VW: %.3f kg (%d ms)".format(
                            mb.lengthCm, mb.widthCm, mb.heightCm, mb.volumetricWeightKg, mb.latencyMs
                        )
                    } else {
                        "Single-View (B): REJECTED (${mb.reasonCode}, ${mb.latencyMs} ms)"
                    },
                    style = MaterialTheme.typography.bodySmall,
                    color = BoxMeasureColors.SlateBody
                )
            }
        }

        decodedResult?.detectorComparison?.let { f2 ->
            AppCard {
                SectionTitleBar(eyebrow = "F2 Evaluation", title = "Learned Pose vs Classical Sobel")
                Text(
                    "Learned: ${f2.learnedCategory} (${(f2.learnedConfidence * 100).toInt()}%, 8 corners, ${f2.learnedLatencyMs} ms)",
                    style = MaterialTheme.typography.bodySmall,
                    color = BoxMeasureColors.PrimaryBlue,
                    fontWeight = FontWeight.SemiBold
                )
                Text(
                    if (f2.classicalDetected) {
                        val dStr = f2.classicalMeanCornerDeltaPx?.let { " | Mean corner delta: %.1f px".format(it) } ?: ""
                        "Classical Sobel: ${f2.classicalBboxWidthPx}\u00D7${f2.classicalBboxHeightPx} px (${f2.classicalCornerCount} corners, ${f2.classicalLatencyMs} ms)$dStr"
                    } else {
                        "Classical Sobel: No clean contour (${f2.classicalLatencyMs} ms)"
                    },
                    style = MaterialTheme.typography.bodySmall,
                    color = BoxMeasureColors.SlateBody
                )
                Text(f2.summaryNote, style = MaterialTheme.typography.bodySmall, color = BoxMeasureColors.SlateMuted)
            }
        }

        OutlinedButton(
            onClick = { showRawJson = !showRawJson },
            shape = RoundedCornerShape(20.dp),
            modifier = Modifier.fillMaxWidth()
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
                    text = scan.metadataJson,
                    color = Color(0xFFE2E8F0),
                    fontSize = 10.sp,
                    fontFamily = FontFamily.Monospace,
                    modifier = Modifier.padding(12.dp)
                )
            }
        }

        exportStatus?.let { (ok, msg) ->
            Text(
                msg,
                color = if (ok) BoxMeasureColors.SuccessText else BoxMeasureColors.ErrorText,
                style = MaterialTheme.typography.bodySmall,
                fontWeight = FontWeight.Medium
            )
        }

        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Button(
                modifier = Modifier.weight(1f),
                shape = RoundedCornerShape(24.dp),
                onClick = { jsonLauncher.launch("scan_${scan.id}.json") }
            ) { Text("Export JSON") }
            Button(
                modifier = Modifier.weight(1f),
                shape = RoundedCornerShape(24.dp),
                onClick = { csvLauncher.launch("scan_${scan.id}.csv") }
            ) { Text("Export CSV") }
        }
        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            OutlinedButton(
                modifier = Modifier.weight(1f),
                shape = RoundedCornerShape(24.dp),
                onClick = { onDelete(scan) }
            ) { Text("Delete", color = BoxMeasureColors.ErrorText) }
            OutlinedButton(
                modifier = Modifier.weight(1f),
                shape = RoundedCornerShape(24.dp),
                onClick = onBack
            ) { Text("Back to History") }
        }
    }
}
