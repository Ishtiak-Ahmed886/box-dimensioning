package com.boxmeasure.ai.ui

import android.content.Context
import android.opengl.GLES20
import android.opengl.GLSurfaceView
import android.os.Handler
import android.os.Looper
import android.view.Surface
import android.view.WindowManager
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraSelector
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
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
import com.boxmeasure.ai.common.ArFramePose
import com.boxmeasure.ai.common.DetectionResult
import com.boxmeasure.ai.common.MeasurementResult
import com.boxmeasure.ai.common.ProcessingStage
import com.boxmeasure.ai.common.ScanState
import com.boxmeasure.ai.detection.OnDeviceBoxDetector
import com.boxmeasure.ai.export.JsonExporter
import com.boxmeasure.ai.geometry.CuboidGeometry
import com.boxmeasure.ai.history.BoxMeasureDatabase
import com.boxmeasure.ai.history.ScanEntity
import com.boxmeasure.ai.measurement.MetricMeasurementEngine
import com.boxmeasure.ai.measurement.TrackedObservation
import com.boxmeasure.ai.visualization.Cuboid3DViewer
import com.boxmeasure.ai.visualization.WireframeOverlay
import kotlinx.coroutines.launch
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10

sealed class Screen {
    data object Home : Screen()
    data object Scan : Screen()
    data class Result(val measurement: MeasurementResult) : Screen()
    data object History : Screen()
    data class ScanDetail(val scan: ScanEntity) : Screen()
    data object Settings : Screen()
}

data class LiveScanUiSnapshot(
    val detection: DetectionResult? = null,
    val pose: ArFramePose? = null,
    val blurScore: Float = 0f,
    val frameWidth: Int = 640,
    val frameHeight: Int = 480,
    val scanState: ScanState = ScanState.SEARCHING,
    val stage: ProcessingStage = ProcessingStage.IDLE,
    val timestampNs: Long = 0L,
    val errorMessage: String? = null
)

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun BoxMeasureApp(hasCameraPermission: Boolean, onRequestPermission: () -> Unit) {
    val context = LocalContext.current
    val arCoreManager = remember { ArCoreManager(context) }
    val arSupport = remember { arCoreManager.checkCompatibility() }
    val detector = remember { OnDeviceBoxDetector(context) }
    val measurementEngine = remember { MetricMeasurementEngine() }
    val db = remember { BoxMeasureDatabase.getInstance(context) }
    val scans by db.scanDao().observeAll().collectAsState(initial = emptyList())
    val scope = rememberCoroutineScope()

    var currentScreen by remember { mutableStateOf<Screen>(Screen.Home) }

    DisposableEffect(Unit) {
        onDispose {
            detector.close()
            arCoreManager.close()
        }
    }

    MaterialTheme {
        Scaffold(
            topBar = {
                TopAppBar(
                    title = { Text("BoxMeasure AI") },
                    actions = {
                        OutlinedButton(onClick = { currentScreen = Screen.History }) {
                            Text("History (${scans.size})")
                        }
                        OutlinedButton(onClick = { currentScreen = Screen.Settings }) {
                            Text("Settings")
                        }
                    }
                )
            }
        ) { padding ->
            Box(modifier = Modifier.fillMaxSize().padding(padding)) {
                when (val scr = currentScreen) {
                    is Screen.Home -> {
                        HomeScreen(
                            arSupport = arSupport,
                            modelReady = detector.isModelAvailable(),
                            hasCameraPermission = hasCameraPermission,
                            onStartScan = { currentScreen = Screen.Scan },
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
                                onMeasured = { res -> currentScreen = Screen.Result(res) }
                            )
                        }
                    }
                    is Screen.Result -> {
                        ResultScreen(
                            result = scr.measurement,
                            onSave = { r ->
                                scope.launch {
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
                            },
                            onBack = { currentScreen = Screen.Scan }
                        )
                    }
                    is Screen.History -> {
                        HistoryScreen(
                            scans = scans,
                            onSelect = { entity -> currentScreen = Screen.ScanDetail(entity) },
                            onDelete = { entity -> scope.launch { db.scanDao().delete(entity) } },
                            onBack = { currentScreen = Screen.Home }
                        )
                    }
                    is Screen.ScanDetail -> {
                        ScanDetailScreen(
                            scan = scr.scan,
                            onDelete = { entity ->
                                scope.launch {
                                    db.scanDao().delete(entity)
                                    currentScreen = Screen.History
                                }
                            },
                            onBack = { currentScreen = Screen.History }
                        )
                    }
                    is Screen.Settings -> {
                        SettingsAboutScreen(
                            arSupport = arSupport,
                            modelReady = detector.isModelAvailable(),
                            hasCameraPermission = hasCameraPermission,
                            onBack = { currentScreen = Screen.Home }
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
    onStartScan: () -> Unit,
    onOpenHistory: () -> Unit,
    onOpenSettings: () -> Unit
) {
    Column(
        modifier = Modifier.fillMaxSize().padding(24.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp, Alignment.CenterVertically),
        horizontalAlignment = Alignment.CenterHorizontally
    ) {
        Text("BoxMeasure AI", style = MaterialTheme.typography.headlineMedium)
        Text("Offline ARCore 3D Parcel & Book Dimensioning")
        Text("Supported Objects: BOOK, CEREAL_BOX (unsupported objects are rejected)")
        Text("Instructions: Keep all 8 corners visible and move sideways >= 5 cm between captured views.")
        Text(
            "Camera Permission: ${if (hasCameraPermission) "Granted" else "Required"} | " +
                "ARCore: $arSupport | Model: ${if (modelReady) "Ready" else "MODEL_NOT_AVAILABLE"}"
        )
        Button(onClick = onStartScan, modifier = Modifier.fillMaxWidth()) {
            Text("Start Live Scan")
        }
        OutlinedButton(onClick = onOpenHistory, modifier = Modifier.fillMaxWidth()) {
            Text("View Scan History")
        }
        OutlinedButton(onClick = onOpenSettings, modifier = Modifier.fillMaxWidth()) {
            Text("Settings & Compatibility")
        }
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
    onMeasured: (MeasurementResult) -> Unit
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val mainHandler = remember { Handler(Looper.getMainLooper()) }
    val inferenceExecutor = remember { Executors.newSingleThreadExecutor() }
    val isInferring = remember { AtomicBoolean(false) }
    val lastPublishedTs = remember { AtomicLong(0L) }
    val backgroundRenderer = remember { ArCoreBackgroundRenderer() }

    var uiSnapshot by remember { mutableStateOf(LiveScanUiSnapshot()) }
    val observations = remember { mutableStateListOf<TrackedObservation>() }
    var glSurfaceViewRef by remember { mutableStateOf<GLSurfaceView?>(null) }
    val modelAvailable = remember { detector.isModelAvailable() }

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
                    glSurfaceViewRef?.onPause()
                    arCoreManager.pause()
                }
                Lifecycle.Event.ON_DESTROY -> {
                    arCoreManager.pause()
                }
                else -> Unit
            }
        }
        lifecycleOwner.lifecycle.addObserver(observer)
        onDispose {
            lifecycleOwner.lifecycle.removeObserver(observer)
            arCoreManager.pause()
            glSurfaceViewRef?.queueEvent { backgroundRenderer.release() }
            inferenceExecutor.shutdownNow()
        }
    }

    Box(modifier = Modifier.fillMaxSize()) {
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
                                val (pose, analyzed) = arCoreManager.acquirePoseAndFrame(frame)
                                if (analyzed == null) {
                                    isInferring.set(false)
                                    return
                                }

                                inferenceExecutor.execute {
                                    try {
                                        val det = detector.detect(analyzed.bitmap)
                                        val nextState = when {
                                            !pose.isTracking -> ScanState.TRACKING_LOST
                                            det == null -> ScanState.SEARCHING
                                            !det.category.isSupported() -> ScanState.UNSUPPORTED_OBJECT
                                            else -> ScanState.OBJECT_DETECTED
                                        }
                                        val ts = analyzed.timestampNs
                                        if (ts >= lastPublishedTs.get()) {
                                            lastPublishedTs.set(ts)
                                            val snap = LiveScanUiSnapshot(
                                                detection = det,
                                                pose = pose,
                                                blurScore = analyzed.blurScore,
                                                frameWidth = analyzed.width,
                                                frameHeight = analyzed.height,
                                                scanState = nextState,
                                                stage = ProcessingStage.IDLE,
                                                timestampNs = ts
                                            )
                                            mainHandler.post { uiSnapshot = snap }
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

        WireframeOverlay(
            detection = uiSnapshot.detection,
            imageWidth = uiSnapshot.frameWidth,
            imageHeight = uiSnapshot.frameHeight,
            modifier = Modifier.fillMaxSize()
        )

        Column(
            modifier = Modifier
                .align(Alignment.BottomCenter)
                .fillMaxWidth()
                .background(Color(0xCC0F172A))
                .padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            if (arSupport !is ArSupportStatus.SupportedInstalled) {
                Text(
                    "Accurate measurement unavailable — improve tracking or use a supported reference.",
                    color = Color(0xFFF59E0B)
                )
            } else if (!modelAvailable) {
                Text(
                    "MODEL_NOT_AVAILABLE — add assets/box_corner_multiclass.tflite.",
                    color = Color(0xFFF59E0B)
                )
            }
            uiSnapshot.errorMessage?.let { err ->
                Text(err, color = Color(0xFFEF4444))
            }
            Text("${uiSnapshot.scanState.userMessage} (Views captured: ${observations.size})", color = Color.White)
            if (uiSnapshot.stage != ProcessingStage.IDLE) {
                LinearProgressIndicator(progress = { uiSnapshot.stage.progress }, modifier = Modifier.fillMaxWidth())
                Text(uiSnapshot.stage.label, color = Color(0xFF94A3B8))
            }
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                Button(
                    enabled = modelAvailable && uiSnapshot.detection?.category?.isSupported() == true && uiSnapshot.pose != null,
                    onClick = {
                        val det = uiSnapshot.detection ?: return@Button
                        val pose = uiSnapshot.pose ?: return@Button
                        observations.add(
                            TrackedObservation(
                                detection = det,
                                pose = pose,
                                imageWidth = uiSnapshot.frameWidth,
                                imageHeight = uiSnapshot.frameHeight,
                                blurScore = uiSnapshot.blurScore
                            )
                        )
                    }
                ) { Text("Capture View") }

                Button(
                    enabled = observations.isNotEmpty(),
                    onClick = {
                        val result = measurementEngine.measure(observations.toList())
                        onMeasured(result)
                    }
                ) { Text("Measure Box") }

                OutlinedButton(onClick = { observations.clear() }) { Text("Reset") }
            }
        }
    }
}

@Composable
private fun ResultScreen(
    result: MeasurementResult,
    onSave: (MeasurementResult) -> Unit,
    onBack: () -> Unit
) {
    val context = LocalContext.current
    var actualWeightInput by remember { mutableStateOf(result.actualWeightKg?.toString() ?: "") }
    val actualWeightKg = actualWeightInput.toFloatOrNull()?.takeIf { it > 0f }
    val billableWeightKg = CuboidGeometry.computeBillableWeightKg(result.volumetricWeightKg, actualWeightKg)
    val effectiveResult = result.copy(
        actualWeightKg = actualWeightKg,
        billableWeightKg = billableWeightKg
    )

    val jsonLauncher = rememberLauncherForActivityResult(ActivityResultContracts.CreateDocument("application/json")) { uri ->
        if (uri != null) JsonExporter.writeTextToUri(context, uri, JsonExporter.toJson(effectiveResult))
    }
    val csvLauncher = rememberLauncherForActivityResult(ActivityResultContracts.CreateDocument("text/csv")) { uri ->
        if (uri != null) JsonExporter.writeTextToUri(context, uri, JsonExporter.toCsv(effectiveResult))
    }

    Column(modifier = Modifier.fillMaxSize().padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
        if (result.qualityReport.accepted) {
            Cuboid3DViewer(
                lengthCm = result.lengthCm,
                widthCm = result.widthCm,
                heightCm = result.heightCm,
                modifier = Modifier.fillMaxWidth().height(200.dp)
            )
            Text("Category: ${result.category} (${(result.classConfidence * 100).toInt()}%)")
            Text("Dimensions: %.1f × %.1f × %.1f cm".format(result.lengthCm, result.widthCm, result.heightCm))
            Text("Volume: %.0f cm³ | Vol. Weight: %.3f kg".format(result.volumeCm3, result.volumetricWeightKg))
            OutlinedTextField(
                value = actualWeightInput,
                onValueChange = { actualWeightInput = it },
                label = { Text("Actual Scale Weight (kg, optional)") },
                modifier = Modifier.fillMaxWidth()
            )
            val actualText = actualWeightKg?.let { "%.3f kg".format(it) } ?: "Unknown (not supplied)"
            val billableText = billableWeightKg?.let { "%.3f kg (max of actual & volumetric)".format(it) } ?: "Unknown (requires actual scale weight)"
            Text("Actual Weight: $actualText")
            Text("Billable Weight: $billableText")
            Text("Method: ${result.measurementMethod}")
            Text("Uncertainty: ±%.1f cm | Baseline: %.2f m | Views: ${result.framesUsed}".format(result.uncertaintyCm, result.qualityReport.baselineMeters))
            Text("Quality: ACCEPTED — ${result.qualityReport.reason.description}", color = Color(0xFF22C55E))
        } else {
            Text("Measurement Rejected (${result.qualityReport.reason.name})", style = MaterialTheme.typography.titleMedium, color = Color(0xFFEF4444))
            Text("Reason: ${result.qualityReport.reason.description}")
            Text("Corrective Action: ${result.qualityReport.reason.correctiveAction}")
            Text("Detected Class: ${result.category} (${(result.classConfidence * 100).toInt()}%) | Baseline: %.2f m".format(result.qualityReport.baselineMeters))
        }
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            if (result.qualityReport.accepted) {
                Button(onClick = { onSave(effectiveResult) }) { Text("Save") }
                Button(onClick = { jsonLauncher.launch("boxmeasure_${result.id}.json") }) { Text("JSON") }
                Button(onClick = { csvLauncher.launch("boxmeasure_${result.id}.csv") }) { Text("CSV") }
            }
            OutlinedButton(onClick = onBack) { Text("Scan Again") }
        }
    }
}

@Composable
private fun HistoryScreen(
    scans: List<ScanEntity>,
    onSelect: (ScanEntity) -> Unit,
    onDelete: (ScanEntity) -> Unit,
    onBack: () -> Unit
) {
    val context = LocalContext.current
    val batchCsvLauncher = rememberLauncherForActivityResult(ActivityResultContracts.CreateDocument("text/csv")) { uri ->
        if (uri != null && scans.isNotEmpty()) {
            val allRows = buildString {
                append(JsonExporter.CSV_HEADER).append("\n")
                for (s in scans) {
                    val rowLines = JsonExporter.toCsv(s).trimEnd('\n').split("\n")
                    if (rowLines.size > 1) append(rowLines[1]).append("\n")
                }
            }
            JsonExporter.writeTextToUri(context, uri, allRows)
        }
    }

    Column(modifier = Modifier.fillMaxSize().padding(16.dp)) {
        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
            Text("Saved Scans (${scans.size})", style = MaterialTheme.typography.titleMedium)
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                if (scans.isNotEmpty()) {
                    OutlinedButton(onClick = { batchCsvLauncher.launch("boxmeasure_history.csv") }) { Text("Export All") }
                }
                OutlinedButton(onClick = onBack) { Text("Back") }
            }
        }
        Spacer(Modifier.height(12.dp))
        if (scans.isEmpty()) {
            Box(modifier = Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
                Text("No saved scans yet. Complete a verified scan to save it offline.")
            }
        } else {
            LazyColumn(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                items(scans, key = { it.id }) { scan ->
                    Card(modifier = Modifier.fillMaxWidth().clickable { onSelect(scan) }) {
                        Row(
                            modifier = Modifier.fillMaxWidth().padding(12.dp),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Column {
                                val dateStr = java.text.SimpleDateFormat("yyyy-MM-dd HH:mm", java.util.Locale.US).format(java.util.Date(scan.timestampMs))
                                val billStr = scan.billableWeightKg?.let { "%.3f kg".format(it) } ?: "Unknown"
                                Text("${scan.category} — %.1f×%.1f×%.1f cm".format(scan.lengthCm, scan.widthCm, scan.heightCm))
                                Text("$dateStr | VW: %.3f kg | Bill: $billStr | ${scan.qualityReason}".format(scan.volumetricWeightKg))
                            }
                            OutlinedButton(onClick = { onDelete(scan) }) { Text("Delete") }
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
    onDelete: (ScanEntity) -> Unit,
    onBack: () -> Unit
) {
    val context = LocalContext.current
    val jsonLauncher = rememberLauncherForActivityResult(ActivityResultContracts.CreateDocument("application/json")) { uri ->
        if (uri != null) JsonExporter.writeTextToUri(context, uri, scan.metadataJson)
    }
    val csvLauncher = rememberLauncherForActivityResult(ActivityResultContracts.CreateDocument("text/csv")) { uri ->
        if (uri != null) JsonExporter.writeTextToUri(context, uri, JsonExporter.toCsv(scan))
    }

    Column(modifier = Modifier.fillMaxSize().padding(16.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
        Text("Scan Detail", style = MaterialTheme.typography.titleLarge)
        Cuboid3DViewer(
            lengthCm = scan.lengthCm,
            widthCm = scan.widthCm,
            heightCm = scan.heightCm,
            modifier = Modifier.fillMaxWidth().height(200.dp)
        )
        Text("Category: ${scan.category} (${(scan.classConfidence * 100).toInt()}%)")
        Text("Dimensions: %.1f × %.1f × %.1f cm".format(scan.lengthCm, scan.widthCm, scan.heightCm))
        Text("Volume: %.0f cm³ | Vol. Weight: %.3f kg".format(scan.volumeCm3, scan.volumetricWeightKg))
        val actualText = scan.actualWeightKg?.let { "%.3f kg".format(it) } ?: "Unknown (not supplied)"
        val billableText = scan.billableWeightKg?.let { "%.3f kg".format(it) } ?: "Unknown"
        Text("Actual Weight: $actualText | Billable Weight: $billableText")
        Text("Method: ${scan.measurementMethod}")
        Text("Quality: ${if (scan.qualityAccepted) "ACCEPTED" else "REJECTED"} (${scan.qualityReason})")
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Button(onClick = { jsonLauncher.launch("scan_${scan.id}.json") }) { Text("Export JSON") }
            Button(onClick = { csvLauncher.launch("scan_${scan.id}.csv") }) { Text("Export CSV") }
            OutlinedButton(onClick = { onDelete(scan) }) { Text("Delete") }
            OutlinedButton(onClick = onBack) { Text("Back") }
        }
    }
}

@Composable
private fun SettingsAboutScreen(
    arSupport: ArSupportStatus,
    modelReady: Boolean,
    hasCameraPermission: Boolean,
    onBack: () -> Unit
) {
    Column(modifier = Modifier.fillMaxSize().padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
        Text("Settings & Diagnostics", style = MaterialTheme.typography.titleLarge)
        Text("Offline Mode: Enabled (no laptop, localhost, or cloud backend required)")
        Text("Camera Permission: ${if (hasCameraPermission) "Granted" else "Denied"}")
        Text("ARCore Support: $arSupport")
        Text("TFLite Model Asset: ${if (modelReady) "Loaded" else "MODEL_NOT_AVAILABLE"}")
        Text("Measurement Methodology: Multi-view ARCore VIO ray triangulation + rigid cuboid consistency + QualityGate.")
        Text("Volumetric Weight Formula: (L × W × H) / 5000 kg")
        Spacer(Modifier.height(8.dp))
        OutlinedButton(onClick = onBack) { Text("Back") }
    }
}
