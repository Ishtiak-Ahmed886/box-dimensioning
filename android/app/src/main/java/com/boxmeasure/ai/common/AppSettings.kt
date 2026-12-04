package com.boxmeasure.ai.common

import android.content.Context
import com.boxmeasure.ai.quality.QualityGate

/**
 * User-configurable metrology, billing (F5), Quality Gate, and UI diagnostics settings
 * persisted cleanly offline via SharedPreferences.
 */
data class AppSettings(
    val volumetricDivisor: Float = 5000f,
    val minBlurScore: Float = 8.0f,
    val minBaselineCm: Float = 5.0f,
    val minClassConfidence: Float = 0.55f,
    val preferredCaptureMode: String = "AUTO",
    val autoSaveHistory: Boolean = true,
    val showLiveClassicalF2: Boolean = false
) {
    fun toQualityGate(): QualityGate = QualityGate(
        minClassConfidence = minClassConfidence.coerceIn(0.35f, 0.90f),
        minBlurScore = minBlurScore.coerceIn(2.0f, 35.0f),
        minBaselineMeters = (minBaselineCm / 100f).coerceIn(0.02f, 0.25f)
    )
}

class AppSettingsStore(context: Context) {
    private val prefs = context.applicationContext.getSharedPreferences("boxmeasure_prefs", Context.MODE_PRIVATE)

    fun load(): AppSettings = AppSettings(
        volumetricDivisor = prefs.getFloat(KEY_DIVISOR, 5000f).takeIf { it in 1000f..10000f } ?: 5000f,
        minBlurScore = prefs.getFloat(KEY_BLUR, 8.0f).coerceIn(2.0f, 35.0f),
        minBaselineCm = prefs.getFloat(KEY_BASELINE_CM, 5.0f).coerceIn(2.0f, 25.0f),
        minClassConfidence = prefs.getFloat(KEY_CONF, 0.55f).coerceIn(0.35f, 0.90f),
        preferredCaptureMode = prefs.getString(KEY_CAPTURE_MODE, "AUTO") ?: "AUTO",
        autoSaveHistory = prefs.getBoolean(KEY_AUTO_SAVE, true),
        showLiveClassicalF2 = prefs.getBoolean(KEY_SHOW_F2, false)
    )

    fun save(settings: AppSettings) {
        prefs.edit()
            .putFloat(KEY_DIVISOR, settings.volumetricDivisor)
            .putFloat(KEY_BLUR, settings.minBlurScore)
            .putFloat(KEY_BASELINE_CM, settings.minBaselineCm)
            .putFloat(KEY_CONF, settings.minClassConfidence)
            .putString(KEY_CAPTURE_MODE, settings.preferredCaptureMode)
            .putBoolean(KEY_AUTO_SAVE, settings.autoSaveHistory)
            .putBoolean(KEY_SHOW_F2, settings.showLiveClassicalF2)
            .apply()
    }

    fun reset(): AppSettings {
        val defaults = AppSettings()
        save(defaults)
        return defaults
    }

    private companion object {
        const val KEY_DIVISOR = "volumetric_divisor"
        const val KEY_BLUR = "min_blur_score"
        const val KEY_BASELINE_CM = "min_baseline_cm"
        const val KEY_CONF = "min_class_confidence"
        const val KEY_CAPTURE_MODE = "preferred_capture_mode"
        const val KEY_AUTO_SAVE = "auto_save_history"
        const val KEY_SHOW_F2 = "show_live_classical_f2"
    }
}
