package com.boxmeasure.ai.export

import android.content.Context
import android.net.Uri
import com.boxmeasure.ai.common.MeasurementResult
import com.boxmeasure.ai.common.QualityReport
import com.boxmeasure.ai.history.ScanEntity
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import java.util.Locale

object JsonExporter {
    private val json = Json {
        prettyPrint = true
        encodeDefaults = true
        allowSpecialFloatingPointValues = true
    }
    private val compactJson = Json {
        prettyPrint = false
        encodeDefaults = true
        allowSpecialFloatingPointValues = true
    }
    private val lenientJson = Json {
        ignoreUnknownKeys = true
        allowSpecialFloatingPointValues = true
    }

    const val CSV_HEADER =
        "id,timestamp_ms,category,length_cm,width_cm,height_cm,volume_cm3,volumetric_weight_kg,actual_weight_kg,billable_weight_kg,measurement_method,class_confidence,quality_accepted,quality_reason,quality_flags"

    fun encodeQualityFlags(report: QualityReport): String = compactJson.encodeToString(report)

    fun toJson(result: MeasurementResult): String = json.encodeToString(result)

    fun decodeMeasurementResultOrNull(rawJson: String): MeasurementResult? = runCatching {
        lenientJson.decodeFromString<MeasurementResult>(rawJson)
    }.getOrNull()

    fun escapeCsvField(value: String?): String {
        val raw = value ?: ""
        val needsQuoting = raw.any { it == ',' || it == '"' || it == '\n' || it == '\r' }
        if (!needsQuoting) return raw
        return "\"" + raw.replace("\"", "\"\"") + "\""
    }

    fun toCsv(result: MeasurementResult): String {
        val row = listOf(
            result.id,
            result.timestampMs.toString(),
            result.category.name,
            String.format(Locale.US, "%.2f", result.lengthCm),
            String.format(Locale.US, "%.2f", result.widthCm),
            String.format(Locale.US, "%.2f", result.heightCm),
            String.format(Locale.US, "%.1f", result.volumeCm3),
            String.format(Locale.US, "%.4f", result.volumetricWeightKg),
            result.actualWeightKg?.let { String.format(Locale.US, "%.4f", it) } ?: "UNKNOWN",
            result.billableWeightKg?.let { String.format(Locale.US, "%.4f", it) } ?: "UNKNOWN",
            result.measurementMethod,
            String.format(Locale.US, "%.2f", result.classConfidence),
            result.qualityReport.accepted.toString(),
            result.qualityReport.reason.name,
            encodeQualityFlags(result.qualityReport)
        ).joinToString(",") { escapeCsvField(it) }
        return "$CSV_HEADER\n$row\n"
    }

    private fun scanToCsvRow(scan: ScanEntity): String = listOf(
        scan.id,
        scan.timestampMs.toString(),
        scan.category,
        String.format(Locale.US, "%.2f", scan.lengthCm),
        String.format(Locale.US, "%.2f", scan.widthCm),
        String.format(Locale.US, "%.2f", scan.heightCm),
        String.format(Locale.US, "%.1f", scan.volumeCm3),
        String.format(Locale.US, "%.4f", scan.volumetricWeightKg),
        scan.actualWeightKg?.let { String.format(Locale.US, "%.4f", it) } ?: "UNKNOWN",
        scan.billableWeightKg?.let { String.format(Locale.US, "%.4f", it) } ?: "UNKNOWN",
        scan.measurementMethod,
        String.format(Locale.US, "%.2f", scan.classConfidence),
        scan.qualityAccepted.toString(),
        scan.qualityReason,
        scan.qualityFlags
    ).joinToString(",") { escapeCsvField(it) }

    fun toCsv(scan: ScanEntity): String = "$CSV_HEADER\n${scanToCsvRow(scan)}\n"

    fun toBatchCsv(scans: List<ScanEntity>): String {
        if (scans.isEmpty()) return "$CSV_HEADER\n"
        return buildString {
            append(CSV_HEADER).append('\n')
            scans.forEach { append(scanToCsvRow(it)).append('\n') }
        }
    }

    fun writeTextToUri(context: Context, uri: Uri, content: String): Result<Unit> = runCatching {
        context.contentResolver.openOutputStream(uri)?.use { stream ->
            stream.write(content.toByteArray(Charsets.UTF_8))
        } ?: error("Unable to open output stream for URI: $uri")
    }
}
