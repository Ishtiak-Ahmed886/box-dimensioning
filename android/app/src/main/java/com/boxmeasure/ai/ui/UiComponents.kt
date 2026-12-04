package com.boxmeasure.ai.ui

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

internal object BoxMeasureColors {
    val BgCanvas = Color(0xFFF8FAFC)
    val CardSurface = Color(0xFFFFFFFF)
    val CardSubtle = Color(0xFFF1F5F9)
    val CardBorder = Color(0xFFE2E8F0)
    val PrimaryBlue = Color(0xFF2563EB)
    val PrimarySoft = Color(0xFFEFF6FF)
    val PrimaryContainer = Color(0xFFDBEAFE)
    val SlateDark = Color(0xFF0F172A)
    val SlateBody = Color(0xFF334155)
    val SlateMuted = Color(0xFF64748B)
    val SuccessBg = Color(0xFFDCFCE7)
    val SuccessText = Color(0xFF15803D)
    val WarnBg = Color(0xFFFEF3C7)
    val WarnText = Color(0xFFB45309)
    val ErrorBg = Color(0xFFFEE2E2)
    val ErrorText = Color(0xFFB91C1C)
    val CyanAccent = Color(0xFF06B6D4)
}

internal enum class NavGlyph {
    HOME,
    AR_CUBE,
    VIDEO,
    HISTORY,
    CALIBRATION
}

@Composable
internal fun NavGlyphIcon(
    glyph: NavGlyph,
    tint: Color,
    modifier: Modifier = Modifier.size(22.dp)
) {
    Canvas(modifier = modifier) {
        val w = size.width
        val h = size.height
        val strokeW = size.minDimension * 0.088f
        val stroke = Stroke(width = strokeW, cap = StrokeCap.Round, join = StrokeJoin.Round)
        when (glyph) {
            NavGlyph.HOME -> {
                val p = Path().apply {
                    moveTo(w * 0.14f, h * 0.48f)
                    lineTo(w * 0.50f, h * 0.16f)
                    lineTo(w * 0.86f, h * 0.48f)
                    lineTo(w * 0.86f, h * 0.84f)
                    lineTo(w * 0.60f, h * 0.84f)
                    lineTo(w * 0.60f, h * 0.58f)
                    lineTo(w * 0.40f, h * 0.58f)
                    lineTo(w * 0.40f, h * 0.84f)
                    lineTo(w * 0.14f, h * 0.84f)
                    close()
                }
                drawPath(p, color = tint, style = stroke)
            }
            NavGlyph.AR_CUBE -> {
                val hex = Path().apply {
                    moveTo(w * 0.50f, h * 0.12f)
                    lineTo(w * 0.84f, h * 0.30f)
                    lineTo(w * 0.84f, h * 0.70f)
                    lineTo(w * 0.50f, h * 0.88f)
                    lineTo(w * 0.16f, h * 0.70f)
                    lineTo(w * 0.16f, h * 0.30f)
                    close()
                }
                drawPath(hex, color = tint, style = stroke)
                val center = Offset(w * 0.50f, h * 0.50f)
                drawLine(tint, Offset(w * 0.16f, h * 0.30f), center, strokeWidth = strokeW, cap = StrokeCap.Round)
                drawLine(tint, Offset(w * 0.84f, h * 0.30f), center, strokeWidth = strokeW, cap = StrokeCap.Round)
                drawLine(tint, center, Offset(w * 0.50f, h * 0.88f), strokeWidth = strokeW, cap = StrokeCap.Round)
            }
            NavGlyph.VIDEO -> {
                drawRoundRect(
                    color = tint,
                    topLeft = Offset(w * 0.12f, h * 0.20f),
                    size = Size(w * 0.76f, h * 0.60f),
                    cornerRadius = CornerRadius(w * 0.14f, h * 0.14f),
                    style = stroke
                )
                val tri = Path().apply {
                    moveTo(w * 0.42f, h * 0.36f)
                    lineTo(w * 0.66f, h * 0.50f)
                    lineTo(w * 0.42f, h * 0.64f)
                    close()
                }
                drawPath(tri, color = tint)
            }
            NavGlyph.HISTORY -> {
                drawCircle(
                    color = tint,
                    radius = w * 0.36f,
                    center = Offset(w * 0.50f, h * 0.50f),
                    style = stroke
                )
                drawLine(
                    tint,
                    Offset(w * 0.50f, h * 0.30f),
                    Offset(w * 0.50f, h * 0.52f),
                    strokeWidth = strokeW,
                    cap = StrokeCap.Round
                )
                drawLine(
                    tint,
                    Offset(w * 0.50f, h * 0.52f),
                    Offset(w * 0.65f, h * 0.62f),
                    strokeWidth = strokeW,
                    cap = StrokeCap.Round
                )
            }
            NavGlyph.CALIBRATION -> {
                drawLine(tint, Offset(w * 0.14f, h * 0.32f), Offset(w * 0.86f, h * 0.32f), strokeWidth = strokeW, cap = StrokeCap.Round)
                drawLine(tint, Offset(w * 0.14f, h * 0.68f), Offset(w * 0.86f, h * 0.68f), strokeWidth = strokeW, cap = StrokeCap.Round)
                drawCircle(Color.White, radius = w * 0.11f, center = Offset(w * 0.36f, h * 0.32f))
                drawCircle(tint, radius = w * 0.11f, center = Offset(w * 0.36f, h * 0.32f), style = stroke)
                drawCircle(Color.White, radius = w * 0.11f, center = Offset(w * 0.66f, h * 0.68f))
                drawCircle(tint, radius = w * 0.11f, center = Offset(w * 0.66f, h * 0.68f), style = stroke)
            }
        }
    }
}

@Composable
internal fun StatusChipPill(
    text: String,
    bgColor: Color,
    textColor: Color,
    modifier: Modifier = Modifier
) {
    Surface(
        shape = RoundedCornerShape(20.dp),
        color = bgColor,
        modifier = modifier
    ) {
        Text(
            text = text,
            color = textColor,
            fontSize = 11.sp,
            fontWeight = FontWeight.Bold,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
            modifier = Modifier.padding(horizontal = 10.dp, vertical = 5.dp)
        )
    }
}

@Composable
internal fun AppCard(
    modifier: Modifier = Modifier,
    containerColor: Color = BoxMeasureColors.CardSurface,
    borderColor: Color = BoxMeasureColors.CardBorder,
    content: @Composable ColumnScope.() -> Unit
) {
    Surface(
        shape = RoundedCornerShape(18.dp),
        color = containerColor,
        border = BorderStroke(1.dp, borderColor),
        modifier = modifier.fillMaxWidth()
    ) {
        Column(
            modifier = Modifier.padding(14.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
            content = content
        )
    }
}

@Composable
internal fun SectionTitleBar(
    eyebrow: String,
    title: String,
    trailing: (@Composable () -> Unit)? = null
) {
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically
    ) {
        Column(modifier = Modifier.weight(1f).padding(end = 8.dp)) {
            Text(
                text = eyebrow.uppercase(),
                color = BoxMeasureColors.PrimaryBlue,
                style = MaterialTheme.typography.labelSmall,
                fontWeight = FontWeight.Bold,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )
            Spacer(Modifier.height(1.dp))
            Text(
                text = title,
                color = BoxMeasureColors.SlateDark,
                style = MaterialTheme.typography.titleMedium,
                fontWeight = FontWeight.Bold,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )
        }
        trailing?.invoke()
    }
}

@Composable
internal fun MetricValueTile(
    label: String,
    value: String,
    modifier: Modifier = Modifier,
    valueColor: Color = BoxMeasureColors.SlateDark
) {
    Surface(
        shape = RoundedCornerShape(16.dp),
        color = BoxMeasureColors.CardSurface,
        border = BorderStroke(1.dp, BoxMeasureColors.CardBorder),
        modifier = modifier
    ) {
        Column(
            modifier = Modifier.padding(horizontal = 10.dp, vertical = 12.dp),
            horizontalAlignment = Alignment.CenterHorizontally
        ) {
            Text(
                label,
                fontSize = 10.sp,
                color = BoxMeasureColors.SlateMuted,
                fontWeight = FontWeight.SemiBold,
                maxLines = 1
            )
            Spacer(Modifier.height(4.dp))
            Text(
                value,
                fontSize = 15.sp,
                color = valueColor,
                fontWeight = FontWeight.Bold,
                maxLines = 1
            )
        }
    }
}
