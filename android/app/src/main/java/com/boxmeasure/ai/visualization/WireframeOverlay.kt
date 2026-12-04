package com.boxmeasure.ai.visualization

import androidx.compose.foundation.Canvas
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.drawscope.Stroke
import com.boxmeasure.ai.common.DetectionResult
import com.boxmeasure.ai.common.DetectorComparisonSummary
import com.boxmeasure.ai.geometry.CuboidGeometry

@Composable
fun WireframeOverlay(
    detection: DetectionResult?,
    imageWidth: Int,
    imageHeight: Int,
    modifier: Modifier = Modifier,
    overrideEdgeColor: Color? = null,
    strokeWidthPx: Float = 4.5f,
    drawCornerDots: Boolean = true,
    classicalComparison: DetectorComparisonSummary? = null
) {
    Canvas(modifier = modifier) {
        if (imageWidth <= 0 || imageHeight <= 0) return@Canvas
        val sx = size.width / imageWidth.toFloat()
        val sy = size.height / imageHeight.toFloat()

        // Optional F2 Classical Sobel 2D contour bounding box (dashed amber rectangle)
        val f2 = classicalComparison
        if (f2 != null && f2.classicalDetected && f2.classicalBboxRight > f2.classicalBboxLeft && f2.classicalBboxBottom > f2.classicalBboxTop) {
            val left = f2.classicalBboxLeft * sx
            val top = f2.classicalBboxTop * sy
            val width = (f2.classicalBboxRight - f2.classicalBboxLeft) * sx
            val height = (f2.classicalBboxBottom - f2.classicalBboxTop) * sy
            drawRect(
                color = Color(0xFFF59E0B),
                topLeft = Offset(left, top),
                size = Size(width, height),
                style = Stroke(
                    width = 4.0f,
                    pathEffect = PathEffect.dashPathEffect(floatArrayOf(16f, 10f), 0f)
                )
            )
        }

        if (detection == null) return@Canvas
        val pts = detection.corners

        if (pts.size == 8) {
            val edgeColor = overrideEdgeColor
                ?: if (detection.category.isSupported()) Color(0xFF4F46E5) else Color(0xFFEF4444)
            for ((a, b) in CuboidGeometry.EDGES_12) {
                val p1 = pts[a]
                val p2 = pts[b]
                drawLine(
                    color = edgeColor,
                    start = Offset(p1.x * sx, p1.y * sy),
                    end = Offset(p2.x * sx, p2.y * sy),
                    strokeWidth = strokeWidthPx
                )
            }
            if (drawCornerDots) {
                for (c in pts) {
                    val center = Offset(c.x * sx, c.y * sy)
                    drawCircle(
                        color = Color.White,
                        radius = 7f,
                        center = center
                    )
                    drawCircle(
                        color = if (c.isOccluded) Color(0xFFF59E0B) else edgeColor,
                        radius = 7f,
                        center = center,
                        style = Stroke(width = 2.5f)
                    )
                }
            }
        }
    }
}
