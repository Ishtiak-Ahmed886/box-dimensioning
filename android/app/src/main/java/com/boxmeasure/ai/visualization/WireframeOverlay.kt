package com.boxmeasure.ai.visualization

import androidx.compose.foundation.Canvas
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.Stroke
import com.boxmeasure.ai.common.DetectionResult
import com.boxmeasure.ai.geometry.CuboidGeometry

@Composable
fun WireframeOverlay(
    detection: DetectionResult?,
    imageWidth: Int,
    imageHeight: Int,
    modifier: Modifier = Modifier
) {
    Canvas(modifier = modifier) {
        if (detection == null || imageWidth <= 0 || imageHeight <= 0) return@Canvas
        val sx = size.width / imageWidth.toFloat()
        val sy = size.height / imageHeight.toFloat()
        val pts = detection.corners

        if (pts.size == 8) {
            val edgeColor = if (detection.category.isSupported()) Color(0xFF22C55E) else Color(0xFFEF4444)
            for ((a, b) in CuboidGeometry.EDGES_12) {
                val p1 = pts[a]
                val p2 = pts[b]
                drawLine(
                    color = edgeColor,
                    start = Offset(p1.x * sx, p1.y * sy),
                    end = Offset(p2.x * sx, p2.y * sy),
                    strokeWidth = 4f
                )
            }
            for (c in pts) {
                val dotColor = if (c.isOccluded) Color(0xFFF59E0B) else Color(0xFF38BDF8)
                drawCircle(
                    color = dotColor,
                    radius = 9f,
                    center = Offset(c.x * sx, c.y * sy)
                )
                drawCircle(
                    color = Color.White,
                    radius = 9f,
                    center = Offset(c.x * sx, c.y * sy),
                    style = Stroke(width = 2f)
                )
            }
        }
    }
}
