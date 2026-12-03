package com.boxmeasure.ai.visualization

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.unit.dp
import com.boxmeasure.ai.geometry.CuboidGeometry
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.sin

/**
 * Interactive touch-orbit 3D cuboid wireframe viewer using exact EDGES_12 topology.
 */
@Composable
fun Cuboid3DViewer(
    lengthCm: Float,
    widthCm: Float,
    heightCm: Float,
    modifier: Modifier = Modifier
) {
    var yaw by remember { mutableFloatStateOf(0.6f) }
    var pitch by remember { mutableFloatStateOf(0.4f) }

    Box(
        modifier = modifier
            .clip(RoundedCornerShape(16.dp))
            .background(Color(0xFF0F172A))
            .pointerInput(Unit) {
                detectDragGestures { change, dragAmount ->
                    change.consume()
                    yaw += dragAmount.x * 0.01f
                    pitch = (pitch + dragAmount.y * 0.01f).coerceIn(-1.2f, 1.2f)
                }
            }
    ) {
        Canvas(modifier = Modifier.fillMaxSize()) {
            val maxDim = max(1f, max(lengthCm, max(widthCm, heightCm)))
            val sx = lengthCm / maxDim
            val sy = heightCm / maxDim
            val sz = widthCm / maxDim

            val cosY = cos(yaw)
            val sinY = sin(yaw)
            val cosP = cos(pitch)
            val sinP = sin(pitch)

            val scalePx = minOf(size.width, size.height) * 0.42f
            val cx = size.width / 2f
            val cy = size.height / 2f

            val projected = CuboidGeometry.UNIT_CUBOID_8.map { v ->
                val x0 = v.x * sx
                val y0 = v.y * sy
                val z0 = v.z * sz

                // Yaw around Y
                val x1 = x0 * cosY + z0 * sinY
                val z1 = -x0 * sinY + z0 * cosY
                // Pitch around X
                val y2 = y0 * cosP - z1 * sinP
                val z2 = y0 * sinP + z1 * cosP

                val perspective = 2.6f / (2.6f - z2)
                Offset(cx + x1 * scalePx * perspective, cy - y2 * scalePx * perspective)
            }

            for ((a, b) in CuboidGeometry.EDGES_12) {
                drawLine(
                    color = Color(0xFF22D3EE),
                    start = projected[a],
                    end = projected[b],
                    strokeWidth = 5f
                )
            }
            for (pt in projected) {
                drawCircle(color = Color(0xFF6366F1), radius = 8f, center = pt)
            }
        }
    }
}
