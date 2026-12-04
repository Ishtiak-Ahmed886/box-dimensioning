package com.boxmeasure.ai.visualization

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.gestures.detectTransformGestures
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.drawscope.Fill
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.unit.dp
import com.boxmeasure.ai.geometry.CuboidGeometry
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.sin

private data class ProjectedVertex(
    val offset: Offset,
    val zCamera: Float
)

/**
 * Interactive shaded & wireframe 3D cuboid viewer supporting drag-to-rotate and pinch-to-zoom,
 * painter-sorted translucent faces, and optional wireframe-only inspection.
 */
@Composable
fun Cuboid3DViewer(
    lengthCm: Float,
    widthCm: Float,
    heightCm: Float,
    modifier: Modifier = Modifier,
    wireframeOnly: Boolean = false,
    resetTrigger: Int = 0
) {
    var yaw by remember { mutableFloatStateOf(0.56f) }
    var pitch by remember { mutableFloatStateOf(0.44f) }
    var zoomScale by remember { mutableFloatStateOf(1.0f) }

    LaunchedEffect(resetTrigger) {
        if (resetTrigger > 0) {
            yaw = 0.56f
            pitch = 0.44f
            zoomScale = 1.0f
        }
    }

    Box(
        modifier = modifier
            .clip(RoundedCornerShape(18.dp))
            .background(Color(0xFFF3F4F6))
            .border(1.dp, Color(0xFFE5E7EB), RoundedCornerShape(18.dp))
            .pointerInput(Unit) {
                detectTransformGestures { _, pan, zoom, _ ->
                    yaw += pan.x * 0.01f
                    pitch = (pitch + pan.y * 0.01f).coerceIn(-1.25f, 1.25f)
                    zoomScale = (zoomScale * zoom).coerceIn(0.6f, 2.3f)
                }
            }
    ) {
        Canvas(modifier = Modifier.fillMaxSize()) {
            val safeL = max(0.5f, lengthCm)
            val safeW = max(0.5f, widthCm)
            val safeH = max(0.5f, heightCm)
            val maxDim = max(safeL, max(safeW, safeH))
            val sx = safeL / maxDim
            val sy = safeH / maxDim
            val sz = safeW / maxDim

            val cosY = cos(yaw)
            val sinY = sin(yaw)
            val cosP = cos(pitch)
            val sinP = sin(pitch)

            val scalePx = minOf(size.width, size.height) * 0.50f * zoomScale
            val cx = size.width / 2f
            val cy = size.height / 2f - 6f

            fun projectLocal(x0: Float, y0: Float, z0: Float): ProjectedVertex {
                val x1 = x0 * cosY + z0 * sinY
                val z1 = -x0 * sinY + z0 * cosY
                val y2 = y0 * cosP - z1 * sinP
                val z2 = y0 * sinP + z1 * cosP
                val perspective = 2.8f / (2.8f - z2)
                return ProjectedVertex(
                    offset = Offset(cx + x1 * scalePx * perspective, cy - y2 * scalePx * perspective),
                    zCamera = z2
                )
            }

            val projected = CuboidGeometry.UNIT_CUBOID_8.map { v ->
                projectLocal(v.x * sx, v.y * sy, v.z * sz)
            }

            if (!wireframeOnly) {
                val sortedFaces = CuboidGeometry.FACES_6
                    .map { face ->
                        val avgZ = face.sumOf { projected[it].zCamera.toDouble() }.toFloat() / 4f
                        face to avgZ
                    }
                    .sortedBy { it.second }

                for ((face, avgZ) in sortedFaces) {
                    val path = Path().apply {
                        val p0 = projected[face[0]].offset
                        moveTo(p0.x, p0.y)
                        for (i in 1 until 4) {
                            val pi = projected[face[i]].offset
                            lineTo(pi.x, pi.y)
                        }
                        close()
                    }
                    val alpha = if (avgZ >= 0f) 0.28f else 0.16f
                    drawPath(
                        path = path,
                        color = Color(0xFF3B82F6).copy(alpha = alpha),
                        style = Fill
                    )
                }
            }

            for ((a, b) in CuboidGeometry.EDGES_12) {
                val pa = projected[a]
                val pb = projected[b]
                val avgZ = 0.5f * (pa.zCamera + pb.zCamera)
                val edgeColor = when {
                    wireframeOnly && a == 0 && b == 4 -> Color(0xFF16A34A)
                    wireframeOnly && a == 0 && b == 1 -> Color(0xFF2563EB)
                    wireframeOnly && a == 0 && b == 2 -> Color(0xFFD97706)
                    avgZ >= 0f -> Color(0xFF2563EB)
                    else -> Color(0xFF60A5FA)
                }
                drawLine(
                    color = edgeColor,
                    start = pa.offset,
                    end = pb.offset,
                    strokeWidth = if (avgZ >= 0f) 4.2f else 2.8f
                )
            }

            val boxHalf = 5.5f
            for (pt in projected) {
                val topLeft = Offset(pt.offset.x - boxHalf, pt.offset.y - boxHalf)
                val sqSize = Size(boxHalf * 2f, boxHalf * 2f)
                drawRect(color = Color(0xFF1E293B), topLeft = topLeft, size = sqSize, style = Fill)
                drawRect(color = Color(0xFF93C5FD), topLeft = topLeft, size = sqSize, style = Stroke(width = 1.5f))
            }
        }

        Text(
            "Drag to rotate \u00B7 Pinch to zoom",
            color = Color(0xFF64748B),
            style = MaterialTheme.typography.labelSmall,
            modifier = Modifier
                .align(Alignment.BottomCenter)
                .padding(bottom = 10.dp)
        )
    }
}
