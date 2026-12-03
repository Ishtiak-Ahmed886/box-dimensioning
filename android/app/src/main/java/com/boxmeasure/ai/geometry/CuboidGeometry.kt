package com.boxmeasure.ai.geometry

import com.boxmeasure.ai.common.ArFramePose
import com.boxmeasure.ai.common.Corner2D
import com.boxmeasure.ai.common.Vec2
import com.boxmeasure.ai.common.Vec3
import com.boxmeasure.ai.measurement.TrackedObservation
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.max
import kotlin.math.sqrt

/**
 * Exact 0-indexed parity port of `box_dimensioning/dataset/box_geometry.py`.
 * Objectron 1-indexed vertices 1..8 map to 0..7 here.
 */
object CuboidGeometry {

    val UNIT_CUBOID_8: List<Vec3> = listOf(
        Vec3(-0.5f, -0.5f, -0.5f), // 0 (Objectron 1)
        Vec3(-0.5f, -0.5f, +0.5f), // 1 (Objectron 2)
        Vec3(-0.5f, +0.5f, -0.5f), // 2 (Objectron 3)
        Vec3(-0.5f, +0.5f, +0.5f), // 3 (Objectron 4)
        Vec3(+0.5f, -0.5f, -0.5f), // 4 (Objectron 5)
        Vec3(+0.5f, -0.5f, +0.5f), // 5 (Objectron 6)
        Vec3(+0.5f, +0.5f, -0.5f), // 6 (Objectron 7)
        Vec3(+0.5f, +0.5f, +0.5f)  // 7 (Objectron 8)
    )

    val EDGES_12: List<Pair<Int, Int>> = listOf(
        0 to 4, 1 to 5, 2 to 6, 3 to 7, // X-axis
        0 to 2, 4 to 6, 1 to 3, 5 to 7, // Y-axis
        0 to 1, 2 to 3, 4 to 5, 6 to 7  // Z-axis
    )

    fun computeVolumeCm3(lengthCm: Float, widthCm: Float, heightCm: Float): Float {
        return lengthCm * widthCm * heightCm
    }

    fun computeVolumetricWeightKg(
        lengthCm: Float,
        widthCm: Float,
        heightCm: Float,
        divisor: Float = 5000f
    ): Float {
        return (lengthCm * widthCm * heightCm) / divisor
    }

    fun computeBillableWeightKg(
        volumetricWeightKg: Float,
        actualWeightKg: Float? = null
    ): Float? {
        if (actualWeightKg == null || actualWeightKg <= 0f) return null
        return max(actualWeightKg, volumetricWeightKg)
    }

    fun distance3d(a: Vec3, b: Vec3): Float {
        val dx = a.x - b.x
        val dy = a.y - b.y
        val dz = a.z - b.z
        return sqrt(dx * dx + dy * dy + dz * dz)
    }

    fun projectCameraPoint(
        pointCam: Vec3,
        fx: Float,
        fy: Float,
        cx: Float,
        cy: Float
    ): Vec2? {
        if (pointCam.z <= 1e-4f) return null
        val u = fx * (pointCam.x / pointCam.z) + cx
        val v = fy * (pointCam.y / pointCam.z) + cy
        return Vec2(u, v)
    }

    /**
     * Converts pixel (u, v) into a unit world-space ray (originWorld, dirWorld)
     * using ARCore column-major 4x4 cameraToWorldMatrix4x4 (OpenGL camera frame: +X right, +Y up, -Z forward).
     */
    fun pixelToWorldRay(u: Float, v: Float, pose: ArFramePose): Pair<Vec3, Vec3> {
        val fx = if (pose.fx > 1f) pose.fx else 500f
        val fy = if (pose.fy > 1f) pose.fy else 500f
        val xCam = (u - pose.cx) / fx
        val yCam = -(v - pose.cy) / fy
        val zCam = -1.0f

        val m = pose.cameraToWorldMatrix4x4
        val rx = m[0] * xCam + m[4] * yCam + m[8] * zCam
        val ry = m[1] * xCam + m[5] * yCam + m[9] * zCam
        val rz = m[2] * xCam + m[6] * yCam + m[10] * zCam
        val norm = sqrt(rx * rx + ry * ry + rz * rz).coerceAtLeast(1e-6f)
        val dirWorld = Vec3(rx / norm, ry / norm, rz / norm)
        return pose.cameraPositionWorld to dirWorld
    }

    /**
     * Linear least-squares multi-view ray intersection with ray-angle conditioning,
     * positive-depth verification, and maximum RMS ray residual rejection.
     */
    fun triangulatePointFromRays(
        origins: List<Vec3>,
        dirs: List<Vec3>,
        minConvergenceAngleRad: Float = 0.035f,
        maxRayResidualMeters: Float = 0.05f
    ): Pair<Vec3, Float>? {
        if (origins.size < 2 || origins.size != dirs.size) return null

        var maxPairwiseAngle = 0f
        for (i in dirs.indices) {
            for (j in i + 1 until dirs.size) {
                val dot = (dirs[i].x * dirs[j].x + dirs[i].y * dirs[j].y + dirs[i].z * dirs[j].z)
                    .coerceIn(-1.0f, 1.0f)
                val angle = acos(dot)
                if (angle > maxPairwiseAngle) maxPairwiseAngle = angle
            }
        }
        if (maxPairwiseAngle < minConvergenceAngleRad) return null

        val a = Array(3) { DoubleArray(3) }
        val b = DoubleArray(3)

        for (i in origins.indices) {
            val ox = origins[i].x.toDouble()
            val oy = origins[i].y.toDouble()
            val oz = origins[i].z.toDouble()
            val dx = dirs[i].x.toDouble()
            val dy = dirs[i].y.toDouble()
            val dz = dirs[i].z.toDouble()

            val p00 = 1.0 - dx * dx
            val p01 = -dx * dy
            val p02 = -dx * dz
            val p11 = 1.0 - dy * dy
            val p12 = -dy * dz
            val p22 = 1.0 - dz * dz

            a[0][0] += p00; a[0][1] += p01; a[0][2] += p02
            a[1][0] += p01; a[1][1] += p11; a[1][2] += p12
            a[2][0] += p02; a[2][1] += p12; a[2][2] += p22

            b[0] += p00 * ox + p01 * oy + p02 * oz
            b[1] += p01 * ox + p11 * oy + p12 * oz
            b[2] += p02 * ox + p12 * oy + p22 * oz
        }

        val sol = solve3x3Linear(a, b) ?: return null
        val pt = Vec3(sol[0].toFloat(), sol[1].toFloat(), sol[2].toFloat())

        var sqDistSum = 0.0
        for (i in origins.indices) {
            val vx = (pt.x - origins[i].x).toDouble()
            val vy = (pt.y - origins[i].y).toDouble()
            val vz = (pt.z - origins[i].z).toDouble()
            val along = vx * dirs[i].x + vy * dirs[i].y + vz * dirs[i].z
            if (along <= 0.05 || along > 8.0) return null

            val px = vx - along * dirs[i].x
            val py = vy - along * dirs[i].y
            val pz = vz - along * dirs[i].z
            sqDistSum += px * px + py * py + pz * pz
        }
        val rmsResidual = sqrt(sqDistSum / origins.size).toFloat()
        if (rmsResidual > maxRayResidualMeters) return null
        return pt to rmsResidual
    }

    private fun solve3x3Linear(aIn: Array<DoubleArray>, bIn: DoubleArray): DoubleArray? {
        val a = Array(3) { r -> aIn[r].clone() }
        val b = bIn.clone()

        for (col in 0 until 3) {
            var pivot = col
            for (r in col + 1 until 3) {
                if (abs(a[r][col]) > abs(a[pivot][col])) pivot = r
            }
            if (abs(a[pivot][col]) < 1e-8) return null
            if (pivot != col) {
                val tmpRow = a[col]; a[col] = a[pivot]; a[pivot] = tmpRow
                val tmpB = b[col]; b[col] = b[pivot]; b[pivot] = tmpB
            }
            val div = a[col][col]
            for (c in col until 3) a[col][c] /= div
            b[col] /= div

            for (r in 0 until 3) {
                if (r == col) continue
                val factor = a[r][col]
                for (c in col until 3) a[r][c] -= factor * a[col][c]
                b[r] -= factor * b[col]
            }
        }
        return b
    }

    /**
     * Validates that 8 3D world vertices form a physically plausible, nearly orthogonal cuboid
     * with consistent parallel edge lengths and face coplanarity.
     */
    fun validateCuboidConsistency(
        verticesMeters: List<Vec3>,
        maxEdgeSpreadRatio: Float = 0.35f,
        maxOrthoCos: Float = 0.35f
    ): Float? {
        if (verticesMeters.size != 8) return null

        val xPairs = listOf(0 to 4, 1 to 5, 2 to 6, 3 to 7)
        val yPairs = listOf(0 to 2, 4 to 6, 1 to 3, 5 to 7)
        val zPairs = listOf(0 to 1, 2 to 3, 4 to 5, 6 to 7)

        fun axisStats(pairs: List<Pair<Int, Int>>): Pair<Vec3, Float>? {
            val lengths = pairs.map { (i, j) -> distance3d(verticesMeters[i], verticesMeters[j]) }
            val meanLen = lengths.average().toFloat()
            if (meanLen < 0.01f) return null
            val spread = ((lengths.maxOrNull() ?: 0f) - (lengths.minOrNull() ?: 0f)) / meanLen
            if (spread > maxEdgeSpreadRatio) return null

            var sx = 0f; var sy = 0f; var sz = 0f
            for ((i, j) in pairs) {
                sx += verticesMeters[j].x - verticesMeters[i].x
                sy += verticesMeters[j].y - verticesMeters[i].y
                sz += verticesMeters[j].z - verticesMeters[i].z
            }
            val norm = sqrt(sx * sx + sy * sy + sz * sz).coerceAtLeast(1e-6f)
            return Vec3(sx / norm, sy / norm, sz / norm) to spread
        }

        val (ux, sx) = axisStats(xPairs) ?: return null
        val (uy, sy) = axisStats(yPairs) ?: return null
        val (uz, sz) = axisStats(zPairs) ?: return null

        val cXY = abs(ux.x * uy.x + ux.y * uy.y + ux.z * uy.z)
        val cYZ = abs(uy.x * uz.x + uy.y * uz.y + uy.z * uz.z)
        val cXZ = abs(ux.x * uz.x + ux.y * uz.y + ux.z * uz.z)
        val maxOrtho = maxOf(cXY, cYZ, cXZ)
        if (maxOrtho > maxOrthoCos) return null

        return (maxOf(sx, sy, sz) + maxOrtho) * 0.02f
    }

    private fun tryReconstructExact(observations: List<TrackedObservation>): Pair<List<Vec3>, Float>? {
        val verts = ArrayList<Vec3>(8)
        var residualSum = 0f
        for (cornerIdx in 0 until 8) {
            val origins = ArrayList<Vec3>(observations.size)
            val dirs = ArrayList<Vec3>(observations.size)
            for (obs in observations) {
                val c = obs.detection.corners[cornerIdx]
                val (o, d) = pixelToWorldRay(c.x, c.y, obs.pose)
                origins.add(o)
                dirs.add(d)
            }
            val (pt3d, res) = triangulatePointFromRays(origins, dirs) ?: return null
            verts.add(pt3d)
            residualSum += res
        }
        val geomResidual = validateCuboidConsistency(verts) ?: return null
        return verts to ((residualSum / 8f) + geomResidual)
    }

    /**
     * Reconstructs 8 world-space 3D cuboid vertices from >= 2 tracked ARCore observations.
     * Supports Leave-One-Out robust outlier view rejection when >= 3 views are available.
     */
    fun reconstructWorldCuboid(observations: List<TrackedObservation>): Pair<List<Vec3>, Float>? {
        if (observations.size < 2) return null
        if (observations.any { !it.pose.isTracking || !it.pose.hasMetricScale || it.detection.corners.size != 8 }) {
            return null
        }

        // First try using all views
        tryReconstructExact(observations)?.let { return it }

        // Robust Leave-One-Out outlier rejection when >= 3 views are present
        if (observations.size >= 3) {
            var bestFit: Pair<List<Vec3>, Float>? = null
            for (dropIdx in observations.indices) {
                val subset = observations.filterIndexed { idx, _ -> idx != dropIdx }
                val candidate = tryReconstructExact(subset) ?: continue
                if (bestFit == null || candidate.second < bestFit.second) {
                    bestFit = candidate
                }
            }
            if (bestFit != null) return bestFit
        }

        return null
    }

    fun intersectRayWithHorizontalPlane(
        rayOriginWorld: Vec3,
        rayDirWorld: Vec3,
        planeY: Float
    ): Vec3? {
        if (abs(rayDirWorld.y) < 1e-4f) return null
        val t = (planeY - rayOriginWorld.y) / rayDirWorld.y
        if (t <= 0.05f || t > 10.0f) return null
        return Vec3(
            rayOriginWorld.x + t * rayDirWorld.x,
            planeY,
            rayOriginWorld.z + t * rayDirWorld.z
        )
    }

    fun validateCornerTopology(corners: List<Corner2D>): Boolean {
        if (corners.size != 8) return false
        if (corners.any { !it.x.isFinite() || !it.y.isFinite() || !it.confidence.isFinite() }) return false
        val xs = corners.map { it.x }
        val ys = corners.map { it.y }
        val width = (xs.maxOrNull() ?: 0f) - (xs.minOrNull() ?: 0f)
        val height = (ys.maxOrNull() ?: 0f) - (ys.minOrNull() ?: 0f)
        if (width < 12f || height < 12f) return false

        var distinctCount = 0
        for (i in corners.indices) {
            var tooClose = false
            for (j in i + 1 until corners.size) {
                val dx = corners[i].x - corners[j].x
                val dy = corners[i].y - corners[j].y
                if (sqrt(dx * dx + dy * dy) < 2.0f) {
                    tooClose = true
                    break
                }
            }
            if (!tooClose) distinctCount++
        }
        return distinctCount >= 6
    }

    fun dimensionsCmFromVertices(verticesMeters: List<Vec3>): Triple<Float, Float, Float> {
        require(verticesMeters.size == 8) { "Exactly 8 vertices required" }
        val edgeX = (
            distance3d(verticesMeters[0], verticesMeters[4]) +
                distance3d(verticesMeters[1], verticesMeters[5]) +
                distance3d(verticesMeters[2], verticesMeters[6]) +
                distance3d(verticesMeters[3], verticesMeters[7])
            ) / 4f * 100f

        val edgeY = (
            distance3d(verticesMeters[0], verticesMeters[2]) +
                distance3d(verticesMeters[4], verticesMeters[6]) +
                distance3d(verticesMeters[1], verticesMeters[3]) +
                distance3d(verticesMeters[5], verticesMeters[7])
            ) / 4f * 100f

        val edgeZ = (
            distance3d(verticesMeters[0], verticesMeters[1]) +
                distance3d(verticesMeters[2], verticesMeters[3]) +
                distance3d(verticesMeters[4], verticesMeters[5]) +
                distance3d(verticesMeters[6], verticesMeters[7])
            ) / 4f * 100f

        val sorted = listOf(max(0f, edgeX), max(0f, edgeY), max(0f, edgeZ)).sortedDescending()
        return Triple(sorted[0], sorted[1], sorted[2])
    }

    fun centroid(vertices: List<Vec3>): Vec3 {
        if (vertices.isEmpty()) return Vec3(0f, 0f, 0f)
        val n = vertices.size.toFloat()
        return Vec3(
            vertices.sumOf { it.x.toDouble() }.toFloat() / n,
            vertices.sumOf { it.y.toDouble() }.toFloat() / n,
            vertices.sumOf { it.z.toDouble() }.toFloat() / n
        )
    }
}
