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

    val FACES_6: List<IntArray> = listOf(
        intArrayOf(0, 2, 6, 4), // Back (-Z)
        intArrayOf(1, 3, 7, 5), // Front (+Z)
        intArrayOf(0, 1, 5, 4), // Bottom (-Y)
        intArrayOf(2, 3, 7, 6), // Top (+Y)
        intArrayOf(0, 1, 3, 2), // Left (-X)
        intArrayOf(4, 5, 7, 6)  // Right (+X)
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

    private val UNIT_CORNERS_8: Array<FloatArray> = arrayOf(
        floatArrayOf(-0.5f, -0.5f, -0.5f),
        floatArrayOf(-0.5f, -0.5f, 0.5f),
        floatArrayOf(-0.5f, 0.5f, -0.5f),
        floatArrayOf(-0.5f, 0.5f, 0.5f),
        floatArrayOf(0.5f, -0.5f, -0.5f),
        floatArrayOf(0.5f, -0.5f, 0.5f),
        floatArrayOf(0.5f, 0.5f, -0.5f),
        floatArrayOf(0.5f, 0.5f, 0.5f)
    )

    val CUBOID_24_PERMS: List<IntArray> by lazy {
        val axes = arrayOf(
            intArrayOf(1, 0, 0),
            intArrayOf(-1, 0, 0),
            intArrayOf(0, 1, 0),
            intArrayOf(0, -1, 0),
            intArrayOf(0, 0, 1),
            intArrayOf(0, 0, -1)
        )
        val perms = ArrayList<IntArray>(24)
        for (ax in axes) {
            for (ay in axes) {
                val dotXY = ax[0] * ay[0] + ax[1] * ay[1] + ax[2] * ay[2]
                if (dotXY != 0) continue
                val az = intArrayOf(
                    ax[1] * ay[2] - ax[2] * ay[1],
                    ax[2] * ay[0] - ax[0] * ay[2],
                    ax[0] * ay[1] - ax[1] * ay[0]
                )
                val p = IntArray(8)
                for (i in 0 until 8) {
                    val u = UNIT_CORNERS_8[i]
                    val rx = ax[0] * u[0] + ay[0] * u[1] + az[0] * u[2]
                    val ry = ax[1] * u[0] + ay[1] * u[1] + az[1] * u[2]
                    val rz = ax[2] * u[0] + ay[2] * u[1] + az[2] * u[2]
                    var matchIdx = 0
                    for (j in 0 until 8) {
                        val v = UNIT_CORNERS_8[j]
                        if (kotlin.math.abs(v[0] - rx) < 0.1f &&
                            kotlin.math.abs(v[1] - ry) < 0.1f &&
                            kotlin.math.abs(v[2] - rz) < 0.1f
                        ) {
                            matchIdx = j
                            break
                        }
                    }
                    p[i] = matchIdx
                }
                perms.add(p)
            }
        }
        perms
    }

    private fun cgSub(a: Vec3, b: Vec3): Vec3 = Vec3(a.x - b.x, a.y - b.y, a.z - b.z)

    private fun cgAdd(a: Vec3, b: Vec3): Vec3 = Vec3(a.x + b.x, a.y + b.y, a.z + b.z)

    private fun cgScale(a: Vec3, s: Float): Vec3 = Vec3(a.x * s, a.y * s, a.z * s)

    private fun cgDot(a: Vec3, b: Vec3): Float = a.x * b.x + a.y * b.y + a.z * b.z

    private fun cgCross(a: Vec3, b: Vec3): Vec3 = Vec3(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    )

    private fun cgNorm(a: Vec3): Float = kotlin.math.sqrt(cgDot(a, a))

    private fun cgUnit(a: Vec3, fallback: Vec3): Vec3 {
        val n = cgNorm(a)
        return if (n > 1e-6f) cgScale(a, 1f / n) else fallback
    }

    /**
     * Projects a 3D world point into 2D sensor pixel coordinates matching the OpenGL camera-to-world convention.
     * Returns null when the point lies behind or on the near camera plane.
     */
    fun projectWorldPoint(ptWorld: Vec3, pose: com.boxmeasure.ai.common.ArFramePose): com.boxmeasure.ai.common.Vec2? {
        val m = pose.cameraToWorldMatrix4x4
        val relX = ptWorld.x - pose.cameraPositionWorld.x
        val relY = ptWorld.y - pose.cameraPositionWorld.y
        val relZ = ptWorld.z - pose.cameraPositionWorld.z

        val dx = relX * m[0] + relY * m[1] + relZ * m[2]
        val dy = relX * m[4] + relY * m[5] + relZ * m[6]
        val dzNeg = -(relX * m[8] + relY * m[9] + relZ * m[10])
        if (dzNeg <= 1e-4f) return null

        val u = pose.fx * (dx / dzNeg) + pose.cx
        val v = pose.fy * (-dy / dzNeg) + pose.cy
        return com.boxmeasure.ai.common.Vec2(u, v)
    }

    fun rotateSensorPointToDisplay(
        xSensor: Float,
        ySensor: Float,
        sensorW: Int,
        sensorH: Int,
        rotationDeg: Int
    ): Vec2 {
        return when (((rotationDeg % 360) + 360) % 360) {
            90 -> Vec2(sensorH - 1f - ySensor, xSensor)
            180 -> Vec2(sensorW - 1f - xSensor, sensorH - 1f - ySensor)
            270 -> Vec2(ySensor, sensorW - 1f - xSensor)
            else -> Vec2(xSensor, ySensor)
        }
    }

    /**
     * Projects reconstructed 3D world cuboid corners [0..7] onto upright captured display image pixels.
     * Returns emptyList if 8 corners are missing or any corner lies behind the camera near plane.
     */
    fun projectCuboidToDisplayCorners(
        corners3dWorld: List<Vec3>,
        pose: ArFramePose,
        sensorWidth: Int,
        sensorHeight: Int,
        rotationDeg: Int
    ): List<Corner2D> {
        if (corners3dWorld.size != 8 || sensorWidth <= 0 || sensorHeight <= 0) return emptyList()
        val projected = ArrayList<Corner2D>(8)
        for (i in 0 until 8) {
            val sensorPt = projectWorldPoint(corners3dWorld[i], pose) ?: return emptyList()
            val dispPt = rotateSensorPointToDisplay(sensorPt.x, sensorPt.y, sensorWidth, sensorHeight, rotationDeg)
            if (!dispPt.x.isFinite() || !dispPt.y.isFinite()) return emptyList()
            projected.add(Corner2D(index = i, x = dispPt.x, y = dispPt.y, confidence = 1f, isOccluded = false))
        }
        return projected
    }

    /** Computes eigenvalues and orthonormal eigenvectors of a real symmetric 3x3 matrix via Jacobi rotations. */
    private fun jacobiEig3x3(sym: DoubleArray): Pair<DoubleArray, DoubleArray> {
        val a = sym.copyOf()
        val v = doubleArrayOf(
            1.0, 0.0, 0.0,
            0.0, 1.0, 0.0,
            0.0, 0.0, 1.0
        )
        for (iter in 0 until 24) {
            var p = 0
            var q = 1
            var maxVal = kotlin.math.abs(a[1])
            if (kotlin.math.abs(a[2]) > maxVal) {
                p = 0; q = 2; maxVal = kotlin.math.abs(a[2])
            }
            if (kotlin.math.abs(a[5]) > maxVal) {
                p = 1; q = 2; maxVal = kotlin.math.abs(a[5])
            }
            if (maxVal < 1e-12) break
            val app = a[p * 3 + p]
            val aqq = a[q * 3 + q]
            val apq = a[p * 3 + q]
            val tau = (aqq - app) / (2.0 * apq)
            val t = if (tau >= 0.0) {
                1.0 / (tau + kotlin.math.sqrt(1.0 + tau * tau))
            } else {
                -1.0 / (-tau + kotlin.math.sqrt(1.0 + tau * tau))
            }
            val c = 1.0 / kotlin.math.sqrt(1.0 + t * t)
            val s = t * c
            a[p * 3 + p] = app - t * apq
            a[q * 3 + q] = aqq + t * apq
            a[p * 3 + q] = 0.0
            a[q * 3 + p] = 0.0
            for (r in 0 until 3) {
                if (r != p && r != q) {
                    val arp = a[r * 3 + p]
                    val arq = a[r * 3 + q]
                    val nrp = c * arp - s * arq
                    val nrq = s * arp + c * arq
                    a[r * 3 + p] = nrp; a[p * 3 + r] = nrp
                    a[r * 3 + q] = nrq; a[q * 3 + r] = nrq
                }
                val vrp = v[r * 3 + p]
                val vrq = v[r * 3 + q]
                v[r * 3 + p] = c * vrp - s * vrq
                v[r * 3 + q] = s * vrp + c * vrq
            }
        }
        return doubleArrayOf(a[0], a[4], a[8]) to v
    }

    private fun polarOrthogonalize3x3(cols: Array<Vec3>): Array<Vec3> {
        val m = doubleArrayOf(
            cols[0].x.toDouble(), cols[1].x.toDouble(), cols[2].x.toDouble(),
            cols[0].y.toDouble(), cols[1].y.toDouble(), cols[2].y.toDouble(),
            cols[0].z.toDouble(), cols[1].z.toDouble(), cols[2].z.toDouble()
        )
        val mtm = DoubleArray(9)
        for (i in 0 until 3) {
            for (j in 0 until 3) {
                var sum = 0.0
                for (k in 0 until 3) sum += m[k * 3 + i] * m[k * 3 + j]
                mtm[i * 3 + j] = sum
            }
        }
        val (evals, v) = jacobiEig3x3(mtm)
        if (evals.any { it <= 1e-8 }) {
            val u0 = cgUnit(cols[0], Vec3(1f, 0f, 0f))
            val u1 = cgUnit(cgSub(cols[1], cgScale(u0, cgDot(cols[1], u0))), Vec3(0f, 1f, 0f))
            val u2 = cgUnit(cgCross(u0, u1), Vec3(0f, 0f, 1f))
            return arrayOf(u0, u1, u2)
        }
        val invSqrtM = DoubleArray(9)
        for (i in 0 until 3) {
            for (j in 0 until 3) {
                var sum = 0.0
                for (k in 0 until 3) {
                    sum += v[i * 3 + k] * (1.0 / kotlin.math.sqrt(evals[k])) * v[j * 3 + k]
                }
                invSqrtM[i * 3 + j] = sum
            }
        }
        val rMat = DoubleArray(9)
        for (i in 0 until 3) {
            for (j in 0 until 3) {
                var sum = 0.0
                for (k in 0 until 3) sum += m[i * 3 + k] * invSqrtM[k * 3 + j]
                rMat[i * 3 + j] = sum
            }
        }
        var c0 = Vec3(rMat[0].toFloat(), rMat[3].toFloat(), rMat[6].toFloat())
        var c1 = Vec3(rMat[1].toFloat(), rMat[4].toFloat(), rMat[7].toFloat())
        var c2 = Vec3(rMat[2].toFloat(), rMat[5].toFloat(), rMat[8].toFloat())
        if (cgDot(cgCross(c0, c1), c2) < 0f) {
            c2 = cgCross(c0, c1)
        }
        return arrayOf(c0, c1, c2)
    }

    private data class FittedCuboidParams(
        val center: Vec3,
        val axes: Array<Vec3>,
        val extents: FloatArray,
        val signs: Array<FloatArray>
    )

    /**
     * Fits the closest exact orthogonal cuboid (center, orthonormal 3x3 axes via Jacobi polar decomposition,
     * metric extents, and per-vertex sign pattern) to 8 triangulated world corners.
     */
    fun fitOrthogonalCuboid(verts: List<Vec3>): List<Vec3> = fitOrthogonalCuboidInternal(verts).let { p ->
        buildCuboidVertices(p.center, p.axes, p.extents, p.signs)
    }

    private fun fitOrthogonalCuboidInternal(verts: List<Vec3>): FittedCuboidParams {
        val c = Vec3(
            verts.sumOf { it.x.toDouble() }.toFloat() / 8f,
            verts.sumOf { it.y.toDouble() }.toFloat() / 8f,
            verts.sumOf { it.z.toDouble() }.toFloat() / 8f
        )
        // Determine the 3 adjacent edge neighbors from v[0] by finding mutually orthogonal edge directions
        val v0 = verts[0]
        val rel = (1 until 8).map { idx -> idx to cgSub(verts[idx], v0) }
        var bestTriple = Triple(4, 2, 1)
        var bestScore = Float.POSITIVE_INFINITY
        for (a in 0 until rel.size) {
            val va = cgUnit(rel[a].second, Vec3(1f, 0f, 0f))
            for (b in a + 1 until rel.size) {
                val vb = cgUnit(rel[b].second, Vec3(0f, 1f, 0f))
                for (d in b + 1 until rel.size) {
                    val vd = cgUnit(rel[d].second, Vec3(0f, 0f, 1f))
                    val ortho = kotlin.math.abs(cgDot(va, vb)) +
                        kotlin.math.abs(cgDot(va, vd)) +
                        kotlin.math.abs(cgDot(vb, vd))
                    val sumDiag = cgAdd(rel[a].second, cgAdd(rel[b].second, rel[d].second))
                    val diagErr = rel.minOf { cgNorm(cgSub(it.second, sumDiag)) } /
                        kotlin.math.max(0.02f, cgNorm(sumDiag))
                    val score = ortho + diagErr * 2f
                    if (score < bestScore) {
                        bestScore = score
                        bestTriple = Triple(rel[a].first, rel[b].first, rel[d].first)
                    }
                }
            }
        }
        val useObjectronOrder = (bestScore > 0.45f) ||
            (setOf(bestTriple.first, bestTriple.second, bestTriple.third) == setOf(1, 2, 4))
        val (e0, e1, e2) = if (useObjectronOrder) {
            val ex = cgScale(
                cgAdd(
                    cgAdd(cgSub(verts[4], verts[0]), cgSub(verts[5], verts[1])),
                    cgAdd(cgSub(verts[6], verts[2]), cgSub(verts[7], verts[3]))
                ),
                0.25f
            )
            val ey = cgScale(
                cgAdd(
                    cgAdd(cgSub(verts[2], verts[0]), cgSub(verts[6], verts[4])),
                    cgAdd(cgSub(verts[3], verts[1]), cgSub(verts[7], verts[5]))
                ),
                0.25f
            )
            val ez = cgScale(
                cgAdd(
                    cgAdd(cgSub(verts[1], verts[0]), cgSub(verts[3], verts[2])),
                    cgAdd(cgSub(verts[5], verts[4]), cgSub(verts[7], verts[6]))
                ),
                0.25f
            )
            Triple(ex, ey, ez)
        } else {
            Triple(
                cgSub(verts[bestTriple.first], v0),
                cgSub(verts[bestTriple.second], v0),
                cgSub(verts[bestTriple.third], v0)
            )
        }

        val unitCols = arrayOf(
            cgUnit(e0, Vec3(1f, 0f, 0f)),
            cgUnit(e1, Vec3(0f, 1f, 0f)),
            cgUnit(e2, Vec3(0f, 0f, 1f))
        )
        val axes = polarOrthogonalize3x3(unitCols)
        val sx = FloatArray(3)
        val signs = Array(8) { i ->
            val d = cgSub(verts[i], c)
            floatArrayOf(
                if (cgDot(d, axes[0]) >= 0f) 0.5f else -0.5f,
                if (cgDot(d, axes[1]) >= 0f) 0.5f else -0.5f,
                if (cgDot(d, axes[2]) >= 0f) 0.5f else -0.5f
            )
        }
        val signUniqueCount = signs.map {
            "${if (it[0] > 0f) 1 else 0}${if (it[1] > 0f) 1 else 0}${if (it[2] > 0f) 1 else 0}"
        }.toSet().size
        val finalSigns = if (signUniqueCount == 8) signs else UNIT_CORNERS_8
        for (axIdx in 0 until 3) {
            var posMean = 0f
            var negMean = 0f
            var posCount = 0
            var negCount = 0
            for (i in 0 until 8) {
                val proj = cgDot(cgSub(verts[i], c), axes[axIdx])
                if (finalSigns[i][axIdx] > 0f) {
                    posMean += proj; posCount++
                } else {
                    negMean += proj; negCount++
                }
            }
            val span = if (posCount > 0 && negCount > 0) (posMean / posCount) - (negMean / negCount) else cgNorm(e0)
            sx[axIdx] = kotlin.math.max(0.01f, span)
        }
        return FittedCuboidParams(c, axes, sx, finalSigns)
    }

    private fun buildCuboidVertices(
        center: Vec3,
        axes: Array<Vec3>,
        extents: FloatArray,
        signs: Array<FloatArray>
    ): List<Vec3> = (0 until 8).map { i ->
        val lx = signs[i][0] * extents[0]
        val ly = signs[i][1] * extents[1]
        val lz = signs[i][2] * extents[2]
        Vec3(
            center.x + axes[0].x * lx + axes[1].x * ly + axes[2].x * lz,
            center.y + axes[0].y * lx + axes[1].y * ly + axes[2].y * lz,
            center.z + axes[0].z * lx + axes[1].z * ly + axes[2].z * lz
        )
    }

    private fun rodriguesApply(axes: Array<Vec3>, rotVec: DoubleArray): Array<Vec3> {
        val theta = kotlin.math.sqrt(rotVec[0] * rotVec[0] + rotVec[1] * rotVec[1] + rotVec[2] * rotVec[2])
        if (theta < 1e-10) return axes
        val kx = rotVec[0] / theta
        val ky = rotVec[1] / theta
        val kz = rotVec[2] / theta
        val c = kotlin.math.cos(theta)
        val s = kotlin.math.sin(theta)
        val omc = 1.0 - c
        // Right-multiplied R0 * exp([rotVec]_x): transform local columns inside R0 frame
        val dRot = doubleArrayOf(
            c + kx * kx * omc, kx * ky * omc - kz * s, kx * kz * omc + ky * s,
            ky * kx * omc + kz * s, c + ky * ky * omc, ky * kz * omc - kx * s,
            kz * kx * omc - ky * s, kz * ky * omc + kx * s, c + kz * kz * omc
        )
        return Array(3) { col ->
            val x = (axes[0].x * dRot[col] + axes[1].x * dRot[3 + col] + axes[2].x * dRot[6 + col]).toFloat()
            val y = (axes[0].y * dRot[col] + axes[1].y * dRot[3 + col] + axes[2].y * dRot[6 + col]).toFloat()
            val z = (axes[0].z * dRot[col] + axes[1].z * dRot[3 + col] + axes[2].z * dRot[6 + col]).toFloat()
            Vec3(x, y, z)
        }
    }

    private fun solveLinearNxN(mat: Array<DoubleArray>, rhs: DoubleArray): DoubleArray? {
        val n = rhs.size
        val a = Array(n) { r -> mat[r].copyOf() }
        val b = rhs.copyOf()
        for (col in 0 until n) {
            var pivot = col
            var maxVal = kotlin.math.abs(a[col][col])
            for (r in col + 1 until n) {
                val v = kotlin.math.abs(a[r][col])
                if (v > maxVal) {
                    maxVal = v
                    pivot = r
                }
            }
            if (maxVal < 1e-12) return null
            if (pivot != col) {
                val tmpRow = a[col]; a[col] = a[pivot]; a[pivot] = tmpRow
                val tmpB = b[col]; b[col] = b[pivot]; b[pivot] = tmpB
            }
            val inv = 1.0 / a[col][col]
            for (r in col + 1 until n) {
                val factor = a[r][col] * inv
                if (factor == 0.0) continue
                for (k in col until n) a[r][k] -= factor * a[col][k]
                b[r] -= factor * b[col]
            }
        }
        val x = DoubleArray(n)
        for (r in n - 1 downTo 0) {
            var sum = b[r]
            for (k in r + 1 until n) sum -= a[r][k] * x[k]
            x[r] = sum / a[r][r]
        }
        return x
    }

    /**
     * Damped Gauss-Newton 9-DOF refinement optimizing 2D corner reprojection, consistent 2D bboxes,
     * and conditional ARCore horizontal support-plane grounding (active only within 3.5 cm of planeYWorld).
     */
    fun refineCuboid9Dof(
        initialVerts: List<Vec3>,
        observations: List<TrackedObservation>
    ): Pair<List<Vec3>, Float>? {
        if (initialVerts.size != 8 || observations.size < 2) return null
        val initFit = fitOrthogonalCuboidInternal(initialVerts)
        val initMinY = initialVerts.minOf { it.y }
        val validPlanes = observations.mapNotNull { it.pose.planeYWorld }
        val meanPlaneY = if (validPlanes.isNotEmpty()) validPlanes.average().toFloat() else null
        val usePlaneGrounding = meanPlaneY != null && kotlin.math.abs(initMinY - meanPlaneY) <= 0.035f

        val validBboxMask = BooleanArray(observations.size) { idx ->
            val det = observations[idx].detection
            val bw = det.bboxRight - det.bboxLeft
            val bh = det.bboxBottom - det.bboxTop
            if (bw <= 4f || bh <= 4f || det.corners.size != 8) {
                false
            } else {
                val cMinX = det.corners.minOf { it.x }
                val cMaxX = det.corners.maxOf { it.x }
                val cMinY = det.corners.minOf { it.y }
                val cMaxY = det.corners.maxOf { it.y }
                val interW = kotlin.math.max(0f, kotlin.math.min(det.bboxRight, cMaxX) - kotlin.math.max(det.bboxLeft, cMinX))
                val interH = kotlin.math.max(0f, kotlin.math.min(det.bboxBottom, cMaxY) - kotlin.math.max(det.bboxTop, cMinY))
                val inter = interW * interH
                val areaB = bw * bh
                val areaC = kotlin.math.max(1f, (cMaxX - cMinX) * (cMaxY - cMinY))
                val iou = inter / kotlin.math.max(1f, areaB + areaC - inter)
                iou >= 0.45f
            }
        }

        val state = DoubleArray(9).apply {
            this[0] = initFit.center.x.toDouble()
            this[1] = initFit.center.y.toDouble()
            this[2] = initFit.center.z.toDouble()
            this[6] = initFit.extents[0].toDouble()
            this[7] = initFit.extents[1].toDouble()
            this[8] = initFit.extents[2].toDouble()
        }

        fun evalState(p: DoubleArray): Pair<DoubleArray, Double>? {
            val c = Vec3(p[0].toFloat(), p[1].toFloat(), p[2].toFloat())
            val axes = rodriguesApply(initFit.axes, doubleArrayOf(p[3], p[4], p[5]))
            val ext = floatArrayOf(
                kotlin.math.max(0.01f, p[6].toFloat()),
                kotlin.math.max(0.01f, p[7].toFloat()),
                kotlin.math.max(0.01f, p[8].toFloat())
            )
            val verts = buildCuboidVertices(c, axes, ext, initFit.signs)
            val resList = ArrayList<Double>(observations.size * 22 + 2)
            var sqCornerPxSum = 0.0
            var cornerCount = 0

            for (obsIdx in observations.indices) {
                val obs = observations[obsIdx]
                var minU = Float.POSITIVE_INFINITY
                var minV = Float.POSITIVE_INFINITY
                var maxU = Float.NEGATIVE_INFINITY
                var maxV = Float.NEGATIVE_INFINITY
                val spanPx = kotlin.math.max(
                    32f,
                    kotlin.math.max(
                        obs.detection.corners.maxOf { it.x } - obs.detection.corners.minOf { it.x },
                        obs.detection.corners.maxOf { it.y } - obs.detection.corners.minOf { it.y }
                    )
                )
                for (k in 0 until 8) {
                    val proj = projectWorldPoint(verts[k], obs.pose) ?: return null
                    if (proj.x < minU) minU = proj.x
                    if (proj.x > maxU) maxU = proj.x
                    if (proj.y < minV) minV = proj.y
                    if (proj.y > maxV) maxV = proj.y

                    val target = obs.detection.corners[k]
                    val duPx = (proj.x - target.x).toDouble()
                    val dvPx = (proj.y - target.y).toDouble()
                    sqCornerPxSum += duPx * duPx + dvPx * dvPx
                    cornerCount++

                    val confW = kotlin.math.sqrt(target.confidence.coerceIn(0.25f, 1.0f).toDouble())
                    val errPx = kotlin.math.sqrt(duPx * duPx + dvPx * dvPx)
                    val huber = 1.0 / kotlin.math.sqrt(1.0 + (errPx / 12.0) * (errPx / 12.0))
                    val w = confW * huber / spanPx.toDouble()
                    resList.add(duPx * w)
                    resList.add(dvPx * w)
                }
                if (validBboxMask[obsIdx]) {
                    val bw = 0.30 / spanPx.toDouble()
                    resList.add((minU - obs.detection.bboxLeft) * bw)
                    resList.add((minV - obs.detection.bboxTop) * bw)
                    resList.add((maxU - obs.detection.bboxRight) * bw)
                    resList.add((maxV - obs.detection.bboxBottom) * bw)
                }
            }
            if (usePlaneGrounding) {
                val targetY = meanPlaneY!!
                val botY = verts.minOf { it.y }
                val sink = kotlin.math.max(0f, targetY - botY)
                val hover = kotlin.math.max(0f, botY - (targetY + 0.008f))
                resList.add((sink * 3.0f + hover * 1.2f).toDouble())
            }
            val rmsPx = kotlin.math.sqrt(sqCornerPxSum / kotlin.math.max(1, cornerCount))
            return resList.toDoubleArray() to rmsPx
        }

        var currentEval = evalState(state) ?: return null
        var curRes = currentEval.first
        var curCost = 0.5 * curRes.sumOf { it * it }
        var lambda = 1e-2

        for (iter in 0 until 16) {
            val m = curRes.size
            val jtj = Array(9) { DoubleArray(9) }
            val jtr = DoubleArray(9)
            val eps = doubleArrayOf(1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4)
            var jacobianOk = true
            val jCols = Array(9) { col ->
                val pPert = state.copyOf()
                pPert[col] += eps[col]
                val rPert = evalState(pPert)?.first
                if (rPert == null || rPert.size != m) {
                    jacobianOk = false
                    DoubleArray(m)
                } else {
                    DoubleArray(m) { row -> (rPert[row] - curRes[row]) / eps[col] }
                }
            }
            if (!jacobianOk) break

            for (row in 0 until m) {
                val rVal = curRes[row]
                for (i in 0 until 9) {
                    val ji = jCols[i][row]
                    jtr[i] += ji * rVal
                    for (k in i until 9) {
                        jtj[i][k] += ji * jCols[k][row]
                    }
                }
            }
            for (i in 0 until 9) {
                for (k in 0 until i) jtj[i][k] = jtj[k][i]
                jtj[i][i] += lambda * kotlin.math.max(1.0, jtj[i][i]) + 1e-8
                jtr[i] = -jtr[i]
            }

            val delta = solveLinearNxN(jtj, jtr) ?: break
            val stepNorm = kotlin.math.sqrt(delta.sumOf { it * it })
            if (stepNorm < 1e-6) break

            val cand = DoubleArray(9) { i ->
                val v = state[i] + delta[i]
                if (i >= 6) kotlin.math.max(0.01, kotlin.math.min(2.5, v)) else v
            }
            val candEval = evalState(cand)
            if (candEval != null) {
                val candCost = 0.5 * candEval.first.sumOf { it * it }
                if (candCost < curCost) {
                    System.arraycopy(cand, 0, state, 0, 9)
                    curRes = candEval.first
                    curCost = candCost
                    currentEval = candEval
                    lambda = kotlin.math.max(1e-5, lambda * 0.35)
                    if (stepNorm < 1e-4) break
                } else {
                    lambda = kotlin.math.min(1e3, lambda * 4.0)
                }
            } else {
                lambda = kotlin.math.min(1e3, lambda * 4.0)
            }
        }

        val finalCenter = Vec3(state[0].toFloat(), state[1].toFloat(), state[2].toFloat())
        val finalAxes = rodriguesApply(initFit.axes, doubleArrayOf(state[3], state[4], state[5]))
        val finalExt = floatArrayOf(state[6].toFloat(), state[7].toFloat(), state[8].toFloat())
        if (finalExt.any { !it.isFinite() || it < 0.01f || it > 2.5f }) return null
        val finalVerts = buildCuboidVertices(finalCenter, finalAxes, finalExt, initFit.signs)

        // Check final corner reprojection in pixels and convert to metric residual equivalent
        val meanSpan = observations.map { obs ->
            kotlin.math.max(
                40f,
                kotlin.math.max(
                    obs.detection.corners.maxOf { it.x } - obs.detection.corners.minOf { it.x },
                    obs.detection.corners.maxOf { it.y } - obs.detection.corners.minOf { it.y }
                )
            )
        }.average().toFloat()
        val rmsPx = currentEval.second.toFloat()
        if (!rmsPx.isFinite() || rmsPx > kotlin.math.max(22f, 0.10f * meanSpan)) return null

        val meanFocal = observations.map { kotlin.math.max(1f, (it.pose.fx + it.pose.fy) * 0.5f) }.average().toFloat()
        val meanDepth = observations.map { distance3d(finalCenter, it.pose.cameraPositionWorld).coerceIn(0.15f, 3.0f) }.average().toFloat()
        val metricResidual = (rmsPx / meanFocal) * meanDepth
        return finalVerts to metricResidual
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
        val strictGeom = validateCuboidConsistency(verts)
        if (strictGeom != null) {
            val rawResidual = (residualSum / 8f) + strictGeom
            val refined = refineCuboid9Dof(verts, observations)
            return if (refined != null) {
                refined.first to kotlin.math.min(rawResidual, refined.second + strictGeom * 0.25f)
            } else {
                fitOrthogonalCuboid(verts) to rawResidual
            }
        }
        // Allow slightly noisy initial ray intersections to seed 9-DOF refinement,
        // accepting only when refined cuboid passes strict orthogonal & edge checks.
        validateCuboidConsistency(verts, maxEdgeSpreadRatio = 0.60f, maxOrthoCos = 0.55f) ?: return null
        val refined = refineCuboid9Dof(verts, observations) ?: return null
        val postGeom = validateCuboidConsistency(refined.first) ?: return null
        return refined.first to (refined.second + postGeom * 0.25f)
    }

    private fun tryReconstructWithSymmetry(observations: List<TrackedObservation>): Pair<List<Vec3>, Float>? {
        if (observations.size < 3) return null
        val anchorCount = kotlin.math.min(observations.size, 4)
        var bestAnchorVerts: List<Vec3>? = null
        var bestAnchorRes = Float.POSITIVE_INFINITY

        for (b in 1 until anchorCount) {
            val baseDist = distance3d(observations[0].pose.cameraPositionWorld, observations[b].pose.cameraPositionWorld)
            if (baseDist < 0.03f) continue
            for (perm in CUBOID_24_PERMS) {
                val verts = ArrayList<Vec3>(8)
                var rayResSum = 0f
                var ok = true
                for (c in 0 until 8) {
                    val c0 = observations[0].detection.corners[c]
                    val cb = observations[b].detection.corners[perm[c]]
                    val (o0, d0) = pixelToWorldRay(c0.x, c0.y, observations[0].pose)
                    val (ob, db) = pixelToWorldRay(cb.x, cb.y, observations[b].pose)
                    val tri = triangulatePointFromRays(listOf(o0, ob), listOf(d0, db))
                    if (tri == null) {
                        ok = false
                        break
                    }
                    verts.add(tri.first)
                    rayResSum += tri.second
                }
                if (!ok) continue
                val geomRes = validateCuboidConsistency(verts) ?: continue
                val score = (rayResSum / 8f) + geomRes
                if (score < bestAnchorRes) {
                    bestAnchorRes = score
                    bestAnchorVerts = verts
                }
            }
        }

        val refVerts = bestAnchorVerts ?: return null
        val alignedObs = ArrayList<TrackedObservation>(observations.size)
        for (obs in observations) {
            var bestPerm: IntArray? = null
            var bestSqErr = Float.POSITIVE_INFINITY
            val projected = refVerts.map { projectWorldPoint(it, obs.pose) }
            if (projected.any { it == null }) continue
            for (perm in CUBOID_24_PERMS) {
                var sqSum = 0f
                for (c in 0 until 8) {
                    val p = projected[c]!!
                    val detC = obs.detection.corners[perm[c]]
                    val dx = p.x - detC.x
                    val dy = p.y - detC.y
                    sqSum += dx * dx + dy * dy
                }
                if (sqSum < bestSqErr) {
                    bestSqErr = sqSum
                    bestPerm = perm
                }
            }
            if (bestPerm == null) continue
            val reorderedCorners = (0 until 8).map { c ->
                obs.detection.corners[bestPerm[c]].copy(index = c)
            }
            alignedObs.add(obs.copy(detection = obs.detection.copy(corners = reorderedCorners)))
        }

        if (alignedObs.size < 2) return null
        tryReconstructExact(alignedObs)?.let { return it }
        if (alignedObs.size >= 3) {
            var bestFit: Pair<List<Vec3>, Float>? = null
            for (dropIdx in alignedObs.indices) {
                val subset = alignedObs.filterIndexed { idx, _ -> idx != dropIdx }
                val candidate = tryReconstructExact(subset) ?: continue
                if (bestFit == null || candidate.second < bestFit.second) {
                    bestFit = candidate
                }
            }
            if (bestFit != null) return bestFit
        }
        return null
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
        tryReconstructExact(observations)?.let { exact ->
            if (observations.size < 3 || exact.second <= 0.025f) return exact
            val sym = tryReconstructWithSymmetry(observations)
            return if (sym != null && sym.second < exact.second) sym else exact
        }

        // Robust Leave-One-Out outlier rejection + 24-symmetry corner alignment when >= 3 views are present
        if (observations.size >= 3) {
            var bestFit: Pair<List<Vec3>, Float>? = null
            for (dropIdx in observations.indices) {
                val subset = observations.filterIndexed { idx, _ -> idx != dropIdx }
                val candidate = tryReconstructExact(subset) ?: continue
                if (bestFit == null || candidate.second < bestFit.second) {
                    bestFit = candidate
                }
            }
            if (bestFit == null || bestFit.second > 0.015f) {
                val symFit = tryReconstructWithSymmetry(observations)
                if (symFit != null && (bestFit == null || symFit.second < bestFit.second)) {
                    bestFit = symFit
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

    /** OpenCV F1 chessboard calibration baseline + intrinsics sanity utilities. */
    data class CalibrationBenchmarkSummary(
        val rmsErrorPx: Float = 0.4087f,
        val validImagesCount: Int = 13,
        val fx: Float = 536.07f,
        val fy: Float = 536.02f,
        val cx: Float = 342.37f,
        val cy: Float = 235.54f,
        val distCoeffs: FloatArray = floatArrayOf(-0.2651f, -0.0467f, 0.0018f, -0.0003f, 0.2523f),
        val objectronBookReprojPx: Float = 0.9336f,
        val objectronCerealReprojPx: Float = 2.7038f
    )

    data class IntrinsicsSanityReport(
        val widthPx: Int,
        val heightPx: Int,
        val fx: Float,
        val fy: Float,
        val cx: Float,
        val cy: Float,
        val hFovDeg: Float,
        val vFovDeg: Float,
        val focalAspectRatio: Float,
        val isPlausible: Boolean
    )

    fun evaluateIntrinsicsSanity(pose: ArFramePose, widthPx: Int, heightPx: Int): IntrinsicsSanityReport {
        val w = max(1f, widthPx.toFloat())
        val h = max(1f, heightPx.toFloat())
        val fx = max(1f, pose.fx)
        val fy = max(1f, pose.fy)
        val hFov = Math.toDegrees(2.0 * kotlin.math.atan((w / (2.0 * fx)))).toFloat()
        val vFov = Math.toDegrees(2.0 * kotlin.math.atan((h / (2.0 * fy)))).toFloat()
        val ratio = fx / fy
        val cxOk = pose.cx in (0.25f * w)..(0.75f * w)
        val cyOk = pose.cy in (0.25f * h)..(0.75f * h)
        val ok = pose.fx > 100f && pose.fy > 100f && ratio in 0.85f..1.15f && cxOk && cyOk
        return IntrinsicsSanityReport(
            widthPx = widthPx,
            heightPx = heightPx,
            fx = pose.fx,
            fy = pose.fy,
            cx = pose.cx,
            cy = pose.cy,
            hFovDeg = hFov,
            vFovDeg = vFov,
            focalAspectRatio = ratio,
            isPlausible = ok
        )
    }

    /** Undistorts a pixel coordinate using OpenCV Brown-Conrady distortion coefficients (k1, k2, p1, p2, k3). */
    fun undistortPixel(
        u: Float,
        v: Float,
        fx: Float,
        fy: Float,
        cx: Float,
        cy: Float,
        distCoeffs: FloatArray
    ): Vec2 {
        val k1 = distCoeffs.getOrElse(0) { 0f }.toDouble()
        val k2 = distCoeffs.getOrElse(1) { 0f }.toDouble()
        val p1 = distCoeffs.getOrElse(2) { 0f }.toDouble()
        val p2 = distCoeffs.getOrElse(3) { 0f }.toDouble()
        val k3 = distCoeffs.getOrElse(4) { 0f }.toDouble()
        val xDist = (u - cx) / max(1f, fx).toDouble()
        val yDist = (v - cy) / max(1f, fy).toDouble()
        var x = xDist
        var y = yDist
        for (iter in 0 until 5) {
            val r2 = x * x + y * y
            val radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
            val dx = 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
            val dy = p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
            x = (xDist - dx) / radial
            y = (yDist - dy) / radial
        }
        return Vec2((x * fx + cx).toFloat(), (y * fy + cy).toFloat())
    }

    /**
     * F4 Method B: Reconstructs a single-view metric 3D cuboid grounded flush on tracked horizontal AR plane y = planeYWorld.
     * Optimizes 6-DOF [centerX, centerZ, yawRad, sx, sy, sz] via damped Gauss-Newton against detected 2D corners + bbox.
     */
    fun reconstructSingleViewOnPlane(obs: TrackedObservation): Pair<List<Vec3>, Float>? {
        val planeY = obs.pose.planeYWorld ?: return null
        if (!obs.pose.isTracking || !obs.pose.hasMetricScale || obs.detection.corners.size != 8) return null
        val det = obs.detection
        val bw = det.bboxRight - det.bboxLeft
        val bh = det.bboxBottom - det.bboxTop
        if (bw < 12f || bh < 12f) return null

        val bottomU = 0.5f * (det.bboxLeft + det.bboxRight)
        val bottomV = det.bboxTop + 0.85f * bh
        val (camO, rayDir) = pixelToWorldRay(bottomU, bottomV, obs.pose)
        val groundHit = intersectRayWithHorizontalPlane(camO, rayDir, planeY) ?: return null
        val dist = distance3d(camO, groundHit).coerceIn(0.12f, 4.5f)
        val fx = max(100f, obs.pose.fx)
        val fy = max(100f, obs.pose.fy)
        val sx0 = (bw * dist / fx * 0.85f).coerceIn(0.025f, 0.75f).toDouble()
        val sy0 = (bh * dist / fy * 0.75f).coerceIn(0.015f, 0.65f).toDouble()
        val sz0 = (minOf(sx0, sy0) * 0.65).coerceIn(0.02, 0.65)

        val spanPx = max(40f, max(bw, bh))
        fun buildVertices(p: DoubleArray): List<Vec3> {
            val cX = p[0]
            val cZ = p[1]
            val yaw = p[2]
            val sx = p[3].coerceIn(0.015, 1.15)
            val sy = p[4].coerceIn(0.012, 1.15)
            val sz = p[5].coerceIn(0.015, 1.15)
            val cY = planeY.toDouble() + sy * 0.5
            val cosY = kotlin.math.cos(yaw)
            val sinY = kotlin.math.sin(yaw)
            val ax = Vec3(cosY.toFloat(), 0f, -sinY.toFloat())
            val ay = Vec3(0f, 1f, 0f)
            val az = Vec3(sinY.toFloat(), 0f, cosY.toFloat())
            return buildCuboidVertices(
                Vec3(cX.toFloat(), cY.toFloat(), cZ.toFloat()),
                arrayOf(ax, ay, az),
                floatArrayOf(sx.toFloat(), sy.toFloat(), sz.toFloat()),
                UNIT_CORNERS_8
            )
        }

        // Align 8 predicted corners to initial grounded yaw seed using 24 proper symmetries
        var bestPerm = CUBOID_24_PERMS[0]
        var bestYawSeed = 0.0
        var bestSeedErr = Double.POSITIVE_INFINITY
        for (yawDeg in listOf(0.0, 30.0, 60.0, 90.0, 120.0, 150.0)) {
            val candVerts = buildVertices(doubleArrayOf(groundHit.x.toDouble(), groundHit.z.toDouble(), Math.toRadians(yawDeg), sx0, sy0, sz0))
            val candProj = candVerts.map { projectWorldPoint(it, obs.pose) }
            if (candProj.any { it == null }) continue
            for (perm in CUBOID_24_PERMS) {
                var err = 0.0
                for (k in 0 until 8) {
                    val pr = candProj[k]!!
                    val target = det.corners[perm[k]]
                    err += kotlin.math.hypot((pr.x - target.x).toDouble(), (pr.y - target.y).toDouble())
                }
                if (err < bestSeedErr) {
                    bestSeedErr = err
                    bestPerm = perm
                    bestYawSeed = Math.toRadians(yawDeg)
                }
            }
        }
        val alignedTarget = (0 until 8).map { k -> det.corners[bestPerm[k]] }

        fun evalState(p: DoubleArray): Pair<DoubleArray, Double>? {
            val verts = buildVertices(p)
            val res = DoubleArray(20)
            var minU = Float.POSITIVE_INFINITY
            var minV = Float.POSITIVE_INFINITY
            var maxU = Float.NEGATIVE_INFINITY
            var maxV = Float.NEGATIVE_INFINITY
            var sqPx = 0.0
            for (k in 0 until 8) {
                val pr = projectWorldPoint(verts[k], obs.pose) ?: return null
                if (pr.x < minU) minU = pr.x
                if (pr.x > maxU) maxU = pr.x
                if (pr.y < minV) minV = pr.y
                if (pr.y > maxV) maxV = pr.y
                val t = alignedTarget[k]
                val du = (pr.x - t.x).toDouble()
                val dv = (pr.y - t.y).toDouble()
                sqPx += du * du + dv * dv
                val w = kotlin.math.sqrt(t.confidence.coerceIn(0.25f, 1.0f).toDouble()) / spanPx.toDouble()
                res[k * 2] = du * w
                res[k * 2 + 1] = dv * w
            }
            val bW = 0.55 / spanPx.toDouble()
            res[16] = (minU - det.bboxLeft) * bW
            res[17] = (minV - det.bboxTop) * bW
            res[18] = (maxU - det.bboxRight) * bW
            res[19] = (maxV - det.bboxBottom) * bW
            return res to kotlin.math.sqrt(sqPx / 8.0)
        }

        val state = doubleArrayOf(groundHit.x.toDouble(), groundHit.z.toDouble(), bestYawSeed, sx0, sy0, sz0)
        var curEval = evalState(state) ?: return null
        var curCost = 0.5 * curEval.first.sumOf { it * it }
        var lambda = 1e-2
        for (iter in 0 until 12) {
            val m = curEval.first.size
            val jtj = Array(6) { DoubleArray(6) }
            val jtr = DoubleArray(6)
            var okJac = true
            val jCols = Array(6) { col ->
                val pert = state.copyOf()
                pert[col] += 1e-4
                val rPert = evalState(pert)?.first
                if (rPert == null) {
                    okJac = false
                    DoubleArray(m)
                } else {
                    DoubleArray(m) { r -> (rPert[r] - curEval.first[r]) / 1e-4 }
                }
            }
            if (!okJac) break
            for (row in 0 until m) {
                val rv = curEval.first[row]
                for (i in 0 until 6) {
                    val ji = jCols[i][row]
                    jtr[i] += ji * rv
                    for (k in i until 6) jtj[i][k] += ji * jCols[k][row]
                }
            }
            for (i in 0 until 6) {
                for (k in 0 until i) jtj[i][k] = jtj[k][i]
                jtj[i][i] += lambda * max(1.0, jtj[i][i]) + 1e-8
                jtr[i] = -jtr[i]
            }
            val delta = solveLinearNxN(jtj, jtr) ?: break
            val stepNorm = kotlin.math.sqrt(delta.sumOf { it * it })
            if (stepNorm < 1e-6) break
            val cand = DoubleArray(6) { i ->
                val v = state[i] + delta[i]
                if (i >= 3) v.coerceIn(0.015, 1.15) else v
            }
            val candEval = evalState(cand)
            if (candEval != null && 0.5 * candEval.first.sumOf { it * it } < curCost) {
                System.arraycopy(cand, 0, state, 0, 6)
                curEval = candEval
                curCost = 0.5 * candEval.first.sumOf { it * it }
                lambda = max(1e-5, lambda * 0.35)
                if (stepNorm < 1e-4) break
            } else {
                lambda = minOf(1e3, lambda * 4.0)
            }
        }
        val finalVerts = buildVertices(state)
        val rmsPx = curEval.second.toFloat()
        if (!rmsPx.isFinite() || rmsPx > max(26f, 0.14f * spanPx)) return null
        val meanFocal = max(1f, (obs.pose.fx + obs.pose.fy) * 0.5f)
        val metricRes = (rmsPx / meanFocal) * dist
        return finalVerts to metricRes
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

    data class Quick3dFitResult(
        val verticesWorld: List<Vec3>,
        val metricResidualMeters: Float,
        val reprojectionRmsPx: Float,
        val ratioLwh: Triple<Float, Float, Float>,
        val hasMetricScale: Boolean,
        val scaleSource: String,
        val depthMeters: Float?
    )

    fun countVisibleCorners(corners: List<Corner2D>, width: Int, height: Int): Int {
        if (width <= 0 || height <= 0) return 0
        return corners.count { c ->
            c.x.isFinite() && c.y.isFinite() && c.x in 0f..width.toFloat() && c.y in 0f..height.toFloat()
        }
    }

    fun computeReprojectionRmsPx(
        verticesWorld: List<Vec3>,
        detectionCorners: List<Corner2D>,
        pose: ArFramePose
    ): Float? {
        if (verticesWorld.size != 8 || detectionCorners.size != 8) return null
        val projected = verticesWorld.map { projectWorldPoint(it, pose) ?: return null }
        var bestSq = Float.POSITIVE_INFINITY
        for (perm in CUBOID_24_PERMS) {
            var sq = 0f
            for (k in 0 until 8) {
                val dx = projected[k].x - detectionCorners[perm[k]].x
                val dy = projected[k].y - detectionCorners[perm[k]].y
                sq += dx * dx + dy * dy
            }
            if (sq < bestSq) bestSq = sq
        }
        return if (bestSq.isFinite()) sqrt(bestSq / 8f) else null
    }

    /**
     * Single-image Quick 3D cuboid reconstruction supporting ARCore horizontal plane,
     * ARCore Depth API median distance, or normalized scale-uncertain proportions (ratio L:W:H).
     */
    fun reconstructQuick3D(
        obs: TrackedObservation,
        depthHintMeters: Float? = obs.pose.depthCenterMeters
    ): Quick3dFitResult? {
        if (!obs.pose.isTracking || obs.detection.corners.size != 8) return null

        // Prefer exact horizontal plane grounding when ARCore plane is available & physically plausible
        if (obs.pose.planeYWorld != null) {
            val planeFit = reconstructSingleViewOnPlane(obs)
            if (planeFit != null) {
                val (lCm, wCm, hCm) = dimensionsCmFromVertices(planeFit.first)
                if (lCm in 1.0f..140.0f && wCm in 0.8f..140.0f && hCm in 0.4f..140.0f) {
                    val rmsPx = computeReprojectionRmsPx(planeFit.first, obs.detection.corners, obs.pose) ?: 0f
                    val maxD = max(1f, lCm)
                    val ratio = Triple(1f, wCm / maxD, hCm / maxD)
                    val depthEst = distance3d(obs.pose.cameraPositionWorld, centroid(planeFit.first))
                    return Quick3dFitResult(
                        verticesWorld = planeFit.first,
                        metricResidualMeters = planeFit.second,
                        reprojectionRmsPx = rmsPx,
                        ratioLwh = ratio,
                        hasMetricScale = true,
                        scaleSource = "ARCORE_PLANE",
                        depthMeters = depthEst
                    )
                }
            }
        }

        // Fallback/Depth single-view 3D perspective cuboid fit at reference distance dMeters
        val det = obs.detection
        val bw = (det.bboxRight - det.bboxLeft).coerceAtLeast(12f)
        val bh = (det.bboxBottom - det.bboxTop).coerceAtLeast(12f)
        val centerU = 0.5f * (det.bboxLeft + det.bboxRight)
        val centerV = 0.5f * (det.bboxTop + det.bboxBottom)
        val validDepth = depthHintMeters?.takeIf { it.isFinite() && it in 0.12f..4.5f }
        val dMeters = (validDepth ?: 0.45f).toDouble()
        val hasMetric = validDepth != null
        val scaleSrc = if (hasMetric) "ARCORE_DEPTH_API" else "SCALE_UNCERTAIN"

        val (camO, rayDir) = pixelToWorldRay(centerU, centerV, obs.pose)
        val m = obs.pose.cameraToWorldMatrix4x4
        val camRight = cgUnit(Vec3(m[0], m[1], m[2]), Vec3(1f, 0f, 0f))
        val camUp = cgUnit(Vec3(m[4], m[5], m[6]), Vec3(0f, 1f, 0f))
        val camFwd = cgUnit(Vec3(-m[8], -m[9], -m[10]), rayDir)
        val cosFwd = abs(cgDot(rayDir, camFwd)).coerceIn(0.35f, 1.0f).toDouble()
        val rayDistMeters = dMeters / cosFwd

        val fx = max(100f, obs.pose.fx)
        val fy = max(100f, obs.pose.fy)
        val sx0 = (bw * rayDistMeters.toFloat() / fx * 0.85f).coerceIn(0.025f, 1.0f).toDouble()
        val sy0 = (bh * rayDistMeters.toFloat() / fy * 0.85f).coerceIn(0.025f, 1.0f).toDouble()
        val sz0 = (minOf(sx0, sy0) * 0.30).coerceIn(0.015, 0.65)
        val spanPx = max(40f, max(bw, bh))
        val initBase = arrayOf(camRight, camUp, camFwd)

        fun buildVertices(p: DoubleArray): List<Vec3> {
            val cWorld = Vec3(
                (camO.x + rayDir.x * rayDistMeters + camRight.x * p[0] + camUp.x * p[1]).toFloat(),
                (camO.y + rayDir.y * rayDistMeters + camRight.y * p[0] + camUp.y * p[1]).toFloat(),
                (camO.z + rayDir.z * rayDistMeters + camRight.z * p[0] + camUp.z * p[1]).toFloat()
            )
            val axes = rodriguesApply(initBase, doubleArrayOf(p[2], p[3], p[4]))
            val ext = floatArrayOf(
                p[5].coerceIn(0.012, 1.40).toFloat(),
                p[6].coerceIn(0.012, 1.40).toFloat(),
                p[7].coerceIn(0.008, 1.20).toFloat()
            )
            return buildCuboidVertices(cWorld, axes, ext, UNIT_CORNERS_8)
        }

        // Sweep coarse camera-relative 3D rotations (pitch, yaw, roll) to match 24 cuboid symmetries
        var bestPerm = CUBOID_24_PERMS[0]
        var bestSeedRot = DoubleArray(3)
        var bestSeedErr = Double.POSITIVE_INFINITY
        for (rzDeg in listOf(-45.0, 0.0, 45.0, 90.0)) {
            for (ryDeg in listOf(-30.0, 0.0, 30.0)) {
                for (rxDeg in listOf(-40.0, -15.0, 15.0, 40.0)) {
                    val rVec = doubleArrayOf(Math.toRadians(rxDeg), Math.toRadians(ryDeg), Math.toRadians(rzDeg))
                    val candVerts = buildVertices(doubleArrayOf(0.0, 0.0, rVec[0], rVec[1], rVec[2], sx0, sy0, sz0))
                    val candProj = candVerts.map { projectWorldPoint(it, obs.pose) }
                    if (candProj.any { it == null }) continue
                    for (perm in CUBOID_24_PERMS) {
                        var err = 0.0
                        for (k in 0 until 8) {
                            val pr = candProj[k]!!
                            val target = det.corners[perm[k]]
                            err += kotlin.math.hypot((pr.x - target.x).toDouble(), (pr.y - target.y).toDouble())
                        }
                        if (err < bestSeedErr) {
                            bestSeedErr = err
                            bestPerm = perm
                            bestSeedRot = rVec
                        }
                    }
                }
            }
        }
        val alignedTarget = (0 until 8).map { k -> det.corners[bestPerm[k]] }

        fun evalState(p: DoubleArray): Pair<DoubleArray, Double>? {
            val verts = buildVertices(p)
            val res = DoubleArray(20)
            var minU = Float.POSITIVE_INFINITY
            var minV = Float.POSITIVE_INFINITY
            var maxU = Float.NEGATIVE_INFINITY
            var maxV = Float.NEGATIVE_INFINITY
            var sqPx = 0.0
            for (k in 0 until 8) {
                val pr = projectWorldPoint(verts[k], obs.pose) ?: return null
                if (pr.x < minU) minU = pr.x
                if (pr.x > maxU) maxU = pr.x
                if (pr.y < minV) minV = pr.y
                if (pr.y > maxV) maxV = pr.y
                val t = alignedTarget[k]
                val du = (pr.x - t.x).toDouble()
                val dv = (pr.y - t.y).toDouble()
                sqPx += du * du + dv * dv
                val w = kotlin.math.sqrt(t.confidence.coerceIn(0.25f, 1.0f).toDouble()) / spanPx.toDouble()
                res[k * 2] = du * w
                res[k * 2 + 1] = dv * w
            }
            val bW = 0.45 / spanPx.toDouble()
            res[16] = (minU - det.bboxLeft) * bW
            res[17] = (minV - det.bboxTop) * bW
            res[18] = (maxU - det.bboxRight) * bW
            res[19] = (maxV - det.bboxBottom) * bW
            return res to kotlin.math.sqrt(sqPx / 8.0)
        }

        val state = doubleArrayOf(0.0, 0.0, bestSeedRot[0], bestSeedRot[1], bestSeedRot[2], sx0, sy0, sz0)
        var curEval = evalState(state) ?: return null
        var curCost = 0.5 * curEval.first.sumOf { it * it }
        var lambda = 1e-2
        for (iter in 0 until 12) {
            val rows = curEval.first.size
            val jtj = Array(8) { DoubleArray(8) }
            val jtr = DoubleArray(8)
            var okJac = true
            val jCols = Array(8) { col ->
                val pert = state.copyOf()
                pert[col] += 1e-4
                val rPert = evalState(pert)?.first
                if (rPert == null) {
                    okJac = false
                    DoubleArray(rows)
                } else {
                    DoubleArray(rows) { r -> (rPert[r] - curEval.first[r]) / 1e-4 }
                }
            }
            if (!okJac) break
            for (row in 0 until rows) {
                val rv = curEval.first[row]
                for (i in 0 until 8) {
                    val ji = jCols[i][row]
                    jtr[i] += ji * rv
                    for (k in i until 8) jtj[i][k] += ji * jCols[k][row]
                }
            }
            for (i in 0 until 8) {
                for (k in 0 until i) jtj[i][k] = jtj[k][i]
                jtj[i][i] += lambda * max(1.0, jtj[i][i]) + 1e-8
                jtr[i] = -jtr[i]
            }
            val delta = solveLinearNxN(jtj, jtr) ?: break
            val stepNorm = kotlin.math.sqrt(delta.sumOf { it * it })
            if (stepNorm < 1e-6) break
            val cand = DoubleArray(8) { i ->
                val v = state[i] + delta[i]
                if (i >= 5) v.coerceIn(0.008, 1.40) else v
            }
            val candEval = evalState(cand)
            if (candEval != null && 0.5 * candEval.first.sumOf { it * it } < curCost) {
                System.arraycopy(cand, 0, state, 0, 8)
                curEval = candEval
                curCost = 0.5 * candEval.first.sumOf { it * it }
                lambda = max(1e-5, lambda * 0.35)
                if (stepNorm < 1e-4) break
            } else {
                lambda = minOf(1e3, lambda * 4.0)
            }
        }

        val finalVerts = buildVertices(state)
        val rmsPx = curEval.second.toFloat()
        if (!rmsPx.isFinite() || rmsPx > max(48f, 0.28f * spanPx)) return null
        val (lCm, wCm, hCm) = dimensionsCmFromVertices(finalVerts)
        val maxD = max(1f, lCm)
        val ratio = Triple(1f, wCm / maxD, hCm / maxD)
        val meanFocal = max(1f, (fx + fy) * 0.5f)
        val metricRes = (rmsPx / meanFocal) * dMeters.toFloat()
        return Quick3dFitResult(
            verticesWorld = finalVerts,
            metricResidualMeters = metricRes,
            reprojectionRmsPx = rmsPx,
            ratioLwh = ratio,
            hasMetricScale = hasMetric,
            scaleSource = scaleSrc,
            depthMeters = validDepth
        )
    }
}
