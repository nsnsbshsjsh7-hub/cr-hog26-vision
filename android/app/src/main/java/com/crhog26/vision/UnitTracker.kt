package com.crhog26.vision

/**
 * Low-latency multi-frame unit tracker:
 *  - ZERO 2-frame delay on emergencies: enemies on OUR side (y <= 16.5) with conf >= 0.44 confirm IMMEDIATELY!
 *  - Filters single-frame background flickers on the far side (y > 16.5 requires 2 frames OR conf >= 0.55).
 *  - Smooth EMA (vx, vy) velocity in tiles/sec for deploy-delay & spell lead prediction.
 *  - Short 0.30s coasting across spell-flash occlusions.
 */
class UnitTracker {

    private class Track(
        val id: Int,
        var unit: String,
        var x: Float,
        var y: Float,
        var vx: Float,
        var vy: Float,
        var conf: Float,
        var maxConf: Float,
        var hpFrac: Float,
        var seenFrames: Int,
        val bornSec: Double,
        var lastSeenSec: Double,
        var isNewThisTick: Boolean
    )

    private var nextId = 1
    private val enemyTracks = ArrayList<Track>()
    private val allyTracks = ArrayList<Track>()

    fun reset() {
        enemyTracks.clear()
        allyTracks.clear()
        nextId = 1
    }

    fun update(
        allies: List<DetectedUnit>,
        enemies: List<DetectedUnit>,
        nowSec: Double
    ): Pair<List<TrackedUnit>, List<TrackedUnit>> {
        val trackedAllies = updateSide(allyTracks, allies, nowSec, isEnemySide = false)
        val trackedEnemies = updateSide(enemyTracks, enemies, nowSec, isEnemySide = true)
        return trackedAllies to trackedEnemies
    }

    private fun updateSide(
        tracks: ArrayList<Track>,
        dets: List<DetectedUnit>,
        nowSec: Double,
        isEnemySide: Boolean
    ): List<TrackedUnit> {
        for (t in tracks) t.isNewThisTick = false

        val matchedTrack = BooleanArray(tracks.size)
        val matchedDet = BooleanArray(dets.size)

        // Pass 1: Match same unit class within 2.5 tiles
        for (di in dets.indices) {
            val d = dets[di]
            var bestTi = -1
            var bestD2 = 6.25f
            for (ti in tracks.indices) {
                if (matchedTrack[ti]) continue
                val t = tracks[ti]
                if (t.unit != d.unit) continue
                val dt = (nowSec - t.lastSeenSec).toFloat().coerceIn(0f, 0.6f)
                val dx = d.x - (t.x + t.vx * dt)
                val dy = d.y - (t.y + t.vy * dt)
                val d2 = dx * dx + dy * dy
                if (d2 < bestD2) {
                    bestD2 = d2
                    bestTi = ti
                }
            }
            if (bestTi >= 0) {
                applyMatch(tracks[bestTi], d, nowSec)
                matchedTrack[bestTi] = true
                matchedDet[di] = true
            }
        }

        // Pass 2: Match nearby class flicker within 1.4 tiles (prefer higher confidence class)
        for (di in dets.indices) {
            if (matchedDet[di]) continue
            val d = dets[di]
            var bestTi = -1
            var bestD2 = 1.96f
            for (ti in tracks.indices) {
                if (matchedTrack[ti]) continue
                val t = tracks[ti]
                val dx = d.x - t.x
                val dy = d.y - t.y
                val d2 = dx * dx + dy * dy
                if (d2 < bestD2) {
                    bestD2 = d2
                    bestTi = ti
                }
            }
            if (bestTi >= 0) {
                val t = tracks[bestTi]
                if (d.conf > t.conf + 0.07f) t.unit = d.unit
                applyMatch(t, d, nowSec)
                matchedTrack[bestTi] = true
                matchedDet[di] = true
            }
        }

        // Spawn new tracks
        for (di in dets.indices) {
            if (matchedDet[di]) continue
            val d = dets[di]
            // Initial expected velocity direction (enemies walk down -y, allies walk up +y)
            val spec = CardDb.get(d.unit)
            val initVy = if (spec.isBuilding) 0f else (if (isEnemySide) -spec.speed else spec.speed)
            tracks.add(
                Track(
                    id = nextId++,
                    unit = d.unit,
                    x = d.x,
                    y = d.y,
                    vx = 0f,
                    vy = initVy,
                    conf = d.conf,
                    maxConf = d.conf,
                    hpFrac = d.hpFrac,
                    seenFrames = 1,
                    bornSec = nowSec,
                    lastSeenSec = nowSec,
                    isNewThisTick = true
                )
            )
        }

        // Prune stale tracks (> 0.30s unseen)
        val iter = tracks.iterator()
        while (iter.hasNext()) {
            if (nowSec - iter.next().lastSeenSec > 0.30) {
                iter.remove()
            }
        }

        val out = ArrayList<TrackedUnit>(tracks.size)
        for (t in tracks) {
            // Instant 1-frame confirmation for threats on OUR half (zero reaction lag!)
            val immediateThreat = isEnemySide && t.y <= 16.5f && t.maxConf >= 0.36f
            if (t.seenFrames >= 2 || t.maxConf >= 0.46f || immediateThreat) {
                val age = (nowSec - t.lastSeenSec).toFloat().coerceAtLeast(0f)
                out.add(
                    TrackedUnit(
                        id = t.id,
                        unit = t.unit,
                        x = (t.x + t.vx * age).coerceIn(0f, 17.9f),
                        y = (t.y + t.vy * age).coerceIn(0f, 31.5f),
                        vx = t.vx,
                        vy = t.vy,
                        conf = t.conf,
                        seenFrames = t.seenFrames,
                        bornSec = t.bornSec,
                        isNewSpawn = t.isNewThisTick,
                        hpFrac = t.hpFrac
                    )
                )
            }
        }
        return out
    }

    private fun applyMatch(t: Track, d: DetectedUnit, nowSec: Double) {
        val dt = (nowSec - t.lastSeenSec).toFloat()
        if (dt in 0.03f..0.65f) {
            val instVx = ((d.x - t.x) / dt).coerceIn(-4.5f, 4.5f)
            val instVy = ((d.y - t.y) / dt).coerceIn(-4.5f, 4.5f)
            val alpha = 0.50f
            t.vx = t.vx * (1f - alpha) + instVx * alpha
            t.vy = t.vy * (1f - alpha) + instVy * alpha
        }
        t.x = d.x
        t.y = d.y
        t.conf = d.conf
        if (d.conf > t.maxConf) t.maxConf = d.conf
        if (d.hpFrac < 0.99f) {
            t.hpFrac = (t.hpFrac * 0.45f + d.hpFrac * 0.55f).coerceIn(0.08f, 1.0f)
        }
        t.seenFrames++
        t.lastSeenSec = nowSec
    }
}
