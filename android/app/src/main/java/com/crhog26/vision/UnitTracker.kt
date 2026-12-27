package com.crhog26.vision

/**
 * Multi-frame unit tracker that:
 *  1) Filters single-frame low-confidence hallucinations (requires >= 2 frames OR conf >= 0.56).
 *  2) Estimates smooth (vx, vy) velocity in tiles/sec for 1.0s deploy-delay & 1.3s Fireball lead prediction.
 *  3) Coasts briefly (0.35s) across single-frame occlusions (spell flashes / spawn smoke).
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
        var seenFrames: Int,
        var lastSeenSec: Double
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
        val trackedAllies = updateSide(allyTracks, allies, nowSec)
        val trackedEnemies = updateSide(enemyTracks, enemies, nowSec)
        return trackedAllies to trackedEnemies
    }

    private fun updateSide(
        tracks: ArrayList<Track>,
        dets: List<DetectedUnit>,
        nowSec: Double
    ): List<TrackedUnit> {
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
                val dt = (nowSec - t.lastSeenSec).toFloat().coerceIn(0f, 0.7f)
                val px = t.x + t.vx * dt
                val py = t.y + t.vy * dt
                val dx = d.x - px
                val dy = d.y - py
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

        // Pass 2: Match nearby class flickers within 1.4 tiles (keep higher-confidence class name)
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
                if (d.conf > t.conf + 0.08f) t.unit = d.unit
                applyMatch(t, d, nowSec)
                matchedTrack[bestTi] = true
                matchedDet[di] = true
            }
        }

        // Spawn new tracks for unmatched detections
        for (di in dets.indices) {
            if (matchedDet[di]) continue
            val d = dets[di]
            tracks.add(
                Track(
                    id = nextId++,
                    unit = d.unit,
                    x = d.x,
                    y = d.y,
                    vx = 0f,
                    vy = 0f,
                    conf = d.conf,
                    maxConf = d.conf,
                    seenFrames = 1,
                    lastSeenSec = nowSec
                )
            )
        }

        // Prune stale tracks (> 0.38s unseen)
        val iter = tracks.iterator()
        while (iter.hasNext()) {
            if (nowSec - iter.next().lastSeenSec > 0.38) {
                iter.remove()
            }
        }

        // Emit confirmed units (2+ frames OR high single-frame confidence >= 0.56)
        val out = ArrayList<TrackedUnit>(tracks.size)
        for (t in tracks) {
            if (t.seenFrames >= 2 || t.maxConf >= 0.56f) {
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
                        seenFrames = t.seenFrames
                    )
                )
            }
        }
        return out
    }

    private fun applyMatch(t: Track, d: DetectedUnit, nowSec: Double) {
        val dt = (nowSec - t.lastSeenSec).toFloat()
        if (dt in 0.04f..0.75f) {
            val instVx = ((d.x - t.x) / dt).coerceIn(-4.5f, 4.5f)
            val instVy = ((d.y - t.y) / dt).coerceIn(-4.5f, 4.5f)
            val alpha = 0.45f
            t.vx = t.vx * (1f - alpha) + instVx * alpha
            t.vy = t.vy * (1f - alpha) + instVy * alpha
        }
        t.x = d.x
        t.y = d.y
        t.conf = d.conf
        if (d.conf > t.maxConf) t.maxConf = d.conf
        t.seenFrames++
        t.lastSeenSec = nowSec
    }
}
