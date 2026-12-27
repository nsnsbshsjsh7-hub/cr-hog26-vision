package com.crhog26.vision

import kotlin.math.abs

/**
 * Pro Hog 2.6 + Universal Tactical Decision Engine.
 * Uses multi-frame velocity-tracked ONNX detections to account for Clash Royale's 1.0s deploy delay
 * and 1.3s Fireball travel time.
 *
 * Clean optional hook: a future vision-native neural policy ONNX model can plug into [decide]
 * before the tactical fallback rules.
 */
class Hog26Brain {

    private var lastPlayedCard: String? = null
    private var lastPlayTimeSec: Double = 0.0
    private var lastPlayLane: Int = 0
    private var lastBuildingTimeSec: Double = 0.0
    private val lastDefTimeSec = doubleArrayOf(0.0, 0.0)
    private val lastDefEnemyCount = intArrayOf(0, 0)
    private var lastCycleTimeSec: Double = 0.0
    private var battleStartSec: Double = 0.0

    fun reset() {
        lastPlayedCard = null
        lastPlayTimeSec = 0.0
        lastPlayLane = 0
        lastBuildingTimeSec = 0.0
        lastDefTimeSec[0] = 0.0
        lastDefTimeSec[1] = 0.0
        lastDefEnemyCount[0] = 0
        lastDefEnemyCount[1] = 0
        lastCycleTimeSec = 0.0
        battleStartSec = 0.0
    }

    private fun pickCard(st: VisionState, candidates: List<String>, minElixir: Int = 0): Pair<Int, String> {
        val el = st.elixir
        if (el < minElixir) return -1 to ""
        for (cand in candidates) {
            for (i in 0 until 4) {
                val nm = st.hand[i]
                if (nm == cand) {
                    val cost = GameConstants.CARD_COST[nm] ?: 4
                    if (el >= cost && (st.ready[i] || el >= cost + 1 || el >= 9)) {
                        return i to nm
                    }
                }
            }
        }
        return -1 to ""
    }

    fun decide(
        st: VisionState,
        allies: List<TrackedUnit>,
        enemies: List<TrackedUnit>,
        nowSec: Double
    ): BrainAction {
        if (!st.inBattle) {
            reset()
            return BrainAction("lobby", reason = "Lobby")
        }
        if (battleStartSec == 0.0) battleStartSec = nowSec

        val el = st.elixir
        val tall = st.tall
        val isDoubleElixir = (nowSec - battleStartSec) >= 120.0

        fun play(slot: Int, card: String, tx: Float, ty: Float, reason: String, defLane: Int = -1): BrainAction {
            val (px, py) = GameConstants.tileToScreenPct(tx, ty, tall)
            lastPlayedCard = card
            lastPlayTimeSec = nowSec
            lastPlayLane = if (tx < 9f) 0 else 1
            if (card in GameConstants.BUILDINGS) lastBuildingTimeSec = nowSec
            if (defLane == 0 || defLane == 1) {
                lastDefTimeSec[defLane] = nowSec
                lastDefEnemyCount[defLane] = enemies.count {
                    (if (it.x < 9f) 0 else 1) == defLane && it.y <= 16.5f
                }
            }
            val isSpell = (card in GameConstants.SMALL_SPELLS) || (card in GameConstants.HEAVY_SPELLS)
            return BrainAction("play", slot, px, py, isSpell, reason.take(24), card)
        }

        // Global minimum cooldown between cards so elixir & card slot update cleanly
        val minCd = if (isDoubleElixir) 0.95 else 1.25
        if ((nowSec - lastPlayTimeSec) < minCd) {
            return BrainAction("wait", reason = "CD E$el")
        }

        // =========================================================================
        // PRIORITY 1: SPELL FINISH ON LOW-HP ENEMY PRINCESS TOWER
        // =========================================================================
        val weakLane = if (st.enemyHp[0] <= st.enemyHp[1]) 0 else 1
        val weakHp = st.enemyHp[weakLane]
        val weakTx = if (weakLane == 0) 3.5f else 14.5f
        if (weakHp in 1..205) {
            val (s, c) = pickCard(st, listOf("fireball", "poison", "rocket", "lightning"))
            if (s >= 0) return play(s, c, weakTx, 25.0f, "Finish $c")
        }
        if (weakHp in 1..95) {
            val (s, c) = pickCard(st, listOf("the_log", "arrows", "zap", "giant_snowball"))
            if (s >= 0) return play(s, c, weakTx, if (c == "the_log") 24.0f else 25.0f, "Finish $c")
        }

        // =========================================================================
        // PRIORITY 2: ACTIVE ENEMY THREATS ON OUR SIDE (OR CROSSING RIVER IN 1s!)
        // =========================================================================
        val threats = enemies
            .filter { it.y <= 16.5f || it.predY(0.8f) <= 15.2f }
            .sortedBy { it.predY(1.0f) }

        val hasBuilding = ((nowSec - lastBuildingTimeSec) < 16.5) ||
            allies.any { it.unit in GameConstants.BUILDINGS && it.y <= 14.5f }

        if (threats.isNotEmpty()) {
            val primary = threats[0]
            val lane = if (primary.x < 9f) 0 else 1
            val rt = (lane == 1)
            val laneEn = threats.filter { (if (it.x < 9f) 0 else 1) == lane }
            val laneAl = allies.filter { it.y <= 15.5f && abs(it.x - primary.x) <= 6.5f }
            val sinceDef = nowSec - lastDefTimeSec[lane]
            val predY1 = primary.predY(1.0f)
            val urgent = predY1 <= 9.0f
            val grew = laneEn.size >= lastDefEnemyCount[lane] + 2

            // Emergency Goblin Barrel / Tower-hugging swarm instant Log!
            val towerSwarms = laneEn.filter {
                it.unit in setOf("goblin", "skeleton", "spear_goblin", "wall_breaker") && it.y <= 9.2f
            }
            if (towerSwarms.size >= 2) {
                val (s, c) = pickCard(st, listOf("the_log", "arrows", "zap", "giant_snowball", "barbarian_barrel", "valkyrie"))
                if (s >= 0) {
                    val tx = towerSwarms.map { it.predX(0.6f) }.average().toFloat()
                    val ty = (towerSwarms.map { it.predY(0.6f) }.average().toFloat() - 0.8f).coerceIn(4.5f, 12.0f)
                    return play(s, c, tx, ty, "Log Barrel!", lane)
                }
            }

            // Elixir Discipline: don't panic-dump when we already defended this lane
            val hasUnpulledWinCon = !hasBuilding && laneEn.any { it.unit in GameConstants.BUILDING_TARGETERS }
            val defCd = if (isDoubleElixir) 1.9 else 2.6
            if (sinceDef < defCd && !urgent && !grew && !hasUnpulledWinCon && laneEn.size <= 2) {
                return BrainAction("wait", reason = "Hold Def E$el")
            }
            if (laneAl.size >= 2 && !urgent && !hasUnpulledWinCon && laneEn.size <= 2 && el < 8) {
                return BrainAction("wait", reason = "Def OK E$el")
            }

            // 2a: Air Threats (Balloon, Lava Hound, Baby Dragon, Bats, Minions, Phoenix)
            val airThreats = laneEn.filter { it.unit in GameConstants.AIR_UNITS }
            if (airThreats.isNotEmpty()) {
                val at = airThreats[0]
                val ay = at.predY(1.0f)
                if (at.unit == "balloon" && ay <= 11.2f) {
                    val (s, c) = pickCard(st, listOf("musketeer", "tesla", "fireball", "ice_spirit", "arrows"))
                    if (s >= 0) {
                        return when (c) {
                            "fireball" -> play(s, c, at.predX(1.1f), (at.predY(1.1f) - 0.6f).coerceIn(5.5f, 14.5f), "FB Balloon", lane)
                            "tesla" -> play(s, c, if (rt) 8.5f else 9.5f, 10.5f, "Tesla Balloon", lane)
                            "musketeer" -> play(s, c, if (rt) 7.0f else 11.0f, 7.8f, "Musk Balloon", lane)
                            else -> play(s, c, at.predX(0.9f), (ay - 1.5f).coerceIn(5.5f, 13.5f), "$c Balloon", lane)
                        }
                    }
                }
                val (s, c) = pickCard(
                    st,
                    listOf(
                        "musketeer", "tesla", "baby_dragon", "archers", "wizard", "ice_spirit",
                        "arrows", "firecracker", "mega_minion", "minions", "electro_wizard", "hunter"
                    )
                )
                if (s >= 0) {
                    if (c in GameConstants.SMALL_SPELLS) {
                        return play(s, c, at.predX(0.9f), (at.predY(0.9f) - 0.5f).coerceIn(5.5f, 14.5f), "$c air", lane)
                    }
                    val tx = if (c in GameConstants.BUILDINGS) (if (rt) 8.5f else 9.5f) else (if (rt) 7.2f else 10.8f)
                    val ty = if (c in GameConstants.BUILDINGS) 10.5f else 8.0f
                    return play(s, c, tx, ty, "$c air", lane)
                }
            }

            // 2b: Building-Targeters (Hog, Giant, RG, Golem, Ram Rider, Royal Hogs) -> Exact 4-3 Cannon Pull!
            val bTargeters = laneEn.filter { it.unit in GameConstants.BUILDING_TARGETERS }
            if (bTargeters.isNotEmpty()) {
                val b = bTargeters[0]
                val by = b.predY(1.0f)
                if (!hasBuilding) {
                    val (s, c) = pickCard(st, listOf("cannon", "tesla", "bomb_tower", "inferno_tower", "tombstone", "goblin_cage"))
                    if (s >= 0) {
                        // 4-3 anti-Hog center pull: drags into BOTH Princess Towers' range!
                        val cx = if (rt) 8.0f else 9.5f
                        val cy = if (by >= 10.5f) 10.5f else 9.0f
                        return play(s, c, cx, cy, "$c pull ${GameConstants.shortCardName(b.unit)}", lane)
                    }
                }
                // Extra DPS if heavy tank, urgent, or no defenders yet
                val heavyBt = b.unit in setOf("giant", "golem", "royal_giant", "electro_giant", "goblin_giant")
                if (urgent || heavyBt || laneAl.isEmpty()) {
                    val (s, c) = pickCard(st, listOf("skeletons", "ice_spirit", "minipekka", "musketeer", "valkyrie", "knight", "ice_golem"))
                    if (s >= 0) {
                        val tx = if (c == "musketeer") (if (rt) 7.2f else 10.8f) else b.predX(0.9f)
                        val ty = if (c == "musketeer") 7.8f else (by - 1.2f).coerceIn(5.5f, 13.0f)
                        return play(s, c, tx, ty, "$c vs ${GameConstants.shortCardName(b.unit)}", lane)
                    }
                }
                return BrainAction("wait", reason = "Cannon OK E$el")
            }

            // 2c: Swarm / Loggable units (>=2 swarms OR Princess / Dart Goblin / Wall Breakers / Firecracker)
            val swarms = laneEn.filter { it.unit in GameConstants.SWARM_UNITS }
            val highPriSwarm = swarms.any { it.unit in setOf("princess", "dart_goblin", "wall_breaker", "firecracker") }
            if (swarms.size >= 2 || highPriSwarm) {
                val (s, c) = pickCard(
                    st,
                    listOf("the_log", "arrows", "zap", "giant_snowball", "barbarian_barrel", "valkyrie", "ice_spirit", "ice_golem", "bomber")
                )
                if (s >= 0) {
                    val tx = swarms[0].predX(1.0f)
                    val ty = (swarms[0].predY(1.0f) - 1.2f).coerceIn(5.0f, 14.0f)
                    return play(s, c, tx, ty, "$c swarm", lane)
                }
            }

            // 2d: Heavy Melee / Medium Ground -> Signature Opposite-Lane Ice Golem Kite!
            if (primary.unit in GameConstants.HEAVY_MELEE && predY1 >= 8.5f && lastPlayedCard != "ice_golem") {
                val (s, c) = pickCard(st, listOf("ice_golem"))
                if (s >= 0) {
                    // Place 1 tile across center into the OPPOSITE lane to drag PEKKA/MK/Valk/Prince across arena!
                    val kiteX = if (rt) 7.5f else 10.2f
                    val kiteY = predY1.coerceIn(10.5f, 13.2f)
                    return play(s, c, kiteX, kiteY, "IG kite ${GameConstants.shortCardName(primary.unit)}", lane)
                }
            }

            // 2e: Center Building pull against multi-unit push or melee
            if (!hasBuilding && (laneEn.size >= 2 || primary.unit in GameConstants.HEAVY_MELEE || urgent)) {
                val (s, c) = pickCard(st, listOf("cannon", "tesla", "bomb_tower", "inferno_tower", "tombstone"))
                if (s >= 0) {
                    return play(s, c, if (rt) 8.2f else 9.5f, 10.0f, "$c def", lane)
                }
            }

            // 2f: Center Skeletons / Ice Spirit / Musketeer / Mini-Tank cleanup
            if (urgent || laneAl.isEmpty()) {
                val (s, c) = pickCard(st, listOf("skeletons", "ice_spirit", "valkyrie", "knight", "minipekka", "musketeer", "ice_golem"))
                if (s >= 0) {
                    val tx = if (c == "musketeer") (if (rt) 7.0f else 11.0f) else (if (rt) 8.5f else 9.5f)
                    val ty = if (c == "musketeer") 7.5f else (predY1 - 1.5f).coerceIn(6.0f, 11.8f)
                    return play(s, c, tx, ty, "Def $c", lane)
                }
            }

            return BrainAction("wait", reason = "Save Def E$el")
        }

        // =========================================================================
        // PRIORITY 3: HIGH-VALUE FIREBALL (CLUSTERS OR TOWER + FIREBALLY CLIP!)
        // =========================================================================
        val fbTargets = enemies.filter { it.unit in GameConstants.FIREBALL_VALUE && it.y <= 26.8f }
        if (fbTargets.size >= 2) {
            for (a in fbTargets) {
                val ax = a.predX(1.25f)
                val ay = a.predY(1.25f)
                val cluster = fbTargets.filter { b ->
                    val dx = ax - b.predX(1.25f)
                    val dy = ay - b.predY(1.25f)
                    dx * dx + dy * dy <= 7.8f
                }
                if (cluster.size >= 2) {
                    val (s, c) = pickCard(st, listOf("fireball", "poison"))
                    if (s >= 0) {
                        val cx = cluster.map { it.predX(1.25f) }.average().toFloat()
                        val cy = (cluster.map { it.predY(1.25f) }.average().toFloat()).coerceIn(6.0f, 26.5f)
                        return play(s, c, cx, cy, "FB Value x${cluster.size}")
                    }
                }
            }
        }
        // Free Tower + High-Value Troop Fireball clip when elixir >= 6!
        if (el >= 6 && fbTargets.isNotEmpty()) {
            val clipTarget = fbTargets.firstOrNull { u ->
                val px = u.predX(1.25f)
                val py = u.predY(1.25f)
                val dLeft = (px - 3.5f) * (px - 3.5f) + (py - 25.0f) * (py - 25.0f)
                val dRight = (px - 14.5f) * (px - 14.5f) + (py - 25.0f) * (py - 25.0f)
                (dLeft <= 6.25f && st.enemyHp[0] > 0) || (dRight <= 6.25f && st.enemyHp[1] > 0)
            }
            if (clipTarget != null) {
                val (s, c) = pickCard(st, listOf("fireball", "poison"))
                if (s >= 0) {
                    val tx = if (clipTarget.x < 9f) 3.5f else 14.5f
                    val cx = (clipTarget.predX(1.25f) + tx) * 0.5f
                    val cy = (clipTarget.predY(1.25f) + 25.0f) * 0.5f
                    return play(s, c, cx, cy, "FB Tower+${GameConstants.shortCardName(clipTarget.unit)}")
                }
            }
        }

        // =========================================================================
        // PRIORITY 4: PRO HOG 2.6 OFFENSE (ONLY WHEN OUR SIDE IS 100% CLEAR!)
        // =========================================================================
        // 4a: Instant Pig-Push Hog right behind our Ice Golem!
        if (lastPlayedCard == "ice_golem" && (nowSec - lastPlayTimeSec) in 0.95..2.9 && el >= 4) {
            val (s, c) = pickCard(st, listOf("hog_rider", "ram_rider", "battle_ram"))
            if (s >= 0) {
                val bx = if (lastPlayLane == 0) 2.0f else 15.5f
                return play(s, c, bx, 14.0f, "Hog+IG push!")
            }
        }

        // 4b: Ice Spirit right behind our Hog Rider for bridge freeze!
        if (lastPlayedCard == "hog_rider" && (nowSec - lastPlayTimeSec) in 0.95..1.8 && el >= 5) {
            val (s, c) = pickCard(st, listOf("ice_spirit"))
            if (s >= 0) {
                val bx = if (lastPlayLane == 0) 2.5f else 15.0f
                return play(s, c, bx, 13.5f, "Hog+Spirit!")
            }
        }

        // 4c: Opponent dropped heavy slow tank / pump in back -> Immediate Opposite-Lane Hog Punish!
        val heavyBack = enemies.filter { it.unit in GameConstants.HEAVY_BACK_TANKS && it.y >= 20.5f }
        if (heavyBack.isNotEmpty() && el >= 4) {
            val (s, c) = pickCard(st, listOf("hog_rider", "ram_rider", "battle_ram", "royal_hogs"))
            if (s >= 0) {
                val bx = if (heavyBack[0].x < 9f) 15.5f else 2.0f
                return play(s, c, bx, 14.0f, "Punish ${GameConstants.shortCardName(heavyBack[0].unit)}")
            }
        }

        // 4d: Counter-Push with surviving ally crossing bridge
        val pushAllies = allies.filter { it.y in 12.0f..19.5f }
        if (pushAllies.isNotEmpty() && el >= 5) {
            val (s, c) = pickCard(st, listOf("hog_rider", "ice_spirit", "skeletons", "musketeer"))
            if (s >= 0) {
                val bx = if (pushAllies[0].x >= 9f) 15.5f else 2.0f
                val tx = if (c == "hog_rider") bx else pushAllies[0].x
                val ty = if (c == "hog_rider") 14.0f else 12.8f
                return play(s, c, tx, ty, "CPush $c")
            }
        }

        // 4e: Planned Ice Golem + Hog Combo OR Solo Pig-Push Hog
        val rtWeak = (weakLane == 1)
        val bridgeX = if (rtWeak) 15.5f else 2.0f
        val comboMinElixir = if (isDoubleElixir) 6 else 7
        if (el >= comboMinElixir && "ice_golem" in st.hand && "hog_rider" in st.hand) {
            val (s, c) = pickCard(st, listOf("ice_golem"))
            if (s >= 0) {
                return play(s, c, if (rtWeak) 14.5f else 3.0f, 14.0f, "IG+Hog combo")
            }
        }
        val hogMinElixir = if (isDoubleElixir) 6 else 8
        if (el >= hogMinElixir) {
            val (s, c) = pickCard(st, listOf("hog_rider", "ram_rider", "battle_ram", "royal_hogs", "goblin_barrel"))
            if (s >= 0) {
                val tx = if (c == "goblin_barrel") (if (rtWeak) 14.5f else 3.5f) else bridgeX
                val ty = if (c == "goblin_barrel") 25.0f else 14.0f
                return play(s, c, tx, ty, "Hog ${if (rtWeak) "R" else "L"}")
            }
        }

        // 4f: Anti-Leak Back Cycle at >= 9.5 (Elixir 10, max once every 2.8s)
        if (el >= 10 && (nowSec - lastCycleTimeSec) >= 2.8) {
            val (s, c) = pickCard(
                st,
                listOf("skeletons", "ice_spirit", "ice_golem", "giant", "musketeer", "valkyrie", "knight", "baby_dragon")
            )
            if (s >= 0) {
                lastCycleTimeSec = nowSec
                return if (c == "skeletons" || c == "ice_spirit") {
                    play(s, c, 8.5f, 1.8f, "Cycle $c")
                } else {
                    play(s, c, if (rtWeak) 14.5f else 3.5f, 2.5f, "Back $c")
                }
            }
        }

        return BrainAction("wait", reason = "Wait E$el")
    }
}
