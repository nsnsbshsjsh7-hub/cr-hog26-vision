package com.crhog26.vision

import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

/**
 * Pro Universal + Hog 2.6 Utility-Scoring Decision Engine v2.0.
 * Synthesizes battle-tested mechanisms from:
 *  - vegetableleaf/ClashAI: superlinear ThreatValue triage, double-tower-cover geometry (4.4 tiles from river),
 *    anti-spell-pair spacing (2*r from Princess Tower), and deterministic OpponentCycle tracking.
 *  - itzik123/ClashRoyaleAi: capped SpellCatchMap AoE optimization, SolvencyGate with smooth elixir margin taper,
 *    and anti-walk-into-counter lane selection.
 *  - Pbatch/ClashRoyaleBuildABot: legal placement/pocket rules and multi-card utility scoring.
 */
class ProUtilityBrain {

    private data class ScoredPlay(
        val slot: Int,
        val card: String,
        val tx: Float,
        val ty: Float,
        val score: Float,
        val reason: String,
        val defLane: Int = -1,
        val fastFollowup: Boolean = false
    )

    private var lastPlayedCard: String? = null
    private var lastPlayedSlot: Int = -1
    private var lastPlayTimeSec: Double = 0.0
    private var lastPlayLane: Int = 0
    private var lastBuildingTimeSec: Double = 0.0
    private val lastDefTimeSec = doubleArrayOf(0.0, 0.0)
    private val lastDefEnemyCount = intArrayOf(0, 0)
    private var lastCycleTimeSec: Double = 0.0
    private var battleStartSec: Double = 0.0

    fun reset() {
        lastPlayedCard = null
        lastPlayedSlot = -1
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

    fun decide(
        st: VisionState,
        allies: List<TrackedUnit>,
        enemies: List<TrackedUnit>,
        opp: OpponentTracker,
        nowSec: Double
    ): BrainAction {
        if (!st.inBattle) {
            reset()
            return BrainAction("lobby", reason = "Lobby")
        }
        if (battleStartSec == 0.0) battleStartSec = nowSec

        val el = st.effectiveElixir
        val rawEl = st.elixir
        val tall = st.tall
        val elapsed = nowSec - battleStartSec
        val isDouble = elapsed >= 120.0

        // Threat triage per lane (exact superlinear ClashAI threat_value model!)
        val leftThreats = enemies.filter { it.x < 9f && (it.y <= 16.8f || it.predY(0.85f) <= 15.5f) }
        val rightThreats = enemies.filter { it.x >= 9f && (it.y <= 16.8f || it.predY(0.85f) <= 15.5f) }
        val leftDanger = computeLaneDanger(leftThreats, st.allyHp[0])
        val rightDanger = computeLaneDanger(rightThreats, st.allyHp[1])
        val maxDanger = max(leftDanger, rightDanger)
        val underAttack = maxDanger >= 0.075f

        // Dynamic cooldown: ultra-fast 0.48s during emergencies or active combos, 0.85s normal!
        val dtLast = nowSec - lastPlayTimeSec
        val inComboWindow = lastPlayedCard in setOf("ice_golem", "giant", "golem", "hog_rider", "lava_hound") && dtLast in 0.45..2.6
        val minCd = when {
            maxDanger >= 0.25f -> 0.48
            inComboWindow -> 0.55
            isDouble -> 0.65
            else -> 0.88
        }
        if (dtLast < minCd) {
            return BrainAction("wait", reason = "CD E$rawEl")
        }

        // Gather all affordable hand cards (never double-tap the exact same slot within 0.85s!)
        val affordable = ArrayList<Pair<Int, CardSpec>>(4)
        for (i in 0 until 4) {
            val nm = st.hand[i]
            if (nm == "blank") continue
            if (i == lastPlayedSlot && dtLast < 0.85) continue
            val spec = CardDb.get(nm)
            val canAfford = (el + 0.15f >= spec.elixir) && (st.ready[i] || rawEl >= spec.elixir + 1 || rawEl >= 9)
            if (canAfford) {
                affordable.add(i to spec)
            }
        }
        if (affordable.isEmpty()) {
            return BrainAction("wait", reason = "Elix E$rawEl")
        }

        val hasBuilding = ((nowSec - lastBuildingTimeSec) < 16.0) ||
            allies.any { CardDb.get(it.unit).isBuilding && it.y <= 14.5f }
        val spellPairRisk = opp.opponentMayHoldHeavySpell()

        val candidates = ArrayList<ScoredPlay>(24)

        // =========================================================================
        // 1. SPELL CANDIDATES (Tower Finish, Value AoE, Log Corridor, Barrel, Reset)
        // =========================================================================
        for ((slot, spec) in affordable) {
            if (!spec.isSpell || spec.isDeployAnywhere || spec.name == "clone" || spec.name == "mirror") continue
            evaluateSpellCandidate(slot, spec, st, enemies, opp, maxDanger)?.let { candidates.add(it) }
        }

        // =========================================================================
        // 2. DEFENSIVE CANDIDATES (Evaluated for EVERY threatening lane)
        // =========================================================================
        for (lane in 0..1) {
            val laneEn = if (lane == 0) leftThreats else rightThreats
            val danger = if (lane == 0) leftDanger else rightDanger
            if (laneEn.isEmpty() || danger < 0.055f) continue

            val sortedEn = laneEn.sortedBy { it.predY(0.85f) }
            val primary = sortedEn[0]
            val rt = (lane == 1)
            val laneAl = allies.filter { it.y <= 15.8f && abs(it.x - primary.x) <= 6.5f }
            val sinceDef = nowSec - lastDefTimeSec[lane]
            val urgent = primary.predY(0.85f) <= 9.2f || danger >= 0.42f
            val grew = laneEn.size >= lastDefEnemyCount[lane] + 2
            val hasAir = laneEn.any { CardDb.get(it.unit).isAir }
            val hasAirSiege = laneEn.any { it.unit == "balloon" || it.unit == "lava_hound" }
            val hasBldgTargeter = laneEn.any { CardDb.get(it.unit).targetsBuildings }
            val hasHeavyTank = laneEn.any { CardDb.get(it.unit).hp >= 1800f }
            val hasCharger = laneEn.any { CardDb.get(it.unit).isCharger }
            val swarmList = laneEn.filter { CardDb.get(it.unit).hp in 1f..380f }
            val hasSwarm = swarmList.size >= 2 || laneEn.any { it.unit in setOf("princess", "dart_goblin", "wall_breaker", "firecracker") }

            // Backline support behind a tank (Wizard, Witch, Musketeer, Executioner, Sparky, Archer Queen, Bowler)
            val backline = laneEn.firstOrNull { u ->
                val s = CardDb.get(u.unit)
                !s.isAir && s.range >= 3.5f && s.dps >= 110f && u.y <= 15.8f && u.y > primary.y + 0.8f
            }

            // Anti-panic discipline: reduce redundant defense score when we JUST defended this lane & defenders are alive
            val redundantPenalty = when {
                urgent || grew -> 0f
                !hasBuilding && hasBldgTargeter -> 0f
                sinceDef < (if (isDouble) 1.5 else 2.2) && laneAl.isNotEmpty() -> 4.5f
                laneAl.size >= 2 && laneEn.size <= 2 && rawEl < 8 -> 3.8f
                else -> 0f
            }

            // Urgency multiplier (higher if ally tower in this lane is damaged!)
            val allyHp = st.allyHp[lane].coerceAtLeast(400)
            val towerCrisisBoost = if (allyHp < 1100) 1.35f else 1.0f
            val baseUrgency = (2.8f + min(5.5f, danger * 6.5f) + (if (urgent) 2.2f else 0f)) * towerCrisisBoost

            for ((slot, spec) in affordable) {
                if (spec.isSpell) continue

                // 2A: Center 4-3 Double-Tower-Cover Building Pull (measured 4.4 tiles from river!)
                if (spec.isBuilding && !spec.isSiege && !hasBuilding) {
                    val canHitTarget = !hasAirSiege || spec.hitsAir
                    if (canHitTarget || hasBldgTargeter) {
                        var sc = baseUrgency - redundantPenalty - spec.elixir * 0.35f
                        if (hasBldgTargeter) sc += 3.8f
                        if (hasAirSiege && spec.hitsAir) sc += 4.5f // Tesla / Inferno Tower vs Balloon!
                        if (hasHeavyTank && spec.name == "inferno_tower") sc += 4.2f
                        if (hasSwarm && spec.name == "bomb_tower") sc += 2.6f
                        if (spec.name == "elixir_collector") sc -= 10f

                        // Measured 4-3 double-tower-cover spot: (8.0, 10.6) vs right, (9.5, 10.6) vs left
                        val bx = if (rt) 8.0f else 9.5f
                        val by = if (primary.predY(0.85f) >= 10.8f) 10.6f else 9.2f
                        if (spellPairRisk && isSpellPairRisk(bx, by, st.allyHp)) sc -= 0.8f
                        candidates.add(
                            ScoredPlay(slot, spec.name, bx, by, sc, "${GameConstants.shortCardName(spec.name)} pull ${GameConstants.shortCardName(primary.unit)}", lane)
                        )
                    }
                }

                // 2B: Anti-Air Defense (Air Siege & Flyers)
                if (hasAir && spec.hitsAir && spec.isTroop) {
                    val airTarget = sortedEn.first { CardDb.get(it.unit).isAir }
                    var sc = baseUrgency - redundantPenalty - spec.elixir * 0.30f
                    sc += if (hasAirSiege) 4.4f else 2.6f
                    if (spec.range >= 5.0f) sc += 1.4f
                    if (spec.isSplash && swarmList.any { CardDb.get(it.unit).isAir }) sc += 2.2f
                    // Anti-spell-pair placement: sit safely inward away from our Princess Tower & out of enemy splash!
                    val ax = if (rt) 7.4f else 10.6f
                    val ay = if (spec.range >= 4.5f) 7.6f else (airTarget.predY(0.85f) - 1.5f).coerceIn(5.5f, 12.5f)
                    if (spellPairRisk && isSpellPairRisk(ax, ay, st.allyHp)) sc -= 1.0f
                    candidates.add(
                        ScoredPlay(slot, spec.name, ax, ay, sc, "${GameConstants.shortCardName(spec.name)} AA ${GameConstants.shortCardName(airTarget.unit)}", lane)
                    )
                }

                // 2C: Backline Support Assassination (Drop Valkyrie/MiniPEKKA/Knight/MK right ON TOP of Wizard/Witch/Musk!)
                if (backline != null && spec.isTroop && !spec.targetsBuildings && spec.hp >= 500f && spec.range <= 2.2f) {
                    var sc = baseUrgency - redundantPenalty - spec.elixir * 0.28f + 3.4f
                    if (spec.isSplash) sc += 2.0f // Valkyrie / Dark Prince / Mega Knight destroys Witch/Wizard + spawns!
                    if (spec.dps >= 220f) sc += 1.5f // Mini PEKKA deletes Wizard/Musketeer/Sparky!
                    val tx = backline.predX(0.75f)
                    val ty = (backline.predY(0.75f) - 0.5f).coerceIn(5.0f, 14.2f)
                    candidates.add(
                        ScoredPlay(slot, spec.name, tx, ty, sc, "${GameConstants.shortCardName(spec.name)} snipe ${GameConstants.shortCardName(backline.unit)}", lane)
                    )
                }

                // 2D: Opposite-Lane Melee Kiting (Ice Golem / Cheap Mini-Tank drags PEKKA/MK/Valk/Prince across arena!)
                val meleeTarget = sortedEn.firstOrNull { u ->
                    val s = CardDb.get(u.unit)
                    !s.isAir && !s.targetsBuildings && s.range <= 2.2f && s.hp >= 650f && u.predY(0.8f) >= 8.2f
                }
                if (meleeTarget != null && spec.name in setOf("ice_golem", "skeletons", "knight", "ice_spirit") && lastPlayedCard != "ice_golem") {
                    var sc = baseUrgency - redundantPenalty - spec.elixir * 0.35f + 2.9f
                    if (spec.name == "ice_golem") sc += 2.2f
                    val kiteX = if (rt) 7.5f else 10.3f
                    val kiteY = meleeTarget.predY(0.8f).coerceIn(10.2f, 13.4f)
                    candidates.add(
                        ScoredPlay(slot, spec.name, kiteX, kiteY, sc, "Kite ${GameConstants.shortCardName(meleeTarget.unit)}", lane, fastFollowup = true)
                    )
                }

                // 2E: Charge / Sparky Reset & cheap distraction
                if (hasCharger && (spec.isReset || spec.name in setOf("skeletons", "goblins", "guards", "ice_spirit", "electro_spirit"))) {
                    val ch = sortedEn.first { CardDb.get(it.unit).isCharger }
                    var sc = baseUrgency - redundantPenalty - spec.elixir * 0.30f + 3.3f
                    val rx = ch.predX(0.7f)
                    val ry = (ch.predY(0.7f) - 1.5f).coerceIn(5.0f, 13.5f)
                    candidates.add(
                        ScoredPlay(slot, spec.name, rx, ry, sc, "Stop ${GameConstants.shortCardName(ch.unit)}", lane)
                    )
                }

                // 2F: Splash Swarm Clear (Valkyrie, Baby Dragon, Wizard, Bomber, Bowler, Mega Knight, Dark Prince)
                if (hasSwarm && spec.isTroop && spec.isSplash && !spec.targetsBuildings) {
                    val sw = swarmList.firstOrNull() ?: primary
                    var sc = baseUrgency - redundantPenalty - spec.elixir * 0.30f + 3.2f
                    val sx = sw.predX(0.75f)
                    val sy = if (spec.range >= 3.5f) (sw.predY(0.75f) - 3.2f).coerceIn(5.0f, 12.5f) else (sw.predY(0.75f) - 0.8f).coerceIn(5.0f, 13.8f)
                    candidates.add(
                        ScoredPlay(slot, spec.name, sx, sy, sc, "${GameConstants.shortCardName(spec.name)} splash", lane)
                    )
                }

                // 2G: High-DPS Tank Killer & General Ground Defense (Mini PEKKA, PEKKA, Musketeer, Valkyrie, Knight, Skeletons, etc.)
                if (spec.isTroop && !spec.targetsBuildings && (!hasAir || spec.hitsAir || laneEn.any { !CardDb.get(it.unit).isAir })) {
                    val groundTarget = sortedEn.firstOrNull { !CardDb.get(it.unit).isAir } ?: primary
                    var sc = baseUrgency - redundantPenalty - spec.elixir * 0.32f
                    val totalDps = spec.dps * min(spec.count, 4)
                    if (hasHeavyTank && totalDps >= 260f) sc += 3.5f // Mini PEKKA / PEKKA / Hunter / Lumberjack / Barbs / Skeletons
                    if (hasBldgTargeter && totalDps >= 200f) sc += 2.6f
                    if (spec.hp >= 1100f && !hasHeavyTank) sc += 1.8f // Mini-tank soak (Valkyrie / Knight)
                    if (spec.elixir <= 2 && urgent) sc += 2.0f

                    val gx = if (spec.range >= 4.5f) {
                        if (rt) 7.4f else 10.6f
                    } else if (hasBldgTargeter || hasHeavyTank) {
                        groundTarget.predX(0.8f)
                    } else {
                        // Center-pull melee into both towers!
                        if (rt) 8.4f else 9.6f
                    }
                    val gy = if (spec.range >= 4.5f) {
                        7.6f
                    } else {
                        (groundTarget.predY(0.8f) - 1.3f).coerceIn(5.2f, 13.5f)
                    }
                    if (spellPairRisk && spec.range >= 4.5f && isSpellPairRisk(gx, gy, st.allyHp)) sc -= 1.0f
                    candidates.add(
                        ScoredPlay(slot, spec.name, gx, gy, sc, "Def ${GameConstants.shortCardName(spec.name)}", lane)
                    )
                }
            }
        }

        // =========================================================================
        // 3. SIEGE COUNTER (Enemy X-Bow / Mortar at bridge y = 15.5..19.5!)
        // =========================================================================
        val enemySiege = enemies.firstOrNull { CardDb.get(it.unit).isSiege && it.y in 15.0f..20.0f }
        if (enemySiege != null) {
            val sLane = if (enemySiege.x < 9f) 0 else 1
            for ((slot, spec) in affordable) {
                if (spec.isTroop && spec.hp >= 900f) {
                    val tx = if (sLane == 0) 3.5f else 14.5f
                    val sc = 6.5f + (spec.hp / 1200f) - spec.elixir * 0.25f
                    candidates.add(ScoredPlay(slot, spec.name, tx, 14.0f, sc, "Tank ${GameConstants.shortCardName(enemySiege.unit)}", sLane))
                }
            }
        }

        // =========================================================================
        // 4. PRO OFFENSE, COMBOS, PUNISH & COUNTER-PUSH (Only when not overwhelmed!)
        // =========================================================================
        if (maxDanger < 0.22f) {
            val leftRes = laneDefenseResistance(enemies, 0)
            val rightRes = laneDefenseResistance(enemies, 1)

            // Choose optimal attack lane: avoid walking into enemy PEKKA/MK/Cannon/Inferno, prefer weaker standing tower!
            val leftTowerAlive = st.enemyHp[0] > 0
            val rightTowerAlive = st.enemyHp[1] > 0
            val bestAttackLane = when {
                leftTowerAlive && !rightTowerAlive -> 0
                rightTowerAlive && !leftTowerAlive -> 1
                abs(leftRes - rightRes) >= 2.2f -> if (leftRes < rightRes) 0 else 1
                else -> if (st.enemyHp[0] <= st.enemyHp[1]) 0 else 1
            }
            val atkRt = (bestAttackLane == 1)

            // 4A: Fast Combo Follow-Up (Ice Golem -> Hog, Hog -> Ice Spirit!)
            if (lastPlayedCard == "ice_golem" && dtLast in 0.50..2.7 && maxDanger < 0.10f) {
                for ((slot, spec) in affordable) {
                    if (spec.name in setOf("hog_rider", "ram_rider", "battle_ram", "balloon")) {
                        val bx = if (lastPlayLane == 0) 2.0f else 15.5f
                        candidates.add(ScoredPlay(slot, spec.name, bx, 14.2f, 7.6f, "IG+${GameConstants.shortCardName(spec.name)}!"))
                    }
                }
            }
            if (lastPlayedCard == "hog_rider" && dtLast in 0.48..1.6 && maxDanger < 0.08f && el >= 3f) {
                for ((slot, spec) in affordable) {
                    if (spec.name in setOf("ice_spirit", "electro_spirit", "fire_spirit")) {
                        val bx = if (lastPlayLane == 0) 2.5f else 15.0f
                        candidates.add(ScoredPlay(slot, spec.name, bx, 13.8f, 5.4f, "Hog+Spirit!"))
                    }
                }
            }

            // 4B: Support Behind Our Advancing Heavy Tank (Giant / Golem / PEKKA / Lava Hound / MK!)
            val advTank = allies.firstOrNull { u ->
                val s = CardDb.get(u.unit)
                (s.isHeavyTank || s.hp >= 1800f) && u.y in 7.5f..17.5f
            }
            if (advTank != null && maxDanger < 0.12f) {
                for ((slot, spec) in affordable) {
                    if (spec.isTroop && !spec.isHeavyTank && !spec.targetsBuildings && (spec.dps >= 130f || spec.isSplash || spec.hitsAir)) {
                        var sc = 4.6f - spec.elixir * 0.25f + (if (spec.hitsAir) 1.0f else 0f) + (if (spec.isSplash) 1.0f else 0f)
                        if (advTank.y >= 11.5f) sc += 1.2f
                        val sx = advTank.x.coerceIn(2.0f, 15.5f)
                        val sy = (advTank.y - 2.8f).coerceIn(3.5f, 13.8f)
                        candidates.add(ScoredPlay(slot, spec.name, sx, sy, sc, "Supp ${GameConstants.shortCardName(spec.name)}"))
                    }
                }
            }

            // 4C: Immediate Opposite-Lane Punish (Opponent dropped heavy tank/collector in back OR is broke!)
            val recentHeavyPunish = opp.lastHeavyDropLane in 0..1 && (nowSec - opp.lastHeavyDropSec) <= 4.5
            val oppBroke = opp.estimatedOppElixir <= 4.2f && enemies.isNotEmpty()
            if ((recentHeavyPunish || oppBroke) && maxDanger < 0.12f) {
                val punishLane = if (recentHeavyPunish) (1 - opp.lastHeavyDropLane) else bestAttackLane
                val punishRes = if (punishLane == 0) leftRes else rightRes
                if (punishRes < 3.5f) {
                    for ((slot, spec) in affordable) {
                        if (spec.isWinCon && !spec.isHeavyTank && !spec.isSiege) {
                            val px = if (spec.isDeployAnywhere) (if (punishLane == 0) 3.5f else 14.5f) else (if (punishLane == 0) 2.0f else 15.5f)
                            val py = if (spec.isDeployAnywhere) 25.0f else 14.2f
                            var sc = 6.8f - punishRes * 0.6f
                            if (opp.opponentBuildingOutOfCycle()) sc += 1.3f
                            if (opp.opponentSwarmCounterOutOfCycle()) sc += 0.9f
                            candidates.add(ScoredPlay(slot, spec.name, px, py, sc, "Punish ${GameConstants.shortCardName(spec.name)}"))
                        }
                    }
                }
            }

            // 4D: Counter-Push (Put Tank / Win-Con in FRONT of surviving ally defender crossing river!)
            val survivor = allies.firstOrNull { u ->
                val s = CardDb.get(u.unit)
                !s.isBuilding && s.hp >= 480f && u.y in 10.0f..18.5f
            }
            if (survivor != null && maxDanger < 0.10f && el >= 4f) {
                val sLane = if (survivor.x < 9f) 0 else 1
                val sRes = if (sLane == 0) leftRes else rightRes
                if (sRes < 3.5f) {
                    for ((slot, spec) in affordable) {
                        if (spec.isWinCon || spec.name in setOf("ice_golem", "knight", "valkyrie")) {
                            val px = if (spec.isDeployAnywhere) (if (sLane == 0) 3.5f else 14.5f) else (if (sLane == 0) 2.2f else 15.3f)
                            val py = if (spec.isDeployAnywhere) 25.0f else 14.2f
                            val sc = 5.0f - sRes * 0.5f + (if (spec.isWinCon) 1.2f else 0.4f)
                            candidates.add(ScoredPlay(slot, spec.name, px, py, sc, "CPush ${GameConstants.shortCardName(spec.name)}"))
                        }
                    }
                }
            }

            // 4E: Planned Win-Con Pressure, Pocket Drop, Ice Golem+Hog Setup, & Slow Back Tank
            val atkRes = if (bestAttackLane == 0) leftRes else rightRes
            val canPocketLeft = !leftTowerAlive && rightTowerAlive && bestAttackLane == 1
            val canPocketRight = !rightTowerAlive && leftTowerAlive && bestAttackLane == 0

            for ((slot, spec) in affordable) {
                // Ice Golem + Hog 2.6 setup
                if (spec.name == "ice_golem" && st.hand.any { CardDb.normalize(it) == "hog_rider" } && el >= (if (isDouble) 6f else 7f) && atkRes < 3.5f) {
                    val tx = if (atkRt) 14.5f else 3.0f
                    candidates.add(ScoredPlay(slot, spec.name, tx, 14.2f, 4.4f - atkRes * 0.5f, "IG+Hog setup", fastFollowup = true))
                }

                // Fast Bridge Win-Con (Hog, Ram, Balloon, Royal Hogs, Wall Breakers, Goblin Barrel, Miner)
                if (spec.isWinCon && !spec.isHeavyTank && !spec.isSiege && atkRes < 4.0f) {
                    var sc = 3.2f + (el - 5.5f) * 0.45f - atkRes * 0.75f
                    if (opp.opponentBuildingOutOfCycle()) sc += 1.4f
                    if (opp.estimatedOppElixir <= 5.5f) sc += 0.9f
                    val (tx, ty) = when {
                        spec.isDeployAnywhere -> (if (atkRt) 14.5f else 3.5f) to 25.0f
                        canPocketLeft -> 6.5f to 17.5f
                        canPocketRight -> 11.5f to 17.5f
                        else -> (if (atkRt) 15.5f else 2.0f) to 14.2f
                    }
                    candidates.add(ScoredPlay(slot, spec.name, tx, ty, sc, "${GameConstants.shortCardName(spec.name)} ${if (atkRt) "R" else "L"}"))
                }

                // Heavy Beatdown Tank started in the BACK (Giant, Golem, PEKKA, Lava Hound, Electro Giant)
                if (spec.isHeavyTank && el >= (if (isDouble) 7.5f else 8.5f) && maxDanger < 0.06f) {
                    val tx = if (atkRt) 14.5f else 3.5f
                    val sc = 3.4f + (el - 8.0f) * 0.9f
                    candidates.add(ScoredPlay(slot, spec.name, tx, 2.5f, sc, "Back ${GameConstants.shortCardName(spec.name)}"))
                }

                // Siege Building at bridge (X-Bow / Mortar)
                if (spec.isSiege && el >= 7.0f && atkRes < 2.5f && maxDanger < 0.06f) {
                    val tx = if (atkRt) 14.0f else 3.5f
                    candidates.add(ScoredPlay(slot, spec.name, tx, 13.8f, 4.2f - atkRes * 0.7f, "Siege ${GameConstants.shortCardName(spec.name)}"))
                }
            }

            // 4F: Anti-Leak Back Cycle at >= 9.2 elixir (never leak elixir!)
            if (rawEl >= 9 && (nowSec - lastCycleTimeSec) >= 2.2) {
                for ((slot, spec) in affordable) {
                    if (spec.isSpell || spec.isBuilding) continue
                    val isCheapCycle = spec.elixir <= 2
                    var sc = (if (rawEl >= 10) 2.6f else 1.2f) + (if (isCheapCycle) 1.4f else 0.5f)
                    if (spec.name in setOf("skeletons", "ice_spirit", "electro_spirit", "ice_golem")) sc += 0.8f
                    val (tx, ty) = if (isCheapCycle) {
                        8.5f to 2.0f // Split behind King Tower (inside playable arena!)
                    } else {
                        (if (atkRt) 14.5f else 3.5f) to 2.5f
                    }
                    candidates.add(ScoredPlay(slot, spec.name, tx, ty, sc, "Cycle ${GameConstants.shortCardName(spec.name)}"))
                }
            }
        }

        // =========================================================================
        // 5. SOLVENCY GATE & DYNAMIC HOLD MARGIN (itzik123/ClashRoyaleAi)
        // =========================================================================
        val holdThreshold = when {
            underAttack -> 0.40f
            rawEl >= 10 -> 0.0f
            rawEl >= 9 -> 1.1f
            el >= 8f -> 2.3f
            el >= 7f -> 3.4f
            el >= 6f -> 4.2f
            else -> 5.0f
        }

        val best = candidates.maxByOrNull { it.score }
        if (best == null || best.score < holdThreshold) {
            val tag = if (underAttack) "Hold Def" else "Wait"
            return BrainAction("wait", reason = "$tag E$rawEl")
        }

        // Commit winning action!
        val spec = CardDb.get(best.card)
        val (px, py) = GameConstants.tileToScreenPct(best.tx, best.ty, tall)
        lastPlayedCard = best.card
        lastPlayedSlot = best.slot
        lastPlayTimeSec = nowSec
        lastPlayLane = if (best.tx < 9f) 0 else 1
        if (spec.isBuilding) lastBuildingTimeSec = nowSec
        if (best.defLane == 0 || best.defLane == 1) {
            lastDefTimeSec[best.defLane] = nowSec
            lastDefEnemyCount[best.defLane] = enemies.count {
                (if (it.x < 9f) 0 else 1) == best.defLane && it.y <= 16.5f
            }
        }
        if (best.reason.startsWith("Cycle")) lastCycleTimeSec = nowSec

        return BrainAction(
            action = "play",
            slot = best.slot,
            xPct = px,
            yPct = py,
            isSpell = spec.isSpell && !spec.isRoller && spec.name != "royal_delivery",
            isDeployAnywhere = spec.isDeployAnywhere,
            reason = best.reason.take(22),
            card = best.card,
            score = best.score,
            fastFollowup = best.fastFollowup
        )
    }

    /**
     * Superlinear Tower-Damage-Fraction Threat Model (ported from vegetableleaf/ClashAI/threat_value.py).
     * Answers: "How much of our Princess Tower will this group take if ignored?"
     * - Lone Skeleton (~0.01) -> IGNORED!
     * - Princess / Dart Goblin / Siege (range >= 7.5) -> UNBOUNDED (2.5) -> MUST ANSWER!
     * - Hog / Balloon / Giant / Prince / Swarm push -> HIGH DANGER!
     */
    private fun computeLaneDanger(laneEnemies: List<TrackedUnit>, allyTowerHp: Int): Float {
        if (laneEnemies.isEmpty()) return 0f
        val towerDps = 136f // Level-11 Princess Tower DPS
        val towerHp = allyTowerHp.coerceAtLeast(600).toFloat()
        var totalDmg = 0f
        var cumulativeClearTime = 1.0f // Tower first-hit delay

        // Sort tanks first (frontline absorbs tower shots while backline fires!)
        val ordered = laneEnemies.sortedByDescending { CardDb.get(it.unit).hp }
        for (u in ordered) {
            val s = CardDb.get(u.unit)
            if (s.range >= 7.5f || s.isSiege) return 2.5f
            val bodyHp = s.hp.coerceAtLeast(80f)
            val bodyDps = s.dps.coerceAtLeast(60f)
            val killTime = bodyHp / towerDps
            cumulativeClearTime += killTime
            // Closer units deal damage longer before dying
            val proximityFactor = when {
                u.y <= 9.5f -> 1.25f
                u.y <= 13.5f -> 1.0f
                else -> 0.72f
            }
            totalDmg += bodyDps * cumulativeClearTime * proximityFactor * 0.65f
        }
        return totalDmg / towerHp
    }

    /**
     * Exact Spell Catch Optimizer (ported from itzik123/ClashRoyaleAi/tactics.py):
     * Finds the optimal (tx, ty) for circular spells AND rectangular rolling corridors (The Log / Barb Barrel).
     */
    private fun evaluateSpellCandidate(
        slot: Int,
        spec: CardSpec,
        st: VisionState,
        enemies: List<TrackedUnit>,
        opp: OpponentTracker,
        maxDanger: Float
    ): ScoredPlay? {
        // 1) Instant Spell Finish on a low-HP standing enemy Princess Tower!
        if (spec.towerDmg > 0f) {
            for (lane in 0..1) {
                val hp = st.enemyHp[lane]
                if (hp in 1..spec.towerDmg.toInt()) {
                    val tx = if (lane == 0) 3.5f else 14.5f
                    // CRITICAL: The Log MUST be cast on our half (y = 14.5) so it rolls up into the tower!
                    val ty = if (spec.isRoller) 14.5f else 25.0f
                    return ScoredPlay(slot, spec.name, tx, ty, 20.0f, "Finish ${GameConstants.shortCardName(spec.name)}")
                }
            }
        }

        if (enemies.isEmpty()) return null

        val leadSec = when {
            spec.name == "rocket" -> 1.5f
            spec.name == "fireball" || spec.name == "arrows" -> 1.05f
            spec.isRoller -> 0.85f
            else -> 0.55f
        }

        var bestScore = -1f
        var bestTx = 9f
        var bestTy = 12f
        var bestDefLane = -1
        var bestLabel = spec.name

        // Build candidate aim centers around every enemy + midpoints + enemy towers
        val aimPoints = ArrayList<Pair<Float, Float>>(enemies.size + 4)
        for (e in enemies) {
            if (!spec.hitsAir && CardDb.get(e.unit).isAir) continue
            val ex = e.predX(leadSec)
            val ey = e.predY(leadSec)
            if (spec.isRoller) {
                // Drop Log/BarbBarrel on our side (y <= 14.5) just below the enemy so it rolls through!
                if (ey <= 24.5f) {
                    aimPoints.add(ex to (ey - 2.2f).coerceIn(4.2f, 14.5f))
                }
            } else if (spec.name == "royal_delivery") {
                if (ey <= 15.0f) aimPoints.add(ex to ey.coerceIn(4.5f, 14.5f))
            } else {
                aimPoints.add(ex to ey.coerceIn(4.5f, 26.5f))
            }
        }

        // Also test tower + nearby firebally midpoint clips
        if (!spec.isRoller && spec.name != "royal_delivery" && spec.towerDmg >= 120f) {
            for (lane in 0..1) {
                if (st.enemyHp[lane] <= 0) continue
                val ttx = if (lane == 0) 3.5f else 14.5f
                val tty = 25.0f
                val nearTower = enemies.firstOrNull { e ->
                    hypot((e.predX(leadSec) - ttx).toDouble(), (e.predY(leadSec) - tty).toDouble()) <= spec.spellRadius * 1.6
                }
                if (nearTower != null) {
                    aimPoints.add(((nearTower.predX(leadSec) + ttx) * 0.5f) to ((nearTower.predY(leadSec) + tty) * 0.5f))
                }
            }
        }

        for ((ax, ay) in aimPoints) {
            var elixirValueKilled = 0f
            var hitCount = 0
            var urgentHit = false
            var resetBonus = 0f
            var bldgBonus = 0f

            for (e in enemies) {
                val es = CardDb.get(e.unit)
                if (!spec.hitsAir && es.isAir) continue
                val ex = e.predX(leadSec)
                val ey = e.predY(leadSec)

                val inside = if (spec.isRoller) {
                    val halfW = spec.spellRadius * 0.5f
                    val rollLen = if (spec.name == "the_log") 10.1f else 4.8f
                    abs(ex - ax) <= halfW && ey >= ay - 0.5f && ey <= ay + rollLen
                } else {
                    val dx = ex - ax
                    val dy = ey - ay
                    dx * dx + dy * dy <= spec.spellRadius * spec.spellRadius
                }

                if (inside) {
                    hitCount++
                    val bodyHp = es.hp.coerceAtLeast(80f)
                    val dmgToBody = if (spec.name == "earthquake" && es.isBuilding) spec.damage * 3.5f else spec.damage
                    val killFrac = min(1.0f, dmgToBody / bodyHp)
                    val elixirPerBody = es.elixir.toFloat() / max(1, es.count).toFloat()
                    // Bonus if spell ONE-SHOTS the unit cleanly!
                    val cleanKillMult = if (dmgToBody >= bodyHp * 0.92f) 1.30f else 0.80f
                    elixirValueKilled += elixirPerBody * killFrac * cleanKillMult

                    if (ey <= 10.5f && (es.targetsBuildings || es.hp <= 280f)) urgentHit = true
                    if (es.isCharger && (spec.isReset || spec.isRoller)) resetBonus += 1.8f
                    if (es.isBuilding && spec.name == "earthquake") bldgBonus += 2.6f
                    if (e.unit == "balloon" && spec.name == "fireball" && ey <= 11.5f) urgentHit = true
                }
            }

            if (hitCount == 0) continue

            // Check enemy Princess Tower clip bonus
            var towerClipBonus = 0f
            if (spec.towerDmg > 0f) {
                for (lane in 0..1) {
                    if (st.enemyHp[lane] <= 0) continue
                    val ttx = if (lane == 0) 3.5f else 14.5f
                    val tty = 25.0f
                    val clips = if (spec.isRoller) {
                        abs(ttx - ax) <= 2.2f && ay >= 14.0f
                    } else {
                        hypot((ttx - ax).toDouble(), (tty - ay).toDouble()) <= spec.spellRadius + 1.2
                    }
                    if (clips) {
                        towerClipBonus += spec.towerDmg / 110f // ~1.55 for Fireball, ~1.35 for EQ
                    }
                }
            }

            val totalValue = elixirValueKilled + towerClipBonus + resetBonus + bldgBonus
            // Require positive elixir trade (or emergency tower save!)
            val minNeeded = if (urgentHit) spec.elixir * 0.65f else spec.elixir * 0.98f
            if (totalValue < minNeeded) continue

            var sc = 3.5f + (totalValue - spec.elixir) * 1.9f + (if (urgentHit) 3.8f else 0f)
            if (hitCount >= 3 && spec.isSmallSpell) sc += 2.2f // Huge swarm wipe!
            if (maxDanger >= 0.35f && ay > 17.5f && !urgentHit) sc -= 4.5f // Don't waste defensive elixir on enemy half while dying!

            if (sc > bestScore) {
                bestScore = sc
                bestTx = ax
                bestTy = ay
                bestDefLane = if (ay <= 16.5f) (if (ax < 9f) 0 else 1) else -1
                bestLabel = "${GameConstants.shortCardName(spec.name)} x$hitCount"
            }
        }

        if (bestScore < 0f) return null
        return ScoredPlay(slot, spec.name, bestTx, bestTy, bestScore, bestLabel, bestDefLane)
    }

    /**
     * Checks if placing a building or ranged support at (tx, ty) allows ONE opponent Fireball/Poison
     * to hit BOTH this unit AND one of our standing Princess Towers (ClashAI doctrine.py _spell_pair_risk).
     */
    private fun isSpellPairRisk(tx: Float, ty: Float, allyHp: IntArray): Boolean {
        val reach = 5.0 // 2 * Fireball radius (2.5)
        if (allyHp[0] > 0 && hypot((tx - 3.5).toDouble(), (ty - 6.5).toDouble()) <= reach) return true
        if (allyHp[1] > 0 && hypot((tx - 14.5).toDouble(), (ty - 6.5).toDouble()) <= reach) return true
        return false
    }

    /**
     * Measures how heavily defended an enemy lane currently is (prevents blindly walking Hog/Giant
     * straight into an active PEKKA, Mega Knight, Mini PEKKA, Cannon, or Inferno Tower!).
     */
    private fun laneDefenseResistance(enemies: List<TrackedUnit>, lane: Int): Float {
        var res = 0f
        for (e in enemies) {
            val eLane = if (e.x < 9f) 0 else 1
            if (eLane != lane) continue
            if (e.y < 10.0f || e.y > 27.5f) continue
            val s = CardDb.get(e.unit)
            res += when {
                s.name in setOf("pekka", "mega_knight", "inferno_tower", "inferno_dragon", "mini_pekka", "sparky") -> 3.6f
                s.isBuilding -> 3.0f
                s.hp >= 1400f || s.dps >= 220f -> 1.8f
                else -> 0.7f
            }
        }
        return res
    }
}
