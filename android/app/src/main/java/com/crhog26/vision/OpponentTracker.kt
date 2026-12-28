package com.crhog26.vision

import kotlin.math.abs

/**
 * Tracks BOTH our own 8-card deck (from hand observations) and the opponent's 8-card deck,
 * cycle queue, heavy spells, and estimated elixir (adapted from ClashAI opponent_cycle.py
 * and Pbatch/CRBAB opponent_deck.py).
 */
class OpponentTracker {

    companion object {
        val HOG26_CARDS: Set<String> = setOf(
            "hog_rider", "musketeer", "cannon", "ice_golem",
            "ice_spirit", "skeletons", "fireball", "the_log"
        )
        val HOG26_UNITS: Set<String> = setOf(
            "hog_rider", "musketeer", "cannon", "ice_golem",
            "ice_spirit", "skeleton"
        )
    }

    private val allyDeckCards = LinkedHashSet<String>()
    private val allyAllowedUnits = HashSet<String>()
    private val allyCardObsCounts = HashMap<String, Int>()

    private val oppDeckCards = LinkedHashSet<String>()
    private val oppPlayHistory = ArrayList<String>()
    private val oppSeenUnits = HashSet<String>()
    private val countedTrackIds = HashSet<Int>()

    private var battleStartSec = 0.0
    private var lastUpdateSec = 0.0
    var estimatedOppElixir: Float = 5.0f
        private set

    var lastHeavyDropSec: Double = 0.0
        private set
    var lastHeavyDropLane: Int = -1
        private set
    var lastHeavyDropUnit: String = ""
        private set

    fun reset() {
        allyDeckCards.clear()
        allyAllowedUnits.clear()
        allyCardObsCounts.clear()
        oppDeckCards.clear()
        oppPlayHistory.clear()
        oppSeenUnits.clear()
        countedTrackIds.clear()
        battleStartSec = 0.0
        lastUpdateSec = 0.0
        estimatedOppElixir = 5.0f
        lastHeavyDropSec = 0.0
        lastHeavyDropLane = -1
        lastHeavyDropUnit = ""
    }

    /** Records cards seen in our 4 hand slots (requires 3 frames to reject deal-animation blur!). */
    fun observeAllyHand(hand: List<String>) {
        for (c in hand) {
            if (c == "blank") continue
            val norm = CardDb.normalize(c)
            val hits = (allyCardObsCounts[norm] ?: 0) + 1
            allyCardObsCounts[norm] = hits
            if (hits >= 3 && allyDeckCards.size < 8 && allyDeckCards.add(norm)) {
                allyAllowedUnits.addAll(CardDb.unitsForCard(c))
            }
        }
    }

    fun isKnownAllyUnit(detectorUnit: String): Boolean {
        if (allyDeckCards.size < 4) return true
        return detectorUnit in allyAllowedUnits || CardDb.normalize(detectorUnit) in allyDeckCards
    }

    fun isKnownAllyDeckFull(): Boolean = allyDeckCards.size >= 8

    fun isLikelyHog26Deck(): Boolean {
        if (allyDeckCards.size < 4) return false
        val hogHits = allyDeckCards.count { it in HOG26_CARDS }
        val nonHog = allyDeckCards.size - hogHits
        return (hogHits >= 4 && nonHog == 0) || (hogHits >= 6 && nonHog <= 1)
    }

    fun isKnownOpponentUnit(detectorUnit: String): Boolean {
        if (oppDeckCards.isEmpty()) return true
        return detectorUnit in oppSeenUnits || CardDb.normalize(detectorUnit) in oppDeckCards
    }

    fun isOpponentDeckFull(): Boolean = oppDeckCards.size >= 8

    /** Updates opponent cycle, deck, and elixir estimate from tracked enemy units. */
    fun update(enemies: List<TrackedUnit>, nowSec: Double) {
        if (battleStartSec == 0.0) {
            battleStartSec = nowSec
            lastUpdateSec = nowSec
            estimatedOppElixir = 5.5f
        }
        val dt = (nowSec - lastUpdateSec).coerceIn(0.0, 2.0).toFloat()
        lastUpdateSec = nowSec

        val elapsed = nowSec - battleStartSec
        val regenPerSec = when {
            elapsed >= 180.0 -> 1.0f / 0.93f // 3x elixir
            elapsed >= 120.0 -> 1.0f / 1.40f // 2x elixir
            else -> 1.0f / 2.80f             // 1x elixir
        }
        estimatedOppElixir = (estimatedOppElixir + dt * regenPerSec).coerceAtMost(10.0f)

        // Group simultaneous multi-body spawns (e.g. 3 skeletons / 3 minions) within 2.5 tiles so we don't over-deduct elixir
        val freshThisTick = ArrayList<TrackedUnit>()
        for (e in enemies) {
            if (e.id !in countedTrackIds && (e.seenFrames >= 2 || e.conf >= 0.56f)) {
                countedTrackIds.add(e.id)
                freshThisTick.add(e)
            }
        }

        val deductedGroups = ArrayList<Pair<String, Pair<Float, Float>>>()
        for (e in freshThisTick) {
            val norm = CardDb.normalize(e.unit)
            val alreadyGrouped = deductedGroups.any { (u, pos) ->
                u == norm && abs(pos.first - e.x) <= 3.0f && abs(pos.second - e.y) <= 3.0f
            }
            if (alreadyGrouped) continue
            deductedGroups.add(norm to (e.x to e.y))

            val spec = CardDb.get(norm)
            if (oppDeckCards.size < 8 && oppDeckCards.add(norm)) {
                oppSeenUnits.addAll(CardDb.unitsForCard(norm))
                oppSeenUnits.add(e.unit)
            }
            oppPlayHistory.add(norm)
            if (oppPlayHistory.size > 40) oppPlayHistory.removeAt(0)

            // Deduct opponent's approximate card elixir spend
            estimatedOppElixir = (estimatedOppElixir - spec.elixir.toFloat()).coerceAtLeast(0.0f)

            // Flag heavy back-lane drop (5+ elixir tank/spawner/collector placed behind y >= 19) for immediate opposite-lane punish!
            if ((spec.elixir >= 6 || spec.isHeavyTank || norm == "elixir_collector" || norm == "sparky" || norm == "lava_hound") &&
                e.y >= 19.0f
            ) {
                lastHeavyDropSec = nowSec
                lastHeavyDropLane = if (e.x < 9f) 0 else 1
                lastHeavyDropUnit = norm
            }
        }
    }

    /**
     * Cards most recently played by the opponent (up to 4) — deterministically NOT back in their hand yet.
     */
    fun definitelyNotInHand(): Set<String> {
        val recent = LinkedHashSet<String>()
        for (i in oppPlayHistory.indices.reversed()) {
            recent.add(oppPlayHistory[i])
            if (recent.size >= 4) break
        }
        return recent
    }

    /** True if the opponent is known to hold a heavy spell (or deck not yet revealed, so assume Fireball risk). */
    fun opponentMayHoldHeavySpell(): Boolean {
        val heavySpells = setOf("fireball", "poison", "rocket", "lightning")
        if (oppDeckCards.size < 6) return true // conservative before deck is revealed
        return oppDeckCards.any { it in heavySpells }
    }

    fun opponentBuildingOutOfCycle(): Boolean {
        val recent = definitelyNotInHand()
        return recent.any { CardDb.get(it).isBuilding }
    }

    fun opponentSwarmCounterOutOfCycle(): Boolean {
        val recent = definitelyNotInHand()
        return recent.any { it in setOf("skeleton_army", "goblin_gang", "barbarians", "minion_horde", "mini_pekka", "pekka") }
    }

    fun seenAllyCards(): List<String> = allyDeckCards.toList()

    fun seenOpponentCards(): Set<String> = oppDeckCards

    fun opponentTotalPlays(): Int = oppPlayHistory.size

    fun lastOpponentCard(): String? = oppPlayHistory.lastOrNull()

    fun possibleOpponentHand(): Set<String> {
        val notInHand = definitelyNotInHand()
        return oppDeckCards.filterTo(HashSet()) { it !in notInHand }
    }
}
