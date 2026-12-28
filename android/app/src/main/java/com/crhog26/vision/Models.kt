package com.crhog26.vision

import kotlin.math.roundToInt

data class DetectedUnit(
    val unit: String,
    val x: Float,
    val y: Float,
    val conf: Float,
    val hpFrac: Float = 1.0f
)

data class TrackedUnit(
    val id: Int,
    val unit: String,
    val x: Float,
    val y: Float,
    val vx: Float,
    val vy: Float,
    val conf: Float,
    val seenFrames: Int,
    val bornSec: Double,
    val isNewSpawn: Boolean,
    val hpFrac: Float = 1.0f
) {
    /** Predicts tile X after [dtSec] (clamped to arena bounds). */
    fun predX(dtSec: Float = 0.85f): Float = (x + vx * dtSec).coerceIn(0.5f, 17.5f)

    /** Predicts tile Y after [dtSec] (clamped to arena bounds). */
    fun predY(dtSec: Float = 0.85f): Float = (y + vy * dtSec).coerceIn(1.5f, 30.5f)
}

data class VisionState(
    val inBattle: Boolean,
    val elixir: Int,
    val effectiveElixir: Float,
    val hand: List<String>,
    val nextCard: String = "blank",
    val ready: List<Boolean>,
    val allies: List<DetectedUnit>,
    val enemies: List<DetectedUnit>,
    val enemyHp: IntArray, // [left, right], 0 = destroyed
    val allyHp: IntArray,  // [left, right], 0 = destroyed
    val tall: Boolean,
    val inferenceMs: Long,
    val xnnpackActive: Boolean
)

data class BrainAction(
    val action: String, // "play", "wait", "lobby"
    val slot: Int = -1,
    val xPct: Float = 50f,
    val yPct: Float = 50f,
    val isSpell: Boolean = false,
    val isDeployAnywhere: Boolean = false,
    val reason: String = "",
    val card: String = "",
    val score: Float = 0f,
    val fastFollowup: Boolean = false
)

data class LobbyTarget(
    val xPct: Float,
    val yPct: Float,
    val label: String
)

data class RectFBox(val x1: Float, val x2: Float, val y1: Float, val y2: Float)

object GameConstants {
    /** Exact 110 unit classes matching PBatch23888/clashroyale units_tiles.onnx (220 channels: 2*i ally, 2*i+1 enemy). */
    val DETECTOR_UNITS: Array<String> = arrayOf(
        "archer", "archer_queen", "balloon", "bandit", "barbarian", "barbarian_hut", "bat", "battle_healer",
        "battle_ram", "bomb_tower", "bomber", "bowler", "brawler", "cannon", "cannon_cart", "dark_prince",
        "dart_goblin", "electro_dragon", "electro_giant", "electro_spirit", "electro_wizard", "elite_barbarian",
        "elixir_collector", "elixir_golem_large", "elixir_golem_medium", "elixir_golem_small", "executioner",
        "fire_spirit", "firecracker", "fisherman", "flying_machine", "furnace", "giant", "giant_skeleton",
        "giant_snowball", "goblin", "goblin_cage", "goblin_drill", "goblin_hut", "golden_knight", "golem",
        "golemite", "guard", "heal_spirit", "hog", "hog_rider", "baby_dragon", "hunter", "ice_golem",
        "ice_spirit", "ice_wizard", "inferno_dragon", "inferno_tower", "knight", "lava_hound", "lava_pup",
        "little_prince", "lumberjack", "magic_archer", "mega_knight", "mega_minion", "mighty_miner", "miner",
        "minion", "minipekka", "monk", "mortar", "mother_witch", "musketeer", "night_witch", "pekka",
        "phoenix_egg", "phoenix_large", "phoenix_small", "prince", "princess", "ram_rider", "rascal_boy",
        "rascal_girl", "royal_ghost", "royal_giant", "royal_guardian", "royal_hog", "royal_recruit",
        "skeleton", "skeleton_dragon", "skeleton_king", "sparky", "spear_goblin", "tesla", "tombstone",
        "valkyrie", "wall_breaker", "witch", "wizard", "x_bow", "zappy", "berserker", "boss_bandit",
        "goblin_demolisher", "goblin_giant", "goblin_machine", "goblinstein", "goblinstein_doctor",
        "rune_giant", "skeleton_barrel", "spirit_empress", "spirit_empress_mounted", "suspicious_bush", "bomb"
    )

    val AIR_UNITS: Set<String> = setOf(
        "balloon", "baby_dragon", "lava_hound", "lava_pup", "minion", "mega_minion", "bat",
        "flying_machine", "inferno_dragon", "electro_dragon", "skeleton_dragon",
        "phoenix_large", "phoenix_small", "spirit_empress_mounted"
    )

    val NON_COLLIDING_UNITS: Set<String> = setOf("bomb", "phoenix_egg", "giant_snowball")

    // Exact standing tower boxes in (tx, ty) coordinates matching Pbatch/ClashRoyaleBuildABot
    val ENEMY_LEFT_TOWER = RectFBox(2f, 4.9f, 24f, 26.9f)
    val ENEMY_RIGHT_TOWER = RectFBox(13f, 15.9f, 24f, 26.9f)
    val ALLY_LEFT_TOWER = RectFBox(2f, 4.9f, 5f, 7.9f)
    val ALLY_RIGHT_TOWER = RectFBox(13f, 15.9f, 5f, 7.9f)
    val ENEMY_KING_TOWER = RectFBox(7f, 10.9f, 27f, 30.9f)
    val ALLY_KING_TOWER = RectFBox(7f, 10.9f, 1f, 4.9f)

    /**
     * Pixel-accurate tile (tx in 0..17, ty in 0..31) -> screen percentage (0..100).
     * Sub-pixel verified directly on user's 9:20 (900x2000 Xiaomi) screenshot:
     * exact wooden board spans x = 2.0%..97.6% (span 95.6%), y = 11.8%..71.8% (span 60.0%),
     * placing (9,0) on the playable tile behind King Tower and (16,14) cleanly below the right bridge!
     */
    fun tileToScreenPct(tx: Float, ty: Float, tall: Boolean): Pair<Float, Float> {
        return if (tall) {
            val px = (2.0f + (tx + 0.5f) / 18.0f * 95.6f).coerceIn(3.5f, 96.5f)
            val py = (71.8f - (ty + 0.5f) / 32.0f * 60.0f).coerceIn(12.2f, 71.2f)
            (px * 10f).roundToInt() / 10f to (py * 10f).roundToInt() / 10f
        } else {
            val px = (9.1f + (tx + 0.5f) / 18.0f * 81.4f).coerceIn(10f, 90f)
            val py = (77.75f - (ty + 0.5f) / 32.0f * 65.57f).coerceIn(14f, 76f)
            (px * 10f).roundToInt() / 10f to (py * 10f).roundToInt() / 10f
        }
    }

    fun screenPctToTile(px: Float, py: Float, tall: Boolean): Pair<Float, Float> {
        return if (tall) {
            val tx = ((px - 2.0f) / 95.6f * 18.0f - 0.5f).coerceIn(0f, 17.9f)
            val ty = ((71.8f - py) / 60.0f * 32.0f - 0.5f).coerceIn(0f, 31.5f)
            tx to ty
        } else {
            val tx = ((px - 9.1f) / 81.4f * 18.0f - 0.5f).coerceIn(0f, 17.9f)
            val ty = ((77.75f - py) / 65.57f * 32.0f - 0.5f).coerceIn(0f, 31.5f)
            tx to ty
        }
    }

    fun cardSlotCenterPct(slot: Int, tall: Boolean): Pair<Float, Float> {
        val idx = slot.coerceIn(0, 3)
        return if (tall) {
            val cx = floatArrayOf(31.2f, 50.0f, 68.8f, 87.5f)[idx]
            cx to 90.5f
        } else {
            val cx = (87f + idx * 66f + 30.5f) / 368f * 100f
            val cy = (546f + 38f) / 652f * 100f
            cx to cy
        }
    }

    fun shortCardName(name: String): String = when (CardDb.normalize(name)) {
        "hog_rider" -> "hog"
        "ice_golem" -> "ig"
        "ice_spirit" -> "isp"
        "electro_spirit" -> "esp"
        "fire_spirit" -> "fsp"
        "skeletons" -> "skl"
        "skeleton_army" -> "ska"
        "musketeer" -> "msk"
        "fireball" -> "fb"
        "the_log" -> "log"
        "cannon" -> "can"
        "tesla" -> "tes"
        "mini_pekka" -> "mpk"
        "pekka" -> "pek"
        "valkyrie" -> "vlk"
        "balloon" -> "bal"
        "mega_knight" -> "mk"
        "royal_giant" -> "rg"
        "goblin_barrel" -> "gbr"
        "goblin_gang" -> "gbg"
        "baby_dragon" -> "bdr"
        "inferno_tower" -> "inf"
        "inferno_dragon" -> "idr"
        "electro_wizard" -> "ewz"
        "giant" -> "gia"
        "golem" -> "glm"
        "knight" -> "knt"
        "wizard" -> "wiz"
        "witch" -> "wtc"
        "arrows" -> "arr"
        "zap" -> "zap"
        "poison" -> "psn"
        "earthquake" -> "eq"
        "princess" -> "prn"
        "dart_goblin" -> "drt"
        else -> name.take(4)
    }
}
