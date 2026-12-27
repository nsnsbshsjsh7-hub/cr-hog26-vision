package com.crhog26.vision

import kotlin.math.roundToInt

data class DetectedUnit(
    val unit: String,
    val x: Float,
    val y: Float,
    val conf: Float
)

data class TrackedUnit(
    val id: Int,
    val unit: String,
    val x: Float,
    val y: Float,
    val vx: Float,
    val vy: Float,
    val conf: Float,
    val seenFrames: Int
) {
    /** Predicts tile X after [dtSec] (e.g., 1.0s deploy delay or 1.3s Fireball travel). */
    fun predX(dtSec: Float = 1.0f): Float = (x + vx * dtSec).coerceIn(0.5f, 17.5f)

    /** Predicts tile Y after [dtSec] (clamped to arena bounds). */
    fun predY(dtSec: Float = 1.0f): Float = (y + vy * dtSec).coerceIn(2.0f, 30.0f)
}

data class VisionState(
    val inBattle: Boolean,
    val elixir: Int,
    val hand: List<String>,
    val ready: List<Boolean>,
    val allies: List<DetectedUnit>,
    val enemies: List<DetectedUnit>,
    val enemyHp: IntArray,
    val tall: Boolean,
    val inferenceMs: Long
)

data class BrainAction(
    val action: String, // "play", "wait", "lobby"
    val slot: Int = -1,
    val xPct: Float = 50f,
    val yPct: Float = 50f,
    val isSpell: Boolean = false,
    val reason: String = "",
    val card: String = ""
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

    val BUILDING_TARGETERS: Set<String> = setOf(
        "hog_rider", "giant", "royal_giant", "golem", "golemite", "balloon", "lava_hound",
        "electro_giant", "battle_ram", "ram_rider", "royal_hog", "wall_breaker", "goblin_giant",
        "elixir_golem_large", "elixir_golem_medium", "elixir_golem_small", "rune_giant",
        "skeleton_barrel", "hog"
    )

    val HEAVY_MELEE: Set<String> = setOf(
        "pekka", "mega_knight", "minipekka", "valkyrie", "prince", "dark_prince", "bandit",
        "lumberjack", "elite_barbarian", "knight", "giant_skeleton", "golden_knight", "monk",
        "boss_bandit", "brawler", "royal_ghost", "skeleton_king", "mighty_miner",
        "berserker", "battle_healer"
    )

    val SWARM_UNITS: Set<String> = setOf(
        "skeleton", "goblin", "spear_goblin", "bat", "minion", "princess", "dart_goblin",
        "wall_breaker", "guard", "rascal_girl", "fire_spirit", "ice_spirit",
        "electro_spirit", "heal_spirit", "firecracker"
    )

    val FIREBALL_VALUE: Set<String> = setOf(
        "musketeer", "wizard", "witch", "magic_archer", "flying_machine", "barbarian",
        "royal_hog", "mother_witch", "electro_wizard", "ice_wizard", "hunter", "zappy",
        "elixir_collector", "furnace", "goblin_hut", "barbarian_hut", "night_witch",
        "archer_queen", "little_prince", "executioner", "sparky"
    )

    val HEAVY_BACK_TANKS: Set<String> = setOf(
        "golem", "pekka", "lava_hound", "mega_knight", "electro_giant", "giant",
        "giant_skeleton", "sparky", "elixir_collector", "goblin_giant"
    )

    val BUILDINGS: Set<String> = setOf(
        "cannon", "tesla", "bomb_tower", "inferno_tower", "tombstone",
        "goblin_cage", "mortar", "x_bow"
    )

    val SMALL_SPELLS: Set<String> = setOf(
        "the_log", "arrows", "zap", "giant_snowball", "barbarian_barrel", "tornado", "earthquake"
    )

    val HEAVY_SPELLS: Set<String> = setOf(
        "fireball", "poison", "lightning", "rocket"
    )

    val TOWER_BOXES: List<RectFBox> = listOf(
        RectFBox(2f, 4f, 24f, 26f),
        RectFBox(13f, 15f, 24f, 26f),
        RectFBox(2f, 4f, 5f, 7f),
        RectFBox(13f, 15f, 5f, 7f),
        RectFBox(7f, 10f, 27f, 30f),
        RectFBox(7f, 10f, 1f, 4f)
    )

    val CARD_COST: Map<String, Int> = mapOf(
        "skeletons" to 1, "ice_spirit" to 1, "fire_spirit" to 1, "electro_spirit" to 1, "heal_spirit" to 1,
        "ice_golem" to 2, "the_log" to 2, "zap" to 2, "giant_snowball" to 2, "barbarian_barrel" to 2,
        "bats" to 2, "goblins" to 2, "spear_goblins" to 2, "wall_breakers" to 2, "bomber" to 2,
        "cannon" to 3, "knight" to 3, "archers" to 3, "minions" to 3, "arrows" to 3, "tornado" to 3,
        "skeleton_army" to 3, "goblin_gang" to 3, "goblin_barrel" to 3, "princess" to 3, "dart_goblin" to 3,
        "guards" to 3, "tombstone" to 3, "firecracker" to 3, "bandit" to 3, "royal_ghost" to 3, "miner" to 3,
        "mega_minion" to 3, "ice_wizard" to 3, "earthquake" to 3, "fisherman" to 3, "elixir_golem" to 3,
        "hog_rider" to 4, "musketeer" to 4, "fireball" to 4, "valkyrie" to 4, "minipekka" to 4, "tesla" to 4,
        "baby_dragon" to 4, "bomb_tower" to 4, "mortar" to 4, "battle_ram" to 4, "dark_prince" to 4,
        "lumberjack" to 4, "magic_archer" to 4, "flying_machine" to 4, "hunter" to 4, "electro_wizard" to 4,
        "inferno_dragon" to 4, "night_witch" to 4, "poison" to 4, "freeze" to 4, "zappies" to 4,
        "skeleton_dragons" to 4, "mother_witch" to 4, "furnace" to 4, "goblin_cage" to 4, "goblin_drill" to 4,
        "mighty_miner" to 4, "golden_knight" to 4, "skeleton_king" to 4, "phoenix" to 4,
        "giant" to 5, "balloon" to 5, "witch" to 5, "wizard" to 5, "prince" to 5, "barbarians" to 5,
        "minion_horde" to 5, "inferno_tower" to 5, "bowler" to 5, "executioner" to 5, "royal_hogs" to 5,
        "ram_rider" to 5, "graveyard" to 5, "cannon_cart" to 5, "rascals" to 5, "goblin_hut" to 5,
        "archer_queen" to 5, "monk" to 5, "electro_dragon" to 5,
        "royal_giant" to 6, "elite_barbarians" to 6, "sparky" to 6, "giant_skeleton" to 6, "x_bow" to 6,
        "lightning" to 6, "rocket" to 6, "goblin_giant" to 6, "elixir_collector" to 6,
        "pekka" to 7, "mega_knight" to 7, "lava_hound" to 7, "royal_recruits" to 7, "electro_giant" to 7,
        "golem" to 8, "three_musketeers" to 9
    )

    fun tileToScreenPct(tx: Float, ty: Float, tall: Boolean): Pair<Float, Float> {
        val px = (10.0f + (tx + 0.5f) / 18.0f * 80.0f).coerceIn(10f, 90f)
        val rawY = if (tall) (76.2f - (ty + 0.5f) * 2.11f) else (77.5f - (ty + 0.5f) * 2.05f)
        val py = rawY.coerceIn(18f, 76f)
        return px.roundToInt().toFloat() to py.roundToInt().toFloat()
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

    fun shortCardName(name: String): String = when (name) {
        "hog_rider" -> "hog"
        "ice_golem" -> "ig"
        "ice_spirit" -> "isp"
        "skeletons" -> "skl"
        "musketeer" -> "msk"
        "fireball" -> "fb"
        "the_log" -> "log"
        "cannon" -> "can"
        "minipekka" -> "mpk"
        "valkyrie" -> "vlk"
        "balloon" -> "bal"
        "mega_knight" -> "mk"
        "royal_giant" -> "rg"
        "goblin_barrel" -> "gbr"
        else -> name.take(4)
    }
}
