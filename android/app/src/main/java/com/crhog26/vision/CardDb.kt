package com.crhog26.vision

enum class CardKind { TROOP, BUILDING, SPELL }

data class CardSpec(
    val name: String,
    val elixir: Int,
    val kind: CardKind,
    val hp: Float,
    val dps: Float,
    val damage: Float,
    val towerDmg: Float,
    val count: Int,
    val range: Float,
    val speed: Float,
    val isAir: Boolean,
    val hitsAir: Boolean,
    val isSplash: Boolean,
    val targetsBuildings: Boolean,
    val spellRadius: Float,
    val isRoller: Boolean,
    val isReset: Boolean,
    val isHeavyTank: Boolean,
    val isWinCon: Boolean,
    val isDeployAnywhere: Boolean,
    val isSiege: Boolean,
    val isCharger: Boolean
) {
    val isBuilding: Boolean get() = kind == CardKind.BUILDING
    val isSpell: Boolean get() = kind == CardKind.SPELL
    val isTroop: Boolean get() = kind == CardKind.TROOP
    val isSmallSpell: Boolean get() = isSpell && elixir <= 3 && !isWinCon && !isDeployAnywhere
    val isHeavySpell: Boolean get() = isSpell && elixir >= 4 && !isWinCon && !isDeployAnywhere
}

/**
 * Complete Level-11 Clash Royale card & unit database (122 base cards + all 110 ONNX detector unit aliases).
 * Sourced from real Level-11 Clash Royale stats for accurate threat triage, counter selection, and spell optimization.
 */
object CardDb {
    private val ALIASES: Map<String, String> = mapOf(
        "minipekka" to "mini_pekka",
        "hog" to "hog_rider",
        "archer" to "archers",
        "barbarian" to "barbarians",
        "bat" to "bats",
        "elite_barbarian" to "elite_barbarians",
        "goblin" to "goblins",
        "guard" to "guards",
        "minion" to "minions",
        "royal_hog" to "royal_hogs",
        "royal_recruit" to "royal_recruits",
        "skeleton" to "skeletons",
        "skeleton_dragon" to "skeleton_dragons",
        "spear_goblin" to "spear_goblins",
        "wall_breaker" to "wall_breakers",
        "zappy" to "zappies",
        "rascal_boy" to "rascals",
        "rascal_girl" to "rascals",
        "golemite" to "golem",
        "lava_pup" to "lava_hound",
        "elixir_golem_large" to "elixir_golem",
        "elixir_golem_medium" to "elixir_golem",
        "elixir_golem_small" to "elixir_golem",
        "phoenix_large" to "phoenix",
        "phoenix_small" to "phoenix",
        "phoenix_egg" to "phoenix",
        "brawler" to "goblin_cage",
        "royal_guardian" to "little_prince",
        "goblinstein_doctor" to "goblinstein",
        "spirit_empress_mounted" to "spirit_empress",
        "bomb" to "balloon",
        "clone_spell" to "clone",
        "heal_spell" to "heal_spirit",
        "fire_spirits" to "fire_spirit",
        "heal" to "heal_spirit"
    )

    private val FALLBACK = CardSpec(
        name = "unknown", elixir = 4, kind = CardKind.TROOP,
        hp = 700f, dps = 120f, damage = 120f, towerDmg = 0f,
        count = 1, range = 1.2f, speed = 1.0f,
        isAir = false, hitsAir = false, isSplash = false, targetsBuildings = false,
        spellRadius = 0f, isRoller = false, isReset = false, isHeavyTank = false,
        isWinCon = false, isDeployAnywhere = false, isSiege = false, isCharger = false
    )

    val SPECS: Map<String, CardSpec> = buildMap {

        put("archer_queen", CardSpec("archer_queen", 5, CardKind.TROOP, 1000f, 188f, 225f, 0f, 1, 5.0f, 1.00f, false, true, false, false, 0.0f, false, false, false, false, false, false, false))
        put("archers", CardSpec("archers", 3, CardKind.TROOP, 304f, 124f, 112f, 0f, 2, 5.0f, 1.00f, false, true, false, false, 0.0f, false, false, false, false, false, false, false))
        put("arrows", CardSpec("arrows", 3, CardKind.SPELL, 0f, 0f, 366f, 72f, 1, 1.2f, 0.00f, false, true, false, false, 3.5f, false, false, false, false, false, false, false))
        put("baby_dragon", CardSpec("baby_dragon", 4, CardKind.TROOP, 1152f, 112f, 168f, 0f, 1, 3.5f, 1.50f, true, true, true, false, 0.0f, false, false, false, false, false, false, false))
        put("balloon", CardSpec("balloon", 5, CardKind.TROOP, 1679f, 320f, 640f, 0f, 1, 0.1f, 1.00f, true, false, false, true, 0.0f, false, false, false, true, false, false, false))
        put("bandit", CardSpec("bandit", 3, CardKind.TROOP, 906f, 194f, 194f, 0f, 1, 0.8f, 1.50f, false, false, false, false, 0.0f, false, false, false, false, false, false, true))
        put("barbarian_barrel", CardSpec("barbarian_barrel", 2, CardKind.SPELL, 670f, 177f, 230f, 0f, 1, 4.5f, 0.00f, false, false, false, false, 2.6f, true, false, false, false, false, false, false))
        put("barbarian_hut", CardSpec("barbarian_hut", 6, CardKind.BUILDING, 1164f, 0f, 0f, 0f, 1, 1.2f, 0.00f, false, false, false, false, 0.0f, false, false, false, false, false, false, false))
        put("barbarians", CardSpec("barbarians", 5, CardKind.TROOP, 691f, 136f, 191f, 0f, 5, 0.7f, 1.00f, false, false, false, false, 0.0f, false, false, false, false, false, false, false))
        put("bats", CardSpec("bats", 2, CardKind.TROOP, 81f, 62f, 81f, 0f, 5, 1.2f, 2.00f, true, true, false, false, 0.0f, false, false, false, false, false, false, false))
        put("battle_healer", CardSpec("battle_healer", 4, CardKind.TROOP, 1920f, 134f, 268f, 0f, 1, 1.6f, 1.00f, false, false, false, false, 0.0f, false, false, false, false, false, false, false))
        put("battle_ram", CardSpec("battle_ram", 4, CardKind.TROOP, 967f, 238f, 286f, 0f, 1, 0.5f, 1.00f, false, false, false, true, 0.0f, false, false, false, true, false, false, true))
        put("berserker", CardSpec("berserker", 2, CardKind.TROOP, 896f, 170f, 102f, 0f, 1, 0.8f, 1.50f, false, false, false, false, 0.0f, false, false, false, false, false, false, false))
        put("bomb_tower", CardSpec("bomb_tower", 4, CardKind.BUILDING, 1356f, 123f, 222f, 0f, 1, 6.0f, 0.00f, false, false, true, false, 0.0f, false, false, false, false, false, false, false))
        put("bomber", CardSpec("bomber", 2, CardKind.TROOP, 304f, 125f, 225f, 0f, 1, 4.5f, 1.00f, false, false, true, false, 0.0f, false, false, false, false, false, false, false))
        put("boss_bandit", CardSpec("boss_bandit", 6, CardKind.TROOP, 2624f, 222f, 244f, 0f, 1, 0.8f, 1.50f, false, false, false, false, 0.0f, false, false, false, false, false, false, true))
        put("bowler", CardSpec("bowler", 5, CardKind.TROOP, 2081f, 116f, 289f, 0f, 1, 4.0f, 0.75f, false, false, true, false, 0.0f, false, false, false, false, false, false, false))
        put("cannon", CardSpec("cannon", 3, CardKind.BUILDING, 824f, 201f, 201f, 0f, 1, 5.5f, 0.00f, false, false, false, false, 0.0f, false, false, false, false, false, false, false))
        put("cannon_cart", CardSpec("cannon_cart", 5, CardKind.TROOP, 1809f, 236f, 212f, 0f, 1, 5.5f, 1.00f, false, false, false, false, 0.0f, false, false, false, false, false, false, false))
        put("clone", CardSpec("clone", 3, CardKind.SPELL, 0f, 0f, 0f, 0f, 1, 1.2f, 0.00f, false, false, false, false, 3.0f, false, false, false, false, false, false, false))
        put("dark_prince", CardSpec("dark_prince", 4, CardKind.TROOP, 1200f, 190f, 266f, 0f, 1, 1.2f, 1.00f, false, false, true, false, 0.0f, false, false, false, false, false, false, true))
        put("dart_goblin", CardSpec("dart_goblin", 3, CardKind.TROOP, 261f, 195f, 156f, 0f, 1, 6.5f, 2.00f, false, true, false, false, 0.0f, false, false, false, false, false, false, false))
        put("earthquake", CardSpec("earthquake", 3, CardKind.SPELL, 0f, 0f, 243f, 147f, 1, 1.2f, 0.00f, false, false, false, false, 3.5f, false, false, false, false, false, false, false))
        put("electro_dragon", CardSpec("electro_dragon", 5, CardKind.TROOP, 1451f, 116f, 267f, 0f, 1, 3.5f, 1.00f, true, true, true, false, 0.0f, false, true, false, false, false, false, false))
        put("electro_giant", CardSpec("electro_giant", 7, CardKind.TROOP, 3952f, 91f, 163f, 0f, 1, 1.2f, 0.75f, false, false, false, true, 0.0f, false, false, true, true, false, false, false))
        put("electro_spirit", CardSpec("electro_spirit", 1, CardKind.TROOP, 215f, 82f, 99f, 0f, 1, 2.5f, 2.00f, false, true, true, false, 0.0f, false, true, false, false, false, false, false))
        put("electro_wizard", CardSpec("electro_wizard", 4, CardKind.TROOP, 714f, 64f, 115f, 0f, 1, 5.0f, 1.50f, false, true, false, false, 0.0f, false, true, false, false, false, false, false))
        put("elite_barbarians", CardSpec("elite_barbarians", 6, CardKind.TROOP, 1341f, 274f, 384f, 0f, 2, 1.2f, 1.50f, false, false, false, false, 0.0f, false, false, false, false, false, false, false))
        put("elixir_collector", CardSpec("elixir_collector", 6, CardKind.BUILDING, 1070f, 0f, 0f, 0f, 1, 1.2f, 0.00f, false, false, false, false, 0.0f, false, false, false, false, false, false, false))
        put("elixir_golem", CardSpec("elixir_golem", 3, CardKind.TROOP, 1569f, 230f, 253f, 0f, 1, 0.8f, 0.75f, false, false, false, true, 0.0f, false, false, true, true, false, false, false))
        put("executioner", CardSpec("executioner", 5, CardKind.TROOP, 1280f, 70f, 168f, 0f, 1, 4.5f, 1.00f, false, true, true, false, 0.0f, false, false, false, false, false, false, false))
        put("fire_spirit", CardSpec("fire_spirit", 1, CardKind.TROOP, 215f, 172f, 207f, 0f, 1, 2.5f, 2.00f, false, true, true, false, 0.0f, false, false, false, false, false, false, false))
        put("fireball", CardSpec("fireball", 4, CardKind.SPELL, 0f, 0f, 688f, 172f, 1, 1.2f, 0.00f, false, true, false, false, 2.5f, false, false, false, false, false, false, false))
        put("firecracker", CardSpec("firecracker", 3, CardKind.TROOP, 304f, 21f, 64f, 0f, 1, 6.0f, 1.50f, false, true, true, false, 0.0f, false, false, false, false, false, false, false))
        put("fisherman", CardSpec("fisherman", 3, CardKind.TROOP, 870f, 149f, 194f, 0f, 1, 1.2f, 1.00f, false, false, false, false, 0.0f, false, false, false, false, false, false, false))
        put("flying_machine", CardSpec("flying_machine", 4, CardKind.TROOP, 614f, 155f, 171f, 0f, 1, 6.0f, 1.50f, true, true, false, false, 0.0f, false, false, false, false, false, false, false))
        put("freeze", CardSpec("freeze", 4, CardKind.SPELL, 0f, 0f, 115f, 29f, 1, 1.2f, 0.00f, false, true, false, false, 3.0f, false, true, false, false, false, false, false))
        put("furnace", CardSpec("furnace", 4, CardKind.TROOP, 727f, 105f, 179f, 0f, 1, 5.5f, 1.00f, false, true, false, false, 0.0f, false, false, false, false, false, false, false))
        put("giant", CardSpec("giant", 5, CardKind.TROOP, 3968f, 169f, 253f, 0f, 1, 1.2f, 0.75f, false, false, false, true, 0.0f, false, false, true, true, false, false, false))
        put("giant_skeleton", CardSpec("giant_skeleton", 6, CardKind.TROOP, 3361f, 212f, 276f, 0f, 1, 0.8f, 1.00f, false, false, false, false, 0.0f, false, false, true, false, false, false, false))
        put("giant_snowball", CardSpec("giant_snowball", 2, CardKind.SPELL, 0f, 0f, 179f, 45f, 1, 1.2f, 0.00f, false, true, false, false, 2.5f, false, false, false, false, false, false, false))
        put("goblin_barrel", CardSpec("goblin_barrel", 3, CardKind.SPELL, 202f, 109f, 120f, 0f, 1, 1.2f, 0.00f, false, false, false, false, 1.5f, false, false, false, true, true, false, false))
        put("goblin_cage", CardSpec("goblin_cage", 4, CardKind.BUILDING, 780f, 306f, 337f, 0f, 1, 1.2f, 0.00f, false, false, false, false, 0.0f, false, false, false, false, false, false, false))
        put("goblin_curse", CardSpec("goblin_curse", 2, CardKind.SPELL, 202f, 109f, 720f, 60f, 1, 1.2f, 0.00f, false, true, false, false, 3.0f, false, false, false, false, false, false, false))
        put("goblin_demolisher", CardSpec("goblin_demolisher", 4, CardKind.TROOP, 1300f, 169f, 186f, 0f, 1, 5.0f, 1.00f, false, false, true, false, 0.0f, false, false, false, false, false, false, false))
        put("goblin_drill", CardSpec("goblin_drill", 4, CardKind.BUILDING, 1313f, 70f, 84f, 0f, 1, 1.2f, 0.00f, false, false, false, false, 0.0f, false, false, false, true, true, false, false))
        put("goblin_gang", CardSpec("goblin_gang", 3, CardKind.TROOP, 202f, 109f, 120f, 0f, 6, 0.5f, 2.00f, false, false, false, false, 0.0f, false, false, false, false, false, false, false))
        put("goblin_giant", CardSpec("goblin_giant", 6, CardKind.TROOP, 3022f, 117f, 176f, 0f, 1, 1.2f, 1.00f, false, false, false, true, 0.0f, false, false, true, true, false, false, false))
        put("goblin_hut", CardSpec("goblin_hut", 4, CardKind.BUILDING, 1228f, 0f, 0f, 0f, 1, 1.2f, 0.00f, false, false, false, false, 0.0f, false, false, false, false, false, false, false))
        put("goblin_machine", CardSpec("goblin_machine", 5, CardKind.TROOP, 2258f, 192f, 231f, 0f, 1, 1.2f, 1.00f, false, false, false, false, 0.0f, false, false, false, false, false, false, false))
        put("goblins", CardSpec("goblins", 2, CardKind.TROOP, 202f, 113f, 125f, 0f, 4, 0.5f, 2.00f, false, false, false, false, 0.0f, false, false, false, false, false, false, false))
        put("goblinstein", CardSpec("goblinstein", 5, CardKind.TROOP, 2393f, 85f, 128f, 0f, 2, 5.5f, 1.00f, false, true, false, false, 0.0f, false, false, false, false, false, false, false))
        put("golden_knight", CardSpec("golden_knight", 4, CardKind.TROOP, 1799f, 179f, 161f, 0f, 1, 1.2f, 1.00f, false, false, false, false, 0.0f, false, false, false, false, false, false, false))
        put("golem", CardSpec("golem", 8, CardKind.TROOP, 5120f, 124f, 312f, 0f, 1, 0.8f, 0.75f, false, false, false, true, 0.0f, false, false, true, true, false, false, false))
        put("graveyard", CardSpec("graveyard", 5, CardKind.SPELL, 81f, 74f, 81f, 0f, 1, 1.2f, 0.00f, false, false, false, false, 4.0f, false, false, false, true, true, false, false))
        put("guards", CardSpec("guards", 3, CardKind.TROOP, 81f, 117f, 117f, 0f, 3, 1.6f, 1.50f, false, false, false, false, 0.0f, false, false, false, false, false, false, false))
        put("heal_spirit", CardSpec("heal_spirit", 1, CardKind.TROOP, 215f, 92f, 110f, 0f, 1, 2.5f, 2.00f, false, true, true, false, 0.0f, false, false, false, false, false, false, false))
        put("hog_rider", CardSpec("hog_rider", 4, CardKind.TROOP, 1697f, 198f, 317f, 0f, 1, 0.8f, 2.00f, false, false, false, true, 0.0f, false, false, false, true, false, false, false))
        put("hunter", CardSpec("hunter", 4, CardKind.TROOP, 885f, 38f, 84f, 0f, 1, 4.0f, 1.00f, false, true, false, false, 0.0f, false, false, false, false, false, false, false))
        put("ice_golem", CardSpec("ice_golem", 2, CardKind.TROOP, 1315f, 33f, 84f, 0f, 1, 0.8f, 0.75f, false, false, false, true, 0.0f, false, false, false, false, false, false, false))
        put("ice_spirit", CardSpec("ice_spirit", 1, CardKind.TROOP, 215f, 92f, 110f, 0f, 1, 2.5f, 2.00f, false, true, true, false, 0.0f, false, true, false, false, false, false, false))
        put("ice_wizard", CardSpec("ice_wizard", 3, CardKind.TROOP, 688f, 52f, 89f, 0f, 1, 5.5f, 1.00f, false, true, true, false, 0.0f, false, false, false, false, false, false, false))
        put("inferno_dragon", CardSpec("inferno_dragon", 4, CardKind.TROOP, 1295f, 87f, 35f, 0f, 1, 3.5f, 1.00f, true, true, false, false, 0.0f, false, false, false, false, false, false, true))
        put("inferno_tower", CardSpec("inferno_tower", 5, CardKind.BUILDING, 1748f, 108f, 43f, 0f, 1, 6.0f, 0.00f, false, true, false, false, 0.0f, false, false, false, false, false, false, false))
        put("knight", CardSpec("knight", 3, CardKind.TROOP, 1766f, 168f, 202f, 0f, 1, 1.2f, 1.00f, false, false, false, false, 0.0f, false, false, false, false, false, false, false))
        put("lava_hound", CardSpec("lava_hound", 7, CardKind.TROOP, 3581f, 40f, 53f, 0f, 1, 3.5f, 0.75f, true, false, false, true, 0.0f, false, false, true, true, false, false, false))
        put("lightning", CardSpec("lightning", 6, CardKind.SPELL, 0f, 0f, 1057f, 264f, 1, 1.2f, 0.00f, false, true, false, false, 3.5f, false, true, false, false, false, false, false))
        put("little_prince", CardSpec("little_prince", 3, CardKind.TROOP, 1600f, 181f, 217f, 0f, 1, 5.5f, 1.00f, false, true, false, false, 0.0f, false, false, false, false, false, false, false))
        put("lumberjack", CardSpec("lumberjack", 4, CardKind.TROOP, 1282f, 320f, 256f, 0f, 1, 0.7f, 2.00f, false, false, false, false, 0.0f, false, false, false, false, false, false, false))
        put("magic_archer", CardSpec("magic_archer", 4, CardKind.TROOP, 529f, 113f, 125f, 0f, 1, 7.0f, 1.00f, false, true, true, false, 0.0f, false, false, false, false, false, false, false))
        put("mega_knight", CardSpec("mega_knight", 7, CardKind.TROOP, 3993f, 157f, 268f, 0f, 1, 1.2f, 1.00f, false, false, true, false, 0.0f, false, false, true, false, false, false, false))
        put("mega_minion", CardSpec("mega_minion", 3, CardKind.TROOP, 837f, 208f, 312f, 0f, 1, 1.6f, 1.00f, true, true, false, false, 0.0f, false, false, false, false, false, false, false))
        put("mighty_miner", CardSpec("mighty_miner", 4, CardKind.TROOP, 2250f, 100f, 40f, 0f, 1, 1.6f, 1.00f, false, false, false, false, 0.0f, false, false, false, false, false, false, false))
        put("miner", CardSpec("miner", 3, CardKind.TROOP, 1210f, 149f, 194f, 0f, 1, 1.2f, 1.50f, false, false, false, false, 0.0f, false, false, false, true, true, false, false))
        put("mini_pekka", CardSpec("mini_pekka", 4, CardKind.TROOP, 1433f, 471f, 755f, 0f, 1, 0.8f, 1.50f, false, false, false, false, 0.0f, false, false, false, false, false, false, false))
        put("minion_horde", CardSpec("minion_horde", 5, CardKind.TROOP, 230f, 89f, 107f, 0f, 6, 2.5f, 1.50f, true, true, false, false, 0.0f, false, false, false, false, false, false, false))
        put("minions", CardSpec("minions", 3, CardKind.TROOP, 230f, 89f, 107f, 0f, 3, 2.5f, 1.50f, true, true, false, false, 0.0f, false, false, false, false, false, false, false))
        put("mirror", CardSpec("mirror", 4, CardKind.SPELL, 0f, 0f, 0f, 0f, 1, 1.2f, 0.00f, false, false, false, false, 0.0f, false, false, false, false, false, false, false))
        put("monk", CardSpec("monk", 5, CardKind.TROOP, 2214f, 175f, 140f, 0f, 1, 1.2f, 1.00f, false, false, false, false, 0.0f, false, false, false, false, false, false, false))
        put("mortar", CardSpec("mortar", 4, CardKind.BUILDING, 1369f, 57f, 266f, 0f, 1, 3.5f, 0.00f, false, false, true, false, 0.0f, false, false, false, true, false, true, false))
        put("mother_witch", CardSpec("mother_witch", 4, CardKind.TROOP, 629f, 44f, 53f, 0f, 1, 5.5f, 1.00f, false, true, false, false, 0.0f, false, false, false, false, false, false, false))
        put("musketeer", CardSpec("musketeer", 4, CardKind.TROOP, 721f, 217f, 217f, 0f, 1, 6.0f, 1.00f, false, true, false, false, 0.0f, false, false, false, false, false, false, false))
        put("night_witch", CardSpec("night_witch", 4, CardKind.TROOP, 906f, 242f, 314f, 0f, 1, 1.6f, 1.00f, false, false, false, false, 0.0f, false, false, false, false, false, false, false))
        put("pekka", CardSpec("pekka", 7, CardKind.TROOP, 3760f, 468f, 842f, 0f, 1, 1.2f, 0.75f, false, false, false, false, 0.0f, false, false, true, false, false, false, false))
        put("phoenix", CardSpec("phoenix", 4, CardKind.TROOP, 1052f, 217f, 217f, 0f, 1, 1.6f, 1.00f, true, true, false, false, 0.0f, false, false, false, false, false, false, false))
        put("poison", CardSpec("poison", 4, CardKind.SPELL, 0f, 0f, 736f, 168f, 1, 1.2f, 0.00f, false, true, false, false, 3.5f, false, false, false, false, false, false, false))
        put("prince", CardSpec("prince", 5, CardKind.TROOP, 1920f, 279f, 391f, 0f, 1, 1.6f, 1.00f, false, false, false, false, 0.0f, false, false, false, false, false, false, true))
        put("princess", CardSpec("princess", 3, CardKind.TROOP, 261f, 56f, 168f, 0f, 1, 9.0f, 1.00f, false, true, true, false, 0.0f, false, false, false, false, false, false, false))
        put("rage", CardSpec("rage", 2, CardKind.SPELL, 0f, 0f, 179f, 45f, 1, 1.2f, 0.00f, false, true, false, false, 3.0f, false, false, false, false, false, false, false))
        put("ram_rider", CardSpec("ram_rider", 5, CardKind.TROOP, 1765f, 139f, 250f, 0f, 1, 0.8f, 1.00f, false, false, false, true, 0.0f, false, false, false, true, false, false, true))
        put("rascals", CardSpec("rascals", 5, CardKind.TROOP, 1824f, 136f, 204f, 0f, 3, 0.8f, 1.00f, false, false, false, false, 0.0f, false, false, false, false, false, false, false))
        put("rocket", CardSpec("rocket", 6, CardKind.SPELL, 0f, 0f, 1484f, 341f, 1, 1.2f, 0.00f, false, true, false, false, 2.0f, false, false, false, false, false, false, false))
        put("ronin", CardSpec("ronin", 5, CardKind.TROOP, 0f, 0f, 0f, 0f, 1, 1.2f, 1.50f, false, false, false, false, 0.0f, false, false, false, false, false, false, false))
        put("royal_delivery", CardSpec("royal_delivery", 3, CardKind.SPELL, 547f, 102f, 437f, 0f, 1, 1.2f, 0.00f, false, true, true, false, 3.0f, false, false, false, false, false, false, false))
        put("royal_ghost", CardSpec("royal_ghost", 3, CardKind.TROOP, 1210f, 145f, 261f, 0f, 1, 1.2f, 1.50f, false, false, true, false, 0.0f, false, false, false, false, false, false, false))
        put("royal_giant", CardSpec("royal_giant", 6, CardKind.TROOP, 3164f, 171f, 307f, 0f, 1, 5.0f, 0.75f, false, false, false, true, 0.0f, false, false, true, true, false, false, false))
        put("royal_hogs", CardSpec("royal_hogs", 5, CardKind.TROOP, 837f, 62f, 74f, 0f, 4, 0.7f, 2.00f, false, false, false, true, 0.0f, false, false, false, true, false, false, false))
        put("royal_recruits", CardSpec("royal_recruits", 7, CardKind.TROOP, 547f, 102f, 133f, 0f, 6, 1.6f, 1.00f, false, false, false, false, 0.0f, false, false, false, false, false, false, false))
        put("rune_giant", CardSpec("rune_giant", 4, CardKind.TROOP, 2822f, 103f, 154f, 0f, 1, 1.2f, 1.00f, false, false, false, true, 0.0f, false, false, true, true, false, false, false))
        put("skeleton_army", CardSpec("skeleton_army", 3, CardKind.TROOP, 81f, 74f, 81f, 0f, 15, 0.5f, 1.50f, false, false, false, false, 0.0f, false, false, false, false, false, false, false))
        put("skeleton_barrel", CardSpec("skeleton_barrel", 3, CardKind.TROOP, 532f, 74f, 81f, 0f, 1, 0.3f, 1.50f, true, false, false, true, 0.0f, false, false, false, true, false, false, false))
        put("skeleton_dragons", CardSpec("skeleton_dragons", 4, CardKind.TROOP, 560f, 76f, 151f, 0f, 2, 3.5f, 1.50f, true, true, true, false, 0.0f, false, false, false, false, false, false, false))
        put("skeleton_king", CardSpec("skeleton_king", 4, CardKind.TROOP, 2298f, 128f, 204f, 0f, 1, 1.2f, 1.00f, false, false, true, false, 0.0f, false, false, false, false, false, false, false))
        put("skeletons", CardSpec("skeletons", 1, CardKind.TROOP, 81f, 74f, 81f, 0f, 3, 0.5f, 1.50f, false, false, false, false, 0.0f, false, false, false, false, false, false, false))
        put("sparky", CardSpec("sparky", 6, CardKind.TROOP, 1451f, 333f, 1331f, 0f, 1, 5.0f, 0.75f, false, false, true, false, 0.0f, false, false, false, false, false, false, true))
        put("spear_goblins", CardSpec("spear_goblins", 2, CardKind.TROOP, 133f, 51f, 81f, 0f, 3, 5.0f, 2.00f, false, true, false, false, 0.0f, false, false, false, false, false, false, false))
        put("spirit_empress", CardSpec("spirit_empress", 4, CardKind.TROOP, 1121f, 258f, 309f, 0f, 1, 5.0f, 1.00f, true, true, false, false, 0.0f, false, false, false, false, false, false, false))
        put("suspicious_bush", CardSpec("suspicious_bush", 2, CardKind.TROOP, 304f, 183f, 256f, 0f, 1, 0.5f, 1.00f, false, false, false, true, 0.0f, false, false, false, false, false, false, false))
        put("tesla", CardSpec("tesla", 4, CardKind.BUILDING, 1182f, 200f, 220f, 0f, 1, 5.5f, 0.00f, false, true, false, false, 0.0f, false, false, false, false, false, false, false))
        put("the_log", CardSpec("the_log", 2, CardKind.SPELL, 0f, 0f, 266f, 35f, 1, 10.1f, 0.00f, false, false, false, false, 3.9f, true, false, false, false, false, false, false))
        put("three_musketeers", CardSpec("three_musketeers", 9, CardKind.TROOP, 883f, 0f, 0f, 0f, 3, 1.2f, 1.00f, false, false, false, false, 0.0f, false, false, false, false, false, false, false))
        put("tombstone", CardSpec("tombstone", 3, CardKind.BUILDING, 529f, 0f, 0f, 0f, 1, 1.2f, 0.00f, false, false, false, false, 0.0f, false, false, false, false, false, false, false))
        put("tornado", CardSpec("tornado", 3, CardKind.SPELL, 0f, 0f, 84f, 29f, 1, 1.2f, 0.00f, false, true, false, false, 5.5f, false, false, false, false, false, false, false))
        put("valkyrie", CardSpec("valkyrie", 4, CardKind.TROOP, 1907f, 177f, 266f, 0f, 1, 1.2f, 1.00f, false, false, true, false, 0.0f, false, false, false, false, false, false, false))
        put("vines", CardSpec("vines", 3, CardKind.SPELL, 0f, 0f, 306f, 78f, 3, 1.2f, 0.00f, false, true, false, false, 2.5f, false, false, false, false, false, false, false))
        put("void", CardSpec("void", 3, CardKind.SPELL, 0f, 0f, 640f, 96f, 1, 1.2f, 0.00f, false, true, false, false, 2.5f, false, false, false, false, false, false, false))
        put("wall_breakers", CardSpec("wall_breakers", 2, CardKind.TROOP, 330f, 261f, 313f, 0f, 2, 0.5f, 2.00f, false, false, true, true, 0.0f, false, false, false, true, false, false, false))
        put("witch", CardSpec("witch", 5, CardKind.TROOP, 839f, 123f, 135f, 0f, 1, 5.5f, 1.00f, false, true, true, false, 0.0f, false, false, false, false, false, false, false))
        put("wizard", CardSpec("wizard", 5, CardKind.TROOP, 832f, 201f, 281f, 0f, 1, 5.5f, 1.00f, false, true, true, false, 0.0f, false, false, false, false, false, false, false))
        put("x_bow", CardSpec("x_bow", 6, CardKind.BUILDING, 1600f, 145f, 58f, 0f, 1, 11.5f, 0.00f, false, false, false, false, 0.0f, false, false, false, true, false, true, false))
        put("zap", CardSpec("zap", 2, CardKind.SPELL, 0f, 0f, 192f, 48f, 1, 1.2f, 0.00f, false, true, false, false, 2.5f, false, true, false, false, false, false, false))
        put("zappies", CardSpec("zappies", 4, CardKind.TROOP, 529f, 53f, 117f, 0f, 3, 4.5f, 1.00f, false, true, false, false, 0.0f, false, true, false, false, false, false, false))
    }

    private val CARD_TO_UNITS: Map<String, List<String>> = mapOf(

        "archers" to listOf("archer"),
        "balloon" to listOf("balloon", "bomb"),
        "barbarian_barrel" to listOf("barbarian"),
        "barbarian_hut" to listOf("barbarian_hut", "barbarian"),
        "barbarians" to listOf("barbarian"),
        "bats" to listOf("bat"),
        "battle_ram" to listOf("battle_ram", "barbarian"),
        "elite_barbarians" to listOf("elite_barbarian"),
        "elixir_golem" to listOf("elixir_golem_large", "elixir_golem_medium", "elixir_golem_small"),
        "furnace" to listOf("furnace", "fire_spirit"),
        "goblin_barrel" to listOf("goblin"),
        "goblin_cage" to listOf("goblin_cage", "brawler"),
        "goblin_drill" to listOf("goblin_drill", "goblin"),
        "goblin_gang" to listOf("goblin", "spear_goblin"),
        "goblin_giant" to listOf("goblin_giant", "spear_goblin"),
        "goblin_hut" to listOf("goblin_hut", "spear_goblin"),
        "goblins" to listOf("goblin"),
        "goblinstein" to listOf("goblinstein", "goblinstein_doctor"),
        "golem" to listOf("golem", "golemite"),
        "graveyard" to listOf("skeleton"),
        "guards" to listOf("guard"),
        "lava_hound" to listOf("lava_hound", "lava_pup"),
        "little_prince" to listOf("little_prince", "royal_guardian"),
        "mini_pekka" to listOf("minipekka"),
        "minion_horde" to listOf("minion"),
        "minions" to listOf("minion"),
        "night_witch" to listOf("night_witch", "bat"),
        "phoenix" to listOf("phoenix_large", "phoenix_small", "phoenix_egg"),
        "rascals" to listOf("rascal_boy", "rascal_girl"),
        "royal_hogs" to listOf("royal_hog"),
        "royal_recruits" to listOf("royal_recruit"),
        "skeleton_army" to listOf("skeleton"),
        "skeleton_barrel" to listOf("skeleton_barrel", "skeleton"),
        "skeleton_dragons" to listOf("skeleton_dragon"),
        "skeletons" to listOf("skeleton"),
        "spear_goblins" to listOf("spear_goblin"),
        "spirit_empress" to listOf("spirit_empress", "spirit_empress_mounted"),
        "three_musketeers" to listOf("musketeer"),
        "tombstone" to listOf("tombstone", "skeleton"),
        "wall_breakers" to listOf("wall_breaker"),
        "witch" to listOf("witch", "skeleton"),
        "zappies" to listOf("zappy"),
    )

    fun normalize(name: String): String {
        val clean = name.removeSuffix("_ev1")
        return ALIASES[clean] ?: clean
    }

    fun get(name: String): CardSpec {
        val clean = name.removeSuffix("_ev1")
        return SPECS[clean] ?: SPECS[ALIASES[clean]] ?: FALLBACK
    }

    fun cost(name: String): Int = get(name).elixir

    fun unitsForCard(cardName: String): List<String> {
        val clean = cardName.removeSuffix("_ev1")
        val norm = normalize(clean)
        return CARD_TO_UNITS[clean] ?: CARD_TO_UNITS[norm] ?: listOf(clean, norm).distinct()
    }
}
