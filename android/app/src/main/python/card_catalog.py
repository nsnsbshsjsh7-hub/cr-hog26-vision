"""Complete 100% bridge between PBatch23888/clashroyale ONNX vision names
(140 card_embedder classes + 110 units_tiles classes) and FirstLight_CR's
official Supercell v15 card_id / native_data_global_id semantic catalog.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Set, Tuple

# Exact Hog 2.6 Supercell card IDs (for auto-routing to Hall-of-Fame hog26-specialist1.pt)
HOG26_SC_IDS: Tuple[int, ...] = (
    26000021,  # HogRider
    26000014,  # Musketeer
    27000000,  # Cannon
    26000038,  # IceGolemite (Ice Golem)
    26000030,  # IceSpirits (Ice Spirit)
    26000010,  # Skeletons
    28000000,  # Fireball
    28000011,  # Log (The Log)
)
HOG26_SC_SET: Set[int] = set(HOG26_SC_IDS)

# Safe neutral filler cards used ONLY during the first ~10s of a battle before cards 6..8 are revealed
NEUTRAL_FILLER_IDS: Tuple[int, ...] = (
    28000000,  # Fireball
    28000011,  # Log
    26000010,  # Skeletons
    26000030,  # IceSpirits
    26000000,  # Knight
    26000014,  # Musketeer
    27000000,  # Cannon
    28000001,  # Arrows
    28000008,  # Zap
    26000011,  # Valkyrie
)

# Direct normalized-name -> Supercell internal name aliases covering 100% of real Clash Royale cards & units
NAME_TO_SC_ID: Dict[str, int] = {
    # Troops & Heroes
    "knight": 26000000,
    "archer": 26000001, "archers": 26000001,
    "goblin": 26000002, "goblins": 26000002,
    "giant": 26000003,
    "pekka": 26000004,
    "minion": 26000005, "minions": 26000005,
    "balloon": 26000006, "bomb": 26000006,
    "witch": 26000007,
    "barbarian": 26000008, "barbarians": 26000008,
    "golem": 26000009, "golemite": 26000009,
    "skeleton": 26000010, "skeletons": 26000010,
    "valkyrie": 26000011,
    "skeletonarmy": 26000012,
    "bomber": 26000013,
    "musketeer": 26000014,
    "babydragon": 26000015,
    "prince": 26000016,
    "wizard": 26000017,
    "minipekka": 26000018,
    "speargoblin": 26000019, "speargoblins": 26000019,
    "giantskeleton": 26000020,
    "hog": 26000021, "hogrider": 26000021,
    "minionhorde": 26000022,
    "icewizard": 26000023,
    "royalgiant": 26000024,
    "guard": 26000025, "guards": 26000025, "skeletonwarriors": 26000025,
    "princess": 26000026,
    "darkprince": 26000027,
    "threemusketeers": 26000028,
    "lavahound": 26000029, "lavapup": 26000029,
    "icespirit": 26000030, "icespirits": 26000030,
    "firespirit": 26000031, "firespirits": 26000031,
    "miner": 26000032,
    "sparky": 26000033, "zapmachine": 26000033,
    "bowler": 26000034,
    "lumberjack": 26000035, "ragebarbarian": 26000035,
    "battleram": 26000036,
    "infernodragon": 26000037,
    "icegolem": 26000038, "icegolemite": 26000038,
    "megaminion": 26000039,
    "dartgoblin": 26000040, "blowdartgoblin": 26000040,
    "goblingang": 26000041,
    "electrowizard": 26000042,
    "elitebarbarian": 26000043, "elitebarbarians": 26000043, "angrybarbarians": 26000043,
    "hunter": 26000044,
    "executioner": 26000045, "axeman": 26000045,
    "bandit": 26000046, "assassin": 26000046,
    "royalrecruit": 26000047, "royalrecruits": 26000047,
    "nightwitch": 26000048, "darkwitch": 26000048,
    "bat": 26000049, "bats": 26000049,
    "royalghost": 26000050, "ghost": 26000050,
    "ramrider": 26000051,
    "zappy": 26000052, "zappies": 26000052, "minisparkys": 26000052,
    "rascals": 26000053, "rascalboy": 26000053, "rascalgirl": 26000053,
    "cannoncart": 26000054, "movingcannon": 26000054,
    "megaknight": 26000055,
    "skeletonbarrel": 26000056, "skeletonballoon": 26000056,
    "flyingmachine": 26000057, "dartbarrell": 26000057,
    "wallbreaker": 26000058, "wallbreakers": 26000058,
    "royalhog": 26000059, "royalhogs": 26000059,
    "goblingiant": 26000060,
    "fisherman": 26000061,
    "magicarcher": 26000062, "elitearcher": 26000062,
    "electrodragon": 26000063,
    "firecracker": 26000064,
    "mightyminer": 26000065,
    "elixirgolem": 26000067, "elixirgolemlarge": 26000067,
    "elixirgolemmedium": 26000067, "elixirgolemsmall": 26000067,
    "battlehealer": 26000068,
    "skeletonking": 26000069,
    "archerqueen": 26000072,
    "goldenknight": 26000074,
    "monk": 26000077,
    "skeletondragon": 26000080, "skeletondragons": 26000080,
    "motherwitch": 26000083, "witchmother": 26000083,
    "electrospirit": 26000084,
    "electrogiant": 26000085,
    "phoenix": 26000087, "phoenixlarge": 26000087, "phoenixsmall": 26000087, "phoenixegg": 26000087,
    "littleprince": 26000093, "royalguardian": 26000093,
    "goblindemolisher": 26000095,
    "goblinmachine": 26000096,
    "suspiciousbush": 26000097,
    "goblinstein": 26000099, "goblinsteindoctor": 26000099,
    "runegiant": 26000101, "giantbuffer": 26000101,
    "berserker": 26000102,
    "bossbandit": 26000103,
    "spiritempress": 26000104, "mergemaidennormal": 26000104,
    "spiritempressmounted": 26000105, "mergemaidenmounted": 26000105,
    "ronin": 26000106,
    # Buildings
    "cannon": 27000000,
    "goblinhut": 27000001,
    "mortar": 27000002,
    "infernotower": 27000003,
    "bombtower": 27000004,
    "barbarianhut": 27000005,
    "tesla": 27000006,
    "elixircollector": 27000007,
    "xbow": 27000008,
    "tombstone": 27000009,
    "furnace": 27000010, "firespirithut": 27000010,
    "goblincage": 27000012, "brawler": 27000012,
    "goblindrill": 27000013,
    # Spells
    "fireball": 28000000,
    "arrows": 28000001,
    "rage": 28000002,
    "rocket": 28000003,
    "goblinbarrel": 28000004,
    "freeze": 28000005,
    "mirror": 28000006,
    "lightning": 28000007,
    "zap": 28000008,
    "poison": 28000009,
    "graveyard": 28000010,
    "log": 28000011, "thelog": 28000011,
    "tornado": 28000012,
    "clone": 28000013, "clonespell": 28000013,
    "earthquake": 28000014,
    "barbarianbarrel": 28000015, "barblog": 28000015,
    "heal": 28000016, "healspirit": 28000016, "healspell": 28000016,
    "snowball": 28000017, "giantsnowball": 28000017,
    "royaldelivery": 28000018,
    "void": 28000023, "darkmagic": 28000023,
    "goblincurse": 28000024,
    "vines": 28000026,
}

# Spells / cards that can be deployed anywhere on the arena (0..17, 0..31)
DEPLOY_ANYWHERE_IDS: Set[int] = {
    26000032,  # Miner
    27000013,  # GoblinDrill
    28000000,  # Fireball
    28000001,  # Arrows
    28000002,  # Rage
    28000003,  # Rocket
    28000004,  # GoblinBarrel
    28000005,  # Freeze
    28000007,  # Lightning
    28000008,  # Zap
    28000009,  # Poison
    28000010,  # Graveyard
    28000012,  # Tornado
    28000013,  # Clone
    28000014,  # Earthquake
    28000017,  # GiantSnowball
    28000023,  # Void
    28000024,  # GoblinCurse
    28000026,  # Vines
}

# Ground-only spells/rollers restricted to own half + open pockets (same as troops)
OWN_HALF_SPELL_IDS: Set[int] = {
    28000011,  # The Log
    28000015,  # Barbarian Barrel
    28000018,  # Royal Delivery
}

BUILDING_IDS: Set[int] = {cid for cid in set(NAME_TO_SC_ID.values()) if 27000000 <= cid < 28000000}


def normalize_name(name: str) -> str:
    s = (name or "").strip().lower().replace("_ev1", "")
    return "".join(ch for ch in s if ch.isalnum())


def name_to_sc_id(name: str) -> int | None:
    norm = normalize_name(name)
    if not norm or norm == "blank":
        return None
    return NAME_TO_SC_ID.get(norm)


def build_legal_grid(
    sc_id: int,
    enemy_left_alive: bool,
    enemy_right_alive: bool,
    ally_left_alive: bool,
    ally_right_alive: bool,
) -> list[list[bool]]:
    """Builds exact 32x18 Clash Royale legal deployment grid (row y=0..31, col x=0..17) for blue (seat=0)."""
    if sc_id in DEPLOY_ANYWHERE_IDS:
        return [[True] * 18 for _ in range(32)]

    is_building = sc_id in BUILDING_IDS
    grid = [[False] * 18 for _ in range(32)]
    for y in range(32):
        for x in range(18):
            # Own half (y=0..14), plus enemy pockets (y=17..22) when corresponding enemy Princess tower is destroyed
            legal = False
            if y <= 14:
                legal = True
            elif 17 <= y <= 22:
                if not enemy_left_alive and x <= 8:
                    legal = True
                if not enemy_right_alive and x >= 9:
                    legal = True
            if not legal:
                continue

            # Exclude standing own towers
            if 7 <= x <= 10 and 1 <= y <= 4:
                continue
            if ally_left_alive and 2 <= x <= 4 and 5 <= y <= 7:
                continue
            if ally_right_alive and 13 <= x <= 15 and 5 <= y <= 7:
                continue
            # Buildings cannot be placed on extreme bottom/side edge rows where footprint clips wall
            if is_building and (y == 0 or x == 0 or x == 17):
                continue
            grid[y][x] = True
    return grid
