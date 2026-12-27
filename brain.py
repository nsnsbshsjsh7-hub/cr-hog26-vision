import time
import numpy as np
from vision import AIR, invalidate_hand, tile_pct

BT=set("hog_rider giant royal_giant golem golemite balloon lava_hound electro_giant battle_ram ram_rider royal_hog wall_breaker goblin_giant elixir_golem_large elixir_golem_medium elixir_golem_small rune_giant skeleton_barrel".split())
ML=set("pekka mega_knight minipekka valkyrie prince dark_prince bandit lumberjack elite_barbarian knight giant_skeleton golden_knight monk boss_bandit brawler royal_ghost skeleton_king mighty_miner berserker battle_healer".split())
SW=set("skeleton goblin spear_goblin bat minion princess dart_goblin wall_breaker guard rascal_girl fire_spirit ice_spirit electro_spirit heal_spirit firecracker".split())
FB=set("musketeer wizard witch magic_archer flying_machine barbarian royal_hog mother_witch electro_wizard ice_wizard hunter zappy elixir_collector furnace goblin_hut barbarian_hut night_witch archer_queen little_prince executioner".split())
HV=set("golem pekka lava_hound mega_knight electro_giant giant giant_skeleton".split())
BLD=set("cannon tesla bomb_tower inferno_tower tombstone goblin_cage mortar x_bow".split())
SP_S=set("the_log arrows zap giant_snowball barbarian_barrel tornado earthquake".split())
SP_H=set("fireball poison lightning rocket".split())
COST={"skeletons":1,"ice_spirit":1,"fire_spirit":1,"electro_spirit":1,"heal_spirit":1,"ice_golem":2,"the_log":2,"zap":2,"giant_snowball":2,"barbarian_barrel":2,"bats":2,"goblins":2,"spear_goblins":2,"wall_breakers":2,"bomber":2,"cannon":3,"knight":3,"archers":3,"minions":3,"arrows":3,"tornado":3,"skeleton_army":3,"goblin_gang":3,"goblin_barrel":3,"princess":3,"dart_goblin":3,"guards":3,"tombstone":3,"firecracker":3,"bandit":3,"royal_ghost":3,"miner":3,"mega_minion":3,"ice_wizard":3,"earthquake":3,"fisherman":3,"hog_rider":4,"musketeer":4,"fireball":4,"valkyrie":4,"minipekka":4,"tesla":4,"baby_dragon":4,"bomb_tower":4,"mortar":4,"battle_ram":4,"dark_prince":4,"lumberjack":4,"magic_archer":4,"flying_machine":4,"hunter":4,"electro_wizard":4,"inferno_dragon":4,"night_witch":4,"poison":4,"freeze":4,"zappies":4,"skeleton_dragons":4,"mother_witch":4,"furnace":4,"goblin_cage":4,"goblin_drill":4,"mighty_miner":4,"golden_knight":4,"skeleton_king":4,"phoenix":4,"giant":5,"balloon":5,"witch":5,"wizard":5,"prince":5,"barbarians":5,"minion_horde":5,"inferno_tower":5,"bowler":5,"executioner":5,"royal_hogs":5,"ram_rider":5,"graveyard":5,"cannon_cart":5,"rascals":5,"goblin_hut":5,"archer_queen":5,"monk":5,"electro_dragon":5,"royal_giant":6,"elite_barbarians":6,"sparky":6,"giant_skeleton":6,"x_bow":6,"lightning":6,"rocket":6,"goblin_giant":6,"pekka":7,"mega_knight":7,"lava_hound":7,"royal_recruits":7,"electro_giant":7,"golem":8,"three_musketeers":9}

MEM = {"lp": None, "lt": 0.0, "ll": 0, "bldg_t": 0.0, "def_t": [0.0, 0.0], "def_en": [0, 0], "cyc_t": 0.0}

def pick(st, cands, mn=0):
    el = st["elixir"]
    if el < mn: return -1, ""
    for cd in cands:
        for i, nm in enumerate(st["hand"]):
            if nm == cd and el >= COST.get(nm, 4) and (st["ready"][i] or el >= 9):
                return i, nm
    return -1, ""

def decide(st):
    if not st["in_battle"]:
        MEM.update(lp=None, lt=0.0, bldg_t=0.0, def_t=[0.0, 0.0], def_en=[0, 0], cyc_t=0.0)
        return {"a": "lobby", "s": -1, "x": 50, "y": 50, "sp": 0, "r": "Lobby"}

    el, tall, en, al, now = st["elixir"], st["tall"], st["enemies"], st["allies"], time.time()

    def go(s, c, tx, ty, r, def_lane=-1):
        px, py = tile_pct(tx, ty, tall)
        MEM["lp"], MEM["lt"], MEM["ll"] = c, now, (0 if tx < 9 else 1)
        if c in BLD: MEM["bldg_t"] = now
        if def_lane in (0, 1):
            MEM["def_t"][def_lane] = now
            MEM["def_en"][def_lane] = len([e for e in en if (0 if e["x"]<9 else 1) == def_lane and e["y"] <= 16.5])
        invalidate_hand()
        return {"a": "play", "s": s, "x": px, "y": py, "sp": 1 if (c in SP_S or c in SP_H) else 0, "r": r[:22], "card": c}

    # Global minimum cooldown between any two cards (prevent double-tapping before elixir updates!)
    if (now - MEM["lt"]) < 1.35:
        return {"a": "wait", "s": -1, "x": 50, "y": 50, "sp": 0, "r": f"CD E{el}"}

    # Priority 1: Spell Finish on low-HP enemy Princess Tower
    wl = 0 if st["enemy_hp"][0] <= st["enemy_hp"][1] else 1
    whp, txw = st["enemy_hp"][wl], (3.5 if wl == 0 else 14.5)
    if whp <= 205:
        s, c = pick(st, ["fireball","poison","rocket","lightning"])
        if s >= 0: return go(s, c, txw, 25.0, f"Finish {c}")
    if whp <= 95:
        s, c = pick(st, ["the_log","arrows","zap","giant_snowball"])
        if s >= 0: return go(s, c, txw, 24.0 if c=="the_log" else 25.0, f"Finish {c}")

    # Active enemy threats on OUR side of river (y <= 16.2)
    th = sorted([e for e in en if e["y"] <= 16.2], key=lambda u: u["y"])
    has_b = ((now - MEM["bldg_t"]) < 16.0) or any(a["u"] in BLD and a["y"] <= 14.5 for a in al)

    if th:
        t = th[0]
        lane = 0 if t["x"] < 9 else 1
        rt = (lane == 1)
        lane_en = [e for e in th if (0 if e["x"] < 9 else 1) == lane]
        lane_al = [a for a in al if a["y"] <= 15.5 and abs(a["x"] - t["x"]) <= 6.5]
        since_def = now - MEM["def_t"][lane]
        urgent = t["y"] <= 9.2
        grew = len(lane_en) >= MEM["def_en"][lane] + 2

        # ELIXIR DISCIPLINE: Don't dump entire hand on 1 enemy when we JUST defended that lane!
        if since_def < 2.8 and not urgent and not grew and len(lane_en) <= 2:
            return {"a": "wait", "s": -1, "x": 50, "y": 50, "sp": 0, "r": f"Hold Def E{el}"}
        if len(lane_al) >= 2 and not urgent and len(lane_en) <= 2 and el < 8:
            return {"a": "wait", "s": -1, "x": 50, "y": 50, "sp": 0, "r": f"Defenders OK E{el}"}

        # 2a: Air Threats
        air = [e for e in lane_en if e["u"] in AIR]
        if air:
            at = air[0]
            if at["u"] == "balloon" and at["y"] <= 11.0:
                s, c = pick(st, ["musketeer","tesla","fireball","ice_spirit","arrows"])
                if s >= 0:
                    if c == "fireball": return go(s, c, at["x"], max(6.0, at["y"]-1.5), "FB Balloon", lane)
                    if c == "tesla": return go(s, c, 8.5 if rt else 9.5, 10.5, "Tesla Balloon", lane)
                    if c == "musketeer": return go(s, c, 7.0 if rt else 11.0, 8.0, "Musk Balloon", lane)
                    return go(s, c, at["x"], max(6.0, at["y"]-2.0), f"{c} Balloon", lane)
            s, c = pick(st, ["musketeer","tesla","baby_dragon","archers","wizard","ice_spirit","arrows","firecracker","mega_minion","minions","electro_wizard","hunter"])
            if s >= 0:
                if c in SP_S: return go(s, c, at["x"], max(5.5, at["y"]-1.0), f"{c} air", lane)
                return go(s, c, (8.5 if rt else 9.5) if c in BLD else (7.5 if rt else 10.5), 10.5 if c in BLD else 8.5, f"{c} air", lane)

        # 2b: Building-Targeters (Hog, Giant, RG, Golem, Ram, Royal Hogs) -> 4-3 Center Cannon Pull!
        bt = [e for e in lane_en if e["u"] in BT]
        if bt:
            b = bt[0]
            if not has_b:
                s, c = pick(st, ["cannon","tesla","bomb_tower","inferno_tower","tombstone","goblin_cage"])
                if s >= 0:
                    return go(s, c, 8.0 if rt else 9.5, 10.5 if b["y"] >= 11.5 else 9.0, f"{c} kite {b['u']}", lane)
            # Only add extra DPS if enemy is heavy/urgent or no defenders alive
            if urgent or len(lane_al) == 0:
                s, c = pick(st, ["skeletons","ice_spirit","minipekka","musketeer","valkyrie","knight","ice_golem"])
                if s >= 0:
                    tx = (7.5 if rt else 10.5) if c == "musketeer" else b["x"]
                    ty = 8.0 if c == "musketeer" else max(5.5, b["y"] - 1.5)
                    return go(s, c, tx, ty, f"{c} vs {b['u']}", lane)
            return {"a": "wait", "s": -1, "x": 50, "y": 50, "sp": 0, "r": f"Cannon OK E{el}"}

        # 2c: Swarm / Loggable threats (only Log/Arrows on >=2 small units or Princess/Dart/Goblin!)
        sw = [e for e in lane_en if e["u"] in SW]
        if len(sw) >= 2 or any(e["u"] in ("princess","dart_goblin","wall_breaker") for e in sw):
            s, c = pick(st, ["the_log","arrows","zap","giant_snowball","valkyrie","ice_spirit","ice_golem","bomber"])
            if s >= 0: return go(s, c, sw[0]["x"], max(5.5, sw[0]["y"] - 1.5), f"{c} swarm", lane)

        # 2d: Heavy Melee / Medium Ground -> Opposite-Lane Ice Golem Kite, then Cannon/Skeletons/Musketeer!
        if t["y"] >= 9.5 and MEM["lp"] != "ice_golem":
            s, c = pick(st, ["ice_golem"])
            if s >= 0: return go(s, c, 7.5 if rt else 10.5, 12.5, f"IG kite {t['u']}", lane)
        if not has_b and (len(lane_en) >= 2 or t["u"] in ML or urgent):
            s, c = pick(st, ["cannon","tesla","bomb_tower","inferno_tower","tombstone"])
            if s >= 0: return go(s, c, 8.0 if rt else 9.5, 10.0, f"{c} pull", lane)
        if urgent or len(lane_al) == 0:
            s, c = pick(st, ["skeletons","ice_spirit","valkyrie","knight","minipekka","musketeer","ice_golem"])
            if s >= 0:
                tx = (7.5 if rt else 10.5) if c == "musketeer" else (8.5 if rt else 9.5)
                ty = 7.5 if c == "musketeer" else max(6.0, min(11.5, t["y"] - 1.5))
                return go(s, c, tx, ty, f"Def {c}", lane)
        return {"a": "wait", "s": -1, "x": 50, "y": 50, "sp": 0, "r": f"Save Def E{el}"}

    # Priority 3: High-Value Fireball Cluster (ONLY on >=2 fireball-value troops clustered!)
    fb = [e for e in en if e["u"] in FB and e["y"] <= 26.5]
    if len(fb) >= 2:
        for a in fb:
            cl = [b for b in fb if (a["x"]-b["x"])**2 + (a["y"]-b["y"])**2 <= 7.8]
            if len(cl) >= 2:
                s, c = pick(st, ["fireball","poison"])
                if s >= 0:
                    return go(s, c, float(np.mean([u["x"] for u in cl])), max(6.0, float(np.mean([u["y"] for u in cl]))-0.5), f"FB x{len(cl)}")

    # Priority 4: Pro Hog 2.6 Offense (ONLY when our side is 100% CLEAR!)
    # 4a: Instant Hog behind our Ice Golem at bridge!
    if MEM["lp"] == "ice_golem" and 1.2 <= (now - MEM["lt"]) <= 3.0 and el >= 4:
        s, c = pick(st, ["hog_rider","ram_rider","battle_ram"])
        if s >= 0: return go(s, c, 2.0 if MEM["ll"]==0 else 15.5, 14.0, "Hog+IG push!")

    # 4b: Enemy dropped heavy slow tank in back -> Opposite-Lane Hog Punish!
    hv = [e for e in en if e["u"] in HV and e["y"] >= 21.0]
    if hv and el >= 4:
        s, c = pick(st, ["hog_rider","ram_rider","battle_ram","royal_hogs"])
        if s >= 0: return go(s, c, 15.5 if hv[0]["x"]<9 else 2.0, 14.0, f"Punish {hv[0]['u']}")

    # 4c: Counter-push with surviving ally crossing bridge
    ap = [a for a in al if 12.0 <= a["y"] <= 19.0]
    if ap and el >= 5:
        s, c = pick(st, ["hog_rider","ice_spirit","skeletons","musketeer"])
        if s >= 0:
            bx = 15.5 if ap[0]["x"] >= 9 else 2.0
            return go(s, c, bx if c=="hog_rider" else ap[0]["x"], 14.0 if c=="hog_rider" else 12.5, f"CPush {c}")

    # 4d: Ice Golem + Hog combo at >= 7 elixir, or solo Pig-Push Hog at >= 8 elixir
    rt_w = (wl == 1)
    bx = 15.5 if rt_w else 2.0
    if el >= 7 and "ice_golem" in st["hand"] and "hog_rider" in st["hand"]:
        s, c = pick(st, ["ice_golem"])
        if s >= 0: return go(s, c, 14.5 if rt_w else 3.0, 14.0, "IG+Hog combo")
    if el >= 8:
        s, c = pick(st, ["hog_rider","ram_rider","battle_ram","royal_hogs","goblin_barrel"])
        if s >= 0:
            return go(s, c, (14.5 if rt_w else 3.5) if c=="goblin_barrel" else bx, 25.0 if c=="goblin_barrel" else 14.0, f"Hog {'R' if rt_w else 'L'}")

    # 4e: Anti-leak Back Cycle at >= 9.5 (Elixir 10, max once every 3s!)
    if el >= 10 and (now - MEM["cyc_t"]) >= 3.0:
        s, c = pick(st, ["skeletons","ice_spirit","ice_golem","giant","musketeer","valkyrie","knight","baby_dragon"])
        if s >= 0:
            MEM["cyc_t"] = now
            if c in ("skeletons","ice_spirit"): return go(s, c, 8.5, 1.8, f"Cycle {c}")
            return go(s, c, 14.5 if rt_w else 3.5, 2.5, f"Back {c}")

    return {"a": "wait", "s": -1, "x": 50, "y": 50, "sp": 0, "r": f"Wait E{el}"}
# END
