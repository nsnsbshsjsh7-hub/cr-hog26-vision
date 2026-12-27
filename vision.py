import os, threading, time
import cv2
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download

REPO = "PBatch23888/clashroyale"
MDIR = os.environ.get("MODEL_DIR", os.path.join(os.path.dirname(__file__), "models"))
os.makedirs(MDIR, exist_ok=True)

UNITS = (
"archer archer_queen balloon bandit barbarian barbarian_hut bat battle_healer "
"battle_ram bomb_tower bomber bowler brawler cannon cannon_cart dark_prince "
"dart_goblin electro_dragon electro_giant electro_spirit electro_wizard elite_barbarian "
"elixir_collector elixir_golem_large elixir_golem_medium elixir_golem_small executioner "
"fire_spirit firecracker fisherman flying_machine furnace giant giant_skeleton "
"giant_snowball goblin goblin_cage goblin_drill goblin_hut golden_knight golem "
"golemite guard heal_spirit hog hog_rider baby_dragon hunter ice_golem "
"ice_spirit ice_wizard inferno_dragon inferno_tower knight lava_hound lava_pup "
"little_prince lumberjack magic_archer mega_knight mega_minion mighty_miner miner "
"minion minipekka monk mortar mother_witch musketeer night_witch pekka "
"phoenix_egg phoenix_large phoenix_small prince princess ram_rider rascal_boy "
"rascal_girl royal_ghost royal_giant royal_guardian royal_hog royal_recruit "
"skeleton skeleton_dragon skeleton_king sparky spear_goblin tesla tombstone "
"valkyrie wall_breaker witch wizard x_bow zappy berserker boss_bandit "
"goblin_demolisher goblin_giant goblin_machine goblinstein goblinstein_doctor "
"rune_giant skeleton_barrel spirit_empress spirit_empress_mounted suspicious_bush bomb"
).split()

AIR = set("balloon baby_dragon lava_hound lava_pup minion mega_minion bat flying_machine "
"inferno_dragon electro_dragon skeleton_dragon phoenix_large phoenix_small spirit_empress_mounted".split())
TOWERS = [(2,4,24,26),(13,15,24,26),(2,4,5,7),(13,15,5,7),(7,10,27,30),(7,10,1,4)]

def _load():
    p = {}
    for fn in ("units_tiles.onnx","card_embedder.onnx","card_embeddings.npz","elixir_digits.onnx","tower_hp_digits.onnx"):
        lp = os.path.join(MDIR, fn)
        p[fn] = lp if os.path.exists(lp) else hf_hub_download(REPO, fn, local_dir=MDIR)
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 1
    opt.inter_op_num_threads = 1
    opt.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opt.add_session_config_entry("session.intra_op.allow_spinning", "0")
    opt.add_session_config_entry("session.inter_op.allow_spinning", "0")
    u = ort.InferenceSession(p["units_tiles.onnx"], opt, providers=["CPUExecutionProvider"])
    c = ort.InferenceSession(p["card_embedder.onnx"], opt, providers=["CPUExecutionProvider"])
    e = ort.InferenceSession(p["elixir_digits.onnx"], opt, providers=["CPUExecutionProvider"])
    t = ort.InferenceSession(p["tower_hp_digits.onnx"], opt, providers=["CPUExecutionProvider"])
    d = np.load(p["card_embeddings.npz"], allow_pickle=True)
    nm = [str(x) for x in d["names"].tolist()]
    vc = d["vectors"].astype(np.float32)
    vc /= (np.linalg.norm(vc, axis=1, keepdims=True) + 1e-8)
    return u, c, e, t, nm, vc

U_S, C_S, E_S, T_S, C_NM, C_VC = _load()
CACHE = {
    "hp": [2500, 2500], "hp_t": 0.0,
    "hand": ["blank"]*4, "h_sig": None,
    "nn_en": [], "nn_al": [], "nn_t": 0.0,
    "pending": None, "busy": False,
}
LOCK = threading.Lock()

def invalidate_hand():
    CACHE["h_sig"] = None

def ctc(probs):
    out = []
    for pr in probs:
        ids, cfs = pr.argmax(axis=1), pr.max(axis=1)
        res, sc, prev = [], [], 0
        for idx, cf in zip(ids, cfs):
            if idx and idx != prev:
                res.append(str(idx - 1)); sc.append(float(cf))
            prev = idx
        out.append(("".join(res), float(np.mean(sc)) if sc else 0.0))
    return out

def colored(crop):
    r, g, b = crop[:,:,0].astype(np.int16), crop[:,:,1].astype(np.int16), crop[:,:,2].astype(np.int16)
    return float(np.percentile(np.maximum(np.maximum(np.abs(r-g), np.abs(g-b)), np.abs(r-b)), 92)) > 34.0

def tile_pct(tx, ty, tall=True):
    px = int(round(np.clip(10.0 + (tx + 0.5) / 18.0 * 80.0, 10, 90)))
    py = int(round(np.clip((76.2 - (ty + 0.5) * 2.11) if tall else (77.5 - (ty + 0.5) * 2.05), 18, 76)))
    return px, py

def pct_to_tile(px, py, tall=True):
    tx = float(np.clip((px - 10.0) / 80.0 * 18.0 - 0.5, 0.0, 17.9))
    ty = float(np.clip(((76.2 - py) / 2.11 if tall else (77.5 - py) / 2.05) - 0.5, 0.0, 31.5))
    return tx, ty

def fast_bars(rgb, tall, enemy=True):
    """2ms live detector via Clash Royale crimson enemy HP bars & cyan/blue ally HP bars."""
    h, w = rgb.shape[:2]
    y1, y2 = int(h * 0.235), int(h * 0.685)
    x1, x2 = int(w * 0.06), int(w * 0.94)
    roi = rgb[y1:y2, x1:x2]
    r, g, b = roi[:,:,0].astype(np.int16), roi[:,:,1].astype(np.int16), roi[:,:,2].astype(np.int16)
    if enemy:
        mask = ((r >= 195) & (g <= 55) & (b <= 115) & ((r - g) >= 150)).astype(np.uint8)
    else:
        mask = ((b >= 205) & (r <= 70) & (g >= 135) & ((b - r) >= 145)).astype(np.uint8)
    if mask.sum() < 4:
        return []
    blobs = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 5)))
    n, _, stats, cents = cv2.connectedComponentsWithStats(blobs)
    out = []
    for i in range(1, n):
        bw, bh, area = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT], stats[i, cv2.CC_STAT_AREA]
        if area < 12 or bh > int(h * 0.045):
            continue
        cx, cy = (x1 + cents[i][0]) * 100.0 / w, (y1 + cents[i][1]) * 100.0 / h
        tx, ty = pct_to_tile(cx, cy, tall)
        # Exclude standing princess/king tower HP bars
        if any((x0-1.2)<=tx<=(x1t+1.2) and (y0-1.5)<=ty<=(y1t+1.8) for (x0,x1t,y0,y1t) in TOWERS):
            continue
        wf = bw / max(1.0, float(w))
        guess = "giant" if wf >= 0.085 else ("knight" if wf >= 0.052 else "skeleton")
        out.append({"u": guess, "x": round(tx, 1), "y": round(ty, 1), "c": 0.75})
    return out

def _run_nn_worker():
    try: os.nice(15)
    except Exception: pass
    while True:
        with LOCK:
            job = CACHE["pending"]
            CACHE["pending"] = None
            CACHE["busy"] = job is not None
        if job is None:
            time.sleep(0.12)
            continue
        rgb, tall = job
        try:
            h, w = rgb.shape[:2]
            src = rgb if tall else cv2.resize(rgb, (368, 652), interpolation=cv2.INTER_AREA)
            vw = (cv2.resize(rgb[int(h*0.06):int(h*0.745), int(w*0.022):int(w*0.978)], (352, 480), interpolation=cv2.INTER_AREA)
                  if tall else src[33:513, 8:360])
            pr, of = U_S.run(["tile_probs", "foot_offsets"], {"images": np.ascontiguousarray(vw[None])})
            pr, of = pr[0], of[0]
            al, en, kept = [], [], {}
            chs, rs, cs = np.nonzero(pr >= 0.45)
            for k in np.argsort(-pr[chs, rs, cs]):
                ch, r, c = int(chs[k]), int(rs[k]), int(cs[k])
                tx = float(np.clip((c + float(of[1, r, c])) / 2.0, 0.0, 17.9))
                ty = float(np.clip(31.5 - (r + float(of[0, r, c])) / 2.0, 0.0, 31.5))
                if ty < 1.3 or ty > 30.2: continue
                u = UNITS[ch // 2]
                if u not in AIR and any(x1<=tx<=x2 and y1<=ty<=y2 for (x1,x2,y1,y2) in TOWERS): continue
                pv = kept.setdefault(ch, [])
                if any((tx-px)**2 + (ty-py)**2 < 0.72 for (px, py) in pv): continue
                pv.append((tx, ty))
                (en if (ch % 2) else al).append({"u": u, "x": round(tx, 1), "y": round(ty, 1), "c": round(float(pr[ch,r,c]), 2)})
            now = time.time()
            if now - CACHE["hp_t"] >= 6.0:
                CACHE["hp_t"] = now
                tbs = ([rgb[int(h*0.16):int(h*0.205), int(w*0.16):int(w*0.35)], rgb[int(h*0.16):int(h*0.205), int(w*0.65):int(w*0.84)]]
                       if tall else [src[104:136, 65:129], src[104:136, 245:309]])
                tbat = np.stack([cv2.resize(tb, (80, 32)) for tb in tbs])
                for i, (tt, tc) in enumerate(ctc(T_S.run(["probs"], {"images": tbat})[0])):
                    if tt.isdigit() and 1 <= int(tt) <= 5000 and tc >= 0.75: CACHE["hp"][i] = int(tt)
            with LOCK:
                CACHE["nn_en"], CACHE["nn_al"], CACHE["nn_t"] = en, al, now
        except Exception:
            pass
        time.sleep(0.8)  # Yield CPU generously on 0.1 vCPU free tier!

threading.Thread(target=_run_nn_worker, daemon=True).start()

def parse(rgb):
    h, w = rgb.shape[:2]
    tall = (h / max(1, w)) > 1.92
    now = time.time()
    src = rgb if tall else cv2.resize(rgb, (368, 652), interpolation=cv2.INTER_AREA)

    # 1) Instant Elixir Bar (0.2ms)
    el_b, xs0, xs1 = 0, int(w*0.305), int(w*0.955)
    for ey in ([int(h*0.976),int(h*0.98),int(h*0.984)] if tall else [int(h*0.968),int(h*0.974),int(h*0.98)]):
        row = rgb[min(h-1, ey), xs0:xs1].astype(np.int32)
        idx = np.where((row[:,0]>155)&(row[:,2]>135)&(row[:,1]<145)&(row[:,0]+row[:,2]-2*row[:,1]>125))[0]
        if len(idx): el_b = max(el_b, min(10, int(np.ceil((idx[-1]+1)/((xs1-xs0)/10.0)))))

    el = el_b
    if el == 0:
        eb = rgb[int(h*0.962):int(h*0.996), int(w*0.255):int(w*0.325)] if tall else src[618:646, 100:132]
        et, ec = ctc(E_S.run(["probs"], {"images": cv2.resize(eb, (32, 32))[None]})[0])[0]
        if et.isdigit() and 0 <= int(et) <= 10 and ec >= 0.85:
            el = int(et)
        else:
            CACHE["h_sig"] = None
            return {"in_battle": False, "elixir": 0, "hand": ["blank"]*4, "ready": [False]*4,
                    "allies": [], "enemies": [], "enemy_hp": list(CACHE["hp"]), "tall": tall}

    # 2) Exact Per-Slot Hand Card Recognition (never returns stale card after 1-slot change!)
    if tall:
        cw, ch = int(w*0.165), int(h*0.088)
        boxes = [(int(w*cx-cw/2), int(h*0.905-ch/2), int(w*cx+cw/2), int(h*0.905+ch/2)) for cx in (0.312,0.5,0.688,0.875)]
    else:
        boxes = [(87+i*66, 546, 87+i*66+61, 622) for i in range(4)]
    crops = [src[max(0,y1):min(src.shape[0],y2), max(0,x1):min(src.shape[1],x2)] for (x1,y1,x2,y2) in boxes]
    rdy = [colored(c) for c in crops]
    sig = np.stack([cv2.resize(cv2.cvtColor(c, cv2.COLOR_RGB2GRAY), (12, 16)) for c in crops]).astype(np.int16)
    max_slot_diff = 999.0 if CACHE["h_sig"] is None else max(float(np.abs(sig[i] - CACHE["h_sig"][i]).mean()) for i in range(4))
    if max_slot_diff < 5.5 and all(x != "blank" for x in CACHE["hand"]):
        hand = list(CACHE["hand"])
    else:
        bat = np.stack([cv2.resize(c, (56, 72), interpolation=cv2.INTER_AREA) for c in crops])
        v = C_S.run(["embeddings"], {"images": bat})[0]
        v /= (np.linalg.norm(v, axis=1, keepdims=True) + 1e-8)
        sims = v @ C_VC.T
        hand, used = [], set()
        for i in range(4):
            pk = "blank"
            for idx in np.argsort(-sims[i])[:10]:
                nm = C_NM[idx].replace("_ev1", "")
                if nm == "blank" or nm not in used:
                    pk = nm
                    if nm != "blank": used.add(nm)
                    break
            hand.append(pk)
        CACHE["hand"], CACHE["h_sig"] = list(hand), sig

    # 3) Live 2ms enemy & ally HP bars + fuse with async neural 110-unit classes
    fast_en = fast_bars(rgb, tall, enemy=True)
    fast_al = fast_bars(rgb, tall, enemy=False)
    with LOCK:
        nn_fresh = (now - CACHE["nn_t"]) <= 8.0
        nn_en = list(CACHE["nn_en"]) if nn_fresh else []
        nn_al = list(CACHE["nn_al"]) if nn_fresh else []
        if not CACHE["busy"] and (len(fast_en) > 0 or (now - CACHE["nn_t"]) >= 4.0):
            CACHE["pending"] = (rgb.copy(), tall)

    enemies = []
    for fe in fast_en:
        best_u, best_d = fe["u"], 20.25
        for ne in nn_en:
            d2 = (fe["x"] - ne["x"])**2 + (fe["y"] - ne["y"])**2
            if d2 < best_d: best_d, best_u = d2, ne["u"]
        enemies.append({"u": best_u, "x": fe["x"], "y": fe["y"], "c": fe["c"]})
    for ne in nn_en:
        if (now - CACHE["nn_t"]) <= 4.0 and not any((ne["x"]-e["x"])**2 + (ne["y"]-e["y"])**2 < 9.0 for e in enemies):
            enemies.append(ne)

    allies = list(fast_al)
    for na in nn_al:
        if (now - CACHE["nn_t"]) <= 4.0 and not any((na["x"]-a["x"])**2 + (na["y"]-a["y"])**2 < 9.0 for a in allies):
            allies.append(na)

    return {"in_battle": True, "elixir": el, "hand": hand, "ready": rdy, "allies": allies, "enemies": enemies, "enemy_hp": list(CACHE["hp"]), "tall": tall}
# END
