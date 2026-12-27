#!/usr/bin/env python3
"""
Builds a vision-realistic pro training dataset by replaying real Ultimate Champion / Ranked matches
from FirstLight_CR's VanguardX101/IL_Replay parquet dataset through vegetableleaf/ClashAI's RoyaleSim
Rust physics engine!

Every extracted row uses ONLY 100% phone-vision-observable tensors matching Android VisionEngine v3.0:
  - unit_ids   [32]     int16  (0=pad, 1..122 canonical card/unit IDs matching CardDb.kt)
  - unit_feats [32, 8]  float32 [is_ally, is_enemy, x/18, y/32, vx/4, vy/4, is_air, cost/10]
  - hand_ids   [4]      int16  (the 4 cards currently in hand)
  - scalars    [18]     float32 [el/10, opp_el/10, t/180, is_2x, is_ot, afford(4), cost(4)/10, ally_hp(2), enemy_hp(2), dt_play/5]
  - y_play     scalar   int8   (1 = play now, 0 = wait)
  - y_slot     scalar   int8   (0..3 hand slot, -1 if wait)
  - y_cell     scalar   int16  (y_tile * 18 + x_tile in 0..575, -1 if wait)
  - is_hog     scalar   int8   (1 if Hog deck for balanced weighting)
"""
import json
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, "/tmp/ClashAI")
from pipeline import vocab as clash_vocab
from royalegym.rust_engine import RustEngine
import royalegym.protocol as P

MAX_UNITS = 32
N_SCALARS = 18

# Build canonical 1..122 vocabulary from /tmp/cards_stats.json (EXACT same keys as CardDb.kt!)
def load_canonical_vocab():
    stats = json.load(open("/tmp/cards_stats.json"))["cards"]
    base = {k: v for k, v in stats.items() if not v.get("evolution") and not v.get("hero")}
    names = ["<pad>"] + sorted(base.keys())
    name_to_id = {n: i for i, n in enumerate(names)}
    costs = np.zeros(len(names), dtype=np.float32)
    is_air = np.zeros(len(names), dtype=np.float32)
    for i, n in enumerate(names[1:], start=1):
        v = base[n]
        costs[i] = float(v.get("elixir") or 4)
        is_air[i] = 1.0 if str(v.get("movement") or "").lower() == "air" else 0.0
    return names, name_to_id, costs, is_air


def slug_to_canon(raw_key: str, name_to_id: dict) -> str:
    k = str(raw_key).split("-ev")[0].split("@")[0].replace("-", "_").lower().strip()
    if k in name_to_id:
        return k
    aliases = {
        "minipekka": "mini_pekka",
        "log": "the_log",
        "xbow": "x_bow",
        "hog": "hog_rider",
        "archer": "archers",
        "barbarian": "barbarians",
        "bat": "bats",
        "elite_barbarian": "elite_barbarians",
        "goblin": "goblins",
        "guard": "guards",
        "minion": "minions",
        "royal_hog": "royal_hogs",
        "royal_recruit": "royal_recruits",
        "skeleton": "skeletons",
        "skeleton_dragon": "skeleton_dragons",
        "spear_goblin": "spear_goblins",
        "wall_breaker": "wall_breakers",
        "zappy": "zappies",
    }
    k2 = aliases.get(k, k)
    return k2 if k2 in name_to_id else ""


# Worker globals initialized once per process
_W_ENG = None
_W_SUBTILE = 18000
_W_CANON_TO_SIM = {}
_W_SIM_TO_CANON_ID = {}
_W_NAME_TO_ID = {}
_W_COSTS = None
_W_IS_AIR = None


def _init_worker():
    global _W_ENG, _W_SUBTILE, _W_CANON_TO_SIM, _W_SIM_TO_CANON_ID, _W_NAME_TO_ID, _W_COSTS, _W_IS_AIR
    names, name_to_id, costs, is_air = load_canonical_vocab()
    _W_NAME_TO_ID = name_to_id
    _W_COSTS = costs
    _W_IS_AIR = is_air
    _W_ENG = RustEngine()
    _W_SUBTILE = _W_ENG.arena().subtile
    _W_CANON_TO_SIM = {}
    _W_SIM_TO_CANON_ID = {}
    for c in _W_ENG.cards():
        ek = clash_vocab.engine_key(c.name)
        if not ek:
            continue
        base_k = clash_vocab.base_key(ek)
        cn = slug_to_canon(base_k, name_to_id)
        if cn:
            _W_CANON_TO_SIM.setdefault(cn, c.card_id)
            _W_SIM_TO_CANON_ID[c.card_id] = name_to_id[cn]


def _extract_obs(st, side: int, prev_pos: dict, opp_el: float, last_play_tick: int):
    """Extract 100% phone-vision-observable tensors in `side`'s own coordinate frame (own King at y=0)."""
    p = st.players[side]
    opp = st.players[1 - side]
    sub = float(_W_SUBTILE)
    flip = (side == 1)

    # Units (exclude towers kind==2 or kind==3, exclude card_id < 0)
    unit_rows = []
    new_pos = {}
    for e in st.entities:
        if e.kind in (2, 3) or e.card_id < 0:
            continue
        cid = _W_SIM_TO_CANON_ID.get(e.card_id, 0)
        if cid <= 0:
            continue
        tx = float(e.x) / sub
        ty = float(e.y) / sub
        if flip:
            tx = 18.0 - tx
            ty = 32.0 - ty
        tx = float(np.clip(tx, 0.0, 17.99))
        ty = float(np.clip(ty, 0.0, 31.99))

        vx, vy = 0.0, 0.0
        if e.uid in prev_pos:
            px, py, pt = prev_pos[e.uid]
            dt = max(0.05, (st.tick - pt) * 0.05)
            if dt <= 1.2:
                vx = float(np.clip((tx - px) / dt, -4.5, 4.5))
                vy = float(np.clip((ty - py) / dt, -4.5, 4.5))
        new_pos[e.uid] = (tx, ty, st.tick)

        is_ally = 1.0 if e.team == side else 0.0
        is_enemy = 1.0 - is_ally
        dist_river = abs(ty - 16.0)
        unit_rows.append((
            dist_river,
            cid,
            (is_ally, is_enemy, tx / 18.0, ty / 32.0, vx / 4.0, vy / 4.0, _W_IS_AIR[cid], _W_COSTS[cid] / 10.0),
        ))

    unit_rows.sort(key=lambda r: r[0])
    u_ids = np.zeros(MAX_UNITS, dtype=np.int16)
    u_feats = np.zeros((MAX_UNITS, 8), dtype=np.float32)
    for i, (_, cid, ft) in enumerate(unit_rows[:MAX_UNITS]):
        u_ids[i] = cid
        u_feats[i] = ft

    hand_ids = np.zeros(4, dtype=np.int16)
    for i in range(min(4, len(p.hand))):
        hand_ids[i] = _W_SIM_TO_CANON_ID.get(p.hand[i], 0)

    el_int = float(int(p.elixir_milli // 1000))
    t_sec = st.tick * 0.05
    is_2x = 1.0 if t_sec >= 120.0 else 0.0
    is_ot = 1.0 if st.overtime else 0.0
    dt_play = min(5.0, max(0.0, (st.tick - last_play_tick) * 0.05)) / 5.0

    # Tower HPs: [0]=king, [1]=left princess, [2]=right princess (swap left/right when flipped)
    a_hp = p.tower_hp
    e_hp = opp.tower_hp
    al_l = float(a_hp[2] if flip else a_hp[1]) / 3052.0
    al_r = float(a_hp[1] if flip else a_hp[2]) / 3052.0
    en_l = float(e_hp[2] if flip else e_hp[1]) / 3052.0
    en_r = float(e_hp[1] if flip else e_hp[2]) / 3052.0

    sc = np.zeros(N_SCALARS, dtype=np.float32)
    sc[0] = el_int / 10.0
    sc[1] = float(np.clip(opp_el, 0.0, 10.0)) / 10.0
    sc[2] = min(300.0, t_sec) / 180.0
    sc[3] = is_2x
    sc[4] = is_ot
    for i in range(4):
        c = _W_COSTS[hand_ids[i]] if hand_ids[i] > 0 else 10.0
        sc[5 + i] = 1.0 if (hand_ids[i] > 0 and el_int >= c) else 0.0
        sc[9 + i] = c / 10.0
    sc[13] = float(np.clip(al_l, 0.0, 1.5))
    sc[14] = float(np.clip(al_r, 0.0, 1.5))
    sc[15] = float(np.clip(en_l, 0.0, 1.5))
    sc[16] = float(np.clip(en_r, 0.0, 1.5))
    sc[17] = dt_play

    return u_ids, u_feats, hand_ids, sc, new_pos


def _replay_batch(batch_items):
    out_u_ids, out_u_feats, out_hand, out_sc = [], [], [], []
    out_play, out_slot, out_cell, out_hog = [], [], [], []
    stats = {"matches": 0, "ok_plays": 0, "skip_plays": 0, "wait_rows": 0}
    rng = np.random.default_rng(os.getpid() + 1337)

    for tag, deck0_raw, deck1_raw, winner_side, is_hog0, is_hog1, events in batch_items:
        # Order each deck by first-seen card play so ShuffleMode.NONE matches actual hand!
        first_seen = [{}, {}]
        for ev_tick, side, ck, gx, gy in events:
            if ck not in first_seen[side]:
                first_seen[side][ck] = ev_tick

        sim_decks = []
        valid = True
        for side, d_raw in enumerate((deck0_raw, deck1_raw)):
            ordered = sorted(d_raw, key=lambda c: first_seen[side].get(c, 999999))
            sim_ids = []
            for c in ordered:
                sid = _W_CANON_TO_SIM.get(c)
                if sid is None:
                    valid = False
                    break
                sim_ids.append(sid)
            if not valid or len(sim_ids) != 8 or len(set(sim_ids)) != 8:
                valid = False
                break
            sim_decks.append(sim_ids)
        if not valid:
            continue

        try:
            _W_ENG.reset(hash(tag) & 0x7FFFFFFF, P.MatchSetup(decks=sim_decks, shuffle=P.ShuffleMode.NONE))
        except Exception:
            continue

        stats["matches"] += 1
        prev_pos = [{}, {}]
        last_play_tick = [0, 0]
        opp_el_est = [5.0, 5.0] # estimated elixir of opponent from side's perspective
        last_el_tick = 0

        # Group events by tick
        ev_idx = 0
        n_ev = len(events)
        cur_tick = 0
        max_tick = min(5600, events[-1][0] + 40) if events else 0

        # Sample wait states every ~18 ticks (~0.9s) when not playing
        next_wait_tick = 60

        while cur_tick <= max_tick:
            st = _W_ENG.state()
            if st.game_over:
                break

            # Update public opponent elixir estimates
            dt_s = (st.tick - last_el_tick) * 0.05
            if dt_s > 0:
                rate = (1.0 / 0.93) if (st.tick * 0.05 >= 180.0) else ((1.0 / 1.4) if (st.tick * 0.05 >= 120.0) else (1.0 / 2.8))
                opp_el_est[0] = min(10.0, opp_el_est[0] + dt_s * rate)
                opp_el_est[1] = min(10.0, opp_el_est[1] + dt_s * rate)
                last_el_tick = st.tick

            # Check if next event happens now
            step_cmds = []
            played_sides_now = set()
            while ev_idx < n_ev and events[ev_idx][0] <= cur_tick:
                ev_tick, side, ck, nx, ny = events[ev_idx]
                ev_idx += 1
                sim_cid = _W_CANON_TO_SIM.get(ck)
                if sim_cid is None:
                    continue
                hand = st.players[side].hand
                if sim_cid not in hand:
                    stats["skip_plays"] += 1
                    continue
                slot = hand.index(sim_cid)
                # Convert native_x (0..18000), native_y (0..32000) -> RoyaleSim subtiles (18x18000, 32x18000)
                sx = int(np.clip(nx, 0, 17999) * (_W_SUBTILE / 1000.0))
                sy = int(np.clip(ny, 0, 31999) * (_W_SUBTILE / 1000.0))

                # Extract observation BEFORE deploying!
                u_ids, u_feats, h_ids, sc, prev_pos[side] = _extract_obs(
                    st, side, prev_pos[side], opp_el_est[side], last_play_tick[side]
                )
                tx_tile = int(np.clip(nx / 1000.0, 0, 17))
                ty_tile = int(np.clip(ny / 1000.0, 0, 31))
                if side == 1:
                    tx_tile = 17 - tx_tile
                    ty_tile = 31 - ty_tile

                # Record training sample from winning side (or Hog side!) for high-quality pro demonstrations
                keep_side = (side == winner_side) or (is_hog0 if side == 0 else is_hog1)
                if keep_side and st.players[side].elixir_milli // 1000 >= _W_COSTS[h_ids[slot]] - 0.1:
                    out_u_ids.append(u_ids)
                    out_u_feats.append(u_feats)
                    out_hand.append(h_ids)
                    out_sc.append(sc)
                    out_play.append(1)
                    out_slot.append(slot)
                    out_cell.append(ty_tile * 18 + tx_tile)
                    out_hog.append(1 if (is_hog0 if side == 0 else is_hog1) else 0)
                    stats["ok_plays"] += 1

                step_cmds.append(P.DeployCommand(side, slot, sx, sy))
                played_sides_now.add(side)
                last_play_tick[side] = cur_tick
                # Deduct from the OTHER side's public estimate of our elixir
                cid_canon = _W_NAME_TO_ID.get(ck, 0)
                opp_el_est[1 - side] = max(0.0, opp_el_est[1 - side] - float(_W_COSTS[cid_canon]))

            # Sample balanced WAIT rows (when a side chose NOT to play at this tick)
            if cur_tick >= next_wait_tick:
                next_wait_tick = cur_tick + int(rng.integers(24, 46))
                for side in (0, 1):
                    if side in played_sides_now:
                        continue
                    keep_side = (side == winner_side) or (is_hog0 if side == 0 else is_hog1)
                    if not keep_side:
                        continue
                    # Don't record a wait row if they are about to play within 12 ticks (0.6s)
                    soon = False
                    for j in range(ev_idx, min(n_ev, ev_idx + 4)):
                        if events[j][0] - cur_tick > 12:
                            break
                        if events[j][1] == side:
                            soon = True
                            break
                    if soon:
                        continue
                    u_ids, u_feats, h_ids, sc, prev_pos[side] = _extract_obs(
                        st, side, prev_pos[side], opp_el_est[side], last_play_tick[side]
                    )
                    # Only keep wait rows where player has >= 2 elixir (trivial 0-1 elixir waits are obvious)
                    if sc[0] >= 0.2:
                        out_u_ids.append(u_ids)
                        out_u_feats.append(u_feats)
                        out_hand.append(h_ids)
                        out_sc.append(sc)
                        out_play.append(0)
                        out_slot.append(-1)
                        out_cell.append(-1)
                        out_hog.append(1 if (is_hog0 if side == 0 else is_hog1) else 0)
                        stats["wait_rows"] += 1

            # Step to next event or next wait tick (max 10 ticks per step for velocity freshness)
            next_target = min(
                events[ev_idx][0] if ev_idx < n_ev else max_tick + 1,
                next_wait_tick,
                cur_tick + 10,
            )
            step_dt = max(1, next_target - cur_tick)
            _W_ENG.step(step_cmds, step_dt)
            cur_tick += step_dt

    if not out_u_ids:
        return None, stats
    return (
        np.stack(out_u_ids),
        np.stack(out_u_feats),
        np.stack(out_hand),
        np.stack(out_sc),
        np.asarray(out_play, dtype=np.int8),
        np.asarray(out_slot, dtype=np.int8),
        np.asarray(out_cell, dtype=np.int16),
        np.asarray(out_hog, dtype=np.int8),
    ), stats


def main():
    t0 = time.time()
    names, name_to_id, _, _ = load_canonical_vocab()
    hog26_set = {"hog_rider", "musketeer", "cannon", "ice_golem", "ice_spirit", "skeletons", "fireball", "the_log"}

    print("Loading 4 Ranked pro shards from /tmp/il_replay/ ...")
    rep = pl.read_parquet("/tmp/il_replay/replays/part-*.parquet")
    rep = rep.filter((pl.col("game_mode") == "Ranked") & (pl.col("event_count") >= 25))

    hog26_rows, hog_rows, gen_rows = [], [], []
    for tag, pj, res in zip(rep["replay_tag"].to_list(), rep["payload_json"].to_list(), rep["result"].to_list()):
        b = json.loads(pj)["battle"]
        p0 = (b.get("team", {}).get("players") or [{}])[0]
        p1 = (b.get("opponent", {}).get("players") or [{}])[0]
        d0 = [slug_to_canon(c.get("card_key", ""), name_to_id) for c in (p0.get("deck") or [])]
        d1 = [slug_to_canon(c.get("card_key", ""), name_to_id) for c in (p1.get("deck") or [])]
        if len(d0) != 8 or len(d1) != 8 or "" in d0 or "" in d1:
            continue
        winner = 0 if res == "victory" else (1 if res == "defeat" else -1)
        if winner < 0:
            continue
        s0, s1 = set(d0), set(d1)
        is_h26 = hog26_set.issubset(s0) or hog26_set.issubset(s1)
        is_h0 = "hog_rider" in s0
        is_h1 = "hog_rider" in s1
        item = (tag, d0, d1, winner, is_h0, is_h1)
        if is_h26:
            hog26_rows.append(item)
        elif is_h0 or is_h1:
            hog_rows.append(item)
        else:
            gen_rows.append(item)

    selected = hog26_rows + hog_rows[:1200] + gen_rows[:800]
    selected_tags = {x[0] for x in selected}
    print(f"Selected {len(selected)} pro Ranked matches (Hog2.6={len(hog26_rows)}, Hog={min(1200, len(hog_rows))}, General={min(800, len(gen_rows))})")

    print("Filtering actions parquet...")
    act = (
        pl.scan_parquet("/tmp/il_replay/actions/part-*.parquet")
        .filter((pl.col("replay_tag").is_in(list(selected_tags))) & (pl.col("kind") == "play_card"))
        .select(["replay_tag", "replay_tick_20hz", "side", "card_key", "native_x", "native_y"])
        .collect()
    )
    ev_by_tag = {}
    for tag, tick, side_s, ck, nx, ny in zip(
        act["replay_tag"].to_list(),
        act["replay_tick_20hz"].to_list(),
        act["side"].to_list(),
        act["card_key"].to_list(),
        act["native_x"].to_list(),
        act["native_y"].to_list(),
    ):
        cn = slug_to_canon(ck, name_to_id)
        if not cn or nx is None or ny is None:
            continue
        ev_by_tag.setdefault(tag, []).append((int(tick), 0 if side_s == "team" else 1, cn, int(nx), int(ny)))

    jobs = []
    for tag, d0, d1, winner, is_h0, is_h1 in selected:
        evs = ev_by_tag.get(tag)
        if not evs or len(evs) < 15:
            continue
        evs.sort(key=lambda x: x[0])
        jobs.append((tag, d0, d1, winner, is_h0, is_h1, evs))

    # Split into 16 chunks across 4 CPU workers
    n_workers = min(4, os.cpu_count() or 2)
    chunks = [jobs[i::16] for i in range(16) if jobs[i::16]]
    print(f"Replaying {len(jobs)} matches in RoyaleSim across {n_workers} workers...")

    all_res = []
    tot_stats = {"matches": 0, "ok_plays": 0, "skip_plays": 0, "wait_rows": 0}
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) as ex:
        for data, st in ex.map(_replay_batch, chunks):
            for k in tot_stats:
                tot_stats[k] += st[k]
            if data is not None:
                all_res.append(data)

    u_ids = np.concatenate([x[0] for x in all_res], axis=0)
    u_feats = np.concatenate([x[1] for x in all_res], axis=0)
    hand = np.concatenate([x[2] for x in all_res], axis=0)
    sc = np.concatenate([x[3] for x in all_res], axis=0)
    y_play = np.concatenate([x[4] for x in all_res], axis=0)
    y_slot = np.concatenate([x[5] for x in all_res], axis=0)
    y_cell = np.concatenate([x[6] for x in all_res], axis=0)
    is_hog = np.concatenate([x[7] for x in all_res], axis=0)

    os.makedirs("/tmp/cr_train", exist_ok=True)
    out_path = "/tmp/cr_train/pro_dataset.npz"
    np.savez_compressed(
        out_path,
        unit_ids=u_ids,
        unit_feats=u_feats,
        hand_ids=hand,
        scalars=sc,
        y_play=y_play,
        y_slot=y_slot,
        y_cell=y_cell,
        is_hog=is_hog,
        vocab=np.array(names),
    )
    dt = time.time() - t0
    print(f"DONE in {dt:.1f}s! Stats={tot_stats}")
    print(f"Total rows={len(y_play)} (plays={(y_play==1).sum()}, waits={(y_play==0).sum()}, hog_rows={(is_hog==1).sum()}) -> {out_path} ({os.path.getsize(out_path)/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
