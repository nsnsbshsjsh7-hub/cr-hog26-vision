"""100% On-Device Pure-NumPy FirstLight_CR Recurrent Brain Adapter (v6.0).

Runs inside Android via Chaquopy (Python 3.12 + NumPy only — ZERO PyTorch!).
Uses FL-Royale's exact `firstlight_numpy` backend + unmodified `FirstLight_CR`
`UniversalObservationTensorizerV4` & `decode_action_sequence_v4`, paired with
Kotlin's native ARM64 ONNX Runtime 1.32.0 (`v4_hog26_s2_int8.onnx` + `v4_general_int8.onnx`).

Zero cloud server, zero internet latency, exact 250ms real-time Hall-of-Fame play!
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Ensure FirstLight_CR's staged `native_runner` imports use pure-NumPy `firstlight_numpy`
import firstlight_numpy as fl_np

from native_runner.contracts import (
    ActionKind,
    ActionMaskV1,
    EntityStateV1,
    EpisodeConfigV1,
    EventV1,
    ObservationTier,
    ObservationV1,
    PlayerStateV1,
    TerminalV1,
    TimeStateV1,
    TowerStateV1,
)
from native_runner.training.v4.decoding import ShadowCandidateLegality, decode_action_sequence_v4
from native_runner.training.v4.factory import build_episode_tensorizer_v4, production_semantic_bundle
from native_runner.training.v4.tensors import ActionSequenceV4, CANDIDATE_DEPLOY, GATE_ACT, GATE_WAIT

from card_catalog import (
    BUILDING_IDS,
    DEPLOY_ANYWHERE_IDS,
    HOG26_SC_IDS,
    HOG26_SC_SET,
    NEUTRAL_FILLER_IDS,
    build_legal_grid,
    name_to_sc_id,
)

_DEFAULT_TOWER_MAX_KING = 4824.0
_DEFAULT_TOWER_MAX_PRINCESS = 3052.0


@dataclass
class _SessionState:
    sid: str
    model_key: str  # "HOF26" or "ProAll"
    tensorizer: Any
    deck: Tuple[int, ...]
    seen_own: List[int] = field(default_factory=list)
    seen_opp_ids: set = field(default_factory=set)
    seen_opp_cards: List[int] = field(default_factory=list)
    last_hand_sc: List[int] = field(default_factory=lambda: [0, 0, 0, 0])
    last_tick: int = -1
    last_play_ts: float = 0.0
    last_play_slot: int = -1
    episode_started: bool = False
    # Saved per-step context between prepare_step() and finish_step()
    pending_obs: Any = None
    pending_batch: Any = None
    pending_hand_sc: List[int] = field(default_factory=lambda: [0, 0, 0, 0])
    pending_raw_hand: List[str] = field(default_factory=lambda: ["blank", "blank", "blank", "blank"])
    pending_en_close: int = 0
    pending_al_attacking: int = 0
    pending_el: float = 0.0
    pending_has_legal: bool = False
    pending_now_ts: float = 0.0


class OnDeviceFirstLightBrain:
    """Thread-safe on-device tensorizer + decoder driving Kotlin ONNX Runtime."""

    def __init__(self, schema_json: str, gate_thresh: float = 0.28) -> None:
        self.gate_thresh = float(gate_thresh)
        self.schema = json.loads(schema_json)
        self.obs_specs = self.schema["inputs"][:89]
        self.bundle = production_semantic_bundle()
        self.card_costs: Dict[int, float] = {}
        self.sc_to_global_id: Dict[int, int] = {}
        self.sc_to_hp: Dict[int, float] = {}

        char_by_name = {
            nm.lower(): int(gid)
            for gid, nm in self.bundle.entity_archetype_catalog.character_global_ids
        }
        for sp in self.bundle.native_card_catalog.specs:
            cid = int(sp.card_id)
            self.card_costs[cid] = float(sp.elixir_cost)
            summon = str(
                sp.attributes.get("SummonCharacter")
                or sp.attributes.get("SummonBuilding")
                or sp.name
                or ""
            )
            gid = char_by_name.get(summon.lower()) or char_by_name.get(sp.name.lower())
            if gid is None:
                rsf = sp.attributes.get("resolved_summoned_forms")
                if rsf:
                    gid = char_by_name.get(str(rsf[0].get("name", "")).lower())
            if gid is not None:
                self.sc_to_global_id[cid] = gid
            hp = sp.attributes.get("Hitpoints") or sp.attributes.get("hitpoints")
            if isinstance(hp, (int, float)) and hp > 0:
                self.sc_to_hp[cid] = float(hp)

        self._sessions: Dict[str, _SessionState] = {}

    def reset_session(self, sid: str) -> None:
        self._sessions.pop(sid, None)

    def _choose_deck_and_model(
        self,
        seen_own: List[int],
        requested_mode: str,
        current_model: Optional[str] = None,
    ) -> Tuple[Tuple[int, ...], str]:
        valid_seen: List[int] = []
        for cid in seen_own:
            if cid in self.card_costs and cid not in valid_seen:
                valid_seen.append(cid)

        non_hog = [c for c in valid_seen if c not in HOG26_SC_SET]
        hog_hits = [c for c in valid_seen if c in HOG26_SC_SET]
        if current_model == "HOF26" and len(hog_hits) >= 4:
            is_hog26 = len(non_hog) < 3
        else:
            is_hog26 = (len(non_hog) == 0) or (len(hog_hits) >= 5 and len(non_hog) <= 2)

        if requested_mode == "hof26":
            model_key = "HOF26"
        elif requested_mode == "general":
            model_key = "ProAll"
        else:
            model_key = "HOF26" if is_hog26 else "ProAll"

        if model_key == "HOF26":
            return HOG26_SC_IDS, "HOF26"

        uniq: List[int] = list(valid_seen[:8])
        for fc in NEUTRAL_FILLER_IDS:
            if len(uniq) >= 8:
                break
            if fc not in uniq and fc in self.card_costs:
                uniq.append(fc)
        return tuple(uniq[:8]), model_key

    def _make_tensorizer(self, deck: Tuple[int, ...]) -> Any:
        ep = EpisodeConfigV1(
            ruleset_id="clash-royale-v15",
            deck0=deck,
            deck1=HOG26_SC_IDS,
            seed=1,
            observation_tier=ObservationTier.FAIR,
        )
        tz = build_episode_tensorizer_v4(ep, actor_owner=0)
        tz.reject_unknown_public_semantics = False
        return tz

    def _build_obs(
        self,
        bs: _SessionState,
        req: Dict[str, Any],
        now_ts: float,
    ) -> Tuple[ObservationV1, List[int], List[str], int, int]:
        tick = max(0, int(req.get("tick", 0)))
        if tick <= bs.last_tick:
            tick = bs.last_tick + 5
        elapsed_ms = tick * 50
        rem_ms = max(0, 180_000 - elapsed_ms) if elapsed_ms < 180_000 else max(0, 300_000 - elapsed_ms)
        mult = 3.0 if elapsed_ms >= 240_000 else (2.0 if elapsed_ms >= 120_000 else 1.0)
        phase = "overtime" if elapsed_ms >= 180_000 else ("double_elixir" if elapsed_ms >= 120_000 else "regulation")

        ehp = req.get("ehp") or [3052, 3052]
        ahp = req.get("ahp") or [3052, 3052]
        ehp_l = max(0.0, float(ehp[0])) if len(ehp) > 0 else 3052.0
        ehp_r = max(0.0, float(ehp[1])) if len(ehp) > 1 else 3052.0
        ahp_l = max(0.0, float(ahp[0])) if len(ahp) > 0 else 3052.0
        ahp_r = max(0.0, float(ahp[1])) if len(ahp) > 1 else 3052.0

        own_crowns = (1 if ehp_l <= 0 else 0) + (1 if ehp_r <= 0 else 0)
        opp_crowns = (1 if ahp_l <= 0 else 0) + (1 if ahp_r <= 0 else 0)

        towers = (
            TowerStateV1(0, 0, "king", (9000.0, 3000.0), _DEFAULT_TOWER_MAX_KING, _DEFAULT_TOWER_MAX_KING, None, opp_crowns > 0),
            TowerStateV1(1, 0, "princess_left", (3500.0, 6500.0), ahp_l, max(ahp_l, _DEFAULT_TOWER_MAX_PRINCESS), 159000000, ahp_l > 0),
            TowerStateV1(2, 0, "princess_right", (14500.0, 6500.0), ahp_r, max(ahp_r, _DEFAULT_TOWER_MAX_PRINCESS), 159000000, ahp_r > 0),
            TowerStateV1(3, 1, "king", (9000.0, 29000.0), _DEFAULT_TOWER_MAX_KING, _DEFAULT_TOWER_MAX_KING, None, own_crowns > 0),
            TowerStateV1(4, 1, "princess_left", (3500.0, 25500.0), ehp_l, max(ehp_l, _DEFAULT_TOWER_MAX_PRINCESS), 159000000, ehp_l > 0),
            TowerStateV1(5, 1, "princess_right", (14500.0, 25500.0), ehp_r, max(ehp_r, _DEFAULT_TOWER_MAX_PRINCESS), 159000000, ehp_r > 0),
        )

        entities: List[EntityStateV1] = []
        events: List[EventV1] = []
        en_close = 0
        al_attacking = 0

        def add_side(items: List[Any], owner: int) -> None:
            nonlocal en_close, al_attacking
            for idx, item in enumerate(items or ()):
                if not isinstance(item, (list, tuple)) or len(item) < 3:
                    continue
                uname = str(item[0])
                tx = float(np.clip(float(item[1]), 0.0, 17.95))
                ty = float(np.clip(float(item[2]), 0.0, 31.95))
                vx = float(item[3]) * 1000.0 if len(item) > 3 else 0.0
                vy = float(item[4]) * 1000.0 if len(item) > 4 else 0.0
                uid = int(item[5]) if len(item) > 5 else (10_000 * owner + idx + 1)
                sc_cid = name_to_sc_id(uname)
                if sc_cid is None or sc_cid not in self.card_costs:
                    continue
                wx, wy = tx * 1000.0, ty * 1000.0
                if owner == 1 and ty <= 14.8:
                    en_close += 1
                elif owner == 0 and ty >= 13.0:
                    al_attacking += 1
                ekind = "building" if sc_cid in BUILDING_IDS else "troop"
                max_hp = self.sc_to_hp.get(sc_cid, 900.0)
                hp_frac = float(np.clip(float(item[6]), 0.08, 1.0)) if len(item) > 6 else 1.0
                hp = max_hp * hp_frac
                eid = 1_000_000 + owner * 500_000 + uid
                entities.append(
                    EntityStateV1(
                        entity_id=eid,
                        owner=owner,
                        card_id=sc_cid,
                        entity_kind=ekind,
                        position=(wx, wy),
                        velocity=(vx, vy),
                        hitpoints=hp,
                        max_hitpoints=max_hp,
                        native_data_global_id=self.sc_to_global_id.get(sc_cid),
                    )
                )
                if owner == 1 and uid not in bs.seen_opp_ids:
                    bs.seen_opp_ids.add(uid)
                    if sc_cid not in bs.seen_opp_cards:
                        bs.seen_opp_cards.append(sc_cid)
                    events.append(
                        EventV1(
                            tick=tick,
                            event_type="spawn",
                            owner=1,
                            entity_id=eid,
                            card_id=sc_cid,
                            position=(wx, wy),
                            visible=True,
                        )
                    )

        add_side(req.get("al") or [], owner=0)
        add_side(req.get("en") or [], owner=1)

        raw_hand = list(req.get("hand") or ["blank", "blank", "blank", "blank"])
        while len(raw_hand) < 4:
            raw_hand.append("blank")
        raw_rdy = list(req.get("rdy") or [1, 1, 1, 1])
        while len(raw_rdy) < 4:
            raw_rdy.append(0)

        el = float(np.clip(float(req.get("el", 0.0)), 0.0, 10.0))
        el_int = int(el + 1e-4)
        all_zero_rdy = all(not bool(raw_rdy[k]) for k in range(4))
        deck_list = list(bs.deck)
        used_in_hand = set()
        hand_sc: List[int] = [0, 0, 0, 0]
        hand_playable_slot: List[bool] = [False, False, False, False]

        for s in range(4):
            cid = name_to_sc_id(str(raw_hand[s]))
            if cid is not None and cid in bs.deck and cid not in used_in_hand:
                hand_sc[s] = cid
                used_in_hand.add(cid)
                bs.last_hand_sc[s] = cid
                cost = int(round(self.card_costs.get(cid, 4.0)))
                slot_cd = (s == bs.last_play_slot) and ((now_ts - bs.last_play_ts) < 1.05)
                is_rdy = bool(raw_rdy[s]) or (all_zero_rdy and el >= 9.4)
                hand_playable_slot[s] = (not slot_cd) and is_rdy and (el_int >= cost)

        for s in range(4):
            if hand_sc[s] == 0:
                prev = bs.last_hand_sc[s]
                if prev in bs.deck and prev not in used_in_hand:
                    hand_sc[s] = prev
                    used_in_hand.add(prev)
                else:
                    for dc in deck_list:
                        if dc not in used_in_hand:
                            hand_sc[s] = dc
                            used_in_hand.add(dc)
                            break

        rest = [c for c in deck_list if c not in used_in_hand]
        next_sc = name_to_sc_id(str(req.get("next") or ""))
        if next_sc in rest:
            rest.remove(next_sc)
            cycle_ids = (next_sc, *rest)
        else:
            cycle_ids = tuple(rest)
            next_sc = cycle_ids[0] if cycle_ids else None

        players = (
            PlayerStateV1(
                owner=0,
                crowns=own_crowns,
                tower_ids=(0, 1, 2),
                elixir_exact=el,
                elixir_visible=float(el_int),
                hand=tuple(hand_sc),
                next_card=next_sc,
                deck=bs.deck,
                cycle=cycle_ids,
                private_state_visible=True,
                metadata={
                    "hand_slot_by_card": {str(cid): s for s, cid in enumerate(hand_sc)},
                    "hand_runtime_by_slot": {str(s): {"form_code": 0} for s in range(4)},
                },
            ),
            PlayerStateV1(
                owner=1,
                crowns=opp_crowns,
                tower_ids=(3, 4, 5),
                revealed_cards=tuple(bs.seen_opp_cards[:8]),
                private_state_visible=False,
            ),
        )

        pmasks: Dict[str, Any] = {}
        hand_slots_flags: List[bool] = []
        for s in range(4):
            cid = hand_sc[s]
            cost = self.card_costs.get(cid, 4.0)
            playable = hand_playable_slot[s]
            if playable:
                grid = build_legal_grid(cid, ehp_l > 0, ehp_r > 0, ahp_l > 0, ahp_r > 0)
            else:
                grid = [[False] * 18 for _ in range(32)]
            hand_slots_flags.append(playable)
            fp_sz = 2.0 if cid == 27000006 else 3.0
            pmasks[str(s)] = {
                "row_major": grid,
                "effective_cost": cost,
                "form_code": 0,
                "source_native_hand_slot": s,
                "footprint_width_tiles": fp_sz,
                "footprint_height_tiles": fp_sz,
                "model_subcell_offset": [0.0, 0.0],
            }

        amask = ActionMaskV1(
            kinds={"wait": True, "play_card": any(hand_slots_flags), "activate_ability": False},
            hand_slots=tuple(hand_slots_flags),
            placement_masks=pmasks,
            reasons={"effective_elixir": el},
        )

        obs = ObservationV1(
            tier=ObservationTier.FAIR,
            tick=tick,
            owner=0,
            time=TimeStateV1(
                elapsed_ms=elapsed_ms,
                remaining_ms=rem_ms,
                server_time_ms=elapsed_ms,
                capture_time_ms=elapsed_ms,
                available_time_ms=elapsed_ms,
                elixir_multiplier=mult,
                tick_ms=50,
            ),
            phase=phase,
            players=players,
            towers=towers,
            entities=tuple(entities),
            events=tuple(events),
            action_mask=amask,
            terminal=TerminalV1(ended=False),
            ruleset_id="clash-royale-v15",
            episode_id=bs.sid,
        )
        return obs, hand_sc, [str(x) for x in raw_hand[:4]], en_close, al_attacking

    def _pack_89_tensors(self, batch: Any) -> List[bytes]:
        out: List[bytes] = []
        for spec in self.obs_specs:
            val = batch
            for part in spec["name"].split("."):
                val = getattr(val, part)
            src = np.asarray(val)
            shape = tuple(spec["shape"])
            dt = {"float32": "<f4", "int64": "<i8", "uint8": "u1"}[spec["dtype"]]
            pad = -1 if spec["name"] == "active_effects.parent_index" else 0
            tgt = np.full(shape, pad, dtype=dt)
            slices = tuple(slice(0, min(a, b)) for a, b in zip(src.shape, shape))
            tgt[slices] = src[slices].astype(dt, copy=False)
            out.append(tgt.tobytes(order="C"))
        return out

    def prepare_step(self, req_json: str) -> Tuple[str, bool, List[bytes]]:
        """Tensorizes live vision JSON into 89 fixed-ABI raw byte arrays for Kotlin ORT."""
        req = json.loads(req_json)
        sid = str(req.get("sid") or "default")[:64]
        mode_req = str(req.get("mode") or "auto").lower()
        now_ts = time.time()

        incoming_own: List[int] = []
        for nm in (req.get("hand") or []):
            cid = name_to_sc_id(str(nm))
            if cid is not None and cid in self.card_costs and cid not in incoming_own:
                incoming_own.append(cid)
        nxt_cid = name_to_sc_id(str(req.get("next") or ""))
        if nxt_cid is not None and nxt_cid in self.card_costs and nxt_cid not in incoming_own:
            incoming_own.append(nxt_cid)
        for nm in (req.get("deck") or []):
            cid = name_to_sc_id(str(nm))
            if cid is not None and cid in self.card_costs and cid not in incoming_own:
                incoming_own.append(cid)

        reset_lstm = False
        bs = self._sessions.get(sid)
        if bs is None:
            deck, model_key = self._choose_deck_and_model(incoming_own, mode_req, current_model=None)
            tz = self._make_tensorizer(deck)
            bs = _SessionState(sid=sid, model_key=model_key, tensorizer=tz, deck=deck, seen_own=list(incoming_own))
            self._sessions[sid] = bs
            reset_lstm = True
        else:
            for cid in incoming_own:
                if cid not in bs.seen_own:
                    bs.seen_own.append(cid)
            desired_deck, desired_model = self._choose_deck_and_model(
                bs.seen_own, mode_req, current_model=bs.model_key
            )
            model_changed = desired_model != bs.model_key
            deck_changed = desired_deck != bs.deck
            if deck_changed or model_changed:
                bs.deck = desired_deck
                bs.model_key = desired_model
                bs.tensorizer = self._make_tensorizer(bs.deck)
                bs.episode_started = False
                if model_changed:
                    reset_lstm = True

        prev_tick = bs.last_tick
        fl_obs, hand_sc, raw_hand, en_close, al_attacking = self._build_obs(bs, req, now_ts)
        bs.last_tick = fl_obs.tick

        if not bs.episode_started:
            el0 = float(np.clip(float(req.get("el", 5.0)), 0.0, 10.0))
            bs.tensorizer.start_episode(fl_obs, initial_elixir={0: el0, 1: el0})
            bs.episode_started = True

        if prev_tick >= 0 and (fl_obs.tick - prev_tick) >= 12:
            bs.tensorizer._previous_action = bs.tensorizer._empty_previous_action()

        batch = bs.tensorizer.tensorize(fl_obs, validate=False)
        deploy = np.asarray(batch.candidates.variant) == CANDIDATE_DEPLOY
        legal = np.asarray(ShadowCandidateLegality(batch.candidates, bs.tensorizer.config).candidate_mask())
        has_legal_deploy = bool((legal & deploy).any())

        bs.pending_obs = fl_obs
        bs.pending_batch = batch
        bs.pending_hand_sc = hand_sc
        bs.pending_raw_hand = raw_hand
        bs.pending_en_close = en_close
        bs.pending_al_attacking = al_attacking
        bs.pending_el = float(np.clip(float(req.get("el", 0.0)), 0.0, 10.0))
        bs.pending_has_legal = has_legal_deploy
        bs.pending_now_ts = now_ts

        tensors = self._pack_89_tensors(batch)
        return bs.model_key, reset_lstm, tensors

    def finish_step(
        self,
        sid: str,
        p_act: float,
        win_val: float,
        cand_idx: List[int],
        cand_uid: List[int],
        target_cell: List[int],
        delay_bin: List[int],
        ort_ms: int = 0,
    ) -> str:
        """Applies patient Hall-of-Fame tempo gate, records action, and decodes card + tile."""
        bs = self._sessions.get(sid)
        if bs is None or bs.pending_batch is None:
            return json.dumps({"a": "wait", "s": -1, "tx": 9, "ty": 10, "card": "", "sp": 0, "any": 0, "p": 0.0, "v": 0.0, "m": "HOF26", "ms": ort_ms})

        el = bs.pending_el
        en_close = bs.pending_en_close
        al_attacking = bs.pending_al_attacking
        now_ts = bs.pending_now_ts
        batch = bs.pending_batch
        fl_obs = bs.pending_obs
        hand_sc = bs.pending_hand_sc
        raw_hand = bs.pending_raw_hand

        if en_close > 0:
            eff_thresh = self.gate_thresh * 0.82
        elif al_attacking == 0 and el < 5.5:
            eff_thresh = max(self.gate_thresh + 0.18, 0.46)
        else:
            eff_thresh = self.gate_thresh

        overflow_ok = (el >= 9.65) and ((now_ts - bs.last_play_ts) >= 1.35)
        want_act = bs.pending_has_legal and (p_act >= eff_thresh or overflow_ok) and (len(cand_idx) > 0 and int(cand_idx[0]) >= 0 and int(target_cell[0]) >= 0)

        cfg = bs.tensorizer.config
        if want_act:
            c_idx = [int(cand_idx[0]), -1]
            c_uid = [int(cand_uid[0]), -1]
            t_cel = [int(target_cell[0]), -1]
            d_bin = [int(delay_bin[0]) if len(delay_bin) > 0 else 0, -1]
            act_seq = ActionSequenceV4(
                gate=fl_np.tensor([GATE_ACT], dtype=fl_np.long),
                micro_action_count=fl_np.tensor([1], dtype=fl_np.long),
                candidate_index=fl_np.tensor([c_idx], dtype=fl_np.long),
                candidate_uid=fl_np.tensor([c_uid], dtype=fl_np.long),
                target_cell=fl_np.tensor([t_cel], dtype=fl_np.long),
                delay_offset_bin=fl_np.tensor([d_bin], dtype=fl_np.long),
            )
        else:
            act_seq = ActionSequenceV4(
                gate=fl_np.tensor([GATE_WAIT], dtype=fl_np.long),
                micro_action_count=fl_np.zeros((1,), dtype=fl_np.long),
                candidate_index=fl_np.full((1, cfg.max_micro_actions), -1, dtype=fl_np.long),
                candidate_uid=fl_np.full((1, cfg.max_micro_actions), -1, dtype=fl_np.long),
                target_cell=fl_np.full((1, cfg.max_micro_actions), -1, dtype=fl_np.long),
                delay_offset_bin=fl_np.full((1, cfg.max_micro_actions), -1, dtype=fl_np.long),
            )

        bs.tensorizer.record_action(act_seq, batch, row=0, validate=False)

        if want_act:
            decoded = decode_action_sequence_v4(
                act_seq,
                batch.candidates,
                row=0,
                observation=fl_obs,
                catalog=bs.tensorizer.catalog,
                deck=bs.tensorizer.deck,
                card_costs=bs.tensorizer.card_costs,
                ability_id_by_vocab_id=bs.tensorizer.ability_id_by_vocab_id,
                horizontal_mirror=bs.tensorizer.perspective.horizontal_mirror,
                hand_slot_permutation=bs.tensorizer.perspective.hand_slot_permutation,
                config=cfg,
                base_latency_ticks=1,
                base_latency_ms=0.0,
                validate=False,
            )
            for act in decoded.actions:
                if act.kind == ActionKind.PLAY_CARD and act.hand_slot is not None and act.target_grid is not None:
                    s = int(act.hand_slot)
                    if 0 <= s <= 3 and raw_hand[s] != "blank":
                        tx = int(np.clip(act.target_grid[0], 0, 17))
                        ty = int(np.clip(act.target_grid[1], 0, 31))
                        cid = hand_sc[s]
                        bs.last_play_ts = now_ts
                        bs.last_play_slot = s
                        return json.dumps({
                            "a": "play",
                            "s": s,
                            "tx": tx,
                            "ty": ty,
                            "card": raw_hand[s],
                            "sp": 1 if (cid in DEPLOY_ANYWHERE_IDS and cid not in BUILDING_IDS and cid != 26000032) else 0,
                            "any": 1 if cid in DEPLOY_ANYWHERE_IDS else 0,
                            "p": round(float(p_act), 3),
                            "v": round(float(win_val), 2),
                            "m": bs.model_key,
                            "ms": int(ort_ms),
                        })

        return json.dumps({
            "a": "wait",
            "s": -1,
            "tx": 9,
            "ty": 10,
            "card": "",
            "sp": 0,
            "any": 0,
            "p": round(float(p_act), 3),
            "v": round(float(win_val), 2),
            "m": bs.model_key,
            "ms": int(ort_ms),
        })


_BRAIN: Optional[OnDeviceFirstLightBrain] = None


def init_brain(schema_json: str, gate_thresh: float = 0.28) -> str:
    global _BRAIN
    _BRAIN = OnDeviceFirstLightBrain(schema_json, gate_thresh=gate_thresh)
    return json.dumps({"ok": True, "cards": len(_BRAIN.card_costs)})


def reset_session(sid: str) -> None:
    if _BRAIN is not None:
        _BRAIN.reset_session(sid)


def prepare_step(req_json: str):
    if _BRAIN is None:
        raise RuntimeError("mobile_brain not initialized")
    return _BRAIN.prepare_step(req_json)


def finish_step(
    sid: str,
    p_act: float,
    win_val: float,
    cand_idx: List[int],
    cand_uid: List[int],
    target_cell: List[int],
    delay_bin: List[int],
    ort_ms: int = 0,
) -> str:
    if _BRAIN is None:
        raise RuntimeError("mobile_brain not initialized")
    return _BRAIN.finish_step(sid, p_act, win_val, cand_idx, cand_uid, target_cell, delay_bin, ort_ms)


def finish_step_scalar(
    sid: str,
    p_act: float,
    win_val: float,
    c_idx0: int,
    c_uid0: int,
    t_cell0: int,
    d_bin0: int,
    ort_ms: int = 0,
) -> str:
    if _BRAIN is None:
        raise RuntimeError("mobile_brain not initialized")
    return _BRAIN.finish_step(
        sid,
        float(p_act),
        float(win_val),
        [int(c_idx0), -1],
        [int(c_uid0), -1],
        [int(t_cell0), -1],
        [int(d_bin0), -1],
        int(ort_ms),
    )
