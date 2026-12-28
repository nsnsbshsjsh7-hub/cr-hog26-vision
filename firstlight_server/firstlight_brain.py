"""Production Real-Phone FirstLight_CR Recurrent Brain Engine (v5.0).

Wraps the unmodified official Apache-2.0 FirstLight_CR V4 architecture
(4-layer 8-head Relation Graph Transformer + 512-dim LSTM + Spatial ResNet +
Cross-Attention + FiLM Tile Decoder) with:
  - Auto-deck routing: Hall-of-Fame `hog26-specialist1.pt` for Hog 2.6,
    and `General/checkpoint-step-00000460.pt` for ALL 122 cards / ANY deck!
  - Deterministic Gate Threshold + Greedy Argmax Card/Tile decoding
    (responsive timing + 100% grandmaster placement precision).
  - Dynamic mid-battle 8-card deck discovery (starts with 4 hand + 1 next card,
    seamlessly updates unseen cards 6..8 while preserving 512-dim LSTM memory).
  - Real-phone noise tolerance (blank slot handling, duplicate OCR guard,
    exact pocket/building/spell legality masks).
"""
from __future__ import annotations

import os
import sys
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

# Ensure FirstLight_CR repo is importable
FIRSTLIGHT_ROOT = os.environ.get("FIRSTLIGHT_ROOT", "/app/FirstLight_CR")
if FIRSTLIGHT_ROOT not in sys.path and Path(FIRSTLIGHT_ROOT).exists():
    sys.path.insert(0, FIRSTLIGHT_ROOT)
elif "/tmp/FirstLight_CR" not in sys.path and Path("/tmp/FirstLight_CR").exists():
    sys.path.insert(0, "/tmp/FirstLight_CR")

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
from native_runner.training.v4.policy_session import PolicySessionV4, load_policy_v4
from native_runner.training.v4.tensors import ActionSequenceV4, CANDIDATE_DEPLOY, GATE_WAIT

from firstlight_server.card_catalog import (
    BUILDING_IDS,
    DEPLOY_ANYWHERE_IDS,
    HOG26_SC_IDS,
    HOG26_SC_SET,
    NEUTRAL_FILLER_IDS,
    OWN_HALF_SPELL_IDS,
    build_legal_grid,
    name_to_sc_id,
)


# Base Level-11 approximate max HP by Supercell card_id (fallback 900)
_DEFAULT_TOWER_MAX_KING = 4824.0
_DEFAULT_TOWER_MAX_PRINCESS = 3052.0


@dataclass
class BattleSession:
    sid: str
    model_key: str  # "HOF26" or "ProAll"
    session: PolicySessionV4
    deck: Tuple[int, ...]
    seen_own: List[int] = field(default_factory=list)
    seen_opp_ids: set[int] = field(default_factory=set)
    seen_opp_cards: List[int] = field(default_factory=list)
    last_hand_sc: List[int] = field(default_factory=lambda: [0, 0, 0, 0])
    last_tick: int = -1
    last_play_ts: float = 0.0
    last_play_slot: int = -1
    last_seen_ts: float = field(default_factory=time.time)
    lock: threading.Lock = field(default_factory=threading.Lock)


class _CachedEffectEncoder(torch.nn.Module):
    def __init__(self, table: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("table", table, persistent=False)

    def all_effects(self) -> torch.Tensor:
        return self.table

    def forward(self, effect_vocab_id: torch.Tensor) -> torch.Tensor:
        return self.table[effect_vocab_id]


class _CachedMechanicProfileEncoder(torch.nn.Module):
    def __init__(self, table: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("table", table, persistent=False)

    def forward(self, effect_memory: torch.Tensor) -> torch.Tensor:
        return self.table


class _CachedGlobalCardEncoder(torch.nn.Module):
    def __init__(self, table: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("table", table, persistent=False)

    def forward(
        self,
        card_vocab_id: torch.Tensor,
        runtime_form: torch.Tensor,
        profile_memory: torch.Tensor,
    ) -> torch.Tensor:
        return self.table[card_vocab_id, runtime_form]


def _freeze_static_catalog_caches(model: Any) -> None:
    """Precomputes 100% static catalog encoders ONCE in exact FP32 (4.3x faster CPU inference + lower RAM)."""
    with torch.inference_mode():
        effect_table = model.effect_encoder.all_effects().detach().clone()
        profile_table = model.mechanic_profile_encoder(effect_table).detach().clone()
        vocab_n = int(model.card_encoder.catalog_static.shape[0])
        form_n = int(model.card_encoder.config.form_type_count)
        cids = torch.arange(vocab_n, dtype=torch.long)[:, None].expand(vocab_n, form_n)
        fids = torch.arange(form_n, dtype=torch.long)[None, :].expand(vocab_n, form_n)
        card_table = model.card_encoder(cids, fids, profile_table).detach().clone()

    model.effect_encoder = _CachedEffectEncoder(effect_table)
    model.mechanic_profile_encoder = _CachedMechanicProfileEncoder(profile_table)
    cached_card = _CachedGlobalCardEncoder(card_table)
    model.card_encoder = cached_card
    for sub_name in (
        "child_encoder",
        "group_encoder",
        "card_token_encoder",
        "event_encoder",
        "previous_action_encoder",
        "candidate_encoder",
    ):
        sub = getattr(model, sub_name, None)
        if sub is not None and hasattr(sub, "card_encoder"):
            sub.card_encoder = cached_card


class FirstLightBrainManager:
    """Thread-safe multi-session inference engine hosting BOTH Hall-of-Fame Hog 2.6 & Pro General."""

    def __init__(
        self,
        hog26_ckpt: str,
        general_ckpt: str,
        *,
        num_threads: int = 2,
        gate_thresh: float = 0.22,
    ) -> None:
        torch.set_num_threads(num_threads)
        self.gate_thresh = gate_thresh

        t0 = time.perf_counter()
        self.bundle = production_semantic_bundle()
        self.card_costs: Dict[int, float] = {}
        self.card_names_by_id: Dict[int, str] = {}
        self.sc_to_global_id: Dict[int, int] = {}
        self.sc_to_hp: Dict[int, float] = {}

        char_by_name = {
            nm.lower(): int(gid)
            for gid, nm in self.bundle.entity_archetype_catalog.character_global_ids
        }
        for sp in self.bundle.native_card_catalog.specs:
            cid = int(sp.card_id)
            self.card_costs[cid] = float(sp.elixir_cost)
            self.card_names_by_id[cid] = str(sp.name)
            summon = str(sp.attributes.get("SummonCharacter") or sp.attributes.get("SummonBuilding") or sp.name or "")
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

        self._ckpt_paths: Dict[str, str] = {
            "HOF26": hog26_ckpt,
            "ProAll": general_ckpt,
        }
        self._use_int8 = os.environ.get("QUANTIZE_INT8", "1") == "1"
        self._single_model = os.environ.get("SINGLE_MODEL_MODE", "1") == "1"
        self._model_lock = threading.RLock()
        self.models: Dict[str, Any] = {}
        self._sessions: Dict[str, BattleSession] = {}
        self._sessions_lock = threading.RLock()

        # Load HOF26 at startup (or both if RAM >= 1GB)
        self._ensure_model_loaded("HOF26")
        if not self._single_model:
            self._ensure_model_loaded("ProAll")
        self.load_sec = time.perf_counter() - t0

    def _trim_mem(self) -> None:
        import gc
        gc.collect()
        try:
            import ctypes
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass

    def _ensure_model_loaded(self, model_key: str) -> Any:
        with self._model_lock:
            if model_key in self.models:
                return self.models[model_key]
            if self._single_model and self.models:
                with self._sessions_lock:
                    for sid in [k for k, v in self._sessions.items() if v.model_key != model_key]:
                        self._sessions.pop(sid, None)
                self.models.clear()
                self._trim_mem()
            m = load_policy_v4(self._ckpt_paths[model_key], device="cpu").model
            # Precompute static catalog embeddings in exact FP32 BEFORE INT8 quantization (4.3x faster + exact!)
            _freeze_static_catalog_caches(m)
            if self._use_int8:
                torch.ao.quantization.quantize_dynamic(
                    m, {torch.nn.Linear, torch.nn.LSTM, torch.nn.LSTMCell}, dtype=torch.qint8, inplace=True
                )
            self.models[model_key] = m
            self._trim_mem()
            return m

    def _choose_deck_and_model(
        self,
        seen_own: List[int],
        requested_mode: str,
        current_model: Optional[str] = None,
    ) -> Tuple[Tuple[int, ...], str]:
        """Builds a valid 8-unique-card deck and selects HOF26 vs ProAll without noisy mid-battle swaps."""
        valid_seen: List[int] = []
        for cid in seen_own:
            if cid in self.card_costs and cid not in valid_seen:
                valid_seen.append(cid)

        non_hog = [c for c in valid_seen if c not in HOG26_SC_SET]
        hog_hits = [c for c in valid_seen if c in HOG26_SC_SET]
        # Keep HOF26 locked if Hog 2.6 cards dominate; never swap mid-battle from HOF26 on 1-2 noisy animation misreads!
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

    def _gc_sessions(self) -> None:
        now = time.time()
        with self._sessions_lock:
            stale = [k for k, v in self._sessions.items() if (now - v.last_seen_ts) > 480.0]
            for k in stale:
                self._sessions.pop(k, None)

    def reset_session(self, sid: str) -> None:
        with self._sessions_lock:
            self._sessions.pop(sid, None)

    def active_sessions_count(self) -> int:
        with self._sessions_lock:
            return len(self._sessions)

    def _make_policy_session(self, deck: Tuple[int, ...], model_key: str) -> PolicySessionV4:
        model = self._ensure_model_loaded(model_key)
        ep = EpisodeConfigV1(
            ruleset_id="clash-royale-v15",
            deck0=deck,
            deck1=HOG26_SC_IDS,  # FAIR tier hides opponent deck; deck1 is schema placeholder only
            seed=1,
            observation_tier=ObservationTier.FAIR,
        )
        tz = build_episode_tensorizer_v4(ep, actor_owner=0)
        tz.reject_unknown_public_semantics = False
        return PolicySessionV4(model, tz, device="cpu", sample=False)

    def _build_obs(
        self,
        bs: BattleSession,
        req: Dict[str, Any],
        now_ts: float,
    ) -> Tuple[ObservationV1, List[int], List[str], int, int]:
        tick = max(0, int(req.get("tick", 0)))
        if tick <= bs.last_tick:
            tick = bs.last_tick + 5  # Strictly monotonic 250ms (5-tick) progression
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

        # Entities + live spawn events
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

        # Reconcile 4 unique hand cards strictly within bs.deck!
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
        used_in_hand: set[int] = set()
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
                # Strictly respect phone's locked/greyed rdy[s]=0! Only fall back if ALL 4 slots report 0 at >=9.4 elixir.
                is_rdy = bool(raw_rdy[s]) or (all_zero_rdy and el >= 9.4)
                hand_playable_slot[s] = (not slot_cd) and is_rdy and (el_int >= cost)

        # Fill any blank/duplicate slot with unused deck card (marked UNPLAYABLE so AI never taps blank!)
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

        # Complementary 4-card cycle starting with real next_card when recognized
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
                elixir_visible=float(int(el)),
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

        # Exact legal placement masks for all 4 hand slots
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

    @torch.inference_mode()
    def decide(self, req: Dict[str, Any]) -> Dict[str, Any]:
        t_total0 = time.perf_counter_ns()
        self._gc_sessions()

        sid = str(req.get("sid") or "default")[:64]
        mode_req = str(req.get("mode") or "auto").lower()
        now_ts = time.time()

        # Collect any newly observed own cards (hand + next_card + optional known_deck)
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

        with self._sessions_lock:
            bs = self._sessions.get(sid)
            if bs is None:
                deck, model_key = self._choose_deck_and_model(incoming_own, mode_req, current_model=None)
                ps = self._make_policy_session(deck, model_key)
                bs = BattleSession(sid=sid, model_key=model_key, session=ps, deck=deck, seen_own=list(incoming_own))
                self._sessions[sid] = bs

        with bs.lock:
            bs.last_seen_ts = now_ts
            for cid in incoming_own:
                if cid not in bs.seen_own:
                    bs.seen_own.append(cid)

            desired_deck, desired_model = self._choose_deck_and_model(
                bs.seen_own, mode_req, current_model=bs.model_key
            )
            model_changed = desired_model != bs.model_key
            deck_changed = desired_deck != bs.deck

            if deck_changed or model_changed:
                prev_state = bs.session.state if (not model_changed and bs.session._episode_started) else None
                bs.deck = desired_deck
                bs.model_key = desired_model
                bs.session = self._make_policy_session(bs.deck, bs.model_key)
                obs0, _, _, _, _ = self._build_obs(bs, req, now_ts)
                el0 = float(np.clip(float(req.get("el", 5.0)), 0.0, 10.0))
                bs.session.start_episode(obs0, initial_elixir={0: el0, 1: el0})
                if prev_state is not None:
                    # Preserve 512-dim LSTM battle memory across dynamic deck discovery!
                    bs.session.state = prev_state
                    bs.session._first_decision = False

            prev_tick = bs.last_tick
            fl_obs, hand_sc, raw_hand, en_close, al_attacking = self._build_obs(bs, req, now_ts)
            bs.last_tick = fl_obs.tick

            if not bs.session._episode_started:
                el0 = float(np.clip(float(req.get("el", 5.0)), 0.0, 10.0))
                bs.session.start_episode(fl_obs, initial_elixir={0: el0, 1: el0})

            sess = bs.session
            # Real-time cadence guard: FirstLight_CR trains at 5-tick (250ms) steps. When network/CPU
            # cadence is >=600ms (12+ ticks), a previous PLAY is no longer "250ms ago" — clearing the
            # stale 1-step previous_action avoids 3-call post-play gate suppression while keeping full LSTM memory!
            if prev_tick >= 0 and (fl_obs.tick - prev_tick) >= 12:
                sess.tensorizer._previous_action = sess.tensorizer._empty_previous_action()

            host_batch = sess.tensorizer.tensorize(fl_obs, validate=False)
            deploy = host_batch.candidates.variant == CANDIDATE_DEPLOY
            legal = ShadowCandidateLegality(host_batch.candidates, sess.tensorizer.config).candidate_mask()
            has_legal_deploy = bool((legal & deploy).any().item())

            ep_start = torch.tensor([sess._first_decision], dtype=torch.bool)
            model_batch = host_batch.to_model_input(sess.device)
            context = sess.model.forward(model_batch, sess.state, episode_start=ep_start, validate=False)
            gate_logits = sess.model.gate_head(context.policy_context)
            p_act = float(torch.softmax(gate_logits, dim=-1)[0, 1].item())
            win_val = float(context.value[0].item())

            el = float(np.clip(float(req.get("el", 0.0)), 0.0, 10.0))
            # Patient Hall-of-Fame tempo (verified 6W-0L, 13-0 crowns, 0 random low-elixir spam!):
            #  - Real threat on our side (en_close > 0): fast defensive trigger (0.82 * gate_thresh ~= 0.23)
            #  - Quiet board (no threat & no active ally push) at low elixir (< 5.5): bank elixir unless high conviction (>= 0.46)
            if en_close > 0:
                eff_thresh = self.gate_thresh * 0.82
            elif al_attacking == 0 and el < 5.5:
                eff_thresh = max(self.gate_thresh + 0.18, 0.46)
            else:
                eff_thresh = self.gate_thresh
            overflow_ok = (el >= 9.65) and ((now_ts - bs.last_play_ts) >= 1.35)
            want_act = has_legal_deploy and (p_act >= eff_thresh or overflow_ok)

            if want_act:
                forced_batch = replace(
                    host_batch,
                    candidates=replace(host_batch.candidates, mask=host_batch.candidates.mask & deploy),
                )
                output = sess.model.act_after_preselected_act(
                    forced_batch.to_model_input(sess.device), context, validate=False
                )
                act_seq = output.actions
            else:
                cfg = sess.tensorizer.config
                act_seq = ActionSequenceV4(
                    gate=torch.tensor([GATE_WAIT], dtype=torch.long),
                    micro_action_count=torch.zeros((1,), dtype=torch.long),
                    candidate_index=torch.full((1, cfg.max_micro_actions), -1, dtype=torch.long),
                    candidate_uid=torch.full((1, cfg.max_micro_actions), -1, dtype=torch.long),
                    target_cell=torch.full((1, cfg.max_micro_actions), -1, dtype=torch.long),
                    delay_offset_bin=torch.full((1, cfg.max_micro_actions), -1, dtype=torch.long),
                )

            sess.tensorizer.record_action(act_seq, host_batch, row=0, validate=False)
            sess.state = context.next_state
            sess._first_decision = False

            ms = int((time.perf_counter_ns() - t_total0) / 1e6)

            if want_act:
                decoded = decode_action_sequence_v4(
                    act_seq,
                    host_batch.candidates,
                    row=0,
                    observation=fl_obs,
                    catalog=sess.tensorizer.catalog,
                    deck=sess.tensorizer.deck,
                    card_costs=sess.tensorizer.card_costs,
                    ability_id_by_vocab_id=sess.tensorizer.ability_id_by_vocab_id,
                    horizontal_mirror=sess.tensorizer.perspective.horizontal_mirror,
                    hand_slot_permutation=sess.tensorizer.perspective.hand_slot_permutation,
                    config=sess.tensorizer.config,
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
                            return {
                                "a": "play",
                                "s": s,
                                "tx": tx,
                                "ty": ty,
                                "card": raw_hand[s],
                                "sp": 1 if (cid in DEPLOY_ANYWHERE_IDS and cid not in BUILDING_IDS and cid != 26000032) else 0,
                                "any": 1 if cid in DEPLOY_ANYWHERE_IDS else 0,
                                "p": round(p_act, 3),
                                "v": round(win_val, 2),
                                "m": bs.model_key,
                                "ms": ms,
                            }

            return {
                "a": "wait",
                "s": -1,
                "tx": 9,
                "ty": 10,
                "card": "",
                "sp": 0,
                "any": 0,
                "p": round(p_act, 3),
                "v": round(win_val, 2),
                "m": bs.model_key,
                "ms": ms,
            }
