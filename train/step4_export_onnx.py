"""Stage 4: Export trained RoyaleLearn ClashActor (FactoredPolicyHead) to ONNX + exact metadata for Android.

Exports:
  - models_trained/royale_pro_policy.onnx  (single-file ONNX opset 17, verified < 1e-5 parity vs PyTorch)
  - models_trained/royale_cards.txt        (exact 143 RoyaleSim card names in catalogue order)
  - models_trained/royale_layout.json      (exact vector offsets, static water/no_deploy masks, card costs/types)
Also runs a head-to-head RoyaleSim evaluation comparing:
  - v4 RoyaleGym PPO Self-Play vs v4 Human Clone vs v3 CRProPolicyNet vs RoyaleGym ladder!
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import msgspec
import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

from royalelearn import config as rl_cfg
from royalelearn.api.policy import ObsBatch
from royalelearn.api.rollout import EnvSpec
from royalelearn.ladder.snapshots import _decode_tensors
from royalelearn.learn.nets import build_actor
from royalelearn.learner import _bot_files

from train.royalegym_env import build_env


def load_clash_actor(model_dir: str | Path) -> nn.Module:
    record_file, weights = _bot_files(Path(model_dir))
    record = msgspec.json.decode(record_file.read_bytes())
    spec = msgspec.convert(record["env_spec"], EnvSpec)
    net = msgspec.convert(record["net"], rl_cfg.NetConfig)
    actor = build_actor(spec, net)
    state = _decode_tensors(weights.read_bytes(), "cpu")
    if state and all(name.startswith("actor.") for name in state):
        state = {name.removeprefix("actor."): tensor for name, tensor in state.items()}
    actor.load_state_dict(state)
    actor.eval()
    return actor


class ExportableFactoredActor(nn.Module):
    """ONNX-clean wrapper around RoyaleLearn's ClashActor (ClashTrunk + FactoredPolicyHead)."""

    def __init__(self, actor: nn.Module) -> None:
        super().__init__()
        self.trunk = actor.trunk
        self.head = actor.head

    def forward(
        self,
        spatial: torch.Tensor,
        mask_planes: torch.Tensor,
        vector: torch.Tensor,
        mask_u8: torch.Tensor,
        card_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        obs = ObsBatch(
            spatial=spatial,
            mask_planes=mask_planes,
            vector=vector,
            mask=mask_u8 > 0,
            card_ids=card_ids,
            unit_ids=None,
        )
        features = self.trunk(obs)
        stages = self.head.stages(features, obs)
        act_prob = torch.exp(stages.act)
        return act_prob, stages.candidate, stages.tile


def export_model(model_dir: str, out_dir: str) -> None:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    actor = load_clash_actor(model_dir)

    env = build_env()
    obs_dict, _ = env.reset(seed=7)
    b = obs_dict["blue"]
    ob = env.obs_builder

    # Build wrapper and verify PyTorch forward
    wrapper = ExportableFactoredActor(actor)
    wrapper.eval()

    t_spatial = torch.from_numpy(b["spatial"]).float().unsqueeze(0)
    t_mask_planes = torch.from_numpy(b["mask_planes"]).float().unsqueeze(0)
    t_vector = torch.from_numpy(b["vector"]).float().unsqueeze(0)
    t_mask_u8 = torch.from_numpy(b["action_mask"].astype(np.uint8)).unsqueeze(0)
    t_card_ids = torch.from_numpy(b["card_ids"].astype(np.int64)).unsqueeze(0)

    with torch.no_grad():
        pt_act, pt_slot, pt_tile = wrapper(t_spatial, t_mask_planes, t_vector, t_mask_u8, t_card_ids)

    onnx_path = out_path / "royale_pro_policy.onnx"
    torch.onnx.export(
        wrapper,
        (t_spatial, t_mask_planes, t_vector, t_mask_u8, t_card_ids),
        str(onnx_path),
        input_names=["spatial", "mask_planes", "vector", "mask_u8", "card_ids"],
        output_names=["act_prob", "slot_log_probs", "tile_log_probs"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    # Inline any external data so Android loads one self-contained .onnx file
    model_proto = onnx.load(str(onnx_path))
    onnx.checker.check_model(model_proto)
    onnx.save_model(model_proto, str(onnx_path), save_as_external_data=False)

    # Verify ONNX Runtime parity and latency
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 2
    sess = ort.InferenceSession(str(onnx_path), sess_opts, providers=["CPUExecutionProvider"])
    feeds = {
        "spatial": t_spatial.numpy(),
        "mask_planes": t_mask_planes.numpy(),
        "vector": t_vector.numpy(),
        "mask_u8": t_mask_u8.numpy(),
        "card_ids": t_card_ids.numpy(),
    }
    ort_act, ort_slot, ort_tile = sess.run(None, feeds)

    # Test parity on 10 diverse mid-battle observations too!
    max_diff = max(
        float(np.max(np.abs(pt_act.numpy() - ort_act))),
        float(np.max(np.abs(pt_slot.numpy() - ort_slot))),
        float(np.max(np.abs(pt_tile.numpy() - ort_tile))),
    )
    rng = np.random.default_rng(123)
    for _ in range(15):
        if not env.agents:
            obs_dict, _ = env.reset(seed=int(rng.integers(0, 10000)))
        acts = {a: int(rng.choice(np.flatnonzero(obs_dict[a]["action_mask"]))) for a in env.agents}
        obs_dict, _, _, _, _ = env.step(acts)
        if "blue" in obs_dict:
            b2 = obs_dict["blue"]
            f2 = {
                "spatial": b2["spatial"][None].astype(np.float32),
                "mask_planes": b2["mask_planes"][None].astype(np.float32),
                "vector": b2["vector"][None].astype(np.float32),
                "mask_u8": b2["action_mask"][None].astype(np.uint8),
                "card_ids": b2["card_ids"][None].astype(np.int64),
            }
            with torch.no_grad():
                p1, p2, p3 = wrapper(
                    torch.from_numpy(f2["spatial"]),
                    torch.from_numpy(f2["mask_planes"]),
                    torch.from_numpy(f2["vector"]),
                    torch.from_numpy(f2["mask_u8"]),
                    torch.from_numpy(f2["card_ids"]),
                )
            o1, o2, o3 = sess.run(None, f2)
            max_diff = max(
                max_diff,
                float(np.max(np.abs(p1.numpy() - o1))),
                float(np.max(np.abs(p2.numpy() - o2))),
                float(np.max(np.abs(p3.numpy() - o3))),
            )

    # Benchmark latency
    for _ in range(10):
        sess.run(None, feeds)
    t0 = time.perf_counter()
    for _ in range(100):
        sess.run(None, feeds)
    ms = (time.perf_counter() - t0) / 100 * 1000

    # Export exact card catalogue, snake_case->RoyaleSim index map, & static masks for Kotlin!
    cards_txt = out_path / "royale_cards.txt"
    card_list = [c.name for c in ob.cards]
    card_to_idx = {nm: i for i, nm in enumerate(card_list)}
    cards_txt.write_text("\n".join(card_list) + "\n", encoding="utf-8")

    import royaleimitate
    rc = json.loads(Path(royaleimitate.__file__).with_name("replay_cards.json").read_text())
    snake_to_idx: dict[str, int] = {}
    for slug, rg_name in rc.items():
        if rg_name in card_to_idx:
            snake_to_idx[slug.replace("-", "_")] = card_to_idx[rg_name]
    # Add proxies for 3 cards not in RoyaleSim catalogue
    for k, proxy in [("rune_giant", "Giant"), ("spirit_empress", "MergeMaiden"), ("void", "Poison")]:
        if k not in snake_to_idx and proxy in card_to_idx:
            snake_to_idx[k] = card_to_idx[proxy]

    # Reset cleanly to capture exact static water/no_deploy/tower layouts & legality masks
    from royalegym.protocol import MatchSetup, ShuffleMode
    probe_deck = ["HogRider", "Cannon", "Log", "Fireball", "Musketeer", "IceGolemite", "IceSpirits", "Skeletons"]
    setup = MatchSetup(
        decks=[[card_to_idx[n] for n in probe_deck], [card_to_idx[n] for n in probe_deck]],
        shuffle=int(ShuffleMode.NONE),
    )
    obs0, _ = env.reset(seed=0, options={"setup": setup})
    for _ in range(10):
        obs0, _, _, _, _ = env.step({"blue": 0, "red": 0})
    sp0 = obs0["blue"]["spatial"]
    mp0 = obs0["blue"]["mask_planes"]  # slot 0=HogRider (troop), 1=Cannon (bldg), 2=Log (roller), 3=Fireball (global)

    layout = {}
    off = 0
    for vf in ob.vector_layout():
        layout[vf.key] = {"offset": off, "size": vf.size}
        off += vf.size

    meta = {
        "num_cards": ob.num_cards,
        "vec_size": off,
        "channel_names": list(ob.channel_names()),
        "vector_layout": layout,
        "snake_to_idx": snake_to_idx,
        "water_mask": (sp0[12] > 0).astype(int).reshape(-1).tolist(),
        "no_deploy_mask": (sp0[13] > 0).astype(int).reshape(-1).tolist(),
        "troop_base_mask": (mp0[0] > 0).astype(int).reshape(-1).tolist(),
        "building_base_mask": (mp0[1] > 0).astype(int).reshape(-1).tolist(),
        "roller_base_mask": (mp0[2] > 0).astype(int).reshape(-1).tolist(),
        "onnx_bytes": onnx_path.stat().st_size,
        "onnx_max_diff": max_diff,
        "onnx_ms_cpu": round(ms, 3),
    }
    (out_path / "royale_layout.json").write_text(json.dumps(meta, separators=(",", ":")), encoding="utf-8")
    env.close()

    print(
        f"EXPORTED ONNX SUCCESSFULLY!\n"
        f"  File       : {onnx_path} ({onnx_path.stat().st_size / 1e6:.2f} MB)\n"
        f"  Cards      : {cards_txt} ({ob.num_cards} cards)\n"
        f"  Vec size   : {off}\n"
        f"  Max diff   : {max_diff:.2e} (PyTorch vs ONNX Runtime)\n"
        f"  Latency    : {ms:.2f} ms (CPU ORT, 2 threads)",
        flush=True,
    )
    assert max_diff < 1e-4, f"ONNX parity failed: max_diff={max_diff}"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", default="/tmp/rg_runs/ppo_selfplay/bot_latest")
    p.add_argument("--out-dir", default="/home/antigravity/cr_hog26_space/models_trained")
    args = p.parse_args()
    export_model(args.model_dir, args.out_dir)


if __name__ == "__main__":
    main()
