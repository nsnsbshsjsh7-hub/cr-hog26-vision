"""Head-to-head RoyaleGym tournament comparing v4 PPO checkpoints, v4 Human Clone, v3 ONNX, and RoyaleGym ladder.

Automatically selects the strongest v4 checkpoint and prints real statistical win rates!
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort

from royalegym import CallableOpponent, evaluate, ladder
from royalelearn import Learner

from train.royalegym_env import build_env, build_hog26_eval_env


class V3OnnxOpponent:
    """Wraps our previous v3.0 CRProPolicyNet ONNX inside RoyaleGym for a direct apples-to-apples H2H test."""

    def __init__(self, onnx_path: str, vocab_path: str, env_cards: list[str]) -> None:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self.sess = ort.InferenceSession(onnx_path, opts, providers=["CPUExecutionProvider"])
        vocab = [x.strip() for x in Path(vocab_path).read_text().splitlines() if x.strip()]
        self.vmap = {n: i for i, n in enumerate(vocab)}

        # Map RoyaleSim card index -> v3 vocab id via replay_cards.json inverse
        import json, royaleimitate
        rc = json.loads(Path(royaleimitate.__file__).with_name("replay_cards.json").read_text())
        rg_to_snake = {v: k.replace("-", "_") for k, v in rc.items()}
        self.rg_to_v3 = []
        for nm in env_cards:
            sk = rg_to_snake.get(nm, nm.lower())
            self.rg_to_v3.append(self.vmap.get(sk, 0))
        self.num_cards = len(env_cards)

    def act(self, obs, mask, rng) -> int:
        sp = obs["spatial"]      # (20, 32, 18)
        vec = obs["vector"]      # (1903,)
        cids = obs["card_ids"]   # (2, 32, 18)
        mp = obs["mask_planes"]  # (4, 32, 18)

        # Extract up to 32 units sorted by |y - 16|
        units = []
        for team_idx in (0, 1):
            ys, xs = np.nonzero(cids[team_idx] >= 2)
            for y, x in zip(ys, xs):
                rg_id = int(cids[team_idx, y, x]) - 2
                v3_id = self.rg_to_v3[rg_id] if 0 <= rg_id < self.num_cards else 0
                is_air = 1.0 if sp[1 if team_idx == 0 else 6, y, x] > 0 else 0.0
                units.append((abs(y - 16), team_idx == 0, v3_id, float(x), float(y), is_air))
        units.sort(key=lambda t: t[0])
        u_ids = np.zeros((1, 32), dtype=np.int64)
        u_feats = np.zeros((1, 32, 8), dtype=np.float32)
        for i, (_, is_ally, vid, ux, uy, is_air) in enumerate(units[:32]):
            u_ids[0, i] = vid
            u_feats[0, i, 0] = 1.0 if is_ally else 0.0
            u_feats[0, i, 1] = 0.0 if is_ally else 1.0
            u_feats[0, i, 2] = ux / 18.0
            u_feats[0, i, 3] = uy / 32.0
            u_feats[0, i, 6] = is_air
            u_feats[0, i, 7] = 0.35

        # Extract 4 hand slots from vector[2 : 2 + 4*144]
        stride = self.num_cards + 1
        h_ids = np.zeros((1, 4), dtype=np.int64)
        afford = np.zeros(4, dtype=np.float32)
        costs = np.zeros(4, dtype=np.float32)
        for s in range(4):
            oh = vec[2 + s * stride : 2 + (s + 1) * stride]
            c_idx = int(np.argmax(oh))
            if c_idx < self.num_cards:
                h_ids[0, s] = self.rg_to_v3[c_idx]
            costs[s] = vec[578 + s]
            afford[s] = vec[582 + s]

        if afford.sum() < 0.5:
            return 0

        sc = np.zeros((1, 18), dtype=np.float32)
        sc[0, 0] = vec[0]
        sc[0, 1] = vec[1]
        sc[0, 2] = 1.0 - vec[1753]
        sc[0, 3] = vec[1757]
        sc[0, 4] = vec[1754]
        sc[0, 5:9] = afford
        sc[0, 9:13] = costs
        sc[0, 13] = vec[1744]
        sc[0, 14] = vec[1745]
        sc[0, 15] = vec[1747]
        sc[0, 16] = vec[1748]
        sc[0, 17] = min(1.0, vec[1454] * 6.0)

        play_l, card_l, cell_l = self.sess.run(
            None, {"unit_ids": u_ids, "unit_feats": u_feats, "hand_ids": h_ids, "scalars": sc}
        )
        play_p = float(1.0 / (1.0 + np.exp(-play_l[0, 0])))
        el = vec[0] * 10.0
        thresh = 0.04 if el >= 9.8 else (0.18 if el >= 9.0 else 0.36)
        if play_p < thresh:
            return 0

        # Pick best affordable slot
        cl = card_l[0].copy()
        for s in range(4):
            if afford[s] < 0.5 or mp[s].sum() == 0:
                cl[s] = -1e9
        best_s = int(np.argmax(cl))
        if cl[best_s] < -1e8:
            return 0

        # Pick best legal cell
        cells = cell_l[0, best_s].copy()
        legal = mp[best_s].reshape(-1) > 0
        cells[~legal] = -1e9
        best_c = int(np.argmax(cells))
        act = 1 + best_s * 576 + best_c
        return act if mask[act] else 0


def wrap_policy(path: str):
    bot = Learner.load_policy(path)
    return CallableOpponent(lambda obs, mask: bot(obs))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--clone-dir", default="/tmp/rg_runs/human_clone")
    p.add_argument("--ppo-dir", default="/tmp/rg_runs/ppo_selfplay")
    p.add_argument("--v3-onnx", default="/home/antigravity/cr_hog26_space/models_trained/cr_pro_policy.onnx")
    p.add_argument("--v3-vocab", default="/home/antigravity/cr_hog26_space/models_trained/policy_vocab.txt")
    p.add_argument("--games", type=int, default=20)
    args = p.parse_args()

    ppo_root = Path(args.ppo_dir)
    candidates: list[tuple[str, str]] = [("HumanClone_v4", args.clone_dir)]
    # Add latest saved bot and top checkpoints
    bot_latest = ppo_root / "bot_latest"
    if bot_latest.exists():
        candidates.append(("PPO_latest", str(bot_latest)))
    ckpts = sorted((ppo_root / "checkpoints").glob("0*"))
    if len(ckpts) >= 2:
        candidates.append((f"PPO_ck_{ckpts[-2].name[-5:]}", str(ckpts[-2])))
    # Also check ladder champion snapshot if present
    snaps = sorted((ppo_root / "snapshots").glob("*")) if (ppo_root / "snapshots").exists() else []
    if snaps:
        candidates.append((f"PPO_snap_{snaps[-1].name}", str(snaps[-1])))

    # Quick tournament of all candidates against the 3 toughest scripted opponents (defend, push, patient)
    hard_opps = [(n, o) for n, o in ladder() if n in ("defend", "push", "patient")]
    scores: dict[str, tuple[float, str]] = {}
    print("=== Candidate Screening vs Hard RoyaleGym Ladder (defend / push / patient) ===", flush=True)
    for name, path in candidates:
        try:
            opp_me = wrap_policy(path)
        except Exception as e:
            print(f"  Skip {name} ({path}): {e}", flush=True)
            continue
        wr_sum = 0.0
        parts = []
        for oname, oobj in hard_opps:
            res = evaluate(opp_me, oobj, build_env, games=args.games, names=(name, oname), seed=42)
            wr = (res.wins + 0.5 * res.draws) / max(1, res.games)
            wr_sum += wr
            parts.append(f"{oname}={wr*100:.0f}%({res.wins}-{res.losses})")
        avg = wr_sum / len(hard_opps)
        scores[name] = (avg, path)
        print(f"  {name:18s} | avg={avg*100:5.1f}% | " + " | ".join(parts), flush=True)

    best_name, (best_avg, best_path) = max(scores.items(), key=lambda kv: kv[1][0])
    print(f"\n>>> WINNER SELECTED: {best_name} ({best_path}) avg_hard_wr={best_avg*100:.1f}% <<<\n", flush=True)

    best_opp = wrap_policy(best_path)

    # Full 6-opponent ladder on Meta + Hog 2.6
    print(f"=== Full Official RoyaleGym Ladder for {best_name} ===", flush=True)
    for oname, oobj in ladder():
        res = evaluate(best_opp, oobj, build_env, games=args.games, names=(best_name, oname), seed=101)
        print("  [Meta ]", res.summary(), flush=True)
    for oname, oobj in hard_opps:
        res = evaluate(best_opp, oobj, build_hog26_eval_env, games=args.games, names=(f"{best_name}(Hog2.6)", oname), seed=202)
        print("  [Hog26]", res.summary(), flush=True)

    # Head-to-head vs HumanClone_v4
    if Path(best_path).resolve() != Path(args.clone_dir).resolve():
        clone_opp = wrap_policy(args.clone_dir)
        res_c = evaluate(best_opp, clone_opp, build_env, games=max(args.games, 30), names=(best_name, "HumanClone_v4"), seed=303)
        print("  [H2H  ]", res_c.summary(), flush=True)

    # Head-to-head vs old v3.0 CRProPolicyNet ONNX!
    if Path(args.v3_onnx).exists() and Path(args.v3_vocab).exists():
        env = build_env()
        env_cards = [c.name for c in env.obs_builder.cards]
        env.close()
        v3_opp = V3OnnxOpponent(args.v3_onnx, args.v3_vocab, env_cards)
        res_v3 = evaluate(best_opp, v3_opp, build_env, games=max(args.games, 30), names=(best_name, "Old_v3_ONNX"), seed=404)
        print("  [v4>v3]", res_v3.summary(), flush=True)

    # Write winner path so Stage 4 exporter picks it cleanly
    Path("/tmp/rg_runs/best_v4_path.txt").write_text(best_path + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
