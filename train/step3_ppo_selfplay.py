"""Stage 3: Official RoyaleLearn PPO Self-Play + PFSP Ladder RL anchored by RoyaleImitate reference_kl.

Starts from the Stage 2 human pro spatial ResNet clone (/tmp/rg_runs/human_clone) via warm_start,
keeps pro fundamentals anchored via RoyaleImitate's adaptive reference_kl regulariser, and trains
via real PPO Self-Play (opponent="self") in RoyaleGym against:
  - Current self (mirror & cross-deck battles)
  - Past self snapshots on the PFSP ladder
  - Scripted opponents (defend, push, patient)
across Hog 2.6 + 16 top Clash Royale meta decks with CombinedReward!
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from royalegym import CallableOpponent, evaluate, ladder
from royaleimitate.artifacts import artifact_digest
from royalelearn import Learner

from train.royalegym_env import build_env, build_hog26_eval_env, make_learner


def run_ppo_selfplay(
    clone_dir: str,
    save_dir: str,
    total_steps: int,
    *,
    channels: int = 32,
    blocks: int = 3,
    n_envs: int = 12,
    workers: int = 3,
    steps_per_update: int = 2048,
    kl_budget: float = 0.08,
    kl_coef: float = 2.0,
    policy_lr: float = 4.5e-5,
    critic_lr: float = 4.0e-4,
    ent_coef: float = 0.002,
    freeze_steps: int = 12_000,
    separate_trunks: bool = True,
    seed: int = 42,
) -> Path:
    clone_path = Path(clone_dir).resolve()
    digest = artifact_digest(clone_path)
    clone_ref = {"path": str(clone_path), "sha256": digest}

    warm_start: dict = {"init": clone_ref}
    if freeze_steps > 0:
        warm_start["actor_lr_scale"] = {
            "kind": "piecewise",
            "points": [[0, 0.0], [int(freeze_steps), 1.0]],
        }

    extensions = {
        "warm_start": warm_start,
        "imitation": {
            "references": {"human_pro": {"kind": "snapshot", **clone_ref}},
            "regularisers": [
                {
                    "kind": "reference_kl",
                    "name": "human_pro",
                    "reference": "human_pro",
                    "budget": {"kind": "constant", "value": kl_budget},
                    "coef": {"start": kl_coef},
                }
            ],
        },
    }

    learner = make_learner(
        save_dir,
        opponent="self",
        n_envs=n_envs,
        workers=workers,
        eval_workers=1,
        threads=4,
        trunk_channels=channels,
        trunk_blocks=blocks,
        critic_hidden=128,
        steps_per_update=steps_per_update,
        ppo_epochs=3,
        ppo_batch_size=512,
        ppo_minibatch_size=128,
        policy_lr=policy_lr,
        critic_lr=critic_lr,
        ppo_ent_coef=ent_coef,
        checkpoint_every=12_000,
        candidate_every_env_steps=20_000,
        seed=seed,
        resume=True,
        extensions=extensions,
        separate_trunks=separate_trunks,
    )

    t0 = time.monotonic()
    print(
        f"Starting RoyaleLearn PPO Self-Play -> {save_dir} (target total_steps={total_steps:,}, "
        f"separate_trunks={separate_trunks}, freeze_steps={freeze_steps:,}, "
        f"warm_start={clone_path.name} [{digest[:12]}], kl_budget={kl_budget}, kl_coef={kl_coef})",
        flush=True,
    )
    learner.learn(total_steps=total_steps)
    bot_out = Path(save_dir) / "bot_latest"
    learner.save(bot_out)
    dt = time.monotonic() - t0
    print(f"PPO Self-Play finished {total_steps:,} total steps in {dt:.1f}s -> saved {bot_out}", flush=True)
    return bot_out


def evaluate_bot(bot_dir: str, label: str, games: int = 24, clone_dir: str | None = None) -> None:
    print(f"\n=== Evaluating {label} ({bot_dir}) ===", flush=True)
    bot = Learner.load_policy(bot_dir)
    me = CallableOpponent(lambda obs, mask: bot(obs))

    # 1) Official RoyaleGym ladder on Hog 2.6 + Meta pool
    for opp_name, opp in ladder():
        res = evaluate(me, opp, build_env, games=games, names=(label, opp_name), seed=100)
        print("  [Meta ]", res.summary(), flush=True)

    # 2) Pure Hog 2.6 vs strong scripted bots (defend, push, patient)
    for opp_name, opp in ladder():
        if opp_name in ("defend", "push", "patient"):
            res = evaluate(me, opp, build_hog26_eval_env, games=games, names=(f"{label}(Hog2.6)", opp_name), seed=200)
            print("  [Hog26]", res.summary(), flush=True)

    # 3) Head-to-head vs Human Clone (verify RL gain!)
    if clone_dir and Path(clone_dir).exists() and Path(clone_dir).resolve() != Path(bot_dir).resolve():
        clone_bot = Learner.load_policy(clone_dir)
        clone_opp = CallableOpponent(lambda obs, mask: clone_bot(obs))
        res_h2h = evaluate(me, clone_opp, build_env, games=max(games, 30), names=(label, "human_clone"), seed=300)
        print("  [H2H  ]", res_h2h.summary(), flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--clone-dir", default="/tmp/rg_runs/human_clone")
    p.add_argument("--save-dir", default="/tmp/rg_runs/ppo_selfplay")
    p.add_argument("--total-steps", type=int, default=40_000)
    p.add_argument("--channels", type=int, default=32)
    p.add_argument("--blocks", type=int, default=3)
    p.add_argument("--kl-budget", type=float, default=0.08)
    p.add_argument("--kl-coef", type=float, default=2.0)
    p.add_argument("--freeze-steps", type=int, default=12000)
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--eval-games", type=int, default=20)
    args = p.parse_args()

    if args.eval_only:
        target = Path(args.save_dir) / "bot_latest"
        if not target.exists():
            target = Path(args.save_dir)
        evaluate_bot(str(target), "PPO_v4", games=args.eval_games, clone_dir=args.clone_dir)
        return

    bot_out = run_ppo_selfplay(
        args.clone_dir,
        args.save_dir,
        args.total_steps,
        channels=args.channels,
        blocks=args.blocks,
        kl_budget=args.kl_budget,
        kl_coef=args.kl_coef,
        freeze_steps=args.freeze_steps,
    )
    if args.eval_games > 0:
        evaluate_bot(str(bot_out), "PPO_v4", games=args.eval_games, clone_dir=args.clone_dir)


if __name__ == "__main__":
    main()
