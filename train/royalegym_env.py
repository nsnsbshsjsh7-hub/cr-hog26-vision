"""Canonical RoyaleGym environment & learner factory for CR Hog 2.6 + Universal Pro AI v4.0.

Used identically across:
  1. RoyaleImitate human replay extraction (from_replays)
  2. RoyaleImitate spatial ResNet behavior cloning (clone)
  3. RoyaleLearn PPO Self-Play + PFSP Ladder RL with reference_kl anchoring
  4. Official RoyaleGym evaluation ladder & ONNX export for Android
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import msgspec
from royalegym import (
    ClashParallelEnv,
    CombinedReward,
    CrownReward,
    ElixirLeakPenalty,
    ElixirTradeReward,
    RustEngine,
    SpatialObsBuilder,
    TileActionParser,
    TowerHPReward,
    WinLossReward,
)
from royalegym.state_mutator import DeckCurriculumStateMutator
from royalelearn import Learner

# Primary focus deck: Classic Hog 2.6 Cycle (exact RoyaleSim card names)
HOG26_DECK: tuple[str, ...] = (
    "HogRider",
    "Musketeer",
    "Cannon",
    "IceGolemite",
    "IceSpirits",
    "Skeletons",
    "Fireball",
    "Log",
)

# Diverse top-ladder Clash Royale meta deck pool (every card verified in RoyaleSim 143-card catalogue)
META_DECK_POOL: tuple[tuple[str, ...], ...] = (
    # 1. Hog 2.6 Cycle
    HOG26_DECK,
    # 2. Classic Log Bait
    ("GoblinBarrel", "Princess", "Knight", "GoblinGang", "InfernoTower", "IceSpirits", "Rocket", "Log"),
    # 3. PEKKA Bridge Spam
    ("Pekka", "BattleRam", "Assassin", "Ghost", "ElectroWizard", "EliteArcher", "Poison", "Zap"),
    # 4. Giant Double Prince
    ("Giant", "Prince", "DarkPrince", "MegaMinion", "ElectroWizard", "Miner", "Fireball", "Zap"),
    # 5. Classic Lavaloon
    ("LavaHound", "Balloon", "MegaMinion", "Barbarians", "SkeletonDragons", "Tombstone", "Fireball", "Zap"),
    # 6. Golem Night Witch Beatdown
    ("Golem", "DarkWitch", "BabyDragon", "RageBarbarian", "MegaMinion", "Tornado", "Lightning", "BarbLog"),
    # 7. X-Bow 3.0 Cycle
    ("Xbow", "Tesla", "Knight", "Archer", "Skeletons", "ElectroSpirit", "Fireball", "Log"),
    # 8. Royal Giant Fisherman Cycle
    ("RoyalGiant", "Fisherman", "Hunter", "Ghost", "ElectroSpirit", "Skeletons", "Fireball", "Log"),
    # 9. Splashyard Control
    ("Graveyard", "BabyDragon", "IceWizard", "Knight", "Tombstone", "Tornado", "Poison", "BarbLog"),
    # 10. Hog Earthquake Firecracker
    ("HogRider", "Firecracker", "Valkyrie", "Tesla", "IceSpirits", "Skeletons", "Earthquake", "Log"),
    # 11. Mega Knight Zap Bait
    ("MegaKnight", "SkeletonBalloon", "GoblinGang", "Bats", "InfernoDragon", "Miner", "SpearGoblins", "Zap"),
    # 12. Miner Wall Breakers Cycle
    ("Miner", "Wallbreakers", "Valkyrie", "Musketeer", "BombTower", "SpearGoblins", "Bats", "Log"),
    # 13. LumberLoon Freeze
    ("Balloon", "RageBarbarian", "Bowler", "InfernoDragon", "BabyDragon", "Tornado", "Freeze", "BarbLog"),
    # 14. Classic Starter / Midladder Heavy
    ("MegaKnight", "Wizard", "Witch", "Valkyrie", "MiniPekka", "HogRider", "Fireball", "Zap"),
    # 15. Royal Hogs Recruits Split
    ("RoyalHogs", "RoyalRecruits", "FlyingMachine" if False else "BabyDragon", "MiniSparkys", "GoblinCage", "BarbLog", "Arrows", "Fireball"),
    # 16. Mortar Bait
    ("Mortar", "Miner", "GoblinGang", "SpearGoblins", "Bats", "Rascals", "Fireball", "Log"),
)


def build_env() -> ClashParallelEnv:
    """Canonical RoyaleGym environment: fair SpatialObsBuilder(card_identity=True) + shaped pro rewards."""
    reward_fn = CombinedReward(
        [
            (WinLossReward(), 1.0),
            (CrownReward(), 0.25),
            (TowerHPReward(), 0.20),
            (ElixirTradeReward(), 0.08),
            (ElixirLeakPenalty(), 0.002),
        ]
    )
    mutator = DeckCurriculumStateMutator(
        deck=HOG26_DECK,
        p=0.50,          # 50% of matches feature Hog 2.6 (including vs all 15 meta counters!)
        seat="either",
        mirror_p=0.12,   # 12% Hog 2.6 mirrors for sharp cycle & counter-play mastery
        pool=META_DECK_POOL,
    )
    return ClashParallelEnv(
        engine=RustEngine(),
        obs_builder=SpatialObsBuilder(card_identity=True),
        action_parser=TileActionParser(),
        reward_fn=reward_fn,
        state_mutator=mutator,
        decision_ms=500,
    )


def build_hog26_eval_env() -> ClashParallelEnv:
    """Pure Hog 2.6 vs diverse meta decks evaluation environment."""
    mutator = DeckCurriculumStateMutator(
        deck=HOG26_DECK,
        p=1.0,
        seat="blue",
        mirror_p=0.0,
        pool=META_DECK_POOL,
    )
    return ClashParallelEnv(
        engine=RustEngine(),
        obs_builder=SpatialObsBuilder(card_identity=True),
        action_parser=TileActionParser(),
        reward_fn=WinLossReward(),
        state_mutator=mutator,
        decision_ms=500,
    )


def make_learner(
    save_dir: str | Path,
    *,
    opponent: str = "self",
    n_envs: int = 12,
    workers: int = 3,
    eval_workers: int = 1,
    threads: int = 4,
    trunk_channels: int = 32,
    trunk_blocks: int = 3,
    critic_hidden: int = 128,
    steps_per_update: int = 2048,
    ppo_epochs: int = 3,
    ppo_batch_size: int = 512,
    ppo_minibatch_size: int = 128,
    policy_lr: float = 1.5e-4,
    critic_lr: float = 3.0e-4,
    ppo_ent_coef: float = 0.005,
    checkpoint_every: int = 20_000,
    seed: int = 42,
    resume: bool = True,
    extensions: dict[str, Any] | None = None,
    candidate_every_env_steps: int = 24_000,
    separate_trunks: bool = False,
) -> Learner:
    """Builds a RoyaleLearn Learner configured with FactoredPolicyHead + PFSP Self-Play."""
    learner = Learner(
        build_env,
        save_dir=str(save_dir),
        opponent=opponent,
        n_envs=n_envs,
        workers=workers,
        eval_workers=eval_workers,
        device="cpu",
        threads=threads,
        trunk_channels=trunk_channels,
        trunk_blocks=trunk_blocks,
        critic_hidden=critic_hidden,
        steps_per_update=steps_per_update,
        ppo_epochs=ppo_epochs,
        ppo_batch_size=ppo_batch_size,
        ppo_minibatch_size=ppo_minibatch_size,
        policy_lr=policy_lr,
        critic_lr=critic_lr,
        ppo_ent_coef=ppo_ent_coef,
        checkpoint_every=checkpoint_every,
        n_checkpoints_to_keep=5,
        seed=seed,
        resume=resume,
        extensions=extensions,
    )
    # Upgrade to FactoredPolicyHead (Wait/Act -> Slot -> Exact Tile!) — crisp spatial precision!
    learner._settings["net"] = msgspec.structs.replace(
        learner._settings["net"],
        policy_head="factored",
        norm_groups=8 if trunk_channels % 8 == 0 else 4,
        card_embed=trunk_channels,
        vector_embed=32,
        coord_conv=True,
        separate_trunks=separate_trunks,
    )
    # Tune self-play ladder for fast CPU iterations (admit snapshots & face strong scripted opponents too!)
    if opponent == "self":
        learner._settings["ladder"] = msgspec.structs.replace(
            learner._settings["ladder"],
            mix=(0.50, 0.35, 0.15),
            candidate_every_env_steps=candidate_every_env_steps,
            scripted_opponents=("scripted:defend", "scripted:push", "scripted:patient"),
            probe_opponents=("scripted:defend", "scripted:push", "scripted:patient"),
        )
        # Keep gate lightweight so CPU doesn't stall for minutes on 1000-game gates
        learner._settings["ladder"] = msgspec.structs.replace(
            learner._settings["ladder"],
            gate=msgspec.structs.replace(
                learner._settings["ladder"].gate,
                champion_games=60,
                anchor_games=30,
                stratified_snapshots=4,
                stratified_games=20,
            ),
        )
    return learner


if __name__ == "__main__":
    env = build_env()
    obs, info = env.reset(seed=0)
    print("Env verified! Obs keys:", {k: (v.shape, str(v.dtype)) for k, v in obs["blue"].items()})
    lrn = make_learner("/tmp/rg_smoke", resume=False)
    print("Learner config verified! Net:", lrn.config.net)
