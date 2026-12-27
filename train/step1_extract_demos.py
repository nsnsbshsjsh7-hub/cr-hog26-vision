"""Stage 1: Extract high-value human pro demonstrations from IL_Replay into RoyaleImitate shards.

Replays real Ranked Clash Royale matches through RoyaleSim using our exact
SpatialObsBuilder(card_identity=True) environment:
  - Priority 1: Exact Hog 2.6 Cycle matches (up to --hog26-matches)
  - Priority 2: Diverse Ranked meta matches covering all major win conditions & counters (--general-matches)
  - Keeps 100% of ALL human card plays (weight=1.0) and importance-weighted 1-in-N waits (weight=N)
    so the calibrated act/wait distribution is mathematically unbiased while giving 5x+ faster epochs!
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

from royaleimitate.replays import _AGENTS, _battle_env, _payloads, _replay, match_plan
from royaleimitate.shards import ShardContext, ShardWriter

from train.royalegym_env import HOG26_DECK, make_learner

HOG26_SET = frozenset(HOG26_DECK)


def extract_demos(
    data_dir: str,
    out_dir: str,
    *,
    hog26_target: int = 450,
    general_target: int = 250,
    wait_stride: int = 8,
    trunk_channels: int = 32,
    trunk_blocks: int = 3,
) -> Path:
    t0 = time.monotonic()
    out_path = Path(out_dir)
    learner = make_learner(
        "/tmp/rg_runs/extract_cfg",
        trunk_channels=trunk_channels,
        trunk_blocks=trunk_blocks,
        resume=False,
    )
    env = learner.build_env()
    battle = _battle_env(env)
    catalogue = frozenset(card.name for card in battle.engine.cards())
    context = ShardContext.of_config(learner.config)

    payloads, source = _payloads(data_dir, None, None)
    skipped: Counter[str] = Counter()
    hog26_written = 0
    general_written = 0
    play_rows = 0
    wait_rows = 0
    total_raw_rows = 0

    producer = {
        "tool": "cr_hog26_vision.step1_extract_demos",
        "dataset": source,
        "hog26_target": hog26_target,
        "general_target": general_target,
        "wait_stride": wait_stride,
    }

    try:
        with ShardWriter(out_path, context, producer=producer) as writer:
            for idx, payload in enumerate(payloads):
                if hog26_written >= hog26_target and general_written >= general_target:
                    break
                plan = match_plan(payload, catalogue)
                if isinstance(plan, str):
                    skipped[plan] += 1
                    continue

                is_hog26 = any(frozenset(d) == HOG26_SET for d in plan.decks)
                if is_hog26:
                    if hog26_written >= hog26_target:
                        skipped["hog26_quota_full"] += 1
                        continue
                else:
                    if general_written >= general_target:
                        skipped["general_quota_full"] += 1
                        continue

                replayed = _replay(env, battle, plan, seed=idx)
                if isinstance(replayed, str):
                    skipped[replayed] += 1
                    continue

                # Skip ultra-short / DC matches (< 14 plays total)
                n_plays_match = sum(1 for _, _, a, _ in replayed if a != 0)
                if n_plays_match < 14:
                    skipped["too_short"] += 1
                    continue

                group = int(plan.tag[:15], 16)
                for agent, obs, action, step in replayed:
                    seat = _AGENTS.index(agent)
                    total_raw_rows += 1
                    if action != 0:
                        writer.add(
                            obs,
                            action=action,
                            weight=1.0,
                            group=group,
                            seat=seat,
                            tick=step,
                        )
                        play_rows += 1
                    elif ((step + seat * (wait_stride // 2)) % wait_stride) == 0:
                        writer.add(
                            obs,
                            action=0,
                            weight=float(wait_stride),
                            group=group,
                            seat=seat,
                            tick=step,
                        )
                        wait_rows += 1

                if is_hog26:
                    hog26_written += 1
                else:
                    general_written += 1

                total_m = hog26_written + general_written
                if total_m % 50 == 0:
                    dt = time.monotonic() - t0
                    print(
                        f"[{dt:5.1f}s] matches={total_m} (hog26={hog26_written}, gen={general_written}) "
                        f"| plays={play_rows:,} waits={wait_rows:,} (from {total_raw_rows:,} raw)",
                        flush=True,
                    )

            writer.manifest.producer.update(
                {
                    "hog26_matches": hog26_written,
                    "general_matches": general_written,
                    "play_rows": play_rows,
                    "wait_rows": wait_rows,
                    "total_raw_rows": total_raw_rows,
                    "skipped": dict(sorted(skipped.items())),
                }
            )
    finally:
        env.close()

    dt = time.monotonic() - t0
    shard_dir = out_path / context.engine_key
    print(
        f"\nDONE in {dt:.1f}s -> {shard_dir}\n"
        f"  Matches : {hog26_written + general_written} (Hog 2.6={hog26_written}, Meta={general_written})\n"
        f"  Rows    : {play_rows + wait_rows:,} (plays={play_rows:,} [100%], waits={wait_rows:,} [1/{wait_stride} weighted])\n"
        f"  Skipped : {dict(skipped.most_common(8))}",
        flush=True,
    )
    return shard_dir


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="/tmp/il_replay")
    p.add_argument("--out-dir", default="/tmp/rg_runs/demos")
    p.add_argument("--hog26-matches", type=int, default=450)
    p.add_argument("--general-matches", type=int, default=250)
    p.add_argument("--wait-stride", type=int, default=8)
    p.add_argument("--channels", type=int, default=32)
    p.add_argument("--blocks", type=int, default=3)
    args = p.parse_args()
    extract_demos(
        args.data_dir,
        args.out_dir,
        hog26_target=args.hog26_matches,
        general_target=args.general_matches,
        wait_stride=args.wait_stride,
        trunk_channels=args.channels,
        trunk_blocks=args.blocks,
    )


if __name__ == "__main__":
    main()
