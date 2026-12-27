"""Stage 2: Resumable Spatial ResNet Behavior Cloning into an official RoyaleImitate actor artifact.

Trains our RoyaleLearn ClashActor (SpatialObsBuilder(card_identity=True) + ClashTrunk(32, 3) +
FactoredPolicyHead) on the human pro demonstrations extracted in Stage 1, reporting:
  - Weighted validation NLL (exact RoyaleImitate objective)
  - Play/Wait gate accuracy
  - Card@1 and Card@2 accuracy (on human play rows)
  - Spatial Tile Euclidean Error (in tiles, on human play rows)

Saves a resumable checkpoint after every epoch and writes a 100% official RoyaleImitate actor
folder (actor.safetensors + probe.safetensors + spec.json + policy.json + environment.json)
compatible with RoyaleLearn's warm_start, imitation (reference_kl), and Learner.load_policy!
"""

from __future__ import annotations

import argparse
import copy
import math
import shutil
import tempfile
import time
from pathlib import Path

import msgspec
import numpy as np
import torch

from royaleimitate.artifacts import ProbeSet, artifact_digest, probe_log_probs, write_actor_artifact
from royaleimitate.cloning import PROBE_ROWS as CLONE_PROBE_ROWS
from royaleimitate.shards import ShardContext, ShardReader
from royalelearn.extensions import LearningCoordinator, write_environment_record, write_policy_record

from train.royalegym_env import make_learner


def evaluate_split(actor, reader, codec, batch_size: int, seed: int) -> dict[str, float]:
    actor.eval()
    total_nll = 0.0
    total_w = 0.0
    gate_ok = 0
    gate_n = 0
    card1_ok = 0
    card2_ok = 0
    tile_err_sum = 0.0
    play_n = 0

    with torch.no_grad():
        for batch in reader.batches(codec, split="validation", batch_rows=batch_size, seed=seed, epoch=0):
            dist = actor.distribution(batch.obs)
            log_probs = dist.log_prob(batch.actions)
            w = batch.weights
            total_nll += float(-(log_probs * w).sum())
            total_w += float(w.sum())

            # Inspect detailed human metrics from full log_probs (B, 2305)
            # Action 0 = wait; Action 1 + slot*576 + y*18 + x = play(slot, y, x)
            logits = actor.logits(batch.obs)
            # Masked log-softmax -> probabilities
            masked = logits.masked_fill(~batch.obs.mask, -1e9)
            probs = torch.softmax(masked, dim=-1)
            p_wait = probs[:, 0]
            act_true = batch.actions
            is_play = act_true != 0

            # Gate accuracy (threshold 0.5 on P(act) = 1 - P(wait))
            pred_play = (1.0 - p_wait) >= 0.5
            gate_ok += int((pred_play == is_play).sum())
            gate_n += int(act_true.numel())

            if is_play.any():
                idx = is_play.nonzero(as_tuple=False).squeeze(-1)
                a_p = act_true[idx] - 1
                true_slot = a_p // 576
                rem = a_p % 576
                true_y = (rem // 18).float()
                true_x = (rem % 18).float()

                # Sum probability mass per slot (B_p, 4, 576)
                grid_p = probs[idx, 1 : 1 + 4 * 576].view(-1, 4, 576)
                slot_p = grid_p.sum(dim=-1)
                top2 = slot_p.topk(2, dim=-1).indices
                card1_ok += int((top2[:, 0] == true_slot).sum())
                card2_ok += int(((top2[:, 0] == true_slot) | (top2[:, 1] == true_slot)).sum())

                # Exact tile error for the ground-truth slot
                b_idx = torch.arange(idx.numel(), device=grid_p.device)
                true_slot_tiles = grid_p[b_idx, true_slot]  # (B_p, 576)
                pred_cell = true_slot_tiles.argmax(dim=-1)
                pred_y = (pred_cell // 18).float()
                pred_x = (pred_cell % 18).float()
                dist_tiles = torch.sqrt((pred_x - true_x) ** 2 + (pred_y - true_y) ** 2)
                tile_err_sum += float(dist_tiles.sum())
                play_n += int(idx.numel())

    return {
        "nll": total_nll / max(total_w, 1e-8),
        "gate_acc": gate_ok / max(gate_n, 1),
        "card1": card1_ok / max(play_n, 1),
        "card2": card2_ok / max(play_n, 1),
        "tile_err": tile_err_sum / max(play_n, 1),
        "val_plays": float(play_n),
    }


def export_imitate_artifact(
    out_dir: Path,
    actor,
    run,
    learner,
    reader,
    codec,
    best_nll: float,
    history: list[float],
    metrics: dict[str, float],
) -> str:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    actor.eval()
    rows: list[np.ndarray] = []
    for index in range(len(reader.manifest.parts)):
        packed, _scalars = reader.packed(index, codec, split="validation")
        if packed.shape[0] > 0:
            rows.append(packed)
        if sum(r.shape[0] for r in rows) >= CLONE_PROBE_ROWS:
            break
    probe_rows = np.concatenate(rows)[:CLONE_PROBE_ROWS]
    log_probs, _mask = probe_log_probs(actor, codec, probe_rows)

    template = run.snapshot_template
    spec = msgspec.structs.replace(
        template,
        meta={
            **template.meta,
            "clone": {
                "validation_nll": [round(v, 6) for v in history],
                "best_validation_nll": round(best_nll, 6),
                "best_metrics": {k: round(v, 5) for k, v in metrics.items()},
                "demonstration_rows": int(reader.manifest.rows),
                "engine_key": reader.manifest.engine_key,
            },
        },
    )
    write_actor_artifact(
        out_dir,
        actor.state_dict(),
        spec,
        probe=ProbeSet(rows=probe_rows, log_probs=log_probs),
    )
    write_policy_record(out_dir, run.spec, learner.config.net)
    write_environment_record(out_dir, learner.environment)
    return artifact_digest(out_dir)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--demos-dir", default="/tmp/rg_runs/demos")
    p.add_argument("--out-dir", default="/tmp/rg_runs/human_clone")
    p.add_argument("--ckpt", default="/tmp/rg_runs/clone_ckpt.pt")
    p.add_argument("--total-epochs", type=int, default=8)
    p.add_argument("--run-epochs", type=int, default=3, help="Epochs to run in this invocation (resumable!)")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1.2e-3)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--channels", type=int, default=32)
    p.add_argument("--blocks", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    demos_root = Path(args.demos_dir)
    manifest = next(demos_root.glob("*/manifest.json"), None)
    if manifest is None:
        if (demos_root / "manifest.json").exists():
            demos_path = demos_root
        else:
            raise FileNotFoundError(f"No manifest.json under {demos_root}")
    else:
        demos_path = manifest.parent

    learner = make_learner(
        "/tmp/rg_runs/clone_cfg",
        trunk_channels=args.channels,
        trunk_blocks=args.blocks,
        resume=False,
    )
    config = learner.config
    reader = ShardReader(demos_path, ShardContext.of_config(config), cache="auto")

    with tempfile.TemporaryDirectory() as scratch:
        run = LearningCoordinator(
            config,
            device=learner.device,
            resume=None,
            run_dir=Path(scratch) / "run",
            printer=lambda _line: None,
            install_signal_handler=False,
        )
        with run:
            torch.manual_seed(args.seed)
            codec = run.row_codec()
            actor = run.model.actor
            optimizer = torch.optim.AdamW(
                actor.parameters(), lr=args.lr, weight_decay=args.weight_decay
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, args.total_epochs), eta_min=args.lr * 0.05
            )

            rows = int(reader.manifest.rows)
            held = int(reader.manifest.validation_rows)
            print(
                f"RoyaleImitate Pro Clone: {rows:,} rows ({rows - held:,} train, {held:,} val) "
                f"| ch={args.channels} blk={args.blocks} params={sum(x.numel() for x in actor.parameters()):,} "
                f"| threads={torch.get_num_threads()}",
                flush=True,
            )
            print(reader.plan_cache(codec).said, flush=True)

            start_epoch = 0
            best_nll = math.inf
            best_state = copy.deepcopy(actor.state_dict())
            best_metrics: dict[str, float] = {}
            history: list[float] = []

            ckpt_path = Path(args.ckpt)
            if args.resume and ckpt_path.exists():
                ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                actor.load_state_dict(ck["actor"])
                optimizer.load_state_dict(ck["optimizer"])
                scheduler.load_state_dict(ck["scheduler"])
                start_epoch = int(ck["epoch"])
                best_nll = float(ck["best_nll"])
                best_state = ck["best_state"]
                best_metrics = ck.get("best_metrics", {})
                history = list(ck.get("history", []))
                print(
                    f"Resumed from epoch {start_epoch}/{args.total_epochs} (best_nll={best_nll:.4f}, "
                    f"tile_err={best_metrics.get('tile_err', 99.0):.2f})",
                    flush=True,
                )
            else:
                m0 = evaluate_split(actor, reader, codec, args.batch_size, args.seed)
                history.append(m0["nll"])
                best_nll = m0["nll"]
                best_metrics = m0
                print(
                    f"Epoch 0/{args.total_epochs}: val_nll={m0['nll']:.4f} | gate={m0['gate_acc']*100:.1f}% "
                    f"| card@1={m0['card1']*100:.1f}% card@2={m0['card2']*100:.1f}% | tile_err={m0['tile_err']:.2f}",
                    flush=True,
                )

            end_epoch = min(args.total_epochs, start_epoch + args.run_epochs)
            for ep in range(start_epoch, end_epoch):
                t0 = time.monotonic()
                actor.train()
                tr_loss_sum = 0.0
                tr_w_sum = 0.0
                steps = 0
                for batch in reader.batches(
                    codec, split="train", batch_rows=args.batch_size, seed=args.seed, epoch=ep
                ):
                    dist = actor.distribution(batch.obs)
                    log_probs = dist.log_prob(batch.actions)
                    loss = -(log_probs * batch.weights).sum() / batch.weights.sum().clamp_min(1e-8)
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
                    optimizer.step()
                    tr_loss_sum += float(loss.detach()) * float(batch.weights.sum())
                    tr_w_sum += float(batch.weights.sum())
                    steps += 1
                scheduler.step()
                tr_nll = tr_loss_sum / max(tr_w_sum, 1e-8)

                m = evaluate_split(actor, reader, codec, args.batch_size, args.seed)
                history.append(m["nll"])
                improved = m["nll"] < best_nll
                if improved:
                    best_nll = m["nll"]
                    best_state = copy.deepcopy(actor.state_dict())
                    best_metrics = m

                dt = time.monotonic() - t0
                star = " *BEST*" if improved else ""
                print(
                    f"Epoch {ep+1:2d}/{args.total_epochs} ({dt:5.1f}s, {steps} batches): "
                    f"tr_nll={tr_nll:.4f} val_nll={m['nll']:.4f} | gate={m['gate_acc']*100:.1f}% "
                    f"| card@1={m['card1']*100:.1f}% card@2={m['card2']*100:.1f}% "
                    f"| tile_err={m['tile_err']:.2f}{star}",
                    flush=True,
                )

                # Save resumable checkpoint after EVERY epoch
                ckpt_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "epoch": ep + 1,
                        "actor": actor.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "best_nll": best_nll,
                        "best_state": best_state,
                        "best_metrics": best_metrics,
                        "history": history,
                    },
                    ckpt_path,
                )

            # Export official RoyaleImitate artifact from best_state
            actor.load_state_dict(best_state)
            out_dir = Path(args.out_dir)
            digest = export_imitate_artifact(
                out_dir, actor, run, learner, reader, codec, best_nll, history, best_metrics
            )
            print(
                f"\nOfficial RoyaleImitate clone artifact saved -> {out_dir}\n"
                f"  sha256   : {digest}\n"
                f"  best_nll : {best_nll:.4f} | card@1={best_metrics.get('card1',0)*100:.1f}% "
                f"| card@2={best_metrics.get('card2',0)*100:.1f}% | tile_err={best_metrics.get('tile_err',0):.2f} tiles",
                flush=True,
            )


if __name__ == "__main__":
    main()
