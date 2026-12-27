#!/usr/bin/env python3
"""Resumes CRProPolicyNet from /tmp/cr_train/best_model.pt for 8 cosine polish epochs,
runs live RoyaleSim evaluation + RL fine-tuning, and exports models_trained/cr_pro_policy.onnx."""
import os
import sys
import time

import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
from train_pro_policy import (
    CRProPolicyNet,
    GRID_W,
    MAX_UNITS,
    N_SCALARS,
    VOCAB_SIZE,
    augment_batch,
    build_spatial_kernel_table,
    eval_and_collect_rl,
)


def main():
    torch.set_num_threads(min(4, os.cpu_count() or 4))
    t0 = time.time()
    d = np.load("/tmp/cr_train/pro_dataset.npz", allow_pickle=True)
    vocab_names = [str(x) for x in d["vocab"].tolist()]
    N = len(d["y_play"])

    rng = np.random.default_rng(42)
    perm = rng.permutation(N)
    n_val = min(10000, int(N * 0.08))
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]
    tr_play = tr_idx[d["y_play"][tr_idx] == 1]
    tr_wait = tr_idx[d["y_play"][tr_idx] == 0]

    u_ids_all = torch.from_numpy(d["unit_ids"].astype(np.int64))
    u_feats_all = torch.from_numpy(d["unit_feats"].astype(np.float32))
    hand_all = torch.from_numpy(d["hand_ids"].astype(np.int64))
    sc_all = torch.from_numpy(d["scalars"].astype(np.float32))
    y_play_all = torch.from_numpy(d["y_play"].astype(np.float32))
    y_slot_all = torch.from_numpy(d["y_slot"].astype(np.int64))
    y_cell_all = torch.from_numpy(d["y_cell"].astype(np.int64))
    is_hog_all = torch.from_numpy(d["is_hog"].astype(np.float32))

    v_ui, v_uf, v_h, v_sc = u_ids_all[val_idx], u_feats_all[val_idx], hand_all[val_idx], sc_all[val_idx]
    v_yp, v_ys, v_yc = y_play_all[val_idx], y_slot_all[val_idx], y_cell_all[val_idx]

    model = CRProPolicyNet(vocab_size=VOCAB_SIZE, d=96, layers=2, heads=4, spatial_d=64)
    ckpt = "/tmp/cr_train/best_model.pt"
    assert os.path.exists(ckpt), f"Missing {ckpt}"
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    print(f"Resumed cleanly from {ckpt}!")

    soft_cells = build_spatial_kernel_table()
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-4)
    epochs = 6
    batch_size = 512
    waits_per_ep = int(len(tr_play) * 1.5)
    steps_per_ep = max(1, (len(tr_play) + waits_per_ep) // batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_ep, eta_min=1.0e-4)

    best_val_score = -1e9
    best_state = {k: v.clone() for k, v in model.state_dict().items()}

    for ep in range(1, epochs + 1):
        model.train()
        w_sub = rng.choice(tr_wait, size=min(waits_per_ep, len(tr_wait)), replace=False)
        ep_idx = np.concatenate([tr_play, w_sub])
        rng.shuffle(ep_idx)

        loss_sum, n_batches = 0.0, 0
        for start in range(0, len(ep_idx) - batch_size + 1, batch_size):
            idx = ep_idx[start : start + batch_size]
            ui, uf, hi, sc, yp, ys, yc = augment_batch(
                u_ids_all[idx], u_feats_all[idx], hand_all[idx], sc_all[idx],
                y_play_all[idx], y_slot_all[idx], y_cell_all[idx]
            )
            hog_w = 1.0 + 0.65 * is_hog_all[idx]

            g, u_out, h_emb, u_valid, pl, cl = model.encode_trunk(ui, uf, hi, sc)
            loss_gate = (F.binary_cross_entropy_with_logits(pl.squeeze(-1), yp, reduction="none") * hog_w).mean()

            pm = (yp > 0.5) & (ys >= 0) & (yc >= 0)
            if pm.any():
                cl_p = cl[pm].masked_fill(hi[pm] == 0, -1e4)
                loss_card = (F.cross_entropy(cl_p, ys[pm], reduction="none") * hog_w[pm]).mean()
                m_idx = torch.arange(pm.sum())
                chosen_emb = h_emb[pm][m_idx, ys[pm]].unsqueeze(1)
                chosen_cells = model.decode_cells(g[pm], u_out[pm], uf[pm], u_valid[pm], chosen_emb).squeeze(1)
                loss_cell = (-(soft_cells[yc[pm]] * F.log_softmax(chosen_cells, dim=-1)).sum(dim=-1) * hog_w[pm]).mean()
            else:
                loss_card = torch.tensor(0.0)
                loss_cell = torch.tensor(0.0)

            loss = 1.1 * loss_gate + 1.1 * loss_card + 0.9 * loss_cell
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
            sched.step()
            loss_sum += float(loss.item())
            n_batches += 1

        model.eval()
        with torch.no_grad():
            g_ok, g_tot, c_ok, c_top2, c_tot, dist_sum = 0, 0, 0, 0, 0, 0.0
            for s in range(0, len(val_idx), 1024):
                g_v, u_v, h_v, uv_v, pl, cl = model.encode_trunk(v_ui[s:s+1024], v_uf[s:s+1024], v_h[s:s+1024], v_sc[s:s+1024])
                pred_p = (pl.squeeze(-1) > 0).float()
                g_ok += int((pred_p == v_yp[s:s+1024]).sum().item())
                g_tot += len(pred_p)

                pm = (v_yp[s:s+1024] > 0.5) & (v_ys[s:s+1024] >= 0)
                if pm.any():
                    cl_p = cl[pm].masked_fill(v_sc[s:s+1024][pm, 5:9] < 0.5, -1e4)
                    pred_s = cl_p.argmax(dim=-1)
                    ys_m = v_ys[s:s+1024][pm]
                    yc_m = v_yc[s:s+1024][pm]
                    c_ok += int((pred_s == ys_m).sum().item())
                    top2 = cl_p.topk(2, dim=-1).indices
                    c_top2 += int(((top2[:, 0] == ys_m) | (top2[:, 1] == ys_m)).sum().item())
                    c_tot += int(pm.sum().item())

                    ch_emb = h_v[pm][torch.arange(pm.sum()), ys_m].unsqueeze(1)
                    c_logits = model.decode_cells(g_v[pm], u_v[pm], v_uf[s:s+1024][pm], uv_v[pm], ch_emb).squeeze(1)
                    pred_cell = c_logits.argmax(dim=-1)
                    dx = (pred_cell % GRID_W - yc_m % GRID_W).float()
                    dy = (pred_cell // GRID_W - yc_m // GRID_W).float()
                    dist_sum += float(torch.sqrt(dx * dx + dy * dy).sum().item())

            g_acc = g_ok / max(1, g_tot) * 100
            c_acc = c_ok / max(1, c_tot) * 100
            c2_acc = c_top2 / max(1, c_tot) * 100
            mean_tile_err = dist_sum / max(1, c_tot)
            val_score = c_acc + 0.5 * g_acc - 4.5 * mean_tile_err
            if val_score > best_val_score:
                best_val_score = val_score
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                torch.save(best_state, ckpt)
            print(f"Polish {ep:2d}/{epochs} | loss={loss_sum/max(1,n_batches):.3f} | gate={g_acc:.1f}% | card@1={c_acc:.1f}% card@2={c2_acc:.1f}% | tile_err={mean_tile_err:.2f} | {time.time()-t0:.0f}s")

    model.load_state_dict(best_state)
    print("\n--- Stage 2: Live RoyaleSim Arena Evaluation & Advantage-Weighted RL Fine-Tuning ---")
    w0, l0, d0, hp0, rl_rows = eval_and_collect_rl(model, vocab_names, n_games=20, sample_temp=0.0, seed_base=5000)
    print(f"Pre-RL RoyaleSim Benchmark (20 games): {w0}W - {l0}L - {d0}D | avg HP diff: {hp0:+.0f} | {time.time()-t0:.0f}s")

    _, _, _, _, exp_rows = eval_and_collect_rl(model, vocab_names, n_games=30, sample_temp=0.45, seed_base=7000)
    all_rl = rl_rows + exp_rows
    if len(all_rl) >= 200:
        print(f"RL Fine-Tuning on {len(all_rl)} winning RoyaleSim decisions + pro anchors...")
        rl_ui = torch.from_numpy(np.stack([r[0] for r in all_rl]))
        rl_uf = torch.from_numpy(np.stack([r[1] for r in all_rl]))
        rl_hi = torch.from_numpy(np.stack([r[2] for r in all_rl]))
        rl_sc = torch.from_numpy(np.stack([r[3] for r in all_rl]))
        rl_yp = torch.tensor([r[4] for r in all_rl], dtype=torch.float32)
        rl_ys = torch.tensor([r[5] for r in all_rl], dtype=torch.int64)
        rl_yc = torch.tensor([r[6] for r in all_rl], dtype=torch.int64)

        rl_opt = torch.optim.AdamW(model.parameters(), lr=2.5e-4, weight_decay=1e-4)
        model.train()
        for _ in range(3):
            rp = rng.permutation(len(all_rl))
            for s in range(0, len(rp), 256):
                b = rp[s:s+256]
                anc = tr_idx[rng.integers(0, len(tr_idx), size=len(b))]
                ui = torch.cat([rl_ui[b], u_ids_all[anc]], dim=0)
                uf = torch.cat([rl_uf[b], u_feats_all[anc]], dim=0)
                hi = torch.cat([rl_hi[b], hand_all[anc]], dim=0)
                sc = torch.cat([rl_sc[b], sc_all[anc]], dim=0)
                yp = torch.cat([rl_yp[b], y_play_all[anc]], dim=0)
                ys = torch.cat([rl_ys[b], y_slot_all[anc]], dim=0)
                yc = torch.cat([rl_yc[b], y_cell_all[anc]], dim=0)

                g_r, u_r, h_r, uv_r, pl, cl = model.encode_trunk(ui, uf, hi, sc)
                lg = F.binary_cross_entropy_with_logits(pl.squeeze(-1), yp)
                pm = (yp > 0.5) & (ys >= 0) & (yc >= 0)
                if pm.any():
                    lc = F.cross_entropy(cl[pm].masked_fill(hi[pm] == 0, -1e4), ys[pm])
                    ce = h_r[pm][torch.arange(pm.sum()), ys[pm]].unsqueeze(1)
                    cc = model.decode_cells(g_r[pm], u_r[pm], uf[pm], uv_r[pm], ce).squeeze(1)
                    lcell = -(soft_cells[yc[pm]] * F.log_softmax(cc, dim=-1)).sum(-1).mean()
                else:
                    lc, lcell = torch.tensor(0.0), torch.tensor(0.0)
                loss = lg + lc + 0.8 * lcell
                rl_opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                rl_opt.step()

        w1, l1, d1, hp1, _ = eval_and_collect_rl(model, vocab_names, n_games=20, sample_temp=0.0, seed_base=5000)
        print(f"Post-RL RoyaleSim Benchmark (20 games): {w1}W - {l1}L - {d1}D | avg HP diff: {hp1:+.0f} | {time.time()-t0:.0f}s")
        if (w1, hp1) < (w0, hp0):
            print("Keeping higher-scoring pre-RL checkpoint.")
            model.load_state_dict(best_state)
        else:
            torch.save(model.state_dict(), ckpt)

    # Stage 3: Export ONNX & verify exact parity + latency!
    model.eval()
    os.makedirs("models_trained", exist_ok=True)
    onnx_path = "models_trained/cr_pro_policy.onnx"
    vocab_path = "models_trained/policy_vocab.txt"
    with open(vocab_path, "w", encoding="utf-8") as f:
        f.write("\n".join(vocab_names) + "\n")

    dummy_ui = torch.zeros((1, MAX_UNITS), dtype=torch.int64)
    dummy_uf = torch.zeros((1, MAX_UNITS, 8), dtype=torch.float32)
    dummy_hi = torch.tensor([[1, 2, 3, 4]], dtype=torch.int64)
    dummy_sc = torch.zeros((1, N_SCALARS), dtype=torch.float32)

    torch.onnx.export(
        model,
        (dummy_ui, dummy_uf, dummy_hi, dummy_sc),
        onnx_path,
        input_names=["unit_ids", "unit_feats", "hand_ids", "scalars"],
        output_names=["play_logit", "card_logits", "cell_logits"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    print(f"Exported ONNX policy: {onnx_path} ({os.path.getsize(onnx_path)/1e6:.2f} MB)")

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    with torch.no_grad():
        pt_out = model(v_ui[:1], v_uf[:1], v_h[:1], v_sc[:1])
    ort_in = {
        "unit_ids": v_ui[:1].numpy(),
        "unit_feats": v_uf[:1].numpy(),
        "hand_ids": v_h[:1].numpy(),
        "scalars": v_sc[:1].numpy(),
    }
    ort_out = sess.run(["play_logit", "card_logits", "cell_logits"], ort_in)
    max_diff = max(float(np.abs(p.numpy() - o).max()) for p, o in zip(pt_out, ort_out))
    t_b = time.perf_counter()
    for _ in range(100):
        sess.run(["play_logit", "card_logits", "cell_logits"], ort_in)
    ms = (time.perf_counter() - t_b) / 100 * 1000
    print(f"ONNX Parity max_diff={max_diff:.6f} | Latency={ms:.2f} ms/frame | TOTAL={time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
