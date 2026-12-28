"""Build-time exporter for 100% On-Device Offline FirstLight_CR + FL-Royale Android APK (v6.0).

Executed automatically in GitHub Actions (or locally):
  1. Fetches FirstLight_CR (`native_runner/` + `hog26-specialist2.pt` + `General/checkpoint-step-00000460.pt`)
     and FL-Royale (`research/mobile_inference/`, `on_device/python/`, `tools/stage_mobile_semantics.py`)
     if not already present in `/tmp`.
  2. Stages FL-Royale's pure-NumPy `native_runner` + `firstlight_numpy.py` (2.8 MB, ZERO PyTorch!)
     into `android/app/src/main/python/` for Chaquopy.
  3. Freezes static catalog encoders (`_freeze_static_catalog_caches`, 4.3x speedup, exact FP32),
     exports BOTH `hog26-specialist2.pt` (strongest passive Hall-of-Fame Hog 2.6 specialist!)
     and `General/checkpoint-step-00000460.pt` (all 122 cards!) into single-pass Android ONNX
     (returning p_act, win_val, best deploy action, and next 512-dim LSTM state), applies
     FL-Royale's `patch_bool_where`, and dynamic-quantizes MatMul weights to QUInt8 (~30.9 MB, ~20ms CPU!).
  4. Saves `v4_hog26_s2_int8.onnx`, `v4_general_int8.onnx`, `abi_schema.json`, and `abi_io.json`
     into `android/app/src/main/assets/firstlight/` and verifies zero-NaN ORT execution.
"""
from __future__ import annotations

import dataclasses
import json
import pathlib
import shutil
import ssl
import subprocess
import sys
import tarfile
import time
import types
import urllib.request

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
ASSETS_FL_DIR = REPO_ROOT / "android" / "app" / "src" / "main" / "assets" / "firstlight"
PYTHON_SRC_DIR = REPO_ROOT / "android" / "app" / "src" / "main" / "python"

FIRSTLIGHT_DIR = pathlib.Path("/tmp/FirstLight_CR")
FL_ROYALE_DIR = pathlib.Path("/tmp/FL-Royale")

FL_CR_TAR = "https://github.com/Jaasssoooonnnnn/FirstLight_CR/archive/refs/heads/main.tar.gz"
FL_ROYALE_GIT = "https://github.com/Jaasssoooonnnnn/FL-Royale.git"
NEEDED_CKPTS = {
    "checkpoints/2_6hog_expert/hog26-specialist2.pt",
    "checkpoints/General/checkpoint-step-00000460.pt",
}


def ensure_sources() -> None:
    if not all((FIRSTLIGHT_DIR / p).is_file() for p in NEEDED_CKPTS) or not (FIRSTLIGHT_DIR / "native_runner").is_dir():
        print(f"[v6.0] Streaming FirstLight_CR from {FL_CR_TAR}...", flush=True)
        ctx = ssl.create_default_context()
        req = urllib.request.Request(FL_CR_TAR, headers={"User-Agent": "CRFirstLightV6/1.0"})
        with urllib.request.urlopen(req, timeout=300, context=ctx) as resp:
            with tarfile.open(fileobj=resp, mode="r|gz") as tf:
                for m in tf:
                    if not m.isfile():
                        continue
                    parts = m.name.split("/", 1)
                    if len(parts) < 2:
                        continue
                    rel = parts[1]
                    if rel.startswith("native_runner/") or rel in NEEDED_CKPTS:
                        dest = FIRSTLIGHT_DIR / rel
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        src = tf.extractfile(m)
                        if src is None:
                            continue
                        with src, open(dest, "wb") as dst:
                            shutil.copyfileobj(src, dst, length=1 << 16)
        print("[v6.0] FirstLight_CR extracted cleanly.", flush=True)

    if not (FL_ROYALE_DIR / "research" / "mobile_inference" / "export_catalog_onnx.py").is_file():
        if FL_ROYALE_DIR.exists():
            shutil.rmtree(FL_ROYALE_DIR)
        print(f"[v6.0] Cloning FL-Royale from {FL_ROYALE_GIT}...", flush=True)
        subprocess.run(["git", "clone", "--depth", "1", FL_ROYALE_GIT, str(FL_ROYALE_DIR)], check=True)


def stage_numpy_semantics() -> None:
    sys.path.insert(0, str(FL_ROYALE_DIR / "tools"))
    bc = types.ModuleType("build_config")
    bc.ROOT = FL_ROYALE_DIR
    bc.load = lambda: {"firstlight_cr": FIRSTLIGHT_DIR}
    sys.modules["build_config"] = bc

    build_sem = FL_ROYALE_DIR / "build" / "mobile-semantics"
    if build_sem.exists():
        shutil.rmtree(build_sem)
    import stage_mobile_semantics  # noqa: F401

    PYTHON_SRC_DIR.mkdir(parents=True, exist_ok=True)
    # Copy pure-NumPy firstlight_numpy.py + staged native_runner/ package into Chaquopy python src dir
    shutil.copyfile(build_sem / "firstlight_numpy.py", PYTHON_SRC_DIR / "firstlight_numpy.py")
    dst_nr = PYTHON_SRC_DIR / "native_runner"
    if dst_nr.exists():
        shutil.rmtree(dst_nr)
    shutil.copytree(build_sem / "native_runner", dst_nr)
    # Copy shared card_catalog.py
    shutil.copyfile(REPO_ROOT / "firstlight_server" / "card_catalog.py", PYTHON_SRC_DIR / "card_catalog.py")
    print(f"[v6.0] Staged pure-NumPy native_runner + firstlight_numpy into {PYTHON_SRC_DIR}", flush=True)


def export_models() -> None:
    sys.path.insert(0, str(FIRSTLIGHT_DIR))
    sys.path.insert(0, str(FL_ROYALE_DIR / "research" / "mobile_inference"))
    sys.path.insert(0, str(REPO_ROOT))

    pm = types.ModuleType("pytest")
    pm.mark = types.SimpleNamespace(
        parametrize=lambda *a, **k: (lambda f: f),
        skipif=lambda *a, **k: (lambda f: f),
    )
    sys.modules["pytest"] = pm
    bc = types.ModuleType("build_config")
    bc.ROOT = FL_ROYALE_DIR
    bc.load = lambda: {"firstlight_cr": FIRSTLIGHT_DIR}
    sys.modules["build_config"] = bc

    from export_catalog_onnx import patch_bool_where
    from firstlight_server.firstlight_brain import _freeze_static_catalog_caches
    from mobile_shadow import MobileShadowCandidateLegality
    from native_runner.training.v4 import model as model_module
    from native_runner.training.v4.policy_session import load_policy_v4
    from native_runner.training.v4.tensors import CANDIDATE_DEPLOY, RecurrentPolicyStateV4
    from probe_export import flatten, reconstruct
    from schema import representative_batch

    class FastProFlatPolicy(torch.nn.Module):
        def __init__(self, model: torch.nn.Module, template):
            super().__init__()
            self.model = model
            self.template = template

        def forward(self, *inputs):
            batch, used = reconstruct(self.template, inputs, 0, True)
            hidden, cell, episode_start = inputs[used : used + 3]
            episode_start = episode_start.bool()
            state = RecurrentPolicyStateV4(hidden=hidden, cell=cell)
            context = self.model.forward(batch, state, episode_start=episode_start, validate=False)
            gate_logits = self.model.gate_head(context.policy_context)
            p_act = torch.softmax(gate_logits, dim=-1)[:, 1]
            win_val = context.value

            deploy = batch.candidates.variant == CANDIDATE_DEPLOY
            forced_candidates = dataclasses.replace(batch.candidates, mask=batch.candidates.mask & deploy)
            forced_batch = dataclasses.replace(batch, candidates=forced_candidates)
            output = self.model.act_after_preselected_act(forced_batch, context, validate=False)
            act = output.actions
            return (
                p_act,
                win_val,
                act.candidate_index,
                act.candidate_uid,
                act.target_cell,
                act.delay_offset_bin,
                context.next_state.hidden,
                context.next_state.cell,
            )

    ASSETS_FL_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = pathlib.Path("/tmp/fl_v6_export")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    schema_src = FL_ROYALE_DIR / "research" / "mobile_inference" / "production_tensor_schema_uint8.json"
    shutil.copyfile(schema_src, ASSETS_FL_DIR / "abi_schema.json")

    io_written = False
    for tag, ckpt_rel, out_name in [
        ("hog26_s2", "checkpoints/2_6hog_expert/hog26-specialist2.pt", "v4_hog26_s2_int8.onnx"),
        ("general", "checkpoints/General/checkpoint-step-00000460.pt", "v4_general_int8.onnx"),
    ]:
        t0 = time.perf_counter()
        loaded = load_policy_v4(str(FIRSTLIGHT_DIR / ckpt_rel), device="cpu")
        model = loaded.model
        _freeze_static_catalog_caches(model)
        for m in model.modules():
            m._non_persistent_buffers_set.clear()

        batch = representative_batch()
        leaves: list[torch.Tensor] = []
        flatten(batch, leaves)
        leaves = [x.to(torch.uint8) if x.dtype == torch.bool else x for x in leaves]
        st0 = model.initial_state(1)
        args = tuple(leaves) + (st0.hidden, st0.cell, torch.tensor([1], dtype=torch.uint8))
        assert len(args) == 92

        prev_shadow = model_module.ShadowCandidateLegality
        model_module.ShadowCandidateLegality = MobileShadowCandidateLegality
        try:
            wrapper = FastProFlatPolicy(model, batch).eval()
            with torch.no_grad():
                eager = wrapper(*args)
                exported = torch.export.export(wrapper, args, strict=False)
                g_out = exported.module()(*args)
            max_diff = max(float((a.float() - b.float()).abs().max()) for a, b in zip(eager, g_out))
            assert max_diff == 0.0, f"Export parity failed: {max_diff}"

            raw_p = tmp_dir / f"{tag}_raw.onnx"
            fp32_p = tmp_dir / f"{tag}_fp32.onnx"
            int8_p = ASSETS_FL_DIR / out_name
            torch.onnx.export(
                exported,
                args=args,
                f=str(raw_p),
                dynamo=True,
                opset_version=18,
                external_data=True,
                optimize=False,
                verify=False,
            )
            g = onnx.load(str(raw_p), load_external_data=True)
            patch_bool_where(g)
            onnx.save_model(g, str(fp32_p), save_as_external_data=False)
            quantize_dynamic(str(fp32_p), str(int8_p), weight_type=QuantType.QUInt8)
        finally:
            model_module.ShadowCandidateLegality = prev_shadow

        in_names = [n.name for n in g.graph.input]
        out_names = [n.name for n in g.graph.output]
        assert len(in_names) == 92 and len(out_names) == 8
        if not io_written:
            (ASSETS_FL_DIR / "abi_io.json").write_text(
                json.dumps({"inputs": in_names, "outputs": out_names}, indent=2),
                encoding="utf-8",
            )
            io_written = True

        # Smoke-verify INT8 model on ORT
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.log_severity_level = 3
        sess = ort.InferenceSession(str(int8_p), opts, providers=["CPUExecutionProvider"])
        feeds = {nm: arg.detach().cpu().numpy() for nm, arg in zip(in_names, args)}
        out = sess.run(None, feeds)
        act_eq = all(np.array_equal(out[k], eager[k].numpy()) for k in (2, 3, 4))
        assert act_eq, f"INT8 action parity mismatch on {tag}"
        assert not np.isnan(out[0]).any() and not np.isnan(out[6]).any()
        sz_mb = int8_p.stat().st_size / (1024 * 1024)
        print(f"[v6.0] Exported {out_name}: {sz_mb:.2f} MB, act_eq={act_eq}, elapsed={time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    ensure_sources()
    stage_numpy_semantics()
    export_models()
    print("[v6.0] ALL ON-DEVICE FIRSTLIGHT + FL-ROYALE ASSETS READY!", flush=True)
