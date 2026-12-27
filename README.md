# CR FirstLight Hall-of-Fame AI v5.1

100% Free, Phone-Only Clash Royale AI combining **25-FPS On-Device ONNX Computer Vision** with the official Apache-2.0 **[FirstLight_CR](https://github.com/Jaasssoooonnnnn/FirstLight_CR)** 12.68M-parameter Hall-of-Fame neural policy!

## Architecture (v5.1 Fast Hybrid)
- **Phone (`CRHog26Vision-v5.1.apk`):** Runs all 5 MIT ONNX vision models locally at 25 FPS (`units_tiles.onnx` 110 units, `card_embedder.onnx` 4 hand + Next card, `elixir_digits.onnx`, `tower_hp_digits.onnx`) + `<4ms` Hybrid Emergency Reflex Co-Pilot for deep bridge rushes — **ZERO screenshots uploaded**.
- **Cloud Brain (`firstlight_server/` on Render Free Tier):** Receives only a ~550-byte JSON board state and runs official `FirstLight_CR` (`4-layer 8-head Relation Graph Transformer + 512-dim LSTM + Spatial ResNet + FiLM Tile Decoder`) with **exact FP32 static catalog caching (`4.3×–5.5×` faster CPU inference: `~28ms` per core!)**, INT8 dynamic quantization, and real-time cadence gating:
  - **`HOF26` (`hog26-specialist1.pt`):** Auto-selected for Hog 2.6 — reached **Hall of Fame / Ultimate Champion** (`6W-0L = 100%`, `12-0` crowns at realistic `750ms` cadence in `RoyaleSim`).
  - **`ProAll` (`General/checkpoint-step-00000460.pt`):** Auto-selected for **all 122 cards / any custom deck** (`6W-0L = 100%`, `16-0` crowns at realistic `750ms` cadence in `RoyaleSim`).
- **Offline / Waking Fallback:** Seamless zero-lag fallback to local `ProUtilityBrain` while the server wakes up.

## Direct APK Download
Download the latest APK from [GitHub Releases (`v5.1-apk`)](https://github.com/nsnsbshsjsh7-hub/cr-hog26-vision/releases/tag/v5.1-apk).

## One-Click Free Deploy on Render (No Credit Card Required)
[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/nsnsbshsjsh7-hub/cr-hog26-vision)
