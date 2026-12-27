# CR FirstLight Hall-of-Fame AI v5.0

100% Free, Phone-Only Clash Royale AI combining **25-FPS On-Device ONNX Computer Vision** with the official Apache-2.0 **[FirstLight_CR](https://github.com/Jaasssoooonnnnn/FirstLight_CR)** 12.68M-parameter Hall-of-Fame neural policy!

## Architecture (v5.0 Hybrid)
- **Phone (`CRHog26Vision-v5.apk`):** Runs all 5 MIT ONNX vision models locally at 25 FPS (`units_tiles.onnx` 110 units, `card_embedder.onnx` 4 hand + Next card, `elixir_digits.onnx`, `tower_hp_digits.onnx`) — **ZERO screenshots uploaded**.
- **Cloud Brain (`firstlight_server/` on Render Free Tier):** Receives only a ~550-byte JSON board state every 250ms and runs official INT8-quantized `FirstLight_CR` (`4-layer 8-head Relation Graph Transformer + 512-dim LSTM + Spatial ResNet + FiLM Tile Decoder`):
  - **`HOF26` (`hog26-specialist1.pt`):** Auto-selected for Hog 2.6 — reached **Hall of Fame / Ultimate Champion** (`11W-1L` in `RoyaleSim`, `9W-0L = 100%` vs Push/Patient/Defend).
  - **`ProAll` (`General/checkpoint-step-00000460.pt`):** Auto-selected for **all 122 cards / any custom deck** (`3-0` & `1-0` vs Push in `RoyaleSim`).
- **Offline / Waking Fallback:** Seamless zero-lag fallback to local `ProUtilityBrain` while the server wakes up.

## Direct APK Download
Download the latest APK from [GitHub Releases (`v5.0-apk`)](https://github.com/nsnsbshsjsh7-hub/cr-hog26-vision/releases/tag/v5.0-apk).

## One-Click Free Deploy on Render (No Credit Card Required)
[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/nsnsbshsjsh7-hub/cr-hog26-vision)
