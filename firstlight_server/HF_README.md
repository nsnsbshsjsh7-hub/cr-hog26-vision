---
title: CR FirstLight Hall-of-Fame AI v5
emoji: 👑
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# CR FirstLight Hall-of-Fame Brain v5.0

Real-time Clash Royale neural decision server powered by [FirstLight_CR](https://github.com/Jaasssoooonnnnn/FirstLight_CR) (Apache-2.0):
- **HOF26 (`hog26-specialist1.pt`)**: 12.68M-parameter Relation Graph Transformer + 512-dim LSTM + Spatial ResNet that reached **Hall of Fame** with 2.6 Hog Cycle.
- **ProAll (`General/checkpoint-step-00000460.pt`)**: 12.68M-parameter general-purpose agent supporting **all 122 cards / any deck**.

Zero screenshots are uploaded — the Android companion app runs all 5 ONNX vision models locally at 25 FPS and sends only a ~600-byte JSON state to `POST /decide`.
