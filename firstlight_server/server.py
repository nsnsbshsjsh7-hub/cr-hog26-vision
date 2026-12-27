"""Ultra-lean FastAPI server for the v5.0 Hall-of-Fame FirstLight_CR Brain (Hugging Face Spaces 16GB/2vCPU Free Tier).

Accepts ONLY ~600-byte JSON board states from the phone's local 25-FPS ONNX Vision Engine
(ZERO screenshots uploaded!) and responds in ~80-110ms with exact Hall-of-Fame card & tile decisions.
"""
from __future__ import annotations

import os
import time
from collections import deque
from typing import Any, Dict

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from firstlight_server.firstlight_brain import FirstLightBrainManager

FIRSTLIGHT_ROOT = os.environ.get("FIRSTLIGHT_ROOT", "/app/FirstLight_CR")
HOG26_CKPT = os.environ.get(
    "HOG26_CKPT",
    f"{FIRSTLIGHT_ROOT}/checkpoints/2_6hog_expert/hog26-specialist1.pt",
)
GENERAL_CKPT = os.environ.get(
    "GENERAL_CKPT",
    f"{FIRSTLIGHT_ROOT}/checkpoints/General/checkpoint-step-00000460.pt",
)
NUM_THREADS = int(os.environ.get("TORCH_THREADS", "2"))
GATE_THRESH = float(os.environ.get("GATE_THRESH", "0.22"))

brain = FirstLightBrainManager(
    hog26_ckpt=HOG26_CKPT,
    general_ckpt=GENERAL_CKPT,
    num_threads=NUM_THREADS,
    gate_thresh=GATE_THRESH,
)

app = FastAPI(title="CR FirstLight Hall-of-Fame Brain v5.0")
TRACE: deque[Dict[str, Any]] = deque(maxlen=40)


class DecideRequest(BaseModel):
    sid: str = Field(default="default")
    tick: int = Field(default=0)
    el: float = Field(default=5.0)
    hand: list[str] = Field(default_factory=lambda: ["blank", "blank", "blank", "blank"])
    next: str = Field(default="blank")
    deck: list[str] = Field(default_factory=list)
    rdy: list[int] = Field(default_factory=lambda: [1, 1, 1, 1])
    al: list[list[Any]] = Field(default_factory=list)
    en: list[list[Any]] = Field(default_factory=list)
    ehp: list[int] = Field(default_factory=lambda: [3052, 3052])
    ahp: list[int] = Field(default_factory=lambda: [3052, 3052])
    mode: str = Field(default="auto")


class ResetRequest(BaseModel):
    sid: str = Field(default="default")


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "ok": True,
        "version": "5.0",
        "models": ["HOF26 (hog26-specialist1)", "ProAll (General 122-card)"],
        "load_sec": round(brain.load_sec, 2),
        "sessions": brain.active_sessions_count(),
    }


@app.get("/trace")
def trace() -> list[Dict[str, Any]]:
    return list(TRACE)


@app.post("/reset")
def reset(req: ResetRequest) -> Dict[str, Any]:
    brain.reset_session(req.sid)
    return {"ok": True, "sid": req.sid}


@app.post("/decide")
def decide(req: DecideRequest) -> JSONResponse:
    payload = req.model_dump()
    res = brain.decide(payload)
    if res["a"] == "play" or (len(TRACE) == 0) or (req.tick % 20 == 0):
        TRACE.append({
            "t": round(time.time(), 1),
            "sid": req.sid,
            "tick": req.tick,
            "el": round(req.el, 1),
            "hand": req.hand,
            "next": req.next,
            "en": len(req.en),
            "al": len(req.al),
            **res,
        })
    return JSONResponse(content=res)


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    return f"""<!doctype html><html dir="rtl" lang="ar"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>CR FirstLight Hall-of-Fame AI v5.0</title>
<style>
body{{font-family:system-ui,sans-serif;background:#090e1a;color:#f8fafc;margin:0 auto;padding:18px;max-width:680px}}
.card{{background:#111c33;border:1px solid #233554;border-radius:14px;padding:16px;margin-bottom:14px}}
h1{{margin:0 0 8px;font-size:20px;color:#38bdf8}}
.ok{{color:#4ade80;font-weight:700}}
code{{background:#020617;padding:2px 6px;border-radius:6px;direction:ltr;display:inline-block}}
</style></head><body>
<div class="card">
<h1>CR FirstLight Hall-of-Fame Brain v5.0</h1>
<div class="ok">نشط 100% — يعمل الآن بنموذجَي FirstLight_CR (12.68M معامل + ذاكرة LSTM 512)</div>
<p>النموذج 1: <code>HOF26</code> (Hog 2.6 Specialist — وصل لقاعة المشاهير Hall of Fame)</p>
<p>النموذج 2: <code>ProAll</code> (General — محترف في جميع الـ 122 بطاقة وأي تشكيلة)</p>
<p>الجلسات النشطة الآن: <b>{brain.active_sessions_count()}</b> | زمن التحميل: <b>{brain.load_sec:.1f}s</b></p>
</div>
<div class="card">
<div>نقطة القرار: <code>POST /decide</code> (600 بايت فقط — بدون إرسال أي صور!)</div>
<div style="margin-top:6px">فحص الجاهزية: <code>GET /health</code> | سجل القرارات: <code>GET /trace</code></div>
</div></body></html>"""
