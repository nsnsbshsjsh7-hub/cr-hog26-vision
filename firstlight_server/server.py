"""Ultra-lean FastAPI server for the v5.2 Hall-of-Fame FirstLight_CR Brain (Render Free Tier 512MB).

Binds port immediately (<1s) while loading the INT8 Hall-of-Fame FirstLight_CR model in a background thread
so Render health checks NEVER time out on 0.1 vCPU free instances!
Build: v5.2-fast-cached-live
"""
from __future__ import annotations

import os
import threading
import time
from collections import deque
from typing import Any, Dict, Optional

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

FIRSTLIGHT_ROOT = os.environ.get("FIRSTLIGHT_ROOT", "/app/FirstLight_CR")
HOG26_CKPT = os.environ.get(
    "HOG26_CKPT",
    f"{FIRSTLIGHT_ROOT}/checkpoints/2_6hog_expert/hog26-specialist1.pt",
)
GENERAL_CKPT = os.environ.get(
    "GENERAL_CKPT",
    f"{FIRSTLIGHT_ROOT}/checkpoints/General/checkpoint-step-00000460.pt",
)
NUM_THREADS = int(os.environ.get("TORCH_THREADS", "1"))
GATE_THRESH = float(os.environ.get("GATE_THRESH", "0.28"))

app = FastAPI(title="CR FirstLight Hall-of-Fame Brain v5.4")
TRACE: deque[Dict[str, Any]] = deque(maxlen=40)

_brain_lock = threading.Lock()
_brain: Optional[Any] = None
_brain_err: str = ""
_loading: bool = False


def _load_brain_bg() -> None:
    global _brain, _brain_err, _loading
    try:
        from firstlight_server.firstlight_brain import FirstLightBrainManager
        mgr = FirstLightBrainManager(
            hog26_ckpt=HOG26_CKPT,
            general_ckpt=GENERAL_CKPT,
            num_threads=NUM_THREADS,
            gate_thresh=GATE_THRESH,
        )
        with _brain_lock:
            _brain = mgr
            _brain_err = ""
        print(f"[FirstLight v5.4] Ready in {mgr.load_sec:.2f}s!", flush=True)
    except Exception as e:
        with _brain_lock:
            _brain_err = f"{type(e).__name__}: {e}"
        print(f"[FirstLight v5.4] Load error: {_brain_err}", flush=True)
    finally:
        _loading = False


@app.on_event("startup")
def _on_startup() -> None:
    global _loading
    if _brain is None and not _loading:
        _loading = True
        threading.Thread(target=_load_brain_bg, daemon=True).start()


def _get_brain() -> Optional[Any]:
    with _brain_lock:
        return _brain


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
    mgr = _get_brain()
    return {
        "ok": True,
        "version": "5.4" if mgr is not None else "loading",
        "ready": mgr is not None,
        "loading": _loading,
        "error": _brain_err,
        "models": list(mgr.models.keys()) if mgr is not None else [],
        "load_sec": round(mgr.load_sec, 2) if mgr is not None else 0.0,
        "sessions": mgr.active_sessions_count() if mgr is not None else 0,
    }


@app.get("/trace")
def trace() -> list[Dict[str, Any]]:
    return list(TRACE)


@app.post("/reset")
def reset(req: ResetRequest) -> Dict[str, Any]:
    mgr = _get_brain()
    if mgr is not None:
        mgr.reset_session(req.sid)
    return {"ok": True, "sid": req.sid}


@app.post("/decide")
def decide(req: DecideRequest) -> JSONResponse:
    mgr = _get_brain()
    if mgr is None:
        return JSONResponse(
            status_code=503,
            content={"a": "wait", "s": -1, "err": _brain_err or "loading"},
        )
    payload = req.model_dump()
    res = mgr.decide(payload)
    if res["a"] == "play" or (len(TRACE) == 0) or (req.tick % 20 == 0):
        def _fmt_u(u: list[Any]) -> str:
            base = f"{u[0]}@{u[1]},{u[2]}"
            return f"{base}({int(float(u[6])*100)}%)" if len(u) > 6 else base
        TRACE.append({
            "t": round(time.time(), 1),
            "sid": req.sid,
            "tick": req.tick,
            "el": round(req.el, 2),
            "hand": req.hand,
            "rdy": req.rdy,
            "next": req.next,
            "en": len(req.en),
            "al": len(req.al),
            "en_u": [_fmt_u(u) for u in req.en[:8] if len(u) >= 3],
            "al_u": [_fmt_u(u) for u in req.al[:6] if len(u) >= 3],
            "ehp": req.ehp,
            "ahp": req.ahp,
            **res,
        })
    return JSONResponse(content=res)


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    mgr = _get_brain()
    st = "نشط وجاهز 100% 👑 (محرك v5.4 الاحترافي — تخطيط وهدوء + رؤية دقيقة)" if mgr is not None else ("جاري تحميل نموذج FirstLight..." if _loading else f"خطأ: {_brain_err}")
    sess_n = mgr.active_sessions_count() if mgr is not None else 0
    return f"""<!doctype html><html dir="rtl" lang="ar"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>CR FirstLight Hall-of-Fame AI v5.4</title>
<style>
body{{font-family:system-ui,sans-serif;background:#090e1a;color:#f8fafc;margin:0 auto;padding:18px;max-width:680px}}
.card{{background:#111c33;border:1px solid #233554;border-radius:14px;padding:16px;margin-bottom:14px}}
h1{{margin:0 0 8px;font-size:20px;color:#38bdf8}}
.ok{{color:#4ade80;font-weight:700}}
code{{background:#020617;padding:2px 6px;border-radius:6px;direction:ltr;display:inline-block}}
</style></head><body>
<div class="card">
<h1>CR FirstLight Hall-of-Fame Brain v5.4</h1>
<div class="ok">{st}</div>
<p>النموذج 1: <code>HOF26</code> (Hog 2.6 Specialist — وصل لقاعة المشاهير Hall of Fame)</p>
<p>النموذج 2: <code>ProAll</code> (General — محترف في جميع الـ 122 بطاقة وأي تشكيلة)</p>
<p>الجلسات النشطة الآن: <b>{sess_n}</b></p>
</div>
<div class="card">
<div>نقطة القرار: <code>POST /decide</code> (600 بايت فقط — بدون إرسال أي صور!)</div>
<div style="margin-top:6px">فحص الجاهزية: <code>GET /health</code> | سجل القرارات: <code>GET /trace</code></div>
</div></body></html>"""
