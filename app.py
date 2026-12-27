import base64, time
from collections import deque
import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from brain import decide
from vision import parse, tile_pct

class Req(BaseModel):
    img: str

app = FastAPI(title="CR Hog 2.6 Vision AI")
TRACE = deque(maxlen=25)

@app.get("/health")
def health():
    return {"ok": True}

@app.get("/trace")
def trace():
    return list(TRACE)

@app.post("/act")
def act(req: Req):
    t0 = time.time()
    bgr = cv2.imdecode(np.frombuffer(base64.b64decode(req.img), np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        return {"a": "wait", "s": -1, "x": 50, "y": 50, "sp": 0, "r": "Bad img"}
    st = parse(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    mv = decide(st)
    out = {
        "a": mv["a"], "s": mv["s"], "x": mv["x"], "y": mv["y"], "sp": mv["sp"],
        "r": mv["r"], "el": st["elixir"], "hand": st["hand"],
        "en": len(st["enemies"]), "al": len(st["allies"]), "ms": int((time.time() - t0) * 1000),
    }
    TRACE.append({**out, "t": round(time.time(), 1), "enemies": st["enemies"][:5], "rdy": st["ready"]})
    return out

@app.post("/debug")
async def dbg(file: UploadFile = File(...)):
    t0 = time.time()
    bgr = cv2.imdecode(np.frombuffer(await file.read(), np.uint8), cv2.IMREAD_COLOR)
    st = parse(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    mv = decide(st)
    h, w = bgr.shape[:2]
    for u in st["enemies"]:
        px, py = tile_pct(u["x"], u["y"], st["tall"])
        cv2.circle(bgr, (int(w * px / 100), int(h * py / 100)), 14, (60, 40, 255), 3)
        cv2.putText(bgr, f"{u['u']}", (max(4, int(w*px/100)-35), max(18, int(h*py/100)-16)), 0, 0.55, (60,40,255), 2)
    for u in st["allies"]:
        px, py = tile_pct(u["x"], u["y"], st["tall"])
        cv2.circle(bgr, (int(w * px / 100), int(h * py / 100)), 14, (255, 190, 40), 3)
    if mv["a"] == "play":
        cv2.circle(bgr, (int(w * mv["x"] / 100), int(h * mv["y"] / 100)), 22, (0, 255, 255), 4)
        cv2.putText(bgr, f"PLAY: {mv['r']}", (12, 38), 0, 0.85, (0, 255, 255), 3)
    _, j = cv2.imencode(".jpg", cv2.resize(bgr, (420, int(420 * h / w))), [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    return {
        "decision": mv, "elixir": st["elixir"], "hand": st["hand"], "ready": st["ready"],
        "enemy_hp": st["enemy_hp"], "enemies": st["enemies"], "allies": st["allies"],
        "ms": int((time.time() - t0) * 1000),
        "preview": "data:image/jpeg;base64," + base64.b64encode(j.tobytes()).decode(),
    }

@app.get("/", response_class=HTMLResponse)
def home():
    return """<!doctype html><html dir="rtl" lang="ar"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>CR Hog 2.6 Vision AI</title>
<style>
body{font-family:system-ui,sans-serif;background:#0f172a;color:#f8fafc;margin:0 auto;padding:14px;max-width:700px}
.c{background:#1e293b;border-radius:14px;padding:14px;margin-bottom:12px;border:1px solid #334155}
h1{font-size:19px;margin:0 0 6px;color:#38bdf8}h2{font-size:15px;margin:0 0 8px;color:#fbbf24}
button{background:#2563eb;color:#fff;border:0;border-radius:10px;padding:10px 16px;font-weight:700;font-size:14px;cursor:pointer}
pre{background:#020617;color:#a7f3d0;padding:10px;border-radius:10px;overflow:auto;direction:ltr;text-align:left;font-size:11px;max-height:240px}
img{max-width:100%;border-radius:10px;margin-top:8px;display:none}
</style></head><body>
<div class="c"><h1>CR Hog 2.6 Computer Vision AI</h1>
<div style="color:#4ade80;font-weight:700">شغال 100% — 5 نماذج ONNX (110 جندي + 183 بطاقة + الإكسير + دم الأبراج)</div></div>
<div class="c"><h2>1) انسخ سكربت AutoX.js الجاهز بالرابط تلقائياً</h2>
<button onclick="cp()">نسخ سكربت AutoX.js (2.5 KB فقط)</button>
<span id="ok" style="margin-right:10px;color:#4ade80;font-weight:700"></span>
<pre id="code"></pre></div>
<div class="c"><h2>2) اختبر الرؤية الحاسوبية على أي لقطة شاشة</h2>
<input type="file" id="f" accept="image/*" onchange="tst()">
<pre id="out" style="display:none"></pre><img id="pv"></div>
<script>
const BASE = window.location.origin;
const JS = `var SERVER = "${BASE}";
auto.waitFor();
if(!requestScreenCapture(false)){toast("Allow capture");exit();}
var R=Math.round,I=images,w=device.width,h=device.height;
if(w>h){var t=w;w=h;h=t;}
var C={cy:R(h*.905),cx:[R(w*.312),R(w*.5),R(w*.688),R(w*.875)]};
var S={run:0,au:0,act:0,nb:0};
function cl(v,a,b){return Math.max(a,Math.min(b,R(v)));}
function st(t){ui.run(function(){try{win.st.setText(""+t);}catch(e){}});}
function play(s,x,y,sp){
if(s<0||s>3)return;
press(cl(C.cx[s]+random(-8,8),10,w-10),cl(C.cy+random(-8,8),10,h-10),random(65,90));
sleep(random(135,170));
press(cl(w*x/100+random(-6,6),R(w*.1),R(w*.9)),cl(h*y/100+random(-6,6),R(h*(sp?.18:.465)),R(h*.76)),random(65,90));
S.act=Date.now();
}
function lobby(im){
var iw=im.getWidth(),ih=im.getHeight();
var ok=I.findColor(im,"#38A3FF",{region:[R(iw*.3),R(ih*.8),R(iw*.4),R(ih*.13)],threshold:32});
if(ok){st("OK");click(ok.x,ok.y);sleep(1800);return;}
var bt=I.findColor(im,"#FFBC18",{region:[R(iw*.25),R(ih*.68),R(iw*.5),R(ih*.16)],threshold:32});
if(bt){st("Battle");click(bt.x,bt.y);sleep(3000);}
}
threads.start(function(){
while(true){
if(!S.run){sleep(300);continue;}
var im=captureScreen();if(!im){sleep(250);continue;}
try{
var sc=I.scale(im,0.45,0.45),b64=I.toBase64(sc,"jpg",72);sc.recycle();
var res=http.postJson(SERVER+"/act",{img:b64});
if(!res||res.statusCode!=200){st("ERR "+(res?res.statusCode:0));sleep(700);continue;}
var d=JSON.parse(res.body.string());
if(d.a=="play"&&Date.now()-S.act>=850){
S.nb=0;st(d.r+" ("+d.ms+"ms)");play(d.s,d.x,d.y,d.sp);
}else if(d.a=="wait"){S.nb=0;st(d.r+" | En:"+d.en);}
else{S.nb++;st("Lobby("+S.nb+")");if(S.au&&S.nb>=4)lobby(im);}
}catch(e){st("Wake/Net...");sleep(900);}
sleep(220);
}
});
var win=floaty.window(
<vertical bg="#CC111827" padding="5">
<text id="st" text="CV Hog 2.6" textColor="#FFFFFF" textSize="11sp"/>
<horizontal>
<button id="go" text="Start" textSize="10sp" w="62dp" h="32dp"/>
<button id="au" text="Auto:0" textSize="10sp" w="62dp" h="32dp"/>
<button id="ex" text="X" textSize="10sp" w="44dp" h="32dp"/>
</horizontal>
</vertical>
);
win.setPosition(15,110);win.exitOnClose();
win.go.click(function(){S.run=!S.run;S.nb=0;ui.run(function(){win.go.setText(S.run?"Stop":"Start");});st(S.run?"CV ON":"Paused");});
win.au.click(function(){S.au=!S.au;ui.run(function(){win.au.setText(S.au?"Auto:1":"Auto:0");});});
win.ex.click(function(){S.run=0;try{win.close();}catch(e){}exit();});
setInterval(function(){},1000);
// END`;
document.getElementById("code").textContent = JS;
function cp(){navigator.clipboard.writeText(JS);document.getElementById("ok").textContent="تم النسخ!";}
async function tst(){
const fd=new FormData();fd.append("file",document.getElementById("f").files[0]);
const d=await(await fetch("/debug",{method:"POST",body:fd})).json();
const p=document.getElementById("pv");p.src=d.preview;p.style.display="block";
delete d.preview;const o=document.getElementById("out");o.textContent=JSON.stringify(d,null,2);o.style.display="block";
}
</script></body></html>"""
