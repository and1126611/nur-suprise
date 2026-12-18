"""판단 관련성 잣대 A 검수: 수용된 매칭 50건(차량 40·보행자 10, seed 0)을 BEV로 보고 맞음/틀림/판단 불가를 매기는 로컬 화면.

  python scripts/54_dr_review.py --render          # 50건 선택·그림 생성 (data/runs/surprise_v2/decision_rel/review/)
  python scripts/54_dr_review.py [--port 8771]     # → http://127.0.0.1:8771  (판정 즉시 review.csv 저장)

키: 1 맞음 · 2 틀림 · 3 판단 불가 · 0 취소 · ←/→ 이동 · J 다음 미판정 · M 메모. 127.0.0.1 에만 연다.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import tempfile
import threading
import warnings
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nursurp.utils.cfg import load_config, resolve  # noqa: E402

D = Path("data/runs/surprise_v2/decision_rel")
R = D / "review"
VERDICTS = ["correct", "wrong", "unsure"]


def render():
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["font.family"] = "AppleGothic"
    matplotlib.rcParams["axes.unicode_minus"] = False
    import matplotlib.pyplot as plt
    from nursurp.eval.render_bev import _frame_artists, agent_numbers
    from nursurp.io.loader import load_clip
    warnings.filterwarnings("ignore")
    cfg = load_config("configs/surprise_v2.yaml")
    M = pd.read_parquet(D / "matches.parquet")
    clips = pd.read_csv(resolve(cfg["v2"]["out_dir"]) / "dev_clips.csv").set_index("clip_token")
    acc = M[M.status == "수용"]
    pick = pd.concat([acc[acc.type == "vehicle"].sample(40, random_state=0), acc[acc.type == "pedestrian"].sample(10, random_state=0)])
    pick = pick.sample(frac=1, random_state=0).reset_index(drop=True)
    R.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, r in pick.iterrows():
        clip = load_clip(clips.loc[r.clip_token, "clip_dir"], cfg["schema"], with_reasoning=False)
        nums = agent_numbers(clip)
        tl = {f: dict(zip(g["lane_id"], g["status"])) for f, g in clip.tl.groupby("frame")}
        e = clip.ego[clip.ego.frame == r.frame].iloc[0]
        t = clip.agents[(clip.agents.track_id == r.track_id) & (clip.agents.frame == r.frame)].iloc[0]
        cx, cy = (e.x + t.x) / 2, (e.y + t.y) / 2
        half = max(22.0, float(np.hypot(t.x - e.x, t.y - e.y)) / 2 + 15)
        fig, ax = plt.subplots(figsize=(7, 7), dpi=100)
        _frame_artists(ax, clip, int(r.frame), nums, tl, highlight=r.track_id)
        L = half * 0.18
        ax.annotate("", (e.x + L * np.cos(e.yaw), e.y + L * np.sin(e.yaw)), xytext=(e.x, e.y),
                    arrowprops=dict(arrowstyle="-|>", color="#111", lw=2), zorder=20)
        ax.annotate("매칭 대상", (t.x, t.y), xytext=(t.x + half * 0.15, t.y + half * 0.2), fontsize=10, color="#c62828",
                    arrowprops=dict(arrowstyle="->", color="#c62828", lw=1.5), zorder=21,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#c62828", alpha=0.9))
        ax.set_xlim(cx - half, cx + half); ax.set_ylim(cy - half, cy + half); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"#{i + 1} 핵심 시점 프레임 {int(r.frame)} · 대상 번호 {nums.get(r.track_id, '?')}", fontsize=10)
        fn = f"{i + 1:03d}.png"
        fig.tight_layout(); fig.savefig(R / fn); plt.close(fig)
        rows.append({"rank": i + 1, "file": fn, "clip_token": r.clip_token, "frame": int(r.frame), "type": r.type, "track_id": r.track_id,
                     "track_no": nums.get(r.track_id, "?"), "name": r["name"], "loc": r["loc"], "behavior": r.behavior, "decision": r.long,
                     "dist_text": "" if pd.isna(r.dist_text) else r.dist_text, "dist_obs": round(r.dist_obs, 1), "lx": round(r.lx, 1), "ly": round(r.ly, 1),
                     "cost": round(r.cost, 3), "second": round(r.second, 3) if np.isfinite(r.second) else "", "verdict": "", "note": ""})
        print(i + 1, end=" ", flush=True)
    with open(R / "review.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)
    print("\n저장:", R / "review.csv")


class Store:
    def __init__(self, path):
        self.path, self.lock = path, threading.Lock()
        with open(path, newline="", encoding="utf-8") as f:
            r = csv.DictReader(f); self.cols, self.rows = list(r.fieldnames), list(r)

    def update(self, i, v, note):
        if v not in VERDICTS + [""]:
            raise ValueError(v)
        with self.lock:
            self.rows[i]["verdict"], self.rows[i]["note"] = v, note
            fd, tmp = tempfile.mkstemp(dir=self.path.parent, suffix=".csv")
            with os.fdopen(fd, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=self.cols, lineterminator="\n"); w.writeheader(); w.writerows(self.rows)
            os.replace(tmp, self.path)
            return self.rows[i]


PAGE = r"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><title>판단 핵심 객체 매칭 검수</title>
<style>
:root{--bg:#f6f7f9;--card:#fff;--ink:#1d2330;--mute:#667085;--line:#e3e6eb;--ok:#2e7d32;--err:#c62828;--uns:#6d6d6d}
*{box-sizing:border-box}body{margin:0;font:14px/1.5 -apple-system,BlinkMacSystemFont,"Apple SD Gothic Neo",sans-serif;background:var(--bg);color:var(--ink)}
header{display:flex;gap:16px;align-items:center;padding:10px 18px;background:var(--card);border-bottom:1px solid var(--line);position:sticky;top:0}
header h1{font-size:16px;margin:0}.counts span{margin-right:12px;color:var(--mute)}.counts b{color:var(--ink)}
main{display:grid;grid-template-columns:minmax(0,700px) 380px;gap:16px;padding:16px 18px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px}
#img{width:100%;border:1px solid var(--line);border-radius:6px}
.meta{display:grid;grid-template-columns:auto 1fr;gap:4px 12px;margin:8px 0}.meta dt{color:var(--mute)}.meta dd{margin:0}
.q{background:#f2f4f7;border-radius:8px;padding:8px 10px;margin:6px 0}
.btns{display:grid;gap:8px;margin:12px 0}button{font:inherit;padding:9px 10px;border-radius:8px;border:1px solid var(--line);background:#fff;cursor:pointer;text-align:left}
button.sel{color:#fff}button.v-correct.sel{background:var(--ok)}button.v-wrong.sel{background:var(--err)}button.v-unsure.sel{background:var(--uns)}
kbd{font:12px ui-monospace,monospace;border:1px solid var(--line);border-radius:4px;padding:0 5px;background:#f2f4f7}
textarea{width:100%;min-height:60px;font:inherit;border:1px solid var(--line);border-radius:8px;padding:8px}
.strip{display:flex;flex-wrap:wrap;gap:4px;margin-top:10px}.strip a{width:30px;height:26px;display:grid;place-items:center;border-radius:5px;border:1px solid var(--line);text-decoration:none;color:var(--ink);font-size:12px;background:#fff}
.strip a.cur{outline:2px solid var(--ink)}.strip a.correct{background:#e8f5e9}.strip a.wrong{background:#ffebee}.strip a.unsure{background:#eee}
.legend{font-size:12.5px;color:var(--mute)}.saved{color:var(--ok);font-size:12px;min-height:18px}.nav{display:flex;gap:8px;align-items:center;margin-bottom:8px}.nav .t{flex:1;font-weight:600}
</style></head><body>
<header><h1>판단 핵심 객체 매칭 검수</h1><div class="counts" id="counts"></div></header>
<main>
 <section class="card"><div class="nav"><button id="prev">← 이전</button><div class="t" id="title"></div><button id="next">다음 →</button></div>
  <img id="img" alt="BEV"><div class="strip" id="strip"></div></section>
 <aside><div class="card">
  <div><b>주석이 말한 핵심 객체</b></div><div class="q" id="q"></div>
  <dl class="meta" id="meta"></dl>
  <div class="btns" id="btns"></div><div><b>메모</b> <kbd>M</kbd></div><textarea id="note"></textarea><div class="saved" id="saved"></div></div>
  <div class="card legend" style="margin-top:12px"><b style="color:var(--ink)">질문: 빨간 화살표의 객체가 주석이 말한 그 객체인가?</b>
   <ul><li><b>맞음</b>: 위치(거리·방향·차로)와 행동 설명이 이 객체와 맞고, 더 맞는 다른 객체가 없음</li>
   <li><b>틀림</b>: 다른 객체가 더 맞음, 또는 위치·행동이 이 객체와 안 맞음</li>
   <li><b>판단 불가</b>: 그림만으로 구분 어려움 (메모에 이유)</li></ul>
   그림: 자차와 대상의 가운데가 중심, 위쪽이 지도 북쪽(자차 방향 아님). 검은 화살표 = 자차 진행 방향. 굵은 테두리 = 매칭 대상. 파란 상자 차량 · 주황 점 보행자.<br>
   키: <kbd>1</kbd> 맞음 <kbd>2</kbd> 틀림 <kbd>3</kbd> 판단 불가 <kbd>0</kbd> 취소 <kbd>←</kbd><kbd>→</kbd> <kbd>J</kbd> 다음 미판정</div></aside>
</main>
<script>
const V=["correct","wrong","unsure"],VK={correct:"맞음",wrong:"틀림",unsure:"판단 불가"};let rows=[],i=0,nt=null;const $=id=>document.getElementById(id);
async function load(){rows=await(await fetch("api/rows")).json();const h=parseInt(location.hash.slice(1));i=(h>=1&&h<=rows.length)?h-1:0;render();}
function counts(){const c={};V.forEach(v=>c[v]=0);let n=0;rows.forEach(r=>{if(r.verdict){c[r.verdict]++;n++;}});const j=c.correct+c.wrong;
 $("counts").innerHTML=`<span>판정 <b>${n}/${rows.length}</b></span>`+V.map(v=>`<span>${VK[v]} <b>${c[v]}</b></span>`).join("")+`<span>정확도(판단 가능 중) <b>${j?Math.round(100*c.correct/j):0}%</b></span>`;}
function render(){const r=rows[i];location.hash=String(i+1);$("title").textContent=`#${r.rank} / ${rows.length} · ${r.type==="vehicle"?"차량":"보행자"} · 대상 번호 ${r.track_no}`;
 $("img").src="img/"+encodeURIComponent(r.file);
 $("q").innerHTML=`<b>${r.name}</b><br>위치: ${r.loc}<br>행동: ${r.behavior||"—"}<br><span style="color:#667085">자차 결정: ${r.decision}</span>`;
 $("meta").innerHTML=[["문구 거리",r.dist_text?r.dist_text+" m":"정성 표현"],["대상 실제 중심 거리",r.dist_obs+" m"],["자차 기준 (앞+, 왼쪽+)",`앞 ${r.lx} m · 옆 ${r.ly} m`],["매칭 비용 / 2위",`${r.cost} / ${r.second||"—"}`]].map(([k,v])=>`<dt>${k}</dt><dd>${v}</dd>`).join("");
 $("btns").innerHTML=V.map((v,k)=>`<button class="v-${v}${r.verdict===v?" sel":""}" data-v="${v}"><kbd>${k+1}</kbd> ${VK[v]}</button>`).join("");
 $("btns").querySelectorAll("button").forEach(b=>b.onclick=()=>setV(b.dataset.v));$("note").value=r.note||"";$("saved").textContent="";
 $("strip").innerHTML=rows.map((x,k)=>`<a href="#${k+1}" class="${x.verdict}${k===i?" cur":""}">${k+1}</a>`).join("");
 $("strip").querySelectorAll("a").forEach((a,k)=>a.onclick=e=>{e.preventDefault();go(k);});counts();}
async function save(v,note){const r=await fetch("api/update",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({i,verdict:v,note})});
 if(!r.ok){$("saved").style.color="#c62828";$("saved").textContent="저장 실패";return false;}Object.assign(rows[i],await r.json());$("saved").style.color="";$("saved").textContent="저장됨 "+new Date().toLocaleTimeString();return true;}
async function setV(v){if(await save(v,$("note").value)){const k=i;render();if(v&&k<rows.length-1)setTimeout(()=>go(k+1),150);}}
function go(k){if(k<0||k>=rows.length)return;if(nt){clearTimeout(nt);nt=null;save(rows[i].verdict,$("note").value);}i=k;render();}
$("note").addEventListener("input",()=>{clearTimeout(nt);nt=setTimeout(()=>{nt=null;save(rows[i].verdict,$("note").value);},600);});
$("prev").onclick=()=>go(i-1);$("next").onclick=()=>go(i+1);
document.addEventListener("keydown",e=>{if(e.target.tagName==="TEXTAREA"){if(e.key==="Escape")e.target.blur();return;}
 if(e.key>="1"&&e.key<="3")setV(V[+e.key-1]);else if(e.key==="0")setV("");else if(e.key==="ArrowLeft")go(i-1);else if(e.key==="ArrowRight")go(i+1);
 else if(e.key.toLowerCase()==="j"){const k=rows.findIndex((r,k)=>k>i&&!r.verdict);go(k>=0?k:rows.findIndex(r=>!r.verdict));}else if(e.key.toLowerCase()==="m"){e.preventDefault();$("note").focus();}});
load();
</script></body></html>"""


def serve(port, no_browser):
    store = Store(R / "review.csv")
    root = R.resolve()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass

        def _send(self, code, body, ctype):
            b = body if isinstance(body, bytes) else body.encode()
            self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(b)))
            self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(b)

        def do_GET(self):
            p = urlparse(self.path).path
            if p in ("/", "/index.html"):
                return self._send(200, PAGE, "text/html; charset=utf-8")
            if p == "/api/rows":
                return self._send(200, json.dumps(store.rows, ensure_ascii=False), "application/json")
            if p.startswith("/img/"):
                f = (root / unquote(p[5:])).resolve()
                if f.parent == root and f.suffix == ".png" and f.is_file():
                    return self._send(200, f.read_bytes(), "image/png")
            self._send(404, "not found", "text/plain")

        def do_POST(self):
            try:
                d = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                i = int(d["i"]); assert 0 <= i < len(store.rows)
                self._send(200, json.dumps(store.update(i, str(d.get("verdict", "")), str(d.get("note", ""))[:2000]), ensure_ascii=False), "application/json")
            except Exception as e:  # noqa: BLE001
                self._send(400, f"{type(e).__name__}: {e}", "text/plain")

    url = f"http://127.0.0.1:{port}/"
    print(f"검수 화면: {url}  (저장: {R / 'review.csv'})")
    if not no_browser:
        webbrowser.open(url)
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--render", action="store_true"); ap.add_argument("--port", type=int, default=8771); ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    render() if a.render else serve(a.port, a.no_browser)
