"""기대 위반 P5·P6: 간소 사람 검토 — H2 놀라움 평정(60) + 실험 B 블라인드 검토(방식 5 × 상위 15, 클립당 1).

  python scripts/63_ev_review.py --build        # 표본 선택·BEV 그림 (data/runs/expviol/review/)
  python scripts/63_ev_review.py [--port 8772]  # → http://127.0.0.1:8772  (판정 즉시 저장)

점수·방식은 화면에 나오지 않는다(블라인드). 출처는 review/_key.csv 에만 (검토 끝난 뒤 집계 때 연다).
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
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nursurp.utils.cfg import load_config  # noqa: E402

O = Path("data/runs/expviol")
R = O / "review"
VEH = ["sudden_stop", "hard_accel", "cut_in", "pull_out", "u_turn", "reverse", "hesitation", "lane_drift"]
PED = ["sudden_start", "run", "reversal", "path_entry"]
KNOWN_TXT = {"cut_in": "끼어들기", "pull_out": "주차 상태에서 출발", "u_turn": "유턴", "hesitation": "머뭇거림", "lane_drift": "차로 쏠림",
             "sudden_start": "갑작스러운 출발", "run": "달리기", "reversal": "방향 반전"}
CLS = {"vehicle": ["정지", "유지", "좌회전", "우회전"], "pedestrian": ["정지", "유지", "회전", "횡단 시작"]}
COLS = ["item", "task", "file", "agent_type", "label_name", "rating", "longtail", "explained", "noise", "consequential", "note"]


def build():
    rng = np.random.default_rng(0)
    b = pd.read_parquet(O / "bk.parquet")
    q = pd.read_parquet(O / "queries.parquet")
    tg = pd.read_parquet("data/runs/surprise_v2/srw/targets.parquet")[["sample_id", "fde_cv"]]
    sm = pd.read_parquet("data/runs/surprise_v2/longtail/samples.parquet", columns=["sample_id", "clip_token", "track_id", "frame_idx", "on_cue_raw"])
    hid = set(pd.read_csv(O / "hidden.csv")["query"])
    d = b.merge(q, on="sample_id", how="left").merge(tg, on="sample_id", how="left").merge(sm, on="sample_id")
    d = d[d.part == "check"].copy()
    known = [f"q_{x}" for x in VEH + PED if x not in hid]
    d["rule_known"] = d[known].fillna(0).sum(1) + rng.random(len(d)) * 1e-3
    d["random"] = rng.random(len(d))
    # H2: 유형별 V_L1 십분위마다 같은 수
    h2 = []
    for ty, n_per in [("vehicle", 4), ("pedestrian", 2)]:
        g = d[d.agent_type == ty].copy(); g["dec"] = pd.qcut(g.V_L1.rank(method="first"), 10, labels=False)
        for k, gg in g.groupby("dec"):
            h2.append(gg.sample(n_per, random_state=int(k)))
    h2 = pd.concat(h2).assign(task="H2", method="")
    # 실험 B: 방식별 상위 15 (유형 안 백분위 순위 기준, 클립당 1)
    meth = {"random": "random", "rule_known": "rule_known", "residual_cv": "fde_cv", "uncertainty": "on_cue_raw", "proposed_primary": "V_L1_excess"}
    B = []
    for mname, col in meth.items():
        g = d.dropna(subset=[col]).copy(); g["pct"] = g.groupby("agent_type")[col].rank(pct=True, method="first")
        g = g.sort_values("pct", ascending=False).drop_duplicates("clip_token").head(15)
        B.append(g.assign(task="B", method=mname))
    B = pd.concat(B)
    items = pd.concat([h2, B], ignore_index=True)
    items = items.sample(frac=1, random_state=1).reset_index(drop=True)
    items["item"] = np.arange(1, len(items) + 1)
    R.mkdir(parents=True, exist_ok=True)
    items[["item", "task", "method", "sample_id", "V_L1", "V_L1_excess", "fde_cv"]].to_csv(R / "_key.csv", index=False)
    render(items)


def render(items):
    import matplotlib
    matplotlib.use("Agg"); matplotlib.rcParams["font.family"] = "AppleGothic"; matplotlib.rcParams["axes.unicode_minus"] = False
    import matplotlib.pyplot as plt
    from nursurp.eval.render_bev import _frame_artists, agent_numbers
    from nursurp.io.loader import load_clip
    warnings.filterwarnings("ignore")
    cfg = load_config("configs/surprise_v2.yaml")
    clips = pd.read_csv("data/runs/surprise_v2/dev_clips.csv").set_index("clip_token")
    rows = []
    for r in items.itertuples():
        clip = load_clip(clips.loc[r.clip_token, "clip_dir"], cfg["schema"], with_reasoning=False)
        nums = agent_numbers(clip)
        tl = {f: dict(zip(g["lane_id"], g["status"])) for f, g in clip.tl.groupby("frame")}
        f0 = int(r.frame_idx)
        tr = clip.agents[clip.agents.track_id == r.track_id].sort_values("frame")
        past, fut = tr[(tr.frame >= f0 - 30) & (tr.frame <= f0)], tr[(tr.frame >= f0) & (tr.frame <= f0 + 30)]
        cur = tr[tr.frame == f0].iloc[0]
        allx, ally = tr[(tr.frame >= f0 - 30) & (tr.frame <= f0 + 30)].x, tr[(tr.frame >= f0 - 30) & (tr.frame <= f0 + 30)].y
        cx, cy = allx.mean(), ally.mean()
        half = max(18.0, (max(np.ptp(allx), np.ptp(ally)) / 2) + 10)
        fig, ax = plt.subplots(figsize=(7, 7), dpi=100)
        _frame_artists(ax, clip, f0, nums, tl, highlight=r.track_id)
        ax.plot(past.x, past.y, "--", color="#555", lw=1.8, zorder=5, label="과거 3초")
        ax.plot(fut.x, fut.y, "-", color="#c62828", lw=2.2, zorder=5, label="다음 3초 (실제)")
        if len(fut):
            ax.scatter([fut.x.iloc[-1]], [fut.y.iloc[-1]], marker="X", s=70, color="#c62828", zorder=6)
        ax.scatter([cur.x], [cur.y], s=90, facecolors="none", edgecolors="#c62828", lw=2, zorder=6)
        ax.set_xlim(cx - half, cx + half); ax.set_ylim(cy - half, cy + half); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        ax.legend(loc="lower right", fontsize=8)
        ax.set_title(f"#{r.item} · 대상 번호 {nums.get(r.track_id, '?')} (빨간 원) · 시점 t0", fontsize=10)
        fn = f"{r.item:03d}.png"; fig.tight_layout(); fig.savefig(R / fn); plt.close(fig)
        rows.append(dict(item=r.item, task=r.task, file=fn, agent_type=r.agent_type, label_name=CLS[r.agent_type][int(r.label)],
                         rating="", longtail="", explained="", noise="", consequential="", note=""))
        print(r.item, end=" ", flush=True)
    with open(R / "review.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS, lineterminator="\n"); w.writeheader(); w.writerows(rows)
    print("\n저장:", R / "review.csv")


class Store:
    def __init__(self, p):
        self.p, self.lock = p, threading.Lock()
        with open(p, newline="", encoding="utf-8") as f:
            r = csv.DictReader(f); self.cols, self.rows = list(r.fieldnames), list(r)

    def update(self, i, patch):
        with self.lock:
            for k, v in patch.items():
                if k in ("rating", "longtail", "explained", "noise", "consequential", "note"):
                    self.rows[i][k] = str(v)[:2000]
            fd, tmp = tempfile.mkstemp(dir=self.p.parent, suffix=".csv")
            with os.fdopen(fd, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=self.cols, lineterminator="\n"); w.writeheader(); w.writerows(self.rows)
            os.replace(tmp, self.p)
            return self.rows[i]


PAGE = r"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><title>기대 위반 검토</title>
<style>
:root{--bg:#f6f7f9;--card:#fff;--ink:#1d2330;--mute:#667085;--line:#e3e6eb;--acc:#1f6feb}
*{box-sizing:border-box}body{margin:0;font:14px/1.5 -apple-system,BlinkMacSystemFont,"Apple SD Gothic Neo",sans-serif;background:var(--bg);color:var(--ink)}
header{display:flex;gap:16px;align-items:center;padding:10px 18px;background:var(--card);border-bottom:1px solid var(--line);position:sticky;top:0;z-index:2}
header h1{font-size:16px;margin:0}.counts span{margin-right:12px;color:var(--mute)}.counts b{color:var(--ink)}
main{display:grid;grid-template-columns:minmax(0,700px) 400px;gap:16px;padding:16px 18px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px}
#img{width:100%;border:1px solid var(--line);border-radius:6px}
.nav{display:flex;gap:8px;align-items:center;margin-bottom:8px}.nav .t{flex:1;font-weight:600}
button{font:inherit;padding:7px 10px;border-radius:8px;border:1px solid var(--line);background:#fff;cursor:pointer}
button.sel{background:var(--acc);color:#fff;border-color:var(--acc)}
.q{margin:12px 0 4px;font-weight:600}.row{display:flex;flex-wrap:wrap;gap:6px}
textarea{width:100%;min-height:60px;font:inherit;border:1px solid var(--line);border-radius:8px;padding:8px;margin-top:6px}
.strip{display:flex;flex-wrap:wrap;gap:4px;margin-top:10px}.strip a{width:30px;height:26px;display:grid;place-items:center;border-radius:5px;border:1px solid var(--line);text-decoration:none;color:var(--ink);font-size:12px;background:#fff}
.strip a.cur{outline:2px solid var(--ink)}.strip a.done{background:#e8f5e9}
.legend{font-size:12.5px;color:var(--mute)}.saved{color:#2e7d32;font-size:12px;min-height:18px}.tag{display:inline-block;padding:1px 8px;border-radius:10px;background:#eef2ff;font-size:12px}
kbd{font:12px ui-monospace,monospace;border:1px solid var(--line);border-radius:4px;padding:0 5px;background:#f2f4f7}
</style></head><body>
<header><h1>기대 위반 검토</h1><div class="counts" id="counts"></div></header>
<main>
 <section class="card"><div class="nav"><button id="prev">← 이전</button><div class="t" id="title"></div><button id="next">다음 →</button></div>
  <img id="img" alt="BEV"><div class="strip" id="strip"></div></section>
 <aside><div class="card" id="form"></div>
  <div class="card legend" style="margin-top:12px">
   그림: 빨간 원 = 대상, 회색 점선 = 과거 3초, 빨간 실선·X = 실제 다음 3초. 위쪽이 지도 북쪽.<br>
   <b>평정(H2)</b>: 과거 움직임과 주변 상황을 보고 기대했을 행동과 비교해, 실제 다음 3초가 얼마나 예상 밖인가.<br>
   <b>검토(B)</b>: 롱테일 = 드물고 판단·대응에 의미 있는 사례. "설명됨"의 알려진 범주 = 끼어들기·주차 출발·유턴·머뭇거림·차로 쏠림·갑작스러운 출발·달리기·방향 반전.<br>
   키: <kbd>1</kbd>~<kbd>5</kbd> 평정, <kbd>←</kbd><kbd>→</kbd> 이동, <kbd>J</kbd> 다음 미완료, <kbd>M</kbd> 메모</div></aside>
</main>
<script>
let rows=[],i=0,nt=null;const $=id=>document.getElementById(id);
const done=r=>r.task==="H2"?!!r.rating:(!!r.longtail&&!!r.explained&&!!r.noise&&!!r.consequential);
async function load(){rows=await(await fetch("api/rows")).json();const h=parseInt(location.hash.slice(1));i=(h>=1&&h<=rows.length)?h-1:0;render();}
function opts(key,vals,cur){return `<div class="row">${vals.map(([v,l])=>`<button data-k="${key}" data-v="${v}" class="${cur===v?"sel":""}">${l}</button>`).join("")}</div>`;}
function render(){const r=rows[i];location.hash=String(i+1);
 $("title").innerHTML=`#${r.item} / ${rows.length} · ${r.agent_type==="vehicle"?"차량":"보행자"} <span class="tag">${r.task==="H2"?"평정":"검토"}</span>`;
 $("img").src="img/"+encodeURIComponent(r.file);
 let h=`<div class="legend">실제 3초 행동 라벨: <b>${r.label_name}</b></div>`;
 if(r.task==="H2"){h+=`<div class="q">이 대상의 실제 다음 3초 행동은 얼마나 예상 밖인가?</div>`+opts("rating",[["1","1 전혀"],["2","2"],["3","3 보통"],["4","4"],["5","5 매우"]],r.rating);}
 else{h+=`<div class="q">1. 롱테일인가?</div>`+opts("longtail",[["yes","예"],["no","아니오"]],r.longtail)
  +`<div class="q">2. 무엇으로 설명되는가?</div>`+opts("explained",[["known","알려진 범주"],["rare_class","드문 행동(회전·횡단 시작 등)"],["none","설명 안 됨 (새 유형)"]],r.explained)
  +`<div class="q">3. 인지 잡음(추적 튐·ID 바뀜·오분류)인가?</div>`+opts("noise",[["yes","예"],["no","아니오"]],r.noise)
  +`<div class="q">4. 결과 있는 위반인가 (자차 판단·근접에 영향)?</div>`+opts("consequential",[["yes","예"],["no","아니오"]],r.consequential);}
 h+=`<div class="q">메모 ${r.task==="B"?"(새 유형이면 짧게 기술)":""}</div><textarea id="note">${(r.note||"").replace(/</g,"&lt;")}</textarea><div class="saved" id="saved"></div>`;
 $("form").innerHTML=h;
 $("form").querySelectorAll("button[data-k]").forEach(b=>b.onclick=()=>setF(b.dataset.k,b.dataset.v));
 $("note").addEventListener("input",()=>{clearTimeout(nt);nt=setTimeout(()=>{nt=null;save({note:$("note").value});},600);});
 $("strip").innerHTML=rows.map((x,k)=>`<a href="#${k+1}" class="${done(x)?"done":""}${k===i?" cur":""}">${k+1}</a>`).join("");
 $("strip").querySelectorAll("a").forEach((a,k)=>a.onclick=e=>{e.preventDefault();go(k);});
 const n=rows.filter(done).length,nh=rows.filter(r=>r.task==="H2").length;$("counts").innerHTML=`<span>완료 <b>${n}/${rows.length}</b></span><span>평정 <b>${rows.filter(r=>r.task==="H2"&&done(r)).length}/${nh}</b></span><span>검토 <b>${rows.filter(r=>r.task==="B"&&done(r)).length}/${rows.length-nh}</b></span>`;}
async function save(p){const r=await fetch("api/update",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({i,...p})});
 if(!r.ok){$("saved").style.color="#c62828";$("saved").textContent="저장 실패";return false;}Object.assign(rows[i],await r.json());$("saved").style.color="";$("saved").textContent="저장됨 "+new Date().toLocaleTimeString();return true;}
async function setF(k,v){const r=rows[i];const nv=r[k]===v?"":v;if(await save({[k]:nv})){const was=i;render();if(done(rows[was])&&r.task==="H2"&&was<rows.length-1)setTimeout(()=>go(was+1),150);}}
function go(k){if(k<0||k>=rows.length)return;if(nt){clearTimeout(nt);nt=null;save({note:$("note").value});}i=k;render();}
$("prev").onclick=()=>go(i-1);$("next").onclick=()=>go(i+1);
document.addEventListener("keydown",e=>{if(e.target.tagName==="TEXTAREA"){if(e.key==="Escape")e.target.blur();return;}
 if(rows[i].task==="H2"&&e.key>="1"&&e.key<="5")setF("rating",e.key);else if(e.key==="ArrowLeft")go(i-1);else if(e.key==="ArrowRight")go(i+1);
 else if(e.key.toLowerCase()==="j"){const k=rows.findIndex((r,k)=>k>i&&!done(r));go(k>=0?k:rows.findIndex(r=>!done(r)));}else if(e.key.toLowerCase()==="m"){e.preventDefault();$("note").focus();}});
load();
</script></body></html>"""


def serve(port, no_browser):
    store, root = Store(R / "review.csv"), R.resolve()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass

        def _send(self, code, body, ctype):
            b_ = body if isinstance(body, bytes) else body.encode()
            self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(b_)))
            self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(b_)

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
                i = int(d.pop("i")); assert 0 <= i < len(store.rows)
                self._send(200, json.dumps(store.update(i, d), ensure_ascii=False), "application/json")
            except Exception as e:  # noqa: BLE001
                self._send(400, f"{type(e).__name__}: {e}", "text/plain")

    print(f"검토 화면: http://127.0.0.1:{port}/  (저장: {R / 'review.csv'})")
    if not no_browser:
        import webbrowser; webbrowser.open(f"http://127.0.0.1:{port}/")
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--build", action="store_true"); ap.add_argument("--port", type=int, default=8772); ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    build() if a.build else serve(a.port, a.no_browser)
