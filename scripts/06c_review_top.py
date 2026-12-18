"""Day 4 게이트: 점수 상위 클립 BEV(06b_render_top.py)를 브라우저에서 보며 verdict 를 채우는 로컬 검토 화면.

  python scripts/06c_review_top.py                 # → http://127.0.0.1:8766
  python scripts/06c_review_top.py --run main --port 8766 --no-browser

- data/runs/<run>/top_bev.csv 를 읽고, 판정할 때마다 같은 파일에 바로 저장한다 (임시 파일 → 교체).
- 키: 1 ok · 2 annot_error · 3 track_error · 4 unsure · 0 판정 취소 · ←/→ 이전/다음 · J 다음 미판정 · M 메모
- 표준 라이브러리만 사용하고 127.0.0.1 에만 연다. 이미지는 top_bev/ 안의 PNG 만 내준다.
"""
import _bootstrap  # noqa: F401

import argparse
import csv
import json
import os
import tempfile
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

from nursurp.utils.cfg import load_config, resolve

VERDICTS = ["ok", "annot_error", "track_error", "unsure"]
CLASS_NAMES = {"vehicle": ["STOP", "KEEP", "TURN_L", "TURN_R"],
               "pedestrian": ["STOP", "KEEP", "TURN", "CROSS_START"]}


class Store:
    def __init__(self, path: Path):
        self.path, self.lock = path, threading.Lock()
        with open(path, newline="", encoding="utf-8") as f:
            r = csv.DictReader(f)
            self.cols, self.rows = list(r.fieldnames or []), list(r)
        for c in ("verdict", "note"):
            if c not in self.cols:
                self.cols.append(c)
                for row in self.rows:
                    row[c] = ""

    def _write(self):
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".top_bev_", suffix=".csv")
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=self.cols, lineterminator="\n")
            w.writeheader()
            w.writerows(self.rows)
        os.replace(tmp, self.path)

    def update(self, i: int, verdict: str, note: str) -> dict:
        if verdict not in VERDICTS + [""]:
            raise ValueError(verdict)
        with self.lock:
            self.rows[i]["verdict"], self.rows[i]["note"] = verdict, note
            self._write()
            return self.rows[i]

    def payload(self) -> list[dict]:
        out = []
        for r in self.rows:
            names = CLASS_NAMES.get(r["agent_type"], [])
            nm = lambda k: names[int(k)] if k != "" and int(k) < len(names) else k  # noqa: E731
            out.append({**r, "label_name": nm(r["label"]), "prior_name": nm(r["top_prior"]),
                        "cue_name": nm(r["top_cue"])})
        return out


PAGE = r"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><title>Day 4 상위 클립 BEV 검토</title>
<style>
:root{--bg:#f6f7f9;--card:#fff;--ink:#1d2330;--mute:#667085;--line:#e3e6eb;--ok:#2e7d32;--err:#c62828;--trk:#ef6c00;--uns:#6d6d6d}
*{box-sizing:border-box}body{margin:0;font:14px/1.5 -apple-system,BlinkMacSystemFont,"Apple SD Gothic Neo",sans-serif;background:var(--bg);color:var(--ink)}
header{display:flex;gap:16px;align-items:center;padding:10px 18px;background:var(--card);border-bottom:1px solid var(--line);position:sticky;top:0;z-index:2}
header h1{font-size:16px;margin:0}.counts span{margin-right:12px;color:var(--mute)}.counts b{color:var(--ink)}
main{display:grid;grid-template-columns:1fr 340px;gap:16px;padding:16px 18px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px}
#img{width:100%;border:1px solid var(--line);border-radius:6px;background:#fff}
.meta{display:grid;grid-template-columns:auto 1fr;gap:4px 12px;margin:8px 0}.meta dt{color:var(--mute)}.meta dd{margin:0}
.btns{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin:12px 0}
button{font:inherit;padding:9px 10px;border-radius:8px;border:1px solid var(--line);background:#fff;cursor:pointer;text-align:left}
button.sel{color:#fff}button.v-ok.sel{background:var(--ok);border-color:var(--ok)}button.v-annot_error.sel{background:var(--err);border-color:var(--err)}
button.v-track_error.sel{background:var(--trk);border-color:var(--trk)}button.v-unsure.sel{background:var(--uns);border-color:var(--uns)}
kbd{font:12px ui-monospace,monospace;border:1px solid var(--line);border-radius:4px;padding:0 5px;background:#f2f4f7;color:var(--ink)}
textarea{width:100%;min-height:70px;font:inherit;border:1px solid var(--line);border-radius:8px;padding:8px}
.strip{display:flex;flex-wrap:wrap;gap:4px;margin-top:10px}.strip a{width:30px;height:26px;display:grid;place-items:center;border-radius:5px;border:1px solid var(--line);text-decoration:none;color:var(--ink);font-size:12px;background:#fff}
.strip a.cur{outline:2px solid var(--ink)}.strip a.ok{background:#e8f5e9}.strip a.annot_error{background:#ffebee}.strip a.track_error{background:#fff3e0}.strip a.unsure{background:#eeeeee}
.legend{font-size:12.5px;color:var(--mute)}.legend li{margin:2px 0}.saved{color:var(--ok);font-size:12px;min-height:18px}
.nav{display:flex;gap:8px;align-items:center;margin-bottom:8px}.nav .t{font-weight:600;flex:1}
.sw{display:inline-block;width:18px;border-top:2px solid #9467bd;vertical-align:middle}.sw.f{border-top:2px dashed #e377c2}
</style></head><body>
<header><h1>Day 4 상위 클립 BEV 검토</h1><div class="counts" id="counts"></div></header>
<main>
 <section class="card">
  <div class="nav"><button id="prev">← 이전</button><div class="t" id="title"></div><button id="next">다음 →</button></div>
  <img id="img" alt="">
  <div class="strip" id="strip"></div>
 </section>
 <aside>
  <div class="card">
   <dl class="meta" id="meta"></dl>
   <div class="btns" id="btns"></div>
   <div><b>메모</b> <kbd>M</kbd></div>
   <textarea id="note" placeholder="예: 곡선 램프 실제 우회전 / t0+3s 궤적 점프"></textarea>
   <div class="saved" id="saved"></div>
  </div>
  <div class="card legend" style="margin-top:12px">
   <b style="color:var(--ink)">판정 기준</b>
   <ul>
    <li><b>ok</b>: 궤적이 매끄럽고 라벨이 실제 움직임과 맞음. 평범해 보여도 오류가 아니면 ok.</li>
    <li><b>annot_error</b>: 상자 크기·방향·종류가 이상하거나, 라벨이 움직임과 안 맞음.</li>
    <li><b>track_error</b>: 궤적이 튀거나 끊기거나 다른 객체와 ID가 바뀐 듯함.</li>
    <li><b>unsure</b>: 그림만으로 판단 어려움 (메모에 이유).</li>
   </ul>
   <b style="color:var(--ink)">그림</b>
   <ul>
    <li>패널: t0−2초 · t0(판정 시점) · t0+3초</li>
    <li>굵은 테두리 = 대상 · <span class="sw"></span> 지난 2초 · <span class="sw f"></span> 다음 3초(라벨)</li>
    <li>파란 상자 차량 · 주황 점 보행자 · 검은 상자 EGO · 빗금 횡단보도</li>
   </ul>
   <b style="color:var(--ink)">보는 순서</b>
   <ol style="padding-left:18px;margin:4px 0">
    <li>대상이 세 패널에서 연속적으로 움직이는가</li><li>점선이 실제 라벨과 맞는가</li><li>주변 상황이 그 행동을 설명하는가</li>
   </ol>
   <b style="color:var(--ink)">키</b>: <kbd>1</kbd> ok <kbd>2</kbd> annot <kbd>3</kbd> track <kbd>4</kbd> unsure <kbd>0</kbd> 취소 <kbd>←</kbd><kbd>→</kbd> 이동 <kbd>J</kbd> 다음 미판정
  </div>
 </aside>
</main>
<script>
const V = ["ok","annot_error","track_error","unsure"], VK = {ok:"ok · 진짜 행동",annot_error:"annot_error · 주석 오류",track_error:"track_error · 추적 오류",unsure:"unsure · 모르겠음"};
const QD = {context_violation:"맥락 위반 (사전확률만 틀림)",deceptive_cue:"속는 단서 (단서 모델만 틀림)",longtail:"롱테일 (둘 다 틀림)",agree:"둘 다 맞음"};
let rows = [], i = 0, noteTimer = null;
const $ = id => document.getElementById(id);
const city = l => l.includes("vegas") ? "라스베이거스" : "피츠버그";
const typ = t => t === "vehicle" ? "차량" : "보행자";
async function load(){ rows = await (await fetch("api/rows")).json(); const h = parseInt(location.hash.slice(1)); i = (h>=1 && h<=rows.length) ? h-1 : 0; render(); }
function counts(){ const c = {}; V.forEach(v => c[v]=0); let n=0; rows.forEach(r => { if (r.verdict){ c[r.verdict]++; n++; } });
  $("counts").innerHTML = `<span>판정 <b>${n}/${rows.length}</b></span>` + V.map(v => `<span>${v} <b>${c[v]}</b></span>`).join("") +
   `<span>오류 비율 <b>${n ? Math.round(100*(c.annot_error+c.track_error)/n) : 0}%</b></span>`; }
function render(){
  const r = rows[i]; location.hash = String(i+1);
  $("title").textContent = `#${r.rank} / ${rows.length} · ${typ(r.agent_type)} · ${city(r.location)}`;
  $("img").src = "img/" + encodeURIComponent(r.file.split("/").pop());
  $("meta").innerHTML = [["사분면", QD[r.quadrant] || r.quadrant], ["실제 라벨", `<b>${r.label_name}</b>`],
    ["사전확률 예측", r.prior_name + (r.prior_name===r.label_name ? " ✓" : " ✗")], ["단서 예측", r.cue_name + (r.cue_name===r.label_name ? " ✓" : " ✗")],
    ["JS", (+r.js).toFixed(3)], ["클립", `<code style="font-size:11px">${r.clip_token.slice(0,12)}…</code>`]]
    .map(([k,v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("");
  $("btns").innerHTML = V.map((v,k) => `<button class="v-${v}${r.verdict===v?' sel':''}" data-v="${v}"><kbd>${k+1}</kbd> ${VK[v]}</button>`).join("");
  $("btns").querySelectorAll("button").forEach(b => b.onclick = () => setV(b.dataset.v));
  $("note").value = r.note || ""; $("saved").textContent = "";
  $("strip").innerHTML = rows.map((x,k) => `<a href="#${k+1}" class="${x.verdict}${k===i?' cur':''}" title="${x.verdict||'미판정'}">${k+1}</a>`).join("");
  $("strip").querySelectorAll("a").forEach((a,k) => a.onclick = e => { e.preventDefault(); go(k); });
  counts();
}
async function save(v, note){
  const r = await fetch("api/update", {method:"POST", headers:{"Content-Type":"application/json"}, body: JSON.stringify({i, verdict:v, note})});
  if (!r.ok){ $("saved").style.color="#c62828"; $("saved").textContent = "저장 실패: " + await r.text(); return false; }
  Object.assign(rows[i], await r.json()); $("saved").style.color=""; $("saved").textContent = "저장됨 " + new Date().toLocaleTimeString(); return true;
}
async function setV(v){ if (await save(v, $("note").value)){ const k = i; render(); if (v && k < rows.length-1) setTimeout(() => go(k+1), 150); } }
function go(k){ if (k<0 || k>=rows.length) return; flushNote(); i = k; render(); }
function flushNote(){ if (noteTimer){ clearTimeout(noteTimer); noteTimer=null; save(rows[i].verdict, $("note").value); } }
$("note").addEventListener("input", () => { clearTimeout(noteTimer); noteTimer = setTimeout(() => { noteTimer=null; save(rows[i].verdict, $("note").value); }, 600); });
$("prev").onclick = () => go(i-1); $("next").onclick = () => go(i+1);
document.addEventListener("keydown", e => {
  if (e.target.tagName === "TEXTAREA"){ if (e.key === "Escape") e.target.blur(); return; }
  if (e.key >= "1" && e.key <= "4") setV(V[+e.key-1]);
  else if (e.key === "0") setV("");
  else if (e.key === "ArrowLeft") go(i-1);
  else if (e.key === "ArrowRight") go(i+1);
  else if (e.key.toLowerCase() === "j"){ const k = rows.findIndex((r,k) => k>i && !r.verdict); go(k>=0 ? k : rows.findIndex(r => !r.verdict)); }
  else if (e.key.toLowerCase() === "m"){ e.preventDefault(); $("note").focus(); }
});
window.addEventListener("hashchange", () => { const h = parseInt(location.hash.slice(1)); if (h>=1 && h<=rows.length && h-1 !== i){ i = h-1; render(); } });
load();
</script></body></html>"""


def make_handler(store: Store, img_dir: Path):
    img_root = img_dir.resolve()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype):
            b = body if isinstance(body, bytes) else body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(b)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            p = urlparse(self.path).path
            if p in ("/", "/index.html"):
                return self._send(200, PAGE, "text/html; charset=utf-8")
            if p == "/api/rows":
                return self._send(200, json.dumps(store.payload(), ensure_ascii=False), "application/json")
            if p.startswith("/img/"):
                f = (img_root / unquote(p[5:])).resolve()
                if f.parent == img_root and f.suffix.lower() == ".png" and f.is_file():
                    return self._send(200, f.read_bytes(), "image/png")
            self._send(404, "not found", "text/plain; charset=utf-8")

        def do_POST(self):
            if urlparse(self.path).path != "/api/update":
                return self._send(404, "not found", "text/plain; charset=utf-8")
            try:
                d = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                i = int(d["i"])
                if not 0 <= i < len(store.rows):
                    raise IndexError(i)
                row = store.update(i, str(d.get("verdict", "")), str(d.get("note", ""))[:2000])
                self._send(200, json.dumps(row, ensure_ascii=False), "application/json")
            except Exception as e:  # noqa: BLE001
                self._send(400, f"{type(e).__name__}: {e}", "text/plain; charset=utf-8")

    return H


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--run", default="main")
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    cfg = load_config(resolve(a.config))
    run_dir = resolve(cfg["paths"]["runs_root"]) / a.run
    csv_path = run_dir / "top_bev.csv"
    if not csv_path.exists():
        raise SystemExit(f"{csv_path} 없음 → 먼저 python scripts/06b_render_top.py --run {a.run}")
    store = Store(csv_path)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(store, run_dir / "top_bev"))
    url = f"http://127.0.0.1:{a.port}/"
    print(f"검토 화면: {url}  ({len(store.rows)}장, 저장: {csv_path})  종료: Ctrl+C")
    if not a.no_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
