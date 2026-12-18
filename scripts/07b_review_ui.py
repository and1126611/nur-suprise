"""Day 5: 블라인드 검토 풀(07_render_review.py)을 브라우저에서 보며 review.csv 를 채우는 로컬 검토 화면.

  python scripts/07b_review_ui.py                 # → http://127.0.0.1:8767
  python scripts/07b_review_ui.py --run main --port 8767 --no-browser

- data/runs/<run>/review.csv 를 읽고, 입력할 때마다 같은 파일에 바로 저장한다 (임시 파일 → 교체).
- 블라인드 유지: review_id 와 그림만 보여 준다. _blind_key.parquet 는 읽지 않는다.
- 중간 분석(08b_interim.py) 스냅샷에 들어간 판정은 잠겨 수정할 수 없다 (결과를 본 뒤 앞 판정을 고치지 않기 위해).
- 키: 0/1/2 verdict · Backspace verdict 취소 · A S D F G H 범주 · Z/X 자율주행차 관련 예/아니오
      K 핵심 객체 번호 · M 메모 · L 메모에 "Lane Change" · ←/→ 이동 · J 다음 미판정
- 표준 라이브러리만 사용하고 127.0.0.1 에만 연다. 그림은 review/NNN.gif|png 만 내준다.
"""
import _bootstrap  # noqa: F401

import argparse
import csv
import json
import os
import re
import tempfile
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

from nursurp.eval.interim import locked_rows
from nursurp.eval.review import CATEGORIES, REVIEW_COLS
from nursurp.utils.cfg import load_config, resolve

VERDICTS = ["", "0", "1", "2"]
EGO = ["", "0", "1"]
KEY_AGENT_RE = re.compile(r"^[0-9 ,]{0,40}$")
IMG_RE = re.compile(r"^\d{3}\.(gif|png)$")


class Store:
    def __init__(self, path: Path, locked: dict | None = None):
        self.path, self.lock = path, threading.Lock()
        self.locked = locked or {}  # review_id → 중간 분석 스냅샷 tag
        with open(path, newline="", encoding="utf-8") as f:
            r = csv.DictReader(f)
            self.cols, self.rows = list(r.fieldnames or []), list(r)
        missing = [c for c in REVIEW_COLS if c not in self.cols]
        if missing:
            raise SystemExit(f"review.csv 열 없음: {missing}")
        for row in self.rows:
            for c in self.cols:
                row[c] = row.get(c) or ""

    def _write(self):
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".review_", suffix=".csv")
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=self.cols, lineterminator="\n")
            w.writeheader()
            w.writerows(self.rows)
        os.replace(tmp, self.path)

    def update(self, i: int, d: dict) -> dict:
        new = {
            "verdict": str(d.get("verdict", "")),
            "category": str(d.get("category", "")),
            "key_agent": str(d.get("key_agent", "")).strip(),
            "ego_relevant": str(d.get("ego_relevant", "")),
            "note": str(d.get("note", ""))[:2000],
        }
        if new["verdict"] not in VERDICTS:
            raise ValueError(f"verdict {new['verdict']!r}")
        if new["category"] not in CATEGORIES + [""]:
            raise ValueError(f"category {new['category']!r}")
        if new["ego_relevant"] not in EGO:
            raise ValueError(f"ego_relevant {new['ego_relevant']!r}")
        if not KEY_AGENT_RE.match(new["key_agent"]):
            raise ValueError(f"key_agent {new['key_agent']!r} (숫자와 쉼표만)")
        if self.rows[i]["review_id"] in self.locked:
            raise PermissionError(f"중간 분석({self.locked[self.rows[i]['review_id']]}) 스냅샷에 포함된 판정이라 잠겨 있습니다")
        with self.lock:
            self.rows[i].update(new)
            self._write()
            return self.rows[i]


PAGE = r"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><title>Day 5 블라인드 검토</title>
<style>
:root{--bg:#f6f7f9;--card:#fff;--ink:#1d2330;--mute:#667085;--line:#e3e6eb;--v0:#6d6d6d;--v1:#ef6c00;--v2:#c62828;--sel:#1f4e9b}
*{box-sizing:border-box}body{margin:0;font:14px/1.5 -apple-system,BlinkMacSystemFont,"Apple SD Gothic Neo",sans-serif;background:var(--bg);color:var(--ink)}
header{display:flex;gap:16px;align-items:center;padding:10px 18px;background:var(--card);border-bottom:1px solid var(--line);position:sticky;top:0;z-index:2}
header h1{font-size:16px;margin:0}.counts span{margin-right:12px;color:var(--mute)}.counts b{color:var(--ink)}
main{display:grid;grid-template-columns:1fr 360px;gap:16px;padding:16px 18px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px}
.imgs{display:grid;grid-template-columns:1fr 1fr;gap:10px}.imgs figure{margin:0}.imgs figcaption{font-size:12px;color:var(--mute)}
.imgs img{width:100%;border:1px solid var(--line);border-radius:6px;background:#fff;cursor:zoom-in}
h3{font-size:13px;margin:12px 0 6px}h3:first-child{margin-top:0}
.row{display:grid;gap:6px}.r3{grid-template-columns:repeat(3,1fr)}.r2{grid-template-columns:1fr 1fr}
button{font:inherit;padding:7px 9px;border-radius:8px;border:1px solid var(--line);background:#fff;cursor:pointer;text-align:left}
button.sel{color:#fff;background:var(--sel);border-color:var(--sel)}
button.v0.sel{background:var(--v0);border-color:var(--v0)}button.v1.sel{background:var(--v1);border-color:var(--v1)}button.v2.sel{background:var(--v2);border-color:var(--v2)}
kbd{font:12px ui-monospace,monospace;border:1px solid var(--line);border-radius:4px;padding:0 5px;background:#f2f4f7;color:var(--ink)}
button.sel kbd{background:rgba(255,255,255,.2);color:#fff;border-color:rgba(255,255,255,.4)}
input,textarea{width:100%;font:inherit;border:1px solid var(--line);border-radius:8px;padding:7px 8px}textarea{min-height:64px}
.strip{display:flex;flex-wrap:wrap;gap:3px;margin-top:12px}.strip a{width:30px;height:24px;display:grid;place-items:center;border-radius:5px;border:1px solid var(--line);text-decoration:none;color:var(--ink);font-size:11px;background:#fff}
.locked button{opacity:.6;cursor:not-allowed}.strip a.lk{font-weight:700}
.strip a.cur{outline:2px solid var(--ink)}.strip a.d0{background:#eeeeee}.strip a.d1{background:#fff3e0}.strip a.d2{background:#ffebee}.strip a.warn{border-color:#c62828;border-style:dashed}
.legend{font-size:12.5px;color:var(--mute)}.legend li{margin:2px 0}.legend b{color:var(--ink)}
.saved{font-size:12px;min-height:18px;color:#2e7d32}.warnmsg{font-size:12px;color:#c62828;min-height:16px}
.anchor{margin-top:8px;padding:8px 10px;border-radius:8px;background:#fff8e1;border:1px solid #f3d27a;font-size:12.5px;line-height:1.55}.anchor span{color:var(--mute)}
.anchor details{margin-top:6px}.anchor summary{cursor:pointer;font-weight:600}
.ex{width:100%;border-collapse:collapse;margin-top:4px}.ex td{padding:2px 4px;border-top:1px solid #f0e2b0;vertical-align:top}
.ex td:last-child{width:34px;text-align:center;font-weight:700}.e2{color:var(--v2)}.e1{color:var(--v1)}.e0{color:var(--v0)}
.anchor .tip{margin-top:4px;color:var(--ink)}
.nav{display:flex;gap:8px;align-items:center;margin-bottom:10px}.nav .t{font-weight:600;flex:1}
</style></head><body>
<header><h1>Day 5 블라인드 검토</h1><div class="counts" id="counts"></div></header>
<main>
 <section class="card">
  <div class="nav"><button id="prev">← 이전</button><div class="t" id="title"></div><button id="next">다음 →</button></div>
  <div class="imgs">
   <figure><img id="gif" alt=""><figcaption>움직임 (GIF, 반복 재생) · 클릭하면 새 탭에서 크게</figcaption></figure>
   <figure><img id="png" alt=""><figcaption>요약 (전체 궤적, 숫자 = 객체 번호) · 클릭하면 새 탭에서 크게</figcaption></figure>
  </div>
  <div class="strip" id="strip"></div>
 </section>
 <aside>
  <div class="card">
   <h3>판정 verdict</h3><div class="row r3" id="vbtns"></div>
   <div class="anchor"><b>① 누가 실제로 이상한 행동을 했나?</b> 아니면 → <b>0</b><br><span>"~할 수 있음", "조짐", "혹시 모르는" 처럼 가능성만 있으면 0. 조짐이 실제 행동으로 이어졌으면 그 행동으로 판정.</span><br><b>② 했다면:</b> 운전자가 놀라 <b>즉시 감속하거나 피할</b> 정도 → <b>2</b> · <b>자연스럽게 대응</b>할 수 있으면 → <b>1</b><br><span>특이해 보이는 이유가 오류뿐이면 → 0 + 주석·추적 오류</span>
   <details open><summary>예시</summary><table class="ex">
    <tr><td>보행자가 횡단보도 아닌 곳에서 갑자기 자차 앞으로 뛰어듦</td><td class="e2">2</td></tr>
    <tr><td>맞은편 차가 신호 무시하고 자차 앞으로 좌회전</td><td class="e2">2</td></tr>
    <tr><td>앞차가 깜빡이 없이 자차 차로로 급하게 끼어듦</td><td class="e2">2</td></tr>
    <tr><td>역주행 차량이 자차 쪽으로 다가옴</td><td class="e2">2</td></tr>
    <tr><td>멀리 자차와 무관한 위치에서 무단횡단</td><td class="e1">1</td></tr>
    <tr><td>길가에 차 세우고 사람이 내림 (피해 가야 했으면 1, 흔하면 0)</td><td class="e1">1/0</td></tr>
    <tr><td>건너려는 사람이 많아 위험해 보임 (실제 행동 없음)</td><td class="e0">0</td></tr>
    <tr><td>횡단 인파 때문에 기다림 (평범한 양보)</td><td class="e0">0</td></tr>
   </table><div class="tip">헷갈리면: "운전하다 이걸 만났다면 깜짝 놀라 브레이크를 밟았을까?" 그렇다 → 2, "조심해야겠네" → 1</div></details></div>
   <h3>범주 category</h3><div class="row r2" id="cbtns"></div>
   <h3>자율주행차 관련 ego_relevant</h3><div class="row r2" id="ebtns"></div>
   <h3>핵심 객체 번호 key_agent <kbd>K</kbd></h3><input id="agent" placeholder="예: 53 또는 53,64" inputmode="numeric">
   <h3>메모 <kbd>M</kbd> · <kbd>L</kbd> "Lane Change" 추가</h3><textarea id="note" placeholder="예: 신호 무시 좌회전 / Lane Change"></textarea>
   <div class="warnmsg" id="warn"></div><div class="saved" id="saved"></div>
  </div>
  <div class="card legend" style="margin-top:12px">
   <b>verdict</b>
   <ul>
    <li><b>0 평범</b>: 흔한 장면. 위험해 보이기만 하고 실제로는 아무도 이상한 행동을 하지 않은 장면도 0.</li>
    <li><b>1 다소 특이</b>: 눈에 띄지만 (a)·(b) 중 하나가 약함.</li>
    <li><b>2 명백한 엣지 케이스</b>: (a) 장면 맥락을 알아도 2초 전에 예상하기 어렵고 <i>그리고</i> (b) 자율주행차의 반응이 필요(또는 가까웠다면 필요).<br>기준선: 실제로 만나면 운전자가 놀라 즉시 감속하거나 피할 정도. 두 조건이 분명하면 2.</li>
   </ul>
   <b>범주</b> (1·2면 가장 가까운 하나)
   <ul>
    <li><b>맥락 위반</b>: 그 장소·상황에서 드문 행동 (예: 신호 무시, 역주행).</li>
    <li><b>기만 단서</b>: 움직임 단서가 실제 행동과 반대 (예: 서행하다 갑자기 진행).</li>
    <li><b>희귀 행동</b>: 맥락·단서와 무관하게 드문 행동.</li>
    <li><b>복합 상호작용</b>: 여러 객체가 얽힌 상황.</li>
    <li><b>주석·추적 오류</b>: 상자·궤적 자체가 이상함. 특이해 보이는 이유가 오류뿐이면 verdict 0, 오류와 별개로 특이한 행동이 있으면 그 행동 기준으로 verdict.</li>
   </ul>
   <b>차선 변경</b>: 차선 변경 장면이면 메모에 <kbd>L</kbd> (Day 4 보조 분석용).<br>
   <b>키</b>: <kbd>0</kbd><kbd>1</kbd><kbd>2</kbd> verdict <kbd>⌫</kbd> 취소 · <kbd>A</kbd>–<kbd>H</kbd> 범주 · <kbd>Z</kbd>/<kbd>X</kbd> 관련 예/아니오 · <kbd>←</kbd><kbd>→</kbd> 이동 · <kbd>J</kbd> 다음 미판정 · 입력칸에서 <kbd>Esc</kbd> 나가기
  </div>
 </aside>
</main>
<script>
const CATS = __CATS__, CK = ["a","s","d","f","g","h"];
const VL = {"0":"평범","1":"다소 특이","2":"명백한 엣지"};
let rows = [], i = 0, timer = null;
const $ = id => document.getElementById(id);
const rid = r => String(r.review_id).padStart(3,"0");
const done = r => r.verdict !== "";
const warnOf = r => (r.verdict === "1" || r.verdict === "2") && !r.category ? "verdict 1·2인데 범주가 비어 있습니다." : "";
async function load(){ rows = await (await fetch("api/rows")).json(); const h = parseInt(location.hash.slice(1)); i = (h>=1 && h<=rows.length) ? h-1 : 0; render(); }
function counts(){
  const n = rows.filter(done).length, c = {"0":0,"1":0,"2":0}; rows.forEach(r => { if (r.verdict in c) c[r.verdict]++; });
  const w = rows.filter(r => warnOf(r)).length;
  const nl = rows.filter(r => r.locked).length;
  $("counts").innerHTML = `<span>판정 <b>${n}/${rows.length}</b></span>` + (nl ? `<span>🔒 잠김 <b>${nl}</b></span>` : "") + ["0","1","2"].map(v => `<span>${v} ${VL[v]} <b>${c[v]}</b></span>`).join("") +
    (w ? `<span style="color:#c62828">범주 빠짐 <b style="color:#c62828">${w}</b></span>` : "");
}
function btn(cls, sel, key, label, attr){ return `<button class="${cls}${sel?' sel':''}" ${attr}><kbd>${key}</kbd> ${label}</button>`; }
function render(){
  const r = rows[i]; location.hash = String(i+1);
  $("title").textContent = `검토 #${rid(r)}  (${i+1} / ${rows.length})` + (r.locked ? `  · 🔒 잠김 (중간 분석 ${r.locked})` : "");
  document.querySelector("aside .card").classList.toggle("locked", !!r.locked);
  ["agent","note"].forEach(id => $(id).disabled = !!r.locked);
  $("gif").src = `img/${rid(r)}.gif`; $("png").src = `img/${rid(r)}.png`;
  $("vbtns").innerHTML = ["0","1","2"].map(v => btn("v"+v, r.verdict===v, v, VL[v], `data-v="${v}"`)).join("");
  $("cbtns").innerHTML = CATS.map((c,k) => btn("", r.category===c, CK[k].toUpperCase(), c, `data-c="${c}"`)).join("");
  $("ebtns").innerHTML = btn("", r.ego_relevant==="1", "Z", "예", 'data-e="1"') + btn("", r.ego_relevant==="0", "X", "아니오", 'data-e="0"');
  $("vbtns").querySelectorAll("button").forEach(b => b.onclick = () => set({verdict: r.verdict===b.dataset.v ? "" : b.dataset.v}));
  $("cbtns").querySelectorAll("button").forEach(b => b.onclick = () => set({category: r.category===b.dataset.c ? "" : b.dataset.c}));
  $("ebtns").querySelectorAll("button").forEach(b => b.onclick = () => set({ego_relevant: r.ego_relevant===b.dataset.e ? "" : b.dataset.e}));
  $("agent").value = r.key_agent || ""; $("note").value = r.note || ""; $("saved").textContent = ""; $("warn").textContent = warnOf(r);
  $("strip").innerHTML = rows.map((x,k) => `<a href="#${k+1}" class="${done(x)?'d'+x.verdict:''}${warnOf(x)?' warn':''}${x.locked?' lk':''}${k===i?' cur':''}" title="#${rid(x)} ${done(x)?VL[x.verdict]:'미판정'}">${k+1}</a>`).join("");
  $("strip").querySelectorAll("a").forEach((a,k) => a.onclick = e => { e.preventDefault(); go(k); });
  counts();
}
async function set(patch){
  flushText(false);
  if (rows[i].locked){ $("saved").style.color="#c62828"; $("saved").textContent = "잠긴 판정입니다 (중간 분석 스냅샷 이후 수정 불가)"; return; }
  const r = rows[i], body = {i, verdict:r.verdict, category:r.category, key_agent:$("agent").value, ego_relevant:r.ego_relevant, note:$("note").value, ...patch};
  const res = await fetch("api/update", {method:"POST", headers:{"Content-Type":"application/json"}, body: JSON.stringify(body)});
  if (!res.ok){ $("saved").style.color="#c62828"; $("saved").textContent = "저장 실패: " + await res.text(); return; }
  const keepFocus = document.activeElement;
  Object.assign(rows[i], await res.json());
  if (patch.key_agent !== undefined || patch.note !== undefined){ $("warn").textContent = warnOf(rows[i]); counts(); }
  else { render(); if (keepFocus && keepFocus.id) keepFocus.focus(); }
  $("saved").style.color=""; $("saved").textContent = "저장됨 " + new Date().toLocaleTimeString();
}
function flushText(send=true){ if (timer){ clearTimeout(timer); timer=null; if (send) set({key_agent:$("agent").value, note:$("note").value}); } }
["agent","note"].forEach(id => $(id).addEventListener("input", () => { clearTimeout(timer); timer = setTimeout(() => { timer=null; set({key_agent:$("agent").value, note:$("note").value}); }, 600); }));
function go(k){ if (k<0 || k>=rows.length) return; flushText(); i = k; render(); }
$("prev").onclick = () => go(i-1); $("next").onclick = () => go(i+1);
["gif","png"].forEach(id => $(id).onclick = () => window.open($(id).src, "_blank"));
document.addEventListener("keydown", e => {
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  if (e.target.tagName === "TEXTAREA" || e.target.tagName === "INPUT"){ if (e.key === "Escape") e.target.blur(); return; }
  const k = e.key.toLowerCase(), r = rows[i];
  if (["0","1","2"].includes(k)) set({verdict: k});
  else if (e.key === "Backspace"){ e.preventDefault(); set({verdict: ""}); }
  else if (CK.includes(k)) { const c = CATS[CK.indexOf(k)]; set({category: r.category===c ? "" : c}); }
  else if (k === "z") set({ego_relevant: r.ego_relevant==="1" ? "" : "1"});
  else if (k === "x") set({ego_relevant: r.ego_relevant==="0" ? "" : "0"});
  else if (k === "k"){ e.preventDefault(); $("agent").focus(); }
  else if (k === "m"){ e.preventDefault(); $("note").focus(); }
  else if (k === "l"){ const n = $("note").value; if (!/lane change/i.test(n)){ $("note").value = n ? n + " / Lane Change" : "Lane Change"; set({note: $("note").value}); } }
  else if (e.key === "ArrowLeft") go(i-1);
  else if (e.key === "ArrowRight") go(i+1);
  else if (k === "j"){ const n = rows.findIndex((x,q) => q>i && !done(x)); go(n>=0 ? n : rows.findIndex(x => !done(x))); }
});
window.addEventListener("hashchange", () => { const h = parseInt(location.hash.slice(1)); if (h>=1 && h<=rows.length && h-1 !== i){ flushText(); i = h-1; render(); } });
load();
</script></body></html>"""


def make_handler(store: Store, img_dir: Path, page: str):
    img_root = img_dir.resolve()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype):
            b = body if isinstance(body, bytes) else body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(b)))
            self.send_header("Cache-Control", "no-store" if not ctype.startswith("image/") else "max-age=3600")
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            p = urlparse(self.path).path
            if p in ("/", "/index.html"):
                return self._send(200, page, "text/html; charset=utf-8")
            if p == "/api/rows":
                rows = [{**r, "locked": store.locked.get(r["review_id"], "")} for r in store.rows]
                return self._send(200, json.dumps(rows, ensure_ascii=False), "application/json")
            if p.startswith("/img/"):
                name = unquote(p[5:])
                f = (img_root / name).resolve()
                if IMG_RE.match(name) and f.parent == img_root and f.is_file():
                    return self._send(200, f.read_bytes(), "image/gif" if f.suffix == ".gif" else "image/png")
            self._send(404, "not found", "text/plain; charset=utf-8")

        def do_POST(self):
            if urlparse(self.path).path != "/api/update":
                return self._send(404, "not found", "text/plain; charset=utf-8")
            try:
                d = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                i = int(d["i"])
                if not 0 <= i < len(store.rows):
                    raise IndexError(i)
                self._send(200, json.dumps(store.update(i, d), ensure_ascii=False), "application/json")
            except Exception as e:  # noqa: BLE001
                self._send(400, f"{type(e).__name__}: {e}", "text/plain; charset=utf-8")

    return H


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--run", default="main")
    ap.add_argument("--port", type=int, default=8767)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    cfg = load_config(resolve(a.config))
    run_dir = resolve(cfg["paths"]["runs_root"]) / a.run
    csv_path = run_dir / "review.csv"
    if not csv_path.exists():
        raise SystemExit(f"{csv_path} 없음 → 먼저 python scripts/07_render_review.py --run {a.run}")
    lk = locked_rows(run_dir)
    store = Store(csv_path, dict(zip(lk["review_id"].astype(str), lk["snapshot"])))
    page = PAGE.replace("__CATS__", json.dumps(CATEGORIES, ensure_ascii=False))
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(store, run_dir / "review", page))
    url = f"http://127.0.0.1:{a.port}/"
    print(f"검토 화면: {url}  ({len(store.rows)}개, 잠김 {len(store.locked)}개, 저장: {csv_path})  종료: Ctrl+C")
    if not a.no_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
