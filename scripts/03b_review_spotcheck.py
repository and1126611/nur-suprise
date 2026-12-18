"""Day 1 게이트: 스팟 체크 이미지를 브라우저에서 보며 correct 를 y/n 으로 채우는 로컬 검토 화면.

  python scripts/03b_review_spotcheck.py            # → http://127.0.0.1:8765
  python scripts/03b_review_spotcheck.py --run main --port 8765

- data/runs/<run>/spotcheck.csv 를 읽고, 판정할 때마다 같은 파일에 바로 저장한다 (임시 파일 → 교체).
- 처음 열 때 기존 correct/confidence/basis/note 를 draft_* 열로 보존한다 (1차 판정 초안). 사람 판정은
  correct 에 쓰고 reviewer=human, human_note 에 메모를 남긴다.
- 키: Y 맞음 · N 틀림 · U 판정 취소 · ←/→ 이전/다음 · J 다음 미검토 · M 메모 입력 · 1~9 클래스 이동
- 표준 라이브러리만 사용하고 127.0.0.1 에만 연다.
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

DRAFT_COLS = ["correct", "confidence", "basis", "note"]
HUMAN_COLS = ["human_note", "reviewer"]

# 클래스별 판정 기준 (labels/labeler.py, configs/default.yaml labels.* 요약)
GUIDE = {
    "vehicle_STOP": "3초 뒤 마지막 0.5초 평균 속도 < 0.5 m/s. 감속 후 정지, 대기열 정지 모두 STOP.",
    "vehicle_KEEP": "회전·정지가 아닌 주행. 차선 변경은 KEEP 에 병합됨 (flags 에 lane_change 로만 표시).",
    "vehicle_TURN_L": "실제 이동 방향 기준 마지막 진행 방향이 +30° 이상 바뀌고, 시작–끝 직선 거리 ≥ 3 m.",
    "vehicle_TURN_R": "실제 이동 방향 기준 마지막 진행 방향이 −30° 이상 바뀌고, 시작–끝 직선 거리 ≥ 3 m.",
    "pedestrian_STOP": "3초 평균 속도 < 0.3 m/s.",
    "pedestrian_KEEP": "걷기 유지. 방향 변화 45° 미만.",
    "pedestrian_TURN": "걷던 방향(서 있었으면 처음 걷기 시작한 방향) 기준 45° 이상 꺾음, 이동 ≥ 1 m.",
    "pedestrian_CROSS_START": "차도 밖·가장자리에서 시작해 3초 안에 차도로 1 m 이상 들어감. "
                              "또는 차도 위에서 차로 방향과 45° 이상 각도로 가로지름 (flags: onroad_cross).",
}


class Store:
    """spotcheck.csv 읽기·쓰기 (스레드 안전)."""

    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.Lock()
        with open(path, newline="", encoding="utf-8") as f:
            r = csv.DictReader(f)
            self.cols = list(r.fieldnames or [])
            self.rows = list(r)
        changed = False
        for c in DRAFT_COLS:
            if f"draft_{c}" not in self.cols:
                self.cols.append(f"draft_{c}")
                for row in self.rows:
                    row[f"draft_{c}"] = row.get(c, "") if row.get("reviewer", "") != "human" else ""
                changed = True
        for c in DRAFT_COLS + HUMAN_COLS:
            if c not in self.cols:
                self.cols.append(c)
                for row in self.rows:
                    row[c] = ""
                changed = True
        if changed:
            # 초안은 draft_* 로 옮겼으므로, 사람이 아직 보지 않은 행의 correct 는 초안 값을 그대로 둔다
            self._write()

    def _write(self):
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".spotcheck_", suffix=".csv")
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=self.cols)
            w.writeheader()
            w.writerows(self.rows)
        os.replace(tmp, self.path)

    def update(self, i: int, correct: str, note: str) -> dict:
        with self.lock:
            row = self.rows[i]
            if correct in ("y", "n"):
                row["correct"], row["reviewer"] = correct, "human"
            else:  # 판정 취소 → 초안으로 되돌림
                row["correct"] = row.get("draft_correct", "")
                row["reviewer"] = "claude-draft" if row["correct"] else ""
            row["human_note"] = note
            self._write()
            return row


def enrich(rows: list[dict], cfg: dict) -> dict:
    """samples.parquet 에서 flags·ambiguous 를 붙인다 (없으면 생략)."""
    try:
        import pandas as pd
        from nursurp.utils.cli import stage_keys, stage_path
        p = stage_path(cfg, "samples", stage_keys(cfg)["samples"], "samples.parquet")
        s = pd.read_parquet(p, columns=["sample_id", "flags", "ambiguous", "location", "scenario_type"])
        s = s[s["sample_id"].isin({r["sample_id"] for r in rows})].set_index("sample_id")
        return {k: {"flags": str(v["flags"]), "ambiguous": bool(v["ambiguous"]), "location": str(v["location"]),
                    "scenario": str(v["scenario_type"])} for k, v in s.iterrows()}
    except Exception as e:  # noqa: BLE001 - 보조 정보라 실패해도 화면은 연다
        print(f"(flags 보조 정보 생략: {e!r})")
        return {}


def make_handler(store: Store, run_dir: Path, extra: dict):
    root = run_dir.resolve()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):  # 조용히
            pass

        def _send(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = unquote(urlparse(self.path).path)
            if path == "/":
                return self._send(200, PAGE.encode(), "text/html; charset=utf-8")
            if path == "/api/data":
                with store.lock:
                    data = {"rows": store.rows, "guide": GUIDE, "extra": extra, "csv": str(store.path)}
                return self._send(200, json.dumps(data, ensure_ascii=False).encode(), "application/json")
            if path.startswith("/img/"):
                f = (root / path[len("/img/"):]).resolve()
                if root in f.parents and f.suffix == ".png" and f.is_file():
                    return self._send(200, f.read_bytes(), "image/png")
                return self._send(404, b"not found", "text/plain")
            return self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if urlparse(self.path).path != "/api/save":
                return self._send(404, b"not found", "text/plain")
            n = int(self.headers.get("Content-Length", 0))
            try:
                d = json.loads(self.rfile.read(n))
                row = store.update(int(d["i"]), str(d.get("correct", "")), str(d.get("note", ""))[:500])
            except (ValueError, KeyError, IndexError) as e:
                return self._send(400, str(e).encode(), "text/plain")
            return self._send(200, json.dumps(row, ensure_ascii=False).encode(), "application/json")

    return H


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--run", default="main")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    cfg = load_config(resolve(a.config))
    run_dir = resolve(cfg["paths"]["runs_root"]) / a.run
    csv_path = run_dir / "spotcheck.csv"
    if not csv_path.exists():
        raise SystemExit(f"{csv_path} 가 없습니다. 먼저 python scripts/03_spotcheck_labels.py --run {a.run}")
    store = Store(csv_path)
    extra = enrich(store.rows, cfg)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(store, run_dir, extra))
    url = f"http://127.0.0.1:{a.port}"
    print(f"검토 화면: {url}   (판정은 {csv_path} 에 바로 저장, Ctrl+C 로 종료)")
    if not a.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


PAGE = r"""<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8"><title>스팟 체크 검토</title>
<style>
:root{--bg:#f6f7f9;--panel:#fff;--line:#e3e6ea;--text:#1d2125;--muted:#6b7280;--y:#1f9d55;--n:#d64545;--draft:#8a6d00;--accent:#2f6fde}
*{box-sizing:border-box}body{margin:0;font:14px/1.45 -apple-system,BlinkMacSystemFont,"Apple SD Gothic Neo","Segoe UI",sans-serif;background:var(--bg);color:var(--text);display:grid;grid-template-columns:270px 1fr;height:100vh}
aside{background:var(--panel);border-right:1px solid var(--line);overflow:auto;padding:14px}
h1{font-size:15px;margin:0 0 4px}.sub{color:var(--muted);font-size:12px;margin-bottom:12px;word-break:break-all}
.cls{display:block;width:100%;text-align:left;border:1px solid var(--line);background:#fff;border-radius:8px;padding:8px 10px;margin:0 0 6px;cursor:pointer}
.cls.on{border-color:var(--accent);box-shadow:0 0 0 2px #2f6fde22}.cls .nm{font-weight:600;display:flex;justify-content:space-between}
.bar{height:6px;background:#eef0f3;border-radius:3px;margin:6px 0 4px;display:flex;overflow:hidden}.bar i{display:block;height:100%}
.meta{font-size:12px;color:var(--muted);display:flex;justify-content:space-between}
.pass{font-size:11px;padding:1px 6px;border-radius:9px;font-weight:600}.ok{background:#e3f6ea;color:var(--y)}.no{background:#fde8e8;color:var(--n)}
.filters{margin:12px 0;padding-top:10px;border-top:1px solid var(--line)}.filters label{display:block;margin:4px 0;cursor:pointer}
.keys{font-size:12px;color:var(--muted);border-top:1px solid var(--line);padding-top:10px}.keys kbd{background:#eef0f3;border:1px solid var(--line);border-bottom-width:2px;border-radius:4px;padding:0 5px;font:11px ui-monospace,monospace}
main{overflow:auto;padding:16px 22px;display:flex;flex-direction:column;gap:12px}
.top{display:flex;align-items:center;gap:10px;flex-wrap:wrap}.top h2{margin:0;font-size:18px}.pos{color:var(--muted)}
.chip{font-size:12px;border:1px solid var(--line);background:#fff;border-radius:12px;padding:2px 9px}
.imgwrap{background:#fff;border:1px solid var(--line);border-radius:10px;padding:8px}.imgwrap img{width:100%;height:auto;display:block;cursor:zoom-in}
.imgwrap.zoom img{width:auto;max-width:none;cursor:zoom-out}.imgwrap.zoom{overflow:auto}
.legend{font-size:12px;color:var(--muted);display:flex;gap:14px;flex-wrap:wrap}.legend b{display:inline-block;width:18px;height:3px;vertical-align:middle;margin-right:4px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:12px}.card{background:#fff;border:1px solid var(--line);border-radius:10px;padding:12px}
.card h3{margin:0 0 6px;font-size:13px;color:var(--muted);font-weight:600}
.draft{font-size:13px}.draft .v{font-weight:700}.v.y{color:var(--y)}.v.n{color:var(--n)}
.btns{display:flex;gap:8px;margin-top:8px}.btns button{flex:1;font-size:15px;padding:10px;border-radius:8px;border:1px solid var(--line);background:#fff;cursor:pointer;font-weight:600}
.btns .by.on{background:var(--y);color:#fff;border-color:var(--y)}.btns .bn.on{background:var(--n);color:#fff;border-color:var(--n)}
.btns .by:hover{border-color:var(--y)}.btns .bn:hover{border-color:var(--n)}
textarea{width:100%;min-height:54px;margin-top:8px;border:1px solid var(--line);border-radius:6px;padding:6px;font:inherit;resize:vertical}
.nav{display:flex;gap:8px}.nav button{padding:6px 12px;border-radius:6px;border:1px solid var(--line);background:#fff;cursor:pointer}
.strip{display:flex;gap:4px;flex-wrap:wrap}.strip span{width:22px;height:22px;border-radius:4px;border:1px solid var(--line);font-size:10px;display:flex;align-items:center;justify-content:center;cursor:pointer;background:#fff;color:var(--muted)}
.strip span.hy{background:var(--y);color:#fff;border-color:var(--y)}.strip span.hn{background:var(--n);color:#fff;border-color:var(--n)}
.strip span.dy{border-color:var(--y);color:var(--y)}.strip span.dn{border-color:var(--n);color:var(--n)}.strip span.cur{outline:2px solid var(--accent);outline-offset:1px}
.strip span.low::after{content:"";position:relative;top:-8px;left:2px;width:5px;height:5px;border-radius:50%;background:var(--draft)}
.toast{position:fixed;right:18px;bottom:18px;background:#1d2125;color:#fff;padding:8px 12px;border-radius:8px;font-size:13px;opacity:0;transition:opacity .2s}.toast.on{opacity:.92}
.empty{color:var(--muted);padding:40px;text-align:center}
</style></head><body>
<aside>
  <h1>스팟 체크 검토</h1><div class="sub" id="csv"></div>
  <div id="classes"></div>
  <div class="filters">
    <label><input type="checkbox" id="fLow"> 초안 확신 낮음만</label>
    <label><input type="checkbox" id="fTodo"> 사람이 아직 안 본 것만</label>
    <label><input type="checkbox" id="fDraftN"> 초안이 '틀림'인 것만</label>
  </div>
  <div class="keys"><kbd>Y</kbd> 맞음 <kbd>N</kbd> 틀림 <kbd>U</kbd> 판정 취소<br><kbd>←</kbd><kbd>→</kbd> 이전/다음 <kbd>J</kbd> 다음 미검토<br><kbd>M</kbd> 메모 <kbd>1</kbd>~<kbd>9</kbd> 클래스 <kbd>Z</kbd> 확대</div>
</aside>
<main id="main"><div class="empty">불러오는 중…</div></main>
<div class="toast" id="toast"></div>
<script>
let D=null, cls=null, pos=0;
const $=s=>document.querySelector(s);
const key=r=>r.agent_type+"_"+r.label;
const human=r=>r.reviewer==="human"?r.correct:"";
const final_=r=>human(r)||r.draft_correct||"";
function toast(t){const e=$("#toast");e.textContent=t;e.classList.add("on");clearTimeout(e._t);e._t=setTimeout(()=>e.classList.remove("on"),1200)}
function classes(){const m=new Map();D.rows.forEach((r,i)=>{const k=key(r);if(!m.has(k))m.set(k,[]);m.get(k).push(i)});return m}
function list(){const ids=classes().get(cls)||[];return ids.filter(i=>{const r=D.rows[i];
  if($("#fLow").checked&&r.draft_confidence!=="low")return false;
  if($("#fTodo").checked&&human(r))return false;
  if($("#fDraftN").checked&&r.draft_correct!=="n")return false;return true})}
function renderSide(){const box=$("#classes");box.innerHTML="";let n=0;
  for(const [k,ids] of classes()){n++;const rs=ids.map(i=>D.rows[i]);
    const y=rs.filter(r=>final_(r)==="y").length, no=rs.filter(r=>final_(r)==="n").length, h=rs.filter(r=>human(r)).length, low=rs.filter(r=>r.draft_confidence==="low").length;
    const need=Math.ceil(rs.length*0.85);const b=document.createElement("button");b.className="cls"+(k===cls?" on":"");
    b.innerHTML=`<div class="nm"><span>${n}. ${k.replace("_"," · ")}</span><span class="pass ${y>=need?"ok":"no"}">${y}/${rs.length}</span></div>
    <div class="bar"><i style="width:${100*y/rs.length}%;background:var(--y)"></i><i style="width:${100*no/rs.length}%;background:var(--n)"></i></div>
    <div class="meta"><span>사람 검토 ${h}/${rs.length}</span><span>확신 낮음 ${low}</span></div>`;
    b.onclick=()=>{cls=k;pos=0;render()};box.appendChild(b)}}
function render(){renderSide();const L=list(),m=$("#main");
  if(!L.length){m.innerHTML=`<div class="empty">이 조건에 맞는 이미지가 없습니다.</div>`;return}
  pos=Math.max(0,Math.min(pos,L.length-1));const i=L[pos],r=D.rows[i],x=D.extra[r.sample_id]||{},h=human(r);
  const all=classes().get(cls);
  m.innerHTML=`<div class="top"><h2>${cls.replace("_"," · ")}</h2><span class="pos">${pos+1} / ${L.length}</span>
    <span class="chip">${r.file.split("/").pop()}</span>${x.ambiguous?'<span class="chip">모호 표시</span>':""}
    ${x.flags&&x.flags!=="[]"&&x.flags!==""?`<span class="chip">flags: ${x.flags}</span>`:""}${x.location?`<span class="chip">${x.location}</span>`:""}
    <span style="flex:1"></span><div class="nav"><button id="prev">← 이전</button><button id="next">다음 →</button></div></div>
  <div class="imgwrap" id="iw"><img src="/img/${encodeURI(r.file)}" alt=""></div>
  <div class="legend"><span><b style="background:#8e5fc2"></b>과거 2초</span><span><b style="background:#e377c2;border-top:1px dashed #e377c2"></b>미래 3초 (점선)</span><span>굵은 테두리 = 대상 · 검은 박스 = EGO · 주황 점 = 보행자</span><span>칸: t0−2s · t0 · t0+3s</span></div>
  <div class="grid">
    <div class="card"><h3>판정 기준</h3>${D.guide[cls]||""}</div>
    <div class="card"><h3>1차 판정 초안 (Claude)</h3><div class="draft">
      <span class="v ${r.draft_correct}">${r.draft_correct==="y"?"맞음":r.draft_correct==="n"?"틀림":"-"}</span> · 확신 ${r.draft_confidence||"-"} · 근거 ${r.draft_basis||"-"}<br>${r.draft_note||""}</div></div>
  </div>
  <div class="card"><h3>내 판정 ${h?`<span class="v ${h}">(${h==="y"?"맞음":"틀림"} 저장됨)</span>`:"(아직 없음 · 초안 값이 CSV 에 있음)"}</h3>
    <div class="btns"><button class="by ${h==="y"?"on":""}" id="by">✓ 맞음 (Y)</button><button class="bn ${h==="n"?"on":""}" id="bn">✗ 틀림 (N)</button></div>
    <textarea id="note" placeholder="메모 (선택, M 으로 포커스 · Enter 로 저장)">${r.human_note||""}</textarea></div>
  <div class="card"><h3>이 클래스 전체 (채운 칸 = 내 판정, 테두리 = 초안, 점 = 확신 낮음)</h3><div class="strip">${all.map(j=>{const q=D.rows[j],hh=human(q);
    return `<span data-j="${j}" class="${hh?"h"+hh:q.draft_correct?"d"+q.draft_correct:""} ${q.draft_confidence==="low"?"low":""} ${j===i?"cur":""}" title="${q.file.split("/").pop()}">${q.file.split("/").pop().slice(0,3)}</span>`}).join("")}</div></div>`;
  $("#prev").onclick=()=>{pos--;render()};$("#next").onclick=()=>{pos++;render()};
  $("#by").onclick=()=>save(i,"y");$("#bn").onclick=()=>save(i,"n");
  $("#iw").onclick=()=>$("#iw").classList.toggle("zoom");
  const nt=$("#note");nt.onkeydown=e=>{if(e.key==="Enter"&&!e.shiftKey){e.preventDefault();save(i,h||"",true);nt.blur()}else if(e.key==="Escape")nt.blur()};
  document.querySelectorAll(".strip span").forEach(s=>s.onclick=()=>{const j=+s.dataset.j;const L2=list();let p=L2.indexOf(j);
    if(p<0){["fLow","fTodo","fDraftN"].forEach(id=>$("#"+id).checked=false);p=list().indexOf(j)}pos=p;render()});
  const nx=L[pos+1];if(nx!==undefined){new Image().src="/img/"+encodeURI(D.rows[nx].file)}}
async function save(i,c,noteOnly){const note=($("#note")||{}).value||"";
  const res=await fetch("/api/save",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({i,correct:c,note})});
  if(!res.ok){toast("저장 실패: "+await res.text());return}
  D.rows[i]=await res.json();toast(noteOnly?"메모 저장":c==="y"?"맞음 저장":c==="n"?"틀림 저장":"판정 취소 (초안으로)");
  if(!noteOnly&&c){const L=list();const p=L.indexOf(i);pos=p>=0?p+1:pos;if(pos>=L.length)pos=L.length-1}render()}
document.addEventListener("keydown",e=>{if(!D||e.target.tagName==="TEXTAREA"||e.metaKey||e.ctrlKey)return;const L=list(),i=L[pos];
  if(e.key==="ArrowRight"){pos++;render()}else if(e.key==="ArrowLeft"){pos--;render()}
  else if(e.key==="y"||e.key==="Y"){if(i!==undefined)save(i,"y")}else if(e.key==="n"||e.key==="N"){if(i!==undefined)save(i,"n")}
  else if(e.key==="u"||e.key==="U"){if(i!==undefined)save(i,"")}
  else if(e.key==="m"||e.key==="M"){e.preventDefault();$("#note")&&$("#note").focus()}
  else if(e.key==="z"||e.key==="Z"){$("#iw")&&$("#iw").classList.toggle("zoom")}
  else if(e.key==="j"||e.key==="J"){const p=L.findIndex((j,k)=>k>pos&&!human(D.rows[j]));if(p>=0){pos=p;render()}else toast("뒤에 미검토 없음")}
  else if(/^[1-9]$/.test(e.key)){const ks=[...classes().keys()];if(ks[+e.key-1]){cls=ks[+e.key-1];pos=0;render()}}});
["fLow","fTodo","fDraftN"].forEach(id=>document.getElementById(id).onchange=()=>{pos=0;render()});
fetch("/api/data").then(r=>r.json()).then(d=>{D=d;$("#csv").textContent=d.csv;cls=key(d.rows[0]);render()});
</script></body></html>"""

if __name__ == "__main__":
    main()
