"""최종 모델 구성 요소별 블라인드 검토 화면 — 상황맥락 항 · 행동단서 항(두 항 벡터맵) + 기대 위반 축 + 시간 축.

  python scripts/74_vector_review.py --build [--limit 30]   # 표본 선정(한 번 고정)·그림 생성
  python scripts/74_vector_review.py [--port 8774]           # → http://127.0.0.1:8774  (판정 즉시 저장)

GIF·PNG 구성은 scripts/73_final_review.py 와 같다. 판정 문항은 최종 모델의 구성 요소에 맞췄다.
원천 개발 점검 부분, 층 5개(맥락 항만 높음 / 단서 항만 높음 / 둘 다 높음 / 둘 다 낮음 / 갑작스러움 높음) × 6.
층과 점수는 _key.csv 에만 (decisions.csv 2026-12-17 사전 고정). 이번 실험 결론에는 쓰지 않는다.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import re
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

R = Path("data/runs/expviol/review_vector")
PER = 3
STRATA = ["맥락 항만 높음", "단서 항만 높음", "둘 다 높음", "둘 다 낮음", "갑작스러움 높음"]
FIELDS = {
    "ctx": ["0", "1", "2"],            # 상황맥락 기대: 흔함 / 다소 드묾 / 매우 드묾
    "cue": ["0", "1", "2"],            # 행동단서 기대: 단서대로 / 애매 / 단서와 반대
    "betray": ["속도", "가감속", "횡이동", "진행 방향", "움직임 연장", "없음"],
    "overall": ["0", "1", "2"],        # 종합 기대 위반
    "abrupt": ["순간적", "서서히", "위반 없음"],
    "precursor": ["1", "0"],           # 조짐 있음 / 없음
    "noise": ["1", "0"],
    "ego_relevant": ["1", "0"],
}
COLS = ["review_id", "agent_type"] + list(FIELDS) + ["note"]
IMG_RE = re.compile(r"^\d{3}\.(gif|png)$")


def _mod(path, name):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def build(limit=None):
    warnings.filterwarnings("ignore")
    if (R / "_key.csv").exists():
        return render(pd.read_csv(R / "_key.csv"), limit)
    rng = np.random.default_rng(0)
    s = pd.read_parquet("data/runs/surprise_v2/longtail/samples.parquet",
                        columns=["sample_id", "clip_token", "track_id", "frame_idx", "agent_type", "label", "part", "ctx_q", "cue_q", "joint_q"])
    s = s[s.part == "check"]
    t = pd.read_parquet("data/runs/expviol/temporal.parquet", columns=["sample_id", "A", "S_tmax", "exceed"])
    ss = pd.read_parquet("data/cache/samples/4b6d07f307/samples.parquet", columns=["sample_id", "hist_valid_frac", "fut_valid_frac", "ctx_v_zone"])
    d = s.merge(t, on="sample_id", how="left").merge(ss, on="sample_id")
    d = d[~((d.hist_valid_frac < 1) | (d.fut_valid_frac < 1) | ((d.agent_type == "vehicle") & (d.ctx_v_zone == "off_lane")))]
    excl = set()
    k1 = pd.read_csv("data/runs/expviol/review/_key.csv"); excl |= set(k1.sample_id.str.split(":").str[0])
    k2 = pd.read_csv("data/runs/expviol/review_final/_key.csv"); excl |= set(k2.clip_token)
    d = d[~d.clip_token.isin(excl)]
    # 갑작스러움 층: A 의 18% 가 1.0 동률이라 '상위 5%'가 정의되지 않음 → 임계 초과(exceed)가 있고 A ≥ 0.8 (decisions.csv 정정, 표본 보기 전)
    cond = {"맥락 항만 높음": (d.ctx_q >= 0.95) & (d.cue_q < 0.8), "단서 항만 높음": (d.cue_q >= 0.95) & (d.ctx_q < 0.8),
            "둘 다 높음": (d.ctx_q >= 0.95) & (d.cue_q >= 0.95), "둘 다 낮음": (d.ctx_q < 0.8) & (d.cue_q < 0.8), "갑작스러움 높음": (d.exceed.fillna(False).astype(bool)) & (d.A >= 0.8)}
    used, items = set(), []
    for st in STRATA:
        for ty in ["vehicle", "pedestrian"]:
            g = d[cond[st] & (d.agent_type == ty) & ~d.clip_token.isin(used)]
            g = g.sample(frac=1, random_state=int(rng.integers(1e9))).drop_duplicates("clip_token").head(PER)
            if len(g) < PER:
                raise SystemExit(f"{st} {ty}: 표본 부족 {len(g)}")
            used |= set(g.clip_token)
            items.append(g.assign(stratum=st))
    items = pd.concat(items).sample(frac=1, random_state=1).reset_index(drop=True)
    items["review_id"] = np.arange(1, len(items) + 1)
    R.mkdir(parents=True, exist_ok=True)
    items[["review_id", "stratum", "sample_id", "clip_token", "track_id", "frame_idx", "agent_type", "label", "ctx_q", "cue_q", "joint_q", "A", "S_tmax"]].to_csv(R / "_key.csv", index=False)
    render(items, limit)


def render(items, limit=None):
    import matplotlib
    matplotlib.use("Agg"); matplotlib.rcParams["font.family"] = "AppleGothic"; matplotlib.rcParams["axes.unicode_minus"] = False
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from nursurp.eval.render_bev import agent_numbers
    from nursurp.io.loader import load_clip
    draw_frame = _mod("scripts/73_final_review.py", "fr").draw_frame
    cfg = load_config("configs/surprise_v2.yaml")
    clips = pd.read_csv("data/runs/surprise_v2/dev_clips.csv").set_index("clip_token")
    rows = []
    todo = items.sort_values("review_id")
    if limit:
        todo = todo.head(limit)
    for r in todo.itertuples():
        rid = f"{r.review_id:03d}"
        rows.append({c: "" for c in COLS} | {"review_id": r.review_id, "agent_type": r.agent_type})
        if (R / f"{rid}.gif").exists() and (R / f"{rid}.png").exists():
            continue
        clip = load_clip(clips.loc[r.clip_token, "clip_dir"], cfg["schema"], with_reasoning=False)
        nums = agent_numbers(clip)
        tl = {f: dict(zip(g["lane_id"], g["status"])) for f, g in clip.tl.groupby("frame")}
        f0 = int(r.frame_idx)
        tr = clip.agents[clip.agents.track_id == r.track_id].sort_values("frame")
        win = tr[(tr.frame >= f0 - 30) & (tr.frame <= f0 + 30)]
        past, fut = tr[(tr.frame >= f0 - 30) & (tr.frame <= f0)], tr[(tr.frame >= f0) & (tr.frame <= f0 + 30)]
        cx, cy = win.x.mean(), win.y.mean()
        base_half = 22.0 if r.agent_type == "vehicle" else 12.0
        half = max(base_half, max(np.ptp(win.x), np.ptp(win.y)) / 2 + (14 if r.agent_type == "vehicle" else 6))
        lim = lambda ax: (ax.set_xlim(cx - half, cx + half), ax.set_ylim(cy - half, cy + half), ax.set_aspect("equal"), ax.set_xticks([]), ax.set_yticks([]))
        fig, ax = plt.subplots(figsize=(5, 5), dpi=90)
        frames = [f for f in range(max(0, f0 - 30), min(clip.n_frames, f0 + 31), 2)]
        def upd(f):
            draw_frame(ax, clip, f, nums, tl, r.track_id)
            sp = tr[(tr.frame >= f0 - 30) & (tr.frame <= min(f, f0))]
            ax.plot(sp.x, sp.y, "-", color="#555", lw=2.4, zorder=6)
            if f > f0:
                sf = tr[(tr.frame >= f0) & (tr.frame <= f)]
                ax.plot(sf.x, sf.y, "-", color="#c62828", lw=2.8, zorder=6)
            lim(ax)
            ax.set_title(f"#{rid}  대상 {nums.get(r.track_id, '?')}  t0{(f - f0) / clip.hz:+.1f}s" + ("  (t0)" if f == f0 else ""), fontsize=9,
                         color="#c62828" if f >= f0 else "#1d2330")
            return []
        FuncAnimation(fig, upd, frames=frames, blit=False).save(R / f"{rid}.gif", writer=PillowWriter(fps=5))
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(6, 6), dpi=110)
        draw_frame(ax, clip, f0, nums, tl, r.track_id)
        ax.plot(past.x, past.y, "--", color="#555", lw=2.4, zorder=6, label="과거 3초")
        ax.plot(fut.x, fut.y, "-", color="#c62828", lw=3.0, zorder=6, label="다음 3초 (실제)")
        if len(fut):
            ax.scatter([fut.x.iloc[-1]], [fut.y.iloc[-1]], marker="X", s=90, color="#c62828", ec="k", lw=0.8, zorder=8)
        cur = tr[tr.frame == f0]
        if len(cur):
            ax.scatter([cur.x.iloc[0]], [cur.y.iloc[0]], s=260, facecolors="none", edgecolors="#c62828", lw=2.2, zorder=8)
        moved = float(np.hypot(fut.x.iloc[-1] - fut.x.iloc[0], fut.y.iloc[-1] - fut.y.iloc[0])) if len(fut) > 1 else 0.0
        lim(ax); ax.legend(loc="lower right", fontsize=8)
        ax.set_title(f"#{rid} · 대상 번호 {nums.get(r.track_id, '?')} (빨강) · t0 장면 · 다음 3초 이동 {moved:.1f} m", fontsize=10)
        fig.tight_layout(); fig.savefig(R / f"{rid}.png"); plt.close(fig)
        print(rid, end=" ", flush=True)
    old = {}
    if (R / "review.csv").exists():
        with open(R / "review.csv", newline="", encoding="utf-8") as f:
            old = {int(x["review_id"]): x for x in csv.DictReader(f)}
    for x in rows:
        old.setdefault(int(x["review_id"]), x)
    with open(R / "review.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS, lineterminator="\n"); w.writeheader(); w.writerows([old[k] for k in sorted(old)])
    print("\n저장:", R / "review.csv", "·", len(old), "항목")


class Store:
    def __init__(self, p):
        self.p, self.lock = p, threading.Lock()
        with open(p, newline="", encoding="utf-8") as f:
            r = csv.DictReader(f); self.cols, self.rows = list(r.fieldnames), list(r)
        for row in self.rows:
            for c in self.cols:
                row[c] = row.get(c) or ""

    def update(self, i, d):
        new = {k: str(d.get(k, "")) for k in FIELDS}
        for k, ok in FIELDS.items():
            if new[k] not in ok + [""]:
                raise ValueError(f"{k} {new[k]!r}")
        new["note"] = str(d.get("note", ""))[:2000]
        with self.lock:
            self.rows[i].update(new)
            fd, tmp = tempfile.mkstemp(dir=self.p.parent, prefix=".review_", suffix=".csv")
            with os.fdopen(fd, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=self.cols, lineterminator="\n"); w.writeheader(); w.writerows(self.rows)
            os.replace(tmp, self.p)
            return self.rows[i]


PAGE = r"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><title>벡터맵 · 기대 위반 · 시간 축 검토</title>
<style>
:root{--bg:#f6f7f9;--card:#fff;--ink:#1d2330;--mute:#667085;--line:#e3e6eb;--l0:#6d6d6d;--l1:#ef6c00;--l2:#c62828;--sel:#1f4e9b}
*{box-sizing:border-box}body{margin:0;font:14px/1.5 -apple-system,BlinkMacSystemFont,"Apple SD Gothic Neo",sans-serif;background:var(--bg);color:var(--ink)}
header{display:flex;gap:16px;align-items:center;padding:10px 18px;background:var(--card);border-bottom:1px solid var(--line);position:sticky;top:0;z-index:2}
header h1{font-size:16px;margin:0}.counts span{margin-right:12px;color:var(--mute)}.counts b{color:var(--ink)}
main{display:grid;grid-template-columns:1fr 400px;gap:16px;padding:16px 18px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px}
.imgs{display:grid;grid-template-columns:1fr 1fr;gap:10px}.imgs figure{margin:0}.imgs figcaption{font-size:12px;color:var(--mute)}
.imgs img{width:100%;border:1px solid var(--line);border-radius:6px;background:#fff;cursor:zoom-in}
h3{font-size:13px;margin:12px 0 4px}h3:first-child{margin-top:0}.q{font-size:12px;color:var(--mute);margin:0 0 6px}
.sec{font-size:11px;letter-spacing:.04em;color:var(--sel);font-weight:700;margin:14px 0 2px;border-top:1px solid var(--line);padding-top:10px}.sec:first-child{border-top:0;padding-top:0;margin-top:0}
.row{display:grid;gap:6px}.r3{grid-template-columns:repeat(3,1fr)}.r2{grid-template-columns:1fr 1fr}
button{font:inherit;font-size:13px;padding:6px 8px;border-radius:8px;border:1px solid var(--line);background:#fff;cursor:pointer;text-align:left}
button.sel{color:#fff;background:var(--sel);border-color:var(--sel)}
button.l0.sel{background:var(--l0);border-color:var(--l0)}button.l1.sel{background:var(--l1);border-color:var(--l1)}button.l2.sel{background:var(--l2);border-color:var(--l2)}
kbd{font:11px ui-monospace,monospace;border:1px solid var(--line);border-radius:4px;padding:0 4px;background:#f2f4f7;color:var(--ink)}
button.sel kbd{background:rgba(255,255,255,.2);color:#fff;border-color:rgba(255,255,255,.4)}
textarea{width:100%;font:inherit;border:1px solid var(--line);border-radius:8px;padding:7px 8px;min-height:52px}
.cell{margin-top:8px;padding:8px 10px;border-radius:8px;background:#eef3fb;border:1px solid #c9d8f0;font-size:13px}.cell b{color:var(--sel)}
.grid2{display:grid;grid-template-columns:auto 1fr 1fr;gap:2px;font-size:11.5px;margin-top:6px}.grid2 div{padding:3px 5px;border-radius:4px;background:#fff;border:1px solid #dfe6f2;text-align:center}.grid2 .h{background:none;border:0;color:var(--mute)}.grid2 .on{background:var(--sel);color:#fff;border-color:var(--sel);font-weight:700}
.strip{display:flex;flex-wrap:wrap;gap:3px;margin-top:12px}.strip a{width:30px;height:24px;display:grid;place-items:center;border-radius:5px;border:1px solid var(--line);text-decoration:none;color:var(--ink);font-size:11px;background:#fff}
.strip a.cur{outline:2px solid var(--ink)}.strip a.d0{background:#eeeeee}.strip a.d1{background:#fff3e0}.strip a.d2{background:#ffebee}.strip a.part{border-style:dashed;border-color:#ef6c00}
.legend{font-size:12.5px;color:var(--mute)}.legend b{color:var(--ink)}.legend li{margin:2px 0}
.saved{font-size:12px;min-height:18px;color:#2e7d32}.warnmsg{font-size:12px;color:#c62828;min-height:16px}
.purpose{font-size:12.5px;color:var(--mute);margin:0 0 10px}
.nav{display:flex;gap:8px;align-items:center;margin-bottom:10px}.nav .t{font-weight:600;flex:1}
</style></head><body>
<header><h1>벡터맵 · 기대 위반 · 시간 축 검토</h1><div class="counts" id="counts"></div></header>
<main>
 <section class="card">
  <p class="purpose">빨강 = <b>대상 객체</b>. 최종 모델의 구성 요소(상황맥락 항 · 행동단서 항 · 종합 기대 위반 · 시간 축)를 사람이 따로 판정합니다. 모델 점수와 층은 화면에 없습니다(블라인드). 누르는 즉시 저장됩니다.</p>
  <div class="nav"><button id="prev">← 이전</button><div class="t" id="title"></div><button id="next">다음 →</button></div>
  <div class="imgs">
   <figure><img id="gif" alt=""><figcaption>움직임 (t0−3 s ~ t0+3 s, 회색 = t0 전, 빨강 = t0 후) · 클릭하면 새 탭</figcaption></figure>
   <figure><img id="png" alt=""><figcaption>요약 (t0 장면, 과거 3초 점선 · 다음 3초 빨강) · 클릭하면 새 탭</figcaption></figure>
  </div>
  <div class="strip" id="strip"></div>
  <div class="card legend" style="margin-top:12px">
   <b>판정 순서</b>
   <ol>
    <li><b>상황맥락 기대</b>: 움직임은 잊고 <i>장소·상황만</i> 봤을 때 이 행동이 흔한가. 예) 교차로 회전 차선의 좌회전 = 흔함, 차도 한가운데 보행자 정지 = 매우 드묾.</li>
    <li><b>행동단서 기대</b>: 장소는 잊고 <i>t0까지 3초 움직임만</i> 봤을 때 이 행동이 예상되나. 감속하다 멈춤 = 단서대로, 직진하다 갑자기 꺾음 = 단서와 반대.</li>
    <li><b>배신 단서</b>(2번이 1·2일 때): 어떤 기대가 깨졌나. 속도 수준 · 가감속 · 횡이동 · 진행 방향 · 움직임 연장(지금 움직임이 이어질 것이라는 기대).</li>
    <li><b>종합 기대 위반</b>: 장소와 움직임을 <i>함께</i> 알아도 예상 밖이었나. 0 예상대로 · 1 다소 예상 밖 · 2 크게 예상 밖. <i>실제로 일어난 행동만</i> 판정.</li>
    <li><b>시간 축</b>: 위반이 한순간(1초 안)에 몰렸나, 서서히 진행됐나 · t0 전에 조짐(감속·방향 틀기 시작 등)이 보였나.</li>
    <li><b>추적 잡음</b>: 상자·궤적 자체가 튀거나 이상하면 예 (그때 종합 판정은 행동 기준).</li>
   </ol>
   <b>키</b>: <kbd>Q</kbd><kbd>W</kbd><kbd>E</kbd> 맥락 0·1·2 · <kbd>A</kbd><kbd>S</kbd><kbd>D</kbd> 단서 0·1·2 · <kbd>1</kbd>–<kbd>6</kbd> 배신 단서 · <kbd>Z</kbd><kbd>X</kbd><kbd>C</kbd> 종합 0·1·2 · <kbd>U</kbd><kbd>I</kbd><kbd>O</kbd> 순간·서서히·없음 · <kbd>Y</kbd>/<kbd>N</kbd> 조짐 · <kbd>T</kbd> 잡음 · <kbd>G</kbd> 자차 관련 · <kbd>M</kbd> 메모 · <kbd>←</kbd><kbd>→</kbd> · <kbd>J</kbd> 다음 미완료
  </div>
 </section>
 <aside>
  <div class="card">
   <div class="sec">두 항 벡터맵</div>
   <h3>① 상황맥락 기대 (맥락 항)</h3><p class="q">장소·상황만 보면 이 행동은?</p><div class="row r3" id="b_ctx"></div>
   <h3>② 행동단서 기대 (단서 항)</h3><p class="q">t0까지 움직임만 보면 이 행동은?</p><div class="row r3" id="b_cue"></div>
   <div class="cell" id="cell"></div>
   <h3>③ 배신 단서 (②가 1·2일 때)</h3><div class="row r3" id="b_betray"></div>
   <div class="sec">기대 위반 축</div>
   <h3>④ 종합 기대 위반 (결합)</h3><p class="q">장소와 움직임을 함께 알아도 예상 밖이었나?</p><div class="row r3" id="b_overall"></div>
   <div class="sec">시간 축</div>
   <h3>⑤ 갑작스러움</h3><div class="row r3" id="b_abrupt"></div>
   <h3>⑥ t0 전 조짐</h3><div class="row r2" id="b_precursor"></div>
   <div class="sec">기타</div>
   <div class="row r2"><div><h3>추적 잡음</h3><div class="row r2" id="b_noise"></div></div><div><h3>자차 관련</h3><div class="row r2" id="b_ego_relevant"></div></div></div>
   <h3>메모 <kbd>M</kbd></h3><textarea id="note" placeholder="예: 정차 차량 뒤에서 보행자 출발"></textarea>
   <div class="warnmsg" id="warn"></div><div class="saved" id="saved"></div>
  </div>
 </aside>
</main>
<script>
const OPT = {
  ctx: [["0","흔함","Q","l0"],["1","다소 드묾","W","l1"],["2","매우 드묾","E","l2"]],
  cue: [["0","단서대로","A","l0"],["1","애매","S","l1"],["2","단서와 반대","D","l2"]],
  betray: [["속도","속도 수준","1",""],["가감속","가감속","2",""],["횡이동","횡이동","3",""],["진행 방향","진행 방향","4",""],["움직임 연장","움직임 연장","5",""],["없음","없음","6",""]],
  overall: [["0","예상대로","Z","l0"],["1","다소 예상 밖","X","l1"],["2","크게 예상 밖","C","l2"]],
  abrupt: [["순간적","순간적","U",""],["서서히","서서히","I",""],["위반 없음","위반 없음","O",""]],
  precursor: [["1","있음","Y",""],["0","없음","N",""]],
  noise: [["1","예","T",""],["0","아니오","",""]],
  ego_relevant: [["1","예","G",""],["0","아니오","",""]],
};
const REQ = ["ctx","cue","overall","abrupt","precursor"];
let rows = [], i = 0, timer = null;
const $ = id => document.getElementById(id);
const rid = r => String(r.review_id).padStart(3,"0");
const complete = r => REQ.every(k => r[k] !== "") && (r.cue === "0" || r.betray !== "");
const started = r => Object.keys(OPT).some(k => r[k] !== "");
function cellOf(r){
  if (r.ctx === "" || r.cue === "") return null;
  const c = r.ctx !== "0", u = r.cue !== "0";
  return !c && !u ? "일치 (둘 다 예상대로)" : c && !u ? "맥락 위반 (장소엔 드묾, 움직임엔 예상됨)" : !c && u ? "단서 배신 (장소엔 흔함, 움직임과 반대)" : "롱테일 (둘 다 예상 밖)";
}
function warnOf(r){
  if (r.cue !== "" && r.cue !== "0" && !r.betray) return "단서 기대가 1·2이면 배신 단서를 골라 주세요.";
  if (r.overall === "0" && r.abrupt && r.abrupt !== "위반 없음") return "종합 위반 0이면 갑작스러움은 보통 ‘위반 없음’입니다. 확인해 주세요.";
  return "";
}
async function load(){ rows = await (await fetch("api/rows")).json(); const h = parseInt(location.hash.slice(1)); i = (h>=1 && h<=rows.length) ? h-1 : 0; render(); }
function counts(){
  const n = rows.filter(complete).length, p = rows.filter(r => started(r) && !complete(r)).length;
  const cells = {}; rows.forEach(r => { const c = cellOf(r); if (c) { const k = c.split(" ")[0]; cells[k] = (cells[k]||0)+1; } });
  $("counts").innerHTML = `<span>완료 <b>${n}/${rows.length}</b></span>` + (p ? `<span>진행 중 <b>${p}</b></span>` : "") + Object.entries(cells).map(([k,v]) => `<span>${k} <b>${v}</b></span>`).join("");
}
function render(){
  const r = rows[i]; location.hash = String(i+1);
  $("title").textContent = `검토 #${rid(r)}  (${i+1} / ${rows.length}) · ${r.agent_type === "vehicle" ? "차량" : "보행자"}`;
  $("gif").src = `img/${rid(r)}.gif`; $("png").src = `img/${rid(r)}.png`;
  for (const [k, opts] of Object.entries(OPT)) {
    $("b_"+k).innerHTML = opts.map(([v,l,key,cls]) => `<button class="${cls}${r[k]===v?' sel':''}" data-k="${k}" data-v="${v}">${key?`<kbd>${key}</kbd> `:""}${l}</button>`).join("");
    $("b_"+k).querySelectorAll("button").forEach(b => b.onclick = () => set({[k]: r[k]===b.dataset.v ? "" : b.dataset.v}));
  }
  const c = cellOf(r);
  const on = (cc, uu) => r.ctx !== "" && r.cue !== "" && (r.ctx !== "0") === cc && (r.cue !== "0") === uu ? " on" : "";
  $("cell").innerHTML = `벡터맵 칸: <b>${c || "①·② 판정 후 표시"}</b><div class="grid2"><div class="h"></div><div class="h">단서 예상됨</div><div class="h">단서 예상 밖</div>
    <div class="h">맥락 흔함</div><div class="${on(false,false)}">일치</div><div class="${on(false,true)}">단서 배신</div>
    <div class="h">맥락 드묾</div><div class="${on(true,false)}">맥락 위반</div><div class="${on(true,true)}">롱테일</div></div>`;
  $("note").value = r.note || ""; $("saved").textContent = ""; $("warn").textContent = warnOf(r);
  $("strip").innerHTML = rows.map((x,k) => `<a href="#${k+1}" class="${complete(x)?'d'+x.overall:''}${started(x)&&!complete(x)?' part':''}${k===i?' cur':''}" title="#${rid(x)} ${complete(x)?'완료':started(x)?'진행 중':'미판정'}">${k+1}</a>`).join("");
  $("strip").querySelectorAll("a").forEach((a,k) => a.onclick = e => { e.preventDefault(); go(k); });
  counts();
}
async function set(patch){
  flushText(false);
  const r = rows[i], body = {i, note: $("note").value};
  Object.keys(OPT).forEach(k => body[k] = r[k]); Object.assign(body, patch);
  const res = await fetch("api/update", {method:"POST", headers:{"Content-Type":"application/json"}, body: JSON.stringify(body)});
  if (!res.ok){ $("saved").style.color="#c62828"; $("saved").textContent = "저장 실패: " + await res.text(); return; }
  Object.assign(rows[i], await res.json());
  if (patch.note !== undefined){ $("warn").textContent = warnOf(rows[i]); counts(); } else render();
  $("saved").style.color=""; $("saved").textContent = "저장됨 " + new Date().toLocaleTimeString();
}
function flushText(send=true){ if (timer){ clearTimeout(timer); timer=null; if (send) set({note:$("note").value}); } }
$("note").addEventListener("input", () => { clearTimeout(timer); timer = setTimeout(() => { timer=null; set({note:$("note").value}); }, 600); });
function go(k){ if (k<0 || k>=rows.length) return; flushText(); i = k; render(); }
$("prev").onclick = () => go(i-1); $("next").onclick = () => go(i+1);
["gif","png"].forEach(id => $(id).onclick = () => window.open($(id).src, "_blank"));
const KEYS = {}; for (const [k, opts] of Object.entries(OPT)) opts.forEach(([v,l,key]) => { if (key) KEYS[key.toLowerCase()] = [k, v]; });
document.addEventListener("keydown", e => {
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  if (e.target.tagName === "TEXTAREA"){ if (e.key === "Escape") e.target.blur(); return; }
  const k = e.key.toLowerCase(), r = rows[i];
  if (KEYS[k]) { const [f, v] = KEYS[k]; if (f === "noise" || f === "ego_relevant") set({[f]: r[f]==="1" ? "0" : "1"}); else set({[f]: r[f]===v ? "" : v}); }
  else if (k === "m"){ e.preventDefault(); $("note").focus(); }
  else if (e.key === "ArrowLeft") go(i-1);
  else if (e.key === "ArrowRight") go(i+1);
  else if (k === "j"){ const n = rows.findIndex((x,q) => q>i && !complete(x)); go(n>=0 ? n : rows.findIndex(x => !complete(x))); }
});
window.addEventListener("hashchange", () => { const h = parseInt(location.hash.slice(1)); if (h>=1 && h<=rows.length && h-1 !== i){ flushText(); i = h-1; render(); } });
load();
</script></body></html>"""


def serve(port, no_browser):
    store = Store(R / "review.csv")
    page = PAGE.encode()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype):
            self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

        def do_GET(self):
            path = unquote(urlparse(self.path).path)
            if path in ("/", "/index.html"):
                return self._send(200, page, "text/html; charset=utf-8")
            if path == "/api/rows":
                return self._send(200, json.dumps(store.rows, ensure_ascii=False).encode(), "application/json; charset=utf-8")
            if path.startswith("/img/") and IMG_RE.match(path[5:]):
                f = R / path[5:]
                if f.exists():
                    return self._send(200, f.read_bytes(), "image/gif" if f.suffix == ".gif" else "image/png")
            self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if urlparse(self.path).path != "/api/update":
                return self._send(404, b"not found", "text/plain")
            try:
                d = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                i = int(d.get("i", -1))
                if not 0 <= i < len(store.rows):
                    raise ValueError("i")
                self._send(200, json.dumps(store.update(i, d), ensure_ascii=False).encode(), "application/json; charset=utf-8")
            except Exception as e:  # noqa: BLE001
                self._send(400, str(e).encode(), "text/plain; charset=utf-8")

    print(f"검토 화면: http://127.0.0.1:{port}/  (저장: {R / 'review.csv'})")
    if not no_browser:
        import webbrowser; webbrowser.open(f"http://127.0.0.1:{port}/")
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--build", action="store_true"); ap.add_argument("--port", type=int, default=8774)
    ap.add_argument("--no-browser", action="store_true"); ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    build(a.limit) if a.build else serve(a.port, a.no_browser)
