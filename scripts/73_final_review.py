"""최종 모델(맥락 두 항 + 기대 위반 축 + 시간 축) 블라인드 검토 화면 — v1 블라인드 검토 방식.

  python scripts/73_final_review.py --build          # 표본 선정·그림 생성 (한 번)
  python scripts/73_final_review.py [--port 8773]     # → http://127.0.0.1:8773  (판정 즉시 저장)

목적: 최종 실험의 아쉬운 점(사람 놀라움 대응, 새 유형 존재, 회전 과대표, 감시기 경보의 실체)을 다시 검토하거나
향후 확인 실험에 쓸 사람 판정을 모은다. 이번 실험 결론에는 쓰지 않는다 (decisions.csv 2026-12-17 사전 고정).
원천 eval3, 출처 5개(제안만 / 잔차만 / 둘 다 / 감시기 경보 / 무작위) × 24 (차량 12 · 보행자 12). 출처·점수는 _key.csv 에만.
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

R = Path("data/runs/expviol/review_final")
E3_CACHE = Path("data/cache/samples/b063e20177")
N_PER = 12
SOURCES = ["제안만", "잔차만", "둘 다", "감시기 경보", "무작위"]
CLS = {"vehicle": ["정지", "유지", "좌회전", "우회전"], "pedestrian": ["정지", "유지", "회전", "횡단 시작"]}
CATS = ["맥락 위반", "단서 배신", "희귀 행동", "복합 상호작용", "주석·추적 오류"]
EXPL = ["알려진 범주", "드문 행동 클래스", "설명 안 됨"]
COLS = ["review_id", "agent_type", "verdict", "category", "explained", "map_predictable", "ego_relevant", "key_agent", "note"]
KEY_AGENT_RE = re.compile(r"^[0-9 ,]{0,40}$")
IMG_RE = re.compile(r"^\d{3}\.(gif|png)$")


def _mod(path, name):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


# ── 표본 선정 ──
def build(limit=None):
    warnings.filterwarnings("ignore")
    if (R / "_key.csv").exists():                      # 표본은 한 번만 고정 (다시 뽑지 않음)
        items = pd.read_csv(R / "_key.csv")
        render(items, limit)
        return
    rng = np.random.default_rng(0)
    st = pd.read_parquet("data/runs/expviol/stress_set/eval3_stress.parquet")
    st = st[~st.noise]
    mon = _mod("scripts/72_monitor.py", "mon")
    dev = mon.mark_failure(mon.load_dev()); e3 = mon.load_eval3()
    e3["noise"] = ((e3.hist_valid_frac < 1) | (e3.fut_valid_frac < 1) | ((e3.agent_type == "vehicle") & (e3.ctx_v_zone == "off_lane")))
    alarm = []
    for ty in ["vehicle", "pedestrian"]:
        f = mon.fit(dev[(dev.agent_type == ty) & (dev.part == "select")], mon.MODELS["M_all"])
        g = e3[e3.agent_type == ty]
        sc = f(g)
        alarm.append(g[sc >= np.quantile(sc, 0.90)])
    alarm = pd.concat(alarm)
    pools = {"제안만": st[st.pool == "제안만"], "잔차만": st[st.pool == "잔차만"], "둘 다": st[st.pool == "둘 다"],
             "감시기 경보": alarm[~alarm.noise], "무작위": e3[~e3.noise]}
    used, items = set(), []
    for src in SOURCES:
        for ty in ["vehicle", "pedestrian"]:
            g = pools[src]; g = g[(g.agent_type == ty) & ~g.clip_token.isin(used)]
            g = g.sample(frac=1, random_state=int(rng.integers(1e9))).drop_duplicates("clip_token")
            pick = g.head(N_PER)
            if len(pick) < N_PER:
                raise SystemExit(f"{src} {ty}: 표본 부족 {len(pick)}")
            used |= set(pick.clip_token)
            items.append(pick[["sample_id", "clip_token", "track_id", "frame_idx", "agent_type", "label"]].assign(source=src))
    items = pd.concat(items).sample(frac=1, random_state=1).reset_index(drop=True)
    items["review_id"] = np.arange(1, len(items) + 1)
    sc = st.set_index("sample_id")[["V_L1_excess", "fde_ctrv", "rank_prop", "rank_res"]]
    key = items.join(sc, on="sample_id")
    R.mkdir(parents=True, exist_ok=True)
    key.to_csv(R / "_key.csv", index=False)
    render(items, limit)


def draw_frame(ax, clip, f, nums, tl, target):
    """밀집 장면용: 대상만 진하게·번호 표시, 다른 객체는 옅게. 번호는 차량과 대상 15 m 안 객체에만."""
    from matplotlib.patches import Polygon as MplPolygon
    from nursurp.eval.render_bev import TYPE_COLOR, _box, draw_map
    ax.clear()
    draw_map(ax, clip.map, tl.get(f))
    a = clip.agents[clip.agents["frame"] == f]
    t = a[a.track_id == target]
    tx, ty = (t.x.iloc[0], t.y.iloc[0]) if len(t) else (np.nan, np.nan)
    for r in a.itertuples():
        if r.track_id == target:
            continue
        col = TYPE_COLOR.get(r.agent_type, "#777")
        near = np.isfinite(tx) and np.hypot(r.x - tx, r.y - ty) <= 15
        if r.agent_type == "vehicle":
            ax.add_patch(MplPolygon(_box(r.x, r.y, r.yaw, r.length, r.width), closed=True, fc=col, alpha=0.45, ec="#333", lw=0.4, zorder=3))
        else:
            ax.scatter([r.x], [r.y], s=10, color=col, alpha=0.35, lw=0, zorder=3)
        if r.agent_type == "vehicle" or near:
            ax.text(r.x, r.y + 1.4, str(nums.get(r.track_id, "?")), fontsize=5.5, color="#777", ha="center", zorder=4, clip_on=True)
    for r in t.itertuples():
        if r.agent_type == "vehicle":
            ax.add_patch(MplPolygon(_box(r.x, r.y, r.yaw, r.length, r.width), closed=True, fc="#c62828", alpha=0.85, ec="k", lw=2.0, zorder=7))
        else:
            ax.scatter([r.x], [r.y], s=90, color="#c62828", ec="k", lw=1.5, zorder=7)
        ax.text(r.x, r.y + 2.0, str(nums.get(r.track_id, "?")), fontsize=10, fontweight="bold", color="#c62828", ha="center", zorder=8, clip_on=True,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#c62828", lw=0.8))
    e = clip.ego[clip.ego["frame"] == f]
    if len(e):
        e = e.iloc[0]
        ax.add_patch(MplPolygon(_box(e.x, e.y, e.yaw, 4.8, 2.0), closed=True, fc="#444", ec="k", zorder=6))
        ax.text(e.x, e.y + 1.8, "EGO", fontsize=6.5, ha="center", zorder=8, clip_on=True)


def render(items, limit=None):
    import matplotlib
    matplotlib.use("Agg"); matplotlib.rcParams["font.family"] = "AppleGothic"; matplotlib.rcParams["axes.unicode_minus"] = False
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from nursurp.eval.render_bev import _frame_artists, agent_numbers
    from nursurp.io.loader import load_clip
    cfg = load_config("configs/surprise_v2.yaml")
    clips = pd.read_parquet(E3_CACHE / "clip_index.parquet").set_index("clip_token")
    rows = []
    todo = items.sort_values("review_id")
    if limit:
        todo = todo.head(limit)
    for r in todo.itertuples():
        rid = f"{r.review_id:03d}"
        if (R / f"{rid}.gif").exists() and (R / f"{rid}.png").exists():     # 이미 만든 그림은 건너뜀
            rows.append(dict(review_id=r.review_id, agent_type=r.agent_type, verdict="", category="", explained="", map_predictable="", ego_relevant="", key_agent="", note=""))
            continue
        clip = load_clip(clips.loc[r.clip_token, "clip_dir"], cfg["schema"], with_reasoning=False)
        nums = agent_numbers(clip)
        tl = {f: dict(zip(g["lane_id"], g["status"])) for f, g in clip.tl.groupby("frame")}
        f0 = int(r.frame_idx)
        tr = clip.agents[clip.agents.track_id == r.track_id].sort_values("frame")
        win = tr[(tr.frame >= f0 - 30) & (tr.frame <= f0 + 30)]
        past, fut = tr[(tr.frame >= f0 - 30) & (tr.frame <= f0)], tr[(tr.frame >= f0) & (tr.frame <= f0 + 30)]
        cx, cy = win.x.mean(), win.y.mean()
        base_half = 22.0 if r.agent_type == "vehicle" else 12.0            # 보행자는 더 가까이
        half = max(base_half, max(np.ptp(win.x), np.ptp(win.y)) / 2 + (14 if r.agent_type == "vehicle" else 6))
        lim = lambda ax: (ax.set_xlim(cx - half, cx + half), ax.set_ylim(cy - half, cy + half), ax.set_aspect("equal"), ax.set_xticks([]), ax.set_yticks([]))
        # 움직임 GIF: t0−3 s ~ t0+3 s, 대상 강조, 지나온 경로
        fig, ax = plt.subplots(figsize=(5, 5), dpi=90)
        frames = [f for f in range(max(0, f0 - 30), min(clip.n_frames, f0 + 31), 2)]
        def upd(f):
            draw_frame(ax, clip, f, nums, tl, r.track_id)
            seen_p = tr[(tr.frame >= f0 - 30) & (tr.frame <= min(f, f0))]
            ax.plot(seen_p.x, seen_p.y, "-", color="#555", lw=2.4, zorder=6)
            if f > f0:
                seen_f = tr[(tr.frame >= f0) & (tr.frame <= f)]
                ax.plot(seen_f.x, seen_f.y, "-", color="#c62828", lw=2.8, zorder=6)
            lim(ax)
            ax.set_title(f"#{rid}  대상 {nums.get(r.track_id, '?')}  t0{(f - f0) / clip.hz:+.1f}s" + ("  (t0)" if f == f0 else ""), fontsize=9,
                         color="#c62828" if f >= f0 else "#1d2330")
            return []
        FuncAnimation(fig, upd, frames=frames, blit=False).save(R / f"{rid}.gif", writer=PillowWriter(fps=5))
        plt.close(fig)
        # 요약 PNG: t0 장면 + 과거 3 s(점선)·다음 3 s(빨강)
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
        rows.append(dict(review_id=r.review_id, agent_type=r.agent_type, verdict="", category="", explained="", map_predictable="", ego_relevant="", key_agent="", note=""))
        print(rid, end=" ", flush=True)
    old = {}
    if (R / "review.csv").exists():
        with open(R / "review.csv", newline="", encoding="utf-8") as f:
            old = {int(x["review_id"]): x for x in csv.DictReader(f)}
    for x in rows:
        old.setdefault(int(x["review_id"]), x)                         # 이미 판정한 항목은 그대로 유지
    with open(R / "review.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS, lineterminator="\n"); w.writeheader(); w.writerows([old[k] for k in sorted(old)])
    print("\n저장:", R / "review.csv", "·", len(old), "항목")


# ── 저장 ──
class Store:
    def __init__(self, p):
        self.p, self.lock = p, threading.Lock()
        with open(p, newline="", encoding="utf-8") as f:
            r = csv.DictReader(f); self.cols, self.rows = list(r.fieldnames), list(r)
        for row in self.rows:
            for c in self.cols:
                row[c] = row.get(c) or ""

    def update(self, i, d):
        new = {"verdict": str(d.get("verdict", "")), "category": str(d.get("category", "")), "explained": str(d.get("explained", "")),
               "map_predictable": str(d.get("map_predictable", "")), "ego_relevant": str(d.get("ego_relevant", "")),
               "key_agent": str(d.get("key_agent", "")).strip(), "note": str(d.get("note", ""))[:2000]}
        if new["verdict"] not in ["", "0", "1", "2"]: raise ValueError("verdict")
        if new["category"] not in CATS + [""]: raise ValueError("category")
        if new["explained"] not in EXPL + [""]: raise ValueError("explained")
        if new["map_predictable"] not in ["", "0", "1"] or new["ego_relevant"] not in ["", "0", "1"]: raise ValueError("yes/no")
        if not KEY_AGENT_RE.match(new["key_agent"]): raise ValueError("key_agent (숫자와 쉼표만)")
        with self.lock:
            self.rows[i].update(new)
            fd, tmp = tempfile.mkstemp(dir=self.p.parent, prefix=".review_", suffix=".csv")
            with os.fdopen(fd, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=self.cols, lineterminator="\n"); w.writeheader(); w.writerows(self.rows)
            os.replace(tmp, self.p)
            return self.rows[i]


PAGE = r"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><title>최종 모델 블라인드 검토</title>
<style>
:root{--bg:#f6f7f9;--card:#fff;--ink:#1d2330;--mute:#667085;--line:#e3e6eb;--v0:#6d6d6d;--v1:#ef6c00;--v2:#c62828;--sel:#1f4e9b}
*{box-sizing:border-box}body{margin:0;font:14px/1.5 -apple-system,BlinkMacSystemFont,"Apple SD Gothic Neo",sans-serif;background:var(--bg);color:var(--ink)}
header{display:flex;gap:16px;align-items:center;padding:10px 18px;background:var(--card);border-bottom:1px solid var(--line);position:sticky;top:0;z-index:2}
header h1{font-size:16px;margin:0}.counts span{margin-right:12px;color:var(--mute)}.counts b{color:var(--ink)}
main{display:grid;grid-template-columns:1fr 380px;gap:16px;padding:16px 18px}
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
input,textarea{width:100%;font:inherit;border:1px solid var(--line);border-radius:8px;padding:7px 8px}textarea{min-height:60px}
.strip{display:flex;flex-wrap:wrap;gap:3px;margin-top:12px}.strip a{width:30px;height:24px;display:grid;place-items:center;border-radius:5px;border:1px solid var(--line);text-decoration:none;color:var(--ink);font-size:11px;background:#fff}
.strip a.cur{outline:2px solid var(--ink)}.strip a.d0{background:#eeeeee}.strip a.d1{background:#fff3e0}.strip a.d2{background:#ffebee}.strip a.warn{border-color:#c62828;border-style:dashed}
.legend{font-size:12.5px;color:var(--mute)}.legend li{margin:2px 0}.legend b{color:var(--ink)}
.saved{font-size:12px;min-height:18px;color:#2e7d32}.warnmsg{font-size:12px;color:#c62828;min-height:16px}
.anchor{margin-top:8px;padding:8px 10px;border-radius:8px;background:#fff8e1;border:1px solid #f3d27a;font-size:12.5px;line-height:1.55}.anchor span{color:var(--mute)}
.anchor details{margin-top:6px}.anchor summary{cursor:pointer;font-weight:600}
.ex{width:100%;border-collapse:collapse;margin-top:4px}.ex td{padding:2px 4px;border-top:1px solid #f0e2b0;vertical-align:top}
.ex td:last-child{width:34px;text-align:center;font-weight:700}.e2{color:var(--v2)}.e1{color:var(--v1)}.e0{color:var(--v0)}
.purpose{font-size:12.5px;color:var(--mute);margin:0 0 10px}
.nav{display:flex;gap:8px;align-items:center;margin-bottom:10px}.nav .t{font-weight:600;flex:1}
</style></head><body>
<header><h1>최종 모델 블라인드 검토</h1><div class="counts" id="counts"></div></header>
<main>
 <section class="card">
  <p class="purpose">빨간 원·굵은 테두리 = <b>대상 객체</b>. 이 객체가 t0 이후 3초 동안 한 행동을 판정합니다. 점수와 출처는 화면에 없습니다(블라인드). 판정은 누르는 즉시 저장됩니다.</p>
  <div class="nav"><button id="prev">← 이전</button><div class="t" id="title"></div><button id="next">다음 →</button></div>
  <div class="imgs">
   <figure><img id="gif" alt=""><figcaption>움직임 (t0−3 s ~ t0+3 s, 회색 경로 = t0 전, 빨강 = t0 후) · 클릭하면 새 탭</figcaption></figure>
   <figure><img id="png" alt=""><figcaption>요약 (t0 장면, 과거 3초 점선 · 다음 3초 빨강) · 클릭하면 새 탭</figcaption></figure>
  </div>
  <div class="strip" id="strip"></div>
 </section>
 <aside>
  <div class="card">
   <h3>판정 verdict (대상 객체의 t0 이후 행동)</h3><div class="row r3" id="vbtns"></div>
   <div class="anchor"><b>① 대상이 실제로 이상한 행동을 했나?</b> 아니면 → <b>0</b><br><span>"~할 수 있음", "조짐"처럼 가능성만 있으면 0. 조짐이 실제 행동으로 이어졌으면 그 행동으로 판정.</span><br><b>② 했다면:</b> 운전자가 놀라 <b>즉시 감속하거나 피할</b> 정도 → <b>2</b> · <b>자연스럽게 대응</b>할 수 있으면 → <b>1</b><br><span>특이해 보이는 이유가 오류뿐이면 → 0 + 주석·추적 오류</span>
   <details><summary>예시</summary><table class="ex">
    <tr><td>보행자가 횡단보도 아닌 곳에서 갑자기 자차 앞으로 뛰어듦</td><td class="e2">2</td></tr>
    <tr><td>앞차가 깜빡이 없이 자차 차로로 급하게 끼어듦</td><td class="e2">2</td></tr>
    <tr><td>주차돼 있던 차가 갑자기 출발해 차로로 나옴</td><td class="e2">2</td></tr>
    <tr><td>차가 후진해 다가옴</td><td class="e2">2</td></tr>
    <tr><td>멀리 자차와 무관한 위치에서 무단횡단</td><td class="e1">1</td></tr>
    <tr><td>교차로에서 회전 (차로·형상상 회전할 곳)</td><td class="e0">0</td></tr>
    <tr><td>건너려는 사람이 많아 위험해 보임 (실제 행동 없음)</td><td class="e0">0</td></tr>
   </table></details></div>
   <h3>범주 category (1·2면)</h3><div class="row r2" id="cbtns"></div>
   <h3>무엇으로 설명되나 explained</h3><div class="row r3" id="xbtns"></div>
   <h3>도로 형상으로 예상 가능했나 map_predictable</h3><div class="row r2" id="mbtns"></div>
   <h3>자율주행차 관련 ego_relevant</h3><div class="row r2" id="ebtns"></div>
   <h3>핵심 객체 번호 (대상과 다르면) <kbd>K</kbd></h3><input id="agent" placeholder="예: 53 또는 53,64" inputmode="numeric">
   <h3>메모 <kbd>M</kbd> (새 유형이면 짧게 설명)</h3><textarea id="note" placeholder="예: 정차 차량 뒤에서 보행자 출발"></textarea>
   <div class="warnmsg" id="warn"></div><div class="saved" id="saved"></div>
  </div>
  <div class="card legend" style="margin-top:12px">
   <b>verdict</b>
   <ul><li><b>0 평범</b>: 흔한 행동. 위험해 보이기만 하고 실제로 이상한 행동이 없으면 0.</li>
    <li><b>1 다소 특이</b>: 눈에 띄지만 (a)·(b) 중 하나가 약함.</li>
    <li><b>2 명백한 엣지 케이스</b>: (a) 장면을 알아도 2초 전에 예상하기 어렵고 <i>그리고</i> (b) 자율주행차의 반응이 필요(또는 가까웠다면 필요).</li></ul>
   <b>범주</b>: 맥락 위반(그 장소에서 드문 행동, 예: 신호 무시·역주행) · 단서 배신(움직임 단서와 반대 행동, 예: 서행하다 갑자기 진행) · 희귀 행동 · 복합 상호작용 · 주석·추적 오류<br>
   <b>설명</b>: 알려진 범주(급정지·끼어들기 등 이름 붙은 행동) · 드문 행동 클래스(회전·횡단 시작처럼 드물 뿐 평범한 행동) · <b>설명 안 됨 = 새 유형</b>(메모에 설명)<br>
   <b>도로 형상</b>: 차로·교차로 모양만 보고도 그 행동(특히 회전)을 예상할 수 있었으면 <b>예</b>.<br>
   <b>키</b>: <kbd>0</kbd><kbd>1</kbd><kbd>2</kbd> verdict <kbd>⌫</kbd> 취소 · <kbd>A</kbd>–<kbd>G</kbd> 범주 · <kbd>Q</kbd><kbd>W</kbd><kbd>E</kbd> 설명 · <kbd>Y</kbd>/<kbd>N</kbd> 도로 형상 · <kbd>Z</kbd>/<kbd>X</kbd> 자차 관련 · <kbd>←</kbd><kbd>→</kbd> 이동 · <kbd>J</kbd> 다음 미판정 · 입력칸에서 <kbd>Esc</kbd>
  </div>
 </aside>
</main>
<script>
const CATS = __CATS__, EXPL = __EXPL__, CK = ["a","s","d","f","g"], XK = ["q","w","e"];
const VL = {"0":"평범","1":"다소 특이","2":"명백한 엣지"};
let rows = [], i = 0, timer = null;
const $ = id => document.getElementById(id);
const rid = r => String(r.review_id).padStart(3,"0");
const done = r => r.verdict !== "";
const warnOf = r => (r.verdict === "1" || r.verdict === "2") && !r.category ? "verdict 1·2인데 범주가 비어 있습니다." : (r.explained === "설명 안 됨" && !r.note ? "새 유형이면 메모에 짧게 설명해 주세요." : "");
async function load(){ rows = await (await fetch("api/rows")).json(); const h = parseInt(location.hash.slice(1)); i = (h>=1 && h<=rows.length) ? h-1 : 0; render(); }
function counts(){
  const n = rows.filter(done).length, c = {"0":0,"1":0,"2":0}; rows.forEach(r => { if (r.verdict in c) c[r.verdict]++; });
  const w = rows.filter(r => warnOf(r)).length;
  $("counts").innerHTML = `<span>판정 <b>${n}/${rows.length}</b></span>` + ["0","1","2"].map(v => `<span>${v} ${VL[v]} <b>${c[v]}</b></span>`).join("") + (w ? `<span style="color:#c62828">확인 필요 <b style="color:#c62828">${w}</b></span>` : "");
}
function btn(cls, sel, key, label, attr){ return `<button class="${cls}${sel?' sel':''}" ${attr}><kbd>${key}</kbd> ${label}</button>`; }
function render(){
  const r = rows[i]; location.hash = String(i+1);
  $("title").textContent = `검토 #${rid(r)}  (${i+1} / ${rows.length}) · ${r.agent_type === "vehicle" ? "차량" : "보행자"}`;
  $("gif").src = `img/${rid(r)}.gif`; $("png").src = `img/${rid(r)}.png`;
  $("vbtns").innerHTML = ["0","1","2"].map(v => btn("v"+v, r.verdict===v, v, VL[v], `data-v="${v}"`)).join("");
  $("cbtns").innerHTML = CATS.map((c,k) => btn("", r.category===c, CK[k].toUpperCase(), c, `data-c="${c}"`)).join("");
  $("xbtns").innerHTML = EXPL.map((c,k) => btn("", r.explained===c, XK[k].toUpperCase(), c, `data-x="${c}"`)).join("");
  $("mbtns").innerHTML = btn("", r.map_predictable==="1", "Y", "예", 'data-m="1"') + btn("", r.map_predictable==="0", "N", "아니오", 'data-m="0"');
  $("ebtns").innerHTML = btn("", r.ego_relevant==="1", "Z", "예", 'data-e="1"') + btn("", r.ego_relevant==="0", "X", "아니오", 'data-e="0"');
  $("vbtns").querySelectorAll("button").forEach(b => b.onclick = () => set({verdict: r.verdict===b.dataset.v ? "" : b.dataset.v}));
  $("cbtns").querySelectorAll("button").forEach(b => b.onclick = () => set({category: r.category===b.dataset.c ? "" : b.dataset.c}));
  $("xbtns").querySelectorAll("button").forEach(b => b.onclick = () => set({explained: r.explained===b.dataset.x ? "" : b.dataset.x}));
  $("mbtns").querySelectorAll("button").forEach(b => b.onclick = () => set({map_predictable: r.map_predictable===b.dataset.m ? "" : b.dataset.m}));
  $("ebtns").querySelectorAll("button").forEach(b => b.onclick = () => set({ego_relevant: r.ego_relevant===b.dataset.e ? "" : b.dataset.e}));
  $("agent").value = r.key_agent || ""; $("note").value = r.note || ""; $("saved").textContent = ""; $("warn").textContent = warnOf(r);
  $("strip").innerHTML = rows.map((x,k) => `<a href="#${k+1}" class="${done(x)?'d'+x.verdict:''}${warnOf(x)?' warn':''}${k===i?' cur':''}" title="#${rid(x)} ${done(x)?VL[x.verdict]:'미판정'}">${k+1}</a>`).join("");
  $("strip").querySelectorAll("a").forEach((a,k) => a.onclick = e => { e.preventDefault(); go(k); });
  counts();
}
async function set(patch){
  flushText(false);
  const r = rows[i], body = {i, verdict:r.verdict, category:r.category, explained:r.explained, map_predictable:r.map_predictable, ego_relevant:r.ego_relevant, key_agent:$("agent").value, note:$("note").value, ...patch};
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
  else if (XK.includes(k)) { const c = EXPL[XK.indexOf(k)]; set({explained: r.explained===c ? "" : c}); }
  else if (k === "y") set({map_predictable: r.map_predictable==="1" ? "" : "1"});
  else if (k === "n") set({map_predictable: r.map_predictable==="0" ? "" : "0"});
  else if (k === "z") set({ego_relevant: r.ego_relevant==="1" ? "" : "1"});
  else if (k === "x") set({ego_relevant: r.ego_relevant==="0" ? "" : "0"});
  else if (k === "k"){ e.preventDefault(); $("agent").focus(); }
  else if (k === "m"){ e.preventDefault(); $("note").focus(); }
  else if (e.key === "ArrowLeft") go(i-1);
  else if (e.key === "ArrowRight") go(i+1);
  else if (k === "j"){ const n = rows.findIndex((x,q) => q>i && !done(x)); go(n>=0 ? n : rows.findIndex(x => !done(x))); }
});
window.addEventListener("hashchange", () => { const h = parseInt(location.hash.slice(1)); if (h>=1 && h<=rows.length && h-1 !== i){ flushText(); i = h-1; render(); } });
load();
</script></body></html>"""


def serve(port, no_browser):
    store = Store(R / "review.csv")
    page = PAGE.replace("__CATS__", json.dumps(CATS, ensure_ascii=False)).replace("__EXPL__", json.dumps(EXPL, ensure_ascii=False)).encode()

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
                row = store.update(i, d)
                self._send(200, json.dumps(row, ensure_ascii=False).encode(), "application/json; charset=utf-8")
            except Exception as e:  # noqa: BLE001
                self._send(400, str(e).encode(), "text/plain; charset=utf-8")

    print(f"검토 화면: http://127.0.0.1:{port}/  (저장: {R / 'review.csv'})")
    if not no_browser:
        import webbrowser; webbrowser.open(f"http://127.0.0.1:{port}/")
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--build", action="store_true"); ap.add_argument("--port", type=int, default=8773); ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="--build 때 앞에서부터 몇 개만 그림 생성 (나머지는 나중에 같은 명령으로 추가)")
    a = ap.parse_args()
    build(a.limit) if a.build else serve(a.port, a.no_browser)
