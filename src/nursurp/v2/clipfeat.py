"""클립 한 번 읽기로 v2 평가에 필요한 것을 만든다.

  - E1 (객체가 일으킨 근접 사건, 사후): 로그 ego 와 TTC < ttc_s 또는 간격 < gap_m 인 프레임에, 그 객체가 직전
    lookback_s 안에 급가감속·큰 방향 전환·정지 후 출발 중 하나를 보였으면 사건. 엄격판(B)은 간격 조건에 상대 속도
    > 1 m/s 와 간격 < 1 m 를 요구한다. Surprise 모델을 쓰지 않는다.
  - 샘플별 근접 특징: 사후 창 (t0, t0+3초] 의 최소 간격·최소 TTC(S2 오프라인), t0 의 간격·TTC(실시간).
  - S9 ego 특징(cue_ego_*), S8 상호작용 특징(cue_int_*): 프레임 ≤ t0 만 쓴다(인과적).
  - n_near: 클립 안에서 ego 와 near_m 안에 들어온 차량·보행자 수 (통제 변수).
  - S13 약한 라벨: reasoning 텍스트 키워드.
"""
from __future__ import annotations

import math
import re

import numpy as np
import pandas as pd
import shapely

from nursurp.planning.interaction import EGO_L, EGO_REAR, EGO_W

TYPES = ("vehicle", "pedestrian")
DT = 0.1
TTC_CAP, GAP_CAP = 10.0, 40.0


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _corners(cx, cy, yaw, l, w):
    c, s = np.cos(yaw), np.sin(yaw)
    dx = np.stack([l / 2, l / 2, -l / 2, -l / 2], -1)
    dy = np.stack([w / 2, -w / 2, -w / 2, w / 2], -1)
    x = cx[:, None] + dx * c[:, None] - dy * s[:, None]
    y = cy[:, None] + dx * s[:, None] + dy * c[:, None]
    return np.stack([x, y], -1)


def _ego(clip):
    n = clip.n_frames
    e = clip.ego.sort_values("frame")
    E = np.full((n, 5), np.nan)   # cx, cy, yaw, vx, vy
    f = e["frame"].to_numpy(int)
    off = EGO_L / 2 - EGO_REAR
    yaw = e["yaw"].to_numpy(float)
    E[f, 0] = e["x"].to_numpy(float) + off * np.cos(yaw)
    E[f, 1] = e["y"].to_numpy(float) + off * np.sin(yaw)
    E[f, 2] = yaw
    vx, vy = e["vx"].to_numpy(float), e["vy"].to_numpy(float)
    E[f, 3], E[f, 4] = vx, vy
    s = pd.DataFrame(E).interpolate(limit_direction="both").to_numpy().copy()
    bad = ~np.isfinite(E[:, 3])
    if bad.any():
        g = np.gradient(s[:, :2], axis=0) / DT
        s[bad, 3:5] = g[bad]
    return s


def _agent_frames(clip):
    a = clip.agents[clip.agents["agent_type"].isin(TYPES)].copy()
    a = a.sort_values(["track_id", "frame"])
    for c in ("vx", "vy"):
        a[c] = a[c].astype(float)
    # 속도 결측은 위치 차분으로
    g = a.groupby("track_id", sort=False)
    dxdt = g["x"].diff() / (g["frame"].diff() * DT)
    dydt = g["y"].diff() / (g["frame"].diff() * DT)
    a["vx"] = a["vx"].where(np.isfinite(a["vx"]), dxdt)
    a["vy"] = a["vy"].where(np.isfinite(a["vy"]), dydt)
    a[["vx", "vy"]] = a[["vx", "vy"]].fillna(0.0)
    a["speed"] = np.hypot(a["vx"], a["vy"])
    return a.reset_index(drop=True)


def _pairs(a, E):
    """객체 행마다 그 프레임 ego 와의 박스 간격·TTC·상대속도."""
    f = a["frame"].to_numpy(int)
    ex, ey, eyaw, evx, evy = (E[f, i] for i in range(5))
    px, py = a["x"].to_numpy(float) - ex, a["y"].to_numpy(float) - ey
    cd = np.hypot(px, py)
    gap = np.full(len(a), GAP_CAP)
    m = cd < GAP_CAP
    if m.any():
        ca = _corners(a["x"].to_numpy(float)[m], a["y"].to_numpy(float)[m], a["yaw"].to_numpy(float)[m],
                      np.maximum(a["length"].to_numpy(float)[m], 0.3), np.maximum(a["width"].to_numpy(float)[m], 0.3))
        ce = _corners(ex[m], ey[m], eyaw[m], np.full(m.sum(), EGO_L), np.full(m.sum(), EGO_W))
        gap[m] = shapely.distance(shapely.polygons(ca), shapely.polygons(ce))
    rvx, rvy = a["vx"].to_numpy(float) - evx, a["vy"].to_numpy(float) - evy
    closing = -(px * rvx + py * rvy) / np.maximum(cd, 1e-3)
    ttc = np.where(closing > 0.05, gap / np.maximum(closing, 1e-3), TTC_CAP)
    ttc = np.where(gap <= 0, 0.0, np.minimum(ttc, TTC_CAP))
    return gap, ttc, np.hypot(rvx, rvy), closing


def _th(v, at):
    return v[at] if isinstance(v, dict) else v


def _ttc_cv(a, E, gap, horizon_s: float = 3.0, step: float = 0.1, pre_m: float = 15.0):
    """등속으로 굴렸을 때 두 박스가 처음 겹치는 시각 (없으면 TTC_CAP). gap < pre_m 인 행만 계산."""
    out = np.full(len(a), TTC_CAP)
    out[gap <= 0] = 0.0
    m = np.where((gap > 0) & (gap < pre_m))[0]
    if not len(m):
        return out
    f = a["frame"].to_numpy(int)[m]
    ex, ey, eyaw, evx, evy = (E[f, i] for i in range(5))
    ax, ay = a["x"].to_numpy(float)[m], a["y"].to_numpy(float)[m]
    ayaw = a["yaw"].to_numpy(float)[m]
    avx, avy = a["vx"].to_numpy(float)[m], a["vy"].to_numpy(float)[m]
    al = np.maximum(a["length"].to_numpy(float)[m], 0.3)
    aw = np.maximum(a["width"].to_numpy(float)[m], 0.3)
    ts = np.arange(step, horizon_s + 1e-9, step)
    T = len(ts)
    tt = np.repeat(ts[None, :], len(m), 0).ravel()
    rep = lambda v: np.repeat(v, T)  # noqa: E731
    pa = shapely.polygons(_corners(rep(ax) + rep(avx) * tt, rep(ay) + rep(avy) * tt, rep(ayaw), rep(al), rep(aw)))
    pe = shapely.polygons(_corners(rep(ex) + rep(evx) * tt, rep(ey) + rep(evy) * tt, rep(eyaw),
                                   np.full(len(tt), EGO_L), np.full(len(tt), EGO_W)))
    hit = shapely.intersects(pa, pe).reshape(len(m), T)
    first = np.where(hit.any(1), ts[np.argmax(hit, 1)], TTC_CAP)
    out[m] = first
    return out


def _maneuvers(a, p):
    """객체 행마다 그 프레임의 급가감속·큰 방향 전환·정지 후 출발 (사후, 가운데 평활)."""
    hz = 10
    out = np.zeros(len(a), bool)
    kind = np.full(len(a), "", object)
    for tid, idx in a.groupby("track_id", sort=False).indices.items():
        g = a.iloc[idx]
        at = g["agent_type"].iloc[0]
        f = g["frame"].to_numpy(int)
        sp = pd.Series(g["speed"].to_numpy(float)).rolling(5, center=True, min_periods=1).mean().to_numpy()
        dtf = np.gradient(f.astype(float)) * DT if len(f) > 1 else np.ones(len(f))
        acc = np.gradient(sp) / np.maximum(dtf, DT) if len(f) > 1 else np.zeros(len(f))
        acc = pd.Series(acc).rolling(5, center=True, min_periods=1).mean().to_numpy()
        hard = np.abs(acc) >= _th(p["acc_mps2"], at)
        x, y = g["x"].to_numpy(float), g["y"].to_numpy(float)
        k = int(round(p["dpsi_window_s"] * hz))
        mv = sp >= _th(p["moving_mps"], at)
        head = np.full(len(f), np.nan)
        for i in range(len(f)):
            j0, j1 = max(0, i - 3), min(len(f) - 1, i + 3)
            if mv[i] and j1 > j0:
                head[i] = math.atan2(y[j1] - y[j0], x[j1] - x[j0])
        turn = np.zeros(len(f), bool)
        pos = {fr: i for i, fr in enumerate(f)}
        for i, fr in enumerate(f):
            j = pos.get(fr - k)
            if j is not None and np.isfinite(head[i]) and np.isfinite(head[j]):
                turn[i] = abs(_wrap(head[i] - head[j])) >= _th(p["dpsi_rad"], at)
        lb = int(round(p["lookback_s"] * hz))
        start = np.zeros(len(f), bool)
        for i, fr in enumerate(f):
            if sp[i] >= _th(p["start_to_mps"], at):
                w = (f >= fr - lb) & (f <= fr)
                start[i] = bool((sp[w] < p["start_from_mps"]).any())
        m = hard | turn | start
        out[idx] = m
        kind[idx] = np.where(hard, "acc", np.where(turn, "turn", np.where(start, "start", "")))
    return out, kind


def _events(a, gap, ttc, man, kind, p):
    near = (ttc < p["ttc_s"]) | (gap < p["gap_m"])
    lb = int(round(p["lookback_s"] * 10))
    ev = []
    for tid, idx in a.groupby("track_id", sort=False).indices.items():
        nz = idx[near[idx]]
        if not len(nz):
            continue
        f = a["frame"].to_numpy(int)[idx]
        mf = f[man[idx]]
        if not len(mf):
            continue
        for r in nz:
            fr = int(a["frame"].iat[r])
            w = (mf >= fr - lb) & (mf <= fr)
            if w.any():
                last = mf[w].max()
                kk = kind[idx][f == last][0]
                ev.append({"track_id": tid, "agent_type": a["agent_type"].iat[r], "frame": fr, "maneuver": kk,
                           "gap": float(gap[r]), "ttc": float(ttc[r])})
                break
    return ev


def _now_features(a, E, keys: pd.DataFrame, tl: pd.DataFrame | None, hz: float = 10.0):
    """keys[track_id, frame_idx] → 인과적 S9·S8 특징 (프레임 ≤ t0 만)."""
    by_f = {fr: g for fr, g in a.groupby("frame", sort=False)}
    tl_change = []
    if tl is not None and len(tl):
        t = tl.sort_values(["lane_id", "frame"])
        ch = t["status"].ne(t.groupby("lane_id")["status"].shift()) & t.groupby("lane_id").cumcount().gt(0)
        tl_change = np.sort(t.loc[ch, "frame"].to_numpy(int))
    rows = []
    for r in keys.itertuples(index=False):
        tid, f0 = r.track_id, int(r.frame_idx)
        g = by_f.get(f0)
        rec = {"track_id": tid, "frame_idx": f0}
        if g is None or tid not in set(g["track_id"]):
            rows.append(rec); continue
        me = g[g["track_id"] == tid].iloc[0]
        h = float(me["yaw"])
        c, s = math.cos(h), math.sin(h)
        # S9: ego 상대
        ex, ey, eyaw, evx, evy = E[f0]
        dx, dy = ex - me["x"], ey - me["y"]
        lx, ly = dx * c + dy * s, -dx * s + dy * c
        v_me = np.array([me["vx"], me["vy"]]); v_e = np.array([evx, evy])
        rel = v_e - v_me
        dist = math.hypot(dx, dy)
        closing = -(dx * rel[0] + dy * rel[1]) / max(dist, 1e-3)
        rec.update({"cue_ego_dx": lx, "cue_ego_dy": ly, "cue_ego_dist": min(dist, 60.0),
                    "cue_ego_closing": closing, "cue_ego_v": float(np.hypot(evx, evy)),
                    "cue_ego_ttc": min(max(dist - 3.0, 0) / closing, TTC_CAP) if closing > 0.05 else TTC_CAP,
                    "cue_ego_front": float(0 < lx < 40 and abs(ly) < 2.5)})
        # S8: 다른 객체와의 상호작용
        o = g[g["track_id"] != tid]
        ox, oy = o["x"].to_numpy(float) - me["x"], o["y"].to_numpy(float) - me["y"]
        olx, oly = ox * c + oy * s, -ox * s + oy * c
        od = np.hypot(ox, oy)
        veh = (o["agent_type"] == "vehicle").to_numpy()
        ped = (o["agent_type"] == "pedestrian").to_numpy()
        rec["cue_int_ped10"] = float((ped & (od < 10)).sum())
        rec["cue_int_veh15"] = float((veh & (od < 15)).sum())
        lane = veh & (olx > 0) & (olx < 50) & (np.abs(oly) < 1.8)
        if lane.any():
            j = np.argmin(np.where(lane, olx, np.inf))
            lead = o.iloc[j]
            vl = lead["vx"] * c + lead["vy"] * s
            vm = me["vx"] * c + me["vy"] * s
            prev = by_f.get(f0 - 5)
            acc = 0.0
            if prev is not None:
                pl = prev[prev["track_id"] == lead["track_id"]]
                if len(pl):
                    acc = (vl - (pl["vx"].iloc[0] * c + pl["vy"].iloc[0] * s)) / 0.5
            rec.update({"cue_int_lead_has": 1.0, "cue_int_lead_gap": float(olx[j] - (me["length"] + lead["length"]) / 2),
                        "cue_int_lead_dv": float(vm - vl), "cue_int_lead_acc": float(acc),
                        "cue_int_lead_stopped": float(abs(vl) < 0.3)})
        else:
            rec.update({"cue_int_lead_has": 0.0, "cue_int_lead_gap": 60.0, "cue_int_lead_dv": 0.0,
                        "cue_int_lead_acc": 0.0, "cue_int_lead_stopped": 0.0})
        if veh.any():
            j = np.argmin(np.where(veh, od, np.inf))
            vv = o.iloc[j]
            rv = np.array([vv["vx"], vv["vy"]]) - v_me
            cl = -(ox[j] * rv[0] + oy[j] * rv[1]) / max(od[j], 1e-3)
            rec.update({"cue_int_nveh_d": float(min(od[j], 60.0)), "cue_int_nveh_close": float(cl)})
        else:
            rec.update({"cue_int_nveh_d": 60.0, "cue_int_nveh_close": 0.0})
        past = tl_change[tl_change <= f0] if len(tl_change) else []
        rec["cue_int_tl_change_s"] = float(min((f0 - past[-1]) / hz, 10.0)) if len(past) else 10.0
        rows.append(rec)
    return pd.DataFrame(rows)


def road_user_texts(clip_dir, components: list, fields: list) -> list[str]:
    """reasoning Driving → Critical components 중 다른 도로 사용자 항목의 지정 필드 텍스트 (프레임별)."""
    import json
    from pathlib import Path
    pats = [re.compile(c) for c in components]
    out = []
    for f in sorted((Path(clip_dir) / "reasoning").glob("*.json")):
        try:
            d = json.loads(f.read_text(encoding="utf-8")).get("Driving")
        except Exception:  # noqa: BLE001
            continue
        if not isinstance(d, dict):
            continue
        parts = []
        for k, v in (d.get("Critical components") or {}).items():
            if isinstance(v, dict) and any(p.search(k) for p in pats):
                parts += [str(v[x]) for x in fields if x in v]
        out.append(" ".join(parts))
    return out


NEG = re.compile(r"\b(not|no|without|avoid\w*|never|making|prevent\w*|unnecessary)\b[^.]{0,30}$", re.IGNORECASE)


def weak_match(pat, t: str):
    """부정 문맥(앞 40자 안의 not/without/avoid/making ...)이 아닌 첫 일치. 없으면 None."""
    for m in pat.finditer(t):
        if not NEG.search(t[max(0, m.start() - 40): m.start()]):
            return m
    return None


def weak_hits(texts: list, compiled: dict) -> dict:
    texts = [t for t in texts if t and t.strip()]
    out = {"n_text_frames": len(texts)}
    for gname, pat in compiled.items():
        out[f"kw_{gname}"] = int(any(weak_match(pat, t) for t in texts))
    return out


def compile_weak(kw: dict, extra: list) -> dict:
    groups = dict(kw)
    groups["extra"] = extra
    return {g: re.compile("|".join(f"(?:{p})" for p in pats), re.IGNORECASE) for g, pats in groups.items()}


def clip_pass(clip, keys: pd.DataFrame, p: dict, near_m: float, window_s: float, compiled: dict, weak_texts=None,
              pc: dict | None = None):
    """keys: 이 클립의 샘플 [track_id, frame_idx]. p = 계획 정의(A), pc = 후보 C. 반환 (sample_feats, events, clip_row)."""
    E = _ego(clip)
    a = _agent_frames(clip)
    gap, ttc, vrel, closing = _pairs(a, E)
    man, kind = _maneuvers(a, p)
    evA = _events(a, gap, ttc, man, kind, p)
    for e in evA: e["def"] = "A"
    if pc is not None:
        ttc_cv = _ttc_cv(a, E, gap)
        manc, kindc = _maneuvers(a, pc)
        evB = _events(a, gap, ttc_cv, manc, kindc, pc)
        for e in evB: e["def"] = "C"
    else:
        ttc_cv, evB = ttc, []
    a = a.assign(gap=gap, ttc=ttc_cv)
    mg = a.groupby("track_id")["gap"].min()
    n_near = int((mg < near_m).sum())
    # 샘플별 사후 창 근접
    w = int(round(window_s * 10))
    tr = {tid: g.set_index("frame")[["gap", "ttc"]] for tid, g in a.groupby("track_id")}
    off = []
    for r in keys.itertuples(index=False):
        g = tr.get(r.track_id)
        rec = {"track_id": r.track_id, "frame_idx": int(r.frame_idx)}
        if g is not None:
            win = g.loc[(g.index > r.frame_idx) & (g.index <= r.frame_idx + w)]
            now = g.loc[g.index == r.frame_idx]
            rec.update({"gap_w": float(win["gap"].min()) if len(win) else GAP_CAP,
                        "ttc_w": float(win["ttc"].min()) if len(win) else TTC_CAP,
                        "gap_now": float(now["gap"].iloc[0]) if len(now) else GAP_CAP,
                        "ttc_now": float(now["ttc"].iloc[0]) if len(now) else TTC_CAP})
        off.append(rec)
    feats = pd.DataFrame(off)
    nf = _now_features(a, E, keys, getattr(clip, "tl", None))
    feats = feats.merge(nf, on=["track_id", "frame_idx"], how="left")
    # 샘플의 사후 창 안에 그 객체의 E1 사건이 있었나 (객체 단위 정답)
    for d, evs in (("A", evA), ("C", evB)):
        fe = {e["track_id"]: e["frame"] for e in evs}
        feats[f"e1{d}_obj"] = [int(t in fe and f0 < fe[t] <= f0 + w)
                               for t, f0 in zip(feats["track_id"], feats["frame_idx"])]
    row = {"n_near": n_near, "n_frames": clip.n_frames, "e1A": len(evA), "e1C": len(evB),
           **weak_hits(weak_texts or [], compiled)}
    return feats, evA + evB, row
