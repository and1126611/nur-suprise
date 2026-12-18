"""위험도 정의 v2 (2026-12-15 정리, decisions.csv '위험 기준 정리 사전 고정').

기본 측정값 (한 함수로 통일)
  gap   객체 박스와 ego 박스 사이 최소 거리 (겹치면 0). 중심 거리 ≥ GAP_EXACT_M 은 중심 거리 − 두 박스 반대각선 (연속값, 상한 없음)
  ttc   두 박스를 지금 속도로 등속 이동시켜 처음 겹치는 시각 (0.1초 간격, TTC_HORIZON_S 까지, 간격 < TTC_RANGE_M 만).
        안 겹치면 inf
근접 3단계 (포함 관계: 사건 ⊂ 위협 ⊂ 주의)
  주의 caution: gap < 5 m 또는 ttc < 3 s
  위협 threat:  gap < 1 m 또는 ttc < 3 s
  사건 event:   gap < 0.5 m 또는 ttc < 1.5 s
시점
  지금(t0) 값과 결과 창 (t0, t0+3초] 의 최고 단계. 신규 근접 = 지금 주의가 아니고 창 안에서 주의 이상.
심각도 (위험 점수에 섞지 않는 별도 열)
  is_ped, closing (접근 속도 m/s), v_rel (상대 속도 크기), bearing (ego 기준 앞/옆/뒤), approach (같은 방향/교차/마주 오는)
연속 점수
  rel_w2 = exp(−gap/10) · min(1, 3/ttc)   (ttc = inf 이면 ttc = 10초로 두어 두 번째 항 0.3, 기존 rel_w 와 같은 바닥값)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import shapely

from nursurp.v2.clipfeat import DT, EGO_L, EGO_W, _agent_frames, _corners, _ego, _wrap

GAP_EXACT_M = 60.0
TTC_RANGE_M = 40.0
TTC_HORIZON_S = 5.0
WINDOW_S = 3.0
TIERS = {"caution": (5.0, 3.0), "threat": (1.0, 3.0), "event": (0.5, 1.5)}   # (gap_m, ttc_s)
TIER_NAMES = ["none", "caution", "threat", "event"]
SIGMA_M, TAU_S = 10.0, 3.0


def pair_geometry(a: pd.DataFrame, E: np.ndarray):
    """행마다 ego 와의 간격·접근 속도·상대 속도·ego 기준 위치."""
    f = a["frame"].to_numpy(int)
    ex, ey, eyaw, evx, evy = (E[f, i] for i in range(5))
    px, py = a["x"].to_numpy(float) - ex, a["y"].to_numpy(float) - ey
    cd = np.hypot(px, py)
    al = np.maximum(a["length"].to_numpy(float), 0.3)
    aw = np.maximum(a["width"].to_numpy(float), 0.3)
    gap = np.maximum(cd - 0.5 * np.hypot(al, aw) - 0.5 * np.hypot(EGO_L, EGO_W), 0.0)
    m = cd < GAP_EXACT_M
    if m.any():
        ca = _corners(a["x"].to_numpy(float)[m], a["y"].to_numpy(float)[m], a["yaw"].to_numpy(float)[m], al[m], aw[m])
        ce = _corners(ex[m], ey[m], eyaw[m], np.full(m.sum(), EGO_L), np.full(m.sum(), EGO_W))
        gap[m] = shapely.distance(shapely.polygons(ca), shapely.polygons(ce))
    rvx, rvy = a["vx"].to_numpy(float) - evx, a["vy"].to_numpy(float) - evy
    closing = -(px * rvx + py * rvy) / np.maximum(cd, 1e-3)
    lx = px * np.cos(eyaw) + py * np.sin(eyaw)
    return gap, closing, np.hypot(rvx, rvy), lx


def ttc_box(a: pd.DataFrame, E: np.ndarray, gap: np.ndarray, rows: np.ndarray,
            horizon_s: float = TTC_HORIZON_S, range_m: float = TTC_RANGE_M, step: float = DT) -> np.ndarray:
    """rows 에 해당하는 행만 등속 박스 겹침 TTC 계산. 나머지는 nan, 안 겹치면 inf."""
    out = np.full(len(a), np.nan)
    out[rows] = np.inf
    r = rows[gap[rows] <= 0]
    out[r] = 0.0
    m = rows[(gap[rows] > 0) & (gap[rows] < range_m)]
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
    hit_t = np.full(len(m), np.inf)
    todo = np.arange(len(m))
    for t in ts:                      # 시간 순으로 진행, 이미 겹친 행은 제외 (계산량 절약)
        if not len(todo):
            break
        i = todo
        pa = shapely.polygons(_corners(ax[i] + avx[i] * t, ay[i] + avy[i] * t, ayaw[i], al[i], aw[i]))
        pe = shapely.polygons(_corners(ex[i] + evx[i] * t, ey[i] + evy[i] * t, eyaw[i], np.full(len(i), EGO_L), np.full(len(i), EGO_W)))
        h = shapely.intersects(pa, pe)
        hit_t[i[h]] = t
        todo = i[~h]
        # 남은 행 중 이번 시각 이후에도 닿을 수 없는 것(상대 속도로 남은 시간 안에 간격을 못 좁힘)은 뺀다
        vr = np.hypot(avx[todo] - evx[todo], avy[todo] - evy[todo])
        todo = todo[gap[m][todo] <= vr * horizon_s + 1e-6]
    out[m] = hit_t
    return out


def tier(gap: np.ndarray, ttc: np.ndarray) -> np.ndarray:
    """0 none, 1 caution, 2 threat, 3 event."""
    t = np.zeros(len(gap), int)
    for k, (g, s) in enumerate(TIERS.values(), 1):
        t = np.where((gap < g) | (ttc < s), k, t)
    return t


def rel_w2(gap: np.ndarray, ttc: np.ndarray) -> np.ndarray:
    tt = np.where(np.isfinite(ttc), np.maximum(ttc, 1e-3), 10.0)
    return np.exp(-gap / SIGMA_M) * np.minimum(1.0, TAU_S / tt)


def clip_risk(clip, keys: pd.DataFrame) -> pd.DataFrame:
    """keys: [track_id, frame_idx]. 샘플마다 위험 v2 열."""
    E = _ego(clip)
    a = _agent_frames(clip)
    a = a[a["track_id"].isin(set(keys["track_id"]))].reset_index(drop=True)
    if a.empty:
        return pd.DataFrame(columns=["track_id", "frame_idx"])
    gap, closing, vrel, lx = pair_geometry(a, E)
    ttc = ttc_box(a, E, gap, np.arange(len(a)), horizon_s=TTC_HORIZON_S)
    a = a.assign(gap=gap, ttc=ttc, tier=tier(gap, ttc), closing=closing, vrel=vrel, lx=lx)
    f = a["frame"].to_numpy(int)
    a["approach"] = np.abs(_wrap(a["yaw"].to_numpy(float) - E[f, 2]))
    w = int(round(WINDOW_S / DT))
    out = []
    by = {tid: g.set_index("frame") for tid, g in a.groupby("track_id")}
    for r in keys.itertuples(index=False):
        g = by.get(r.track_id)
        if g is None or r.frame_idx not in g.index:
            continue
        now = g.loc[r.frame_idx]
        win = g.loc[(g.index > r.frame_idx) & (g.index <= r.frame_idx + w)]
        out.append({"track_id": r.track_id, "frame_idx": int(r.frame_idx),
                    "gap2_now": float(now.gap), "ttc2_now": float(now.ttc), "tier_now": int(now.tier),
                    "gap2_w": float(win.gap.min()) if len(win) else np.nan,
                    "ttc2_w": float(win.ttc.min()) if len(win) else np.nan,
                    "tier_w": int(win.tier.max()) if len(win) else 0,
                    "closing": float(now.closing), "v_rel": float(now.vrel), "lx": float(now.lx),
                    "approach_rad": float(now.approach), "n_win": len(win)})
    o = pd.DataFrame(out)
    if o.empty:
        return o
    o["bearing"] = np.select([o.lx > EGO_L / 2, o.lx < -EGO_L / 2], ["front", "rear"], "side")
    o["approach"] = np.select([o.approach_rad < np.pi / 4, o.approach_rad > 3 * np.pi / 4], ["same", "opposite"], "crossing")
    o["rel_w2"] = rel_w2(o.gap2_now.to_numpy(), o.ttc2_now.to_numpy())
    for k, nm in enumerate(TIER_NAMES[1:], 1):
        o[f"{nm}_now"] = o.tier_now >= k
        o[f"{nm}_w"] = o.tier_w >= k
        o[f"new_{nm}"] = (o.tier_now < 1) & (o.tier_w >= k)     # 지금 주의도 아닌데 창 안에서 이 단계 이상
    return o


def assign_regions(r: pd.DataFrame, path: str = "configs/risk_map.yaml") -> pd.Series:
    """risk_feats 행마다 위험 맵 영역 id (configs/risk_map.yaml, 위에서부터 처음 맞는 규칙)."""
    import yaml
    from nursurp.utils.cfg import resolve
    regs = yaml.safe_load(open(resolve(path), encoding="utf-8"))["regions"]
    env = r.rename(columns={"gap2_now": "gap"})[["gap", "closing", "v_rel", "caution_now", "threat_now", "event_now"]].copy()
    env["gap"] = env["gap"].astype(float)
    out = pd.Series(None, index=r.index, dtype=object)
    for g in regs:
        m = env.eval(g["rule"]).to_numpy() & out.isna().to_numpy()
        out[m] = g["id"]
    return out
