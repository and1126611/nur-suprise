"""SRW 예측 헤드 목표와 V4 특징 (2026-12-15).

샘플 (track, t0) 마다
  fde_cv    등속 예측(지금 속도 그대로 3초)과 실제 3초 뒤 위치의 거리 (m)
  fde_ctrv  등회전율 예측(지금 속도·지난 1초 회전율 유지)과 실제 3초 뒤 위치의 거리 (m)
  h_*       V4 예측기 입력: 과거 1초까지만 쓰는 운동 특징 (객체 방향 기준)
  fut_dx, fut_dy  실제 3초 변위 (객체 방향 기준, V4 예측기의 정답)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from nursurp.v2.clipfeat import DT, _agent_frames, _wrap

H_S = 3.0
PAST_S = 1.0


def _ctrv(x, y, h, v, w, T, n=30):
    dt = T / n
    for _ in range(n):
        x, y, h = x + v * np.cos(h) * dt, y + v * np.sin(h) * dt, h + w * dt
    return x, y


def clip_targets(clip, keys: pd.DataFrame) -> pd.DataFrame:
    a = _agent_frames(clip)
    a = a[a["track_id"].isin(set(keys["track_id"]))]
    by = {tid: g.set_index("frame") for tid, g in a.groupby("track_id")}
    H, P = int(round(H_S / DT)), int(round(PAST_S / DT))
    out = []
    for r in keys.itertuples(index=False):
        g = by.get(r.track_id)
        f0 = int(r.frame_idx)
        if g is None or f0 not in g.index:
            continue
        now = g.loc[f0]
        fut = g.loc[f0 + H] if (f0 + H) in g.index else None
        past = g.loc[f0 - P] if (f0 - P) in g.index else None
        vx, vy = float(now.vx), float(now.vy)
        v = float(np.hypot(vx, vy))
        moving = v > 0.5
        hd = float(np.arctan2(vy, vx)) if moving else float(now.yaw)
        if past is not None:
            vp = float(np.hypot(past.vx, past.vy))
            hp = float(np.arctan2(past.vy, past.vx)) if vp > 0.5 else float(past.yaw)
            w = float(_wrap(np.array([hd - hp]))[0]) / PAST_S if (moving and vp > 0.5) else 0.0
            acc = (v - vp) / PAST_S
        else:
            vp, w, acc = np.nan, np.nan, np.nan
        rec = {"track_id": r.track_id, "frame_idx": f0, "h_v": v, "h_v_past": vp, "h_acc": acc, "h_yawrate": w,
               "h_moving": moving}
        if fut is not None:
            dx, dy = float(fut.x - now.x), float(fut.y - now.y)
            c, s = np.cos(hd), np.sin(hd)
            rec["fut_dx"], rec["fut_dy"] = c * dx + s * dy, -s * dx + c * dy
            rec["fde_cv"] = float(np.hypot(dx - vx * H_S, dy - vy * H_S))
            px, py = _ctrv(0.0, 0.0, hd, v, 0.0 if np.isnan(w) else w, H_S)
            rec["fde_ctrv"] = float(np.hypot(dx - px, dy - py))
        out.append(rec)
    return pd.DataFrame(out)
