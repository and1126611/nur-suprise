"""상호작용 지표: 계획 궤적(ego)과 로그에 기록된 객체의 실제 미래 위치 사이.

채점 쪽에서만 미래 프레임을 읽는다(플래너 입력과 무관). 지표
  min_gap  : 대상 객체와 ego 박스 사이 최소 거리 [m]
  min_ttc  : 각 시점 속도를 유지할 때 충돌까지 남은 시간의 최솟값 [s] (상한 TTC_CAP)
  tet      : 대상 객체에 대해 TTC < TTC_THR 인 시간 합 [s]
  rear_gap : ego 뒤쪽(차량 좌표 x < 0, |y| < 2 m) 객체와의 최소 간격 [m] (조심의 비용)
  progress : 계획 궤적의 시작–끝 거리 [m]
"""
from __future__ import annotations

import math

import numpy as np
from shapely.geometry import Polygon

DT = 0.1
TTC_CAP = 10.0
TTC_THR = 2.0
EGO_L, EGO_W, EGO_REAR = 4.640, 2.176, 0.79     # devkit EGO_DIMENSIONS, VEHICLE_REAR_LENGTH


def box(cx, cy, l, w, yaw) -> Polygon:
    c, s = math.cos(yaw), math.sin(yaw)
    pts = [(cx + c * dx - s * dy, cy + s * dx + c * dy)
           for dx, dy in ((l / 2, w / 2), (l / 2, -w / 2), (-l / 2, -w / 2), (-l / 2, w / 2))]
    return Polygon(pts)


def ego_boxes(traj: np.ndarray):
    """base_link 궤적 (N, 3) → 박스 중심 (N, 2), 박스, 속도 (N, 2). devkit 과 같은 중심 보정."""
    off = EGO_L / 2 - EGO_REAR
    cxy = traj[:, :2] + off * np.c_[np.cos(traj[:, 2]), np.sin(traj[:, 2])]
    polys = [box(x, y, EGO_L, EGO_W, h) for (x, y), h in zip(cxy, traj[:, 2])]
    v = np.gradient(cxy, DT, axis=0) if len(cxy) > 1 else np.zeros_like(cxy)
    return cxy, polys, v


def ttc(gap: float, p_rel: np.ndarray, v_rel: np.ndarray) -> float:
    """gap: 박스 간 거리, p_rel = 객체 − ego 중심, v_rel = 객체 − ego 속도. 가까워지지 않으면 TTC_CAP."""
    if gap <= 0:
        return 0.0
    d = float(np.linalg.norm(p_rel))
    closing = -float(p_rel @ v_rel) / max(d, 1e-6)
    return min(gap / closing, TTC_CAP) if closing > 1e-3 else TTC_CAP


def agent_tracks(future_anns: list, current_ann) -> dict:
    """[현재, 미래 프레임...] annotation → track_token: [(t, cx, cy, l, w, yaw, vx, vy) 또는 None]"""
    frames = [current_ann] + list(future_anns)
    out = {}
    for t, ann in enumerate(frames):
        for o in ann.objects:
            tok = o.track_token or ""
            if not tok:
                continue
            p, dm = o.pose, o.dimensions
            vel = o.velocity if isinstance(o.velocity, dict) else {}
            out.setdefault(tok, [None] * len(frames))[t] = (
                float(p.get("x", 0)), float(p.get("y", 0)), float(dm.get("l", 0)), float(dm.get("w", 0)),
                float(p.get("yaw", 0)), float(vel.get("vx", 0)), float(vel.get("vy", 0)))
    return out


def near_path(track: list, gt_traj: np.ndarray, radius: float) -> bool:
    """객체가 같은 시각의 GT ego 위치에서 radius 안에 한 번이라도 들어오면 True (변형과 무관한 기준)."""
    for t, st in enumerate(track[:len(gt_traj)]):
        if st is not None and math.hypot(st[0] - gt_traj[t, 0], st[1] - gt_traj[t, 1]) <= radius:
            return True
    return False


def interaction_metrics(traj: np.ndarray, tracks: dict, targets: set) -> dict:
    cxy, polys, v_e = ego_boxes(traj)
    n = len(traj)
    def _close(tr):   # 같은 시각 중심 거리가 한 번이라도 40 m 이내인 객체만 (그 밖은 간격·TTC 에 영향 없음)
        return any(st is not None and math.hypot(st[0] - cxy[t, 0], st[1] - cxy[t, 1]) < 40.0
                   for t, st in enumerate(tr[:n]))
    tracks = {k: tr for k, tr in tracks.items() if _close(tr)}
    min_gap, min_t, tet, rear = np.inf, TTC_CAP, 0.0, np.inf
    for t in range(n):
        step_min_ttc = TTC_CAP
        h = traj[t, 2]
        for tok, tr in tracks.items():
            st = tr[t] if t < len(tr) else None
            if st is None or st[2] <= 0 or st[3] <= 0:
                continue
            ap = box(st[0], st[1], st[2], st[3], st[4])
            g = float(polys[t].distance(ap))
            p_rel = np.array([st[0], st[1]]) - cxy[t]
            if tok in targets:
                min_gap = min(min_gap, g)
                tt = ttc(g, p_rel, np.array([st[5], st[6]]) - v_e[t])
                step_min_ttc = min(step_min_ttc, tt)
            # ego 좌표계에서 뒤쪽 객체
            lx = p_rel[0] * math.cos(h) + p_rel[1] * math.sin(h)
            ly = -p_rel[0] * math.sin(h) + p_rel[1] * math.cos(h)
            if lx < 0 and abs(ly) < 2.0:
                rear = min(rear, g)
        min_t = min(min_t, step_min_ttc)
        if step_min_ttc < TTC_THR:
            tet += DT
    return {"min_gap": min_gap if np.isfinite(min_gap) else np.nan,
            "min_ttc": min_t if targets else np.nan, "tet": tet if targets else np.nan,
            "rear_gap": rear if np.isfinite(rear) else np.nan,
            "progress": float(np.linalg.norm(traj[-1, :2] - traj[0, :2]))}
