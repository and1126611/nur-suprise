"""기대 위반 실험 A 채점표: 트랙 기반 프로그램 쿼리 12종 (configs/expviol.yaml queries, 2026-12-16 사전 고정).

입력: 한 트랙의 프레임 연속 배열(10 Hz). 출력: 쿼리별 시작(onset) 프레임 목록.
사건 = 샘플 사후 창 (t0, t0+3 s] 안의 시작. 상태가 t0 이전에 이미 시작됐으면 시작이 창에 없으므로 세지 않는다.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

HZ = 10
VEH_Q = ["sudden_stop", "hard_accel", "cut_in", "pull_out", "u_turn", "reverse", "hesitation", "lane_drift"]
PED_Q = ["sudden_start", "run", "reversal", "path_entry"]


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _runs(mask: np.ndarray, min_len: int) -> list[int]:
    """mask 가 min_len 이상 연속 참인 구간의 시작 인덱스."""
    out, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            if j - i >= min_len:
                out.append(i)
            i = j
        else:
            i += 1
    return out


def kin(f, x, y, yaw, vx, vy, v_min=1.0):
    """평활 속도·가속도·이동 방향·자기 진행 방향 기준 종/횡속도. 이동 방향은 평활 속도 ≥ v_min 일 때만 (정지 지터 제외)."""
    sp = pd.Series(np.hypot(vx, vy)).rolling(5, center=True, min_periods=1).mean().to_numpy()
    acc = np.gradient(sp) * HZ if len(sp) > 1 else np.zeros(len(sp))
    acc = pd.Series(acc).rolling(5, center=True, min_periods=1).mean().to_numpy()
    head = np.full(len(f), np.nan)
    for i in range(len(f)):   # ±0.5 s 순변위로 방향 판단: 순변위 속도 ≥ v_min 일 때만 (지터는 순변위가 작음)
        j0, j1 = max(0, i - 5), min(len(f) - 1, i + 5)
        if j1 > j0:
            d = math.hypot(x[j1] - x[j0], y[j1] - y[j0])
            if d / max((f[j1] - f[j0]) / HZ, 1e-6) >= v_min:
                head[i] = math.atan2(y[j1] - y[j0], x[j1] - x[j0])
    vlong = vx * np.cos(yaw) + vy * np.sin(yaw)
    vlat = -vx * np.sin(yaw) + vy * np.cos(yaw)
    vlat = pd.Series(vlat).rolling(5, center=True, min_periods=1).mean().to_numpy()
    return sp, acc, head, vlong, vlat


def _head_change(head, i, back):
    """i 와 i−back..i−1 사이 최대 진행 방향 변화."""
    if not np.isfinite(head[i]):
        return 0.0
    h = head[max(0, i - back):i]
    h = h[np.isfinite(h)]
    return float(np.abs(_wrap(head[i] - h)).max()) if len(h) else 0.0


def vehicle_onsets(f, x, y, yaw, vx, vy, lx=None, ly=None) -> dict[str, list[int]]:
    sp, acc, head, vlong, vlat = kin(f, x, y, yaw, vx, vy, v_min=1.0)
    o = {q: [] for q in VEH_Q}
    for i in _runs(acc <= -3.0, 5):
        if sp[max(0, i - 1)] >= 3.0:
            o["sudden_stop"].append(int(f[i]))
    o["hard_accel"] = [int(f[i]) for i in _runs(acc >= 3.0, 5)]
    if lx is not None:
        for i in range(len(f)):
            if 0 < lx[i] < 30 and abs(ly[i]) < 1.0:
                prev = np.abs(ly[max(0, i - 20):i])
                if len(prev) and (prev > 2.0).any() and abs(ly[i - 1]) >= 1.0:
                    o["cut_in"].append(int(f[i]))
    still = sp <= 0.3
    for s in _runs(still, 20):
        e = s
        while e < len(f) and still[e]:
            e += 1
        if e < len(f):
            w = slice(e, min(len(f), e + 30))
            if (sp[w] >= 2.0).any():
                c, s_ = math.cos(yaw[e]), math.sin(yaw[e])
                lat = -(x[w] - x[e]) * s_ + (y[w] - y[e]) * c
                if np.abs(lat).max() >= 1.0:
                    o["pull_out"].append(int(f[e]))
    for i in range(len(f)):
        if _head_change(head, i, 60) >= math.radians(150) and (not o["u_turn"] or f[i] - o["u_turn"][-1] > 60):
            o["u_turn"].append(int(f[i]))
    o["reverse"] = [int(f[i]) for i in _runs(vlong <= -0.5, 10)]
    low, high = sp < 0.5, sp > 1.5
    state, cross, last = None, [], -10 ** 9
    for i in range(len(f)):
        st = "L" if low[i] else ("H" if high[i] else state)
        if state is not None and st != state:
            cross.append(i)
        state = st
        c = [k for k in cross if f[i] - f[k] <= 50]
        if len(c) >= 4 and f[i] - last > 50:
            o["hesitation"].append(int(f[i])); last = f[i]
    for i in _runs(np.abs(vlat) >= 0.6, 10):
        j = min(len(f) - 1, i + 10)
        if not (np.isfinite(head[i]) and np.isfinite(head[j])) or abs(_wrap(head[j] - head[i])) < 0.3:
            o["lane_drift"].append(int(f[i]))
    return o


def pedestrian_onsets(f, x, y, yaw, vx, vy, inside=None) -> dict[str, list[int]]:
    sp, acc, head, _, _ = kin(f, x, y, yaw, vx, vy, v_min=0.5)
    o = {q: [] for q in PED_Q}
    last = -10 ** 9
    for i in range(len(f)):
        if sp[i] >= 1.5:
            j = np.flatnonzero((f >= f[i] - 10) & (f < f[i]) & (sp <= 0.2))
            if len(j) and f[i] - last > 30:
                o["sudden_start"].append(int(f[i])); last = f[i]
    o["run"] = [int(f[i]) for i in _runs(sp >= 3.0, 10)]
    last = -10 ** 9
    for i in range(len(f)):
        if sp[i] >= 0.5 and _head_change(head, i, 20) >= math.radians(120) and f[i] - last > 30:
            o["reversal"].append(int(f[i])); last = f[i]
    if inside is not None:
        for i in range(1, len(f)):
            if inside[i] and not inside[i - 1] and f[i] - f[i - 1] == 1:
                o["path_entry"].append(int(f[i]))
    return o


def window_hits(onsets: dict[str, list[int]], t0s: np.ndarray, w: int = 30) -> dict[str, np.ndarray]:
    return {q: np.array([int(any(t < s <= t + w for s in v)) for t in t0s]) for q, v in onsets.items()}
