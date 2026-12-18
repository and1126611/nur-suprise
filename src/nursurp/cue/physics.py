"""CTRA(일정 가속·일정 회전율) 물리 외삽. agent 프레임(t0 위치 원점, t0 heading = +x)."""
from __future__ import annotations

import numpy as np


def ctra_rollout(v0: float, a: float, yaw_rate: float, horizon_s: float = 3.0, dt: float = 0.1,
                 substeps: int = 5):
    """반환: xy (N,2), speed (N,), yaw (N,) — N = horizon_s/dt, t0 이후 시점들.

    속력은 0 아래로 내려가지 않는다(정지 후 정지 유지). 정지 상태에서는 회전하지 않는다.
    """
    n = int(round(horizon_s / dt))
    h = dt / substeps
    x = y = th = 0.0
    v = max(float(v0), 0.0)
    xy, sp, yw = np.zeros((n, 2)), np.zeros(n), np.zeros(n)
    for i in range(n):
        for _ in range(substeps):
            if v > 0:
                x += v * np.cos(th) * h
                y += v * np.sin(th) * h
                th += yaw_rate * h
            v = max(v + a * h, 0.0)
        xy[i] = (x, y)
        sp[i] = v
        yw[i] = th
    return xy, sp, yw
