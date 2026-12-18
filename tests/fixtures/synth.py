"""테스트용 합성 궤적. 모두 t0 위치 (0,0), heading 0 에서 시작하는 미래 3초(30프레임)."""
from __future__ import annotations

import numpy as np

from nursurp.utils.cfg import ROOT, load_yaml

TH = load_yaml(ROOT / "configs" / "default.yaml")["labels"]
HZ, N = 10, 30


def line(speed: float = 8.0, horizon_s: float = 3.0, heading: float = 0.0):
    t = np.arange(1, N + 1) / HZ
    xy = np.stack([speed * t * np.cos(heading), speed * t * np.sin(heading)], 1)
    return xy, np.full(N, speed)


def arc(speed: float = 8.0, dpsi_deg: float = 90.0, horizon_s: float = 3.0):
    """일정 회전율로 dpsi_deg 만큼 도는 궤적."""
    w = np.radians(dpsi_deg) / horizon_s
    x = y = th = 0.0
    out = []
    for _ in range(N):
        for _ in range(10):
            x += speed * np.cos(th) * 0.01
            y += speed * np.sin(th) * 0.01
            th += w * 0.01
        out.append((x, y))
    return np.array(out), np.full(N, speed)


def stop(v0: float = 8.0, t_stop: float = 2.0):
    t = np.arange(1, N + 1) / HZ
    a = v0 / t_stop
    v = np.clip(v0 - a * t, 0, None)
    s = np.where(t < t_stop, v0 * t - 0.5 * a * t ** 2, v0 * t_stop / 2)
    return np.stack([s, np.zeros(N)], 1), v


def lane_change(speed: float = 10.0, dy: float = 3.5, y0: float = 0.0):
    t = np.arange(1, N + 1) / HZ
    u = np.clip(t / 2.5, 0, 1)
    y = y0 + dy * (3 * u ** 2 - 2 * u ** 3)
    return np.stack([speed * t, y], 1), np.full(N, speed)


def ped_cross(start_offroad_m: float = 1.0, penetrate_m: float = 2.0, x: float = 0.0, road_edge_y: float = -1.75):
    """synth 지도 L0 오른쪽 보도에서 +y 로 걸어 도로에 penetrate_m 만큼 진입. 반환 (xy, v, pose0)."""
    y_start = road_edge_y - start_offroad_m
    y_end = road_edge_y + penetrate_m
    t = np.arange(1, N + 1) / N
    xy = np.stack([np.full(N, x), y_start + (y_end - y_start) * t], 1)
    v = np.full(N, (y_end - y_start) / 3.0)
    return xy, v, (x, y_start, np.pi / 2)
