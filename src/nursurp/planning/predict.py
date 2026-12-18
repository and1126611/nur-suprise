"""표시된(high-surprise) 객체의 예측을 넓히는 다중 가설 궤적.

기준 플래너는 모든 객체를 등속(KEEP)으로만 외삽한다. 'widen' 변형은 표시된 객체에 대해 단서 모델의
행동 분포 p_cue(앞으로 3초)에서 확률이 p_min 이상인 다른 행동도 가설 궤적으로 만들어 장애물에 추가한다.
  차량   STOP: 감속 정지 / KEEP(느린 객체): 진행 방향으로 출발·가속 / TURN_L, TURN_R: 최소 속력으로 3초에 90° 회전
  보행자 STOP: 감속 정지 / KEEP(느린 객체): 진행 방향으로 걷기 시작 / TURN: ±60° 틀어 걷기 /
         CROSS_START: ego 경로 쪽으로 걷기 시작
등속 KEEP 은 이미 기준 장애물이므로, KEEP 은 느린 객체의 '출발' 가설로만 넣는다.
느린 객체의 진행 방향은 속도 대신 박스 방향(yaw)을 쓴다. 매개변수는 train 클립(개발 세트)에서만 정한다.
개발 세트 확인(v1→v2): 표시된 객체는 대부분 느리고(차량 중앙값 ~2 m/s), 위험한 경우는 서 있다가 출발하는
경우였다. v1 가설(정지·회전만)은 이를 덮지 못해 출발 가설과 회전 최소 속력을 추가했다.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nursurp.labels.classes import CLASSES
from nursurp.planning.rule_planner import DT, STEPS


@dataclass
class WidenParams:
    p_min: float = 0.10            # 이 확률 이상인 행동만 가설로
    stop_decel_veh: float = 3.0    # m/s²
    stop_decel_ped: float = 1.5
    turn_rate_veh: float = np.pi / 2 / 3.0   # rad/s (3초에 90°)
    turn_angle_ped: float = np.pi / 3        # 60°
    cross_speed: float = 1.4                 # m/s, 횡단 시작 보행자 속력
    cross_delay: float = 0.5                 # s, 출발까지
    go_accel_veh: float = 2.0                # m/s², 느린 차량의 출발 가속
    go_speed_veh: float = 8.0                # m/s, 출발 후 상한
    go_speed_ped: float = 1.4                # m/s, 느린 보행자의 걷기 시작 속력
    slow_veh: float = 3.0                    # m/s 미만이면 '느린' 차량 → 출발 가설
    slow_ped: float = 0.6
    turn_min_speed_veh: float = 3.0          # m/s, 회전 가설의 최소 속력


def _stop(x, y, vx, vy, t, decel):
    v = np.hypot(vx, vy)
    if v < 1e-3:
        return np.c_[np.full_like(t, x), np.full_like(t, y)]
    ux, uy = vx / v, vy / v
    ts = v / decel
    s = np.where(t < ts, v * t - 0.5 * decel * t ** 2, v * ts - 0.5 * decel * ts ** 2)
    return np.c_[x + ux * s, y + uy * s]


def _turn(x, y, v, h0, t, rate):
    if v < 1e-3 or abs(rate) < 1e-9:
        return np.c_[x + v * np.cos(h0) * t, y + v * np.sin(h0) * t]
    h = h0 + rate * t
    return np.c_[x + v / rate * (np.sin(h) - np.sin(h0)), y - v / rate * (np.cos(h) - np.cos(h0))]


def _go(x, y, v0, h, t, accel, vmax):
    """속력 v0 에서 accel 로 vmax 까지 가속하며 방향 h 로 직진."""
    v0 = min(v0, vmax)
    ta = (vmax - v0) / accel if accel > 0 else 0.0
    s = np.where(t < ta, v0 * t + 0.5 * accel * t ** 2, v0 * ta + 0.5 * accel * ta ** 2 + vmax * (t - ta))
    return np.c_[x + np.cos(h) * s, y + np.sin(h) * s]


def hypotheses(agent_type: str, state: tuple, p_cue: np.ndarray, ego_xy: np.ndarray, ego_yaw: float,
               wp: WidenParams) -> list[tuple[str, np.ndarray]]:
    """state = (x, y, vx, vy, yaw). 반환: [(행동 이름, (STEPS, 2) 위치)]. 등속 KEEP 은 제외."""
    x, y, vx, vy = state[:4]
    yaw = state[4] if len(state) > 4 and np.isfinite(state[4]) else np.arctan2(vy, vx)
    t = np.arange(STEPS) * DT
    v = float(np.hypot(vx, vy))
    veh = agent_type == "vehicle"
    slow = v < (wp.slow_veh if veh else wp.slow_ped)
    h = yaw if slow else float(np.arctan2(vy, vx))     # 느리면 속도 방향이 불안정 → 박스 방향
    out = []
    for k, name in enumerate(CLASSES[agent_type]):
        if k >= len(p_cue) or not np.isfinite(p_cue[k]) or p_cue[k] < wp.p_min:
            continue
        if name == "KEEP":
            if slow:   # 출발 가설
                out.append(("GO", _go(x, y, v, h, t, wp.go_accel_veh, wp.go_speed_veh) if veh else
                            np.c_[x + np.cos(h) * wp.go_speed_ped * t, y + np.sin(h) * wp.go_speed_ped * t]))
        elif name == "STOP":
            out.append((name, _stop(x, y, vx, vy, t, wp.stop_decel_veh if veh else wp.stop_decel_ped)))
        elif name in ("TURN_L", "TURN_R"):
            out.append((name, _turn(x, y, max(v, wp.turn_min_speed_veh), h, t,
                                    wp.turn_rate_veh * (1 if name == "TURN_L" else -1))))
        elif name == "TURN":
            vv = max(v, 0.8)
            for sgn in (1, -1):
                hh = h + sgn * wp.turn_angle_ped
                out.append((f"TURN{'+' if sgn > 0 else '-'}", np.c_[x + vv * np.cos(hh) * t, y + vv * np.sin(hh) * t]))
        elif name == "CROSS_START":
            nx, ny = -np.sin(ego_yaw), np.cos(ego_yaw)
            side = np.sign((x - ego_xy[0]) * nx + (y - ego_xy[1]) * ny) or 1.0
            ux, uy = -side * nx, -side * ny
            tt = np.clip(t - wp.cross_delay, 0, None)
            out.append((name, np.c_[x + ux * wp.cross_speed * tt, y + uy * wp.cross_speed * tt]))
    return out
