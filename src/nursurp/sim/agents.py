"""상대 객체: 반응형 로그 재생.

각 객체는 '로그 시간' tau 를 가진다. 막히지 않으면 tau 가 실제 시간과 함께 1 프레임씩 나아가 로그를 그대로
재생한다. ego 가 자기 로그 경로 앞을 막으면 경로를 따라 진행 거리만 IDM 으로 조절하고, tau 는 그 진행 거리에
해당하는 로그 시간으로 옮긴다(경로 모양은 그대로, 시간만 밀림). 한 번 밀린 객체는 남은 로그를 밀린 시간대로
재생하되 가속을 a_max 로 제한한다.

nuPlan IDM 반응형 상대(idm_agents_observation.yaml)와의 대응:
  min_gap_to_lead_agent 1.0 → s0, headway_time 1.5 → T, accel_max 1.0 → a_max, decel_max 2.0 → b(IDM 의
  편한 감속)와 감속 상한 decel_limit. target_velocity(10 m/s 고정) 대신 로그 속도를 목표로 쓴다.
  nuPlan 은 차로 중심선을 경로로 쓰지만 여기서는 객체 자신의 로그 궤적을 쓴다. nuPlan 은 보행자를
  반응시키지 않지만(open_loop_detections_types), 이 설계는 react_types 로 고른다.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from nursurp.planning.interaction import box
from nursurp.sim.world import DT, Track


@dataclass
class AgentParams:
    mode: str = "reactive"            # 'reactive' | 'replay'
    react_types: tuple = ("vehicle", "pedestrian")
    s0: float = 1.0
    T: float = 1.5
    a_max: float = 1.0
    b: float = 2.0
    decel_limit: float = 2.0          # 반응 감속 상한 (nuPlan decel_max)
    lat_margin: float = 0.5           # 경로 앞 객체 박스를 이만큼 넓혀 ego 박스와 겹치면 막힌 것으로 본다
    look_min: float = 15.0            # 경로 앞을 보는 거리 m (최소, 그 외 v·2T + s0 + 10)
    near_r: float = 60.0              # ego 에서 이 거리 밖 객체는 반응 계산 생략


@dataclass
class AgentState:
    tau: float
    v: float
    delayed: bool = False
    react_steps: int = 0


@dataclass
class Agents:
    tracks: dict[str, Track]
    p: AgentParams
    st: dict[str, AgentState] = field(default_factory=dict)

    def reset(self, t0: int):
        self.st = {}
        for tid, tr in self.tracks.items():
            tau = float(t0)
            v = math.hypot(*tr.interp(tau)[3:5]) if tr.f_lo <= t0 <= tr.f_hi else 0.0
            self.st[tid] = AgentState(tau, v)

    def present(self, tid: str, t: float) -> bool:
        tr, s = self.tracks[tid], self.st[tid]
        if self.p.mode == "replay" or not s.delayed:
            return tr.f_lo <= t <= tr.f_hi
        return tr.f_lo <= s.tau <= tr.f_hi

    def state(self, tid: str, t: float):
        """(x, y, yaw, vx, vy) 또는 None (그 시각에 없음)."""
        if not self.present(tid, t):
            return None
        tr, s = self.tracks[tid], self.st[tid]
        if not s.delayed:
            return tr.interp(t)
        x, y, yaw, vx, vy = tr.interp(s.tau)
        sp = math.hypot(vx, vy)
        if sp > 1e-6:      # 밀린 객체의 속도는 실제 진행 속도로
            vx, vy = vx / sp * s.v, vy / sp * s.v
        return x, y, yaw, vx, vy

    def _leader(self, tr: Track, tau: float, ego_poly, ego_c, ego_v, v: float):
        """경로 앞에서 ego 와 처음 겹치는 지점까지의 거리와 그 방향의 ego 속도. 없으면 None."""
        p = self.p
        look = max(p.look_min, v * 2 * p.T + p.s0 + 10.0)
        s_now = tr.s_at(tau)
        reach = math.hypot(tr.length, tr.width) / 2 + 3.5
        j = int(math.ceil(tau))
        while j <= tr.f_hi:
            ds = tr.S[j] - s_now
            if ds > look:
                break
            x, y, yaw = tr.x[j], tr.y[j], tr.yaw[j]
            if math.hypot(x - ego_c[0], y - ego_c[1]) < reach:
                if box(x, y, tr.length, tr.width + 2 * p.lat_margin, yaw).intersects(ego_poly):
                    hx, hy = math.cos(yaw), math.sin(yaw)
                    return max(ds, 0.0), float(ego_v[0] * hx + ego_v[1] * hy)
            j += 1 if ds < 5.0 else 2
        return None

    def step(self, t: float, ego_poly, ego_c, ego_v) -> None:
        """시각 t → t+1 프레임. ego_poly/ego_c/ego_v 는 시각 t 의 ego 박스, 중심, 속도."""
        p = self.p
        for tid, tr in self.tracks.items():
            s = self.st[tid]
            if p.mode == "replay":
                s.tau = t + 1
                continue
            tau = s.tau if s.delayed else t
            if tau < tr.f_lo or tau >= tr.f_hi:      # 아직 안 나타났거나 로그 끝: 실제 시간대로
                if s.delayed:
                    s.tau = tau + 1
                else:
                    s.tau = t + 1
                continue
            x, y = tr.x[int(tau)], tr.y[int(tau)]
            lead = None
            if (tr.agent_type in p.react_types and tr.moving
                    and math.hypot(x - ego_c[0], y - ego_c[1]) < p.near_r):
                lead = self._leader(tr, tau, ego_poly, ego_c, ego_v, s.v)
            s_now, s_ex = tr.s_at(tau), tr.s_at(tau + 1)
            v_exact = (s_ex - s_now) / DT
            if lead is not None:
                gap, v_l = lead
                v0 = max(v_exact, 0.5)
                s_star = p.s0 + max(0.0, s.v * p.T + s.v * (s.v - v_l) / (2 * math.sqrt(p.a_max * p.b)))
                acc = p.a_max * (1 - (s.v / v0) ** 4) - p.a_max * (s_star / max(gap, 0.1)) ** 2
                acc = min(max(acc, -p.decel_limit), p.a_max)
                v_cmd = max(s.v + acc * DT, 0.0)
                s.react_steps += 1
            else:
                v_cmd = s.v + p.a_max * DT if s.delayed else np.inf
            if not s.delayed and v_cmd >= v_exact - 1e-9:     # 막히지 않음: 로그 그대로
                s.tau, s.v = t + 1, v_exact
                continue
            s_new = min(s_now + v_cmd * DT, s_ex)
            tau_new = tr.tau_for_s(s_new, tau, tau + 1)
            s.v = (tr.s_at(tau_new) - s_now) / DT
            s.tau, s.delayed = tau_new, True
