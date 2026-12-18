"""카메라 없는 규칙 기반 플래너: 경로 추종 + IDM 속도 계획.

입력은 key frame K 까지의 정보뿐이다 (online.guard 가 보장).
  - 경로: metadata frames[K].mission_goal.route_path (devkit 이 플래너 입력으로 제공하는 내비게이션 경로).
    ego 의 현재 횡 오프셋을 유지한 평행 경로를 따른다. 경로가 없거나 ego 와 맞지 않으면 현재 방향 직진.
  - 다른 객체: frame K 의 annotation 위치·속도 (정답 추적 = privileged perception) 를 등속으로 외삽.
  - 속도: IDM. 경로 통로 안에 들어오는 객체 중 가장 가까운 앞 객체를 선행 객체로 본다.
Surprise 변형: 표시된(high-surprise) 객체에 대해 통로 폭·차두시간·최소 간격을 키우고,
가까이 있으면 목표 속도를 낮춘다. 매개변수는 미리 고정 (validation 으로 조정하지 않음).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from shapely.geometry import LineString, Point

DT, STEPS = 0.1, 51          # devkit 채점 격자: t = 0 .. 5 s
EGO_LEN, EGO_WID = 4.9, 2.0


@dataclass
class PlannerParams:
    a_max: float = 1.5        # IDM 최대 가속
    b_comf: float = 2.0       # IDM 편한 감속
    a_min: float = -4.0       # 최대 감속 (devkit comfort 하한 -4.05)
    jerk: float = 4.0         # |da/dt| 상한 (devkit lon jerk 4.13)
    T: float = 1.2            # 차두시간 s
    s0: float = 2.0           # 정지 간격 m
    half_width: float = 1.2   # 경로 통로 반폭 m (+ 객체 반폭). train 클립 400개로 1.5 와 비교해 고정
    v_floor_hist: float = 2.0 # 과거 2초 동안의 최고 속도를 목표 속도로 (정지 후 출발 대비)
    route_max_offset: float = 6.0
    oncoming_v: float = -0.5   # 경로 방향 속도가 이보다 작은(마주 오는) 객체는 선행 객체에서 제외
    route_max_dheading: float = 1.0
    # Surprise 변형 (표시된 객체에만 적용)
    sur_extra_width: float = 1.0
    sur_T_scale: float = 1.5
    sur_s0_extra: float = 2.0
    sur_slow_dist: float = 30.0   # 경로 앞 이 거리 안 · 횡 4 m 안에 표시된 객체가 있으면
    sur_slow_lat: float = 4.0
    sur_v_scale: float = 0.8      # 목표 속도 배율
    # v2: 정적 장애물과 횡 방향 경로 선택
    static_half: float = 1.25     # 정적 객체와의 횡 판정 반폭 (ego 반폭 1.09 + 여유). 개발 세트에서 1.25·1.4·1.55 비교해 고정
    static_range: float = 80.0    # 이 거리 안의 정적 객체만
    lat_offsets: tuple = (-2.0, -1.5, -1.0, -0.5, 0.5, 1.0, 1.5, 2.0)   # 후보 횡 오프셋 m (경로 왼쪽 +)
    lat_ramp_min: float = 10.0    # 오프셋으로 옮겨 가는 거리 m (최소)
    lat_ramp_t: float = 2.0       # 또는 v·이 시간
    w_offset: float = 1.0         # 비용: |오프셋| 1 m 당 (진행 m 단위)
    w_outside: float = 5.0        # 비용: 주행 영역 밖 샘플점 하나당
    w_deficit: float = 4.0        # 비용: 표시 객체 옆 간격 부족 (m·step 합 / 10). 개발 세트에서 0.5·2·4 비교해 고정
    switch_gain: float = 1.0      # 기본 경로보다 이만큼 이상 나아야 오프셋 선택
    edge_margin: float = 0.2      # 주행 영역 판정 시 ego 반폭에 더하는 여유
    # 서행 통과 (pass_slow 가 켜진 객체): 객체가 경로 옆 pass_lat 안에 있고 ego 가 그 옆을 지날 때 속도 상한
    pass_lat: float = 2.5         # 객체 가장자리와 경로 중심선 사이 횡 거리 m (ego 반폭 포함 전)
    pass_speed: float = 4.0       # m/s
    pass_back: float = 3.0        # ego 보다 이만큼 뒤에 있는 객체까지 (m)
    pass_ahead_t: float = 2.0     # ego 앞 v·이 시간 + 5 m 안의 객체까지


def _route_xy(mission_goal) -> np.ndarray | None:
    if not isinstance(mission_goal, dict):
        return None
    pts = []
    for p in mission_goal.get("route_path") or []:
        if isinstance(p, dict):
            pts.append((float(p.get("x", np.nan)), float(p.get("y", np.nan))))
        elif isinstance(p, (list, tuple)) and len(p) >= 2:
            pts.append((float(p[0]), float(p[1])))
    a = np.asarray(pts, float)
    if len(a) < 2 or not np.isfinite(a).all():
        return None
    keep = np.r_[True, np.linalg.norm(np.diff(a, axis=0), axis=1) > 1e-3]
    a = a[keep]
    return a if len(a) >= 2 else None


def build_path(x, y, yaw, route: np.ndarray | None, p: PlannerParams, length: float = 200.0):
    """ego 앞쪽 경로 LineString 과 사용 모드."""
    straight = LineString([(x, y), (x + length * np.cos(yaw), y + length * np.sin(yaw))])
    if route is None:
        return straight, "straight_no_route"
    line = LineString(route)
    s0 = line.project(Point(x, y))
    q = line.interpolate(s0)
    q2 = line.interpolate(min(s0 + 1.0, line.length))
    if q2.distance(q) < 1e-6:
        return straight, "straight_route_end"
    hdg = np.arctan2(q2.y - q.y, q2.x - q.x)
    dh = abs((hdg - yaw + np.pi) % (2 * np.pi) - np.pi)
    off = (x - q.x) * -np.sin(hdg) + (y - q.y) * np.cos(hdg)   # 경로 왼쪽 +
    if abs(off) > p.route_max_offset or dh > p.route_max_dheading:
        return straight, "straight_route_mismatch"
    ss = np.arange(s0, min(s0 + length, line.length), 1.0)
    if len(ss) < 5:
        return straight, "straight_route_end"
    pts = np.array([[line.interpolate(s).x, line.interpolate(s).y] for s in ss])
    tang = np.gradient(pts, axis=0)
    tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-9)
    nrm = np.c_[-tang[:, 1], tang[:, 0]]
    pts = pts + nrm * off
    pts[0] = (x, y)
    pts = np.vstack([pts, pts[-1] + tang[-1] * np.arange(1, 101)[:, None]])   # 경로 끝 뒤로 100 m 직선 연장
    return LineString(pts), "route"


@dataclass
class Obstacle:
    xy: np.ndarray            # (STEPS, 2) 외삽 위치
    v: np.ndarray             # (2,) 속도
    length: float
    width: float
    flagged: bool = False
    pass_slow: bool = False


def _frenet(path: LineString, xy: np.ndarray):
    s = np.array([path.project(Point(*q)) for q in xy])
    d = np.empty(len(xy))
    for i, (q, si) in enumerate(zip(xy, s)):
        a = path.interpolate(si)
        b = path.interpolate(min(si + 0.5, path.length))
        t = np.array([b.x - a.x, b.y - a.y])
        t /= max(np.linalg.norm(t), 1e-9)
        d[i] = (q[0] - a.x) * -t[1] + (q[1] - a.y) * t[0]
    return s, d


def _simulate(path, mode: str, ego: dict, obstacles: list, statics: list, v_hist_max: float,
              p: PlannerParams, use_surprise: bool):
    """경로 하나 위에서 IDM 속도 계획. statics = [(x, y, l, w, yaw)] 정지 장애물 (박스 꼭짓점으로 경로 좌표화)."""
    x, y, yaw, v, a = ego["x"], ego["y"], ego["yaw"], max(ego["v"], 0.0), ego.get("a", 0.0)
    v0 = max(v, min(v_hist_max, v + p.v_floor_hist), 0.5)
    obs = []
    pslow = []
    slow = False
    for o in obstacles:
        s, d = _frenet(path, o.xy)
        flag = use_surprise and o.flagged
        hw = p.half_width + o.width / 2 + (p.sur_extra_width if flag else 0.0)
        obs.append((s, d, hw, o.length, flag))
        if o.pass_slow:
            pslow.append((s, np.abs(d) - o.width / 2))
        if flag and 0 < s[0] < p.sur_slow_dist and abs(d[0]) < p.sur_slow_lat:
            slow = True
    if slow:
        v0 = max(v * p.sur_v_scale, 0.0) if v > 0.5 else v0 * p.sur_v_scale
    sts = []   # (s_min, d_min, d_max)
    for (sx, sy, sl, sw, syaw) in statics:
        c, sn = np.cos(syaw), np.sin(syaw)
        corners = np.array([[sx + c * dx - sn * dy, sy + sn * dx + c * dy]
                            for dx, dy in ((sl / 2, sw / 2), (sl / 2, -sw / 2), (-sl / 2, -sw / 2), (-sl / 2, sw / 2))])
        cs, cd = _frenet(path, corners)
        if cs.max() <= 0.5 or cs.min() >= path.length - 1:   # 뒤쪽이거나 경로 끝 밖
            continue
        sts.append((cs.min(), cd.min(), cd.max()))
    S = np.zeros(STEPS)
    V = np.zeros(STEPS)
    s_e, a_prev = 0.0, a
    n_lead = n_pass = n_static = 0
    deficit = 0.0
    for k in range(STEPS):
        S[k], V[k] = s_e, v
        for s_, lat in pslow:
            if s_e - p.pass_back < s_[k] < s_e + max(v, 1.0) * p.pass_ahead_t + 5.0:
                deficit += max(0.0, p.pass_lat - lat[k])
        if k == STEPS - 1:
            break
        gap, v_l, flag_l, is_static = np.inf, 0.0, False, False
        for s, d, hw, L, flag in obs:
            if abs(d[k]) < hw and s[k] > s_e:
                g = s[k] - s_e - (EGO_LEN + L) / 2
                if g < gap:
                    k0, k1 = max(k - 1, 0), min(k + 1, STEPS - 1)
                    vl = (s[k1] - s[k0]) / (DT * (k1 - k0))
                    if vl < p.oncoming_v:
                        continue
                    gap, v_l, flag_l, is_static = g, vl, flag, False
        for smin, dmin, dmax in sts:
            if dmax > -p.static_half and dmin < p.static_half and smin > s_e - EGO_LEN / 2:
                g = smin - s_e - EGO_LEN / 2
                if g < gap:
                    gap, v_l, flag_l, is_static = g, 0.0, False, True
        T = p.T * (p.sur_T_scale if flag_l else 1.0)
        s0 = p.s0 + (p.sur_s0_extra if flag_l else 0.0)
        acc = p.a_max * (1 - (v / max(v0, 0.1)) ** 4)
        if np.isfinite(gap):
            n_lead += 1
            n_static += int(is_static)
            s_star = s0 + max(0.0, v * T + v * (v - v_l) / (2 * np.sqrt(p.a_max * p.b_comf)))
            acc -= p.a_max * (s_star / max(gap, 0.1)) ** 2
        for s_, lat in pslow:   # 서행 통과: 옆에 가까운 표시 객체를 지나는 동안 속도 상한
            if lat[k] < p.pass_lat and s_e - p.pass_back < s_[k] < s_e + v * p.pass_ahead_t + 5.0 and v > p.pass_speed:
                acc = min(acc, max((p.pass_speed - v) / 1.0, -p.b_comf))
                n_pass += 1
                break
        acc = float(np.clip(acc, p.a_min, p.a_max))
        acc = float(np.clip(acc, a_prev - p.jerk * DT, a_prev + p.jerk * DT))
        v_new = max(v + acc * DT, 0.0)
        s_e += (v + v_new) / 2 * DT
        v, a_prev = v_new, acc
    pts = np.array([[path.interpolate(si).x, path.interpolate(si).y] for si in S])
    yaws = np.empty(STEPS)
    for k, si in enumerate(S):
        q1, q2 = path.interpolate(si), path.interpolate(min(si + 0.5, path.length))
        yaws[k] = np.arctan2(q2.y - q1.y, q2.x - q1.x) if q2.distance(q1) > 1e-6 else yaw
    yaws[0] = yaw
    info = {"path_mode": mode, "v0": v0, "slowed": slow, "lead_steps": n_lead, "pass_steps": n_pass,
            "static_lead_steps": n_static, "deficit": deficit}
    return np.c_[pts, yaws], info


def plan(ego: dict, obstacles: list[Obstacle], route: np.ndarray | None, v_hist_max: float,
         p: PlannerParams, use_surprise: bool = False) -> tuple[np.ndarray, dict]:
    """v1: ego = {x, y, yaw, v, a}. 반환 (STEPS, 3) 전역 [x, y, yaw] 와 진단 정보."""
    path, mode = build_path(ego["x"], ego["y"], ego["yaw"], route, p)
    traj, info = _simulate(path, mode, ego, obstacles, [], v_hist_max, p, use_surprise)
    info.pop("static_lead_steps"); info.pop("deficit")
    return traj, info


def offset_path(path: LineString, delta: float, ramp: float) -> LineString:
    """경로를 왼쪽(+)으로 delta 만큼, 처음 ramp m 동안 부드럽게(smoothstep) 옮긴다."""
    pts = np.asarray(path.coords)
    seg = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    tang = np.gradient(pts, axis=0)
    tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-9)
    nrm = np.c_[-tang[:, 1], tang[:, 0]]
    u = np.clip(seg / max(ramp, 1e-3), 0, 1)
    w = u * u * (3 - 2 * u)
    return LineString(pts + nrm * (delta * w)[:, None])


def _outside_count(traj: np.ndarray, driveable, half: float) -> int:
    if driveable is None:
        return 0
    from shapely.geometry import Point as P
    n = 0
    for x, y, h in traj[::5]:
        nx, ny = -np.sin(h), np.cos(h)
        for sgn in (1, -1):
            if not driveable.contains(P(x + sgn * half * nx, y + sgn * half * ny)):
                n += 1
    return n


def plan_v2(ego: dict, obstacles: list[Obstacle], statics: list, route: np.ndarray | None, v_hist_max: float,
            p: PlannerParams, use_surprise: bool = False, driveable=None, lateral_for_flags: bool = False):
    """v2: 정적 장애물을 정지 장애물로 넣고, 기본 경로가 막히면(정적 객체가 선행 객체가 되거나,
    lateral_for_flags 일 때 표시 객체 옆 간격이 부족하면) 횡 오프셋 후보 중 비용이 가장 낮은 경로를 고른다.
    막히지 않으면 v1 과 같은 궤적 (정적 객체가 없을 때)."""
    x, y = ego["x"], ego["y"]
    path, mode = build_path(x, y, ego["yaw"], route, p)
    sts = [st for st in statics if np.hypot(st[0] - x, st[1] - y) < p.static_range]
    half = 1.09 + p.edge_margin

    def cost(tr, info, delta):
        return (float(np.linalg.norm(tr[-1, :2] - tr[0, :2])) - p.w_offset * abs(delta)
                - p.w_outside * _outside_count(tr, driveable, half)
                - (p.w_deficit * info["deficit"] / 10.0 if lateral_for_flags else 0.0))

    tr0, info0 = _simulate(path, mode, ego, obstacles, sts, v_hist_max, p, use_surprise)
    blocked = info0["static_lead_steps"] > 0 or (lateral_for_flags and info0["deficit"] > 0)
    info0.update({"lat_offset": 0.0, "lat_considered": bool(blocked)})
    if not blocked:
        return tr0, info0
    best = (cost(tr0, info0, 0.0), tr0, info0, 0.0)
    ramp = max(p.lat_ramp_min, ego["v"] * p.lat_ramp_t)
    for dlt in p.lat_offsets:
        pth = offset_path(path, dlt, ramp)
        tr, info = _simulate(pth, mode, ego, obstacles, sts, v_hist_max, p, use_surprise)
        c = cost(tr, info, dlt)
        if c > best[0] + (p.switch_gain if best[3] == 0.0 else 0.0):
            best = (c, tr, info, dlt)
    _, tr, info, dlt = best
    info.update({"lat_offset": dlt, "lat_considered": True})
    return tr, info
