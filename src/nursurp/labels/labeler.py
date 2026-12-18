"""미래 3초 궤적 → 이산 행동 라벨 (설계서 5장).

입력 궤적은 전역 좌표. 내부에서 t0 agent 프레임(+x = t0 heading, +y = 왼쪽)으로 변환한다.
규칙은 표의 순위대로 첫 번째로 만족하는 것을 고른다. 임계값은 configs/default.yaml labels.*
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from nursurp.labels.classes import PED, VEH
from nursurp.utils.geometry import to_agent_frame, wrap


@dataclass(frozen=True)
class LabelResult:
    label: int
    ambiguous: bool
    flags: frozenset = field(default_factory=frozenset)


def path_length(local_xy: np.ndarray) -> float:
    pts = np.vstack([[0.0, 0.0], local_xy])
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())


def motion_heading(hist_xy: np.ndarray | None, tail: int = 10, min_disp: float = 1.0) -> float | None:
    """과거 궤적 마지막 tail 프레임(10Hz 에서 1초)의 실제 이동 방향. 이동이 min_disp 미만이면 None."""
    if hist_xy is None or len(hist_xy) <= 1:
        return None
    k = min(tail, len(hist_xy) - 1)
    d = np.asarray(hist_xy[-1], float) - np.asarray(hist_xy[-1 - k], float)
    if not np.all(np.isfinite(d)) or np.hypot(*d) < min_disp:
        return None
    return float(np.arctan2(d[1], d[0]))


def end_heading(local_xy: np.ndarray, tail: int = 5, min_disp: float = 0.3) -> float:
    """agent 프레임에서 마지막 0.5초 이동 방향 (= t0 대비 heading 변화).

    마지막 구간 이동이 min_disp 미만이면 전체 변위 방향, 그것도 작으면 0(변화 없음).
    """
    if len(local_xy) > tail:
        d = local_xy[-1] - local_xy[-1 - tail]
        if np.hypot(*d) >= min_disp:
            return float(np.arctan2(d[1], d[0]))
    d = local_xy[-1]
    if np.hypot(*d) >= 1.0:
        return float(np.arctan2(d[1], d[0]))
    return 0.0


def label_vehicle(fut_xy: np.ndarray, fut_v: np.ndarray, pose0: tuple, map_ctx=None,
                  th: dict | None = None, v0: float | None = None,
                  hist_xy: np.ndarray | None = None) -> LabelResult:
    """hist_xy(과거 궤적, 전역)가 있으면 회전·차선 변경의 기준 방향을 과거 1초 실제 이동 방향으로 쓴다
    (차량 방향과 90° 이상 다르면, 예: 후진, 박스 yaw). 없으면 예전처럼 yaw 기준."""
    th = th or {}
    x0, y0, yaw0 = pose0
    psi_m = motion_heading(hist_xy)
    psi_ref = psi_m if (psi_m is not None and abs(wrap(psi_m - yaw0)) < np.pi / 2) else yaw0
    loc = to_agent_frame(fut_xy, x0, y0, psi_ref)
    # 회전 거리 = 시작점–끝점 직선 거리. 경로 길이는 정지 차량의 위치 떨림이 쌓여 커진다 (Day 1 스팟 체크)
    L = float(np.hypot(*loc[-1]))
    dpsi = np.degrees(end_heading(loc))
    v_end = float(np.nanmean(fut_v[-5:]))
    flags = set()
    if v0 is not None and v0 < th.get("stop_v", 0.5):
        flags.add("started_from_rest")
    turn, amb_turn = th.get("turn_deg", 30), th.get("turn_amb_deg", 20)
    if abs(dpsi) >= th.get("uturn_deg", 150):
        flags.add("uturn")
    if dpsi >= turn and L >= th.get("turn_min_len_m", 3.0):
        return LabelResult(VEH.TURN_L, False, frozenset(flags))
    if dpsi <= -turn and L >= th.get("turn_min_len_m", 3.0):
        return LabelResult(VEH.TURN_R, False, frozenset(flags))
    amb = amb_turn <= abs(dpsi) < turn
    if v_end < th.get("stop_v", 0.5):
        return LabelResult(VEH.STOP, amb, frozenset(flags))
    amb = amb or (th.get("stop_v", 0.5) <= v_end < th.get("stop_amb_v", 1.0))
    dy = float(loc[-1, 1])
    small_dpsi = abs(dpsi) < th.get("lc_max_dpsi_deg", 15)
    adj = None
    if map_ctx is not None:
        i0 = map_ctx.nearest_lane(x0, y0, psi_ref)
        h1 = psi_ref + np.radians(dpsi)
        i1 = map_ctx.nearest_lane(fut_xy[-1, 0], fut_xy[-1, 1], h1)
        adj = map_ctx.adjacent(i0, i1)
    # 차선 변경은 KEEP 에 병합 (classes.py). 판정 결과는 flags 'lane_change' 로만 남긴다.
    if adj is True:
        if abs(dy) >= th.get("lc_dy_map_m", 1.5) and small_dpsi:
            return LabelResult(VEH.KEEP, amb, frozenset(flags | {"lane_change"}))
        amb = amb or (th.get("lc_dy_map_amb_m", 1.0) <= abs(dy) < th.get("lc_dy_map_m", 1.5))
    elif adj is None:
        flags.add("geom_lc")
        # 지도로 차로를 못 찾은 경우의 기하 규칙. 실제 데이터에서는 회전 직후·곡선 도로를 차선 변경으로
        # 오판해 끈다 (Day 1 스팟 체크: geom_lc 10/10 오판). lc_geom_fallback 으로 켤 수 있다.
        if th.get("lc_geom_fallback", True) and abs(dy) >= th.get("lc_dy_geom_m", 2.5) and small_dpsi:
            return LabelResult(VEH.KEEP, amb, frozenset(flags | {"lane_change"}))
        amb = amb or (th.get("lc_dy_geom_amb_m", 1.8) <= abs(dy) < th.get("lc_dy_geom_m", 2.5))
    return LabelResult(VEH.KEEP, amb, frozenset(flags))


def _start_heading(fut_xy: np.ndarray, x0: float, y0: float, min_disp: float = 0.5) -> float | None:
    """미래 궤적에서 처음으로 min_disp 이상 움직인 지점의 방향 (서 있다가 출발한 보행자의 기준 방향)."""
    d = fut_xy - np.array([x0, y0])
    far = np.nonzero(np.hypot(d[:, 0], d[:, 1]) >= min_disp)[0]
    if len(far) == 0:
        return None
    return float(np.arctan2(d[far[0], 1], d[far[0], 0]))


def label_pedestrian(fut_xy: np.ndarray, fut_v: np.ndarray, pose0: tuple, map_ctx=None,
                     th: dict | None = None, v0: float | None = None,
                     hist_xy: np.ndarray | None = None) -> LabelResult:
    """회전 기준 방향: 걷던 중이면 과거 1초 실제 이동 방향, 서 있다가 출발하면 처음 걷기 시작한 방향.
    보행자 박스 yaw 는 뒤집히거나 몸 방향과 이동 방향이 달라 기준으로 쓰지 않는다 (Day 1 스팟 체크).
    hist_xy 가 없으면 예전처럼 yaw 기준."""
    th = th or {}
    x0, y0, yaw0 = pose0
    flags = set()
    rest = v0 is not None and v0 < th.get("stop_v", 0.3)
    if rest:
        flags.add("started_from_rest")
    psi_ref = yaw0
    if hist_xy is not None:
        psi_m = None if rest else motion_heading(hist_xy, min_disp=th.get("ref_min_disp_m", 0.3))
        psi_ref = psi_m if psi_m is not None else _start_heading(fut_xy, x0, y0)
        if psi_ref is None:
            psi_ref = yaw0
    loc = to_agent_frame(fut_xy, x0, y0, psi_ref)
    L = path_length(loc)
    dpsi = np.degrees(end_heading(loc))
    v_mean = float(np.nanmean(fut_v))
    amb = False
    if map_ctx is not None and map_ctx.drivable is not None and not map_ctx.drivable.empty:
        dr = map_ctx.drivable
        p0 = np.array([[x0, y0]])
        inside0 = bool(dr.inside(p0)[0])
        d0 = float(dr.depth(p0)[0])
        dmax = float(np.max(dr.depth(fut_xy)))
        start_ok = (not inside0) or d0 <= th.get("cross_start_margin_m", 0.5)
        if start_ok:
            if dmax - d0 >= th.get("cross_pen_m", 1.0):
                return LabelResult(PED.CROSS_START, False, frozenset(flags))
            amb = th.get("cross_amb_m", 0.5) <= dmax - d0 < th.get("cross_pen_m", 1.0)
        elif v0 is not None and v0 >= th.get("cross_onroad_v", 0.5):
            lane_h = map_ctx.lane_heading(x0, y0)
            disp = fut_xy[-1] - np.array([x0, y0])
            if lane_h is not None and np.hypot(*disp) > 0.5:
                mh = np.arctan2(disp[1], disp[0])
                ang = np.degrees(abs(wrap(mh - lane_h)))
                ang = min(ang, 180 - ang)
                if ang >= th.get("cross_onroad_angle_deg", 45):
                    flags.add("onroad_cross")
                    return LabelResult(PED.CROSS_START, False, frozenset(flags))
    if v_mean < th.get("stop_v", 0.3):
        return LabelResult(PED.STOP, amb, frozenset(flags))
    amb = amb or (th.get("stop_v", 0.3) <= v_mean < th.get("stop_amb_v", 0.5))
    if abs(dpsi) >= th.get("turn_deg", 45) and L >= th.get("turn_min_len_m", 1.0):
        return LabelResult(PED.TURN, amb, frozenset(flags))
    amb = amb or (th.get("turn_amb_deg", 30) <= abs(dpsi) < th.get("turn_deg", 45))
    return LabelResult(PED.KEEP, amb, frozenset(flags))


def label_agent(agent_type: str, fut_xy, fut_v, pose0, map_ctx, th_all: dict, v0=None,
                hist_xy=None) -> LabelResult:
    fn = label_vehicle if agent_type == "vehicle" else label_pedestrian
    return fn(fut_xy, fut_v, pose0, map_ctx, th_all.get(agent_type, {}), v0=v0, hist_xy=hist_xy)
