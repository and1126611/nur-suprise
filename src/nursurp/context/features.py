"""t0 시점 맥락 특징 (설계서 6.1). 동작 정보(속도·가속도)는 쓰지 않는다.

예외: 차선 매칭에 t0 heading(정적 방위)을 사용.
"""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd

from nursurp.context.map_query import MapQuery

CTX_COLS = {
    "vehicle": ["location", "tod", "v_zone", "lane_turn", "adj_lanes", "tl_state", "stop_dist", "xwalk_ahead"],
    "pedestrian": ["location", "tod", "p_zone", "ped_tl", "near_isect", "crowd"],
}

# 백오프 계층 (설계서 6.2). L5 = 유형 marginal (키 없음)
BACKOFF = {
    "vehicle": [
        ["location", "tod", "v_zone", "lane_turn", "adj_lanes", "tl_state", "stop_dist", "xwalk_ahead"],
        ["location", "v_zone", "lane_turn", "adj_lanes", "tl_state", "stop_dist"],
        ["v_zone", "lane_turn", "adj_lanes", "tl_state", "stop_dist"],
        ["v_zone", "lane_turn", "tl_state"],
        ["v_zone"],
        [],
    ],
    "pedestrian": [
        ["location", "tod", "p_zone", "ped_tl", "near_isect", "crowd"],
        ["location", "p_zone", "ped_tl", "near_isect"],
        ["p_zone", "ped_tl", "near_isect"],
        ["p_zone", "ped_tl"],
        ["p_zone"],
        [],
    ],
}


def time_of_day(ts_us: int, location: str, tzmap: dict, day_hours=(6, 18)) -> str:
    tzname = tzmap.get(location, tzmap.get("default", "UTC"))
    try:
        from zoneinfo import ZoneInfo
        dt = datetime.fromtimestamp(ts_us / 1e6, tz=timezone.utc).astimezone(ZoneInfo(tzname))
    except Exception:  # noqa: BLE001 - tzdata 없음 등
        return "unk"
    return "day" if day_hours[0] <= dt.hour < day_hours[1] else "night"


def _tl_for(conns, tl_frame: dict) -> str:
    if not conns:
        return "none"
    st = [tl_frame.get(c.id, "none") for c in conns]
    straight = [s for c, s in zip(conns, st) if c.turn == "S" and s != "none"]
    known = [s for s in st if s != "none"]
    return straight[0] if straight else (known[0] if known else "none")


def vehicle_context(mq: MapQuery, x, y, yaw, tl_frame: dict, cc: dict) -> dict:
    i = mq.nearest_lane(x, y, yaw)
    lane = mq.lanes[i] if i is not None else None
    # v_zone
    if mq.intersections.contains_any((x, y)):
        v_zone = "intersection"
    elif mq.drivable is not None and float(mq.drivable.outside_distance([[x, y]])[0]) > cc["off_lane_m"]:
        v_zone = "off_lane"
    elif mq.ray_hits(mq.intersections, x, y, yaw, cc["approach_m"]) or \
            mq.stop_distance_ahead(x, y, yaw) <= cc["approach_m"]:
        v_zone = "approach"
    else:
        v_zone = "mid_block"
    # lane_turn
    conns = mq.upcoming_connectors(i, x, y, yaw, cc["lookahead_m"])
    if lane is not None and lane.is_connector:
        lane_turn = f"conn_{lane.turn or 'S'}"
    elif conns:
        turns = {c.turn for c in conns}
        l, r = "L" in turns, "R" in turns
        lane_turn = "opt_LR" if (l and r) else ("opt_L" if l else ("opt_R" if r else "straight_only"))
    else:
        lane_turn = "straight_only"
    sd = mq.stop_distance_ahead(x, y, yaw)
    stop_dist = "<10" if sd < 10 else ("10-30" if sd <= 30 else ">30_or_none")
    return {
        "v_zone": v_zone, "lane_turn": lane_turn, "adj_lanes": mq.adjacent_sides(i),
        "tl_state": _tl_for(conns, tl_frame), "stop_dist": stop_dist,
        "xwalk_ahead": "y" if mq.ray_hits(mq.crosswalks, x, y, yaw, cc["xwalk_ahead_m"]) else "n",
    }


def pedestrian_context(mq: MapQuery, x, y, tl_frame: dict, n_near_peds: int, cc: dict) -> dict:
    on_road = mq.drivable is not None and bool(mq.drivable.inside([[x, y]])[0])
    d_xw = mq.crosswalks.min_distance((x, y), max_dist=50)
    d_road = float(mq.drivable.outside_distance([[x, y]])[0]) if mq.drivable is not None else np.inf
    if mq.crosswalks.contains_any((x, y)):
        p_zone = "on_xwalk"
    elif on_road:
        p_zone = "on_road"
    elif d_xw <= cc["near_xwalk_m"]:
        p_zone = "near_xwalk"
    elif d_road <= cc["curb_m"]:
        p_zone = "curb"
    else:
        p_zone = "far"
    # ped_tl: 가장 가까운 횡단보도를 지나는 connector 의 신호
    ped_tl = "none"
    j, d = mq.crosswalks.nearest((x, y), max_dist=10.0)
    if j is not None:
        cw = mq.crosswalks.polys[j]
        st = [tl_frame[l.id] for l in mq.lanes
              if l.id in tl_frame and cw.contains(l.centerline.p).any()]
        st = [s for s in st if s != "none"]
        if st:
            ped_tl = "veh_green" if "green" in st else "veh_red"
    crowd = "0" if n_near_peds == 0 else ("1-3" if n_near_peds <= 3 else "4+")
    return {"p_zone": p_zone, "ped_tl": ped_tl,
            "near_isect": "y" if mq.intersections.min_distance((x, y), cc["near_isect_m"]) <= cc["near_isect_m"] else "n",
            "crowd": crowd}


def add_backoff_keys(df: pd.DataFrame, agent_type: str) -> pd.DataFrame:
    """ctx_key_L0..L4 문자열 열 추가 (해석·디버깅용)."""
    df = df.copy()
    for lv, cols in enumerate(BACKOFF[agent_type][:-1]):
        df[f"ctx_key_L{lv}"] = df[cols].astype(str).agg("|".join, axis=1) if cols else ""
    return df
