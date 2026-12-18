"""devkit 플래닝 벤치마크용 누설 가드.

devkit 은 provider(clip_path, key_frame_idx, ego_state) 를 부르는데, clip_path 로 미래 프레임 파일을
읽을 수 있고 ego_state.trajectory_future 에 정답 미래 궤적이 들어 있다. guarded_provider 는 플래너에
  - load_clip(max_frame=key) 로 읽은 Clip (key 이후 프레임 없음)
  - trajectory_future 를 지운 ego_state 사본
만 넘긴다. 플래너는 clip_path 를 받지 않는다.
"""
from __future__ import annotations

import copy
from typing import Callable

from nursurp.io.loader import load_clip

FUTURE_ATTRS = ("trajectory_future",)


def strip_future(ego_state):
    e = copy.copy(ego_state)
    for a in FUTURE_ATTRS:
        if hasattr(e, a):
            try:
                setattr(e, a, None)
            except Exception:  # noqa: BLE001 - frozen dataclass 등
                e = copy.deepcopy(ego_state)
                object.__setattr__(e, a, None)
    return e


def nav_input(clip_path, sch: dict, key_idx: int):
    """frames[K] 의 내비게이션 입력(mission_goal: command, route_path) 만. devkit 이 플래너에 주는 경로 정보."""
    from nursurp.io.fields import get_field
    from nursurp.io.loader import load_metadata
    frames = get_field(load_metadata(clip_path, sch), sch["metadata"].get("frames")) or []
    return frames[key_idx].get("mission_goal") if 0 <= key_idx < len(frames) else None


def static_input(clip_path, sch: dict, key_idx: int) -> list:
    """frames[K] annotation 의 정적 객체(콘·공사 구역 등, devkit 이 'static' 으로 분류하는 범주)만.
    반환 [(x, y, l, w, yaw)]. key frame 한 장만 읽는다."""
    from pathlib import Path
    from nursurp.io.fields import get_field
    from nursurp.io.loader import _load_pickle, load_metadata
    from nureasoning.planning.benchmark import _classify_tracked_object
    frames = get_field(load_metadata(clip_path, sch), sch["metadata"].get("frames")) or []
    if not 0 <= key_idx < len(frames) or not frames[key_idx].get("annotations"):
        return []
    ann = _load_pickle(Path(clip_path) / frames[key_idx]["annotations"])
    out = []
    for o in getattr(ann, "objects", []):
        if _classify_tracked_object(o.category) != "static":
            continue
        p, dm = o.pose, o.dimensions
        l, w = float(dm.get("l", 0)), float(dm.get("w", 0))
        if l > 0 and w > 0:
            out.append((float(p.get("x", 0)), float(p.get("y", 0)), l, w, float(p.get("yaw", 0))))
    return out


def guarded_provider(planner: Callable, sch: dict, with_statics: bool = False) -> Callable:
    """planner(clip, ego_state, key_idx, nav[, statics]) → (N, 3) 궤적. 반환값은 devkit provider 서명.
    with_statics 이면 key frame 의 정적 객체 목록도 넘긴다 (플래너 v2)."""
    def provider(clip_path, key_idx, ego_state):
        k = int(key_idx)
        clip = load_clip(clip_path, sch, with_reasoning=False, max_frame=k)
        args = (clip, strip_future(ego_state), k, nav_input(clip_path, sch, k))
        if with_statics:
            args = args + (static_input(clip_path, sch, k),)
        return planner(*args)
    return provider
