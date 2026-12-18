"""폐루프로 실제 주행한 ego 궤적의 처음 5 초를 devkit 플래닝 벤치마크(NPS)로 채점 (설계 2.7).

  (a) 로그 객체: devkit evaluate_clip 그대로 (공식 NPS 와 같은 조건).
  (b) 시뮬레이션 객체: evaluate_clip 이 읽는 미래 객체 상태(load_future_object_states)를 시뮬레이션 기록으로
      바꿔 넣는다. 밀린 객체는 시뮬레이션 위치로, 그 시각에 없는 객체는 뺀다. devkit 코드는 고치지 않는다.
"""
from __future__ import annotations

import copy
from contextlib import contextmanager
from unittest import mock

import numpy as np

SCORE_KEYS = ("s_collision", "s_driveable", "s_progress", "s_comfort", "s_human", "planning_score")


def _set(o, name, val):
    try:
        setattr(o, name, val)
    except Exception:  # noqa: BLE001 - frozen dataclass
        object.__setattr__(o, name, val)


def _sim_annotation(ann, rec: dict, known: set):
    """rec = {tid: (x, y, yaw, vx, vy, delayed, tau)}. known = 시뮬레이션이 다루는 track id."""
    out = copy.copy(ann)
    objs = []
    for o in ann.objects:
        tok = o.track_token or ""
        if tok not in known:
            objs.append(o)
            continue
        st = rec.get(tok)
        if st is None:
            continue
        if not st[5]:
            objs.append(o)
            continue
        o2 = copy.copy(o)
        _set(o2, "pose", {**(o.pose if isinstance(o.pose, dict) else {}), "x": st[0], "y": st[1], "yaw": st[2]})
        _set(o2, "velocity", {**(o.velocity if isinstance(o.velocity, dict) else {}), "vx": st[3], "vy": st[4]})
        objs.append(o2)
    _set(out, "objects", objs)
    return out


@contextmanager
def _patched_future(ro: dict):
    import nureasoning.planning.benchmark as B
    orig = B.load_future_object_states
    w, hist = ro["world"], ro["hist"]
    known = set(w.tracks)

    def fake(clip_path, frames, key_frame_idx, n_future, dt_s=0.5):
        anns = orig(clip_path, frames, key_frame_idx, n_future, dt_s=dt_s)
        stride = max(1, int(round(dt_s / 0.1)))
        out = []
        for i, a in enumerate(anns, start=1):
            f = key_frame_idx + i * stride
            out.append(_sim_annotation(a, hist.frames[f]["agents"], known) if f in hist.frames else a)
        return out

    with mock.patch.object(B, "load_future_object_states", fake):
        yield


def nps_scores(ro: dict, mode: str = "log") -> dict:
    """mode 'log' = (a), 'sim' = (b). 반환: 세부 점수 + 충돌 상세."""
    from nureasoning.planning.benchmark import BenchmarkConfig, evaluate_clip
    w = ro["world"]
    bc = BenchmarkConfig()
    traj = ro["ego"][: bc.trajectory_steps, :3]
    if len(traj) < bc.trajectory_steps:
        return {"nps_error": "short"}
    if mode == "sim":
        with _patched_future(ro):
            r = evaluate_clip(w.clip.path, bc, planned_trajectory=traj)
    else:
        r = evaluate_clip(w.clip.path, bc, planned_trajectory=traj)
    out = {f"nps_{mode}_{k}": getattr(r, k) for k in SCORE_KEYS}
    out[f"nps_{mode}_error"] = r.error
    dc = r.details_collision or {}
    out[f"nps_{mode}_collision_type"] = str(dc.get("first_at_fault_type", ""))
    return out


def nps_of_traj(clip_dir: str, traj: np.ndarray | None) -> dict:
    """devkit 로 궤적 하나 채점 (traj None 이면 devkit 의 GT 궤적). 점검용."""
    from nureasoning.planning.benchmark import BenchmarkConfig, evaluate_clip
    r = evaluate_clip(clip_dir, BenchmarkConfig(), planned_trajectory=traj)
    return {k: getattr(r, k) for k in SCORE_KEYS} | {"error": r.error}
