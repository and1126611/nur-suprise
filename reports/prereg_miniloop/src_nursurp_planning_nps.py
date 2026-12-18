"""devkit NPS 로 플래너 변형을 채점 (클립 단위 병렬 작업자)."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from nursurp.online.guard import guarded_provider
from nursurp.planning.rule_planner import Obstacle, PlannerParams, STEPS, DT, plan, plan_v2

SCORE_KEYS = ("s_collision", "s_driveable", "s_progress", "s_comfort", "s_human", "planning_score")


def _ego_inputs(clip, ego_state, key):
    pose = ego_state.pose if isinstance(ego_state.pose, dict) else {}
    vel = ego_state.velocity if isinstance(ego_state.velocity, dict) else {}
    acc = ego_state.acceleration if isinstance(getattr(ego_state, "acceleration", None), dict) else {}
    v = math.hypot(float(vel.get("vx", 0.0)), float(vel.get("vy", 0.0)))   # ego 좌표계 속도의 크기
    e = clip.ego.sort_values("frame")
    xy = e[["x", "y"]].to_numpy(float)
    sp = np.linalg.norm(np.diff(xy, axis=0), axis=1) / (1.0 / clip.hz) if len(xy) > 1 else np.zeros(1)
    v_hist = float(np.nanmax(sp[-int(2 * clip.hz):])) if len(sp) else v
    return ({"x": float(pose.get("x", 0.0)), "y": float(pose.get("y", 0.0)), "yaw": float(pose.get("yaw", 0.0)),
             "v": v, "a": float(acc.get("ax", 0.0))}, v_hist)


def _obstacles(clip, key, flagged: set, widen=None, ego=None, pass_slow: bool = False) -> list[Obstacle]:
    """widen = (pcue: {track_id: (agent_type, p_cue)}, WidenParams, 가설에 여유 규칙도 적용할지)
    이면 표시된 객체에 다중 가설 궤적을 추가한다."""
    a = clip.agents[clip.agents["frame"] == key]
    t = np.arange(STEPS) * DT
    out = []
    n_hyp = 0
    for r in a.itertuples(index=False):
        vx, vy = (0.0 if not np.isfinite(r.vx) else r.vx), (0.0 if not np.isfinite(r.vy) else r.vy)
        xy = np.c_[r.x + vx * t, r.y + vy * t]
        fl = r.track_id in flagged
        out.append(Obstacle(xy, np.array([vx, vy]), float(r.length), float(r.width), fl, pass_slow and fl))
        if widen is not None and fl and r.track_id in widen[0]:
            from nursurp.planning.predict import hypotheses
            at, pc = widen[0][r.track_id]
            for _, hxy in hypotheses(at, (r.x, r.y, vx, vy, r.yaw), np.asarray(pc, float),
                                     np.array([ego["x"], ego["y"]]), ego["yaw"], widen[1]):
                out.append(Obstacle(hxy, np.array([vx, vy]), float(r.length), float(r.width), widen[2], pass_slow))
                n_hyp += 1
    return out, n_hyp


_DA_CACHE: dict = {}


def driveable_area(clip, buffer_m: float = 0.5):
    """지도(시간 불변)로 주행 가능 영역. devkit build_driveable_area 와 같은 구성(차로·교차로·도로 블록, 0.5 m 버퍼).
    같은 클립(path)·버퍼는 한 번만 만든다 (폐루프에서 재계획마다 부르므로). 결과는 캐시 없이와 같다."""
    k = (getattr(clip, "path", None), buffer_m)
    if k[0] is not None and k in _DA_CACHE:
        return _DA_CACHE[k]
    out = _driveable_area(clip, buffer_m)
    if k[0] is not None:
        if len(_DA_CACHE) > 64:
            _DA_CACHE.clear()
        _DA_CACHE[k] = out
    return out


def _driveable_area(clip, buffer_m: float = 0.5):
    from shapely.geometry import Polygon as SP
    from shapely.ops import unary_union
    from shapely.prepared import prep
    polys = []
    for p in [ln.polygon for ln in clip.map.lanes if ln.polygon is not None] + list(clip.map.intersections) + \
            list(clip.map.road_blocks):
        try:
            sp = SP(p.v)
            sp = sp if sp.is_valid else sp.buffer(0)
            if not sp.is_empty:
                polys.append(sp)
        except Exception:  # noqa: BLE001
            continue
    return prep(unary_union(polys).buffer(buffer_m)) if polys else None


def parse_mode(mode):
    """'v2:<mode>' 이면 (2, <mode>), 아니면 (1, mode). <mode> 'base' 는 False."""
    if isinstance(mode, str) and mode.startswith("v2:"):
        m = mode[3:]
        return 2, (False if m == "base" else (True if m == "margin" else m))
    return 1, mode


def make_planner(params: PlannerParams, flagged: set, mode, diag: dict, widen_ctx=None, true_future=None):
    """mode: False(기준) / True(여유 규칙) / 'widen'(가설 추가) / 'widen_margin'(가설 + 여유 규칙) /
    'pass'(표시 객체 옆을 서행 통과) / 'widen_pass'(가설 추가 + 가설·객체 옆 서행 통과) /
    'oracle_true'(진단 전용: 표시된 객체의 등속 예측을 실제 미래 궤적으로 바꿈. 미래 정보를 쓰므로 플래너 후보 아님)."""
    version, mode = parse_mode(mode)

    def planner(clip, ego_state, key, nav, statics=None):
        from nursurp.planning.rule_planner import _route_xy
        ego, v_hist = _ego_inputs(clip, ego_state, key)
        widen = None
        if mode in ("widen", "widen_margin", "widen_pass") and widen_ctx is not None:
            widen = (widen_ctx[0], widen_ctx[1], mode == "widen_margin")
        obs, n_hyp = _obstacles(clip, key, flagged, widen, ego, pass_slow=mode in ("pass", "widen_pass"))
        if mode == "oracle_true" and true_future:
            a = clip.agents[clip.agents["frame"] == key].reset_index(drop=True)
            keep = [o for o, tid in zip(obs, a["track_id"]) if tid not in true_future]
            obs = keep + list(true_future.values())
            n_hyp = len(true_future)
        use_margin = mode is True or mode == "widen_margin"
        if version == 2:
            traj, info = plan_v2(ego, obs, statics or [], _route_xy(nav), v_hist, params, use_margin,
                                 driveable_area(clip), lateral_for_flags=mode in ("pass", "widen_pass"))
        else:
            traj, info = plan(ego, obs, _route_xy(nav), v_hist, params, use_margin)
        info["n_hyp"] = n_hyp
        diag.update(info)
        return traj
    return planner


def eval_clip_variants(args: tuple) -> list[dict]:
    """args = (clip_dir, cfg, variants: {name: (use_surprise, flagged track_ids)}, params dict)."""
    from nureasoning.planning.benchmark import BenchmarkConfig, evaluate_clip
    from nureasoning.planning.baselines import get_baseline
    from nureasoning.common.pickle_io import load_pickle
    import json
    clip_dir, cfg, variants, pkw = args[:4]
    targets = args[4] if len(args) > 4 else None        # 상호작용 지표 대상 후보 track_id (None 이면 계산 안 함)
    near_radius = args[5] if len(args) > 5 else 10.0
    pcue = args[6] if len(args) > 6 else None           # widen 변형용 {track_id: (agent_type, p_cue)}
    clip_dir = str(clip_dir)
    bc = BenchmarkConfig()
    meta = json.loads((Path(clip_dir) / "metadata.json").read_text())
    frames = meta.get("frames", [])
    from nureasoning.planning.benchmark import select_key_frame_idx
    key = select_key_frame_idx(frames, bc.key_frame_index)
    ego_state = load_pickle(str(Path(clip_dir) / frames[key]["ego_state"]))
    pkw = dict(pkw or {})
    from nursurp.planning.predict import WidenParams
    wparams = WidenParams(**pkw.pop("widen", {}))
    params = PlannerParams(**pkw)
    rows = []
    inter = None
    if targets is not None:
        from nureasoning.planning.benchmark import load_future_object_states
        from nursurp.planning.interaction import agent_tracks
        fut = load_future_object_states(clip_dir, frames, key, bc.trajectory_steps - 1, dt_s=bc.trajectory_dt_s)
        tracks = agent_tracks(fut, load_pickle(str(Path(clip_dir) / frames[key]["annotations"])))
        inter = {"tracks": tracks, "near": None}
    for name, (use_sur, flagged) in variants.items():
        diag = {}
        if name == "constant_velocity":
            traj = get_baseline("constant_velocity")(clip_dir, key, ego_state)
        else:
            tf = None
            if use_sur == "oracle_true" and inter is not None:
                tf = {}
                for tid in flagged:
                    tr = inter["tracks"].get(tid)
                    if tr is None or tr[0] is None:
                        continue
                    xy = np.array([[st[0], st[1]] if st is not None else [np.nan, np.nan] for st in tr[:STEPS]])
                    ok_ = np.isfinite(xy[:, 0])
                    if ok_.sum() < 2:
                        continue
                    idx_ = np.arange(len(xy))
                    xy = np.c_[np.interp(idx_, idx_[ok_], xy[ok_, 0]), np.interp(idx_, idx_[ok_], xy[ok_, 1])]
                    if len(xy) < STEPS:
                        xy = np.vstack([xy, np.repeat(xy[-1:], STEPS - len(xy), axis=0)])
                    st0 = tr[0]
                    tf[tid] = Obstacle(xy, np.array([st0[5], st0[6]]), st0[2], st0[3], False)
            prov = guarded_provider(make_planner(params, set(flagged), use_sur, diag,
                                                 (pcue or {}, wparams), tf), cfg["schema"],
                                    with_statics=parse_mode(use_sur)[0] == 2)
            traj = prov(clip_dir, key, ego_state)
        r = evaluate_clip(clip_dir, bc, planned_trajectory=traj)
        row = {"clip_dir": clip_dir, "clip_token": meta.get("clip_token"), "variant": name,
               "key_frame": key, "error": r.error, "n_flagged": len(flagged)}
        row.update({k: getattr(r, k) for k in SCORE_KEYS})
        row["ade"], row["fde"] = r.details_human.get("ade"), r.details_human.get("fde")
        dc = r.details_collision or {}
        row["collision_type"] = str(dc.get("first_at_fault_type", ""))
        row["collision_target"] = str(dc.get("first_at_fault_target", ""))
        row["collision_flagged"] = dc.get("first_at_fault_object", "") in set(flagged)
        row["progress_mode"] = r.details_progress.get("mode") if r.details_progress else None
        row.update({f"plan_{k}": v for k, v in diag.items()})
        if inter is not None and r.error is None:
            from nursurp.planning.interaction import interaction_metrics, near_path
            if inter["near"] is None:   # GT ego 경로 기준이라 변형과 무관 → 한 번만
                inter["near"] = {t for t in targets if t in inter["tracks"]
                                 and near_path(inter["tracks"][t], r.gt_traj, near_radius)}
            row.update(interaction_metrics(r.planned_traj, inter["tracks"], inter["near"]))
            row["n_targets"], row["n_targets_near"] = len(targets), len(inter["near"])
            row["n_flag_hits"] = len(set(flagged) & inter["near"])
        rows.append(row)
    return rows
