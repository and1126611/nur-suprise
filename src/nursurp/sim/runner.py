"""미니 폐루프 클립 실행기 (개발 17_miniloop_dev.py 와 확인 18_miniloop_confirm.py 가 같이 쓴다)."""
from __future__ import annotations

import time

import numpy as np

from nursurp.utils.cfg import load_config

CONFIG = "configs/miniloop.yaml"


_SCORING = {}


def _scoring(cfg):
    if "v" not in _SCORING:
        from nursurp.sim.surprise import load_scoring
        _SCORING["v"] = load_scoring(cfg)
    return _SCORING["v"]


def clip_targets(clip_dir, cfg, w, thr, models, near_m: float = 10.0) -> set:
    """채점용 대상: key frame 에서 예측해 (K, K+3초] 의 실제 행동이 단서 모델에 놀라웠던 객체(nll_cue ≥ 임계값) 중
    로그 ego 의 10 초 경로에서 near_m 안에 들어온 객체. eval2 의 대상 정의와 같고, 변형과 무관하다."""
    from nursurp.online.keyframe import future_samples, score_keyframe
    fut = future_samples((clip_dir, cfg, w.key))
    if not len(fut):
        return set()
    fut = score_keyframe(fut, models)
    t = np.array([thr[(at, "nll_cue")] for at in fut["agent_type"]], float)
    tg = set(fut.loc[fut["nll_cue"].to_numpy(float) >= t, "track_id"])
    K, n = w.key, w.n_steps
    lg = w.ego_log[K:K + n + 1]
    out = set()
    for tid in tg:
        tr = w.tracks.get(tid)
        if tr is None:
            continue
        fr = np.arange(max(K, tr.f_lo), min(K + n, tr.f_hi) + 1)
        if len(fr) and np.nanmin(np.hypot(tr.x[fr] - lg[fr - K, 0], tr.y[fr] - lg[fr - K, 1])) <= near_m:
            out.add(tid)
    return out


def m3_events(m: dict, flag_log: list, lookback: int = 20) -> list:
    """V0 의 근접 사건마다 사건 전 2초 안에 그 객체가 Surprise·무작위로 표시돼 있었나."""
    out = []
    for tid, fe in m["events"].items():
        win = [r for r in flag_log if fe - lookback <= r["frame"] <= fe]
        out.append({"track_id": tid, "frame": fe, "hit_sur": any(tid in r["sur"] for r in win),
                    "hit_rand": any(tid in r["rand"] for r in win), "target": False})
    return out


def run_clip(args):
    clip_dir, variants, modes = args
    from nursurp.sim.agents import AgentParams
    from nursurp.sim.loop import SimParams, clip_metrics, rollout
    from nursurp.sim.score_nps import nps_scores
    from nursurp.sim.surprise import VariantPolicy
    from nursurp.sim.world import load_world
    cfg = load_config(CONFIG)
    mc = cfg["miniloop"]
    thr, models = _scoring(cfg)
    w = load_world(clip_dir, cfg, key=int(mc["key_frame"]), horizon_s=float(mc["horizon_s"]))
    targets = clip_targets(clip_dir, cfg, w, thr, models)
    rows, cols, evs = [], [], []
    for var in variants:
        for mode in modes:
            t0 = time.perf_counter()
            pol = VariantPolicy(var, cfg, thr, models, w.clip.token, cfg["planning"].get("params") or None)
            akw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in mc["agents"].items()}
            if mode == "reactive_veh":      # 민감도: nuPlan 처럼 보행자는 반응하지 않음
                akw["react_types"] = ("vehicle",)
            ap = AgentParams(mode="replay" if mode == "replay" else "reactive", **akw)
            ro = rollout(w, pol, SimParams(replan_every=int(mc["replan_every"]), agents=ap))
            m = clip_metrics(ro, targets)
            tag = {"clip_token": m["clip_token"], "variant": var, "agent_mode": mode}
            for c in m.pop("collisions"):
                cols.append({**c, **tag})
            events = m.pop("events")
            if var == "V0":
                for e in m3_events({"events": events}, pol.flag_log):
                    evs.append({**e, "target": e["track_id"] in targets, **tag})
            m.update(nps_scores(ro, "log"))
            m.update(nps_scores(ro, "sim"))
            m.update({"variant": var, "agent_mode": mode, "clip_dir": clip_dir,
                      "n_flag_replans": sum(1 for r in pol.flag_log if r["used"]),
                      "mean_n_used": float(np.mean([len(r["used"]) for r in pol.flag_log])) if pol.flag_log else 0.0,
                      "t_total_s": time.perf_counter() - t0})
            rows.append(m)
    return rows, cols, evs
