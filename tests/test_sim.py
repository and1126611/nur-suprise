"""미니 폐루프 시뮬레이터 (reports/miniloop_plan.md Day 1 점검)."""
import glob
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nursurp.io.loader import Clip, MapData
from nursurp.sim.agents import AgentParams
from nursurp.sim.loop import SimParams, clip_metrics, rollout
from nursurp.sim.observe import ego_state_like, observation_clip
from nursurp.sim.world import World, build_tracks

F, K = 200, 0


def _toy_world(ego_xy_fn, agent_v=5.0):
    """차량 하나가 y=0 을 따라 +x 로 agent_v m/s. ego 는 ego_xy_fn(frame) → (x, y, yaw) 로그를 따른다."""
    t = np.arange(F) * 0.1
    agents = pd.DataFrame({"frame": np.arange(F), "track_id": "car", "agent_type": "vehicle",
                           "x": agent_v * t, "y": 0.0, "yaw": 0.0, "vx": agent_v, "vy": 0.0,
                           "length": 4.5, "width": 2.0, "blinker": "unknown"})
    eg = np.array([ego_xy_fn(f) for f in range(F)])
    ego = pd.DataFrame({"frame": np.arange(F), "x": eg[:, 0], "y": eg[:, 1], "yaw": eg[:, 2], "vx": 0.0, "vy": 0.0})
    clip = Clip(token="toy", path="toy", location="las vegas", log_name="toy", scenario_type="", hz=10.0,
                timestamps_us=(t * 1e6).astype(np.int64), agents=agents, ego=ego,
                tl=pd.DataFrame(columns=["frame", "lane_id", "status"]), map=MapData(), reasoning={})
    return World(clip=clip, key=K, n_steps=F - 1, tracks=build_tracks(clip), statics=[], missions=[None] * F,
                 ego_log=eg, ego_state0=ego_state_like(*eg[0], 0.0, 0.0))


def _ego_blocks_then_leaves(f):
    """ego 가 x=30 에 서 있다가 6 초부터 +y 로 2 m/s 비켜난다."""
    y = 0.0 if f < 60 else 2.0 * (f - 60) * 0.1
    return (30.0, min(y, 6.0), math.pi / 2 if f >= 60 else 0.0)


def test_replay_agents_collide_reactive_agent_stops_and_resumes():
    w = _toy_world(_ego_blocks_then_leaves)
    rep = rollout(w, None, SimParams(ego_mode="replay", agents=AgentParams(mode="replay")))
    assert clip_metrics(rep)["collision"]
    ro = rollout(w, None, SimParams(ego_mode="replay", agents=AgentParams(mode="reactive")))
    m = clip_metrics(ro)
    assert not m["collision"] and m["min_gap"] > 0.3
    st = ro["agents"].st["car"]
    assert st.delayed and st.react_steps > 0
    end = ro["hist"].frames[K + w.n_steps]["agents"]["car"]
    assert end[0] > 40.0                   # ego 가 비킨 뒤 다시 출발해 ego 자리를 지나감
    assert m["max_agent_delay_s"] > 0.5    # 시간이 밀림


def test_unblocked_reactive_equals_replay():
    w = _toy_world(lambda f: (30.0, 20.0, 0.0))    # ego 가 경로 밖
    a = rollout(w, None, SimParams(ego_mode="replay", agents=AgentParams(mode="replay")))
    b = rollout(w, None, SimParams(ego_mode="replay", agents=AgentParams(mode="reactive")))
    for f in (10, 100, 199):
        assert np.allclose(a["hist"].frames[f]["agents"]["car"][:5], b["hist"].frames[f]["agents"]["car"][:5])


def test_observation_has_no_future_and_planner_sees_sim_ego():
    w = _toy_world(lambda f: (30.0, 20.0, 0.0))
    seen = []

    def policy(view, es, f, nav, statics):
        seen.append((f, int(view.agents["frame"].max()), int(view.ego["frame"].max()), len(view.timestamps_us)))
        x, y, yaw = es.pose["x"], es.pose["y"], es.pose["yaw"]
        return np.c_[x + np.arange(51) * 0.1, np.full(51, y), np.full(51, yaw)]   # 1 m/s 직진

    ro = rollout(w, policy, SimParams(agents=AgentParams(mode="replay")))
    assert all(fa <= f and fe <= f and n == f + 1 for f, fa, fe, n in seen)
    v = observation_clip(ro["hist"], 50)
    assert abs(v.ego[v.ego.frame == 50].x.iloc[0] - 35.0) < 1e-6     # 로그(30)가 아니라 시뮬레이션 ego


# ───────────── 실제 클립 (slow: data/raw 필요) ─────────────

def _real_clip():
    ms = sorted(glob.glob("data/raw/nureasoning/data/train/**/metadata.json", recursive=True))
    if not ms:
        pytest.skip("data/raw 없음")
    return str(Path(ms[5]).parent)


@pytest.mark.slow
def test_replay_ego_matches_log_and_devkit():
    from nursurp.io.loader import load_clip
    from nursurp.sim.observe import online_samples
    from nursurp.sim.score_nps import nps_of_traj, nps_scores
    from nursurp.sim.world import load_world
    from nursurp.utils.cfg import load_config
    cfg = load_config()
    d = _real_clip()
    w = load_world(d, cfg)
    ro = rollout(w, None, SimParams(ego_mode="replay", agents=AgentParams(mode="replay")))
    m = clip_metrics(ro)
    assert m["max_log_dev"] == 0.0 and m["n_agents_reacted"] == 0
    gt = nps_of_traj(d, None)
    a, b = nps_scores(ro, "log"), nps_scores(ro, "sim")
    for k in ("s_collision", "s_driveable", "s_progress", "s_human", "planning_score"):
        assert abs(a[f"nps_log_{k}"] - gt[k]) < 1e-6 and abs(b[f"nps_sim_{k}"] - a[f"nps_log_{k}"]) < 1e-9
    f = w.key + 30
    view = observation_clip(ro["hist"], f, replay_ego=True)
    ref = load_clip(d, cfg["schema"], with_reasoning=False, max_frame=f)
    key = ["frame", "track_id"]
    va, ra = view.agents.sort_values(key).reset_index(drop=True), ref.agents.sort_values(key).reset_index(drop=True)
    pd.testing.assert_frame_equal(va[ra.columns], ra, check_dtype=False)
    s1, s2 = online_samples(view, cfg, f), online_samples(ref, cfg, f)
    assert len(s1) == len(s2) > 0
    pd.testing.assert_frame_equal(s1.sort_values(["track_id"]).reset_index(drop=True),
                                  s2.sort_values(["track_id"]).reset_index(drop=True), check_dtype=False)


def test_flag_rules_hold_and_matched_random():
    from nursurp.sim.surprise import Hold, matched_random, raw_flags
    sc = pd.DataFrame({
        "kind": ["retro", "retro", "retro", "now", "now", "now", "now", "now"],
        "agent_type": ["vehicle", "vehicle", "pedestrian", "vehicle", "vehicle", "vehicle", "pedestrian", "pedestrian"],
        "track_id": ["a", "b", "p", "a", "b", "c", "p", "q"],
        "nll_cue": [2.0, 0.5, 1.0, np.nan, np.nan, np.nan, np.nan, np.nan],
        "js": [np.nan] * 3 + [0.1, 0.5, 0.1, 0.9, 0.1]})
    thr = {("vehicle", "nll_cue"): 1.0, ("pedestrian", "nll_cue"): 0.3, ("vehicle", "js"): 0.2, ("pedestrian", "js"): 0.2}
    assert raw_flags(sc, thr, "cue") == {"a", "p"}          # retro 행만, 유형별 임계값
    assert raw_flags(sc, thr, "js") == {"b", "p"}           # now 행만
    r1 = matched_random(sc, {"a", "p"}, "tok", 100, "cue")
    assert len(r1 & {"a", "b", "c"}) == 1 and len(r1 & {"p", "q"}) == 1     # 유형별 같은 수
    assert r1 == matched_random(sc, {"a", "p"}, "tok", 100, "cue")           # 같은 seed → 같은 결과
    h = Hold(20)
    assert h.update(100, {"a"}) == {"a"} and h.update(115, set()) == {"a"} and h.update(121, set()) == set()
