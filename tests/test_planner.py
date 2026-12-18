"""5단계: 규칙 기반 플래너 동작."""
import numpy as np

from nursurp.planning.rule_planner import DT, STEPS, Obstacle, PlannerParams, plan

T = np.arange(STEPS) * DT
ROUTE = np.array([[0.0, 0.0], [300.0, 0.0]])
EGO = {"x": 0.0, "y": 0.0, "yaw": 0.0, "v": 10.0, "a": 0.0}


def _obs(x, y, vx=0.0, vy=0.0, flagged=False):
    return Obstacle(np.c_[x + vx * T, y + vy * T], np.array([vx, vy]), 4.5, 1.9, flagged)


def test_free_road_keeps_speed_and_follows_route():
    tr, info = plan(EGO, [], ROUTE, 10.0, PlannerParams())
    assert tr.shape == (STEPS, 3) and info["path_mode"] == "route"
    assert abs(tr[-1, 0] - 50.0) < 2.0 and np.abs(tr[:, 1]).max() < 1e-6


def test_stops_behind_stopped_leader():
    tr, _ = plan(EGO, [_obs(30.0, 0.0)], ROUTE, 10.0, PlannerParams())
    assert tr[-1, 0] < 30.0 - 4.7 and np.all(np.diff(tr[:, 0]) >= -1e-9)


def test_ignores_oncoming_and_adjacent():
    free, _ = plan(EGO, [], ROUTE, 10.0, PlannerParams())
    tr, _ = plan(EGO, [_obs(40.0, 0.0, vx=-10.0), _obs(20.0, 3.6)], ROUTE, 10.0, PlannerParams())
    assert np.allclose(tr, free)


def test_surprise_flag_more_cautious():
    lead = [_obs(25.0, 0.0, vx=6.0)]
    base, _ = plan(EGO, lead, ROUTE, 10.0, PlannerParams(), use_surprise=True)
    lead_f = [_obs(25.0, 0.0, vx=6.0, flagged=True)]
    sur, info = plan(EGO, lead_f, ROUTE, 10.0, PlannerParams(), use_surprise=True)
    off, _ = plan(EGO, lead_f, ROUTE, 10.0, PlannerParams(), use_surprise=False)
    assert info["slowed"] and sur[-1, 0] < base[-1, 0] - 1.0 and np.allclose(off, base)


def test_no_route_goes_straight():
    tr, info = plan({**EGO, "yaw": np.pi / 2}, [], None, 10.0, PlannerParams())
    assert info["path_mode"] == "straight_no_route" and abs(tr[-1, 0]) < 1e-6 and tr[-1, 1] > 45


def test_pass_slow_beside_flagged():
    beside = Obstacle(np.c_[np.full(STEPS, 25.0), np.full(STEPS, 2.5)], np.zeros(2), 0.8, 0.8, True, True)
    free, _ = plan(EGO, [], ROUTE, 10.0, PlannerParams())
    sl, info = plan(EGO, [beside], ROUTE, 10.0, PlannerParams())
    off = Obstacle(beside.xy, np.zeros(2), 0.8, 0.8, True, False)
    same, _ = plan(EGO, [off], ROUTE, 10.0, PlannerParams())
    assert info["pass_steps"] > 0 and sl[-1, 0] < free[-1, 0] - 3.0 and np.allclose(same, free)
    far = Obstacle(np.c_[np.full(STEPS, 25.0), np.full(STEPS, 8.0)], np.zeros(2), 0.8, 0.8, True, True)
    assert np.allclose(plan(EGO, [far], ROUTE, 10.0, PlannerParams())[0], free)


def _road(half_width):
    from shapely.geometry import box as sbox
    from shapely.prepared import prep
    return prep(sbox(-50, -half_width, 400, half_width))


def test_v2_equals_v1_without_statics():
    from nursurp.planning.rule_planner import plan_v2
    obs = [_obs(30.0, 0.0, vx=5.0)]
    a, _ = plan(EGO, obs, ROUTE, 10.0, PlannerParams())
    b, info = plan_v2(EGO, obs, [], ROUTE, 10.0, PlannerParams(), driveable=_road(8))
    assert np.allclose(a, b) and info["lat_offset"] == 0.0 and not info["lat_considered"]


def test_v2_nudges_around_cone():
    from nursurp.planning.rule_planner import plan_v2
    cones = [(25.0, 0.3, 0.4, 0.4, 0.0), (28.0, 0.3, 0.4, 0.4, 0.0), (31.0, 0.3, 0.4, 0.4, 0.0)]
    tr, info = plan_v2(EGO, [], cones, ROUTE, 10.0, PlannerParams(), driveable=_road(6))
    assert info["lat_considered"] and info["lat_offset"] < 0      # 콘이 왼쪽(+y)에 치우쳐 있어 오른쪽으로
    assert tr[-1, 0] > 40.0                                       # 멈추지 않고 지나간다
    # 지나가는 동안 콘과 겹치지 않음
    for cx, cy, *_ in cones:
        near = np.abs(tr[:, 0] - cx) < 3.0
        assert np.all(np.abs(tr[near, 1] - cy) > 1.09 + 0.2)


def test_v2_stops_when_no_room():
    from nursurp.planning.rule_planner import plan_v2
    wall = [(30.0, y, 0.4, 0.4, 0.0) for y in np.arange(-3.0, 3.01, 0.5)]
    tr, info = plan_v2(EGO, [], wall, ROUTE, 10.0, PlannerParams(), driveable=_road(2.5))
    assert tr[-1, 0] < 30.0 - 2.0 and info["lat_considered"]
