"""상호작용 지표와 무작위 대조 표시."""
import math
from types import SimpleNamespace

import numpy as np
import pandas as pd

from nursurp.planning.flags import clip_flags
from nursurp.planning.interaction import EGO_L, EGO_REAR, interaction_metrics, near_path, ttc

N = 51


def _traj(v=10.0):
    t = np.arange(N) * 0.1
    return np.c_[v * t, np.zeros(N), np.zeros(N)]


def _track(x0, vx, y=0.0, l=4.5, w=1.9):
    t = np.arange(N) * 0.1
    return [(x0 + vx * ti, y, l, w, 0.0, vx, 0.0) for ti in t]


def test_ttc_basic():
    assert ttc(10.0, np.array([15.0, 0.0]), np.array([-5.0, 0.0])) == 2.0
    assert ttc(10.0, np.array([15.0, 0.0]), np.array([5.0, 0.0])) == 10.0
    assert ttc(0.0, np.array([1.0, 0.0]), np.array([0.0, 0.0])) == 0.0


def test_metrics_stopped_leader():
    # 정지한 객체가 앞 40 m 에 있고 ego 는 10 m/s 로 직진 → 간격이 줄고 TTC 가 짧아진다
    tracks = {"a": _track(40.0, 0.0)}
    m = interaction_metrics(_traj(10.0), tracks, {"a"})
    front0 = 40.0 - 4.5 / 2 - (EGO_L - EGO_REAR)
    assert abs(m["min_gap"] - (front0 - 50.0)) < 0.2 or m["min_gap"] == 0.0
    assert m["min_ttc"] < 2.0 and m["tet"] > 0 and abs(m["progress"] - 50.0) < 1e-6


def test_metrics_non_target_ignored_and_rear():
    tracks = {"a": _track(40.0, 10.0), "b": _track(-15.0, 10.0)}
    m = interaction_metrics(_traj(10.0), tracks, {"a"})
    assert m["min_ttc"] == 10.0 and m["tet"] == 0.0
    assert 10.0 < m["rear_gap"] < 15.0


def test_near_path():
    gt = _traj(10.0)
    assert near_path(_track(5.0, 10.0, y=3.0), gt, 10.0)
    assert not near_path(_track(5.0, 10.0, y=30.0), gt, 10.0)


def test_matched_random_counts():
    kf = pd.DataFrame({
        "clip_token": ["c"] * 8, "kind": ["retro"] * 4 + ["now"] * 4,
        "agent_type": ["vehicle", "vehicle", "pedestrian", "pedestrian"] * 2,
        "track_id": ["v1", "v2", "p1", "p2"] * 2,
        "nll_cue": [2.0, 0.1, 2.0, 0.1, np.nan, np.nan, np.nan, np.nan],
        "nll_prior": [0.1] * 8, "js": [0.0] * 8})
    thr = {(at, m): 1.0 for at in ("vehicle", "pedestrian") for m in ("nll_cue", "nll_prior", "js")}
    fl = clip_flags(kf, thr, {"sur_cue": ("nll_cue", ["vehicle", "pedestrian"])}, matched_random=True)["c"]
    assert fl["sur_cue"] == {"v1", "p1"}
    r = fl["rand_sur_cue"]
    assert len(r) == 2 and len(r & {"v1", "v2"}) == 1 and len(r & {"p1", "p2"}) == 1
