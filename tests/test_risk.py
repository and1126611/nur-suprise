import numpy as np
import pandas as pd
from nursurp.v2 import risk as RK
from nursurp.v2.clipfeat import EGO_L


def _scene(dx=20.0, ego_v=5.0, agent_v=0.0, n=40):
    E = np.zeros((n, 5)); E[:, 0] = ego_v * 0.1 * np.arange(n); E[:, 3] = ego_v
    a = pd.DataFrame({"track_id": "a", "frame": np.arange(n), "x": dx + agent_v * 0.1 * np.arange(n), "y": 0.0, "yaw": 0.0,
                      "vx": agent_v, "vy": 0.0, "length": 4.0, "width": 2.0, "agent_type": "vehicle"})
    return a, E


def test_gap_and_ttc_head_on_follow():
    a, E = _scene(dx=20.0, ego_v=5.0)
    gap, closing, vrel, lx = RK.pair_geometry(a, E)
    assert np.isclose(gap[0], 20 - 2 - EGO_L / 2, atol=1e-6)
    assert closing[0] > 4.9 and lx[0] > 0
    ttc = RK.ttc_box(a, E, gap, np.array([0]))
    assert abs(ttc[0] - gap[0] / 5.0) <= 0.1 + 1e-9


def test_no_conflict_is_inf_and_floor():
    a, E = _scene(dx=20.0, ego_v=5.0, agent_v=5.0)        # 같은 속도로 앞서감 → 안 겹침
    gap, *_ = RK.pair_geometry(a, E)
    ttc = RK.ttc_box(a, E, gap, np.array([0]))
    assert np.isinf(ttc[0])
    assert np.isclose(RK.rel_w2(gap[:1], ttc[:1])[0], np.exp(-gap[0] / 10) * 0.3)


def test_far_gap_is_continuous():
    a, E = _scene(dx=100.0)
    g1, *_ = RK.pair_geometry(a, E)
    a2, _ = _scene(dx=110.0)
    g2, *_ = RK.pair_geometry(a2, E)
    assert g2[0] - g1[0] > 9.9


def test_tier_inclusion():
    g = np.array([10, 4, 0.8, 0.3, 10, 10]); t = np.array([np.inf, np.inf, np.inf, np.inf, 2.0, 1.0])
    assert RK.tier(g, t).tolist() == [0, 1, 2, 3, 2, 3]
