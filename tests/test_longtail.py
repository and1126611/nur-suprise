import numpy as np
import pandas as pd
from nursurp.v2 import longtail as LT


def _frame(n=600, seed=0):
    r = np.random.default_rng(seed)
    d = pd.DataFrame({f"pp_{k}": v for k, v in enumerate(r.dirichlet(np.ones(4), n).T)})
    for pre in ["pc", "pj", "pl"]:
        P = r.dirichlet(np.ones(4), n)
        for k in range(4):
            d[f"{pre}_{k}"] = P[:, k]
    d["label"] = r.integers(0, 4, n)
    d["agent_type"] = np.where(np.arange(n) % 2, "vehicle", "pedestrian")
    d["model_fold"] = np.arange(n) % 3
    return d


def test_joint_features_shape():
    d = _frame(10)
    assert LT.joint_features(d).shape == (10, 24)
    assert LT.joint_features(d, interact=False).shape == (10, 8)


def test_joint_oof_is_distribution():
    J = LT.joint_oof(_frame(300), "model_fold", 1.0)
    for pre in ["pj", "pl"]:
        P = J[[f"{pre}_{k}" for k in range(4)]].to_numpy()
        assert np.allclose(P.sum(1), 1) and (P > 0).all()


def test_axes_quantiles_and_iota():
    d = _frame()
    o = LT.axes_table(d)
    for a in LT.AXES:
        assert o[f"{a}_q"].between(0, 1).all() and o[f"on_{a}_q"].between(0, 1).all()
    y = d.label.to_numpy()
    assert np.allclose(o.iota, LT.nll(LT._P(d, "pj"), y) - LT.nll(LT._P(d, "pl"), y))


def test_tail_dependence():
    r = np.random.default_rng(1)
    x = r.random(20000)
    assert abs(LT.tail_dependence(x, r.random(20000), 0.1) - 1) < 0.15   # 독립이면 약 1
    assert np.isclose(LT.tail_dependence(x, x, 0.1), 10, rtol=0.02)      # 완전 의존이면 1/q


def test_base_regions_merge_small():
    d = _frame(4000)
    d["ctx_q"] = d.groupby("agent_type").pp_0.rank(pct=True)
    reg = LT.base_regions(d, "ctx", [0.95, 0.99], 30)
    tail = d.ctx_q >= 0.95
    assert reg[tail].notna().all() and reg[~tail].isna().all()
    n = reg.value_counts()
    assert (n[~n.index.str.startswith("L*")] >= 30).all()
