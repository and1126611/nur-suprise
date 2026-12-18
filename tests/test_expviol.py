import numpy as np
import pandas as pd

from nursurp.v2 import expviol as EV


def test_shapley_efficiency_and_symmetry():
    g = ["a", "b", "c"]
    rng = np.random.default_rng(0)
    base = {S: rng.normal(size=5) for S in EV.subsets(g)}
    sh = EV.shapley(base, g)
    tot = sum(sh.values())
    assert np.allclose(tot, base[("a", "b", "c")] - base[()])
    # 가산 게임: 값 = Σ_{x∈S} w_x → Shapley = w_x
    w = {"a": 1.0, "b": -2.0, "c": 0.5}
    add = {S: np.full(3, sum(w[x] for x in S)) for S in EV.subsets(g)}
    sh2 = EV.shapley(add, g)
    for k in g:
        assert np.allclose(sh2[k], w[k])


def test_joint_proba_uses_informative_cue():
    rng = np.random.default_rng(1)
    n = 4000
    y = rng.integers(0, 4, n)
    lp = np.log(np.full((n, 4), 0.25))
    cue = pd.DataFrame({"good": y + rng.normal(0, 0.3, n), "noise": rng.normal(size=n)})
    tr, te = slice(0, 3000), slice(3000, None)
    P0 = EV.joint_proba(lp[tr], y[tr], lp[te], None, None)
    P1 = EV.joint_proba(lp[tr], y[tr], lp[te], cue[["good"]].iloc[tr], cue[["good"]].iloc[te])
    Pn = EV.joint_proba(lp[tr], y[tr], lp[te], cue[["noise"]].iloc[tr], cue[["noise"]].iloc[te])
    assert EV.nll(P1, y[te]).mean() < EV.nll(P0, y[te]).mean() - 0.5
    assert abs(EV.nll(Pn, y[te]).mean() - EV.nll(P0, y[te]).mean()) < 0.05


def test_motion_mixture_and_abruptness():
    rng = np.random.default_rng(2)
    n = 3000
    v = rng.uniform(0, 10, n); a = rng.normal(0, 1, n); w = rng.normal(0, 0.1, n)
    lab = rng.integers(0, 2, n)
    Y = np.column_stack([0.5 * v + np.where(lab == 1, -1.0, 0.0), rng.normal(0, 0.1, n)]) + rng.normal(0, 0.1, (n, 2))
    X = EV.design(v, a, w)
    M = EV.fit_motion(X, Y, lab, k=2)
    W_right = np.eye(2)[lab]; W_wrong = np.eye(2)[1 - lab]
    assert EV.surprise_t(X, Y, W_right, M).mean() < EV.surprise_t(X, Y, W_wrong, M).mean() - 5
    assert EV.abruptness(np.array([0, 0, 3.0, 0])) == 1.0
    assert abs(EV.abruptness(np.ones(4)) - 0.25) < 1e-9
    assert EV.abruptness(np.zeros(3)) == 0.0


def test_cramers_v():
    rng = np.random.default_rng(3)
    a = rng.integers(0, 3, 5000)
    assert EV.cramers_v(a, rng.integers(0, 4, 5000)) < 0.05
    assert EV.cramers_v(a, a) > 0.99
