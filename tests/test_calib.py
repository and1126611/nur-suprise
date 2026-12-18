import numpy as np

from nursurp.v2 import calib as C


def _data(n=20000, temp=2.0, seed=0):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, 4)) * 1.5
    true = np.exp(z) / np.exp(z).sum(1, keepdims=True)
    y = np.array([rng.choice(4, p=p) for p in true])
    over = np.exp(z * temp) / np.exp(z * temp).sum(1, keepdims=True)  # 과신
    return true, over, y


def test_ece_and_slope():
    true, over, y = _data()
    assert C.ece_ovr(true, y, 0) < 0.02
    assert C.ece_ovr(over, y, 0) > C.ece_ovr(true, y, 0)
    assert 0.85 < C.calib_slope(true, y, 0) < 1.15
    assert C.calib_slope(over, y, 0) < 0.8


def test_vector_scaling_fixes_overconfidence():
    true, over, y = _data()
    vs = C.VectorScaling().fit(over[:10000], y[:10000])
    Q = vs.transform(over[10000:])
    assert C.nll(Q, y[10000:]) < C.nll(over[10000:], y[10000:]) - 0.01
    assert np.allclose(vs.w[:4], 0.5, atol=0.1)
