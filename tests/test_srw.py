import numpy as np
import pandas as pd

from nursurp.v2 import srw


def _toy(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({
        "type": rng.choice(["vehicle", "pedestrian"], n),
        "ctx_lvl": rng.choice(["L0", "L1", "T0"], n),
        "cue_lvl": rng.choice(["L0", "L1", "T1"], n),
        "risk": rng.choice(["R1", "R10"], n),
        "log_name": rng.choice([f"log{i}" for i in range(20)], n),
    })
    eta = -2 + 1.0 * (d.cue_lvl == "T1") + 1.5 * (d.risk == "R1")
    d["y_pois"] = rng.poisson(np.exp(eta))
    d["y_gam"] = rng.gamma(2.0, np.exp(eta) / 2.0)
    return d


def test_axis_level():
    q = pd.Series([0.1, 0.85, 0.97, 0.99])
    cl = pd.Series([np.nan, np.nan, 2, 3])
    assert srw.axis_level(q, cl, [0.8, 0.95]).tolist() == ["L0", "L1", "T2", "T3"]
    assert srw.coarse_level(q, [0.8, 0.95]).tolist() == ["L0", "L1", "L2", "L2"]


def test_design_unseen_category_is_zero_and_scaled():
    d = _toy(200)
    des = srw.Design(0.3).fit(d)
    X = des.transform(d)
    # 주효과 4개 = 1, 상호작용 3개 = 0.3
    assert np.allclose(np.asarray(X.sum(1)).ravel(), 4 + 3 * 0.3)
    e = d.iloc[:1].assign(risk="R99")
    s = np.asarray(des.transform(e).sum(1)).ravel()[0]
    assert np.isclose(s, 3 + 1 * 0.3)  # risk 주효과·risk 상호작용 2개 빠짐


def test_unit_deviance_zero_at_truth():
    y = np.array([0.0, 1.0, 3.0])
    assert np.allclose(srw.unit_deviance(y, np.clip(y, 1e-9, None), "poisson"), 0, atol=1e-6)
    y = np.array([0.5, 2.0])
    assert np.allclose(srw.unit_deviance(y, y, "gamma"), 0)


def test_fit_recovers_effects():
    d = _toy()
    for y, fam in [("y_pois", "poisson"), ("y_gam", "gamma")]:
        des, m = srw.fit_head(d, y, fam, 1e-4, 0.3)
        mu = srw.predict(des, m, d)
        hi = mu[(d.cue_lvl == "T1") & (d.risk == "R1")].mean()
        lo = mu[(d.cue_lvl == "L0") & (d.risk == "R10")].mean()
        assert 8 < hi / lo < 18  # 진짜 배율 e^2.5 ≈ 12


def test_combo_weights():
    d = _toy()
    des, m = srw.fit_head(d, "y_pois", "poisson", 1e-4, 0.3)
    mu = srw.predict(des, m, d)
    a = srw.combo_table(d, mu, "absolute")
    c = srw.combo_table(d, mu, "conditional")
    # 조건부: 같은 위험 영역 안에서는 단서 효과만 남음 (위험 효과 제거)
    r1 = c[(c.cue_lvl == "T1") & (c.risk == "R1")].weight.mean()
    r10 = c[(c.cue_lvl == "T1") & (c.risk == "R10")].weight.mean()
    assert abs(r1 - r10) < 0.3 and r1 > 1.5
    assert a[a.risk == "R1"].weight.mean() > 2 * a[a.risk == "R10"].weight.mean()
    w = srw.sample_weights(d, mu, "absolute", cap=2.0)
    assert np.isclose(w.mean(), 1) and w.max() <= 2.0 / (np.minimum(mu / mu.mean(), 2.0).mean()) + 1e-9


def test_v4_errors_uniform_weights_equal():
    rng = np.random.default_rng(1)
    n = 600
    d = pd.DataFrame({c: rng.normal(size=n) for c in srw.V4_FEATS}).assign(type=rng.choice(["vehicle", "pedestrian"], n))
    d["fut_dx"] = 3 * d.h_v + rng.normal(scale=0.1, size=n)
    d["fut_dy"] = d.h_yawrate + rng.normal(scale=0.1, size=n)
    S, C = d.iloc[:400], d.iloc[400:]
    eu, ew = srw.v4_errors(S, C, np.ones(len(S)))
    assert np.allclose(eu, ew) and eu.mean() < 0.3
