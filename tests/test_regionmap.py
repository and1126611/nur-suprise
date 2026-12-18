import numpy as np
import pandas as pd

from nursurp.v2 import regionmap as RM


def _toy(n=12000, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"zone": rng.choice(["a", "b", "c"], n), "v": rng.uniform(0, 10, n), "log": rng.choice([f"l{i}" for i in range(30)], n)})
    d["s"] = (d.zone == "c") * 2.0 + (d.v > 5) * 1.0 + rng.normal(scale=0.2, size=n)
    return d


def test_tree_regions_rules_and_order():
    d = _toy()
    enc = RM.Encoder(["zone"], ["v"]).fit(d)
    X = enc.transform(d)
    m = RM.TreeRegions(max_leaves=4, min_leaf=500).fit(X, d.s.to_numpy(), enc.names)
    reg = m.predict(X)
    assert set(reg) == {0, 1, 2, 3}
    means = pd.Series(d.s).groupby(reg).mean()
    assert means.is_monotonic_increasing
    rules = m.rules()
    assert any("zone=c" in r for r in rules.values()) and any("v>" in r or "v≤" in r for r in rules.values())
    assert RM.r2(d.s.to_numpy(), reg) > 0.9


def test_quantile_and_stability_and_separation():
    d = _toy()
    s = d.s.to_numpy()
    q = RM.QuantileRegions(6).fit(None, s)
    reg = q.predict_score(s)
    assert np.bincount(reg).min() > 1500
    ari, sd = RM.stability(reg, reg, reg)
    assert ari == 1 and sd == 0
    enc = RM.Encoder(["zone"], ["v"]).fit(d)
    t = RM.TreeRegions(max_leaves=4, min_leaf=500).fit(enc.transform(d), s, enc.names)
    sep = RM.separation(s, t.predict(enc.transform(d)), d.log.to_numpy(), n_boot=20)
    assert (sep.lo > 0).all()
    # 같은 분포를 둘로 나누면 분리 안 됨
    fake = np.where(np.random.default_rng(1).random(len(d)) < 0.5, 0, 1)
    sep2 = RM.separation(np.random.default_rng(2).normal(size=len(d)), fake, d.log.to_numpy(), n_boot=20)
    assert not (sep2.lo > 0).all()
