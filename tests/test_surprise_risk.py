import numpy as np
import pandas as pd
from nursurp.v2 import surprise_risk as SR

P = {"cell_q": 0.9, "sigma_m": 10, "tau_s": 3, "high_gap_m": 5, "high_ttc_s": 3}


def _frame(n=200, seed=0):
    r = np.random.default_rng(seed)
    pp = r.dirichlet(np.ones(4), n)
    pc = r.dirichlet(np.ones(4), n)
    d = pd.DataFrame({f"pp_{k}": pp[:, k] for k in range(4)} | {f"pc_{k}": pc[:, k] for k in range(4)})
    d["label"] = r.integers(0, 4, n)
    d["agent_type"] = np.where(np.arange(n) % 2, "vehicle", "pedestrian")
    d["gap_now"] = r.uniform(0, 40, n)
    d["ttc_now"] = r.uniform(0.5, 20, n)
    d["gap_w"] = d.gap_now - 1
    d["ttc_w"] = d.ttc_now
    d["e1C_obj"] = r.integers(0, 2, n)
    return d


def test_terms_values():
    d = _frame(3)
    d.loc[0, [f"pp_{k}" for k in range(4)]] = [0.25] * 4
    d.loc[0, [f"pc_{k}" for k in range(4)]] = [0.25] * 4
    d.loc[0, "label"] = 2
    t = SR.surprise_terms(d)
    assert np.isclose(t.retro_ctx_raw[0], np.log(4))
    assert np.isclose(t.online_cue_raw[0], np.log(4))      # 균등 분포 엔트로피
    assert np.isclose(t.online_ctx_raw[0], 0, atol=1e-9)   # 같은 분포 KL = 0
    assert np.isclose(t.js_raw[0], 0, atol=1e-9)
    assert (t.js_raw <= np.log(2) + 1e-9).all()


def test_missing_label_gives_nan_retro():
    d = _frame(4).astype({"label": "float"})
    d.loc[1, "label"] = np.nan
    t = SR.surprise_terms(d)
    assert np.isnan(t.retro_cue_raw[1]) and not np.isnan(t.online_cue_raw[1])


def test_cells_follow_quantile():
    d = _frame(400)
    S = SR.build(d, P)
    for mode in ["retro", "online"]:
        hc, hu = S[f"{mode}_ctx"] >= 0.9, S[f"{mode}_cue"] >= 0.9
        assert ((S[f"{mode}_cell"] == "롱테일") == (hc & hu)).all()
        assert ((S[f"{mode}_cell"] == "맥락 위반") == (hc & ~hu)).all()
        assert ((S[f"{mode}_cell"] == "단서 위반") == (~hc & hu)).all()
        assert np.allclose(S[f"{mode}_sum"], (S[f"{mode}_ctx"] + S[f"{mode}_cue"]) / 2)
        assert np.allclose(S[f"{mode}_diff"], S[f"{mode}_ctx"] - S[f"{mode}_cue"])


def test_risk_independent_of_probs():
    d = _frame(100)
    a = SR.risk_terms(d, 10, 3, 5, 3)
    d2 = d.copy()
    d2[[f"pc_{k}" for k in range(4)]] = 0.25
    d2[[f"pp_{k}" for k in range(4)]] = 0.25
    b = SR.risk_terms(d2, 10, 3, 5, 3)
    pd.testing.assert_frame_equal(a, b)
    assert ((a.rel_w > 0) & (a.rel_w <= 1)).all()


def test_surprise_independent_of_risk():
    d = _frame(100)
    d2 = d.copy()
    d2["gap_now"], d2["ttc_now"] = 1.0, 0.5
    cols = [c for c in SR.build(d, P).columns if c.startswith(("retro_", "online_"))]
    pd.testing.assert_frame_equal(SR.build(d, P)[cols], SR.build(d2, P)[cols])
