"""Day 2: 맥락 특징 누수 방지, fold, 사전확률 테이블."""
import numpy as np
import pandas as pd
import pytest

from nursurp.context.features import BACKOFF, CTX_COLS, pedestrian_context, vehicle_context
from nursurp.crossfit import crossfit
from nursurp.folds import assign_folds, split_groups
from nursurp.prior.table import PriorTable


def test_context_columns_whitelist(samples_df):
    ctx = [c for c in samples_df.columns if c.startswith("ctx_")]
    allowed = {f"ctx_{c}" for cols in CTX_COLS.values() for c in cols}
    assert set(ctx) <= allowed
    banned = ("speed", "vel", "acc", "yaw_rate", "v0", "jerk")
    assert not any(b in c for c in ctx for b in banned)
    for at, levels in BACKOFF.items():
        assert levels[-1] == [] and all(set(l) <= set(CTX_COLS[at]) for l in levels)


def test_context_ignores_velocity(map_fixture, cfg):
    """맥락 함수는 속도 인자를 받지 않는다 → 같은 위치·방위면 같은 결과."""
    cc = cfg["context"]
    tl = {"C_S0": "red"}
    a = vehicle_context(map_fixture, 80.0, 0.0, 0.0, tl, cc)
    b = vehicle_context(map_fixture, 80.0, 0.0, 0.0, tl, cc)
    assert a == b
    assert a["v_zone"] == "approach" and a["tl_state"] == "red" and a["adj_lanes"] == "left"
    assert a["lane_turn"] == "opt_LR" and a["stop_dist"] == "10-30"
    p = pedestrian_context(map_fixture, 42.0, 1.0, {}, 0, cc)
    assert p["p_zone"] == "on_xwalk"
    assert pedestrian_context(map_fixture, 0.0, 1.0, {}, 0, cc)["p_zone"] == "on_road"
    assert pedestrian_context(map_fixture, 0.0, -3.0, {}, 0, cc)["p_zone"] == "curb"


def test_fold_groups_disjoint(samples_df):
    f = samples_df.groupby("log_name")["fold"].nunique()
    assert (f == 1).all()
    g = pd.Series(["a", "a", "b", "c", "c", "d"])
    m = split_groups(g, 0.5, 0)
    assert m.groupby(g).nunique().eq(1).all()


def _toy(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    ctx = pd.DataFrame({"z": rng.choice(["a", "b", "c"], n), "w": rng.choice(["x", "y"], n)})
    p = {"a": [0.8, 0.1, 0.1], "b": [0.1, 0.8, 0.1], "c": [0.3, 0.3, 0.4]}
    y = np.array([rng.choice(3, p=p[z]) for z in ctx["z"]])
    return ctx, y


def test_prior_rows_sum_to_one():
    ctx, y = _toy()
    m = PriorTable([["z", "w"], ["z"], []], 3, beta=10, n_min=5).fit(ctx, y)
    P = m.predict_proba(ctx)
    assert np.allclose(P.sum(1), 1, atol=1e-6) and (P > 0).all()


def test_prior_unseen_key_returns_parent():
    ctx, y = _toy()
    m = PriorTable([["z", "w"], ["z"], []], 3, beta=10, n_min=5).fit(ctx, y)
    new = pd.DataFrame({"z": ["a", "zz"], "w": ["never", "never"]})
    P = m.predict_proba(new)
    za = m.predict_proba(pd.DataFrame({"z": ["a"], "w": ["__"]}))
    assert np.allclose(P[0], za[0])                 # (a, never) → z=a 수준
    assert np.allclose(P[1], m.marginal)            # 완전히 새 키 → marginal
    assert m.backoff_level(new).tolist() == [1, 2]


def test_prior_sparse_cell_shrinks_to_parent():
    ctx, y = _toy()
    ctx = pd.concat([ctx, pd.DataFrame({"z": ["a"] * 3, "w": ["rare"] * 3})], ignore_index=True)
    y = np.concatenate([y, [2, 2, 2]])
    parent = PriorTable([["z"], []], 3, beta=10, n_min=5).fit(ctx, y).predict_proba(pd.DataFrame({"z": ["a"]}))[0]
    m = PriorTable([["z", "w"], ["z"], []], 3, beta=10, n_min=5).fit(ctx, y)
    p_rare = m.predict_proba(pd.DataFrame({"z": ["a"], "w": ["rare"]}))[0]
    assert np.allclose(p_rare, parent)              # n=3 < n_min → 부모 그대로
    m0 = PriorTable([["z", "w"], ["z"], []], 3, beta=10, n_min=0).fit(ctx, y)
    p0 = m0.predict_proba(pd.DataFrame({"z": ["a"], "w": ["rare"]}))[0]
    assert parent[2] < p0[2] < 1.0                  # n_min=0 → 부모 쪽으로 축소된 갱신


def test_assign_folds_balanced():
    g = pd.Series(np.repeat([f"log{i}" for i in range(20)], 10))
    f = assign_folds(g, 5, 0)
    assert f.value_counts().max() - f.value_counts().min() <= 10


def test_prior_nll_below_marginal(samples_df, cfg):
    _, _, rep = crossfit(samples_df, {**cfg, "cv": {**cfg["cv"], "n_folds": 3},
                                      "prior": {**cfg["prior"], "beta_grid": [10], "n_min_grid": [5]}},
                         models=("prior",), verbose=False)
    for at, info in rep.items():
        assert info["nll_prior"] < info["nll_marginal"], at


def test_assign_folds_holdout():
    import pandas as pd
    from nursurp.folds import assign_folds_holdout
    g = pd.Series(["a", "a", "b", "c", "d", "e", "e"])
    sp = pd.Series(["train", "train", "train", "validation", "train", "validation", "validation"])
    f = assign_folds_holdout(g, sp, 2, 0, "validation")
    assert (f[sp == "validation"] == -1).all() and (f[sp == "train"] >= 0).all()
    assert f.groupby(g).nunique().max() == 1                       # 같은 로그는 같은 fold
    assert (assign_folds_holdout(g, sp, 2, 0, None) >= 0).all()    # holdout 끔 → 이전 방식
    assert (assign_folds_holdout(g, pd.Series(["validation"] * 7), 2, 0, "validation") >= 0).all()  # 전부 holdout
    sp2 = sp.copy(); sp2[3] = "train"; g2 = g.copy(); g2[3] = "e"                # 로그 e 가 train·validation 에 걸침
    f2 = assign_folds_holdout(g2, sp2, 2, 0, "validation")
    assert f2[3] == -1                                             # validation 과 같은 로그면 train 행도 holdout


def test_crossfit_holdout_not_used_for_training(samples_df, cfg):
    """fold=-1 행은 예측만 받고, 학습 fold 의 예측·H1 배열에는 영향을 주지 않는다."""
    import numpy as np
    c = {**cfg, "cv": {**cfg["cv"], "n_folds": 2}, "prior": {**cfg["prior"], "beta_grid": [10], "n_min_grid": [5]}}
    logs = sorted(samples_df["log_name"].unique())
    s = samples_df.copy()
    s.loc[s["log_name"].isin(logs[:6]), "fold"] = -1
    pr_h, _, rep_h = crossfit(s, c, models=("prior",), verbose=False)
    pr_t, _, rep_t = crossfit(s[s["fold"] >= 0], c, models=("prior",), verbose=False)
    pc = [k for k in pr_h.columns if k.startswith("p_")]
    a = pr_h[pr_h["model_fold"] >= 0].set_index("sample_id").sort_index()[pc]
    b = pr_t.set_index("sample_id").sort_index()[pc]
    assert np.allclose(a.to_numpy(), b.to_numpy())                 # holdout 이 학습에 새지 않음
    ho = pr_h[pr_h["model_fold"] == -1]
    assert len(ho) and not ho[pc].isna().any().any()               # holdout 도 예측은 받음
    for at in rep_h:
        assert rep_h[at]["n"] == rep_t[at]["n"] and rep_h[at]["holdout"]["n"] > 0
        assert np.allclose(rep_h[at]["nll_prior_ps"], rep_t[at]["nll_prior_ps"])
