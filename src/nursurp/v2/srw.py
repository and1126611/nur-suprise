"""SRW 가중치 모델 (reports/surprise_risk_weight_model.md, configs/surprise_v2.yaml v2.srw).

log E[Y] = μ + 유형 + 맥락 단계 + 단서 단계 + 위험 영역 + s·(맥락×단서 + 단서×위험 + 맥락×위험)
  단계: L0 (<0.80), L1 (0.80~0.95), 0.95 이상은 롱테일 군집 T<k> (0단계 롱테일 지도의 군집)
  s = interaction_scale: 상호작용 열을 줄여서 같은 L2 에서 더 강하게 0 쪽으로 축소
헤드: 플래너 (미니 폐루프 사건, 포아송, 절대 W = μ/평균 μ), 예측 (3초 FDE, 감마, 조건부 w = μ/μ̄(위험 영역, 유형))
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import GammaRegressor, PoissonRegressor

MAIN = ["type", "ctx_lvl", "cue_lvl", "risk"]
PAIRS = [("ctx_lvl", "cue_lvl"), ("cue_lvl", "risk"), ("ctx_lvl", "risk")]


def axis_level(q: pd.Series, cl: pd.Series, levels: list) -> pd.Series:
    lv = np.where(q < levels[0], "L0", np.where(q < levels[1], "L1", "T" + cl.fillna(-1).astype(int).astype(str)))
    return pd.Series(lv, index=q.index)


def coarse_level(q: pd.Series, levels: list) -> pd.Series:
    """V6 용: 군집 없이 L0 / L1 / L2(≥ 0.95)."""
    return pd.Series(np.where(q < levels[0], "L0", np.where(q < levels[1], "L1", "L2")), index=q.index)


class Design:
    """범주 열 → 희소 원핫 (주효과 + 축척한 상호작용). 학습 데이터에서 범주 목록을 고정."""

    def __init__(self, scale: float, pairs=PAIRS, main=MAIN):
        self.scale, self.pairs, self.main = scale, list(pairs), list(main)

    def _keys(self, d):
        out = {c: d[c].astype(str) for c in self.main}
        for a, b in self.pairs:
            out[f"{a}*{b}"] = d[a].astype(str) + "|" + d[b].astype(str)
        return out

    def fit(self, d):
        self.cats = {k: sorted(v.unique()) for k, v in self._keys(d).items()}
        return self

    def transform(self, d):
        keys, blocks = self._keys(d), []
        for k, cats in self.cats.items():
            idx = pd.Categorical(keys[k], categories=cats).codes
            ok = idx >= 0
            val = np.full(ok.sum(), 1.0 if "*" not in k else self.scale)
            blocks.append(sp.csr_matrix((val, (np.flatnonzero(ok), idx[ok])), shape=(len(d), len(cats))))
        return sp.hstack(blocks).tocsr()


def make_model(family: str, alpha: float):
    return (PoissonRegressor if family == "poisson" else GammaRegressor)(alpha=alpha, max_iter=1000)


def unit_deviance(y: np.ndarray, mu: np.ndarray, family: str) -> np.ndarray:
    mu = np.clip(mu, 1e-9, None)
    if family == "poisson":
        return 2 * (np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0) - (y - mu))
    y = np.clip(y, 1e-6, None)
    return 2 * (-np.log(y / mu) + (y - mu) / mu)


def fit_head(d: pd.DataFrame, y: str, family: str, alpha: float, scale: float, pairs=PAIRS, main=MAIN):
    des = Design(scale, pairs, main).fit(d)
    m = make_model(family, alpha).fit(des.transform(d), d[y].to_numpy(float))
    return des, m


def predict(des, m, d) -> np.ndarray:
    return m.predict(des.transform(d))


def choose_alpha(d, y, family, grid, scale, n_folds=5, seed=0):
    logs = d["log_name"].unique()
    rng = np.random.default_rng(seed)
    fold = dict(zip(rng.permutation(logs), np.arange(len(logs)) % n_folds))
    f = d["log_name"].map(fold).to_numpy()
    res = []
    for a in grid:
        dev = 0.0
        for k in range(n_folds):
            tr, te = d[f != k], d[f == k]
            des, m = fit_head(tr, y, family, a, scale)
            dev += unit_deviance(te[y].to_numpy(float), predict(des, m, te), family).sum()
        res.append({"alpha": a, "deviance": dev})
    r = pd.DataFrame(res)
    return float(r.sort_values("deviance").alpha.iloc[0]), r


def combo_table(d: pd.DataFrame, mu: np.ndarray, kind: str) -> pd.DataFrame:
    """(유형, 맥락 단계, 단서 단계, 위험 영역) 조합별 표본 수·관측 평균·예측 평균·가중치."""
    x = d.assign(mu=mu)
    keys = ["type", "ctx_lvl", "cue_lvl", "risk"]
    g = x.groupby(keys).agg(n=("mu", "size"), mu=("mu", "mean")).reset_index()
    base = x["mu"].mean()
    if kind == "absolute":
        g["weight"] = g["mu"] / base
    else:
        rbar = x.groupby(["type", "risk"])["mu"].mean().rename("mu_r")
        g = g.join(rbar, on=["type", "risk"])
        g["weight"] = g["mu"] / g["mu_r"]
    return g


def sample_weights(d: pd.DataFrame, mu: np.ndarray, kind: str, cap: float) -> np.ndarray:
    if kind == "absolute":
        w = mu / mu.mean()
    else:
        mr = pd.Series(mu, index=d.index).groupby([d["type"], d["risk"]]).transform("mean").to_numpy()
        w = mu / mr
    w = np.minimum(w, cap)
    return w / w.mean()


V4_FEATS = ["h_v", "h_v_past", "h_acc", "h_yawrate", "h_moving"]


def v4_errors(S: pd.DataFrame, C: pd.DataFrame, w: np.ndarray, feats=V4_FEATS, ridge_alpha: float = 1.0):
    """유형별 능형 회귀(2차 다항, 과거 운동 → 3초 변위)를 무가중·가중으로 S 에서 학습, C 의 변위 오차 (err_u, err_w)."""
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler

    S = S.assign(_w=w)
    eu, ew = np.full(len(C), np.nan), np.full(len(C), np.nan)
    for ty, g in S.groupby("type"):
        cm = (C["type"] == ty).to_numpy()
        for out, sw in [(eu, None), (ew, g["_w"].to_numpy())]:
            mdl = make_pipeline(StandardScaler(), PolynomialFeatures(2), Ridge(alpha=ridge_alpha))
            mdl.fit(g[feats], g[["fut_dx", "fut_dy"]], ridge__sample_weight=sw)
            pr = mdl.predict(C.loc[cm, feats])
            out[cm] = np.hypot(pr[:, 0] - C.loc[cm, "fut_dx"].to_numpy(), pr[:, 1] - C.loc[cm, "fut_dy"].to_numpy())
    return eu, ew
