"""맥락 사전확률: 계층 Dirichlet 축소 + 하드 백오프 (설계서 6.3).

p_5(y)     = (n(y) + α) / (n + Kα)                     (유형 marginal)
p_L(y|c_L) = (n_L(c_L, y) + β p_{L+1}(y|c_{L+1})) / (n_L(c_L) + β)
n_L(c_L) < n_min 이면 그 수준은 건너뛰고 부모 분포를 그대로 내려보낸다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from nursurp.cue.calibrate import fit_temperature, nll, softmax_T
from nursurp.folds import assign_folds


class PriorTable:
    def __init__(self, levels: list[list[str]], n_classes: int, alpha: float = 0.5,
                 beta: float = 10.0, n_min: int = 5):
        self.levels = [list(l) for l in levels if l]   # 키가 있는 수준만 (marginal 제외)
        self.K = n_classes
        self.alpha, self.beta, self.n_min = alpha, beta, n_min
        self.T = 1.0

    def fit(self, ctx: pd.DataFrame, y: np.ndarray) -> "PriorTable":
        y = np.asarray(y, int)
        cnt = np.bincount(y, minlength=self.K).astype(float)
        self.marginal = (cnt + self.alpha) / (cnt.sum() + self.K * self.alpha)
        self.tables = []
        oh = pd.DataFrame(np.eye(self.K)[y], columns=[f"c{k}" for k in range(self.K)], index=ctx.index)
        for cols in self.levels:
            t = pd.concat([ctx[cols].astype(str), oh], axis=1).groupby(cols, observed=True).sum()
            self.tables.append(t)
        return self

    def _counts(self, ctx: pd.DataFrame, lv: int) -> np.ndarray:
        cols = self.levels[lv]
        keys = pd.MultiIndex.from_frame(ctx[cols].astype(str)) if len(cols) > 1 else ctx[cols[0]].astype(str)
        return self.tables[lv].reindex(keys).fillna(0.0).to_numpy()

    def predict_proba(self, ctx: pd.DataFrame, apply_T: bool = True) -> np.ndarray:
        p = np.tile(self.marginal, (len(ctx), 1))
        for lv in range(len(self.levels) - 1, -1, -1):
            c = self._counts(ctx, lv)
            n = c.sum(1, keepdims=True)
            upd = (c + self.beta * p) / (n + self.beta)
            p = np.where(n >= max(self.n_min, 1), upd, p)
        if apply_T and self.T != 1.0:
            p = softmax_T(np.log(np.clip(p, 1e-12, 1)), self.T)
        return p

    def backoff_level(self, ctx: pd.DataFrame) -> np.ndarray:
        out = np.full(len(ctx), len(self.levels), dtype=np.int8)   # = marginal 수준
        for lv in range(len(self.levels) - 1, -1, -1):
            n = self._counts(ctx, lv).sum(1)
            out = np.where(n >= max(self.n_min, 1), lv, out)
        return out

    def cell_n(self, ctx: pd.DataFrame) -> np.ndarray:
        lv = self.backoff_level(ctx)
        out = np.zeros(len(ctx))
        for l in range(len(self.levels)):
            m = lv == l
            if m.any():
                out[m] = self._counts(ctx[m], l).sum(1)
        return out

    def cell_table(self, level: int) -> pd.DataFrame:
        t = self.tables[level].copy()
        t["n"] = t.sum(1)
        return t.reset_index()

    def calibrate(self, ctx: pd.DataFrame, y: np.ndarray) -> float:
        p = self.predict_proba(ctx, apply_T=False)
        self.T = fit_temperature(np.log(np.clip(p, 1e-12, 1)), y)
        return self.T


def select_prior_params(ctx: pd.DataFrame, y: np.ndarray, groups: pd.Series, levels, K: int,
                        pc: dict, seed: int) -> dict:
    """내부 그룹 k-fold 로 (β, n_min) 격자 탐색. 동률(tie_tol)이면 큰 β."""
    inner = assign_folds(groups.reset_index(drop=True), pc["inner_folds"], seed)
    ctx = ctx.reset_index(drop=True)
    y = np.asarray(y)
    results = []
    for beta in pc["beta_grid"]:
        for n_min in pc["n_min_grid"]:
            losses = []
            for k in range(pc["inner_folds"]):
                tr, va = inner != k, inner == k
                if va.sum() == 0 or tr.sum() == 0:
                    continue
                m = PriorTable(levels, K, pc["alpha"], beta, n_min).fit(ctx[tr], y[tr])
                losses.append(nll(m.predict_proba(ctx[va]), y[va]))
            results.append({"beta": beta, "n_min": n_min, "nll": float(np.mean(losses))})
    r = pd.DataFrame(results)
    best = r["nll"].min()
    cand = r[r["nll"] <= best + pc["tie_tol"]].sort_values(["beta", "n_min"], ascending=[False, False])
    out = cand.iloc[0].to_dict()
    out["grid"] = results
    return out
