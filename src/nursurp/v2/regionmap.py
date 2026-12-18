"""영역 맵 M1: 항별 영역 분할기(트리·분위·군집), 규칙 추출, 안정성(V-a), 분리도(V-b), 영역 요약 (2026-12-16).

설계: reports/surprise_region_map_plan.md, 설정: configs/surprise_v2.yaml v2.regionmap
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

QGRID = np.linspace(0, 1, 101)
Q9 = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 0.999]


class Encoder:
    """범주 → 원핫(이름 'col=val'), 연속 → 그대로. 학습 데이터 기준 범주 고정."""

    def __init__(self, cat_cols, num_cols):
        self.cat, self.num = list(cat_cols), list(num_cols)

    def fit(self, d):
        self.levels = {c: sorted(d[c].astype(str).unique()) for c in self.cat}
        self.names = [f"{c}={v}" for c in self.cat for v in self.levels[c]] + self.num
        return self

    def transform(self, d):
        cols = [(d[c].astype(str).to_numpy()[:, None] == np.array(self.levels[c])[None, :]).astype(float) for c in self.cat]
        if self.num:
            cols.append(d[self.num].to_numpy(float))
        X = np.hstack(cols) if cols else np.zeros((len(d), 0))
        return np.nan_to_num(X)


class TreeRegions:
    def __init__(self, max_leaves=6, min_leaf=2000, max_depth=3, seed=0):
        self.m = DecisionTreeRegressor(max_leaf_nodes=max_leaves, min_samples_leaf=min_leaf, max_depth=max_depth, random_state=seed)

    def fit(self, X, s, names):
        self.m.fit(X, s); self.names = names
        leaves = np.unique(self.m.apply(X))
        means = {lf: s[self.m.apply(X) == lf].mean() for lf in leaves}
        self.order = {lf: i for i, lf in enumerate(sorted(leaves, key=lambda z: means[z]))}   # 점수 오름차순 번호
        return self

    def predict(self, X):
        return np.array([self.order.get(lf, -1) for lf in self.m.apply(X)])

    def rules(self):
        t, out = self.m.tree_, {}

        def walk(node, conds):
            if t.children_left[node] == -1:
                if node in self.order:
                    out[self.order[node]] = " & ".join(conds) or "(전체)"
                return
            nm, th = self.names[t.feature[node]], t.threshold[node]
            if "=" in nm and abs(th - 0.5) < 1e-9:
                c, v = nm.split("=", 1)
                walk(t.children_left[node], conds + [f"{c}≠{v}"]); walk(t.children_right[node], conds + [f"{c}={v}"])
            else:
                walk(t.children_left[node], conds + [f"{nm}≤{th:.3g}"]); walk(t.children_right[node], conds + [f"{nm}>{th:.3g}"])

        walk(0, [])
        return out


class QuantileRegions:
    def __init__(self, k=6):
        self.k = k

    def fit(self, X, s, names=None):
        self.cuts = np.quantile(s, np.linspace(0, 1, self.k + 1)[1:-1]); return self

    def predict_score(self, s):
        return np.searchsorted(self.cuts, s, side="right")

    def rules(self):
        e = np.r_[-np.inf, self.cuts, np.inf]
        return {i: f"점수 {e[i]:.3g} 초과 ~ {e[i + 1]:.3g} 이하" for i in range(self.k)}


class ClusterRegions:
    def __init__(self, k=6, seed=0):
        self.k, self.seed = k, seed

    def fit(self, X, s, names=None):
        self.sc = StandardScaler().fit(X)
        self.km = KMeans(self.k, n_init=4, random_state=self.seed).fit(self.sc.transform(X))
        lab = self.km.labels_
        means = [s[lab == j].mean() if (lab == j).any() else np.inf for j in range(self.k)]
        self.order = {j: i for i, j in enumerate(np.argsort(means))}
        return self

    def predict(self, X):
        return np.array([self.order[j] for j in self.km.predict(self.sc.transform(X))])

    def rules(self):
        return {i: f"군집 {i}" for i in range(self.k)}


def assign(model, X, s):
    return model.predict_score(s) if isinstance(model, QuantileRegions) else model.predict(X)


def r2(s, reg):
    m = pd.Series(s).groupby(reg).transform("mean").to_numpy()
    return 1 - ((s - m) ** 2).sum() / ((s - s.mean()) ** 2).sum()


def stability(reg_sel_model, reg_chk_model, reg_sel_part):
    """V-a: ARI(점검 부분에서 선택 모델 vs 점검 모델 배정), 영역 비율 최대 상대 차(선택 모델 배정의 선택 vs 점검 비율)."""
    ari = adjusted_rand_score(reg_sel_model, reg_chk_model)
    ps = pd.Series(reg_sel_part).value_counts(normalize=True)
    pc = pd.Series(reg_sel_model).value_counts(normalize=True).reindex(ps.index).fillna(0)
    return ari, float((abs(pc - ps) / ps).max())


def w1(a, b):
    return float(np.mean(np.abs(np.quantile(a, QGRID) - np.quantile(b, QGRID))))


def separation(s, reg, logs, n_boot=100, seed=0, cap=5000):
    """V-b: 점수 순 인접 영역 쌍마다 W(A,B) − W_null, 로그 부트스트랩 구간. W_null = A∪B 를 로그 단위 무작위 반분한 두 집합의 W."""
    rng = np.random.default_rng(seed)
    regs = sorted(np.unique(reg[reg >= 0]))
    out = []
    for a, b in zip(regs[:-1], regs[1:]):
        m = (reg == a) | (reg == b)
        sa, ra, la = s[m], reg[m], logs[m]
        ul = np.unique(la)
        idx = {lg: np.flatnonzero(la == lg) for lg in ul}
        def stat(pick):
            x, r, lg = sa[pick], ra[pick], la[pick]
            if (r == a).sum() < 20 or (r == b).sum() < 20:
                return np.nan
            sub = lambda z: z if len(z) <= cap else rng.choice(z, cap, replace=False)
            half = np.isin(lg, rng.choice(np.unique(lg), len(np.unique(lg)) // 2, replace=False))
            return w1(sub(x[r == a]), sub(x[r == b])) - w1(sub(x[half]), sub(x[~half]))
        point = stat(np.arange(len(sa)))
        B = [stat(np.concatenate([idx[lg] for lg in rng.choice(ul, len(ul))])) for _ in range(n_boot)]
        B = np.array([z for z in B if z == z])
        out.append({"a": int(a), "b": int(b), "diff": point, "lo": np.quantile(B, 0.025) if len(B) else np.nan,
                    "hi": np.quantile(B, 0.975) if len(B) else np.nan})
    return pd.DataFrame(out)


def region_summary(df, score, reg_col, tail_thr):
    rows = []
    for r, g in df.groupby(reg_col):
        s = g[score].to_numpy()
        row = {"region": int(r), "n": len(g), "share": len(g) / len(df), "mean": s.mean(), "median": np.median(s),
               "q90": np.quantile(s, 0.9), "q99": np.quantile(s, 0.99), "tail_share": (s >= tail_thr).mean(),
               "lv_share": (g.city == "las_vegas").mean()}
        for q, v in zip(Q9, np.quantile(s, Q9)):
            row[f"Q{q}"] = v
        for k, v in g.label.value_counts(normalize=True).items():
            row[f"label_{int(k)}"] = v
        for k, v in g.rarity.value_counts(normalize=True).items():
            row[f"rarity_{k}"] = v
        rows.append(row)
    return pd.DataFrame(rows)
