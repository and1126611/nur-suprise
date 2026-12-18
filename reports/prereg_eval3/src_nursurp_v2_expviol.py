"""기대 위반 축 (configs/expviol.yaml, reports/expectation_violation_plan.md).

L2 배신 지수: 단서 그룹 부분집합 S 마다 단서 모델 P_cue^S 와 결합 모델 P_joint^S(사전 + 단서^S + 상호작용)를 재적합하고,
샘플별 놀람 s_i(S) = −log P_joint^S(y_i) 의 Shapley 분해로 B_k(i) 를 낸다. B_k > 0 = 단서 그룹 k 가 실제 결과를 덜 그럴듯하게 만듦(배신).
Σ_k B_k(i) = s_i(전체) − s_i(∅) = V_L1 − V_L0(재적합판).
"""
from __future__ import annotations

import itertools
import math
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

K = 4
EPS = 1e-6


def subsets(groups: list[str]) -> list[tuple[str, ...]]:
    return [tuple(c) for r in range(len(groups) + 1) for c in itertools.combinations(groups, r)]


def shapley(s: dict[tuple, np.ndarray], groups: list[str]) -> dict[str, np.ndarray]:
    """s[S] = 샘플별 값(부분집합 S, 정렬된 튜플). 반환 그룹별 Shapley 값."""
    n = len(groups)
    out = {}
    for g in groups:
        others = [x for x in groups if x != g]
        acc = 0.0
        for r in range(n):
            w = math.factorial(r) * math.factorial(n - r - 1) / math.factorial(n)
            for c in itertools.combinations(others, r):
                S = tuple(x for x in groups if x in c)
                Sg = tuple(x for x in groups if x in c or x == g)
                acc = acc + w * (s[Sg] - s[S])
        out[g] = acc
    return out


def _prep(Xtr: pd.DataFrame, Xte: pd.DataFrame, winsor=(0.01, 0.99)):
    cols = [c for c in Xtr.columns if Xtr[c].nunique(dropna=True) > 1]
    Z, T = Xtr[cols].astype(float), Xte[cols].astype(float)
    lo, hi, med = Z.quantile(winsor[0]), Z.quantile(winsor[1]), Z.median()
    Z, T = Z.clip(lo, hi, axis=1).fillna(med), T.clip(lo, hi, axis=1).fillna(med)
    sc = StandardScaler().fit(Z)
    return sc.transform(Z), sc.transform(T)


def _lr_proba(A, y, B, C=1.0):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        m = LogisticRegression(C=C, max_iter=2000).fit(A, y)
    P = np.full((len(B), K), EPS)
    P[:, m.classes_.astype(int)] = m.predict_proba(B)
    return P / P.sum(1, keepdims=True)


def joint_proba(lp_tr, y_tr, lp_te, cue_tr: pd.DataFrame | None, cue_te: pd.DataFrame | None, C=1.0, interact: bool = True):
    """사전 로그확률(lp_*) + (있으면) 단서 부분집합 → 단서 모델(학습 부분 안에서 3-fold 교차적합) → 결합 모델."""
    if cue_tr is None or cue_tr.shape[1] == 0:
        sc = StandardScaler().fit(lp_tr)
        return _lr_proba(sc.transform(lp_tr), y_tr, sc.transform(lp_te), C)
    A, B = _prep(cue_tr, cue_te)
    # 학습 부분의 단서 확률은 내부 3-fold OOF 로 만들어 결합 모델이 과적합된 단서 확률을 보지 않게 한다
    pc_tr = np.zeros((len(A), K))
    idx = np.arange(len(A)) % 3
    for f in range(3):
        pc_tr[idx == f] = _lr_proba(A[idx != f], y_tr[idx != f], A[idx == f], C)
    pc_te = _lr_proba(A, y_tr, B, C)
    def feats(lp, pc):
        lc = np.log(np.clip(pc, EPS, None))
        X = [lp, lc] + ([(lp[:, :, None] * lc[:, None, :]).reshape(len(lp), -1)] if interact else [])
        return np.hstack(X)
    Ftr, Fte = feats(lp_tr, pc_tr), feats(lp_te, pc_te)
    sc = StandardScaler().fit(Ftr)
    return _lr_proba(sc.transform(Ftr), y_tr, sc.transform(Fte), C)


def nll(P, y):
    return -np.log(np.clip(P[np.arange(len(y)), y], EPS, None))


def kl(P, Q):
    P, Q = np.clip(P, EPS, None), np.clip(Q, EPS, None)
    return (P * (np.log(P) - np.log(Q))).sum(1)


# ── 시간 축 (P2) ──
TFEATS = ["v", "a", "w"]


def design(v, a, w):
    return np.column_stack([np.ones_like(v), v, a, w, v * w])


def fit_motion(X: np.ndarray, Y: np.ndarray, lab: np.ndarray, k: int = K):
    """클래스별 선형 평균(전방·횡 이동량)과 속도 선형 대각 분산. 반환 [(coef(5×2), var_coef(2×2))] * k (표본 없으면 전체로 대체)."""
    out = []
    for c in range(k):
        m = lab == c
        if m.sum() < 50:
            m = np.ones(len(lab), bool)
        coef, *_ = np.linalg.lstsq(X[m], Y[m], rcond=None)
        r = Y[m] - X[m] @ coef
        # 이분산: 분산 = c0 + c1·v (차원별, X[:,1] = v), 제곱 잔차에 최소제곱 적합 후 하한
        Z = X[m][:, :2]
        vc, *_ = np.linalg.lstsq(Z, r ** 2, rcond=None)
        out.append((coef, vc))
    return out


def _var(X, vc):
    return np.maximum(X[:, :2] @ vc, 1e-3)


def surprise_t(X: np.ndarray, Y: np.ndarray, W: np.ndarray, models) -> np.ndarray:
    """s_t = −log Σ_k W_k N(Y; X·coef_k, diag var_k)."""
    lik = np.zeros(len(X))
    for c, (coef, vc) in enumerate(models):
        mu = X @ coef
        var = _var(X, vc)
        ll = -0.5 * (((Y - mu) ** 2) / var + np.log(2 * np.pi * var)).sum(1)
        lik += W[:, c] * np.exp(ll)
    return -np.log(np.clip(lik, 1e-300, None))


def abruptness(s_plus: np.ndarray) -> float:
    t = s_plus.sum()
    return float(s_plus.max() / t) if t > 0 else 0.0


def entropy_t(X: np.ndarray, W: np.ndarray, models) -> np.ndarray:
    """혼합의 기대 놀람 근사 Ĥ_t = Σ_k W_k · Σ_dim ½ log(2πe σ²_k,dim(v)) (성분 엔트로피 가중합)."""
    H = np.zeros(len(X))
    for c, (coef, vc) in enumerate(models):
        H += W[:, c] * (0.5 * np.log(2 * np.pi * np.e * _var(X, vc))).sum(1)
    return H


def cramers_v(a, b) -> float:
    t = pd.crosstab(pd.Series(a).astype(str).to_numpy(), pd.Series(b).astype(str).to_numpy()).to_numpy().astype(float)
    if t.shape[0] < 2 or t.shape[1] < 2:
        return 0.0
    n = t.sum(); e = t.sum(1, keepdims=True) * t.sum(0, keepdims=True) / n
    chi2 = ((t - e) ** 2 / e).sum()
    return float(np.sqrt(chi2 / n / (min(t.shape) - 1)))
