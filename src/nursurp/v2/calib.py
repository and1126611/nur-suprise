"""클래스별 보정 점검과 벡터 보정 (영역 맵 선행 실험 B, 2026-12-16)."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax

EPS = 1e-6


def ece_ovr(P: np.ndarray, y: np.ndarray, k: int, n_bins: int = 15) -> float:
    """클래스 k 일대다 ECE (등간격 구간)."""
    p, t = P[:, k], (y == k).astype(float)
    b = np.minimum((p * n_bins).astype(int), n_bins - 1)
    tot = 0.0
    for i in range(n_bins):
        m = b == i
        if m.any():
            tot += m.sum() * abs(p[m].mean() - t[m].mean())
    return tot / len(p)


def calib_slope(P: np.ndarray, y: np.ndarray, k: int) -> float:
    """클래스 k: logit(y_k) ~ a + s·logit(p_k) 의 기울기 s (1 = 잘 보정, <1 = 과신)."""
    p = np.clip(P[:, k], EPS, 1 - EPS)
    x, t = np.log(p / (1 - p)), (y == k).astype(float)

    def nll(w):
        z = w[0] + w[1] * x
        return np.sum(np.logaddexp(0, z) - t * z)

    return float(minimize(nll, [0.0, 1.0], method="L-BFGS-B").x[1])


class VectorScaling:
    """z_k = a_k · log p_k + b_k → softmax. 선택 부분에서 NLL 최소화."""

    def fit(self, P, y):
        L, K = np.log(np.clip(P, EPS, None)), P.shape[1]
        Y = np.eye(K)[y]

        def f(w):
            ls = log_softmax(L * w[:K] + w[K:], axis=1)
            return -(Y * ls).sum() / len(y)

        self.w = minimize(f, np.r_[np.ones(K), np.zeros(K)], method="L-BFGS-B").x
        self.K = K
        return self

    def transform(self, P):
        L = np.log(np.clip(P, EPS, None))
        return np.exp(log_softmax(L * self.w[: self.K] + self.w[self.K:], axis=1))


def nll(P, y):
    return float(-np.log(np.clip(P[np.arange(len(y)), y], EPS, None)).mean())
