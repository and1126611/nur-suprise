"""Jensen-Shannon divergence (nats, [0, ln 2])."""
from __future__ import annotations

import numpy as np


def _norm(p: np.ndarray, eps: float) -> np.ndarray:
    p = np.clip(np.asarray(p, float), eps, 1.0)
    return p / p.sum(axis=-1, keepdims=True)


def kl(p: np.ndarray, q: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p, q = _norm(p, eps), _norm(q, eps)
    return (p * (np.log(p) - np.log(q))).sum(-1)


def js_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p, q = _norm(np.atleast_2d(p), eps), _norm(np.atleast_2d(q), eps)
    m = 0.5 * (p + q)
    return np.clip(0.5 * kl(p, m, eps) + 0.5 * kl(q, m, eps), 0.0, np.log(2))
