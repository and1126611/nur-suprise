"""확률 보정·평가 도구: temperature scaling, NLL, ECE, reliability diagram."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax


def softmax_T(logits: np.ndarray, T: float = 1.0) -> np.ndarray:
    return np.exp(log_softmax(logits / T, axis=1))


def nll(p: np.ndarray, y: np.ndarray, eps: float = 1e-12) -> float:
    """평균 음의 로그우도 (nats/샘플)."""
    y = np.asarray(y, int)
    return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], eps, 1.0))))


def per_sample_nll(p: np.ndarray, y: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    y = np.asarray(y, int)
    return -np.log(np.clip(p[np.arange(len(y)), y], eps, 1.0))


def fit_temperature(logits: np.ndarray, y: np.ndarray, bounds=(0.05, 20.0)) -> float:
    y = np.asarray(y, int)
    if len(y) == 0:
        return 1.0

    def f(logT):
        lp = log_softmax(logits / np.exp(logT), axis=1)
        return -lp[np.arange(len(y)), y].mean()
    r = minimize_scalar(f, bounds=(np.log(bounds[0]), np.log(bounds[1])), method="bounded")
    return float(np.exp(r.x))


def ece(p: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    """top-label ECE, 등폭 구간."""
    y = np.asarray(y, int)
    conf = p.max(1)
    acc = (p.argmax(1) == y).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(conf, bins[1:-1]), 0, n_bins - 1)
    e = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)


def classwise_ece(p: np.ndarray, y: np.ndarray, n_bins: int = 15) -> list[float]:
    y = np.asarray(y, int)
    out = []
    bins = np.linspace(0, 1, n_bins + 1)
    for k in range(p.shape[1]):
        conf, hit = p[:, k], (y == k).astype(float)
        idx = np.clip(np.digitize(conf, bins[1:-1]), 0, n_bins - 1)
        e = sum((idx == b).mean() * abs(hit[idx == b].mean() - conf[idx == b].mean())
                for b in range(n_bins) if (idx == b).any())
        out.append(float(e))
    return out


def reliability_plot(p: np.ndarray, y: np.ndarray, path, title: str = "", n_bins: int = 15):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    y = np.asarray(y, int)
    conf = p.max(1)
    acc = (p.argmax(1) == y).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(conf, bins[1:-1]), 0, n_bins - 1)
    xs, ys, ns = [], [], []
    for b in range(n_bins):
        m = idx == b
        if m.any():
            xs.append(conf[m].mean())
            ys.append(acc[m].mean())
            ns.append(m.sum())
    fig, ax = plt.subplots(figsize=(4, 4), dpi=120)
    ax.plot([0, 1], [0, 1], color="#999", lw=1, ls="--")
    ax.scatter(xs, ys, s=np.clip(np.array(ns) / max(ns) * 120, 8, 120), color="#2a6fdb")
    ax.plot(xs, ys, color="#2a6fdb", lw=1)
    ax.set_xlabel("confidence")
    ax.set_ylabel("accuracy")
    ax.set_title(f"{title}  ECE={ece(p, y, n_bins):.3f}", fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
