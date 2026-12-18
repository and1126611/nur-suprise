"""Surprise v2 재조합 공식 (재학습 없음): 기존 OOF 사전확률·단서 확률과 인과 특징으로 샘플·클립 점수를 만든다.

구성요소 (reports/surprise_formula_improvements.md 번호)
- signal: "js" (v1 주 점수) | "cue_nll" | "excess" (S1: nll_cue − H(P_cue), 확신했는데 틀린 정도)
          | "excess_ctx" (S1+S6: excess + λ·셀 표본 수로 축소한 사전확률 초과 놀람)
- S4  risk: 실제 행동 클래스의 위험 비용을 곱함 (아래 RISK_COST, 결과를 보기 전에 고정)
- S2  rel : ego 관련성 가중 w = exp(−gap_now/σ) · min(1, τ/ttc_now)  (t0 시점 값만 사용, 미래 없음)
- S20 lab : 라벨 오류 의심 샘플(confident learning 방식) 제외
- S3  agg : "max" (유형별 백분위의 최댓값, v1 방식) | "sidak" (유형별 p-value 최솟값을 샘플 수 N 으로 보정)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-6
K = 4
# S4 위험 비용 (2026-12-15, 평가 전 고정). 차량: STOP, KEEP, TURN_L, TURN_R / 보행자: STOP, KEEP, TURN, CROSS_START
RISK_COST = {"vehicle": [1.0, 0.3, 1.0, 0.7], "pedestrian": [0.3, 0.3, 0.6, 1.0]}
REL_SIGMA_M = 10.0   # S2 기본값 (선택 세트에서 {5, 10, 20} 중 고름)
REL_TAU_S = 3.0
CTX_N0 = 50.0        # S6: 사전확률 셀 표본 수 축소 n/(n+n0)
CTX_LAMBDA = 0.5


def attach_probs(smp: pd.DataFrame, prior: pd.DataFrame, cue: pd.DataFrame) -> pd.DataFrame:
    """OOF(model_fold ≥ 0) 사전확률·단서 확률 p_0..p_3 을 붙인다."""
    pc = [f"p_{k}" for k in range(K)]
    pr = prior[prior.model_fold >= 0][["sample_id", *pc, "cell_n"]].rename(columns={c: "pp" + c[1:] for c in pc})
    cu = cue[cue.model_fold >= 0][["sample_id", *pc]].rename(columns={c: "pc" + c[1:] for c in pc})
    return smp.merge(pr, on="sample_id", how="left").merge(cu, on="sample_id", how="left")


def _P(d: pd.DataFrame, pre: str) -> np.ndarray:
    P = np.clip(d[[f"{pre}_{k}" for k in range(K)]].to_numpy(float), EPS, None)
    return P / P.sum(1, keepdims=True)


def label_error_flags(d: pd.DataFrame) -> np.ndarray:
    """S20: 유형별·클래스별 자기 확신 임계값 t_k = mean P_cue(k | y=k). P_cue(y) < t_y 이고
    다른 클래스 k 가 P_cue(k) ≥ t_k 이면 라벨 오류 의심."""
    P = _P(d, "pc"); y = d["label"].to_numpy(int); flag = np.zeros(len(d), bool)
    for t in d["agent_type"].unique():
        m = (d["agent_type"] == t).to_numpy()
        Pt, yt = P[m], y[m]
        th = np.array([Pt[yt == k, k].mean() if (yt == k).any() else 1.0 for k in range(K)])
        py = Pt[np.arange(len(yt)), yt]
        other = (Pt >= th[None, :]); other[np.arange(len(yt)), yt] = False
        flag[np.flatnonzero(m)] = (py < th[yt]) & other.any(1)
    return flag


def sample_signal(d: pd.DataFrame, signal: str) -> np.ndarray:
    y = d["label"].to_numpy(int); idx = np.arange(len(d))
    if signal == "js":
        return d["js"].to_numpy(float)
    Pc = _P(d, "pc")
    nll_c = -np.log(Pc[idx, y]); H_c = -(Pc * np.log(Pc)).sum(1)
    if signal == "cue_nll":
        return nll_c
    exc = nll_c - H_c
    if signal == "excess":
        return exc
    if signal == "excess_ctx":
        Pp = _P(d, "pp")
        exc_p = -np.log(Pp[idx, y]) + (Pp * np.log(Pp)).sum(1)
        n = d["cell_n"].fillna(0).to_numpy(float)
        return exc + CTX_LAMBDA * exc_p * n / (n + CTX_N0)
    raise ValueError(signal)


def rel_weight(d: pd.DataFrame, sigma: float = REL_SIGMA_M, tau: float = REL_TAU_S) -> np.ndarray:
    g = d["gap_now"].fillna(1e3).clip(lower=0).to_numpy(float)
    ttc = d["ttc_now"].fillna(1e3).clip(lower=1e-3).to_numpy(float)
    return np.exp(-g / sigma) * np.minimum(1.0, tau / ttc)


def type_pct(d: pd.DataFrame, x: np.ndarray) -> np.ndarray:
    """유형별 백분위 (0~1, 높을수록 놀람)."""
    return pd.Series(x, index=d.index).groupby(d["agent_type"]).rank(pct=True).to_numpy()


def sample_score(d: pd.DataFrame, signal: str, risk: bool, rel: bool, sigma: float = REL_SIGMA_M) -> np.ndarray:
    """유형별 백분위로 맞춘 뒤 위험 비용·관련성 가중을 곱한 샘플 점수 (0~1 범위)."""
    s = type_pct(d, sample_signal(d, signal))
    if risk:
        c = np.array([RISK_COST[t][k] for t, k in zip(d["agent_type"], d["label"].astype(int))])
        s = type_pct(d, s * c)
    if rel:
        s = s * rel_weight(d, sigma)
    return s


def clip_score(d: pd.DataFrame, s: np.ndarray, agg: str, keep: np.ndarray | None = None) -> pd.Series:
    """agg="max": 최댓값. agg="sidak": 샘플 점수를 클립 전체 분포의 p-value 로 바꾸고 1−(1−p_min)^N 의 −log."""
    x = pd.DataFrame({"clip_token": d["clip_token"].to_numpy(), "s": s})
    if keep is not None:
        x = x[keep]
    if agg == "max":
        return x.groupby("clip_token")["s"].max()
    if agg == "sidak":
        p = 1.0 - x["s"].rank(pct=True, method="max").to_numpy() + 1.0 / len(x)
        x["p"] = np.clip(p, 1e-12, 1.0)
        g = x.groupby("clip_token")["p"].agg(["min", "size"])
        q = 1.0 - (1.0 - g["min"]) ** g["size"]
        return -np.log(np.clip(q, 1e-300, 1.0))
    raise ValueError(agg)
