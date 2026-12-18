"""0단계 롱테일 지도 (reports/surprise_risk_weight_model.md 1A절, 파라미터 configs/surprise_v2.yaml v2.longtail_map).

L1 결합 모델 P_joint(y | 맥락, 동작): 유형별 다항 로지스틱, 입력 = log P_prior(4) + log P_cue(4) + 곱 16개.
    풀링 모델 P_pool: 곱 없이 8개만 → 상호작용 놀람 ι = s_joint − s_pool.
    사전확률·단서와 같은 5-fold(model_fold)로 교차적합(OOF).
L2 축별 롱테일 영역과 점수 벡터, L3 위험 관계도·꼬리 의존성.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

K = 4
EPS = 1e-6
AXES = ["ctx", "cue", "joint"]
AXIS_NAME = {"ctx": "맥락 항", "cue": "단서 항", "joint": "결합 항"}


def _P(d: pd.DataFrame, pre: str) -> np.ndarray:
    P = np.clip(d[[f"{pre}_{k}" for k in range(K)]].to_numpy(float), EPS, None)
    return P / P.sum(1, keepdims=True)


def joint_features(d: pd.DataFrame, interact: bool = True) -> np.ndarray:
    lp, lc = np.log(_P(d, "pp")), np.log(_P(d, "pc"))
    X = [lp, lc]
    if interact:
        X.append((lp[:, :, None] * lc[:, None, :]).reshape(len(d), -1))
    return np.hstack(X)


def _fit_predict(Xtr, ytr, Xte, C):
    sc = StandardScaler().fit(Xtr)
    m = LogisticRegression(C=C, max_iter=2000).fit(sc.transform(Xtr), ytr)
    P = np.full((len(Xte), K), EPS)
    P[:, m.classes_] = m.predict_proba(sc.transform(Xte))
    return P / P.sum(1, keepdims=True)


def joint_oof(d: pd.DataFrame, fold_col: str = "model_fold", C: float = 1.0) -> pd.DataFrame:
    """유형별·fold별 교차적합. 반환: pj_0..3 (상호작용 포함), pl_0..3 (풀링만)."""
    out = pd.DataFrame(index=d.index, columns=[f"pj_{k}" for k in range(K)] + [f"pl_{k}" for k in range(K)], dtype=float)
    y = d["label"].to_numpy(int)
    for t in d["agent_type"].unique():
        mt = (d["agent_type"] == t).to_numpy()
        for name, inter in [("pj", True), ("pl", False)]:
            X = joint_features(d[mt], inter)
            f = d.loc[mt, fold_col].to_numpy()
            idx = np.flatnonzero(mt)
            for k in np.unique(f):
                te = f == k
                P = _fit_predict(X[~te], y[mt][~te], X[te], C)
                out.iloc[idx[te], [out.columns.get_loc(f"{name}_{j}") for j in range(K)]] = P
    return out


def nll(P: np.ndarray, y: np.ndarray) -> np.ndarray:
    return -np.log(np.clip(P[np.arange(len(y)), y], EPS, None))


def axes_table(d: pd.DataFrame) -> pd.DataFrame:
    """세 축의 원값과 유형별 분위. 사후(주): −log P(y). 실시간(보조): KL(Pc‖Pp), H(Pc), H(Pj)."""
    y = d["label"].to_numpy(int)
    Pp, Pc, Pj, Pl = _P(d, "pp"), _P(d, "pc"), _P(d, "pj"), _P(d, "pl")
    o = pd.DataFrame(index=d.index)
    o["ctx_raw"], o["cue_raw"], o["joint_raw"] = nll(Pp, y), nll(Pc, y), nll(Pj, y)
    o["iota"] = o["joint_raw"] - nll(Pl, y)
    o["on_ctx_raw"] = (Pc * (np.log(Pc) - np.log(Pp))).sum(1)
    o["on_cue_raw"] = -(Pc * np.log(Pc)).sum(1)
    o["on_joint_raw"] = -(Pj * np.log(Pj)).sum(1)
    g = d["agent_type"].to_numpy()
    for a in AXES:
        for pre in ["", "on_"]:
            o[f"{pre}{a}_q"] = o[f"{pre}{a}_raw"].groupby(g).rank(pct=True)
    return o


def level(q: np.ndarray, levels: list) -> np.ndarray:
    """롱테일 단계: 0 = 롱테일 아님, 1 = levels[0]~levels[1], 2 = levels[1] 이상."""
    return np.digitize(q, levels)


def base_regions(d: pd.DataFrame, axis: str, levels: list, min_region: int) -> pd.Series:
    """축 롱테일 안 기본 영역 = 단계 × 유형 × 실제 행동. 표본 < min_region 이면 단계를 합친다."""
    lv = level(d[f"{axis}_q"].to_numpy(), levels)
    tail = lv > 0
    key = pd.Series(np.where(tail, lv, 0), index=d.index)
    lab = d["agent_type"].str[:3] + "|y" + d["label"].astype(int).astype(str)
    reg = pd.Series(None, index=d.index, dtype=object)
    reg[tail] = "L" + key[tail].astype(str) + "|" + lab[tail]
    n = reg.value_counts()
    small = n[n < min_region].index
    merge = reg.isin(small)
    reg[merge] = "L*|" + lab[merge]          # 단계 병합
    return reg


def tail_dependence(sq: np.ndarray, rq: np.ndarray, q: float) -> float:
    """λ(q) = P(위험 상위 q | 축 상위 q) / P(위험 상위 q). 분위는 0~1."""
    hs, hr = sq >= 1 - q, rq >= 1 - q
    base = hr.mean()
    return float(hr[hs].mean() / base) if hs.any() and base > 0 else np.nan


def log_boot(df: pd.DataFrame, fn, n_boot: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    logs = df["log_name"].to_numpy()
    ul, inv = np.unique(logs, return_inverse=True)
    idx = [np.flatnonzero(inv == i) for i in range(len(ul))]
    vals = []
    for _ in range(n_boot):
        pick = np.concatenate([idx[i] for i in rng.integers(0, len(ul), len(ul))])
        vals.append(fn(df.iloc[pick]))
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return float(lo), float(hi)
