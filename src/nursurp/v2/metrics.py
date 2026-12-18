"""Surprise v2 공통 잣대 지표 (개발 세트 전용).

- D1: 상위 top_frac 클립의 E1 사건 클립 몫 배율 (lift = P(E1 | top) / P(E1))
- D3: n_near 와 근접도(t0 최소 간격)를 함께 통제한 편 Spearman (2026-12-15 추가, v2 평가 전)
- D2: n_near(근처 객체 수)를 통제한 클립 점수와 E1 사건 수의 편 Spearman 상관
- E2 lift: 미니 폐루프 V0 사건(근접 사건 또는 과실 동적 충돌) 클립 몫 배율 (부분집합)
- E3 lift: 약한 라벨 양성 클립 몫 배율
- obj AUC: 샘플 점수로 "E1 사건을 일으킨 객체" 샘플을 가려내는 AUC

신뢰구간은 로그 단위 부트스트랩 (같은 로그의 클립은 함께 뽑힘).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _rank(x: np.ndarray) -> np.ndarray:
    return pd.Series(x).rank(method="average").to_numpy()


def top_mask(score: np.ndarray, frac: float, rng: np.random.Generator | None = None) -> np.ndarray:
    """상위 frac 표시. 동점은 무작위로 깬다(rng 없으면 고정 시드)."""
    rng = rng or np.random.default_rng(0)
    jitter = rng.random(len(score)) * 1e-9
    s = np.nan_to_num(score.astype(float), nan=-np.inf) + jitter
    k = max(1, int(round(frac * len(s))))
    idx = np.argsort(-s)[:k]
    m = np.zeros(len(s), bool)
    m[idx] = True
    return m


def lift(score: np.ndarray, event: np.ndarray, frac: float) -> float:
    base = event.mean()
    if base == 0:
        return np.nan
    return event[top_mask(score, frac)].mean() / base


def partial_spearman(score: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    """z(통제 변수, 1개 또는 여러 열)를 선형으로 뺀 순위 잔차끼리의 상관."""
    z = np.asarray(z, float).reshape(len(score), -1)
    rs, ry = _rank(score), _rank(y)
    rz = np.column_stack([_rank(z[:, j]) for j in range(z.shape[1])])
    def resid(a):
        A = np.c_[np.ones(len(a)), rz]
        b, *_ = np.linalg.lstsq(A, a, rcond=None)
        return a - A @ b
    es, ey = resid(rs), resid(ry)
    d = np.sqrt((es ** 2).sum() * (ey ** 2).sum())
    return float((es * ey).sum() / d) if d > 0 else np.nan


def auc(score: np.ndarray, y: np.ndarray) -> float:
    y = y.astype(bool)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = _rank(np.nan_to_num(score.astype(float), nan=-1e18))
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def clip_metrics(df: pd.DataFrame, score_col: str, frac: float) -> dict:
    """df: 클립 행. 필요한 열 e1 (사건 수), n_near, 선택: e2 (bool), e3 (bool)."""
    s = df[score_col].to_numpy(float)
    e1 = df["e1"].to_numpy()
    out = {"D1_lift": lift(s, e1 > 0, frac),
           "D2_pcorr": partial_spearman(s, e1, df["n_near"].to_numpy(float))}
    if "prox" in df:  # D3: 근접도(t0 최소 간격)와 n_near 를 함께 통제. "근접 이상의 정보"
        out["D3_pcorr_prox"] = partial_spearman(
            s, e1, np.c_[df["n_near"].to_numpy(float), df["prox"].fillna(df["prox"].min()).to_numpy(float)])
    if "e2" in df and df["e2"].notna().any():
        m = df["e2"].notna().to_numpy()
        out["E2_lift"] = lift(s[m], df["e2"].to_numpy()[m].astype(bool), frac)
    if "e3" in df:
        out["E3_lift"] = lift(s, df["e3"].to_numpy().astype(bool), frac)
    return out


def bootstrap(df: pd.DataFrame, score_cols: list[str], frac: float, n_boot: int, seed: int,
              group: str = "log_name") -> pd.DataFrame:
    """점수별 지표의 점추정과 95% 로그 부트스트랩 구간. 같은 재표본을 모든 점수에 써서 차이 비교 가능."""
    rng = np.random.default_rng(seed)
    logs = df[group].to_numpy()
    uniq, inv = np.unique(logs, return_inverse=True)
    members = [np.flatnonzero(inv == i) for i in range(len(uniq))]
    point = {c: clip_metrics(df, c, frac) for c in score_cols}
    boots = {c: [] for c in score_cols}
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([members[i] for i in pick])
        sub = df.iloc[idx]
        for c in score_cols:
            boots[c].append(clip_metrics(sub, c, frac))
    rows = []
    for c in score_cols:
        b = pd.DataFrame(boots[c])
        for k, v in point[c].items():
            rows.append({"score": c, "metric": k, "est": v,
                         "lo": np.nanpercentile(b[k], 2.5), "hi": np.nanpercentile(b[k], 97.5),
                         "_boot": b[k].to_numpy()})
    return pd.DataFrame(rows)


def diff_ci(res: pd.DataFrame, a: str, b: str, metric: str) -> tuple[float, float, float]:
    """같은 재표본에서 a − b 차이의 점추정과 95% 구간."""
    ra = res[(res.score == a) & (res.metric == metric)].iloc[0]
    rb = res[(res.score == b) & (res.metric == metric)].iloc[0]
    d = ra["_boot"] - rb["_boot"]
    return ra.est - rb.est, float(np.nanpercentile(d, 2.5)), float(np.nanpercentile(d, 97.5))
