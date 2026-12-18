"""도시 간 맥락 분포·라벨 비율 차이 (10b_context_shift, H5 보충).

H5 는 '같은 맥락에서 행동 확률 p(y|맥락)이 도시마다 다른가'(조건부 이동)를 본다. 여기서는 그 밖의 이동을 잰다.
  1) 라벨 비율 차이:      JS(p_A(y), p_B(y)), 그리고 B 에 A 의 비율을 쓸 때의 NLL 손실
  2) 맥락 분포 차이:      특징마다 JS(p_A(x), p_B(x)), 맥락 칸(location 없는 최상위 백오프 수준) 분포 JS,
                          A 에 없는 칸에 들어간 B 샘플 비율
  3) 라벨 차이 중 맥락 구성으로 설명되는 몫:
       예측 p̂_B(y) = Σ_c p_B(c) π_A(y|c)   (A 의 '맥락 → 행동' 규칙에 B 의 맥락 구성을 넣음)
       explained = 1 − JS(p_B, p̂_B) / JS(p_B, p_A)
     1 에 가까우면 '도시 간 라벨 차이 = 맥락 구성 차이'. 0 이하면 맥락 구성으로 설명 안 됨.
대조: 같은 도시 안 차량 절반 쌍(loco.vehicle_halves)에 같은 계산 → 우연 수준.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from nursurp.context.features import BACKOFF, CTX_COLS
from nursurp.crossfit import ctx_frame, usable
from nursurp.eval.loco import loco_levels, vehicle_halves
from nursurp.labels.classes import N_CLASSES
from nursurp.prior.table import PriorTable, select_prior_params
from nursurp.score.divergence import js_divergence


def _dist(s: pd.Series, cats) -> np.ndarray:
    v = s.value_counts().reindex(cats, fill_value=0).to_numpy(float) + 0.5
    return v / v.sum()


def _js(p: np.ndarray, q: np.ndarray) -> float:
    return float(js_divergence(p[None, :], q[None, :])[0])


def pair_shift(A: pd.DataFrame, B: pd.DataFrame, at: str, cfg: dict, seed: int) -> dict:
    """A → B 방향의 이동 지표 (A 의 규칙을 B 에 적용)."""
    K = N_CLASSES[at]
    yA, yB = A["label"].to_numpy(int), B["label"].to_numpy(int)
    pA = (np.bincount(yA, minlength=K) + 0.5) / (len(yA) + 0.5 * K)
    pB = (np.bincount(yB, minlength=K) + 0.5) / (len(yB) + 0.5 * K)
    out = {"n_A": len(A), "n_B": len(B), "js_label": _js(pA, pB),
           "nll_label_cost": float(-(pB * np.log(pA)).sum() + (pB * np.log(pB)).sum())}   # = KL(p_B ‖ p_A)
    for k in range(K):
        out[f"pA_{k}"], out[f"pB_{k}"] = pA[k], pB[k]
    feats = [c for c in CTX_COLS[at] if c != "location"]
    for f in feats:
        cats = sorted(set(A[f"ctx_{f}"].astype(str)) | set(B[f"ctx_{f}"].astype(str)))
        out[f"js_x_{f}"] = _js(_dist(A[f"ctx_{f}"].astype(str), cats), _dist(B[f"ctx_{f}"].astype(str), cats))
    cell_cols = [f"ctx_{c}" for c in BACKOFF[at][2]]
    ca = A[cell_cols].astype(str).agg("|".join, axis=1)
    cb = B[cell_cols].astype(str).agg("|".join, axis=1)
    cats = sorted(set(ca) | set(cb))
    out["n_cells"] = len(cats)
    out["js_x_cell"] = _js(_dist(ca, cats), _dist(cb, cats))
    out["frac_B_unseen_cell"] = float((~cb.isin(set(ca))).mean())
    # 맥락 구성으로 설명되는 라벨 차이: A 에서 맞춘 π_A(y|맥락) 를 B 샘플마다 적용해 평균
    levels = loco_levels(at, cfg)
    CA = ctx_frame(A, at)
    sel = select_prior_params(CA, yA, A[cfg["cv"]["group"]], levels, K, cfg["prior"], seed)
    pm = PriorTable(levels, K, cfg["prior"]["alpha"], sel["beta"], int(sel["n_min"])).fit(CA, yA)
    pB_hat = pm.predict_proba(ctx_frame(B, at), apply_T=False).mean(0)
    out["js_label_pred"] = _js(pB, pB_hat)
    out["explained"] = 1.0 - out["js_label_pred"] / out["js_label"] if out["js_label"] > 0 else np.nan
    for k in range(K):
        out[f"pBhat_{k}"] = pB_hat[k]
    return out


def run_shift(samples: pd.DataFrame, at: str, cfg: dict, cities: list[str], seed: int) -> pd.DataFrame:
    d = samples[(samples["agent_type"] == at) & usable(samples, cfg["labels"]["drop_ambiguous"])]
    g = {c: d[d["location"] == c].reset_index(drop=True) for c in cities}
    pairs = [("between", cities[0], cities[1]), ("between", cities[1], cities[0])]
    for i, c in enumerate(cities):
        h = vehicle_halves(g[c], seed + 10 + i).to_numpy()   # loco.run_loco 와 같은 seed → 같은 절반
        g[f"{c}#h0"], g[f"{c}#h1"] = g[c][h == 0].reset_index(drop=True), g[c][h == 1].reset_index(drop=True)
        pairs += [("within", f"{c}#h0", f"{c}#h1"), ("within", f"{c}#h1", f"{c}#h0")]
    rows = [{"agent_type": at, "condition": cond, "src": a, "dst": b, **pair_shift(g[a], g[b], at, cfg, seed)}
            for cond, a, b in pairs]
    return pd.DataFrame(rows)
