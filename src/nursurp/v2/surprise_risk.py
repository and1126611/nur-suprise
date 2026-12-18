"""Surprise 와 위험도를 서로 다른 두 축으로 계산한다 (2026-12-15 정의).

Surprise 축: 맥락 항(사전확률 P_prior)과 단서 항(동작 P_cue)만 쓴다. 거리·TTC 등 위험 정보는 넣지 않는다.
위험도 축: ego 와의 거리·TTC·사건만 쓴다. 행동 확률은 넣지 않는다.

Surprise 두 항 (유형별 백분위로 0~1 정규화해서 조합)
  사후(retro, 실제 행동 y 필요)
    ctx = −log P_prior(y)              맥락 기준으로 얼마나 뜻밖이었나
    cue = −log P_cue(y)                동작 기준으로 얼마나 뜻밖이었나
  실시간(online, y 불필요)
    ctx = KL(P_cue ‖ P_prior)          동작이 예상하는 행동이 맥락 예상에서 벗어난 정도
    cue = H(P_cue)                     동작 자체의 불확실성 (행동이 곧 바뀔 수 있음)
  두 항의 결합 규칙 (COMBOS)
    ctx, cue (단독) / sum (평균) / max (어느 쪽이든) / min (둘 다) / diff (맥락 쪽 − 단서 쪽) / js (두 예측의 불일치)
  2×2 칸 (유형별 분위수 cell_q 를 넘으면 '높음')
    평범(둘 다 낮음) / 맥락 위반(ctx 만 높음) / 단서 위반(cue 만 높음) / 롱테일(둘 다 높음)

위험도 (RISK)
  t0 시점(미래 안 봄): gap_now, ttc_now, rel_w = exp(−gap/σ)·min(1, τ/TTC), risk_now_high (gap < high_gap 또는 TTC < high_ttc)
  결과(t0 이후 3초): gap_w, ttc_w (창 안 최소), near_out (창 안 gap < high_gap 또는 TTC < high_ttc), e1_obj (이 객체의 E1 사건)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

K = 4
EPS = 1e-6
COMBOS = ["ctx", "cue", "sum", "max", "min", "diff", "js"]
CELLS = ["평범", "맥락 위반", "단서 위반", "롱테일"]


def _P(d: pd.DataFrame, pre: str) -> np.ndarray:
    P = np.clip(d[[f"{pre}_{k}" for k in range(K)]].to_numpy(float), EPS, None)
    return P / P.sum(1, keepdims=True)


def _kl(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    return (p * (np.log(p) - np.log(q))).sum(1)


def _js(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    m = 0.5 * (p + q)
    return 0.5 * _kl(p, m) + 0.5 * _kl(q, m)


def _pct(d: pd.DataFrame, x: np.ndarray) -> np.ndarray:
    """유형별 백분위 (0~1, 높을수록 놀람)."""
    return pd.Series(x, index=d.index).groupby(d["agent_type"].to_numpy()).rank(pct=True).to_numpy()


def surprise_terms(d: pd.DataFrame) -> pd.DataFrame:
    """d: pp_0..3 (사전확률), pc_0..3 (단서), label, agent_type. 반환: 두 항의 원값 (사후·실시간)."""
    Pp, Pc = _P(d, "pp"), _P(d, "pc")
    i = np.arange(len(d))
    y = d["label"].to_numpy()
    has_y = ~pd.isna(y)
    yi = np.where(has_y, y, 0).astype(int)
    out = pd.DataFrame(index=d.index)
    out["retro_ctx_raw"] = np.where(has_y, -np.log(Pp[i, yi]), np.nan)
    out["retro_cue_raw"] = np.where(has_y, -np.log(Pc[i, yi]), np.nan)
    out["online_ctx_raw"] = _kl(Pc, Pp)
    out["online_cue_raw"] = -(Pc * np.log(Pc)).sum(1)
    out["js_raw"] = _js(Pp, Pc)
    return out


def combine(d: pd.DataFrame, raw: pd.DataFrame, cell_q: float) -> pd.DataFrame:
    """두 항을 유형별 백분위로 맞춘 뒤 모든 결합 규칙과 2×2 칸을 만든다."""
    out = pd.DataFrame(index=d.index)
    js = _pct(d, raw["js_raw"].to_numpy())
    for mode in ["retro", "online"]:
        c = _pct(d, raw[f"{mode}_ctx_raw"].to_numpy())
        u = _pct(d, raw[f"{mode}_cue_raw"].to_numpy())
        out[f"{mode}_ctx"], out[f"{mode}_cue"] = c, u
        out[f"{mode}_sum"] = (c + u) / 2
        out[f"{mode}_max"] = np.maximum(c, u)
        out[f"{mode}_min"] = np.minimum(c, u)
        out[f"{mode}_diff"] = c - u
        out[f"{mode}_js"] = js
        hc, hu = c >= cell_q, u >= cell_q
        cell = np.select([hc & hu, hc & ~hu, ~hc & hu], [CELLS[3], CELLS[1], CELLS[2]], CELLS[0])
        out[f"{mode}_cell"] = np.where(np.isnan(c) | np.isnan(u), None, cell)
    return out


def risk_terms(d: pd.DataFrame, sigma_m: float, tau_s: float, high_gap_m: float, high_ttc_s: float) -> pd.DataFrame:
    """위험도: 거리·TTC·사건만 사용 (행동 확률은 쓰지 않음)."""
    g = d["gap_now"].astype(float).fillna(1e3).clip(lower=0)
    t = d["ttc_now"].astype(float).fillna(1e3).clip(lower=1e-3)
    gw = d["gap_w"].astype(float).fillna(1e3)
    tw = d["ttc_w"].astype(float).fillna(1e3)
    out = pd.DataFrame(index=d.index)
    out["gap_now"], out["ttc_now"], out["gap_w"], out["ttc_w"] = g, t, gw, tw
    out["rel_w"] = np.exp(-g / sigma_m) * np.minimum(1.0, tau_s / t)
    out["risk_now_high"] = (g < high_gap_m) | (t < high_ttc_s)
    out["near_out"] = (gw < high_gap_m) | (tw < high_ttc_s)
    out["e1_obj"] = d["e1C_obj"].fillna(0).to_numpy() > 0
    return out


def build(d: pd.DataFrame, p: dict) -> pd.DataFrame:
    """샘플마다 Surprise 두 항·모든 조합·2×2 칸과 위험도를 한 표로."""
    raw = surprise_terms(d)
    comb = combine(d, raw, p["cell_q"])
    risk = risk_terms(d, p["sigma_m"], p["tau_s"], p["high_gap_m"], p["high_ttc_s"])
    keep = [c for c in ["sample_id", "clip_token", "log_name", "agent_type", "track_id", "frame_idx", "label",
                        "city", "part"] if c in d]
    return pd.concat([d[keep], raw, comb, risk], axis=1)
