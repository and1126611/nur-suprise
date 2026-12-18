"""샘플 점수 → 클립 점수·랭킹 (설계서 8.2, 9.1 베이스라인 포함)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def clip_scores(scores: pd.DataFrame, min_samples: int = 5, seed: int = 0, n_random: int = 3,
                rank_by: str = "js") -> pd.DataFrame:
    """scores[sample_id, clip_token, js, nll_prior, nll_cue, speed_var, quadrant, ...] → 클립 표.

    s_js = max rank_by (동점이면 nll_prior + nll_cue 큰 샘플), s_js_top3 = 상위 3 평균
    rank_by = "js" (원값) 또는 "js_pct" (유형 안 백분위: 유형마다 JS 분포 꼬리가 달라 한 유형이 상위를
    독차지하는 것을 막는다). s_js_raw = 원래 JS 의 최댓값 (보고용)
    베이스라인: s_cue_nll = max nll_cue (B1), s_speed_var = max speed_var (B2), s_prior_nll (B3),
               s_random_<i> (B0, 시드별)
    """
    s = scores.copy()
    s["_tie"] = s["nll_prior"] + s["nll_cue"]
    s = s.sort_values(["clip_token", rank_by, "_tie"], ascending=[True, False, False])
    g = s.groupby("clip_token", sort=True)
    first = g.head(1).set_index("clip_token")
    out = pd.DataFrame({
        "n_samples": g.size(),
        "s_js": g[rank_by].max(),
        "s_js_top3": g[rank_by].apply(lambda v: v.nlargest(3).mean()),
        "s_cue_nll": g["nll_cue"].max(),
        "s_prior_nll": g["nll_prior"].max(),
        "s_speed_var": g["speed_var"].max(),
    })
    out["arg_sample_id"] = first["sample_id"]
    out["js_raw_max"] = g["js"].max()   # rank_ 열을 만들지 않도록 s_ 접두어를 쓰지 않음
    out["arg_quadrant"] = first["quadrant"]
    out["arg_agent_type"] = first["agent_type"]
    for c in ("location", "scenario_type", "log_name"):
        if c in s:
            out[c] = g[c].first()
    out = out[out["n_samples"] >= min_samples].copy()
    rng = np.random.default_rng(seed)
    for i in range(n_random):
        out[f"s_random_{i}"] = rng.random(len(out))
    for col in [c for c in out.columns if c.startswith("s_")]:
        out[f"rank_{col[2:]}"] = out[col].rank(ascending=False, method="first").astype(int)
    return out.reset_index()


def clip_scores_by_type(scores: pd.DataFrame, min_samples: int = 5, seed: int = 0, n_random: int = 3,
                        rank_by: str = "js") -> pd.DataFrame:
    """유형(agent_type)마다 그 유형 샘플만으로 클립 점수·순위를 따로 계산 (층화 검토 풀용).
    한 클립이 두 유형 모두에 나올 수 있다. 무작위 기준선도 그 유형 샘플이 있는 클립 안에서 뽑는다."""
    out = []
    for i, (at, g) in enumerate(scores.groupby("agent_type", sort=True)):
        c = clip_scores(g, min_samples, seed + 101 * (i + 1), n_random, rank_by)
        c.insert(1, "stratum", at)
        out.append(c)
    return pd.concat(out, ignore_index=True)


def top_k(clips: pd.DataFrame, method: str, k: int) -> pd.DataFrame:
    """method ∈ {'js', 'cue_nll', 'speed_var', 'prior_nll', 'random_0', ...}."""
    return clips.sort_values(f"rank_{method}").head(k)
