"""Surprise 표시(high-surprise 객체) 규칙. 12_nps_eval 과 13_interaction 이 같이 쓴다."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd


def oof_scores(cfg: dict, keys: dict) -> pd.DataFrame:
    """학습 fold(≥0) out-of-fold 점수표. validation(holdout)은 포함하지 않는다."""
    from nursurp.score.compute import compute_scores
    from nursurp.utils.cache import read_table
    from nursurp.utils.cli import stage_path
    smp = read_table(stage_path(cfg, "samples", keys["samples"], "samples.parquet"))
    pr = read_table(stage_path(cfg, "prior", keys["prior"], "prior_probs.parquet"))
    cu = read_table(stage_path(cfg, "cue", keys["cue"], "cue_probs.parquet"))
    return compute_scores(smp, pr[pr["model_fold"] >= 0], cu[cu["model_fold"] >= 0])


def thresholds(sc: pd.DataFrame, q: float) -> dict:
    return {(at, m): float(g[m].quantile(q)) for at, g in sc.groupby("agent_type")
            for m in ("nll_cue", "nll_prior", "js")}


def _rng(token: str, salt: str) -> np.random.Generator:
    return np.random.default_rng(int(hashlib.md5(f"{token}|{salt}".encode()).hexdigest()[:8], 16))


def clip_flags(kf: pd.DataFrame, thr: dict, variants: dict, matched_random: bool = False) -> dict:
    """clip_token → {variant: set(track_id)}.
    variants: {name: (metric, types)}; metric 이 'random' 이면 sur_cue 와 같은 수를 무작위로 (12 의 random_ctrl).
    matched_random=True 이면 Surprise 변형마다 같은 수·같은 유형 풀에서 무작위로 고른 'rand_<name>' 을 추가."""
    out = {}
    for tok, g in kf.groupby("clip_token"):
        fl = {}
        for name, (metric, types) in variants.items():
            if metric == "random":
                continue
            kind = "now" if metric == "js" else "retro"
            h = g[(g["kind"] == kind) & g["agent_type"].isin(types)]
            t = np.array([thr[(at, metric)] for at in h["agent_type"]], float)
            fl[name] = set(h.loc[h[metric].to_numpy(float) >= t, "track_id"])
        now = g[g["kind"] == "now"]
        for name, (metric, types) in variants.items():
            if metric == "random":
                pool = sorted(set(now.loc[now["agent_type"].isin(types), "track_id"]))
                n = min(len(fl.get("sur_cue", ())), len(pool))
                rng = np.random.default_rng(int(hashlib.md5(tok.encode()).hexdigest()[:8], 16))   # 12 단계와 같은 시드
                fl[name] = set(rng.choice(pool, n, replace=False)) if n else set()
        if matched_random:
            for name, (metric, types) in variants.items():
                if metric == "random":
                    continue
                # 유형별로 수를 맞춘다 (차량을 표시한 수만큼 차량에서, 보행자는 보행자에서)
                picked = set()
                for at in types:
                    n_at = sum(1 for tid in fl[name] if tid in set(g.loc[g["agent_type"] == at, "track_id"]))
                    pool = sorted(set(now.loc[now["agent_type"] == at, "track_id"]))
                    n_at = min(n_at, len(pool))
                    if n_at:
                        picked |= set(_rng(tok, f"{name}|{at}").choice(pool, n_at, replace=False))
                fl[f"rand_{name}"] = picked
        out[tok] = fl
    return out
