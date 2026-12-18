"""Surprise v2 개발 세트 표 만들기: 샘플 표(v1 점수 + 인과 특징 + 객체 E1)와 클립 표(E1/E2/E3, n_near).

블라인드 유지: dev_clips.csv 는 검토 풀 188개를 이미 뺀 목록이고, 여기서는 그 클립만 읽는다.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

V1_SCORE_KEY = "4279cecbd8"
OUT = Path("data/runs/surprise_v2")
WEAK_GROUPS = ["kw_unexpected", "kw_pedestrian_violation", "kw_yield_conflict", "kw_extra"]
E2_FRAMES = (70, 200)  # 미니 폐루프는 key frame 100 부터 10초. 직전 3초 포함


def load_tables(root: Path = OUT) -> tuple[pd.DataFrame, pd.DataFrame]:
    dev = pd.read_csv(root / "dev_clips.csv")
    cf = root / "clipfeat"
    clips = pd.read_parquet(cf / "clips.parquet").merge(dev, on="clip_token", how="inner")
    clips["e1"] = clips["e1C"]
    clips["e3"] = clips[[c for c in WEAK_GROUPS if c in clips]].sum(axis=1) > 0
    ml = root / "miniloop_dev" / "results.parquet"
    if ml.exists():
        r = pd.read_parquet(ml)
        r["e2"] = r["near_event"].astype(bool) | r["collision_at_fault_dynamic"].astype(bool)
        clips = clips.merge(r[["clip_token", "e2"]], on="clip_token", how="left")
    sc = pd.read_parquet(Path("data/cache/score") / V1_SCORE_KEY / "scores.parquet")
    sc = sc[sc.clip_token.isin(set(clips.clip_token))]
    sf = pd.read_parquet(cf / "sample_feats.parquet").drop(columns=["clip_token", "track_id", "frame_idx"])
    smp = sc.merge(sf, on="sample_id", how="left")
    smp = smp.merge(clips[["clip_token", "part", "city"]], on="clip_token", how="left")
    return clips.reset_index(drop=True), smp.reset_index(drop=True)


def agg(smp: pd.DataFrame, col: str, how: str = "max", frames: tuple[int, int] | None = None) -> pd.Series:
    d = smp if frames is None else smp[smp.frame_idx.between(*frames)]
    g = d.groupby("clip_token")[col]
    if how == "max":
        return g.max()
    if how.startswith("top"):
        k = int(how[3:])
        return g.apply(lambda s: s.nlargest(k).mean())
    if how == "mean":
        return g.mean()
    raise ValueError(how)


def v1_baselines(clips: pd.DataFrame, smp: pd.DataFrame, seed: int) -> pd.DataFrame:
    c = clips.set_index("clip_token")
    c["b_v1_js"] = agg(smp, "js_pct")
    c["b_v1_js_raw"] = agg(smp, "js")
    c["b_v1_cue_nll"] = agg(smp, "nll_cue")
    c["b_v1_prior_nll"] = agg(smp, "nll_prior")
    c["b_speed_var"] = agg(smp, "speed_var")
    c["b_prox"] = -smp.groupby("clip_token")["gap_now"].min()  # 근접도만: t0 시점 최소 간격
    c["prox"] = c["b_prox"]  # D3 통제 변수
    c["b_n_near"] = c["n_near"].astype(float)
    c["b_random"] = np.random.default_rng(seed).random(len(c))
    return c.reset_index()


BASELINES = ["b_v1_js", "b_v1_js_raw", "b_v1_cue_nll", "b_v1_prior_nll", "b_speed_var",
             "b_prox", "b_n_near", "b_random"]
