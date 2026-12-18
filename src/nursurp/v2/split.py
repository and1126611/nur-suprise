"""개발 D: 학습 fold(0~4) 클립에서 블라인드 검토 풀 188개를 뺀 것. 로그 단위 선택용/점검용 분할."""
from __future__ import annotations

import numpy as np
import pandas as pd

from nursurp.utils.cfg import resolve

SAMPLES_KEY = "4b6d07f307"


def review_pool() -> set:
    """블라인드 키의 clip_token 열만 읽는다 (방법 매핑은 읽지 않음)."""
    return set(pd.read_parquet(resolve("data/runs/main/_blind_key.parquet"), columns=["clip_token"])["clip_token"])


def dev_clips(seed: int, select_frac: float) -> pd.DataFrame:
    s = pd.read_parquet(resolve(f"data/cache/samples/{SAMPLES_KEY}/samples.parquet"), columns=["clip_token", "fold"])
    train_tok = set(s.loc[s["fold"] >= 0, "clip_token"])
    ci = pd.read_parquet(resolve(f"data/cache/samples/{SAMPLES_KEY}/clip_index.parquet"))
    ci = ci[ci["clip_token"].isin(train_tok) & ~ci["clip_token"].isin(review_pool())].copy()
    logs = np.array(sorted(ci["log_name"].unique()))
    rng = np.random.default_rng(seed)
    sel = set(rng.choice(logs, int(round(len(logs) * select_frac)), replace=False))
    ci["part"] = np.where(ci["log_name"].isin(sel), "select", "check")
    ci["city"] = ci["location"].str.replace(" ", "_")
    return ci.reset_index(drop=True)


def miniloop_subset(d: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """도시 비율대로 층화해 n 개."""
    rng = np.random.default_rng(seed + 1)
    parts = []
    for city, g in d.groupby("city"):
        k = int(round(n * len(g) / len(d)))
        parts.append(g.iloc[rng.permutation(len(g))[:k]])
    return pd.concat(parts).reset_index(drop=True)
