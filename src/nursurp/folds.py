"""로그 단위 fold 배정 (설계서 7.3). 같은 로그의 클립은 항상 같은 fold."""
from __future__ import annotations

import numpy as np
import pandas as pd


def assign_folds(groups: pd.Series, n_folds: int, seed: int, weights: pd.Series | None = None) -> pd.Series:
    """groups(행별 그룹 ID) → 행별 fold. 그룹을 섞은 뒤 샘플 수가 적은 fold 에 탐욕 배정."""
    w = (weights if weights is not None else pd.Series(1, index=groups.index)).groupby(groups).sum()
    rng = np.random.default_rng(seed)
    order = w.index.to_numpy()[rng.permutation(len(w))]
    order = sorted(order, key=lambda g: -w[g])  # 큰 그룹 먼저 (안정 정렬로 동률은 무작위 순서 유지)
    load = np.zeros(n_folds)
    gmap = {}
    for g in order:
        k = int(np.argmin(load))
        gmap[g] = k
        load[k] += w[g]
    return groups.map(gmap).astype("int8")


def assign_folds_holdout(groups: pd.Series, split: pd.Series, n_folds: int, seed: int,
                         holdout: str | None) -> pd.Series:
    """holdout split 의 행은 fold=-1 (교차적합 학습에서 제외), 나머지만 로그 단위로 fold 배정.
    공식 split 이 같은 로그(주행)를 나눠 가진 경우가 있어서(nuReasoning: validation 과 train part_4~10 의
    피츠버그 44개 로그), holdout split 에 나오는 로그의 다른 split 행도 fold=-1 로 보낸다.
    holdout 이 None 이거나 holdout 이 아닌 행이 없으면 전체에 assign_folds (이전 방식)."""
    hold = groups.isin(set(groups[split == holdout])) if holdout else pd.Series(False, index=groups.index)
    if not hold.any() or hold.all():
        return assign_folds(groups, n_folds, seed)
    out = pd.Series(-1, index=groups.index, dtype="int8")
    out[~hold] = assign_folds(groups[~hold], n_folds, seed)
    return out


def split_groups(groups: pd.Series, frac: float, seed: int) -> pd.Series:
    """그룹 단위로 frac 비율을 True(보정/검증용)로 표시."""
    u = np.array(sorted(groups.unique()))
    rng = np.random.default_rng(seed)
    k = max(1, int(round(frac * len(u)))) if len(u) > 1 else 0
    held = set(rng.choice(u, size=k, replace=False)) if k else set()
    return groups.isin(held)
