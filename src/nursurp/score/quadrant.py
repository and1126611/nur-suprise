"""실제 행동 기준 2×2 사분면 태그 (설계서 8.1)."""
from __future__ import annotations

import numpy as np

QUADRANTS = ("agree", "context_violation", "deceptive_cue", "longtail")


def assign_quadrant(p_prior: np.ndarray, p_cue: np.ndarray, y: np.ndarray) -> np.ndarray:
    """맞음 = argmax == 실제 라벨.

    prior✓ cue✓ → agree / prior✗ cue✓ → context_violation
    prior✓ cue✗ → deceptive_cue / prior✗ cue✗ → longtail
    """
    y = np.asarray(y, int)
    po = p_prior.argmax(1) == y
    co = p_cue.argmax(1) == y
    out = np.empty(len(y), dtype=object)
    out[po & co] = "agree"
    out[~po & co] = "context_violation"
    out[po & ~co] = "deceptive_cue"
    out[~po & ~co] = "longtail"
    return out


def assign_quadrant_soft(p_prior, p_cue, y, thr_prior: float, thr_cue: float) -> np.ndarray:
    """민감도 분석: p(y_true) ≥ 임계(훈련 fold 의 10 백분위수)를 '맞음'으로."""
    y = np.asarray(y, int)
    i = np.arange(len(y))
    po, co = p_prior[i, y] >= thr_prior, p_cue[i, y] >= thr_cue
    out = np.empty(len(y), dtype=object)
    out[po & co], out[~po & co], out[po & ~co], out[~po & ~co] = QUADRANTS
    return out
