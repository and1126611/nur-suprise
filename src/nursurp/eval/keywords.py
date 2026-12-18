"""reasoning 텍스트 키워드 교차 확인 (설계서 9.4)."""
from __future__ import annotations

import re

import numpy as np


def compile_keywords(kw: dict) -> dict[str, re.Pattern]:
    return {g: re.compile("|".join(f"(?:{p})" for p in pats), re.IGNORECASE) for g, pats in kw.items()}


def match_groups(text: str, compiled: dict[str, re.Pattern]) -> dict[str, bool]:
    return {g: bool(p.search(text or "")) for g, p in compiled.items()}


def window_text(reasoning: dict[int, str], frame: int, hz: float, before_s: float = 1.0,
                after_s: float = 3.0) -> str:
    lo, hi = frame - int(round(before_s * hz)), frame + int(round(after_s * hz))
    return " ".join(t for f, t in sorted(reasoning.items()) if lo <= f <= hi)


def clip_text(reasoning: dict[int, str]) -> str:
    return " ".join(t for _, t in sorted(reasoning.items()))


def hit_matrix(texts: list[str], compiled: dict[str, re.Pattern]) -> dict[str, np.ndarray]:
    out = {g: np.zeros(len(texts), bool) for g in compiled}
    for i, t in enumerate(texts):
        for g, hit in match_groups(t, compiled).items():
            out[g][i] = hit
    out["any"] = np.any(np.stack([out[g] for g in compiled]), axis=0) if compiled else np.zeros(len(texts), bool)
    return out
