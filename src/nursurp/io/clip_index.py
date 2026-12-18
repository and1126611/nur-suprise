"""로컬 클립 인덱스와 서브셋 선택 규칙 (설계서 2.5)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from nursurp.io.fields import get_field
from nursurp.io.loader import canonical_location, load_metadata


def find_clip_dirs(raw_root: str | Path) -> list[Path]:
    return sorted(p.parent for p in Path(raw_root).rglob("metadata.json"))


def build_clip_index(raw_root: str | Path, sch: dict) -> pd.DataFrame:
    rows = []
    ms = sch["metadata"]
    for d in find_clip_dirs(raw_root):
        meta = load_metadata(d, sch)
        rel = d.relative_to(raw_root).parts
        split = next((s for s in ("train", "validation", "test") if s in rel), "unknown")
        token = get_field(meta, ms.get("token")) or d.name
        rows.append({
            "clip_token": str(token), "clip_dir": str(d), "split": split,
            "location": canonical_location(get_field(meta, ms.get("location"), "unknown"), sch),
            "location_raw": str(get_field(meta, ms.get("location"), "unknown")),
            "log_name": str(get_field(meta, ms.get("log_name"), token)),
            "scenario_type": str(get_field(meta, ms.get("scenario_type"), "unknown")),
        })
    df = pd.DataFrame(rows)
    if len(df):
        df = df[df["split"] != "test"].reset_index(drop=True)  # test 는 정답 없음
    return df


def select_subset(index: pd.DataFrame, n_max: int, seed: int,
                  min_per_city: int = 0) -> pd.DataFrame:
    """location 층화 무작위 선택. 상위 2개 도시는 min_per_city 이상을 우선 확보."""
    if len(index) <= n_max:
        return index.copy()
    rng = np.random.default_rng(seed)
    idx = index.sample(frac=1.0, random_state=int(rng.integers(1 << 31))).reset_index(drop=True)
    top2 = idx["location"].value_counts().index[:2]
    chosen = []
    for city in top2:
        chosen.append(idx[idx["location"] == city].head(min_per_city))
    chosen = pd.concat(chosen) if chosen else idx.head(0)
    rest = idx.drop(chosen.index)
    frac = (n_max - len(chosen)) / max(len(rest), 1)
    if frac > 0:
        strat = rest.groupby("location").sample(frac=min(frac, 1.0), random_state=seed)
        chosen = pd.concat([chosen, strat])
    return chosen.head(n_max).sort_values("clip_token").reset_index(drop=True)
