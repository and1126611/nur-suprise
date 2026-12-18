"""parquet 캐시 읽기/쓰기.

규칙
- data/raw 는 읽기 전용. 이 모듈은 data/cache, data/runs 에만 쓴다.
- 경로: data/cache/<stage>/<cfg_hash>/part-<clip>.parquet (클립 단위) 또는 <name>.parquet (단일)
- 쓰기는 임시 파일 → os.replace 원자적 교체.
- pyarrow가 없으면 pickle로 대체 (테스트 환경용). 맥 실행 환경에는 pyarrow가 있어야 한다.
"""
from __future__ import annotations

import os
import tempfile
import warnings
from pathlib import Path

import pandas as pd

try:
    import pyarrow  # noqa: F401
    HAS_PARQUET = True
except ImportError:  # pragma: no cover - 환경 의존
    HAS_PARQUET = False

EXT = ".parquet" if HAS_PARQUET else ".pkl"


def _norm(path: str | Path) -> Path:
    p = Path(path)
    if p.suffix in (".parquet", ".pkl"):
        p = p.with_suffix(EXT)
    return p


def write_table(df: pd.DataFrame, path: str | Path) -> Path:
    p = _norm(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=p.parent, suffix=".tmp")
    os.close(fd)
    try:
        if HAS_PARQUET:
            df.to_parquet(tmp, index=False)
        else:
            warnings.warn("pyarrow 없음: pickle로 저장합니다", stacklevel=2)
            df.to_pickle(tmp)
        os.replace(tmp, p)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return p


def read_table(path: str | Path) -> pd.DataFrame:
    p = _norm(path)
    return pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_pickle(p)


def exists(path: str | Path) -> bool:
    return _norm(path).exists()


def read_parts(directory: str | Path) -> pd.DataFrame:
    d = Path(directory)
    parts = sorted(d.glob(f"part-*{EXT}"))
    if not parts:
        raise FileNotFoundError(f"no parts in {d}")
    return pd.concat([read_table(p) for p in parts], ignore_index=True)


def stage_dir(cache_root: str | Path, stage: str, key: str) -> Path:
    return Path(cache_root) / stage / key
