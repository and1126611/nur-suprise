"""스키마 경로로 dict/객체에서 값을 꺼내는 범용 접근자와 기하 변환기."""
from __future__ import annotations

from typing import Any

import numpy as np

_MISSING = object()


def get_field(obj: Any, path: str | None, default: Any = None) -> Any:
    """'a.b.0.c' 형식 경로로 dict 키 / 리스트 인덱스 / 객체 속성을 차례로 따라간다."""
    if path is None or obj is None:
        return default
    cur = obj
    for tok in str(path).split("."):
        if cur is None:
            return default
        if isinstance(cur, dict):
            if tok in cur:
                cur = cur[tok]
            elif tok.lstrip("-").isdigit() and int(tok) in cur:
                cur = cur[int(tok)]
            else:
                return default
        elif isinstance(cur, (list, tuple, np.ndarray)) and tok.lstrip("-").isdigit():
            i = int(tok)
            if -len(cur) <= i < len(cur):
                cur = cur[i]
            else:
                return default
        else:
            v = getattr(cur, tok, _MISSING)
            if v is _MISSING:
                return default
            cur = v
    return cur


def as_list(layer: Any) -> list[tuple[Any, Any]]:
    """레이어 → [(키 또는 None, 원소)]. dict 이면 (id, 값), 리스트면 (None, 값)."""
    if layer is None:
        return []
    if isinstance(layer, dict):
        return list(layer.items())
    if hasattr(layer, "values") and callable(layer.values) and not isinstance(layer, np.ndarray):
        try:
            return [(None, v) for v in layer.values()]
        except TypeError:
            pass
    return [(None, v) for v in list(layer)]


def as_float(v: Any) -> float:
    if v is None:
        return float("nan")
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def as_xy(g: Any) -> np.ndarray | None:
    """다양한 기하 표현을 (N,2) float 배열로.

    지원: shapely Polygon/LineString, nuPlan 계열 경로(.discrete_path), {'x':[],'y':[]},
    점 객체 리스트(.x/.y), dict 리스트({'x','y'}), (N,>=2) 숫자 배열.
    """
    if g is None:
        return None
    if hasattr(g, "exterior"):
        return np.asarray(g.exterior.coords, dtype=float)[:, :2]
    if hasattr(g, "discrete_path"):
        return as_xy(list(g.discrete_path))
    if hasattr(g, "coords") and not isinstance(g, dict):
        return np.asarray(g.coords, dtype=float)[:, :2]
    if isinstance(g, dict):
        if "x" in g and "y" in g and np.ndim(g["x"]) == 1:
            return np.stack([np.asarray(g["x"], float), np.asarray(g["y"], float)], 1)
        for k in ("coords", "points", "polygon", "exterior", "path", "baseline_path"):
            if k in g:
                return as_xy(g[k])
        return None
    if isinstance(g, (list, tuple)) and len(g) and not np.isscalar(g[0]):
        first = g[0]
        if hasattr(first, "x") and hasattr(first, "y") and not isinstance(first, (list, tuple, np.ndarray)):
            return np.array([[p.x, p.y] for p in g], dtype=float)
        if isinstance(first, dict) and "x" in first:
            return np.array([[p["x"], p["y"]] for p in g], dtype=float)
    try:
        a = np.asarray(g, dtype=float)
    except (TypeError, ValueError):
        return None
    if a.ndim == 2 and a.shape[1] >= 2:
        return a[:, :2]
    return None


def key_tree(obj: Any, depth: int = 0, max_depth: int = 4, max_items: int = 3) -> list[str]:
    """Day 0 점검용: 객체의 키/속성 트리를 사람이 읽을 수 있게 펼친다."""
    pad = "  " * depth
    lines: list[str] = []
    if depth > max_depth:
        return [pad + "…"]
    if isinstance(obj, dict):
        for i, (k, v) in enumerate(obj.items()):
            if i >= 40:
                lines.append(pad + f"… ({len(obj)} keys)")
                break
            lines.append(pad + f"{k!r}: {_short(v)}")
            if isinstance(v, (dict, list, tuple)) or _has_attrs(v):
                lines += key_tree(v, depth + 1, max_depth, max_items)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj[:max_items]):
            lines.append(pad + f"[{i}]: {_short(v)}")
            if isinstance(v, (dict, list, tuple)) or _has_attrs(v):
                lines += key_tree(v, depth + 1, max_depth, max_items)
        if len(obj) > max_items:
            lines.append(pad + f"… (len={len(obj)})")
    elif _has_attrs(obj):
        for k in [a for a in vars(obj) if not a.startswith("_")][:40]:
            v = getattr(obj, k)
            lines.append(pad + f".{k}: {_short(v)}")
            if isinstance(v, (dict, list, tuple)) or _has_attrs(v):
                lines += key_tree(v, depth + 1, max_depth, max_items)
    return lines


def _has_attrs(v: Any) -> bool:
    return hasattr(v, "__dict__") and not isinstance(v, type) and not callable(v)


def _short(v: Any) -> str:
    t = type(v).__name__
    if isinstance(v, np.ndarray):
        return f"ndarray{v.shape} {v.dtype}"
    if isinstance(v, (list, tuple, dict)):
        return f"{t}(len={len(v)})"
    s = repr(v)
    return f"{t} = {s[:60]}"
