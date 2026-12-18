"""블라인드 검토 중간 분석 (interim).

검토가 일부만 끝났을 때, 지금까지 판정한 클립만으로 방법별 precision 을 **집계값으로만** 낸다.
- 스냅샷: 그 시점 review.csv 를 interim/<tag>/review_snapshot.csv 로 고정 (SHA256 기록).
- 잠금: 스냅샷에서 판정된 review_id 는 이후 바꾸지 않는다 (07b 검토 화면이 막고, 08 최종 분석이 확인).
  중간 결과를 본 뒤 앞 판정을 고치면 결과에 맞춰 판정한 셈이 되기 때문.
- 클립별 방법 매핑은 어떤 파일에도 쓰지 않는다 → 남은 클립의 블라인드 유지.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import bootstrap_prop_diff, wilson_ci

SNAP_NAME = "review_snapshot.csv"
LOCK_COLS = ["verdict", "category", "key_agent", "ego_relevant", "note"]


def unblind_partial(review: pd.DataFrame, key: pd.DataFrame) -> pd.DataFrame:
    """판정된 행만 clip_token 별로."""
    r = review.copy()
    r["verdict"] = pd.to_numeric(r["verdict"], errors="coerce")
    r = r[r["verdict"].notna()]
    tok = key.drop_duplicates("review_id").set_index("review_id")["clip_token"]
    r["clip_token"] = r["review_id"].map(tok)
    return r.set_index("clip_token")


def interim_table(clips: pd.DataFrame, rv: pd.DataFrame, methods: list[str], k: int,
                  n_boot: int = 10000, ci: float = 0.90, seed: int = 0) -> pd.DataFrame:
    """각 방법 top-k 중 판정된 클립만으로 precision (strict: verdict 2, lenient: verdict ≥1)."""
    rows, hs, hl = [], {}, {}
    for m in methods:
        ids = clips.sort_values(f"rank_{m}")["clip_token"].head(k).tolist()
        v = rv["verdict"].reindex(ids).dropna()
        s, l = (v >= 2).to_numpy(float), (v >= 1).to_numpy(float)
        hs[m], hl[m] = s, l
        lo, hi = wilson_ci(int(s.sum()), len(s), ci)
        err = float((rv["category"].reindex(v.index) == "주석·추적 오류").mean()) if len(v) else float("nan")
        rows.append({"method": m, "k": len(ids), "n_reviewed": len(v),
                     "p_strict": s.mean() if len(s) else np.nan, "wilson_lo": lo, "wilson_hi": hi,
                     "p_lenient": l.mean() if len(l) else np.nan, "annot_error_rate": err})
    out = pd.DataFrame(rows)
    for tag, h in (("strict", hs), ("lenient", hl)):
        d = [bootstrap_prop_diff(h["js"], h[m], n_boot, ci, seed) if m != "js" and len(h[m]) and len(h["js"])
             else (np.nan, np.nan, np.nan) for m in out["method"]]
        out[f"js_minus_m_{tag}"] = [x[0] for x in d]
        out[f"js_minus_m_{tag}_lo"] = [x[1] for x in d]
        out[f"js_minus_m_{tag}_hi"] = [x[2] for x in d]
    return out


def locked_rows(run_dir: Path) -> pd.DataFrame:
    """모든 중간 스냅샷에서 판정된 행 (review_id → 고정 값). 없으면 빈 표."""
    snaps = sorted((Path(run_dir) / "interim").glob(f"*/{SNAP_NAME}"))
    parts = []
    for p in snaps:
        s = pd.read_csv(p, dtype=str).fillna("")
        parts.append(s[s["verdict"] != ""].assign(snapshot=p.parent.name))
    if not parts:
        return pd.DataFrame(columns=["review_id", *LOCK_COLS, "snapshot"])
    return pd.concat(parts).drop_duplicates("review_id", keep="first")


def check_locked(review: pd.DataFrame, run_dir: Path) -> list[str]:
    """스냅샷 이후 바뀐 잠긴 행의 review_id 목록 (비어 있으면 문제 없음)."""
    lk = locked_rows(run_dir)
    if lk.empty:
        return []
    cur = review.astype(str).replace("nan", "").set_index("review_id")
    bad = []
    for r in lk.itertuples(index=False):
        row = cur.loc[str(r.review_id)] if str(r.review_id) in cur.index else None
        if row is None or any(str(row[c]) != str(getattr(r, c)) for c in LOCK_COLS):
            bad.append(str(r.review_id))
    return bad
