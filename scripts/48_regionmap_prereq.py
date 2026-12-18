"""영역 맵 선행 실험 A·D (2026-12-16).

  python scripts/48_regionmap_prereq.py

A: 항별 입력 특징 목록 — 개발 샘플에서 결측률·고유값 수·위험 특징과의 상관(|ρ| 최대)을 표로. 위험 특징(간격·TTC·자차 상대)과
   |ρ| ≥ 0.5 이거나 정의상 자차 기하인 특징은 제외 후보로 표시.
D: 검정력 — 실시간 항 분위로 k×k 대리 영역을 만들어, 칸 기준(n ≥ 500, 신규 주의 ≥ 20, 점수 계산 부분 = 선택)을 만족하는
   칸 비율과 칸 중앙 표본에서 80% 검정력으로 검출 가능한 최소 향상 배율.
출력 data/runs/surprise_v2/regionmap/features.csv, power.csv
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nursurp.context.features import CTX_COLS  # noqa: E402
from nursurp.v2.bench import OUT  # noqa: E402

warnings.filterwarnings("ignore")
O = OUT / "regionmap"
RISK = ["gap2_now", "ttc2_now", "closing", "v_rel"]
EGO_GEOM = ("cue_ego_", "cue_int_")   # S8·S9 덧붙임 특징: 자차 기하·상호작용 → 위험과 순환


def main():
    lt = pd.read_parquet(OUT / "longtail/samples.parquet")[["sample_id", "agent_type", "label", "part", "on_ctx_q", "on_cue_q"]]
    sm = pd.read_parquet("data/cache/samples/4b6d07f307/samples.parquet")
    feat_cols = [c for c in sm.columns if c.startswith("ctx_") or c.startswith("cue_")]
    d = lt.merge(sm[["sample_id"] + feat_cols], on="sample_id", how="left")
    rf = pd.read_parquet(OUT / "risk/risk_feats.parquet")[["sample_id", "caution_now", "new_caution"] + RISK]
    d = d.merge(rf, on="sample_id", how="left")
    print("개발 샘플", len(d), "특징 결합률", round(d[feat_cols[0]].notna().mean(), 4))
    rows = []
    for ty in ["vehicle", "pedestrian"]:
        g = d[d.agent_type == ty]
        ctx = [f"ctx_{c}" for c in CTX_COLS[ty]]
        cue = [c for c in feat_cols if c.startswith("cue_")]
        for term, cols in [("맥락", ctx), ("단서", cue)]:
            for c in cols:
                x = g[c]
                num = pd.api.types.is_numeric_dtype(x) and x.nunique() > 12
                xr = x if num else x.astype("category").cat.codes.where(x.notna())
                rho = max(abs(spearmanr(xr, g[r], nan_policy="omit").statistic or 0) for r in RISK) if xr.notna().sum() > 100 and xr.nunique() > 1 else np.nan
                rows.append({"type": ty, "term": term, "feature": c, "kind": "연속" if num else "범주", "missing": x.isna().mean(),
                             "n_unique": int(x.nunique()), "max_abs_rho_risk": rho,
                             "exclude": bool((rho == rho and rho >= 0.5) or x.isna().mean() > 0.5 or x.nunique() <= 1 or c.startswith(EGO_GEOM))})
    F = pd.DataFrame(rows); F.to_csv(O / "features.csv", index=False)
    pd.set_option("display.width", 220)
    print(F.round(3).to_string(index=False))

    # D 검정력 (선택 부분, 지금 주의 아닌 샘플 = 신규 주의 정의역)
    P = []
    S = d[(d.part == "select") & ~d.caution_now.astype(bool)]
    for ty in ["vehicle", "pedestrian"]:
        g = S[S.agent_type == ty]; base = g.new_caution.mean()
        for k in [3, 4, 5, 6, 8, 10]:
            qc = np.minimum((g.on_ctx_q * k).astype(int), k - 1); qu = np.minimum((g.on_cue_q * k).astype(int), k - 1)
            c = g.groupby([qc, qu]).agg(n=("new_caution", "size"), ev=("new_caution", "sum"))
            ok = (c.n >= 500) & (c.ev >= 20)
            nmed = c.n.median()
            # 칸 vs 나머지 비율 비교, 양측 α=0.05, 검정력 0.8 에서 검출 가능한 최소 향상 배율 (정규 근사)
            z = norm.ppf(0.975) + norm.ppf(0.8)
            lift = 1 + z * np.sqrt(base * (1 - base) / nmed) / base
            P.append({"type": ty, "k_per_term": k, "cells": len(c), "base_rate": base, "cells_ok_frac": ok.mean(),
                      "cell_n_median": nmed, "cell_ev_median": c.ev.median(), "min_detectable_lift": lift})
    Pw = pd.DataFrame(P); Pw.to_csv(O / "power.csv", index=False)
    print(); print(Pw.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
