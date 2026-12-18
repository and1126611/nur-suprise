"""맥락 희귀성이 위험 맵 위에 위험 검출력을 더하는가 (탐색, 2026-12-16; 설계 문서 9절 R1 앞당김).

  python scripts/49_rarity_check.py [--n-boot 200]

출력 data/runs/surprise_v2/regionmap/rarity_check.csv (모델 비교), rarity_tiers.csv (층별 비율·O/E)
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nursurp.context.features import CTX_COLS  # noqa: E402
from nursurp.v2 import risk as RK  # noqa: E402
from nursurp.v2.bench import OUT  # noqa: E402

warnings.filterwarnings("ignore")
O = OUT / "regionmap"
TIERS = ["흔함", "희소", "매우 희소", "단일", "선택에 없음"]


def tier(n):
    return np.select([n >= 500, n >= 20, n >= 2, n == 1], TIERS[:4], TIERS[4])


def load():
    lt = pd.read_parquet(OUT / "longtail/samples.parquet")[["sample_id", "agent_type", "part", "city", "log_name", "e1_obj"]]
    sm = pd.read_parquet("data/cache/samples/4b6d07f307/samples.parquet")
    rf = pd.read_parquet(OUT / "risk/risk_feats.parquet")
    rf["risk"] = RK.assign_regions(rf)
    d = lt.merge(sm[["sample_id"] + [c for c in sm.columns if c.startswith("ctx_")]], on="sample_id").merge(
        rf[["sample_id", "risk", "caution_now", "new_caution"]], on="sample_id")
    d["cell"] = ""
    for ty in ["vehicle", "pedestrian"]:
        m = d.agent_type == ty
        d.loc[m, "cell"] = d.loc[m, [f"ctx_{c}" for c in CTX_COLS[ty]]].astype(str).agg("|".join, axis=1)
    cnt = d[d.part == "select"].groupby(["agent_type", "cell"]).size()
    d["n_sel"] = pd.MultiIndex.from_frame(d[["agent_type", "cell"]]).map(cnt.to_dict()).fillna(0).to_numpy() if False else \
        [cnt.get((a, c), 0) for a, c in zip(d.agent_type, d.cell)]
    d["tier"] = tier(np.asarray(d.n_sel))
    return d


def fit_eval(S, C, cols, y):
    enc = OneHotEncoder(handle_unknown="ignore").fit(S[cols].astype(str))
    m = LogisticRegression(C=10.0, max_iter=2000).fit(enc.transform(S[cols].astype(str)), S[y])
    return m.predict_proba(enc.transform(C[cols].astype(str)))[:, 1]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n-boot", type=int, default=200); a = ap.parse_args()
    d = load()
    d["ty_risk"] = d.agent_type + "|" + d.risk
    d["ty_tier"] = d.agent_type + "|" + d.tier
    rows, trows = [], []
    rng = np.random.default_rng(0)
    for tgt, dom in [("new_caution", ~d.caution_now.astype(bool)), ("e1_obj", d.e1_obj.notna())]:
        D = d[dom].copy(); D[tgt] = D[tgt].astype(int)
        S, C = D[D.part == "select"], D[D.part == "check"].copy()
        p0 = fit_eval(S, C, ["ty_risk"], tgt)
        p1 = fit_eval(S, C, ["ty_risk", "ty_tier"], tgt)
        y = C[tgt].to_numpy()
        ll = lambda p: -(y * np.log(np.clip(p, 1e-9, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-9, 1)))
        gain = ll(p0) - ll(p1)          # >0 = 희귀성 추가가 좋음
        logs = C.log_name.unique(); idx = {lg: np.flatnonzero(C.log_name.to_numpy() == lg) for lg in logs}
        B = []
        for _ in range(a.n_boot):
            pk = np.concatenate([idx[lg] for lg in rng.choice(logs, len(logs))])
            B.append(gain[pk].sum() / ll(p0)[pk].sum())
        k = int(0.05 * len(C))
        def recall(p):   # 동점은 무작위로 깨기
            o = np.lexsort((rng.random(len(p)), -p))[:k]
            return y[o].sum() / max(y.sum(), 1)
        r0, r1 = np.mean([recall(p0) for _ in range(20)]), np.mean([recall(p1) for _ in range(20)])
        row = {"target": tgt, "n_check": len(C), "events_check": int(y.sum()), "rel_gain": gain.sum() / ll(p0).sum(),
               "lo": np.quantile(B, 0.025), "hi": np.quantile(B, 0.975), "recall5_risk": r0, "recall5_risk_rarity": r1}
        for city, g in C.assign(g=gain, l0=ll(p0)).groupby("city"):
            row[f"rel_gain_{city}"] = g.g.sum() / g.l0.sum()
        rows.append(row)
        # 층별 관측 / 위험만 모델 기대 (점검 부분), 유형별
        C["p0"] = p0
        for (ty, t), g in C.groupby(["agent_type", "tier"]):
            obs, exp = g[tgt].sum(), g.p0.sum()
            trows.append({"target": tgt, "type": ty, "tier": t, "n": len(g), "share": len(g) / (C.agent_type == ty).sum(),
                          "events": int(obs), "rate": obs / len(g), "O_over_E": obs / exp if exp > 0 else np.nan})
    R, T = pd.DataFrame(rows), pd.DataFrame(trows)
    T["tier"] = pd.Categorical(T.tier, TIERS); T = T.sort_values(["target", "type", "tier"])
    R.to_csv(O / "rarity_check.csv", index=False); T.to_csv(O / "rarity_tiers.csv", index=False)
    pd.set_option("display.width", 220)
    print(R.round(4).to_string(index=False)); print(); print(T.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
