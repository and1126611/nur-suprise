"""기대 위반 P3: H1 직교성 · H3 강건성 (configs/expviol.yaml).

  python scripts/59_ev_h1h3.py [--workers 10]

H1: 위반 수준(V_L1 유형별 분위 <80 / 80–95 / ≥95) × 구역·도시·시간대·위험 영역 Cramér's V (점검 부분). 보조: V_L1_excess, D, A 도 같은 방식.
H3: 대안 모델(풀링, HistGradientBoosting) V_L1 5-fold OOF → 현행과 Kendall τ; 도시별(select 부분만 학습) 두 모델의 점검 샘플 V_L1 τ.
출력 data/runs/expviol/: h1.csv, h3.csv
"""
from __future__ import annotations

import argparse
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import kendalltau
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nursurp.v2 import expviol as EV  # noqa: E402
from nursurp.v2 import risk as RK  # noqa: E402

OUT = Path("data/runs/expviol")
G = {}


def load():
    sys.argv = sys.argv[:1]
    import importlib.util
    spec = importlib.util.spec_from_file_location("bk", "scripts/56_ev_bk.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m.load()


def init():
    warnings.filterwarnings("ignore")
    G["d"], G["groups"] = load()


def lp(x):
    return np.log(np.clip(x[[f"pp_{k}" for k in range(4)]].to_numpy(float), 1e-6, None))


def task(args):
    kind, ty, key = args
    d, groups = G["d"], G["groups"]
    cols = [c for v in groups.values() for c in v]
    g = d[d.agent_type == ty]
    cols = [c for c in cols if g[c].nunique(dropna=True) > 1]
    if kind in ("pool", "hgb"):
        tr, te = g[g.model_fold != key], g[g.model_fold == key]
    else:   # city: select 부분의 해당 도시로 학습, 점검 부분 전체 예측
        tr, te = g[(g.part == "select") & (g.city == key)], g[g.part == "check"]
    y = tr.label.to_numpy(int)
    if kind == "hgb":
        Xtr = np.hstack([lp(tr), tr[cols].to_numpy(float)]); Xte = np.hstack([lp(te), te[cols].to_numpy(float)])
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=0).fit(Xtr, y)
        P = np.full((len(te), 4), 1e-6); P[:, m.classes_.astype(int)] = m.predict_proba(Xte); P /= P.sum(1, keepdims=True)
    else:
        P = EV.joint_proba(lp(tr), y, lp(te), tr[cols], te[cols], interact=(kind != "pool"))
    return kind, ty, key, te.sample_id.to_numpy(), EV.nll(P, te.label.to_numpy(int))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=10); a = ap.parse_args()
    b = pd.read_parquet(OUT / "bk.parquet")
    T = pd.read_parquet(OUT / "temporal.parquet")[["sample_id", "A", "S_tmax"]]
    ctx = pd.read_parquet("data/cache/samples/4b6d07f307/context_features.parquet")[["sample_id", "ctx_v_zone", "ctx_p_zone", "ctx_tod"]]
    rf = pd.read_parquet("data/runs/surprise_v2/risk/risk_feats.parquet")
    rf["region"] = RK.assign_regions(rf).to_numpy()
    d = b.merge(T, on="sample_id", how="left").merge(ctx, on="sample_id", how="left").merge(rf[["sample_id", "region"]], on="sample_id", how="left")
    c = d[d.part == "check"].copy()

    # H1
    h1 = []
    for ty, g in c.groupby("agent_type"):
        zone = g.ctx_v_zone if ty == "vehicle" else g.ctx_p_zone
        for sc in ["V_L1", "V_L1_excess", "D", "A", "S_tmax"]:
            q = g[sc].rank(pct=True)
            tier = np.where(q >= 0.95, "≥95", np.where(q >= 0.80, "80–95", "<80"))
            for nm, other in [("구역", zone), ("도시", g.city), ("시간대", g.ctx_tod), ("위험 영역", g.region)]:
                h1.append(dict(type=ty, score=sc, against=nm, cramers_v=EV.cramers_v(tier, other.fillna("NA"))))
    h1 = pd.DataFrame(h1); h1["pass"] = h1.cramers_v < 0.2
    h1.to_csv(OUT / "h1.csv", index=False)

    # H3
    folds = sorted(d.model_fold.unique()) if "model_fold" in d else None
    G0 = load()[0]
    folds = sorted(G0.model_fold.unique())
    tasks = [(k, ty, f) for k in ["pool", "hgb"] for ty in ["vehicle", "pedestrian"] for f in folds]
    tasks += [("city", ty, ct) for ty in ["vehicle", "pedestrian"] for ct in sorted(G0.city.unique())]
    res = []
    with Pool(a.workers, initializer=init) as p:
        for r in p.imap_unordered(task, tasks):
            res.append(r)
    alt = {}
    for kind, ty, key, ids, s in res:
        nm = kind if kind != "city" else f"city_{key}"
        alt.setdefault(nm, []).append(pd.Series(s, index=ids))
    A_ = pd.DataFrame({k: pd.concat(v) for k, v in alt.items()})
    cc = c.set_index("sample_id")
    h3 = []
    for ty, g in cc.groupby("agent_type"):
        ids = g.index
        for nm in ["pool", "hgb"]:
            tau = kendalltau(g.V_L1, A_.loc[ids, nm]).statistic
            h3.append(dict(type=ty, test=f"모델: 현행 vs {nm}", tau=tau, pass_=tau >= 0.6, mean_nll_alt=A_.loc[ids, nm].mean(), mean_nll_cur=g.V_L1.mean()))
        cities = [k for k in A_.columns if k.startswith("city_")]
        tau = kendalltau(A_.loc[ids, cities[0]], A_.loc[ids, cities[1]]).statistic
        h3.append(dict(type=ty, test=f"도시: {cities[0][5:]} vs {cities[1][5:]} 학습", tau=tau, pass_=tau >= 0.5,
                       mean_nll_alt=A_.loc[ids, cities[0]].mean(), mean_nll_cur=A_.loc[ids, cities[1]].mean()))
    h3 = pd.DataFrame(h3); h3.to_csv(OUT / "h3.csv", index=False)
    pd.set_option("display.width", 220)
    print("== H1 Cramér's V (점검) ==")
    print(h1.pivot_table(index=["type", "score"], columns="against", values="cramers_v").round(3).to_string())
    print("\nH1 주 판정 (V_L1, 모두 < 0.2):", {ty: bool(g[g.score == "V_L1"]["pass"].all()) for ty, g in h1.groupby("type")})
    print("\n== H3 ==\n" + h3.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
