"""영역 맵 M3: 조합 맵과 위험의 관련성 (기준은 decisions.csv 2026-12-16 'M3 세부 사전 고정').

  python scripts/52_regionmap_m3.py [--n-boot 200 --n-perm 500]

출력 data/runs/surprise_v2/regionmap/: m3_models.csv, m3_mi.csv, m3_cells.csv, m3_verdict.csv
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nursurp.v2 import risk as RK  # noqa: E402
from nursurp.v2.bench import OUT  # noqa: E402

warnings.filterwarnings("ignore")
O = OUT / "regionmap"
RETRO = {"vehicle": ("맥락·사후|트리", "단서·사후(초과)|트리"), "pedestrian": ("맥락·사후|분위6", "단서·사후(초과)|분위6")}


def load():
    a = pd.read_parquet(O / "m1_assign.parquet")
    m2 = pd.read_parquet(O / "m2_assign.parquet")[["sample_id", "c", "u", "cu"]]
    lt = pd.read_parquet(OUT / "longtail/samples.parquet")[["sample_id", "part", "city", "log_name", "e1_obj"]]
    rf = pd.read_parquet(OUT / "risk/risk_feats.parquet")
    rf["risk"] = RK.assign_regions(rf)
    d = a.merge(m2, on="sample_id").merge(lt, on="sample_id").merge(
        rf[["sample_id", "risk", "caution_now", "new_caution", "new_threat"]], on="sample_id")
    d = d[~d.caution_now.astype(bool)].copy()
    d["type"] = d.agent_type
    rc = np.where(d.type == "vehicle", d[RETRO["vehicle"][0]], d[RETRO["pedestrian"][0]])
    ru = np.where(d.type == "vehicle", d[RETRO["vehicle"][1]], d[RETRO["pedestrian"][1]])
    d["rcu"] = "rc" + pd.Series(rc, index=d.index).astype(int).astype(str) + "|ru" + pd.Series(ru, index=d.index).astype(int).astype(str)
    return d


def logit_ll(S, C, cols, y):
    if not cols:
        p = np.full(len(C), S[y].mean())
    else:
        enc = OneHotEncoder(handle_unknown="ignore").fit(S[cols].astype(str))
        m = LogisticRegression(C=10.0, max_iter=3000).fit(enc.transform(S[cols].astype(str)), S[y])
        p = m.predict_proba(enc.transform(C[cols].astype(str)))[:, 1]
    t = C[y].to_numpy()
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return -(t * np.log(p) + (1 - t) * np.log(1 - p))


def boots(df, n, seed=0):
    rng = np.random.default_rng(seed)
    logs = df.log_name.unique(); idx = {lg: np.flatnonzero(df.log_name.to_numpy() == lg) for lg in logs}
    return [np.concatenate([idx[lg] for lg in rng.choice(logs, len(logs))]) for _ in range(n)]


def mi(x_codes, y_codes):
    j = pd.crosstab(x_codes, y_codes).to_numpy().astype(float); j /= j.sum()
    px, py = j.sum(1, keepdims=True), j.sum(0, keepdims=True)
    nz = j > 0
    return float((j[nz] * np.log(j[nz] / (px @ py)[nz])).sum())


def perm_within_log(y, logs, rng):
    y = y.copy()
    for idx in pd.Series(np.arange(len(y))).groupby(logs).groups.values():
        idx = np.asarray(idx); y[idx] = y[rng.permutation(idx)]
    return y


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n-boot", type=int, default=200); ap.add_argument("--n-perm", type=int, default=500); a = ap.parse_args()
    d = load()
    print("정의역(지금 주의 아님)", len(d), flush=True)
    rng = np.random.default_rng(0)
    models, mis, cells, ver = [], [], [], []
    for ty in ["vehicle", "pedestrian"]:
        g = d[d.type == ty]
        S, C = g[g.part == "select"], g[g.part == "check"]
        B = boots(C, a.n_boot)
        for y in ["new_caution", "new_threat", "e1_obj"]:
            SS, CC = (S[S[y].notna()], C[C[y].notna()])
            SS, CC = SS.assign(**{y: SS[y].astype(int)}), CC.assign(**{y: CC[y].astype(int)})
            BB = B if len(CC) == len(C) else boots(CC, a.n_boot)
            base = logit_ll(SS, CC, [], y)
            spec = {"+맥락": ["c"], "+단서": ["u"], "+두 항": ["c", "u"], "+조합 칸": ["cu"], "+조합 칸+희귀성": ["cu", "rarity"],
                    "사후 조합 칸": ["rcu"], "위험 영역": ["risk"], "위험 영역+조합 칸": ["risk", "cu"]}
            res = {}
            for nm, cols in spec.items():
                ll = logit_ll(SS, CC, cols, y)
                res[nm] = ll
                ref = res["위험 영역"] if nm == "위험 영역+조합 칸" else base
                gain = ref - ll
                bs = np.array([gain[b].sum() / ref[b].sum() for b in BB])
                models.append({"type": ty, "target": y, "model": nm, "ref": "위험 영역" if nm == "위험 영역+조합 칸" else "귀무",
                               "rel_gain": gain.sum() / ref.sum(), "lo": np.quantile(bs, 0.025), "hi": np.quantile(bs, 0.975),
                               "n_check": len(CC), "events": int(CC[y].sum())})
            # V-d 상호정보량 (점검 부분)
            x = CC.cu.astype("category").cat.codes.to_numpy(); t = CC[y].to_numpy()
            obs = mi(x, t); lg = CC.log_name.to_numpy()
            null = np.array([mi(x, perm_within_log(t, lg, rng)) for _ in range(a.n_perm if y == "new_caution" else 100)])
            mis.append({"type": ty, "target": y, "mi": obs, "null_p95": np.quantile(null, 0.95), "null_mean": null.mean(), "Vd": bool(obs > np.quantile(null, 0.95))})
        # 위험 영역(다항) 상호정보량
        x = C.cu.astype("category").cat.codes.to_numpy(); t = C.risk.astype("category").cat.codes.to_numpy()
        obs = mi(x, t); null = np.array([mi(x, perm_within_log(t, C.log_name.to_numpy(), rng)) for _ in range(100)])
        mis.append({"type": ty, "target": "위험 영역(R4~R10)", "mi": obs, "null_p95": np.quantile(null, 0.95), "null_mean": null.mean(), "Vd": bool(obs > np.quantile(null, 0.95))})
        # 칸별 향상 배율 (개발 전체, 신규 주의)
        Bg = boots(g, a.n_boot, seed=2)
        t = g.new_caution.to_numpy(float); key = g.cu.to_numpy(); base_r = t.mean()
        keys = np.unique(key)
        bl = {k: [] for k in keys}
        for b in Bg:
            r = pd.Series(t[b]).groupby(key[b]).mean() / t[b].mean()
            for k in keys:
                bl[k].append(r.get(k, np.nan))
        for k, h in g.groupby("cu"):
            arr = np.array(bl[k], float)
            row = {"type": ty, "cu": k, "c": int(k.split("|")[1][1:]), "u": int(k.split("|")[2][1:]), "n": len(h), "events": int(h.new_caution.sum()),
                   "rate": h.new_caution.mean(), "lift": h.new_caution.mean() / base_r, "lo": np.nanquantile(arr, 0.025), "hi": np.nanquantile(arr, 0.975),
                   "threat_rate": h.new_threat.mean(), "e1_rate": h.e1_obj.mean()}
            for city, hc in h.groupby("city"):
                gc = g[g.city == city]
                row[f"n_{city}"] = len(hc); row[f"lift_{city}"] = hc.new_caution.mean() / gc.new_caution.mean()
            cells.append(row)
    M, MI, CE = pd.DataFrame(models), pd.DataFrame(mis), pd.DataFrame(cells)
    CE["sig"] = (CE.lo > 1) | (CE.hi < 1)
    for ty in ["vehicle", "pedestrian"]:
        c = CE[(CE.type == ty) & (CE.n_las_vegas >= 300) & (CE.n_us_pa_pittsburgh_hazelwood >= 300)]
        rho = spearmanr(c.lift_las_vegas, c.lift_us_pa_pittsburgh_hazelwood).statistic if len(c) > 3 else np.nan
        mm = M[(M.type == ty) & (M.target == "new_caution")].set_index("model")
        on, re = mm.loc["+조합 칸", "rel_gain"], mm.loc["사후 조합 칸", "rel_gain"]
        mv = MI[(MI.type == ty) & (MI.target == "new_caution")].iloc[0]
        ver.append({"type": ty, "Vd_mi": mv.mi, "Vd_null_p95": mv.null_p95, "Vd": mv.Vd, "sig_cells": int(CE[(CE.type == ty)].sig.sum()),
                    "Ve_rho": rho, "Ve_n_cells": len(c), "Ve": bool(rho >= 0.5), "online_gain": on, "retro_gain": re,
                    "Vf_ratio": on / re if re > 0 else np.nan, "Vf": bool(re > 0 and on / re >= 0.5)})
    V = pd.DataFrame(ver)
    for n, df in [("m3_models", M), ("m3_mi", MI), ("m3_cells", CE), ("m3_verdict", V)]:
        df.to_csv(O / f"{n}.csv", index=False)
    pd.set_option("display.width", 250)
    print(M.round(4).to_string(index=False)); print(); print(MI.round(5).to_string(index=False)); print(); print(V.round(3).to_string(index=False))
    print(); print(CE[CE.sig].sort_values("lift", ascending=False)[["type", "cu", "n", "events", "lift", "lo", "hi", "lift_las_vegas", "lift_us_pa_pittsburgh_hazelwood"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
