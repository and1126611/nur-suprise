"""영역 맵 M2: 조합 맵 (맥락 영역 × 단서 영역), 기준은 decisions.csv 2026-12-16 'M2 세부 사전 고정'.

  python scripts/51_regionmap_m2.py [--n-boot 200]

출력 data/runs/surprise_v2/regionmap/: m2_cells.csv, m2_verdict.csv, m2_assign.parquet
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nursurp.utils.cfg import load_config  # noqa: E402
from nursurp.v2 import srw as W  # noqa: E402
from nursurp.v2.bench import OUT  # noqa: E402

warnings.filterwarnings("ignore")
O = OUT / "regionmap"
MAIN = ["type", "c", "u", "type_c", "type_u"]


def H(P):
    P = np.clip(P, 1e-12, 1)
    return -(P * np.log(P)).sum(1)


def load():
    a = pd.read_parquet(O / "m1_assign.parquet")[["sample_id", "agent_type", "rarity", "맥락·실시간|분위6", "단서·실시간|분위6"]]
    lt = pd.read_parquet(OUT / "longtail/samples.parquet")[["sample_id", "part", "city", "log_name", "label", "joint_raw", "on_joint_raw", "iota"]]
    j = pd.read_parquet(OUT / "longtail/joint_oof.parquet")
    d = a.merge(lt, on="sample_id").merge(j, on="sample_id")
    d["on_iota"] = H(d[[f"pj_{k}" for k in range(4)]].to_numpy()) - H(d[[f"pl_{k}" for k in range(4)]].to_numpy())
    d["type"] = d.agent_type
    d["c"] = "c" + d["맥락·실시간|분위6"].astype(int).astype(str)
    d["u"] = "u" + d["단서·실시간|분위6"].astype(int).astype(str)
    d["type_c"] = d.type + "|" + d.c
    d["type_u"] = d.type + "|" + d.u
    d["cu"] = d.type + "|" + d.c + "|" + d.u
    return d


def boot_idx(df, n, seed=0):
    rng = np.random.default_rng(seed)
    logs = df.log_name.unique()
    idx = {lg: np.flatnonzero(df.log_name.to_numpy() == lg) for lg in logs}
    return [np.concatenate([idx[lg] for lg in rng.choice(logs, len(logs))]) for _ in range(n)]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n-boot", type=int, default=200); a = ap.parse_args()
    v = load_config("configs/surprise_v2.yaml")["v2"]
    sc, grid = v["srw"]["model"]["interaction_scale"], v["srw"]["model"]["alpha_grid"]
    d = load()
    S, C = d[d.part == "select"].copy(), d[d.part == "check"].copy()
    ver, cells = [], []
    for nm, score, iota in [("주(실시간)", "on_joint_raw", "on_iota"), ("설명(사후)", "joint_raw", "iota")]:
        y = "_y"
        for X in (d, S, C):
            X[y] = np.clip(X[score].to_numpy(float), 1e-6, None)
        # 상호작용 열 이름에 '*' 가 있으면 Design 이 0.3 으로 축척한다 (축소)
        d["c*u"], S["c*u"], C["c*u"] = d.cu, S.cu, C.cu
        main_full = MAIN + ["c*u"]
        def fit(df, alpha, main):
            des = W.Design(sc, pairs=[], main=main).fit(df)
            m = W.make_model("gamma", alpha).fit(des.transform(df), df[y].to_numpy(float))
            return des, m
        # α 선택 (선택 부분, 로그 5겹)
        logs = S.log_name.unique(); rng = np.random.default_rng(0)
        fold = dict(zip(rng.permutation(logs), np.arange(len(logs)) % 5)); f = S.log_name.map(fold).to_numpy()
        devs = []
        for al in grid:
            dv = 0.0
            for k in range(5):
                des, m = fit(S[f != k], al, main_full)
                te = S[f == k]
                dv += W.unit_deviance(te[y].to_numpy(float), m.predict(des.transform(te)), "gamma").sum()
            devs.append(dv)
        al = grid[int(np.argmin(devs))]
        desF, mF = fit(S, al, main_full)
        desA, mA = fit(S, al, MAIN)
        yc = C[y].to_numpy(float)
        dF = W.unit_deviance(yc, mF.predict(desF.transform(C)), "gamma")
        dA = W.unit_deviance(yc, mA.predict(desA.transform(C)), "gamma")
        inc = dA - dF
        B = boot_idx(C, a.n_boot)
        bi = np.array([inc[b].sum() / dF[b].sum() for b in B])
        ver.append({"map": nm, "alpha": al, "dev_full": dF.sum(), "interaction_rel_increase": inc.sum() / dF.sum(),
                    "lo": np.quantile(bi, 0.025), "hi": np.quantile(bi, 0.975), "Vc": bool(np.quantile(bi, 0.025) > 0)})
        # 칸 요약 (개발 전체, 선택 적합 모델 예측)
        muF, muA = mF.predict(desF.transform(d)), mA.predict(desA.transform(d))
        thr = S.groupby("type")[score].quantile(0.95)
        dd = d.assign(muF=muF, muA=muA, is_tail=(d[score].to_numpy() >= d.type.map(thr).to_numpy()).astype(float))
        Bd = boot_idx(dd, a.n_boot, seed=1)
        tl = dd.is_tail.to_numpy(); key = dd.cu.to_numpy()
        keys = np.unique(key)
        bt = {k: [] for k in keys}
        for b in Bd:
            s = pd.Series(tl[b]).groupby(key[b]).mean()
            for k in keys:
                bt[k].append(s.get(k, np.nan))
        for k, g in dd.groupby("cu"):
            ty, c, u = k.split("|")
            arr = np.array(bt[k], float)
            lo = np.nanquantile(arr, 0.025) if np.isfinite(arr).any() else np.nan
            cells.append({"map": nm, "type": ty, "c": int(c[1:]), "u": int(u[1:]), "n": len(g), "n_select": int((g.part == "select").sum()),
                          "mean": g[score].mean(), "median": g[score].median(), "q90": g[score].quantile(0.9), "q99": g[score].quantile(0.99),
                          "shrunk": g.muF.mean(), "additive": g.muA.mean(), "interaction_ratio": g.muF.mean() / g.muA.mean(),
                          "iota_mean": g[iota].mean(), "tail_share": g.is_tail.mean(), "tail_lo": lo,
                          "tail_hi": np.nanquantile(arr, 0.975) if np.isfinite(arr).any() else np.nan,
                          "lv_share": (g.city == "las_vegas").mean(), "rare_share": (g.rarity != "흔함").mean(),
                          **{f"label_{int(l)}": s for l, s in g.label.value_counts(normalize=True).items()},
                          "small": len(g) < 500})
        print(nm, "α", al, "V-c", ver[-1], flush=True)
    V, Cc = pd.DataFrame(ver), pd.DataFrame(cells)
    Cc["combo_violation"] = (Cc.c <= 3) & (Cc.u <= 3) & (Cc.tail_lo > 0.05)
    V.to_csv(O / "m2_verdict.csv", index=False); Cc.to_csv(O / "m2_cells.csv", index=False)
    d[["sample_id", "type", "c", "u", "cu", "on_iota"]].to_parquet(O / "m2_assign.parquet", index=False)
    pd.set_option("display.width", 250)
    print(V.round(4).to_string(index=False))
    print(Cc[Cc.combo_violation][["map", "type", "c", "u", "n", "mean", "tail_share", "tail_lo", "interaction_ratio", "iota_mean"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
