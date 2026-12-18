"""SRW P3·P5: Surprise 단계 × 위험 영역 가중치 적합과 판정 V1·V2·V3·V5·V6·V7 (탐색, 개발 세트).

  python scripts/44_srw_fit.py [--n-boot 100]
출력 (data/runs/surprise_v2/srw/)
  data.parquet          샘플별 단계·영역·목표
  alpha.csv             헤드별 α 선택 (선택 부분 로그 5-fold)
  deviance.csv          점검 부분 deviance: 전체 / 맥락 뺌 / 단서 뺌 / 상호작용 뺌 / 위험만 (V2·V3)
  combos_planner.csv, combos_predict.csv   조합별 가중치·95% 구간·적용 가중치 (개발 전체 적합)
  weights.parquet       샘플별 적용 가중치 (플래너 W, 예측 w)
  verdict.csv           V1·V2·V3·V5·V6·V7 판정
"""
import _bootstrap  # noqa: F401
import argparse
import time
import warnings
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from nursurp.utils.cfg import load_config
from nursurp.v2.bench import OUT
from nursurp.v2 import srw as W
from nursurp.v2 import risk as RK
from nursurp.v2 import longtail as LT

warnings.filterwarnings("ignore")
O = OUT / "srw"
KEYS = ["type", "ctx_lvl", "cue_lvl", "risk"]


def load(p):
    lt = pd.read_parquet(OUT / "longtail" / "samples.parquet")
    rf = pd.read_parquet(OUT / "risk" / "risk_feats.parquet")
    rf["risk"] = RK.assign_regions(rf)
    tg = pd.read_parquet(O / "targets.parquet")
    d = lt.merge(rf[["sample_id", "risk", "caution_w", "new_caution"]], on="sample_id").merge(tg[["sample_id", "fde_cv", "fde_ctrv"]], on="sample_id", how="left")
    d["type"] = d["agent_type"]
    for ax in ["ctx", "cue"]:
        d[f"{ax}_lvl"] = W.axis_level(d[f"{ax}_q"], d[f"cl_{ax}"], p["levels"])
        d[f"{ax}_c"] = W.coarse_level(d[f"{ax}_q"], p["levels"])
        d[f"on_{ax}_c"] = W.coarse_level(d[f"on_{ax}_q"], p["levels"])
    return d


def dev_sum(des, m, te, y, fam):
    return W.unit_deviance(te[y].to_numpy(float), W.predict(des, m, te), fam)


def boot_ci(df, vals, n_boot, seed):
    x = df[["log_name"]].assign(v=vals)
    return LT.log_boot(x, lambda z: z.v.sum(), n_boot, seed)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n-boot", type=int, default=None); a = ap.parse_args()
    v = load_config("configs/surprise_v2.yaml")["v2"]
    p, seed = v["srw"], v["seed"]
    nb = a.n_boot or p["weights"]["n_boot"]
    sc, grid, cap = p["model"]["interaction_scale"], p["model"]["alpha_grid"], p["weights"]["cap"]
    d = load(p)
    d.to_parquet(O / "data.parquet", index=False)
    heads = {"planner": ("e2_obj", "poisson", "absolute"), "predict": ("fde_cv", "gamma", "conditional"), "robust": ("fde_ctrv", "gamma", "conditional")}
    alphas, devs, ver, combos, sw = [], [], [], {}, {}
    for h, (y, fam, kind) in heads.items():
        t0 = time.time()
        D = d[d[y].notna()].copy()
        S, C = D[D.part == "select"], D[D.part == "check"]
        al, ar = W.choose_alpha(S, y, fam, grid, sc)
        alphas.append(ar.assign(head=h, chosen=ar.alpha == al))
        des, m = W.fit_head(S, y, fam, al, sc)
        full = dev_sum(des, m, C, y, fam)
        variants = {
            "맥락 뺌": dict(pairs=[("cue_lvl", "risk")], main=["type", "cue_lvl", "risk"]),
            "단서 뺌": dict(pairs=[("ctx_lvl", "risk")], main=["type", "ctx_lvl", "risk"]),
            "상호작용 뺌": dict(pairs=[], main=W.MAIN),
            "위험만": dict(pairs=[], main=["type", "risk"]),
        }
        for nm, kw in variants.items():
            dv, mv = W.fit_head(S, y, fam, al, sc, **kw)
            alt = dev_sum(dv, mv, C, y, fam)
            lo, hi = boot_ci(C, alt - full, nb, seed)
            devs.append({"head": h, "variant": nm, "full": full.sum(), "alt": alt.sum(), "increase": (alt - full).sum(), "lo": lo, "hi": hi,
                         "rel_increase": (alt - full).sum() / full.sum()})
        # V1 선택 vs 점검 적합의 조합 가중치
        dc, mc = W.fit_head(C, y, fam, al, sc)
        ts, tc = W.combo_table(S, W.predict(des, m, S), kind), W.combo_table(C, W.predict(dc, mc, C), kind)
        j = ts.merge(tc, on=KEYS, suffixes=("_s", "_c"))
        j = j[(j.n_s >= 500) & (j.n_c >= 500)]
        v1 = spearmanr(j.weight_s, j.weight_c).statistic if len(j) > 3 else np.nan
        # V5 도시 간
        L_, P_ = D[D.city == "las_vegas"], D[D.city != "las_vegas"]
        dl, ml = W.fit_head(L_, y, fam, al, sc); dp, mp = W.fit_head(P_, y, fam, al, sc)
        jl = W.combo_table(L_, W.predict(dl, ml, L_), kind).merge(W.combo_table(P_, W.predict(dp, mp, P_), kind), on=KEYS, suffixes=("_l", "_p"))
        jl = jl[(jl.n_l >= 500) & (jl.n_p >= 500)]
        v5 = spearmanr(jl.weight_l, jl.weight_p).statistic if len(jl) > 3 else np.nan
        # 최종: 개발 전체 적합 + 로그 부트스트랩 구간
        dA, mA = W.fit_head(D, y, fam, al, sc)
        muA = W.predict(dA, mA, D)
        T = W.combo_table(D, muA, kind)
        rng = np.random.default_rng(seed)
        logs = D.log_name.unique()
        idx = {lg: np.flatnonzero(D.log_name.to_numpy() == lg) for lg in logs}
        B = []
        for b in range(nb):
            pick = np.concatenate([idx[lg] for lg in rng.choice(logs, len(logs))])
            Db = D.iloc[pick]
            db, mb = W.fit_head(Db, y, fam, al, sc)
            tb = W.combo_table(D, W.predict(db, mb, D), kind)   # 원 표본 구성 위에서 가중치 (조합 정의 유지)
            B.append(tb.set_index(KEYS).weight)
        B = pd.concat(B, axis=1)
        T = T.join(B.quantile(0.025, axis=1).rename("lo"), on=KEYS).join(B.quantile(0.975, axis=1).rename("hi"), on=KEYS)
        T["applied"] = np.where((T.lo <= 1) & (T.hi >= 1), 1.0, np.minimum(T.weight, cap))
        T.to_csv(O / f"combos_{h}.csv", index=False)
        combos[h] = T
        aw = D[KEYS].merge(T[KEYS + ["applied"]], on=KEYS, how="left")["applied"].to_numpy()
        sw[h] = pd.Series(aw / aw.mean(), index=D.sample_id.to_numpy())
        dd = {r["variant"]: r for r in devs if r["head"] == h}
        ver.append({"head": h, "alpha": al, "V1_rank_corr": v1, "V1_n": len(j), "V1_pass": bool(v1 >= 0.7),
                    "V2_ctx_inc": dd["맥락 뺌"]["rel_increase"], "V2_ctx_pass": bool(dd["맥락 뺌"]["lo"] > 0),
                    "V2_cue_inc": dd["단서 뺌"]["rel_increase"], "V2_cue_pass": bool(dd["단서 뺌"]["lo"] > 0),
                    "V3_inter_inc": dd["상호작용 뺌"]["rel_increase"], "V3_pass": bool(dd["상호작용 뺌"]["lo"] > 0),
                    "surprise_vs_risk_only": dd["위험만"]["rel_increase"],
                    "V5_rank_corr": v5, "V5_n": len(jl), "V5_pass": bool(v5 >= 0.5),
                    "applied_ne1": float((T.applied != 1).mean()), "minutes": (time.time() - t0) / 60})
        print(f"[{h}] α={al} 끝 {(time.time()-t0)/60:.1f}분", flush=True)

    # V6 플래너: 실시간 항 vs 사후 항 (거친 단계, 위험만 대비 deviance 개선)
    y, fam = "e2_obj", "poisson"
    D = d[d[y].notna()]; S, C = D[D.part == "select"], D[D.part == "check"]
    al = float(pd.concat(alphas).query("head == 'planner' and chosen").alpha.iloc[0])
    gain = {}
    base = dev_sum(*W.fit_head(S, y, fam, al, sc, pairs=[], main=["type", "risk"]), C, y, fam).sum()
    for nm, cols in [("retro", ["ctx_c", "cue_c"]), ("online", ["on_ctx_c", "on_cue_c"])]:
        X_S, X_C = S.assign(ctx_lvl=S[cols[0]], cue_lvl=S[cols[1]]), C.assign(ctx_lvl=C[cols[0]], cue_lvl=C[cols[1]])
        gain[nm] = base - dev_sum(*W.fit_head(X_S, y, fam, al, sc), X_C, y, fam).sum()
    v6 = gain["online"] / gain["retro"] if gain["retro"] > 0 else np.nan

    # V7 ι 상위 5% vs 같은 칸 나머지
    q = d.groupby("type").iota.rank(pct=True) >= 0.95
    v7 = []
    for out in ["caution_w", "e1_obj", "e2_obj"]:
        x = d.assign(top=q, o=d[out].astype(float)).dropna(subset=["o"])
        def eff(z):
            g = z.groupby(["type", "ctx_lvl", "cue_lvl"])
            mt, mr, nt = g.apply(lambda u: u.o[u.top].mean()), g.apply(lambda u: u.o[~u.top].mean()), g.top.sum()
            ok = (nt > 0) & mr.notna() & mt.notna()
            return float(((mt - mr)[ok] * nt[ok]).sum() / nt[ok].sum())
        e = eff(x); lo, hi = LT.log_boot(x, eff, min(nb, 100), seed)
        v7.append({"outcome": out, "diff": e, "lo": lo, "hi": hi, "revive": bool(lo > 0 or hi < 0)})
    V7 = pd.DataFrame(v7)

    pd.concat(alphas).to_csv(O / "alpha.csv", index=False)
    pd.DataFrame(devs).to_csv(O / "deviance.csv", index=False)
    VR = pd.DataFrame(ver); VR["V6_online_over_retro"] = v6; VR["V6_pass"] = bool(v6 >= 0.5) if np.isfinite(v6) else False
    VR["V7_revive"] = bool(V7.revive.any())
    VR.to_csv(O / "verdict.csv", index=False); V7.to_csv(O / "v7.csv", index=False)
    pd.DataFrame({"planner_W": sw["planner"], "predict_w": sw["predict"]}).rename_axis("sample_id").reset_index().to_parquet(O / "weights.parquet", index=False)

    pd.set_option("display.width", 230)
    print("\n== α ==\n" + pd.concat(alphas).to_string(index=False))
    print("\n== deviance (점검) ==\n" + pd.DataFrame(devs).round(4).to_string(index=False))
    print("\n== 판정 ==\n" + VR.round(3).T.to_string())
    print(f"\nV6 위험만 대비 개선: 사후 {gain['retro']:.2f}, 실시간 {gain['online']:.2f}")
    print("\n== V7 ==\n" + V7.round(4).to_string(index=False))
    for h in ["planner", "predict"]:
        T = combos[h]
        print(f"\n== {h} 적용 가중치 ≠ 1 조합 (n ≥ 200, 상위 15) ==")
        print(T[(T.applied != 1) & (T.n >= 200)].sort_values("applied", ascending=False).head(15).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
