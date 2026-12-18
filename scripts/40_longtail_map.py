"""롱테일 지도 L2·L3: 축별 롱테일 영역 × 점수 벡터, 위험 관계도·꼬리 의존성, 판정 T1~T4 (탐색, 개발 세트).

  python scripts/40_longtail_map.py [--n-boot 300]
입력: sample_table.parquet, OOF 사전확률·단서, longtail/joint_oof.parquet (39_longtail_joint.py)
출력 (data/runs/surprise_v2/longtail/)
  samples.parquet      샘플별 세 축 원값·분위, ι, 위험, 축별 영역
  regions.csv          축 × 영역 점수 벡터 (규모·놀람·행동·맥락·위험, 위험 배율 95% 구간, 선택/점검 비율)
  clusters.csv         축별 군집 영역 점수 벡터, cluster_select.csv (k 선택 기록)
  relation_grid.csv    축 분위 20칸 × 위험 분위 10칸 밀도
  relation_curve.csv   축 분위 20칸별 위험 중앙값·90%·위험 높음 비율
  tail_dep.csv         축 × q × (전체/유형/도시/실시간): λ(q) [95% 구간]
  overlap.csv          축 간 롱테일 자카드 (T2)
  verdict.csv          T1~T4 판정 요약
"""
import _bootstrap  # noqa: F401
import argparse
import warnings
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler
from nursurp.utils.cfg import load_config
from nursurp.v2.bench import OUT
from nursurp.v2 import formulas as F
from nursurp.v2 import longtail as LT
from nursurp.v2 import surprise_risk as SR

warnings.filterwarnings("ignore")
O = OUT / "longtail"


def load(p_sr: dict) -> pd.DataFrame:
    d = pd.read_parquet(OUT / "sample_table.parquet")
    d = F.attach_probs(d, pd.read_parquet("data/cache/prior/8ab09afbe7/prior_probs.parquet"),
                       pd.read_parquet("data/cache/cue/49464a1d72/cue_probs.parquet"))
    d = d.merge(pd.read_parquet(O / "joint_oof.parquet"), on="sample_id", how="left")
    assert d.pj_0.notna().all()
    d = pd.concat([d, LT.axes_table(d), SR.risk_terms(d, p_sr["sigma_m"], p_sr["tau_s"], p_sr["high_gap_m"], p_sr["high_ttc_s"])
                   .drop(columns=["gap_now", "ttc_now", "gap_w", "ttc_w"])], axis=1)
    d["risk_q"] = d.groupby("agent_type")["rel_w"].rank(pct=True)
    # E2: 미니 폐루프 V0 반응형에서 이 객체가 t0~t0+3초 안에 일으킨 사건 (미니 폐루프 대상 클립만, 나머지 NaN)
    ev = pd.read_parquet(OUT / "miniloop_dev" / "m3_events.parquet")
    ev = ev[(ev.variant == "V0") & (ev.agent_mode == "reactive")]
    cov = set(pd.read_parquet(OUT / "miniloop_dev" / "results.parquet", columns=["clip_token"]).clip_token)
    e = d[["sample_id", "clip_token", "track_id", "frame_idx"]].merge(ev[["clip_token", "track_id", "frame"]], on=["clip_token", "track_id"])
    hit = set(e[(e.frame >= e.frame_idx) & (e.frame <= e.frame_idx + 30)].sample_id)
    d["e2_obj"] = np.where(d.clip_token.isin(cov), d.sample_id.isin(hit).astype(float), np.nan)
    return d


def ratio_ci(d, mask, normal, col, n_boot, seed):
    """영역 대 비교 기준(세 축 모두 < normal_q)의 위험 평균 배율과 로그 부트스트랩 구간."""
    sub = d[mask | normal][["log_name", col]].assign(m=mask[mask | normal])
    f = lambda x: x.loc[x.m, col].mean() / x.loc[~x.m, col].mean()
    return f(sub), *LT.log_boot(sub, f, n_boot, seed)


def vector(d, g, axis, N_type):
    """영역 점수 벡터 (위험 배율 제외)."""
    return {"n": len(g), "n_clips": g.clip_token.nunique(), "n_logs": g.log_name.nunique(),
            "surprise_nats": g[f"{axis}_raw"].mean(),
            "rarity": -np.log(len(g) / N_type[g.agent_type.iloc[0]]) if g.agent_type.nunique() == 1 else np.nan,
            "ctx_q": g.ctx_q.mean(), "cue_q": g.cue_q.mean(), "joint_q": g.joint_q.mean(), "iota": g.iota.mean(),
            "vehicle_share": (g.agent_type == "vehicle").mean(),
            **{f"y{k}": (g.label == k).mean() for k in range(4)},
            "prior_top_acc": (np.argmax(LT._P(g, "pp"), 1) == g.label).mean(),
            "cue_top_acc": (np.argmax(LT._P(g, "pc"), 1) == g.label).mean(),
            "lv_share": (g.city == "las_vegas").mean(), "select_share": (g.part == "select").mean(),
            "rel_w_med": g.rel_w.median(), "rel_w_p90": g.rel_w.quantile(0.9), "risk_now_high": g.risk_now_high.mean(),
            "near_out": g.near_out.mean(), "e1_obj": g.e1_obj.mean(), "e2_obj": g.e2_obj.mean(), "e2_n": int(g.e2_obj.notna().sum())}


def cluster_features(g):
    X = np.c_[g[["ctx_q", "cue_q", "joint_q", "iota"]].to_numpy(), np.eye(4)[g.label.astype(int)],
              (g.agent_type == "vehicle").to_numpy(), np.log(LT._P(g, "pp")), np.log(LT._P(g, "pc")),
              (g.city == "las_vegas").to_numpy()]
    return X


def choose_k(X, max_k, seeds, rng):
    sub = rng.choice(len(X), min(len(X), 5000), replace=False)
    rows = []
    for k in range(2, max_k + 1):
        labs = [KMeans(k, n_init=3, random_state=s).fit_predict(X) for s in range(seeds)]
        ari = np.mean([adjusted_rand_score(labs[0], l) for l in labs[1:]])
        rows.append({"k": k, "silhouette": silhouette_score(X[sub], labs[0][sub]), "seed_ari": ari})
    t = pd.DataFrame(rows)
    ok = t[t.seed_ari >= 0.8]
    k = int((ok if len(ok) else t).sort_values("silhouette", ascending=False).k.iloc[0])
    return k, t


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n-boot", type=int, default=None); a = ap.parse_args()
    v = load_config("configs/surprise_v2.yaml")["v2"]
    p, seed = v["longtail_map"], v["seed"]
    nb = a.n_boot or p["n_boot"]
    d = load(v["surprise_risk"])
    N_type = d.agent_type.value_counts().to_dict()
    tail = {ax: (d[f"{ax}_q"] >= p["tail_q"]).to_numpy() for ax in LT.AXES}
    normal = ((d.ctx_q < p["normal_q"]) & (d.cue_q < p["normal_q"]) & (d.joint_q < p["normal_q"])).to_numpy()
    print(f"샘플 {len(d)}, 비교 기준(세 축 < {p['normal_q']}) {normal.sum()}, E2 대상 {d.e2_obj.notna().sum()} (양성 {int(d.e2_obj.sum())})")

    # T2 겹침
    ov = [{"a": x, "b": y, "jaccard": (tail[x] & tail[y]).sum() / (tail[x] | tail[y]).sum(), "n_a": int(tail[x].sum()), "n_b": int(tail[y].sum())}
          for i, x in enumerate(LT.AXES) for y in LT.AXES[i + 1:]]
    ov = pd.DataFrame(ov); ov.to_csv(O / "overlap.csv", index=False)
    print("\n== T2 축 간 롱테일 겹침 ==\n" + ov.round(3).to_string(index=False))

    # L2 기본 영역
    rows = []
    for ax in LT.AXES:
        d[f"reg_{ax}"] = LT.base_regions(d, ax, p["levels"], p["min_region"])
        for r, g in d[d[f"reg_{ax}"].notna()].groupby(f"reg_{ax}"):
            m = (d[f"reg_{ax}"] == r).to_numpy()
            est, lo, hi = ratio_ci(d, m, normal, "rel_w", nb, seed)
            rows.append({"axis": ax, "region": r, **vector(d, g, ax, N_type), "risk_ratio": est, "risk_ratio_lo": lo, "risk_ratio_hi": hi,
                         "risk_high_ratio": g.risk_now_high.mean() / d.loc[normal, "risk_now_high"].mean()})
    R = pd.DataFrame(rows)
    sel_tot = {ax: ((d[f"reg_{ax}"].notna()) & (d.part == "select")).sum() for ax in LT.AXES}
    chk_tot = {ax: ((d[f"reg_{ax}"].notna()) & (d.part == "check")).sum() for ax in LT.AXES}
    R["share_select"] = [((d[f"reg_{r.axis}"] == r.region) & (d.part == "select")).sum() / sel_tot[r.axis] for r in R.itertuples()]
    R["share_check"] = [((d[f"reg_{r.axis}"] == r.region) & (d.part == "check")).sum() / chk_tot[r.axis] for r in R.itertuples()]
    R["share_reldiff"] = (R.share_check - R.share_select).abs() / R.share_select
    R.to_csv(O / "regions.csv", index=False)

    # 군집 영역 (위험 성분 제외), 선택에서 학습 → 점검에서 ARI
    rng = np.random.default_rng(seed)
    crow, ksel, t1c = [], [], []
    for ax in LT.AXES:
        g = d[tail[ax]].copy()
        sc = StandardScaler().fit(cluster_features(g[g.part == "select"]))
        Xs, Xa = sc.transform(cluster_features(g[g.part == "select"])), sc.transform(cluster_features(g))
        k, kt = choose_k(Xs, p["cluster"]["max_k"], p["cluster"]["seeds"], rng)
        ksel.append(kt.assign(axis=ax, chosen=kt.k == k))
        km_s = KMeans(k, n_init=10, random_state=seed).fit(Xs)
        chk = (g.part == "check").to_numpy()
        km_c = KMeans(k, n_init=10, random_state=seed).fit(Xa[chk])
        t1c.append({"axis": ax, "k": k, "ari_select_vs_check": adjusted_rand_score(km_s.predict(Xa[chk]), km_c.labels_),
                    "ari_vs_base": adjusted_rand_score(km_s.predict(Xa), g[f"reg_{ax}"].fillna("").to_numpy())})
        g["cl"] = km_s.predict(Xa)
        d.loc[g.index, f"cl_{ax}"] = g["cl"]
        for c, gc in g.groupby("cl"):
            m = d.index.isin(gc.index)
            est, lo, hi = ratio_ci(d, m, normal, "rel_w", nb, seed)
            crow.append({"axis": ax, "cluster": int(c), **vector(d, gc, ax, N_type), "risk_ratio": est, "risk_ratio_lo": lo, "risk_ratio_hi": hi,
                         "risk_high_ratio": gc.risk_now_high.mean() / d.loc[normal, "risk_now_high"].mean()})
    pd.DataFrame(crow).to_csv(O / "clusters.csv", index=False)
    pd.concat(ksel).to_csv(O / "cluster_select.csv", index=False)
    T1c = pd.DataFrame(t1c)

    # L3 관계도
    grid, curve = [], []
    for ax in LT.AXES:
        xb = np.minimum((d[f"{ax}_q"] * 20).astype(int), 19)
        rb = np.minimum((d.risk_q * 10).astype(int), 9)
        for (i, j), n in pd.crosstab(xb, rb).stack().items():
            grid.append({"axis": ax, "x_bin": int(i), "r_bin": int(j), "n": int(n)})
        for i, g in d.groupby(xb):
            curve.append({"axis": ax, "x_bin": int(i), "n": len(g), "rel_w_med": g.rel_w.median(), "rel_w_p90": g.rel_w.quantile(0.9),
                          "risk_now_high": g.risk_now_high.mean(), "near_out": g.near_out.mean(), "e1_obj": g.e1_obj.mean()})
    pd.DataFrame(grid).to_csv(O / "relation_grid.csv", index=False)
    pd.DataFrame(curve).to_csv(O / "relation_curve.csv", index=False)

    td = []
    subsets = [("전체", d), ("차량", d[d.agent_type == "vehicle"]), ("보행자", d[d.agent_type == "pedestrian"]),
               ("라스베이거스", d[d.city == "las_vegas"]), ("피츠버그", d[d.city != "las_vegas"])]
    for ax in LT.AXES:
        for mode, col in [("사후", f"{ax}_q"), ("실시간", f"on_{ax}_q")]:
            for q in p["tail_dep_q"]:
                for nm, s in subsets:
                    if mode == "실시간" and nm != "전체":
                        continue
                    fn = lambda x, c=col, qq=q: LT.tail_dependence(x[c].to_numpy(), x.risk_q.to_numpy(), qq)
                    lo, hi = LT.log_boot(s, fn, nb, seed) if (q == 0.10 or nm == "전체") else (np.nan, np.nan)
                    td.append({"axis": ax, "mode": mode, "q": q, "subset": nm, "lambda": fn(s), "lo": lo, "hi": hi})
    TD = pd.DataFrame(td); TD.to_csv(O / "tail_dep.csv", index=False)

    # T4 도시 간
    t4 = []
    for ax in LT.AXES:
        rr = []
        for r, g in d[d[f"reg_{ax}"].notna()].groupby(f"reg_{ax}"):
            a_ = [g[g.city == c].rel_w.mean() / d[normal & (d.city == c).to_numpy()].rel_w.mean() if (g.city == c).sum() >= 50 else np.nan
                  for c in ["las_vegas", "us_pa_pittsburgh_hazelwood"]]
            rr.append(a_)
        rr = np.array(rr); ok = ~np.isnan(rr).any(1)
        t4.append({"axis": ax, "n_regions": int(ok.sum()), "rho_city": spearmanr(rr[ok, 0], rr[ok, 1]).statistic if ok.sum() > 3 else np.nan})
    T4 = pd.DataFrame(t4)

    # 판정 요약
    ver = []
    for ax in LT.AXES:
        rr = R[(R.axis == ax) & (R.n >= p["min_region"])]
        c = T1c[T1c.axis == ax].iloc[0]
        t3 = TD[(TD.axis == ax) & (TD["mode"] == "사후") & (TD.q == 0.10) & (TD.subset == "전체")].iloc[0]
        ver.append({"axis": ax, "n_tail": int(tail[ax].sum()), "n_regions": len(R[R.axis == ax]),
                    "T1_base_pass_frac": (rr.share_reldiff < 0.2).mean(), "T1_base_median_reldiff": rr.share_reldiff.median(),
                    "T1_k": int(c.k), "T1_cluster_ari": c.ari_select_vs_check, "T1_cluster_vs_base_ari": c.ari_vs_base,
                    "T3_lambda10": t3["lambda"], "T3_lo": t3.lo, "T3_hi": t3.hi,
                    "T3_independent": bool(t3.lo <= 1 <= t3.hi), "T4_rho_city": T4[T4.axis == ax].rho_city.iloc[0],
                    "T4_n_regions": int(T4[T4.axis == ax].n_regions.iloc[0])})
    V = pd.DataFrame(ver); V.to_csv(O / "verdict.csv", index=False)
    keep = ["sample_id", "clip_token", "log_name", "agent_type", "track_id", "frame_idx", "label", "city", "part",
            *[c for c in d.columns if c.endswith(("_raw", "_q")) or c.startswith(("reg_", "cl_"))], "iota",
            "rel_w", "risk_now_high", "near_out", "e1_obj", "e2_obj"]
    d[keep].to_parquet(O / "samples.parquet", index=False)

    pd.set_option("display.width", 220)
    print("\n== 판정 요약 ==\n" + V.round(3).to_string(index=False))
    print("\n== 꼬리 의존성 λ (사후, 전체) ==\n" + TD[(TD["mode"] == "사후") & (TD.subset == "전체")].round(3).to_string(index=False))
    print("\n== 꼬리 의존성 λ(10%) 유형·도시·실시간 ==\n" + TD[(TD.q == 0.10) & ((TD.subset != "전체") | (TD["mode"] == "실시간"))].round(3).to_string(index=False))
    show = ["axis", "region", "n", "surprise_nats", "cue_q", "ctx_q", "iota", "lv_share", "risk_ratio", "risk_ratio_lo", "risk_ratio_hi", "risk_now_high", "e1_obj", "e2_obj"]
    print("\n== 기본 영역 (위험 배율 상위·하위) ==")
    for ax in LT.AXES:
        rr = R[R.axis == ax].sort_values("risk_ratio", ascending=False)
        print(rr[show].round(3).to_string(index=False))
    print("\n== 군집 k 선택 ==\n" + T1c.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
