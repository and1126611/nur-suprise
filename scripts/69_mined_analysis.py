"""걸러낸 데이터 분석 (reports/mined_data_analysis_plan.md, decisions.csv 2026-12-17 D0 사전 고정).

  python scripts/69_mined_analysis.py [--workers 8]

풀(점검 부분, 유형 안 순위): 결합 = max(V_L1 초과, CTRV 잔차) 상위 B, 둘 다 / 제안만 / 잔차만 / 무작위.
A1 구성 농축비 · A2 새로움(10-NN 거리, 군집) · A3 잡음 표시 · A4 학습 가능성(T1·T2·T3 학습 곡선과 모델 용량) · A5 근접.
eval3 기술 재현(A1, 정의 변경 없음).
출력 data/runs/expviol/mined/
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nursurp.v2 import expviol as EV  # noqa: E402

OUT = Path("data/runs/expviol/mined")
BUDGETS = [0.01, 0.05, 0.10]
FRACS = [0.10, 0.25, 0.50, 1.00]
VEH_Q = ["sudden_stop", "hard_accel", "cut_in", "pull_out", "u_turn", "reverse", "hesitation", "lane_drift"]
PED_Q = ["sudden_start", "run", "reversal", "path_entry"]
LAB = {"vehicle": ["STOP", "KEEP", "TURN_L", "TURN_R"], "pedestrian": ["STOP", "KEEP", "TURN", "CROSS_START"]}
G = {}


def load():
    cfg = yaml.safe_load(open("configs/expviol.yaml"))
    b = pd.read_parquet("data/runs/expviol/bk.parquet", columns=["sample_id", "agent_type", "label", "part", "log_name", "city", "V_L1_excess", "B_argmax"])
    q = pd.read_parquet("data/runs/expviol/queries.parquet")
    tg = pd.read_parquet("data/runs/surprise_v2/srw/targets.parquet", columns=["sample_id", "fut_dx", "fut_dy", "fde_ctrv"])
    rf = pd.read_parquet("data/runs/surprise_v2/risk/risk_feats.parquet", columns=["sample_id", "gap2_now", "ttc2_now"])
    s = pd.read_parquet("data/cache/samples/4b6d07f307/samples.parquet",
                        columns=["sample_id", "ambiguous", "hist_valid_frac", "fut_valid_frac", "ctx_v_zone", "ctx_p_zone"])
    pr = pd.read_parquet("data/cache/prior/8ab09afbe7/prior_probs.parquet")
    pr = pr[pr.model_fold >= 0][["sample_id"] + [f"p_{k}" for k in range(4)]].rename(columns={f"p_{k}": f"pp_{k}" for k in range(4)})
    cf = pd.read_parquet("data/cache/samples/4b6d07f307/cue_features.parquet")
    lf = pd.read_parquet("data/runs/expviol/lane/lane_feats.parquet", columns=["sample_id", "ln_no_lane"])
    d = (b.merge(q, on="sample_id", how="left").merge(tg, on="sample_id", how="left").merge(rf, on="sample_id", how="left")
         .merge(s, on="sample_id").merge(pr, on="sample_id").merge(cf, on="sample_id").merge(lf, on="sample_id", how="left"))
    qc = [c for c in d.columns if c.startswith("q_")]
    d[qc] = d[qc].fillna(0)
    cue = [c for g in cfg["cue_groups"].values() for c in g if c in d.columns]
    d["onset"] = 0
    for ty, qs in [("vehicle", VEH_Q), ("pedestrian", PED_Q)]:
        m = d.agent_type == ty
        d.loc[m, "onset"] = (d.loc[m, [f"q_{x}" for x in qs]].sum(1) > 0).astype(int)
    d["near"] = ((d.gap2_now.astype(float) < 10) | (d.ttc2_now.astype(float) < 5)).astype(int)
    d["zone"] = np.where(d.agent_type == "vehicle", d.ctx_v_zone, d.ctx_p_zone)
    d["speed_bin"] = pd.cut(d.cue_v0, [-1, 0.5, 2, 5, 10, 100], labels=["<0.5", "0.5-2", "2-5", "5-10", "10+"]).astype(str)
    disp = np.hypot(d.fut_dx, d.fut_dy)
    d["noise_amb"] = d.ambiguous.astype(bool)
    d["noise_gap"] = (d.hist_valid_frac < 1) | (d.fut_valid_frac < 1)
    d["noise_jump"] = disp > 2 * 3 * np.maximum(d.cue_v0, 1) + 10
    d["noise_offmap"] = (d.agent_type == "vehicle") & ((d.ln_no_lane == 1) | (d.ctx_v_zone == "off_lane"))
    d["noise"] = d[["noise_amb", "noise_gap", "noise_jump", "noise_offmap"]].any(axis=1)
    return d, cue


def pools(c: pd.DataFrame, B: float, rng) -> pd.DataFrame:
    """점검 부분 c 에 유형별 풀 표시 (제안·잔차·결합·무작위)."""
    out = c.copy()
    for col in ["in_prop", "in_res", "in_comb", "in_rand"]:
        out[col] = False
    for ty, g in c.groupby("agent_type"):
        n = int(round(B * len(g)))
        rp = g.V_L1_excess.rank(pct=True).to_numpy()
        rr = g.fde_ctrv.rank(pct=True).fillna(0).to_numpy()
        comb = np.maximum(rp, rr) + 1e-9 * rp
        idx = g.index.to_numpy()
        for col, sc in [("in_prop", rp), ("in_res", rr + 1e-12 * rp), ("in_comb", comb), ("in_rand", rng.random(len(g)))]:
            out.loc[idx[np.argsort(-sc)[:n]], col] = True
    out["pool"] = np.select([out.in_prop & out.in_res, out.in_prop & ~out.in_res, ~out.in_prop & out.in_res], ["둘 다", "제안만", "잔차만"], "")
    return out


POOLS = {"결합 선택": "in_comb", "둘 다": None, "제안만": None, "잔차만": None, "무작위": "in_rand"}


def pool_mask(c, name):
    col = POOLS[name]
    return c[col].to_numpy() if col else (c.pool == name).to_numpy()


def a1(c, attrs):
    rows = []
    for ty, g in c.groupby("agent_type"):
        base = {}
        for a in attrs:
            base[a] = g[a].astype(str).value_counts(normalize=True)
        for pname in POOLS:
            m = pool_mask(g, pname)
            if m.sum() == 0:
                continue
            for a in attrs:
                vc = g.loc[m, a].astype(str).value_counts(normalize=True)
                for v, share in vc.items():
                    rows.append(dict(type=ty, pool=pname, attr=a, value=v, share=share, base=base[a].get(v, np.nan),
                                     enrich=share / base[a].get(v, np.nan), n_pool=int(m.sum())))
    return pd.DataFrame(rows)


def a1_queries(c, qcols):
    rows = []
    for ty, g in c.groupby("agent_type"):
        qs = [f"q_{x}" for x in (VEH_Q if ty == "vehicle" else PED_Q)]
        for pname in POOLS:
            m = pool_mask(g, pname)
            for qq in qs:
                base = g[qq].mean()
                rows.append(dict(type=ty, pool=pname, attr="query", value=qq[2:], share=g.loc[m, qq].mean(), base=base,
                                 enrich=g.loc[m, qq].mean() / base if base > 0 else np.nan, n_pool=int(m.sum())))
    return pd.DataFrame(rows)


# ── A4 학습 곡선 작업 ──
def init4():
    warnings.filterwarnings("ignore")
    G["d"], G["cue"] = load()


def task4(args):
    ty, target, frac, model = args
    d, cue = G["d"], G["cue"]
    g = d[d.agent_type == ty]
    sel, chk = g[g.part == "select"], g[g.part == "check"]
    logs = np.sort(sel.log_name.unique())
    rng = np.random.default_rng(0)
    keep = set(rng.permutation(logs)[: max(1, int(round(frac * len(logs))))])
    tr = sel[sel.log_name.isin(keep)]
    cols = [c for c in cue if tr[c].nunique(dropna=True) > 1]
    lp = lambda x: np.log(np.clip(x[[f"pp_{k}" for k in range(4)]].to_numpy(float), 1e-6, None))
    if target == "T1":
        y = tr.label.to_numpy(int)
        if model == "linear":
            P = EV.joint_proba(lp(tr), y, lp(chk), tr[cols], chk[cols])
        else:
            Xtr, Xte = np.c_[lp(tr), tr[cols].to_numpy(float)], np.c_[lp(chk), chk[cols].to_numpy(float)]
            m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=0).fit(Xtr, y)
            P = np.full((len(chk), 4), 1e-6); P[:, m.classes_.astype(int)] = m.predict_proba(Xte); P /= P.sum(1, keepdims=True)
        loss = EV.nll(P, chk.label.to_numpy(int))
    elif target == "T2":
        Y = tr[["fut_dx", "fut_dy"]].to_numpy(float)
        ok = np.isfinite(Y).all(1)
        A, B = EV._prep(tr[cols], chk[cols])
        if model == "linear":
            pr = Ridge(alpha=1.0).fit(A[ok], Y[ok]).predict(B)
        else:
            pr = np.c_[[HistGradientBoostingRegressor(max_iter=300, learning_rate=0.1, random_state=0).fit(A[ok], Y[ok, j]).predict(B) for j in range(2)]].T
        loss = np.hypot(pr[:, 0] - chk.fut_dx.to_numpy(float), pr[:, 1] - chk.fut_dy.to_numpy(float))
    else:
        y = tr.onset.to_numpy(int)
        A, B = EV._prep(tr[cols], chk[cols])
        if model == "linear":
            p = LogisticRegression(C=1.0, max_iter=2000).fit(A, y).predict_proba(B)[:, 1]
        else:
            p = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=0).fit(A, y).predict_proba(B)[:, 1]
        p = np.clip(p, 1e-6, 1 - 1e-6); yc = chk.onset.to_numpy(int)
        loss = -(yc * np.log(p) + (1 - yc) * np.log(1 - p))
    return ty, target, frac, model, chk.sample_id.to_numpy(), loss


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=8); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    d, cue = load()
    c0 = d[d.part == "check"].reset_index(drop=True)
    print("점검 샘플", len(c0), "· 유형별", c0.agent_type.value_counts().to_dict())

    # ── 풀과 A1·A3·A5 (예산 3개) ──
    attrs = ["label", "B_argmax", "city", "zone", "speed_bin", "near"]
    A1, A3, A5, P5 = [], [], [], None
    for B in BUDGETS:
        c = pools(c0, B, np.random.default_rng(0))
        if B == 0.05:
            P5 = c
        t = pd.concat([a1(c, attrs), a1_queries(c, None)]); t["budget"] = B; A1.append(t)
        for ty, g in c.groupby("agent_type"):
            for pname in POOLS:
                m = pool_mask(g, pname)
                h = g[m]
                A3.append(dict(budget=B, type=ty, pool=pname, n=len(h), noise=h.noise.mean(), amb=h.noise_amb.mean(), gap=h.noise_gap.mean(),
                               jump=h.noise_jump.mean(), offmap=h.noise_offmap.mean(), noise_base=g.noise.mean()))
                A5.append(dict(budget=B, type=ty, pool=pname, n=len(h), near=h.near.mean(), near_base=g.near.mean()))
        print(f"  예산 {B}: 풀 크기", c.groupby("agent_type").in_comb.sum().to_dict(), "· 구성", c[c.pool != ""].groupby(["agent_type", "pool"]).size().to_dict())
    A1 = pd.concat(A1); A3 = pd.DataFrame(A3); A5 = pd.DataFrame(A5)
    A1.to_csv(OUT / "a1_enrich.csv", index=False); A3.to_csv(OUT / "a3_noise.csv", index=False); A5.to_csv(OUT / "a5_near.csv", index=False)
    c = P5
    c[["sample_id", "agent_type", "label", "pool", "in_comb", "in_rand", "in_prop", "in_res"]].to_parquet(OUT / "pools_b05.parquet", index=False)

    # ── A2 새로움: 10-NN 거리, 군집 ──
    A2, CL = [], []
    clusters = pd.Series(-1, index=c.index)
    for ty, g in c.groupby("agent_type"):
        sel = d[(d.part == "select") & (d.agent_type == ty)]
        cols = [x for x in cue if sel[x].nunique(dropna=True) > 1]
        ref = sel.sample(min(50000, len(sel)), random_state=0)
        Zr, Zg = EV._prep(ref[cols], g[cols])
        nn = NearestNeighbors(n_neighbors=10).fit(Zr)
        dist = nn.kneighbors(Zg)[0][:, -1]
        g = g.assign(knn=dist)
        rmed = np.median(dist[pool_mask(g, "무작위")])
        for pname in POOLS:
            m = pool_mask(g, pname)
            A2.append(dict(type=ty, pool=pname, n=int(m.sum()), knn_median=float(np.median(dist[m])), ratio_vs_random=float(np.median(dist[m]) / rmed)))
        # 군집: 결합 선택 안
        h = g[pool_mask(g, "결합 선택")]
        Zc = EV._prep(h[cols], h[cols])[1]
        X = np.c_[Zc, StandardScaler().fit_transform(np.c_[np.log1p(h.fde_ctrv.fillna(0)), h.V_L1_excess]), np.eye(4)[h.label.astype(int)]]
        best = None
        for k in range(2, 11):
            labs = [KMeans(k, n_init=3, random_state=s).fit_predict(X) for s in range(5)]
            ari = np.mean([adjusted_rand_score(labs[0], l) for l in labs[1:]])
            sil = silhouette_score(X, labs[0], sample_size=min(3000, len(X)), random_state=0)
            CL.append(dict(type=ty, k=k, silhouette=sil, seed_ari=ari))
            if ari >= 0.8 and (best is None or sil > best[1]):
                best = (k, sil, labs[0])
        if best is None:
            k = 2; labs0 = KMeans(2, n_init=3, random_state=0).fit_predict(X); best = (2, np.nan, labs0)
        clusters.loc[h.index] = best[2]
        print(f"  군집 {ty}: k = {best[0]}")
    A2 = pd.DataFrame(A2); A2.to_csv(OUT / "a2_knn.csv", index=False); pd.DataFrame(CL).to_csv(OUT / "a2_k_select.csv", index=False)
    c["cluster"] = clusters

    # 군집 설명: 크기, 풀 구성, 행동, 주 쿼리(농축비 최대)
    CD = []
    for (ty, k), h in c[c.cluster >= 0].groupby(["agent_type", "cluster"]):
        g = c[c.agent_type == ty]
        qs = [f"q_{x}" for x in (VEH_Q if ty == "vehicle" else PED_Q)]
        enr = {qq[2:]: (h[qq].mean() / g[qq].mean()) if g[qq].mean() > 0 else 0 for qq in qs}
        topq = max(enr, key=enr.get)
        lab = h.label.value_counts(normalize=True)
        CD.append(dict(type=ty, cluster=int(k), n=len(h), share=len(h) / int(pool_mask(g, "결합 선택").sum()),
                       prop_only=(h.pool == "제안만").mean(), res_only=(h.pool == "잔차만").mean(), both=(h.pool == "둘 다").mean(),
                       top_label=LAB[ty][int(lab.index[0])], top_label_share=float(lab.iloc[0]), top_query=topq, top_query_enrich=enr[topq],
                       top_query_share=float(h[f"q_{topq}"].mean()), noise=h.noise.mean(), near=h.near.mean(), v0_median=float(h.cue_v0.median())))
    CD = pd.DataFrame(CD)

    # ── A4 학습 가능성 ──
    tasks = [(ty, t, f, "linear") for ty in ["vehicle", "pedestrian"] for t in ["T1", "T2", "T3"] for f in FRACS]
    tasks += [(ty, t, 1.0, "hgb") for ty in ["vehicle", "pedestrian"] for t in ["T1", "T2", "T3"]]
    L = {}
    with Pool(a.workers, initializer=init4) as p:
        for ty, t, f, mdl, sid, loss in p.imap_unordered(task4, tasks):
            L[(ty, t, f, mdl)] = pd.Series(loss, index=sid)
            print(f"  A4 {ty} {t} {f} {mdl}", flush=True)
    rows = []
    groups = {}
    for ty, g in c.groupby("agent_type"):
        groups[(ty, "무작위")] = g.sample_id[pool_mask(g, "무작위")]
        groups[(ty, "결합 선택")] = g.sample_id[pool_mask(g, "결합 선택")]
        groups[(ty, "제안만")] = g.sample_id[pool_mask(g, "제안만")]
        groups[(ty, "잔차만")] = g.sample_id[pool_mask(g, "잔차만")]
        for k, h in g[g.cluster >= 0].groupby("cluster"):
            groups[(ty, f"군집 {int(k)}")] = h.sample_id
    for (ty, gname), sids in groups.items():
        for t in ["T1", "T2", "T3"]:
            lv = {f: float(L[(ty, t, f, "linear")].loc[sids].mean()) for f in FRACS}
            lh = float(L[(ty, t, 1.0, "hgb")].loc[sids].mean())
            rows.append(dict(type=ty, group=gname, target=t, n=len(sids), **{f"L{int(f * 100)}": lv[f] for f in FRACS}, L_hgb=lh,
                             d_data=(lv[0.25] - lv[1.0]) / lv[0.25] if lv[0.25] > 0 else np.nan, d_cap=(lv[1.0] - lh) / lv[1.0] if lv[1.0] > 0 else np.nan))
    A4 = pd.DataFrame(rows)
    ref = A4[A4.group == "무작위"].set_index(["type", "target"])
    def cls(r):
        rd, rc = ref.loc[(r.type, r.target), "d_data"], ref.loc[(r.type, r.target), "d_cap"]
        if r.d_data >= 0.10 and r.d_data >= rd + 0.05:
            return "데이터 부족형"
        if r.d_cap >= 0.10 and r.d_cap >= rc + 0.05:
            return "모델 부족형"
        return "예측 불가형"
    A4["class"] = [cls(r) if r.group.startswith("군집") else "" for r in A4.itertuples()]
    A4.to_csv(OUT / "a4_learnability.csv", index=False)
    # 군집 판정 → 결합 선택 안 비중 (대상별)
    share = {}
    for (ty, t), h in A4[A4.group.str.startswith("군집")].groupby(["type", "target"]):
        ncl = c[(c.agent_type == ty) & (c.cluster >= 0)].shape[0]
        share[(ty, t)] = {k: float(h[h["class"] == k].n.sum() / ncl) for k in ["데이터 부족형", "모델 부족형", "예측 불가형"]}
    CD.to_csv(OUT / "a2_clusters.csv", index=False)
    c[["sample_id", "cluster"]].to_parquet(OUT / "clusters_b05.parquet", index=False)

    # ── eval3 기술 재현 (A1, 정의 변경 없음) ──
    e = pd.read_parquet("data/runs/eval3/eval3_samples.parquet")
    qc = [x for x in e.columns if x.startswith("q_")]; e[qc] = e[qc].fillna(0)
    e["near"] = ((e.gap2_now.astype(float) < 10) | (e.ttc2_now.astype(float) < 5)).astype(int)
    e["zone"] = np.where(e.agent_type == "vehicle", e.ctx_v_zone, e.ctx_p_zone)
    e["speed_bin"] = pd.cut(e.cue_v0, [-1, 0.5, 2, 5, 10, 100], labels=["<0.5", "0.5-2", "2-5", "5-10", "10+"]).astype(str)
    e["B_argmax"] = "na"; e["city"] = "las_vegas"
    ce = pools(e.reset_index(drop=True), 0.05, np.random.default_rng(0))
    E1 = pd.concat([a1(ce, ["label", "zone", "speed_bin", "near"]), a1_queries(ce, None)])
    E1.to_csv(OUT / "eval3_a1_enrich.csv", index=False)
    dv = A1[(A1.budget == 0.05)]
    rep = []
    for ty in ["vehicle", "pedestrian"]:
        x = dv[(dv.type == ty) & (dv.pool == "결합 선택") & dv.attr.isin(["label", "zone", "speed_bin", "near", "query"])].set_index(["attr", "value"]).enrich
        y = E1[(E1.type == ty) & (E1.pool == "결합 선택")].set_index(["attr", "value"]).enrich
        j = pd.concat([x, y], axis=1, keys=["dev", "eval3"]).dropna()
        rep.append(dict(type=ty, n_items=len(j), spearman=float(spearmanr(j.dev, j.eval3).statistic)))
    REP = pd.DataFrame(rep)

    # ── 판정 ──
    comb_noise = A3[(A3.budget == 0.05) & (A3.pool == "결합 선택")].set_index("type").noise.to_dict()
    near = A5[(A5.budget == 0.05) & (A5.pool == "결합 선택")].set_index("type").near.to_dict()
    verdict = dict(noise_comb=comb_noise, refine_default=bool(max(comb_noise.values()) >= 0.30),
                   learnability_share={f"{ty}|{t}": v for (ty, t), v in share.items()},
                   near_comb=near, nps_hold=bool(max(near.values()) < 0.10),
                   eval3_spearman=REP.set_index("type").spearman.to_dict(), eval3_hold=bool(REP.spearman.min() < 0.5))
    per_target = {}
    for t in ["T1", "T2", "T3"]:
        dl = np.mean([share[(ty, t)]["데이터 부족형"] for ty in ["vehicle", "pedestrian"]])
        ml = np.mean([share[(ty, t)]["모델 부족형"] for ty in ["vehicle", "pedestrian"]])
        ul = np.mean([share[(ty, t)]["예측 불가형"] for ty in ["vehicle", "pedestrian"]])
        per_target[t] = dict(data_limited=dl, model_limited=ml, unpredictable=ul,
                             decision=("능동 학습형 추가" if dl >= 0.40 else ("모델 용량 먼저" if ml > max(dl, ul) else ("범위 축소" if ul > max(dl, ml) else "혼합"))))
    verdict["per_target"] = per_target
    verdict["primary_target"] = max(per_target, key=lambda t: per_target[t]["data_limited"])
    json.dump(verdict, open(OUT / "verdict.json", "w"), indent=1, ensure_ascii=False)

    pd.set_option("display.width", 240); pd.set_option("display.max_columns", 40)
    print("\nA3 잡음 (예산 5%)\n", A3[A3.budget == 0.05].round(3).to_string(index=False))
    print("\nA5 근접 (예산 5%)\n", A5[A5.budget == 0.05].round(3).to_string(index=False))
    print("\nA2 10-NN 거리\n", A2.round(3).to_string(index=False))
    print("\n군집\n", CD.round(3).to_string(index=False))
    print("\nA4\n", A4.round(3).to_string(index=False))
    print("\neval3 재현\n", REP.round(3).to_string(index=False))
    print("\n판정\n", json.dumps(verdict, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
