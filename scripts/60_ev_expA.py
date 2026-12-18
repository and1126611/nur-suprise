"""기대 위반 P4: 실험 A — 숨긴 범주 재현율 (configs/expviol.yaml experiment_A, 관문 2).

  python scripts/60_ev_expA.py

점검 부분, 유형별 예산(상위 1·5·10% 샘플). 사건 = (클립, 트랙, 숨긴 쿼리) — 그 사건이 창에 든 샘플 하나라도 예산 안이면 발견.
주 지표 = 숨긴 범주 4개 평균 재현율@5%, proposed_primary(V_L1_excess) − residual_cv, 로그 부트스트랩 200.
출력 data/runs/expviol/: expA_recall.csv, expA_primary.csv
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("data/runs/expviol")
BUDGETS = [0.01, 0.05, 0.10]
METHODS = {"random": None, "rule_known": "rule_known", "residual_cv": "fde_cv", "residual_ctrv": "fde_ctrv", "uncertainty": "on_cue_raw",
           "proposed_primary(V_L1_excess)": "V_L1_excess", "V_L1": "V_L1", "B_max": "B_max", "A(갑작스러움)": "A", "D(사전 충돌)": "D",
           "S_tmax(순간 놀람)": "S_tmax"}


def main():
    rng = np.random.default_rng(0)
    b = pd.read_parquet(OUT / "bk.parquet")
    q = pd.read_parquet(OUT / "queries.parquet")
    hid = pd.read_csv(OUT / "hidden.csv")
    T = pd.read_parquet(OUT / "temporal.parquet")[["sample_id", "A", "S_tmax"]]
    tg = pd.read_parquet("data/runs/surprise_v2/srw/targets.parquet")[["sample_id", "fde_cv", "fde_ctrv"]]
    sm = pd.read_parquet("data/runs/surprise_v2/longtail/samples.parquet", columns=["sample_id", "clip_token", "track_id", "on_cue_raw"])
    d = b.merge(q, on="sample_id", how="left").merge(T, on="sample_id", how="left").merge(tg, on="sample_id", how="left").merge(sm, on="sample_id")
    d = d[d.part == "check"].copy()
    qcols = [c for c in d.columns if c.startswith("q_")]
    d[qcols] = d[qcols].fillna(0)
    hidden = {r.query: r.type for r in hid.itertuples()}
    known = {ty: [c for c in qcols if c[2:] not in hidden and ((ty == "vehicle") == (c[2:] in
             ["sudden_stop", "hard_accel", "cut_in", "pull_out", "u_turn", "reverse", "hesitation", "lane_drift"]))] for ty in ["vehicle", "pedestrian"]}
    d["rule_known"] = 0.0
    for ty, cols in known.items():
        m = d.agent_type == ty
        d.loc[m, "rule_known"] = d.loc[m, cols].sum(1)
    d["random"] = rng.random(len(d))
    print("결측 비율:", {c: round(d[c].isna().mean(), 4) for c in ["fde_cv", "A", "D", "V_L1_excess"]})

    # 예산 안 여부 (유형별, 동률은 무작위 순서로)
    tie = rng.random(len(d))
    inb = {}
    for mname, col in METHODS.items():
        col = col or "random"
        for ty in ["vehicle", "pedestrian"]:
            g = d[d.agent_type == ty]
            sc = g[col].fillna(g[col].min() - 1).to_numpy() + tie[d.agent_type.to_numpy() == ty] * 1e-9
            order = np.argsort(-sc); rank = np.empty(len(g)); rank[order] = np.arange(len(g))
            for B in BUDGETS:
                inb[(mname, ty, B)] = pd.Series(rank < int(round(B * len(g))), index=g.index)

    # 사건 표 (숨긴 범주)
    ev_rows = []
    for qq, ty in hidden.items():
        g = d[(d.agent_type == ty) & (d[f"q_{qq}"] == 1)]
        for (ct, tid), h in g.groupby(["clip_token", "track_id"]):
            ev_rows.append(dict(query=qq, type=ty, log=h.log_name.iat[0], idx=list(h.index)))
    ev = pd.DataFrame(ev_rows)
    logs = d.log_name.unique()
    print("점검 사건:", ev.groupby("query").size().to_dict())

    def recall_table(evs):
        out = {}
        for (mname, ty, B), s in inb.items():
            for qq in [k for k, t in hidden.items() if t == ty]:
                e = evs[evs["query"] == qq]
                out[(mname, B, qq)] = np.mean([s.loc[i].any() for i in e.idx]) if len(e) else np.nan
        return out

    base = recall_table(ev)
    # 로그 부트스트랩
    boots = []
    li = {l: i for i, l in enumerate(logs)}
    found = {k: None for k in base}
    # 사건별 발견 여부 사전 계산
    F = {}
    for (mname, ty, B), s in inb.items():
        for qq in [k for k, t in hidden.items() if t == ty]:
            e = ev[ev["query"] == qq]
            F[(mname, B, qq)] = (e.log.map(li).to_numpy(), np.array([s.loc[i].any() for i in e.idx], float))
    for _ in range(200):
        w = np.bincount(rng.choice(len(logs), len(logs)), minlength=len(logs)).astype(float)
        r = {}
        for k, (lg, f) in F.items():
            ww = w[lg]; r[k] = (ww * f).sum() / ww.sum() if ww.sum() > 0 else np.nan
        boots.append(r)
    rows = []
    for (mname, B, qq), v in base.items():
        bs = np.array([x[(mname, B, qq)] for x in boots])
        rows.append(dict(method=mname, budget=B, query=qq, recall=v, lo=np.nanquantile(bs, .025), hi=np.nanquantile(bs, .975)))
    R = pd.DataFrame(rows)
    # 평균 재현율과 주 비교
    hq = list(hidden)
    mean_rows, prim = [], []
    for mname in METHODS:
        for B in BUDGETS:
            v = np.mean([base[(mname, B, x)] for x in hq])
            bs = np.array([np.nanmean([x[(mname, B, y)] for y in hq]) for x in boots])
            mean_rows.append(dict(method=mname, budget=B, query="평균(숨긴 4)", recall=v, lo=np.quantile(bs, .025), hi=np.quantile(bs, .975)))
    for B in BUDGETS:
        for comp in ["residual_cv", "residual_ctrv", "uncertainty"]:
            dv = np.mean([base[("proposed_primary(V_L1_excess)", B, x)] - base[(comp, B, x)] for x in hq])
            bs = np.array([np.nanmean([x[("proposed_primary(V_L1_excess)", B, y)] - x[(comp, B, y)] for y in hq]) for x in boots])
            prim.append(dict(budget=B, comparison=f"제안 − {comp}", diff=dv, lo=np.quantile(bs, .025), hi=np.quantile(bs, .975)))
    R = pd.concat([R, pd.DataFrame(mean_rows)], ignore_index=True)
    R.to_csv(OUT / "expA_recall.csv", index=False)
    P = pd.DataFrame(prim); P.to_csv(OUT / "expA_primary.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    piv = R[R.budget == 0.05].assign(v=lambda x: (x.recall * 100).round(1).astype(str) + " [" + (x.lo * 100).round(0).astype(int).astype(str) + "," + (x.hi * 100).round(0).astype(int).astype(str) + "]")
    print("\n== 재현율@5% (%) ==\n" + piv.pivot(index="method", columns="query", values="v").loc[list(METHODS)].to_string())
    print("\n== 평균 재현율 (1/5/10%) ==\n" + R[R["query"] == "평균(숨긴 4)"].pivot(index="method", columns="budget", values="recall").loc[list(METHODS)].round(3).to_string())
    print("\n== 주 비교 ==\n" + P.round(3).to_string(index=False))
    p5 = P[(P.budget == 0.05) & (P.comparison == "제안 − residual_cv")].iloc[0]
    print(f"\n관문 2 (점추정 제안 ≥ 등속 잔차): {'통과' if p5['diff'] >= 0 else '불통과'} · 주 가설 H4 (하한 > 0): {'통과' if p5['lo'] > 0 else '불통과'}")


if __name__ == "__main__":
    main()
