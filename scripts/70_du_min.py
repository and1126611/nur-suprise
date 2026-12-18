"""하류 효용 a안 — 최소 직접 검정 (decisions.csv 2026-12-17 사전 고정, 개발 세트 탐색).

  python scripts/70_du_min.py

개발 세트 로그를 기본 40 / 후보 풀 40 / 내부 평가 20 으로 나누고(도시 층화, seed 0),
후보 풀에서 방법별로 5% 를 골라 기본 학습에 더한 뒤 3 s 변위 예측기(HGB)를 다시 학습,
내부 평가의 숨긴 범주 사건 오차를 비교한다.
출력 data/runs/expviol/du_min/: errors.parquet, summary.csv, verdict.json
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nursurp.v2 import expviol as EV  # noqa: E402

OUT = Path("data/runs/expviol/du_min")
HIDDEN = {"vehicle": ["sudden_stop", "hard_accel", "reverse"], "pedestrian": ["path_entry"]}
BLIND = ["reverse", "path_entry"]
BUDGET, CAP, NBOOT = 0.05, 3, 1000
METHODS = ["base", "random", "residual", "proposed", "combined", "uncertainty"]


def load():
    cfg = yaml.safe_load(open("configs/expviol.yaml"))
    b = pd.read_parquet("data/runs/expviol/bk.parquet", columns=["sample_id", "agent_type", "label", "log_name", "city"])
    q = pd.read_parquet("data/runs/expviol/queries.parquet")
    tg = pd.read_parquet("data/runs/surprise_v2/srw/targets.parquet", columns=["sample_id", "fut_dx", "fut_dy", "fde_ctrv"])
    sm = pd.read_parquet("data/runs/surprise_v2/longtail/samples.parquet", columns=["sample_id", "clip_token", "track_id"])
    pr = pd.read_parquet("data/cache/prior/8ab09afbe7/prior_probs.parquet")
    pr = pr[pr.model_fold >= 0][["sample_id"] + [f"p_{k}" for k in range(4)]].rename(columns={f"p_{k}": f"pp_{k}" for k in range(4)})
    cf = pd.read_parquet("data/cache/samples/4b6d07f307/cue_features.parquet")
    d = b.merge(q, on="sample_id", how="left").merge(tg, on="sample_id").merge(sm, on="sample_id").merge(pr, on="sample_id").merge(cf, on="sample_id")
    qc = [c for c in d.columns if c.startswith("q_")]
    d[qc] = d[qc].fillna(0)
    d = d[np.isfinite(d.fut_dx) & np.isfinite(d.fut_dy)].reset_index(drop=True)
    cue = [c for g in cfg["cue_groups"].values() for c in g if c in d.columns]
    return d, cue


def split_logs(d, rng):
    part = {}
    for city, g in d.groupby("city"):
        logs = rng.permutation(np.sort(g.log_name.unique()))
        n = len(logs); a, b = int(round(0.4 * n)), int(round(0.8 * n))
        part.update({l: "base" for l in logs[:a]}); part.update({l: "pool" for l in logs[a:b]}); part.update({l: "eval" for l in logs[b:]})
    return d.log_name.map(part)


def select(pool, score, n, rng):
    """점수 내림차순, 트랙당 최대 CAP 샘플로 n 개."""
    order = np.argsort(-(score + 1e-9 * rng.random(len(score))))
    taken, cnt = [], {}
    keys = (pool.clip_token.astype(str) + ":" + pool.track_id.astype(str)).to_numpy()
    for i in order:
        k = keys[i]
        if cnt.get(k, 0) >= CAP:
            continue
        cnt[k] = cnt.get(k, 0) + 1
        taken.append(i)
        if len(taken) >= n:
            break
    return pool.index.to_numpy()[taken]


def fit_predict(tr, te, cols):
    A, B = EV._prep(tr[cols], te[cols])
    Y = tr[["fut_dx", "fut_dy"]].to_numpy(float)
    pr = np.c_[[HistGradientBoostingRegressor(max_iter=300, learning_rate=0.1, random_state=0).fit(A, Y[:, j]).predict(B) for j in range(2)]].T
    return np.hypot(pr[:, 0] - te.fut_dx.to_numpy(float), pr[:, 1] - te.fut_dy.to_numpy(float))


def main():
    warnings.filterwarnings("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    d, cue = load()
    d["split"] = split_logs(d, rng)
    print("분할 샘플:", d.groupby(["agent_type", "split"]).size().to_dict())
    lp = lambda x: np.log(np.clip(x[[f"pp_{k}" for k in range(4)]].to_numpy(float), 1e-6, None))
    errs, sel_info = [], []
    for ty in ["vehicle", "pedestrian"]:
        g = d[d.agent_type == ty]
        base, pool, ev = g[g.split == "base"], g[g.split == "pool"], g[g.split == "eval"]
        cols = [c for c in cue if base[c].nunique(dropna=True) > 1]
        # 후보 풀 점수: 결합 모델은 기본 부분으로만 학습
        Pj = EV.joint_proba(lp(base), base.label.to_numpy(int), lp(pool), base[cols], pool[cols])
        Pb = EV.joint_proba(lp(base), base.label.to_numpy(int), lp(base), base[cols], base[cols])
        vb = EV.nll(Pb, base.label.to_numpy(int))
        cls_mean = pd.Series(vb).groupby(base.label.to_numpy(int)).mean()
        v = EV.nll(Pj, pool.label.to_numpy(int))
        excess = v - pool.label.map(cls_mean).to_numpy()
        A, B = EV._prep(base[cols], pool[cols])
        Pc = EV._lr_proba(A, base.label.to_numpy(int), B)
        unc = -(Pc * np.log(np.clip(Pc, 1e-9, None))).sum(1)
        rp = pd.Series(excess).rank(pct=True).to_numpy()
        rr = pd.Series(pool.fde_ctrv.to_numpy()).rank(pct=True).fillna(0).to_numpy()
        scores = {"random": rng.random(len(pool)), "residual": rr + 1e-12 * rp, "proposed": rp, "combined": np.maximum(rp, rr) + 1e-9 * rp, "uncertainty": unc}
        n = int(round(BUDGET * len(pool)))
        for m in METHODS:
            add = np.array([], int) if m == "base" else select(pool, scores[m], n, rng)
            tr = pd.concat([base, pool.loc[add]])
            e = fit_predict(tr, ev, cols)
            errs.append(pd.DataFrame({"method": m, "type": ty, "sample_id": ev.sample_id.to_numpy(), "log_name": ev.log_name.to_numpy(), "err": e}))
            if m != "base":
                s = pool.loc[add]
                sel_info.append(dict(type=ty, method=m, n_added=len(add), **{f"hid_{x}": float(s[f"q_{x}"].mean()) for x in HIDDEN[ty]}))
            print(f"  {ty} {m}: 추가 {len(add)} · 평가 오차 {e.mean():.3f}", flush=True)
    E = pd.concat(errs, ignore_index=True)
    E.to_parquet(OUT / "errors.parquet", index=False)
    pd.DataFrame(sel_info).to_csv(OUT / "selected.csv", index=False)

    # 평가 표: 범주 표시
    q = d[d.split == "eval"][["sample_id"] + [f"q_{x}" for x in sorted({x for v in HIDDEN.values() for x in v})]]
    W = E.pivot_table(index=["type", "sample_id", "log_name"], columns="method", values="err").reset_index().merge(q, on="sample_id")
    def catmean(df, cats):
        vals = []
        for ty, cs in HIDDEN.items():
            for x in cs:
                if x not in cats:
                    continue
                h = df[(df.type == ty) & (df[f"q_{x}"] == 1)]
                if len(h):
                    vals.append(h[METHODS].mean())
        return pd.concat(vals, axis=1).mean(1) if vals else pd.Series(np.nan, index=METHODS)
    allc = sorted({x for v in HIDDEN.values() for x in v})
    point = catmean(W, allc); blind = catmean(W, BLIND); overall = W[METHODS].mean()
    rows = []
    for ty, cs in HIDDEN.items():
        for x in cs:
            h = W[(W.type == ty) & (W[f"q_{x}"] == 1)]
            rows.append(dict(category=f"{ty}:{x}", n=len(h), **{m: h[m].mean() for m in METHODS}))
    rows.append(dict(category="숨긴 범주 평균", n=int(sum(r["n"] for r in rows)), **point.to_dict()))
    rows.append(dict(category="사각지대(후진·경로 진입) 평균", n=np.nan, **blind.to_dict()))
    rows.append(dict(category="전체", n=len(W), **overall.to_dict()))
    S = pd.DataFrame(rows); S.to_csv(OUT / "summary.csv", index=False)

    # 부트스트랩 (내부 평가 로그)
    logs = W.log_name.unique(); byl = {l: g.index.to_numpy() for l, g in W.groupby("log_name")}
    br = np.random.default_rng(0)
    D = {k: [] for k in ["U1_vs_residual", "U1_vs_random", "U2_rel", "U3_vs_residual"]}
    for _ in range(NBOOT):
        idx = np.concatenate([byl[l] for l in br.choice(logs, len(logs))])
        w = W.loc[idx]
        p = catmean(w, allc); bl = catmean(w, BLIND); ov = w[METHODS].mean()
        D["U1_vs_residual"].append(p.combined - p.residual); D["U1_vs_random"].append(p.combined - p.random)
        D["U2_rel"].append(ov.combined / ov.base - 1); D["U3_vs_residual"].append(bl.combined - bl.residual)
    ci = {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in D.items()}
    est = {"U1_vs_residual": float(point.combined - point.residual), "U1_vs_random": float(point.combined - point.random),
           "U2_rel": float(overall.combined / overall.base - 1), "U3_vs_residual": float(blind.combined - blind.residual)}
    verdict = dict(estimate=est, ci95=ci,
                   U1_pass=bool(ci["U1_vs_residual"][1] < 0 and ci["U1_vs_random"][1] < 0),
                   U2_pass=bool(ci["U2_rel"][1] < 0.02), U3_pass=bool(ci["U3_vs_residual"][1] < 0))
    json.dump(verdict, open(OUT / "verdict.json", "w"), indent=1, ensure_ascii=False)
    pd.set_option("display.width", 220)
    print(S.round(4).to_string(index=False))
    print(pd.DataFrame(sel_info).round(3).to_string(index=False))
    print(json.dumps(verdict, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
