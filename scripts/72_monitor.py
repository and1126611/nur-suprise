"""용도 전환 c2 — 실시간 예측 실패 감시기 (reports/repurpose_plan.md, decisions.csv 2026-12-17 사전 고정).

  python scripts/72_monitor.py

실패(평가용) = 결합 순위(max(V_L1 초과, CTRV 잔차) 유형 안 순위) 상위 5%. 감시기는 t0 이전 정보만 쓴다.
M_phys(운동학 + 근접) / M_unc(H_cue, H_prior, H_joint) / M_all. 유형별 로지스틱(balanced).
학습 = 개발 선택 부분, 판정 = 개발 점검 부분(로그 부트스트랩 1,000). eval3 는 동결 모델로 보조 점검(일부 재사용).
출력 data/runs/expviol/monitor/: results.csv, coverage.csv, verdict.json
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

OUT = Path("data/runs/expviol/monitor")
B, RATES, NBOOT = 0.05, [0.05, 0.10], 1000
KIN = ["cue_v0", "cue_v_m1", "cue_v_m2", "cue_a_long", "cue_a_lat", "cue_jerk_max", "cue_yaw_rate_05", "cue_yaw_rate_10", "cue_dpsi_1s", "cue_dpsi_2s",
       "cue_kappa", "cue_lat_drift_1s", "cue_still_frac", "cue_dv_1s", "cue_phys_dpsi", "cue_phys_dy", "cue_phys_vend"]
PROX = ["log_gap", "ttc_c"]
UNC = ["H_cue", "H_prior", "H_joint"]
MODELS = {"M_phys": KIN + PROX, "M_unc": UNC, "M_all": KIN + PROX + UNC}


def ent(P):
    P = np.clip(P, 1e-9, None); P = P / P.sum(1, keepdims=True)
    return -(P * np.log(P)).sum(1)


def common(d):
    d["log_gap"] = np.log1p(d.gap2_now.astype(float).clip(0, 200)).fillna(np.log1p(200))
    d["ttc_c"] = d.ttc2_now.astype(float).clip(0, 10).fillna(10)
    d["H_joint"] = ent(d[[f"pj_{k}" for k in range(4)]].to_numpy(float))
    return d


def load_dev():
    b = pd.read_parquet("data/runs/expviol/bk.parquet", columns=["sample_id", "agent_type", "label", "part", "log_name", "V_L1_excess"]
                        + [f"pj_{k}" for k in range(4)] + [f"pn_{k}" for k in range(4)])
    tg = pd.read_parquet("data/runs/surprise_v2/srw/targets.parquet", columns=["sample_id", "fde_ctrv"])
    rf = pd.read_parquet("data/runs/surprise_v2/risk/risk_feats.parquet", columns=["sample_id", "gap2_now", "ttc2_now"])
    sm = pd.read_parquet("data/runs/surprise_v2/longtail/samples.parquet", columns=["sample_id", "on_cue_raw"])
    cf = pd.read_parquet("data/cache/samples/4b6d07f307/cue_features.parquet", columns=["sample_id"] + KIN)
    d = b.merge(tg, on="sample_id", how="left").merge(rf, on="sample_id", how="left").merge(sm, on="sample_id").merge(cf, on="sample_id")
    d["H_cue"] = d.on_cue_raw
    d["H_prior"] = ent(d[[f"pn_{k}" for k in range(4)]].to_numpy(float))
    return common(d)


def load_eval3():
    e = pd.read_parquet("data/runs/eval3/eval3_samples.parquet")
    e["H_cue"] = e.on_cue_raw; e["part"] = "eval3"
    return common(e)


def mark_failure(d):
    d = d.copy(); d["fail"] = 0; d["pool"] = ""
    for (ty, part), g in d.groupby(["agent_type", "part"]):
        n = int(round(B * len(g)))
        rp = g.V_L1_excess.rank(pct=True).to_numpy(); rr = g.fde_ctrv.rank(pct=True).fillna(0).to_numpy()
        idx = g.index.to_numpy()
        top = lambda sc: set(idx[np.argsort(-sc)[:n]])
        sp, sr, sc = top(rp), top(rr + 1e-12 * rp), top(np.maximum(rp, rr) + 1e-9 * rp)
        d.loc[list(sc), "fail"] = 1
        d.loc[[i for i in sc if i in sp and i not in sr], "pool"] = "제안만"
        d.loc[[i for i in sc if i in sr and i not in sp], "pool"] = "잔차만"
        d.loc[[i for i in sc if i in sp and i in sr], "pool"] = "둘 다"
    return d


def fit(tr, cols):
    X = tr[cols].astype(float); med = X.median()
    sc = StandardScaler().fit(X.fillna(med))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = LogisticRegression(class_weight="balanced", max_iter=2000).fit(sc.transform(X.fillna(med)), tr.fail.to_numpy(int))
    return lambda te: m.predict_proba(sc.transform(te[cols].astype(float).fillna(med)))[:, 1]


def alarm(score, rate, rng):
    n = int(round(rate * len(score)))
    o = np.argsort(-(score + 1e-12 * rng.random(len(score))))
    a = np.zeros(len(score), bool); a[o[:n]] = True
    return a


def evaluate(te, scores, rng):
    rows, cov = [], []
    y = te.fail.to_numpy(int)
    for mname, s in scores.items():
        r = dict(model=mname, n=len(te), n_fail=int(y.sum()), auroc=float(roc_auc_score(y, s)))
        for rate in RATES:
            a = alarm(s, rate, np.random.default_rng(0))
            r[f"recall@{int(rate * 100)}"] = float(a[y == 1].mean()); r[f"precision@{int(rate * 100)}"] = float(y[a].mean())
            for pool in ["제안만", "잔차만", "둘 다"]:
                m = (te.pool == pool).to_numpy()
                cov.append(dict(model=mname, rate=rate, pool=pool, n=int(m.sum()), coverage=float(a[m].mean()) if m.any() else np.nan))
        rows.append(r)
    return pd.DataFrame(rows), pd.DataFrame(cov)


def boot(te, scores, logs_col="log_name"):
    rng = np.random.default_rng(0)
    a = {m: alarm(s, 0.10, np.random.default_rng(0)) for m, s in scores.items()}
    y = te.fail.to_numpy(int); pp = (te.pool == "제안만").to_numpy()
    logs = te[logs_col].to_numpy(); ul = np.unique(logs); byl = {l: np.flatnonzero(logs == l) for l in ul}
    d1, d2 = [], []
    for _ in range(NBOOT):
        idx = np.concatenate([byl[l] for l in rng.choice(ul, len(ul))])
        yy, pi = y[idx] == 1, pp[idx]
        d1.append(a["M_all"][idx][yy].mean() - a["M_phys"][idx][yy].mean())
        d2.append(a["M_unc"][idx][pi].mean() - a["M_phys"][idx][pi].mean() if pi.any() else np.nan)
    est1 = a["M_all"][y == 1].mean() - a["M_phys"][y == 1].mean(); est2 = a["M_unc"][pp].mean() - a["M_phys"][pp].mean()
    return dict(W1=float(est1), W1_ci=[float(np.nanpercentile(d1, 2.5)), float(np.nanpercentile(d1, 97.5))],
                W2=float(est2), W2_ci=[float(np.nanpercentile(d2, 2.5)), float(np.nanpercentile(d2, 97.5))])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    dev = mark_failure(load_dev()); e3 = mark_failure(load_eval3())
    R, C, V = [], [], {}
    for ty in ["pedestrian", "vehicle"]:
        tr = dev[(dev.agent_type == ty) & (dev.part == "select")]
        fns = {m: fit(tr, cols) for m, cols in MODELS.items()}
        for src, te in [("dev_check", dev[(dev.agent_type == ty) & (dev.part == "check")].reset_index(drop=True)),
                        ("eval3 (보조, 일부 재사용)", e3[e3.agent_type == ty].reset_index(drop=True))]:
            sc = {m: f(te) for m, f in fns.items()}
            r, c = evaluate(te, sc, rng); r["type"] = ty; r["source"] = src; c["type"] = ty; c["source"] = src
            R.append(r); C.append(c)
            V[f"{ty}|{src}"] = boot(te, sc)
    R = pd.concat(R); C = pd.concat(C)
    R.to_csv(OUT / "results.csv", index=False); C.to_csv(OUT / "coverage.csv", index=False)
    ped = V["pedestrian|dev_check"]
    verdict = dict(detail=V, W1_pass=bool(ped["W1_ci"][0] > 0), W2_pass=bool(ped["W2_ci"][0] > 0))
    json.dump(verdict, open(OUT / "verdict.json", "w"), indent=1, ensure_ascii=False)
    pd.set_option("display.width", 220)
    print(R.round(3).to_string(index=False))
    print(C[C.rate == 0.10].pivot_table(index=["source", "type", "model"], columns="pool", values="coverage").round(3).to_string())
    print(json.dumps(verdict, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
