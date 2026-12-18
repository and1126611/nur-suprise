"""SRW 사후 탐색 (2026-12-15, 결과를 본 뒤 정한 탐색 — 확인 증거 아님).

  python scripts/46_srw_explore.py [--n-boot 100]

(A) 예측·견고 헤드: 사후 항 vs 실시간 항(on_ctx_q = KL(P_cue‖P_prior), on_cue_q = H(P_cue)), 단계 2종.
    선택 적합 → 점검 이탈도. 위험만 대비 개선, 맥락·단서 뺌 증가 (로그 부트스트랩 구간).
(B) V4 재점검: 실시간 가중치(예측 헤드, 단계 [0.8,0.95,0.99]) 와 사후 가중치, 상한 {2,3,5} × 혼합 λ {0.25,0.5,1}.
출력: data/runs/surprise_v2/srw/explore_online.csv, explore_v4.csv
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
from nursurp.v2 import longtail as LT  # noqa: E402

warnings.filterwarnings("ignore")
O = Path("data/runs/surprise_v2/srw")


def lvl(q, levels):
    return pd.Series(np.select([q < x for x in levels], [f"L{i}" for i in range(len(levels))], f"L{len(levels)}"), index=q.index)


def boot(df, vals, nb, seed=0):
    return LT.log_boot(df[["log_name"]].assign(v=vals), lambda z: z.v.sum(), nb, seed)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n-boot", type=int, default=100); a = ap.parse_args()
    p = load_config("configs/surprise_v2.yaml")["v2"]["srw"]
    sc = p["model"]["interaction_scale"]
    al = pd.read_csv(O / "alpha.csv").set_index("head").query("chosen").alpha
    d = pd.read_parquet(O / "data.parquet")
    t = pd.read_parquet(O / "targets.parquet")[["sample_id"] + W.V4_FEATS + ["fut_dx", "fut_dy"]]
    d = d.merge(t, on="sample_id", how="left")
    schemes = {"2단계": [0.8, 0.95], "3단계": [0.8, 0.95, 0.99]}
    rows = []
    for head, y in [("predict", "fde_cv"), ("robust", "fde_ctrv")]:
        D = d[d[y].notna()].copy()
        for sn, lv in schemes.items():
            for mode, (cq, uq) in {"사후": ("ctx_q", "cue_q"), "실시간": ("on_ctx_q", "on_cue_q")}.items():
                D["ctx_lvl"], D["cue_lvl"] = lvl(D[cq], lv), lvl(D[uq], lv)
                S, C = D[D.part == "select"], D[D.part == "check"]
                des, m = W.fit_head(S, y, "gamma", al[head], sc)
                full = W.unit_deviance(C[y].to_numpy(float), W.predict(des, m, C), "gamma")
                var = {"위험만": dict(pairs=[], main=["type", "risk"]),
                       "맥락 뺌": dict(pairs=[("cue_lvl", "risk")], main=["type", "cue_lvl", "risk"]),
                       "단서 뺌": dict(pairs=[("ctx_lvl", "risk")], main=["type", "ctx_lvl", "risk"])}
                r = {"head": head, "levels": sn, "mode": mode, "full": full.sum()}
                for nm, kw in var.items():
                    dv, mv = W.fit_head(S, y, "gamma", al[head], sc, **kw)
                    alt = W.unit_deviance(C[y].to_numpy(float), W.predict(dv, mv, C), "gamma")
                    lo, hi = boot(C, alt - full, a.n_boot)
                    r[f"{nm}_rel"], r[f"{nm}_lo"], r[f"{nm}_hi"] = (alt - full).sum() / full.sum(), lo / full.sum(), hi / full.sum()
                rows.append(r)
                print(head, sn, mode, {k: round(v, 4) for k, v in r.items() if k.endswith("_rel")}, flush=True)
    R = pd.DataFrame(rows); R.to_csv(O / "explore_online.csv", index=False)

    # (B) V4
    D = d[d.fde_cv.notna() & d[W.V4_FEATS + ["fut_dx", "fut_dy"]].notna().all(axis=1)].copy()
    S, C = D[D.part == "select"].copy(), D[D.part == "check"].copy()
    high = ((C[["ctx_q", "cue_q", "joint_q"]].max(axis=1) >= 0.95) & C.risk.isin(["R1", "R2", "R3", "R4"])).to_numpy()
    high_on = ((C[["on_ctx_q", "on_cue_q"]].max(axis=1) >= 0.95) & C.risk.isin(["R1", "R2", "R3", "R4"])).to_numpy()
    logs = C.log_name.unique(); rng = np.random.default_rng(0)
    idx = {lg: np.flatnonzero(C.log_name.to_numpy() == lg) for lg in logs}
    picks = [np.concatenate([idx[lg] for lg in rng.choice(logs, len(logs))]) for _ in range(a.n_boot)]
    out = []
    for mode, (cq, uq), lv in [("사후", ("ctx_q", "cue_q"), None), ("실시간", ("on_ctx_q", "on_cue_q"), schemes["3단계"])]:
        for X in (S, C):
            if lv is None:
                X["ctx_lvl"], X["cue_lvl"] = W.axis_level(X.ctx_q, X.cl_ctx, p["levels"]), W.axis_level(X.cue_q, X.cl_cue, p["levels"])
            else:
                X["ctx_lvl"], X["cue_lvl"] = lvl(X[cq], lv), lvl(X[uq], lv)
        des, m = W.fit_head(S, "fde_cv", "gamma", al["predict"], sc)
        mu = W.predict(des, m, S)
        for cap in [2, 3, 5]:
            w0 = W.sample_weights(S, mu, "conditional", cap)
            for lam in [0.25, 0.5, 1.0]:
                w = lam * w0 + (1 - lam)
                eu, ew = W.v4_errors(S, C, w)
                dd = ew - eu
                r = {"weights": mode, "cap": cap, "lambda": lam, "overall_rel": dd.sum() / eu.sum()}
                for hn, hm in [("high", high), ("high_online", high_on)]:
                    B = np.array([(dd[pk] * hm[pk]).sum() / max(hm[pk].sum(), 1) for pk in picks])
                    r[f"{hn}_n"], r[f"{hn}_diff"] = int(hm.sum()), (dd * hm).sum() / hm.sum()
                    r[f"{hn}_rel"] = (dd * hm).sum() / (eu * hm).sum()
                    r[f"{hn}_lo"], r[f"{hn}_hi"] = np.quantile(B, [0.025, 0.975])
                r["v4_pass"] = bool(r["high_hi"] < 0 and r["overall_rel"] <= p["v4"]["max_overall_increase"])
                out.append(r)
                print(mode, cap, lam, round(r["overall_rel"], 4), round(r["high_rel"], 4), r["v4_pass"], flush=True)
    pd.DataFrame(out).to_csv(O / "explore_v4.csv", index=False)


if __name__ == "__main__":
    main()
