"""판단 관련성 잣대 B·C·E (기준: decisions.csv 2026-12-16 '판단 관련성 잣대 사전 고정').

  python scripts/55_decision_rel_eval.py [--n-boot 200]

B  핵심 시점 K 의 crit_K 를 K−Δ (Δ=0,1,2,3 s; 10 프레임 = 1 s) 시점 같은 트랙의 실시간 점수로 예측.
   주 지표 = 프레임 내 AUC (양성·음성 모두 있는 (클립, K, 유형) 묶음 평균), 점검 부분, 로그 부트스트랩.
C  2×2 (Surprise 높음 = 실시간 단서 H ≥ 선택 부분 유형별 0.9 분위, 위험 높음 = 지금 주의) at K−3 s.
E  같은 예산(상위 1·5·10%) crit 정밀도·재현율 (점검 부분, 유형별 풀링).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

OUT = Path("data/runs/surprise_v2")
D = OUT / "decision_rel"
TERMS = ["on_ctx_raw", "on_cue_raw", "on_joint_raw"]
SCORES = ["risk", "on_ctx_raw", "on_cue_raw", "on_joint_raw", "combo"]
DELTAS = [0, 1, 2, 3]


def load():
    L = pd.read_parquet(D / "labels.parquet")
    S = pd.read_parquet(OUT / "longtail/samples.parquet",
                        columns=["sample_id", "clip_token", "log_name", "agent_type", "track_id", "frame_idx", "part", "city"] + TERMS)
    R = pd.read_parquet(OUT / "risk/risk_feats.parquet", columns=["sample_id", "rel_w2", "caution_now"])
    S = S.merge(R, on="sample_id", how="left")
    S["risk"] = np.log1p(S.rel_w2.astype(float))
    K = L.merge(S[["sample_id", "track_id", "agent_type", "log_name", "part", "city"]], on="sample_id")
    K = K.rename(columns={"key_frame": "K"})
    return K, S


def at_delta(K, S, d):
    """K 라벨 각 행에 같은 트랙의 K−d s 시점 점수를 붙인다 (없으면 제외)."""
    q = K[["clip_token", "track_id", "K", "crit", "agent_type", "log_name", "part", "city"]].copy()
    q["frame_idx"] = q.K - 10 * d
    cols = ["clip_token", "track_id", "frame_idx", "risk", "caution_now"] + TERMS
    return q.merge(S[cols], on=["clip_token", "track_id", "frame_idx"], how="inner").dropna(subset=["risk"] + TERMS)


def frame_auc(g, col):
    out = []
    for _, h in g.groupby(["clip_token", "K", "agent_type"], sort=False):
        y = h.crit.to_numpy()
        if 0 < y.sum() < len(y):
            out.append((h.log_name.iat[0], roc_auc_score(y, h[col].to_numpy())))
    return pd.DataFrame(out, columns=["log", "auc"])


def boot_mean(per, n_boot, rng, logs=None):
    """per: DataFrame(log, value...) — 로그 단위 재표집 평균."""
    logs = per.log.unique() if logs is None else logs
    grp = {l: i for i, l in enumerate(logs)}
    idx = per.log.map(grp).to_numpy()
    vals = per.drop(columns="log").to_numpy()
    res = []
    for _ in range(n_boot):
        w = np.bincount(rng.choice(len(logs), len(logs)), minlength=len(logs))[idx].astype(float)
        res.append((vals * w[:, None]).sum(0) / max(w.sum(), 1))
    return np.array(res)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n-boot", type=int, default=200); a = ap.parse_args()
    rng = np.random.default_rng(0)
    K, S = load()
    print(f"라벨 {len(K)} 샘플 · crit {int(K.crit.sum())} · 프레임 {K.groupby(['clip_token','K','agent_type']).ngroups}")

    rowsB, rowsE, keep = [], [], {}
    for d in DELTAS:
        X = at_delta(K, S, d)
        for ty, g in X.groupby("agent_type"):
            sel, chk = g[g.part == "select"].copy(), g[g.part == "check"].copy()
            m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
            m.fit(sel[["risk"] + TERMS], sel.crit)
            chk["combo"] = m.decision_function(chk[["risk"] + TERMS])
            keep[(d, ty)] = chk
            per = None
            for sc in SCORES:
                fa = frame_auc(chk, sc).rename(columns={"auc": sc})
                per = fa if per is None else per.assign(**{sc: fa[sc].to_numpy()})
            per["diff"] = per.combo - per.risk
            B = boot_mean(per, a.n_boot, rng)
            cols = list(per.columns.drop("log"))
            for j, sc in enumerate(cols):
                rowsB.append(dict(delta=d, type=ty, score=sc, n_frames=len(per), n_pos=int(chk.crit.sum()), n=len(chk),
                                  auc=per[sc].mean(), lo=np.quantile(B[:, j], .025), hi=np.quantile(B[:, j], .975)))
            # E: 예산
            base = chk.crit.mean()
            for sc in ["risk", "on_cue_raw", "on_joint_raw", "combo"]:
                order = chk[sc].rank(ascending=False, method="first")
                for b in [0.01, 0.05, 0.10]:
                    top = order <= max(1, int(round(b * len(chk))))
                    tp = chk.crit[top].sum()
                    rowsE.append(dict(delta=d, type=ty, score=sc, budget=b, precision=tp / top.sum(), recall=tp / chk.crit.sum(), base=base))
    Bdf, Edf = pd.DataFrame(rowsB), pd.DataFrame(rowsE)

    # C: K−3 s 에서 2×2, 점검 부분 (기준 분위는 선택 부분)
    X3 = at_delta(K, S, 3)
    prevK = K[["clip_token", "track_id", "agent_type", "K", "crit"]].rename(columns={"K": "Kp", "crit": "crit_p"})
    rowsC = []
    for ty, g in X3.groupby("agent_type"):
        thr = g[g.part == "select"].on_cue_raw.quantile(0.9)
        chk = g[g.part == "check"].copy()
        chk["sur_hi"], chk["risk_hi"] = chk.on_cue_raw >= thr, chk.caution_now.astype(bool)
        pp = chk.merge(prevK, on=["clip_token", "track_id", "agent_type"])
        pp = pp[pp.Kp <= pp.K - 50].sort_values("Kp").groupby(["clip_token", "track_id", "K"]).tail(1)
        chk = chk.merge(pp[["clip_token", "track_id", "K", "crit_p"]], on=["clip_token", "track_id", "K"], how="left")
        chk["dormant"] = (chk.crit == 1) & (chk.crit_p == 0)
        chk["has_prev"] = chk.crit_p.notna()
        for (s, r), h in chk.groupby(["sur_hi", "risk_hi"]):
            per = h.groupby("log_name").agg(crit=("crit", "sum"), dorm=("dormant", "sum"), n=("crit", "size"), np_=("has_prev", "sum")).reset_index().rename(columns={"log_name": "log"})
            Bc = boot_mean(per[["log", "crit", "dorm", "n", "np_"]], a.n_boot, rng)
            cr, dr = Bc[:, 0] / Bc[:, 2], Bc[:, 1] / np.maximum(Bc[:, 3], 1e-9)
            rowsC.append(dict(type=ty, cell=f"S{'높음' if s else '낮음'}·R{'높음' if r else '낮음'}", n=len(h), share=len(h) / len(chk),
                              crit_rate=h.crit.mean(), crit_lo=np.quantile(cr, .025), crit_hi=np.quantile(cr, .975),
                              n_prev=int(h.has_prev.sum()), dormant=int(h.dormant.sum()),
                              dormant_rate=h.dormant.sum() / max(h.has_prev.sum(), 1), dorm_lo=np.quantile(dr, .025), dorm_hi=np.quantile(dr, .975)))
    Cdf = pd.DataFrame(rowsC)
    for n, df in [("eval_B", Bdf), ("eval_C", Cdf), ("eval_E", Edf)]:
        df.to_csv(D / f"{n}.csv", index=False)

    pd.set_option("display.width", 250)
    print("\n== B 프레임 내 AUC (점검) ==")
    print(Bdf.assign(v=lambda x: x.auc.round(3).astype(str) + " [" + x.lo.round(3).astype(str) + "," + x.hi.round(3).astype(str) + "]")
          .pivot_table(index=["type", "delta"], columns="score", values="v", aggfunc="first").to_string())
    print(Bdf.groupby(["type", "delta"])[["n", "n_pos", "n_frames"]].first().to_string())
    print("\n== C (K−3 s 칸, 점검) ==\n" + Cdf.round(3).to_string(index=False))
    print("\n== E 예산 (Δ=0, 3) ==")
    print(Edf[Edf.delta.isin([0, 3])].round(3).pivot_table(index=["type", "delta", "budget"], columns="score", values=["precision", "recall"]).round(3).to_string())


if __name__ == "__main__":
    main()
