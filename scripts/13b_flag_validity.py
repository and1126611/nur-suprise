"""상호작용 지표 검토용: 학습 fold OOF 점수로 과거(t0) Surprise 표시가 겹치지 않는 3초 뒤 구간의
Surprise 를 예측하는가. validation 은 쓰지 않는다.

  python scripts/13b_flag_validity.py
"""
import sys; sys.path[:0] = ["src"]
import numpy as np, pandas as pd
from nursurp.score.compute import compute_scores
B = "data/cache/"
smp = pd.read_parquet(B + "samples/4b6d07f307/samples.parquet")
pr = pd.read_parquet(B + "prior/8ab09afbe7/prior_probs.parquet"); cu = pd.read_parquet(B + "cue/49464a1d72/cue_probs.parquet")
pr, cu = pr[pr.model_fold >= 0], cu[cu.model_fold >= 0]
sc = compute_scores(smp, pr, cu)
sc = sc.merge(smp[["sample_id", "static_all"]], on="sample_id")
stride = sc.groupby(["clip_token", "track_id"]).frame_idx.diff().dropna().mode()[0]
print("t0 간격(프레임):", stride)
fut = sc[["clip_token", "track_id", "frame_idx", "nll_cue", "nll_prior", "js", "label"]].copy()
fut["frame_idx"] -= 30
m = sc.merge(fut, on=["clip_token", "track_id", "frame_idx"], suffixes=("", "_f"))
print("짝 (t0, t0+3s):", len(m))
rows = []
for at, g in m.groupby("agent_type"):
    q = {k: sc.loc[sc.agent_type == at, k].quantile(0.9) for k in ("nll_cue", "nll_prior", "js")}
    for tgt in ("nll_cue", "nll_prior"):
        y = (g[f"{tgt}_f"] >= q[tgt]).to_numpy()
        for f in ("nll_cue", "nll_prior", "js"):
            x = (g[f] >= q[f]).to_numpy()
            p1, p0 = y[x].mean(), y[~x].mean()
            rows.append({"agent_type": at, "future_target": f"{tgt}≥q90", "flag": f"{f}≥q90", "flag_rate": x.mean(),
                         "base_rate": y.mean(), "P(target|flag)": p1, "P(target|no flag)": p0, "lift": p1 / y.mean(),
                         "recall": x[y].mean()})
pd.set_option("display.width", 200)
print(pd.DataFrame(rows).round(3).to_string(index=False))
