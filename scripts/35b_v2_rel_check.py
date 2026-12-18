"""S2 점검: (1) 관련성 가중만으로 D3 가 생기는지 — 무작위 신호 × 가중 대조군, (2) 선택 세트에서 σ 후보 {5, 10, 20}.

  python scripts/35b_v2_rel_check.py
"""
import _bootstrap  # noqa: F401
import warnings
import numpy as np, pandas as pd
from nursurp.utils.cfg import load_config
from nursurp.v2.bench import OUT
from nursurp.v2 import formulas as F
from nursurp.v2.metrics import bootstrap

warnings.filterwarnings("ignore")


def main():
    v = load_config("configs/surprise_v2.yaml")["v2"]
    c = pd.read_parquet(OUT / "clip_table.parquet").set_index("clip_token")
    d = pd.read_parquet(OUT / "sample_table.parquet")
    d = F.attach_probs(d, pd.read_parquet("data/cache/prior/8ab09afbe7/prior_probs.parquet"),
                       pd.read_parquet("data/cache/cue/49464a1d72/cue_probs.parquet"))
    rng = np.random.default_rng(v["seed"])
    cols = {}
    for sg in (5.0, 10.0, 20.0):
        w = F.rel_weight(d, sg)
        cols[f"cue_nll|W{int(sg)}"] = F.clip_score(d, F.type_pct(d, F.sample_signal(d, "cue_nll")) * w, "max")
        for i in range(5):
            cols[f"random{i}|W{int(sg)}"] = F.clip_score(d, rng.random(len(d)) * w, "max")
        cols[f"one|W{int(sg)}"] = F.clip_score(d, w, "max")
    S = pd.DataFrame(cols); c = c.join(S)
    for k in S.columns:
        c[k] = c[k].fillna(c[k].min())
    rows = []
    for part in ["select", "check"]:
        x = c[c.part == part].reset_index()
        r = bootstrap(x, list(S.columns), v["top_frac"], 500, v["seed"]).drop(columns="_boot"); r["part"] = part; rows.append(r)
    r = pd.concat(rows); r.to_csv(OUT / "rel_check.csv", index=False)
    r = r[r.metric.isin(["D1_lift", "D3_pcorr_prox"])]
    r["v"] = r.apply(lambda q: f"{q.est:.3f} [{q.lo:.2f},{q.hi:.2f}]", axis=1)
    print(r.pivot_table(index="score", columns=["part", "metric"], values="v", aggfunc="first").to_string())


if __name__ == "__main__":
    main()
