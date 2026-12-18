"""Surprise v2 Day 1~2: 재조합 공식(S1·S2·S3·S4·S6·S20) 조합 비교. 선택(select) 세트에서 고르고 점검(check) 세트로 확인.

  python scripts/35_v2_recombine.py [--n-boot 500]
출력: data/runs/surprise_v2/recombine_{select,check}.csv, recombine_scores.parquet
"""
import _bootstrap  # noqa: F401
import argparse, itertools, warnings
import numpy as np, pandas as pd
from nursurp.utils.cfg import load_config
from nursurp.v2.bench import OUT
from nursurp.v2 import formulas as F
from nursurp.v2.metrics import bootstrap

warnings.filterwarnings("ignore")
SIGNALS = ["js", "cue_nll", "excess", "excess_ctx"]


def name(sig, risk, rel, agg, lab, sigma=F.REL_SIGMA_M):
    return f"{sig}|{'R' if risk else '-'}|{'W' + str(int(sigma)) if rel else '-'}|{agg}|{'L' if lab else '-'}"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n-boot", type=int, default=500); a = ap.parse_args()
    v = load_config("configs/surprise_v2.yaml")["v2"]
    c = pd.read_parquet(OUT / "clip_table.parquet").set_index("clip_token")
    d = pd.read_parquet(OUT / "sample_table.parquet")
    d = F.attach_probs(d, pd.read_parquet("data/cache/prior/8ab09afbe7/prior_probs.parquet"),
                       pd.read_parquet("data/cache/cue/49464a1d72/cue_probs.parquet"))
    assert d["pc_0"].notna().all() and d["pp_0"].notna().all()
    flag = F.label_error_flags(d)
    print(f"S20 라벨 오류 의심: {flag.mean():.3%} ({flag.sum()} / {len(d)})",
          d.assign(f=flag).groupby(["agent_type", "label"]).f.mean().round(3).to_dict())
    cols = {}
    combos = [(s, r, w, g, l, F.REL_SIGMA_M) for s, r, w, g, l in
              itertools.product(SIGNALS, [0, 1], [0, 1], ["max", "sidak"], [0, 1])]
    combos += [("excess", 1, 1, g, 1, sg) for g in ["max", "sidak"] for sg in (5.0, 20.0)]
    for s, r, w, g, l, sg in combos:
        sc = F.sample_score(d, s, bool(r), bool(w), sg)
        cols[name(s, r, w, g, l, sg)] = F.clip_score(d, sc, g, keep=~flag if l else None)
    S = pd.DataFrame(cols)
    c = c.join(S)
    for k in S.columns:
        c[k] = c[k].fillna(c[k].min())
    S.to_parquet(OUT / "recombine_scores.parquet")
    keys = list(S.columns) + ["b_prox", "b_random", "b_v1_cue_nll"]
    for part in ["select", "check"]:
        x = c[c.part == part].reset_index()
        r = bootstrap(x, keys, v["top_frac"], a.n_boot, v["seed"]).drop(columns="_boot")
        r.to_csv(OUT / f"recombine_{part}.csv", index=False)
        print(f"{part} done")


if __name__ == "__main__":
    main()
