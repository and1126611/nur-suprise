"""Day 2: 맥락 사전확률 out-of-fold 적합 → prior_probs + H1a 판정 (+ 선택: drop-one ablation).

  python scripts/04_prior.py [--ablation]
"""
import _bootstrap  # noqa: F401

import json

import numpy as np
import pandas as pd

from nursurp.context.features import BACKOFF, CTX_COLS
from nursurp.crossfit import crossfit, h1_summary
from nursurp.cue.calibrate import reliability_plot
from nursurp.utils.cache import read_table, write_table
from nursurp.utils.cli import base_parser, setup, stage_path


def ablation(s: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """특징 하나씩 빼고(모든 백오프 수준에서 제거) out-of-fold NLL 변화."""
    import nursurp.crossfit as cf
    rows = []
    base_bo = {k: [list(l) for l in v] for k, v in BACKOFF.items()}
    _, _, rep0 = crossfit(s, cfg, models=("prior",), verbose=False)
    for at in rep0:
        for feat in CTX_COLS[at]:
            BACKOFF[at] = [[c for c in l if c != feat] for l in base_bo[at]]
            _, _, rep = cf.crossfit(s[s["agent_type"] == at], cfg, models=("prior",), verbose=False)
            rows.append({"agent_type": at, "dropped": feat, "nll": rep[at]["nll_prior"],
                         "delta_vs_full": rep[at]["nll_prior"] - rep0[at]["nll_prior"]})
            BACKOFF[at] = [list(l) for l in base_bo[at]]
    return pd.DataFrame(rows).sort_values(["agent_type", "delta_vs_full"], ascending=[True, False])


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--ablation", action="store_true")
    a = ap.parse_args()
    cfg, keys, run_dir = setup(a)
    s = read_table(stage_path(cfg, "samples", keys["samples"], "samples.parquet"))
    prior, _, rep = crossfit(s, cfg, models=("prior",))
    out = stage_path(cfg, "prior", keys["prior"])
    write_table(prior, out / "prior_probs.parquet")
    h1 = h1_summary(rep, "prior", n_boot=1000, seed=cfg["seed"])
    h1.to_csv(run_dir / "h1a_prior.csv", index=False)
    print(h1.to_string(index=False))
    for at, info in rep.items():
        d = prior[(prior["agent_type"] == at) & (prior["model_fold"] >= 0)]   # H1 배열(info["y"])과 같은 out-of-fold 행
        P = d.filter(regex=r"^p_\d+$").dropna(axis=1).to_numpy()
        reliability_plot(P, info["y"], run_dir / f"calib_prior_{at}.png", f"prior {at}")
        bl = prior.loc[prior["agent_type"] == at, "backoff_level"].value_counts(normalize=True).sort_index()
        print(f"[{at}] 백오프 수준 분포: {bl.round(3).to_dict()}  folds: {json.dumps(info['folds'], default=float)}")
    if a.ablation:
        ab = ablation(s, cfg)
        ab.to_csv(run_dir / "prior_ablation.csv", index=False)
        print(ab.to_string(index=False))
    ok = bool(h1["pass"].all()) if len(h1) else False
    print(f"\nH1a {'통과' if ok else '불통과 → 설계서 12장: 지도 매칭 버그 점검 → β 상향 → 특징 해상도 조정'}")
    print(f"→ {out}")


if __name__ == "__main__":
    main()
