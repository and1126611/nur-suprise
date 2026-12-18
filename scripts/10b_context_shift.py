"""H5 보충: 도시 간 맥락 분포·라벨 비율 차이와, 라벨 차이 중 맥락 구성으로 설명되는 몫.

  python scripts/10b_context_shift.py --run main

학습 fold(fold ≥ 0)만 사용. 정의는 nursurp/eval/shift.py. 결과: data/runs/<run>/context_shift.csv
"""
import _bootstrap  # noqa: F401

import pandas as pd

from nursurp.eval.odd import pick_cities
from nursurp.eval.shift import run_shift
from nursurp.labels.classes import CLASSES
from nursurp.utils.cache import read_table
from nursurp.utils.cli import base_parser, setup, stage_path


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--with-tod", action="store_true", help="π_A 에 시간대 수준 추가 (결과 파일 이름에 _tod)")
    a = ap.parse_args()
    if a.with_tod:
        a.set = list(a.set) + ["loco.with_tod=true"]
    cfg, keys, run_dir = setup(a)
    sfx = "_tod" if cfg["loco"].get("with_tod") else ""
    s = read_table(stage_path(cfg, "samples", keys["samples"], "samples.parquet"))
    if "fold" in s:
        s = s[s["fold"] >= 0].reset_index(drop=True)
    cities = pick_cities(s, cfg["odd"]["min_clips_per_city"])
    res = pd.concat([run_shift(s, at, cfg, cities, cfg["seed"]) for at in cfg["sampling"]["agent_types"]],
                    ignore_index=True)
    res.to_csv(run_dir / f"context_shift{sfx}.csv", index=False)
    for at, r in res.groupby("agent_type", sort=False):
        K = len(CLASSES[at])
        print(f"\n[{at}] 라벨: {CLASSES[at]}")
        cols = (["condition", "src", "dst", "js_label", "nll_label_cost", "js_x_cell", "frac_B_unseen_cell",
                 "js_label_pred", "explained"] + [c for c in r.columns if c.startswith("js_x_") and c != "js_x_cell"])
        print(r[cols].round(4).to_string(index=False))
        b = r[r.condition == "between"]
        for _, x in b.iterrows():
            print(f"  {x.src} → {x.dst}: p_B {[round(x[f'pB_{k}'], 3) for k in range(K)]}  "
                  f"p_A {[round(x[f'pA_{k}'], 3) for k in range(K)]}  p̂_B {[round(x[f'pBhat_{k}'], 3) for k in range(K)]}")
    print(f"→ {run_dir / f'context_shift{sfx}.csv'}")


if __name__ == "__main__":
    main()
