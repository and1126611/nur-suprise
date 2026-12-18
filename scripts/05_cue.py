"""Day 3: 동작 단서 모델 out-of-fold 적합(+온도 보정) → cue_probs + H1b 판정 (ECE ≤ 0.05 포함).

  python scripts/05_cue.py
"""
import _bootstrap  # noqa: F401

import json

from nursurp.crossfit import crossfit, h1_summary
from nursurp.cue.calibrate import reliability_plot
from nursurp.utils.cache import read_table, write_table
from nursurp.utils.cli import base_parser, setup, stage_path


def main():
    a = base_parser(__doc__).parse_args()
    cfg, keys, run_dir = setup(a)
    s = read_table(stage_path(cfg, "samples", keys["samples"], "samples.parquet"))
    _, cue, rep = crossfit(s, cfg, models=("cue",))
    out = stage_path(cfg, "cue", keys["cue"])
    write_table(cue, out / "cue_probs.parquet")
    h1 = h1_summary(rep, "cue", n_boot=1000, seed=cfg["seed"])
    h1["ece_pass"] = h1["ece"] <= 0.05
    h1.to_csv(run_dir / "h1b_cue.csv", index=False)
    print(h1.to_string(index=False))
    for at, info in rep.items():
        d = cue[(cue["agent_type"] == at) & (cue["model_fold"] >= 0)]   # H1 배열(info["y"])과 같은 out-of-fold 행
        P = d.filter(regex=r"^p_\d+$").dropna(axis=1).to_numpy()
        reliability_plot(P, info["y"], run_dir / f"calib_cue_{at}.png", f"cue {at}")
        print(f"[{at}] folds: {json.dumps(info['folds'], default=float)}")
    ok = bool((h1["pass"] & h1["ece_pass"]).all()) if len(h1) else False
    print(f"\nH1b {'통과' if ok else '불통과 → 설계서 1장: 특징·클래스 1회 재정의(0.5일), Day 6 ODD 포기'}")
    print(f"→ {out}")


if __name__ == "__main__":
    main()
