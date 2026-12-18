"""Day 6: ODD 미니 실험 — 도시 A 적합 → 도시 B 적용, 양방향 (설계서 9.5, H4).

  python scripts/09_odd.py
도시가 1개뿐이면 설계서 12장 대안(시간대 → 지역 군집 → 시나리오 유형)을 --split-col 로 지정:
  python scripts/09_odd.py --split-col ctx_tod
"""
import _bootstrap  # noqa: F401

import pandas as pd

from nursurp.eval.odd import cell_shift_table, pick_cities, run_direction
from nursurp.utils.cache import read_table
from nursurp.utils.cli import base_parser, setup, stage_path


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--split-col", default="location", help="도시 대신 쓸 분할 열 (예: ctx_tod, scenario_type)")
    a = ap.parse_args()
    cfg, keys, run_dir = setup(a)
    s = read_table(stage_path(cfg, "samples", keys["samples"], "samples.parquet"))
    if "fold" in s and (s["fold"] == -1).any():   # holdout(validation)은 후속 NPS 평가용 → 도시 전이 실험에서 제외
        print(f"holdout 샘플 {(s['fold'] == -1).sum()}개 제외 (cv.holdout_split={cfg['cv'].get('holdout_split')})")
        s = s[s["fold"] >= 0].reset_index(drop=True)
    if a.split_col != "location":
        s = s.copy()
        s["location"] = s[a.split_col].astype(str)
    cities = pick_cities(s, cfg["odd"]["min_clips_per_city"])
    if len(cities) < 2:
        n = s.groupby("location")["clip_token"].nunique().to_dict()
        raise SystemExit(f"분할 그룹이 2개 미만(클립 ≥ {cfg['odd']['min_clips_per_city']}): {n} → --split-col 대안 사용")
    A, B = cities
    rows, cells = [], []
    for at in cfg["sampling"]["agent_types"]:
        for src, dst in ((A, B), (B, A)):
            r = run_direction(s, src, dst, at, cfg)
            rows.append(r)
            print(f"[{at}] {src}→{dst}: Δprior={r['d_prior']:+.4f} Δcue={r['d_cue']:+.4f} "
                  f"Δp−Δc={r['d_prior_minus_d_cue']:+.4f} CI[{r['ci_lo']:+.4f},{r['ci_hi']:+.4f}] H4={r['h4_pass']}")
        c = cell_shift_table(s, A, B, at, cfg)
        if len(c):
            c.insert(0, "agent_type", at)
            cells.append(c)
    res = pd.DataFrame(rows)
    res.to_csv(run_dir / "odd.csv", index=False)
    if cells:
        pd.concat(cells).to_csv(run_dir / "odd_cell_shift.csv", index=False)
        print("\n도시 간 행동 분포 차이가 큰 L3 셀:\n", pd.concat(cells).round(3).to_string(index=False))
    print(f"\n→ {run_dir / 'odd.csv'}")


if __name__ == "__main__":
    main()
