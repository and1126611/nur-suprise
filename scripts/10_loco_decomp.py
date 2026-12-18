"""후속 연구 3단계: Surprise 분해(도시 사전확률 항 + 동작 단서 항)와 도시 단위 LOCO 검정 (H5).

  python scripts/10_loco_decomp.py --run main

- 학습 fold(fold ≥ 0, 공식 train)만 쓴다. holdout(validation, fold = -1)은 NPS 평가용으로 남긴다.
- 도시 간 두 방향(A→B, B→A) + 도시마다 차량 절반 대조 두 방향. 정의와 판정은 nursurp/eval/loco.py.
- 결과: data/runs/<run>/loco_decomp.csv (방향별), loco_h5.csv (유형별 판정)
"""
import _bootstrap  # noqa: F401

import time

import pandas as pd

from nursurp.eval.loco import h5_summary, run_loco
from nursurp.eval.odd import pick_cities
from nursurp.utils.cache import read_table
from nursurp.utils.cli import base_parser, setup, stage_path

SHOW = ["agent_type", "condition", "src", "dst", "n_test", "nll_own", "S_prior_own", "S_prior_src",
        "G_prior", "G_prior_lo", "G_prior_hi", "G_cue", "G_cue_lo", "G_cue_hi", "slope_cue", "slope_cue_own"]


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--agent-types", nargs="*", default=None)
    ap.add_argument("--with-tod", action="store_true", help="도시별 사전확률에 시간대 수준 추가 (결과 파일 이름에 _tod)")
    a = ap.parse_args()
    if a.with_tod:
        a.set = list(a.set) + ["loco.with_tod=true"]
    cfg, keys, run_dir = setup(a)
    sfx = "_tod" if cfg["loco"].get("with_tod") else ""
    s = read_table(stage_path(cfg, "samples", keys["samples"], "samples.parquet"))
    if "fold" in s and (s["fold"] == -1).any():
        print(f"holdout 샘플 {(s['fold'] == -1).sum()}개 제외 (NPS 평가용)")
        s = s[s["fold"] >= 0].reset_index(drop=True)
    cities = pick_cities(s, cfg["odd"]["min_clips_per_city"])
    if len(cities) < 2:
        raise SystemExit(f"도시가 2개 미만: {s.groupby('location')['clip_token'].nunique().to_dict()}")
    print(f"도시: {cities}  클립 {s.groupby('location')['clip_token'].nunique().to_dict()}")
    rows, boots = [], {}
    for at in a.agent_types or cfg["sampling"]["agent_types"]:
        t0 = time.time()
        r, b = run_loco(s, at, cfg, cities, cfg["seed"])
        rows.append(r)
        boots.update(b)
        print(f"[{at}] {time.time() - t0:.0f}s")
        print(r[SHOW].round(4).to_string(index=False), flush=True)
    res = pd.concat(rows, ignore_index=True)
    res.to_csv(run_dir / f"loco_decomp{sfx}.csv", index=False)
    h5 = h5_summary(res, boots, cfg)
    h5.to_csv(run_dir / f"loco_h5{sfx}.csv", index=False)
    print("\nH5 (도시 간 사전확률 항만 흔들리고 단서 항은 유지):")
    print(h5.round(4).to_string(index=False))
    print(f"→ {run_dir / f'loco_decomp{sfx}.csv'}, {run_dir / f'loco_h5{sfx}.csv'}")


if __name__ == "__main__":
    main()
