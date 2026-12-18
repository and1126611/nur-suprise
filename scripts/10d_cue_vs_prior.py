"""탐색: 도시를 바꿀 때 단서 항 이동이 사전확률 항 이동보다 얼마나 큰가 (D = G_cue − G_prior).

  python scripts/10d_cue_vs_prior.py --run main --n-seeds 20 --workers 6

3단계 결과를 본 뒤 세운 가설이므로 같은 train 데이터로는 '탐색'(크기 추정)만 한다. holdout(validation)은 쓰지 않는다.
seed 마다 run_loco 를 다시 적합하고, 방향마다
  D        = G_cue − G_prior                      (같은 test 로그 재표본으로 짝지은 CI)
  D_excess = (G_cue − G_prior)_도시간 − (G_cue − G_prior)_도시안   (도시 안 차량 절반 대조를 뺀 값)
  라벨별 기여 G_*_y{k} (합 = G)
결과: data/runs/<run>/cue_vs_prior_seeds.csv (seed × 유형 × 방향), 요약 출력.
"""
import _bootstrap  # noqa: F401

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from nursurp.eval.loco import _ci, run_loco
from nursurp.eval.odd import pick_cities
from nursurp.labels.classes import CLASSES
from nursurp.utils.cache import read_table
from nursurp.utils.cli import base_parser, setup, stage_path

_S = None


def _init(path):
    global _S
    s = read_table(path)
    _S = s[s["fold"] >= 0].reset_index(drop=True) if "fold" in s else s


def _short(c: str) -> str:
    return "LV" if "vegas" in c else "PIT"


def _one(args):
    seed, cfg, cities, ats = args
    rows = []
    for at in ats:
        r, boots = run_loco(_S, at, cfg, cities, seed, verbose=False)
        bt = {k[1:]: v for k, v in boots.items()}
        within = {}   # 도착 도시별 도시 안 D 부트스트랩 (그 도시의 두 절반 방향 평균)
        for c in cities:
            ws = [-(v["G_prior_minus_G_cue"]) for (cond, a, b), v in bt.items() if cond == "within" and b.startswith(c)]
            within[c] = np.mean(ws, axis=0)
        for _, x in r[r.condition == "between"].iterrows():
            bD = -bt[("between", x.src, x.dst)]["G_prior_minus_G_cue"]
            row = {"seed": seed, "agent_type": at, "dir": f"{_short(x.src)}->{_short(x.dst)}",
                   "G_cue": x.G_cue, "G_prior": x.G_prior, "D": x.G_cue - x.G_prior,
                   "D_within": float(within[x.dst].mean()), "slope_cue": x.slope_cue}
            row["D_lo"], row["D_hi"] = _ci(bD)
            b = bt[("between", x.src, x.dst)]
            row["G_cue_const"], row["G_cue_vary"], row["lam_const_diff"] = x.G_cue_const, x.G_cue_vary, x.lam_const_diff
            row["G_cue_const_lo"], row["G_cue_const_hi"] = _ci(b["G_cue_const"])
            row["G_cue_vary_lo"], row["G_cue_vary_hi"] = _ci(b["G_cue_vary"])
            row["Dv"] = x.G_cue_vary - x.G_prior                     # 단서 '의미' 몫만 비교
            row["Dv_lo"], row["Dv_hi"] = _ci(-b["G_prior_minus_G_cue_vary"])
            wv = [v["G_cue_vary"] for (cond, a_, b_), v in bt.items() if cond == "within" and b_.startswith(x.dst)]
            row["G_cue_vary_within"] = float(np.mean(wv, axis=0).mean())
            row["D_excess"] = row["D"] - row["D_within"]
            row["D_excess_lo"], row["D_excess_hi"] = _ci(bD - within[x.dst])
            row.update({k: x[k] for k in x.index if k.startswith(("G_cue_y", "G_prior_y", "frac_y", "G_cue_const_y", "G_cue_vary_y"))})
            rows.append(row)
        # 두 방향 평균
        bD2 = np.mean([-bt[("between", a, b)]["G_prior_minus_G_cue"]
                       for (cond, a, b) in bt if cond == "between"], axis=0)
        bW2 = np.mean([within[c] for c in cities], axis=0)
        avg = {"seed": seed, "agent_type": at, "dir": "both",
               "D": float(np.mean([q["D"] for q in rows if q["agent_type"] == at and q["seed"] == seed])),
               "D_within": float(bW2.mean())}
        avg["D_lo"], avg["D_hi"] = _ci(bD2)
        avg["D_excess"] = avg["D"] - avg["D_within"]
        avg["D_excess_lo"], avg["D_excess_hi"] = _ci(bD2 - bW2)
        rows.append(avg)
    return pd.DataFrame(rows)


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--n-seeds", type=int, default=20)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--agent-types", nargs="*", default=["pedestrian", "vehicle"])
    a = ap.parse_args()
    cfg, keys, run_dir = setup(a)
    path = stage_path(cfg, "samples", keys["samples"], "samples.parquet")
    _init(path)
    cities = pick_cities(_S, cfg["odd"]["min_clips_per_city"])
    seeds = [cfg["seed"] + 1000 * i for i in range(a.n_seeds)]   # 10c_loco_seeds 와 같은 seed
    jobs = [(s, cfg, cities, a.agent_types) for s in seeds]
    if a.workers <= 1:
        it = map(_one, jobs)
    else:
        for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            os.environ[v] = "1"
        it = ProcessPoolExecutor(a.workers, initializer=_init, initargs=(path,)).map(_one, jobs)
    out = []
    for i, r in enumerate(it):
        out.append(r)
        print(f"seed {i + 1}/{len(seeds)} done", flush=True)
    res = pd.concat(out, ignore_index=True)
    res.to_csv(run_dir / "cue_vs_prior_seeds.csv", index=False)
    q = lambda x: f"{x.mean():+.4f} [{np.quantile(x, .025):+.4f}, {np.quantile(x, .975):+.4f}]"  # noqa: E731
    print(f"\nseed {len(seeds)}회: 평균 [seed 2.5%, 97.5%]  (D = G_cue − G_prior, nats/샘플)")
    for at in a.agent_types:
        print(f"\n[{at}] 라벨: {CLASSES[at]}")
        for d, r in res[res.agent_type == at].groupby("dir", sort=False):
            print(f"  {d:8s} D {q(r.D)}  D_excess {q(r.D_excess)}  "
                  f"CI하한>0: D {(r.D_lo > 0).mean():.2f} · D_excess {(r.D_excess_lo > 0).mean():.2f}")
            if d != "both":
                print(f"           G_cue {q(r.G_cue)}  G_prior {q(r.G_prior)}  "
                      f"G_cue/G_prior(평균비) {r.G_cue.mean() / r.G_prior.mean():.2f}  slope {q(r.slope_cue)}")
                print(f"           G_cue 분해: 상수(절편) {q(r.G_cue_const)}  단서 의존 {q(r.G_cue_vary)}  "
                      f"(도시 안 단서 의존 {q(r.G_cue_vary_within)})  상수 차이 최대 {r.lam_const_diff.mean():.3f}")
                print(f"           Dv = G_cue_vary − G_prior {q(r.Dv)}  CI하한>0 {(r.Dv_lo > 0).mean():.2f} · "
                      f"CI상한<0 {(r.Dv_hi < 0).mean():.2f} · G_cue_vary CI하한>0 {(r.G_cue_vary_lo > 0).mean():.2f}")
                K = len(CLASSES[at])
                print("           기여 G_cue 상수  " + "  ".join(
                    f"{CLASSES[at][k]} {r[f'G_cue_const_y{k}'].mean():+.4f}" for k in range(K)))
                print("           기여 G_cue 단서  " + "  ".join(
                    f"{CLASSES[at][k]} {r[f'G_cue_vary_y{k}'].mean():+.4f}" for k in range(K)))
                print("           라벨별 기여 G_cue  " + "  ".join(
                    f"{CLASSES[at][k]} {r[f'G_cue_y{k}'].mean():+.4f}" for k in range(K)))
                print("           라벨별 기여 G_prior " + "  ".join(
                    f"{CLASSES[at][k]} {r[f'G_prior_y{k}'].mean():+.4f}" for k in range(K)))
                print("           라벨 비율       " + "  ".join(
                    f"{CLASSES[at][k]} {r[f'frac_y{k}'].mean():.3f}" for k in range(K)))
    print(f"→ {run_dir / 'cue_vs_prior_seeds.csv'}")


if __name__ == "__main__":
    main()
