"""H5 견고성: seed 를 바꿔 10_loco_decomp 를 반복 (차량 절반·fit/test 분할·내부 fold·보정 분할이 모두 바뀜).

  python scripts/10c_loco_seeds.py --run main --n-seeds 20 [--with-tod]

한 번의 실행 CI 는 test 로그만 재표본해서 '분할·적합 변동'이 빠져 있다. 여기서는 seed 마다 전체를 다시
적합해 그 변동을 본다. 결과: data/runs/<run>/loco_seeds{_tod}.csv (seed × 유형), 요약 출력.
"""
import _bootstrap  # noqa: F401

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from nursurp.eval.loco import h5_summary, run_loco
from nursurp.eval.odd import pick_cities
from nursurp.utils.cache import read_table
from nursurp.utils.cli import base_parser, setup, stage_path

_S = None


def _init(path):
    global _S
    s = read_table(path)
    _S = s[s["fold"] >= 0].reset_index(drop=True) if "fold" in s else s


def _one(args):
    seed, cfg, cities = args
    rows, boots = [], {}
    for at in cfg["sampling"]["agent_types"]:
        r, b = run_loco(_S, at, cfg, cities, seed, verbose=False)
        rows.append(r)
        boots.update(b)
    res = pd.concat(rows, ignore_index=True)
    h5 = h5_summary(res, boots, cfg)
    btw = res[res.condition == "between"].pivot_table(index="agent_type", columns="dst",
                                                      values=["G_prior", "G_cue", "slope_cue"])
    btw.columns = [f"{v}_to_{'LV' if 'vegas' in d else 'PIT'}" for v, d in btw.columns]
    return h5.merge(btw, left_on="agent_type", right_index=True).assign(seed=seed)


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--n-seeds", type=int, default=20)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--with-tod", action="store_true")
    ap.add_argument("--reattr", action="store_true", help="λ 의 상수 몫을 사전확률 항으로 옮긴 정의 (결과 파일에 _reattr)")
    ap.add_argument("--decomp", choices=["raw", "recal"], default=None, help="분해 정의 (결과 파일에 _recal)")
    a = ap.parse_args()
    if a.with_tod:
        a.set = list(a.set) + ["loco.with_tod=true"]
    if a.reattr:
        a.set = list(a.set) + ["loco.reattribute_const=true"]
    if a.decomp:
        a.set = list(a.set) + [f"loco.decomp={a.decomp}"]
    cfg, keys, run_dir = setup(a)
    sfx = (("_tod" if cfg["loco"].get("with_tod") else "") + ("_reattr" if cfg["loco"].get("reattribute_const") else "")
           + ("_recal" if cfg["loco"].get("decomp", "raw") == "recal" else ""))
    path = stage_path(cfg, "samples", keys["samples"], "samples.parquet")
    _init(path)
    cities = pick_cities(_S, cfg["odd"]["min_clips_per_city"])
    seeds = [cfg["seed"] + 1000 * i for i in range(a.n_seeds)]   # i=0 이 기본 실행과 같은 seed
    jobs = [(s, cfg, cities) for s in seeds]
    out = []
    if a.workers <= 1:
        it = map(_one, jobs)
    else:   # 워커마다 BLAS 스레드 1개 (안 그러면 워커끼리 코어를 빼앗아 직렬보다 훨씬 느려짐)
        for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            os.environ[v] = "1"
        ex = ProcessPoolExecutor(a.workers, initializer=_init, initargs=(path,))
        it = ex.map(_one, jobs)
    for i, r in enumerate(it):
        out.append(r)
        print(f"seed {i + 1}/{len(seeds)} done", flush=True)
    res = pd.concat(out, ignore_index=True)
    res.to_csv(run_dir / f"loco_seeds{sfx}.csv", index=False)
    q = lambda x: f"{x.mean():+.4f} [{np.quantile(x, .025):+.4f}, {np.quantile(x, .975):+.4f}]"  # noqa: E731
    print(f"\nseed {len(seeds)}회 (설정 {sfx or '기본'}): 평균 [seed 2.5%, 97.5%]")
    for at, r in res.groupby("agent_type"):
        print(f"\n[{at}]")
        for c in ["G_prior_between", "G_prior_within", "G_prior_excess", "G_cue_between", "G_cue_within",
                  "G_cue_excess", "G_prior_to_PIT", "G_prior_to_LV", "G_cue_to_PIT", "G_cue_to_LV",
                  "slope_cue_to_PIT", "slope_cue_to_LV"]:
            print(f"  {c:18s} {q(r[c])}")
        print(f"  excess_prior CI 하한>0 비율 {r['excess_prior_pos'].mean():.2f} · "
              f"두 방향 G_prior>0 비율 {r['dir_prior_pos'].mean():.2f} · "
              f"G_cue 조건 비율 {(r['dir_cue_small'] & r['excess_cue_null']).mean():.2f} · "
              f"H5 통과 비율 {r['h5_pass'].mean():.2f}")
    print(f"→ {run_dir / f'loco_seeds{sfx}.csv'}")


if __name__ == "__main__":
    main()
