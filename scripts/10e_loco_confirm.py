"""H5 확인 실험 (경로 A, 사전 등록: reports/prereg_h5.md).

  python scripts/10e_loco_confirm.py --run confirm_h5             # 본 실행: 한 번만 (잠금 파일)
  python scripts/10e_loco_confirm.py --run confirm_h5_smoke --smoke   # 점검: 학습 fold 0 을 평가 데이터 대신 사용

모델은 기존 학습 fold(공식 train, holdout 제외)로만 적합하고, eval2 샘플은 평가에만 쓴다.
seed 20회 (seed + 1000·i): 차량 절반·내부 fold·보정 분할이 바뀐다. 평가 데이터는 고정.
판정: 유형마다 seed 20회 중 주 기준(a,b,c)을 모두 만족한 비율 ≥ 0.8 이면 H5 확인.
      보행자 비대칭: 단측 기준을 만족한 비율 ≥ 0.8 이면 확인.
결과: data/runs/<run>/h5_confirm_seeds.csv, h5_confirm_verdict.json, (본 실행) h5_confirm.done
"""
import _bootstrap  # noqa: F401

import json
import os
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

import numpy as np
import pandas as pd

from nursurp.eval.loco import confirm_summary, run_loco_confirm
from nursurp.utils.cache import read_table
from nursurp.utils.cfg import load_config, resolve
from nursurp.utils.cli import base_parser, setup, stage_keys, stage_path

FIXED = ["loco.decomp=recal", "loco.with_tod=false", "loco.reattribute_const=false", "loco.cue_tol=0.02",
         "loco.n_boot=1000"]
CITIES = ["las vegas", "us pa pittsburgh hazelwood"]
EVAL_ROOT = "data/raw/eval2"
PASS_RATE = 0.8
_TR = _TE = None


def _paths(cfg):
    base = load_config(resolve("configs/default.yaml"))
    tr_key = stage_keys({**cfg, "paths": {**cfg["paths"], "raw_root": base["paths"]["raw_root"]},
                         "cv": {**cfg["cv"], "holdout_split": base["cv"]["holdout_split"]}})["samples"]
    te_key = stage_keys({**cfg, "paths": {**cfg["paths"], "raw_root": EVAL_ROOT},
                         "cv": {**cfg["cv"], "holdout_split": None}})["samples"]
    return (stage_path(cfg, "samples", tr_key, "samples.parquet"),
            stage_path(cfg, "samples", te_key, "samples.parquet"))


def _init(tr_path, te_path, smoke):
    global _TR, _TE
    tr = read_table(tr_path)
    tr = tr[tr["fold"] >= 0].reset_index(drop=True)          # 학습 fold 만 (validation holdout 제외)
    if smoke:
        _TR, _TE = tr[tr["fold"] != 0].reset_index(drop=True), tr[tr["fold"] == 0].reset_index(drop=True)
    else:
        _TR, _TE = tr, read_table(te_path)


def _one(args):
    seed, cfg = args
    rows, boots = [], {}
    for at in cfg["sampling"]["agent_types"]:
        r, b = run_loco_confirm(_TR, _TE, at, cfg, CITIES, seed)
        rows.append(r)
        boots.update(b)
    res = pd.concat(rows, ignore_index=True)
    return confirm_summary(res, boots, cfg, CITIES).assign(seed=seed), res.assign(seed=seed)


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--n-seeds", type=int, default=20)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    a.set = list(a.set) + FIXED
    cfg, keys, run_dir = setup(a)
    lock = run_dir / "h5_confirm.done"
    if not a.smoke and lock.exists():
        raise SystemExit(f"이미 실행됨 ({lock.read_text().strip()}). 사전 등록상 다시 실행하지 않는다.")
    if not a.smoke and "smoke" in run_dir.name:
        raise SystemExit("본 실행은 smoke 가 아닌 run 이름으로")
    tr_path, te_path = _paths(cfg)
    print(f"학습 샘플: {tr_path}\n평가 샘플: {'(smoke: 학습 fold 0)' if a.smoke else te_path}")
    _init(tr_path, te_path, a.smoke)
    for c in CITIES:
        for nm, d in (("학습", _TR), ("평가", _TE)):
            x = d[d["location"] == c]
            print(f"  {nm} {c}: 샘플 {len(x)} · 로그 {x['log_name'].nunique()}")
    if not a.smoke:   # 평가 로그가 학습 로그와 겹치지 않는지 (사전 등록 2절)
        ov = set(_TR["log_name"]) & set(_TE["log_name"])
        if ov:
            raise SystemExit(f"평가 로그 {len(ov)}개가 학습과 겹침 → 중단")
        lock.write_text(f"started {datetime.now().isoformat(timespec='seconds')}\n")
    seeds = [cfg["seed"] + 1000 * i for i in range(a.n_seeds)]
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[v] = "1"
    ex = ProcessPoolExecutor(a.workers, initializer=_init, initargs=(tr_path, te_path, a.smoke))
    summ, raw = [], []
    for i, (s, r) in enumerate(ex.map(_one, [(s, cfg) for s in seeds])):
        summ.append(s)
        raw.append(r)
        print(f"seed {i + 1}/{len(seeds)} done", flush=True)
    ex.shutdown()
    S, R = pd.concat(summ, ignore_index=True), pd.concat(raw, ignore_index=True)
    S.to_csv(run_dir / "h5_confirm_seeds.csv", index=False)
    R.to_csv(run_dir / "h5_confirm_pairs.csv", index=False)
    q = lambda x: f"{x.mean():+.4f} [{np.quantile(x, .025):+.4f}, {np.quantile(x, .975):+.4f}]"  # noqa: E731
    verdict = {"smoke": a.smoke, "n_seeds": len(seeds), "pass_rate_threshold": PASS_RATE, "types": {}}
    print(f"\nseed {len(seeds)}회: 평균 [seed 2.5%, 97.5%]")
    for at, g in S.groupby("agent_type"):
        print(f"\n[{at}]")
        for k in ("G_prior_between", "G_prior_within", "G_prior_excess", "G_prior_excess_lo",
                  "G_cue_between", "G_cue_within", "G_cue_excess", "G_cue_excess_lo", "G_cue_excess_hi",
                  "D_between", "D_between_hi95_1s", "slope_cue_between") + tuple(
                      f"{v}_to_{c}" for v in ("G_prior", "G_cue") for c in CITIES):
            print(f"  {k:28s} {q(g[k])}")
        rates = {k: float(g[k].mean()) for k in ("a_prior_excess_pos", "b_cue_excess_null", "c_cue_small",
                                                  "h5_pass", "asym_pass")}
        print("  통과 비율: " + " · ".join(f"{k} {v:.2f}" for k, v in rates.items()))
        verdict["types"][at] = {"rates": rates, "h5_confirmed": rates["h5_pass"] >= PASS_RATE,
                                "asym_confirmed": rates["asym_pass"] >= PASS_RATE,
                                "means": {k: float(g[k].mean()) for k in g.columns
                                          if k not in ("agent_type", "seed") and g[k].dtype != bool}}
    (run_dir / "h5_confirm_verdict.json").write_text(json.dumps(verdict, ensure_ascii=False, indent=1))
    if not a.smoke:
        lock.write_text(lock.read_text() + f"finished {datetime.now().isoformat(timespec='seconds')}\n")
    print(f"\n→ {run_dir}")


if __name__ == "__main__":
    main()
