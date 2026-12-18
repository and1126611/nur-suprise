"""Surprise v2 단계 0: 미니 폐루프 개발 부분집합(1,000개)을 V0·반응형으로만 굴려 E2(플래너 사건)를 모은다.
코드는 동결된 미니 폐루프(src/nursurp/sim) 그대로. m3_events 에는 v1 표시(Surprise·무작위)의 사전 적중이 남는다.

  python scripts/31_v2_miniloop_dev.py
"""
import _bootstrap  # noqa: F401

import json
import time
import warnings
from multiprocessing import Pool

import pandas as pd

from nursurp.sim.runner import run_clip
from nursurp.utils.cfg import load_config, resolve

warnings.filterwarnings("ignore")


def work(clip_dir):
    try:
        return run_clip((clip_dir, ["V0"], ["reactive"])), None
    except Exception as e:  # noqa: BLE001
        return None, {"clip_dir": clip_dir, "error": repr(e)[:300]}


def main():
    cfg = load_config("configs/surprise_v2.yaml")
    out = resolve(cfg["v2"]["out_dir"]) / "miniloop_dev"
    out.mkdir(parents=True, exist_ok=True)
    clips = pd.read_csv(resolve(cfg["v2"]["out_dir"]) / "miniloop_clips.csv")
    rows, cols, evs, errs = [], [], [], []
    t0 = time.time()
    with Pool(6) as p:
        for i, (r, e) in enumerate(p.imap_unordered(work, clips["clip_dir"].tolist(), chunksize=2), 1):
            if e:
                errs.append(e)
            else:
                rows += r[0]; cols += r[1]; evs += r[2]
            if i % 100 == 0:
                print(f"{i}/{len(clips)}  {(time.time()-t0)/60:.1f} min  errors {len(errs)}", flush=True)
    pd.DataFrame(rows).to_parquet(out / "results.parquet")
    pd.DataFrame(cols).to_parquet(out / "collisions.parquet")
    pd.DataFrame(evs).to_parquet(out / "m3_events.parquet")
    with open(out / "errors.jsonl", "w") as f:
        for e in errs:
            f.write(json.dumps(e) + "\n")
    print(f"done {len(rows)} rows, errors {len(errs)}, {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
