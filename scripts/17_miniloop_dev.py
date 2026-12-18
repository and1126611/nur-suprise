"""미니 폐루프 개발 실행 (reports/miniloop_plan.md). 학습 fold 개발 클립에서 변형을 굴리고 지표를 모은다.

  python scripts/17_miniloop_dev.py --n 20 --variants V0   # Day 1 게이트
  python scripts/17_miniloop_dev.py --n 300                # Day 2: 변형 V0~V4 × 반응형·순수 재생
변형 정의: src/nursurp/sim/surprise.py VARIANTS (eval2 와 같은 표시 규칙, 재계획마다 다시 계산).

개발 클립: 학습 split(validation 제외) 클립 중 블라인드 검토 풀 188개를 뺀 것에서 도시 층화로 n_clips 개를
고정 seed 로 뽑아 data/runs/miniloop_dev/dev_clips.csv 에 저장한다(다음 실행은 이 목록을 그대로 쓴다).
블라인드 키 파일에서는 clip_token 열만 읽는다(방법·층 열은 읽지 않음).
산출물: data/runs/miniloop_dev/results.parquet, collisions.parquet, errors.jsonl
"""
import _bootstrap  # noqa: F401

import argparse
import json
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from nursurp.sim.runner import run_clip
from nursurp.utils.cfg import load_config, resolve

OUT = resolve("data/runs/miniloop_dev")


def dev_clips(cfg) -> pd.DataFrame:
    path = OUT / "dev_clips.csv"
    if path.exists():
        return pd.read_csv(path)
    ci = pd.read_parquet(resolve("data/cache/samples/4b6d07f307/clip_index.parquet"))
    ci = ci[ci["split"] == "train"]
    pool = set(pd.read_parquet(resolve("data/runs/main/_blind_key.parquet"), columns=["clip_token"])["clip_token"])
    ci = ci[~ci["clip_token"].isin(pool)]
    mc = cfg["miniloop"]["dev"]
    n = int(mc["n_clips"])
    rng = np.random.default_rng(int(mc["seed"]))
    frac = n / len(ci)
    parts = []
    for loc, g in ci.groupby("location"):
        k = max(1, int(round(len(g) * frac)))
        parts.append(g.iloc[rng.permutation(len(g))[:k]])
    out = pd.concat(parts).sample(frac=1.0, random_state=int(mc["seed"])).head(n)
    out = out[["clip_token", "clip_dir", "location"]].reset_index(drop=True)
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--variants", default="V0,V1,V2,V3,V4")
    ap.add_argument("--modes", default="reactive,replay", help="reactive | replay | reactive_veh")
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args()
    cfg = load_config("configs/miniloop.yaml")
    clips = dev_clips(cfg).head(a.n)
    variants, modes = a.variants.split(","), a.modes.split(",")
    OUT.mkdir(parents=True, exist_ok=True)
    rows, cols, evs, errs = [], [], [], []
    t0 = time.time()
    with ProcessPoolExecutor(a.workers or int(cfg["miniloop"]["workers"])) as ex:
        futs = {ex.submit(run_clip, (d, variants, modes)): d for d in clips["clip_dir"]}
        for i, fu in enumerate(as_completed(futs), 1):
            try:
                r, c, e = fu.result()
                rows += r
                cols += c
                evs += e
            except Exception:  # noqa: BLE001
                errs.append({"clip_dir": futs[fu], "error": traceback.format_exc()[-2000:]})
            if i % 10 == 0 or i == len(futs):
                print(f"{i}/{len(futs)} 클립, 오류 {len(errs)}, {time.time() - t0:.0f}s", flush=True)
    res = pd.DataFrame(rows)
    res.to_parquet(OUT / "results.parquet", index=False)
    pd.DataFrame(cols).to_parquet(OUT / "collisions.parquet", index=False)
    pd.DataFrame(evs).to_parquet(OUT / "m3_events.parquet", index=False)
    with open(OUT / "errors.jsonl", "w") as f:
        for e in errs:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    if len(res):
        g = res.groupby(["variant", "agent_mode"])
        summ = g.agg(n=("clip_token", "size"), collision=("collision", "mean"), at_fault=("collision_at_fault", "mean"),
                     unreal=("collision_unrealistic", "mean"), near=("near_event", "mean"), near_tgt=("near_event_tgt", "mean"), min_gap=("min_gap", "median"), tet=("tet", "mean"),
                     progress_ratio=("progress_ratio", "median"), max_log_dev=("max_log_dev", "median"),
                     reacted=("n_agents_reacted", "mean"), nps_log=("nps_log_planning_score", "mean"),
                     nps_sim=("nps_sim_planning_score", "mean"), t_clip=("t_total_s", "mean"))
        print(summ.round(3).to_string())
    print(f"클립 {len(clips)}, 오류 {len(errs)}, 소요 {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
