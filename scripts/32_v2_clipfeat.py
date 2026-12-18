"""Surprise v2: 클립별 한 번 읽기로 E1 사건, 샘플별 근접·S8·S9 특징, n_near, 약한 라벨(S13)을 만든다.

  python scripts/32_v2_clipfeat.py                        # 개발 D (data/runs/surprise_v2/dev_clips.csv)
  python scripts/32_v2_clipfeat.py --limit 5              # 점검
  python scripts/32_v2_clipfeat.py --clips X.csv --samples S.parquet --out DIR   # eval3 등
"""
import _bootstrap  # noqa: F401

import argparse
import json
import time
import warnings
from multiprocessing import Pool

import pandas as pd

from nursurp.io.loader import load_clip
from nursurp.utils.cfg import load_config, load_yaml, resolve
from nursurp.v2.clipfeat import clip_pass, compile_weak, road_user_texts
from nursurp.v2.split import SAMPLES_KEY

warnings.filterwarnings("ignore")
G = {}


def init(samples_path):
    cfg = load_config("configs/surprise_v2.yaml")
    v = cfg["v2"]
    s = pd.read_parquet(samples_path, columns=["sample_id", "clip_token", "track_id", "frame_idx"])
    G.update(cfg=cfg, v=v, keys={k: g for k, g in s.groupby("clip_token")},
             compiled=compile_weak(load_yaml(resolve(cfg["paths"]["keywords"])), v["weak"]["extra"]))


def work(row):
    tok, cdir = row
    try:
        clip = load_clip(cdir, G["cfg"]["schema"], with_reasoning=False)
        wt = road_user_texts(cdir, G["v"]["weak"]["components"], G["v"]["weak"]["fields"])
        keys = G["keys"].get(tok, pd.DataFrame(columns=["sample_id", "track_id", "frame_idx"]))
        f, ev, cr = clip_pass(clip, keys[["track_id", "frame_idx"]], G["v"]["e1"], G["v"]["near_m"],
                              G["v"]["window_s"], G["compiled"], wt, G["v"]["e1c"])
        f = f.merge(keys[["sample_id", "track_id", "frame_idx"]], on=["track_id", "frame_idx"], how="left")
        f["clip_token"] = tok
        for e in ev:
            e["clip_token"] = tok
        return f, ev, {"clip_token": tok, **cr}, None
    except Exception as e:  # noqa: BLE001
        return None, None, None, {"clip_token": tok, "error": repr(e)[:300]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--clips", default=None)
    ap.add_argument("--samples", default=f"data/cache/samples/{SAMPLES_KEY}/samples.parquet")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = load_config("configs/surprise_v2.yaml")
    base = resolve(cfg["v2"]["out_dir"])
    clips = pd.read_csv(a.clips or base / "dev_clips.csv")
    if a.limit:
        clips = clips.head(a.limit)
    out = resolve(a.out) if a.out else base / ("clipfeat_test" if a.limit else "clipfeat")
    out.mkdir(parents=True, exist_ok=True)
    F, EV, C, ERR = [], [], [], []
    t0 = time.time()
    with Pool(6, initializer=init, initargs=(str(resolve(a.samples)),)) as p:
        for i, (f, ev, cr, err) in enumerate(p.imap_unordered(work, list(zip(clips.clip_token, clips.clip_dir)), chunksize=2), 1):
            if err:
                ERR.append(err)
            else:
                F.append(f); EV += ev; C.append(cr)
            if i % 100 == 0:
                print(f"{i}/{len(clips)} {(time.time()-t0)/60:.1f} min errors {len(ERR)}", flush=True)
    pd.concat(F, ignore_index=True).to_parquet(out / "sample_feats.parquet")
    pd.DataFrame(EV).to_parquet(out / "events.parquet")
    pd.DataFrame(C).to_parquet(out / "clips.parquet")
    with open(out / "errors.jsonl", "w") as fh:
        for e in ERR:
            fh.write(json.dumps(e) + "\n")
    print(f"done clips {len(C)} errors {len(ERR)} {(time.time()-t0)/60:.1f} min → {out}")


if __name__ == "__main__":
    main()
