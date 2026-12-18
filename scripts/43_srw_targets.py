"""SRW 목표·V4 특징 (src/nursurp/v2/srw_targets.py) 을 개발 세트 샘플마다 계산.

  python scripts/43_srw_targets.py [--limit 5]
출력: data/runs/surprise_v2/srw/targets.parquet, errors.jsonl
"""
import _bootstrap  # noqa: F401
import argparse, json, time, warnings
from multiprocessing import Pool
import pandas as pd
from nursurp.io.loader import load_clip
from nursurp.utils.cfg import load_config, resolve
from nursurp.v2 import srw_targets as ST

warnings.filterwarnings("ignore")
G = {}


def init():
    cfg = load_config("configs/surprise_v2.yaml")
    s = pd.read_parquet(resolve(cfg["v2"]["out_dir"]) / "sample_table.parquet", columns=["sample_id", "clip_token", "track_id", "frame_idx"])
    G.update(cfg=cfg, keys={k: g for k, g in s.groupby("clip_token")})


def work(row):
    tok, cdir = row
    try:
        import warnings as w; w.filterwarnings("ignore")
        keys = G["keys"].get(tok)
        if keys is None:
            return None, None
        o = ST.clip_targets(load_clip(cdir, G["cfg"]["schema"], with_reasoning=False), keys[["track_id", "frame_idx"]])
        o = o.merge(keys[["sample_id", "track_id", "frame_idx"]], on=["track_id", "frame_idx"], how="left")
        o["clip_token"] = tok
        return o, None
    except Exception as e:  # noqa: BLE001
        return None, {"clip_token": tok, "error": repr(e)[:300]}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
    cfg = load_config("configs/surprise_v2.yaml")
    base = resolve(cfg["v2"]["out_dir"])
    clips = pd.read_csv(base / "dev_clips.csv")
    if a.limit:
        clips = clips.head(a.limit)
    out = base / ("srw_test" if a.limit else "srw"); out.mkdir(parents=True, exist_ok=True)
    F, ERR, t0 = [], [], time.time()
    with Pool(6, initializer=init) as p:
        for i, (o, err) in enumerate(p.imap_unordered(work, list(zip(clips.clip_token, clips.clip_dir)), chunksize=2), 1):
            if err: ERR.append(err)
            elif o is not None: F.append(o)
            if i % 200 == 0:
                print(f"{i}/{len(clips)} {(time.time()-t0)/60:.1f} min errors {len(ERR)}", flush=True)
    R = pd.concat(F, ignore_index=True)
    R.to_parquet(out / "targets.parquet")
    with open(out / "errors.jsonl", "w") as fh:
        for e in ERR: fh.write(json.dumps(e) + "\n")
    print(f"done samples {len(R)} clips {len(F)} errors {len(ERR)} {(time.time()-t0)/60:.1f} min → {out}")


if __name__ == "__main__":
    main()
