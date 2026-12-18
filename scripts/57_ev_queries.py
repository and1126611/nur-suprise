"""기대 위반 실험 A 채점표: 샘플별 쿼리 사건 (configs/expviol.yaml queries).

  python scripts/57_ev_queries.py [--workers 6]

출력 data/runs/expviol/queries.parquet (sample_id + q_* 0/1), query_counts.csv, hidden.csv (사전 규칙으로 숨길 범주)
"""
from __future__ import annotations

import argparse
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nursurp.io.loader import load_clip  # noqa: E402
from nursurp.utils.cfg import load_config  # noqa: E402
from nursurp.v2 import queries as Q  # noqa: E402
from nursurp.v2.clipfeat import _agent_frames, _ego  # noqa: E402

OUT = Path("data/runs/expviol")
G = {}


def init():
    warnings.filterwarnings("ignore")
    G["schema"] = load_config("configs/surprise_v2.yaml")["schema"]
    s = pd.read_parquet("data/runs/surprise_v2/longtail/samples.parquet", columns=["sample_id", "clip_token", "track_id", "frame_idx", "agent_type"])
    G["keys"] = {c: g for c, g in s.groupby("clip_token")}


def work(args):
    tok, cdir = args
    keys = G["keys"].get(tok)
    if keys is None:
        return None
    clip = load_clip(cdir, G["schema"], with_reasoning=False)
    E = _ego(clip); a = _agent_frames(clip)
    a = a[a.track_id.isin(set(keys.track_id))]
    n = len(E)
    # 자차 미래 경로 띠 (5 s): 프레임마다 선분
    paths = []
    for fr in range(n):
        seg = E[fr:min(n, fr + 51), :2]
        paths.append(shapely.LineString(seg) if len(seg) >= 2 and np.ptp(seg, 0).max() > 0.5 else shapely.Point(E[fr, :2]))
    rows = []
    for tid, g in a.groupby("track_id"):
        g = g.sort_values("frame"); f = g.frame.to_numpy(int)
        x, y, yaw = g.x.to_numpy(float), g.y.to_numpy(float), g.yaw.to_numpy(float)
        vx, vy = g.vx.to_numpy(float), g.vy.to_numpy(float)
        ty = g.agent_type.iat[0]
        if ty == "vehicle":
            ex, ey, eyaw = E[f, 0], E[f, 1], E[f, 2]
            dx, dy = x - ex, y - ey
            lx = dx * np.cos(eyaw) + dy * np.sin(eyaw); ly = -dx * np.sin(eyaw) + dy * np.cos(eyaw)
            on = Q.vehicle_onsets(f, x, y, yaw, vx, vy, lx, ly)
        else:
            pts = shapely.points(x, y)
            inside = np.array([shapely.distance(paths[fr], p) <= 1.5 for fr, p in zip(f, pts)])
            on = Q.pedestrian_onsets(f, x, y, yaw, vx, vy, inside)
        k = keys[keys.track_id == tid]
        hits = Q.window_hits(on, k.frame_idx.to_numpy(int))
        rows.append(pd.DataFrame({"sample_id": k.sample_id.to_numpy(), **{f"q_{q}": v for q, v in hits.items()}}))
    return pd.concat(rows) if rows else None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=6); a = ap.parse_args()
    cfg = yaml.safe_load(open("configs/expviol.yaml"))
    clips = pd.read_csv("data/runs/surprise_v2/dev_clips.csv")
    out = []
    with Pool(a.workers, initializer=init) as p:
        for i, r in enumerate(p.imap_unordered(work, list(zip(clips.clip_token, clips.clip_dir)), chunksize=2), 1):
            if r is not None:
                out.append(r)
            if i % 200 == 0:
                print(f"  {i}/{len(clips)}", flush=True)
    q = pd.concat(out).fillna(0)
    qc = [c for c in q.columns if c.startswith("q_")]
    q[qc] = q[qc].astype(int)
    q.to_parquet(OUT / "queries.parquet", index=False)
    s = pd.read_parquet("data/runs/surprise_v2/longtail/samples.parquet", columns=["sample_id", "agent_type", "track_id", "clip_token", "part"])
    m = s.merge(q, on="sample_id")
    rows = []
    for ty, qs in [("vehicle", Q.VEH_Q), ("pedestrian", Q.PED_Q)]:
        g = m[m.agent_type == ty]
        for qq in qs:
            c = f"q_{qq}"
            ev = g[g[c] == 1]
            rows.append(dict(type=ty, query=qq, samples=int(ev.shape[0]), events=int(ev.drop_duplicates(["clip_token", "track_id"]).shape[0]),
                             events_check=int(ev[ev.part == "check"].drop_duplicates(["clip_token", "track_id"]).shape[0]), rate=ev.shape[0] / len(g)))
    qc_ = pd.DataFrame(rows)
    qc_.to_csv(OUT / "query_counts.csv", index=False)
    elig = qc_[qc_.events >= 30].sort_values("events")
    hidden = elig.head(4).assign(hidden=True)
    hidden.to_csv(OUT / "hidden.csv", index=False)
    print(qc_.round(4).to_string(index=False)); print("\n숨김 (사건 ≥ 30 중 최희소 4):", hidden["query"].tolist())


if __name__ == "__main__":
    main()
