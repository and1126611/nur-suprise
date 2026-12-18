"""14 보조(개발 세트): 경로 근처 대상 객체가 기준 플래너와 가장 가까워지는 순간 ego 기준 위치(앞·옆·뒤).

  python scripts/14c_target_geometry.py   (14_widen_dev.py 개발 세트 캐시 필요)
"""
import sys; sys.path[:0] = ["src"]
import json, math, numpy as np, pandas as pd
from pathlib import Path
from nursurp.utils.cfg import load_config
from nursurp.utils.parallel import run_per_clip

def one(args):
    d, targets = args
    from nureasoning.planning.benchmark import BenchmarkConfig, evaluate_clip, select_key_frame_idx, load_future_object_states
    from nureasoning.common.pickle_io import load_pickle
    from nursurp.planning.interaction import agent_tracks, ego_boxes, box, near_path
    from nursurp.online.guard import guarded_provider
    from nursurp.planning.nps import make_planner
    from nursurp.planning.rule_planner import PlannerParams
    cfg = load_config(); bc = BenchmarkConfig()
    fr = json.loads((Path(d)/"metadata.json").read_text())["frames"]; k = select_key_frame_idx(fr, 100)
    es = load_pickle(str(Path(d)/fr[k]["ego_state"]))
    traj = guarded_provider(make_planner(PlannerParams(), set(), False, {}), cfg["schema"])(d, k, es)
    r = evaluate_clip(d, bc, traj)
    tracks = agent_tracks(load_future_object_states(d, fr, k, 50, 0.1), load_pickle(str(Path(d)/fr[k]["annotations"])))
    cxy, polys, v = ego_boxes(r.planned_traj)
    out = []
    for tid in targets:
        tr = tracks.get(tid)
        if tr is None or not near_path(tr, r.gt_traj, 10.0): continue
        best = (np.inf, None)
        for t, st in enumerate(tr[:51]):
            if st is None: continue
            g = polys[t].distance(box(st[0], st[1], st[2], st[3], st[4]))
            if g < best[0]: best = (g, t, st)
        g, t, st = best
        h = r.planned_traj[t, 2]; px, py = st[0] - cxy[t, 0], st[1] - cxy[t, 1]
        lx, ly = px*math.cos(h) + py*math.sin(h), -px*math.sin(h) + py*math.cos(h)
        rh = (st[4] - h + math.pi) % (2*math.pi) - math.pi
        sp = math.hypot(st[5], st[6])
        out.append({"gap": g, "t": t*0.1, "lx": lx, "ly": ly, "rel_heading_deg": abs(math.degrees(rh)), "agent_speed": sp,
                    "ego_speed": float(np.linalg.norm(v[t]))})
    return out

def main():
    cfg = load_config()
    from nursurp.utils.cli import stage_keys, stage_path
    from nursurp.utils.cfg import cfg_hash
    from nursurp.planning.flags import oof_scores, thresholds
    keys = stage_keys(cfg); thr = thresholds(oof_scores(cfg, keys), 0.9)
    cache = stage_path(cfg, "widen_dev", cfg_hash(keys["prior"], keys["cue"], 100))
    idx = pd.read_parquet(stage_path(cfg, "samples", keys["samples"], "clip_index.parquet")).set_index("clip_token")
    items = []
    for k in (0, 1):
        fut = pd.read_parquet(cache / f"future_fold{k}.parquet")
        t = np.array([thr[(at, "nll_cue")] for at in fut.agent_type]); fut = fut[fut.nll_cue.to_numpy() >= t]
        for tok, g in fut.groupby("clip_token"):
            items.append((idx.loc[tok, "clip_dir"], set(g.track_id)))
    rows = [x for rr in run_per_clip(one, items, workers=8, desc="where") for x in rr]
    d = pd.DataFrame(rows)
    d["zone"] = np.select([d.lx > 2.5, d.lx < -2.5], ["front", "rear"], "side")
    d["lane"] = np.where(d.ly.abs() < 1.2 + 1.0, "in_corridor", "beside")
    d["dir"] = pd.cut(d.rel_heading_deg, [-1, 30, 150, 181], labels=["same", "crossing", "oncoming"])
    print(len(d), "경로 근처 대상 (개발 세트, 기준 플래너)")
    print(pd.crosstab([d.zone, d.lane], d.dir, margins=True).to_string())
    print("\n최소 간격 중앙값:", d.gap.median().round(2), " 간격<1m 비율:", (d.gap < 1).mean().round(2))
    print(d.groupby("zone")[["gap", "agent_speed", "ego_speed", "t"]].median().round(2).to_string())
    print("\n앞·통로 안에서 간격<2m:", ((d.zone == "front") & (d.lane == "in_corridor") & (d.gap < 2)).sum())

if __name__ == "__main__":
    main()
