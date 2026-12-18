"""사후 분석(판정에 쓰지 않음): eval2 클립별 key frame Surprise. 미니 폐루프와 같은 배포 모델·임계값.

  python scripts/19_clip_surprise_eval2.py            # 전체 → data/runs/miniloop_posthoc/clip_surprise.parquet
  python scripts/19_clip_surprise_eval2.py 12 out.parquet   # 앞 12개만 (점검)

객체마다 kind=fut(사후: K 에서 예측, (K, K+3초] 실제 행동으로 nll_cue·nll_prior·js)와
kind=now(현재 시점: 미래를 보지 않는 js)를 남기고, near = 로그 ego 10 초 경로에서 10 m 안에 들어왔는지.
"""
import sys, os, warnings; sys.path[:0] = [os.getcwd() + "/src"]; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from multiprocessing import Pool

def work(clip_dir):
    from nursurp.sim.runner import _scoring, CONFIG
    from nursurp.sim.surprise import cached_map_query
    from nursurp.utils.cfg import load_config
    from nursurp.sim.world import load_world
    from nursurp.online.keyframe import future_samples, keyframe_samples, score_keyframe
    cfg = load_config(CONFIG); thr, models = _scoring(cfg)
    try:
        with cached_map_query():
            w = load_world(clip_dir, cfg, key=int(cfg["miniloop"]["key_frame"]), horizon_s=float(cfg["miniloop"]["horizon_s"]))
            fut = score_keyframe(future_samples((clip_dir, cfg, w.key)), models)
            kf = keyframe_samples(clip_dir, cfg, w.key)
            now = score_keyframe(kf[kf["kind"] == "now"], models)
    except Exception as e:  # noqa
        return [{"clip_dir": clip_dir, "err": repr(e)[:200]}]
    K, n = w.key, w.n_steps; lg = w.ego_log[K:K + n + 1]
    def near(tid):
        tr = w.tracks.get(tid)
        if tr is None: return False
        fr = np.arange(max(K, tr.f_lo), min(K + n, tr.f_hi) + 1)
        return bool(len(fr)) and np.nanmin(np.hypot(tr.x[fr] - lg[fr - K, 0], tr.y[fr] - lg[fr - K, 1])) <= 10.0
    rows = []
    for kind, d in (("fut", fut), ("now", now)):
        for r in d.itertuples():
            rec = {"clip_dir": clip_dir, "kind": kind, "track_id": r.track_id, "agent_type": r.agent_type,
                   "js": r.js, "near": near(r.track_id),
                   "js_thr": thr[(r.agent_type, "js")], "cue_thr": thr[(r.agent_type, "nll_cue")]}
            if kind == "fut":
                rec |= {"nll_cue": r.nll_cue, "nll_prior": r.nll_prior}
            rows.append(rec)
    if not rows: rows = [{"clip_dir": clip_dir, "kind": "none"}]
    return rows

if __name__ == "__main__":
    dirs = pd.read_parquet("data/runs/miniloop/results.parquet", columns=["clip_dir"]).clip_dir.unique().tolist()
    if len(sys.argv) > 1: dirs = dirs[: int(sys.argv[1])]
    os.makedirs("data/runs/miniloop_posthoc", exist_ok=True)
    out = []
    with Pool(6) as p:
        for i, rows in enumerate(p.imap_unordered(work, dirs, chunksize=4)):
            out += rows
            if i % 100 == 0: print(i, flush=True)
    pd.DataFrame(out).to_parquet(sys.argv[2] if len(sys.argv) > 2 else "data/runs/miniloop_posthoc/clip_surprise.parquet")
    print("done", len(out))
