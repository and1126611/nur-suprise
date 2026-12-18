"""14 보조(개발 세트): 표시된 객체의 실제 미래(3초)를 등속 vs 다중 가설이 얼마나 잘 덮는가.

  python scripts/14b_widen_coverage.py   (14_widen_dev.py 를 먼저 실행해 개발 세트 캐시가 있어야 함)
"""
import sys; sys.path[:0] = ["src"]
import numpy as np, pandas as pd
from nursurp.utils.cfg import load_config, cfg_hash
from nursurp.utils.cli import stage_keys, stage_path
from nursurp.io.loader import load_clip
from nursurp.planning.flags import clip_flags, oof_scores, thresholds
from nursurp.planning.predict import hypotheses, WidenParams
from nursurp.labels.classes import N_CLASSES, CLASSES

def main():
    cfg = load_config(); keys = stage_keys(cfg)
    thr = thresholds(oof_scores(cfg, keys), 0.9)
    cache = stage_path(cfg, "widen_dev", cfg_hash(keys["prior"], keys["cue"], 100))
    idx = pd.read_parquet(stage_path(cfg, "samples", keys["samples"], "clip_index.parquet")).set_index("clip_token")
    rows = []
    for k in (0, 1):
        kf = pd.read_parquet(cache / f"keyframe_fold{k}.parquet")
        fut = pd.read_parquet(cache / f"future_fold{k}.parquet")
        t = np.array([thr[(at, "nll_cue")] for at in fut.agent_type]); tset = set(zip(fut.clip_token[fut.nll_cue.to_numpy() >= t], fut.track_id[fut.nll_cue.to_numpy() >= t]))
        fl = clip_flags(kf, thr, {"c": ("nll_cue", ["vehicle", "pedestrian"])}, matched_random=False)
        now = kf[kf.kind == "now"]
        for tok, f in fl.items():
            ids = f["c"]
            if not ids:
                continue
            c = load_clip(idx.loc[tok, "clip_dir"], cfg["schema"], with_reasoning=False)
            K = int(now[now.clip_token == tok].key_frame.iloc[0]) if (now.clip_token == tok).any() else 100
            e = c.ego[c.ego.frame == K]
            if e.empty: continue
            ego_xy, ego_yaw = e[["x", "y"]].to_numpy(float)[0], float(e.yaw.iloc[0])
            for r in now[(now.clip_token == tok) & now.track_id.isin(ids)].itertuples():
                a = c.agents[(c.agents.track_id == r.track_id)].set_index("frame")
                if K not in a.index or (K + 30) not in a.index: continue
                st = a.loc[K]; vx, vy = (st.vx if np.isfinite(st.vx) else 0), (st.vy if np.isfinite(st.vy) else 0)
                true = a.loc[K + 30, ["x", "y"]].to_numpy(float)
                cv = np.array([st.x + vx * 3, st.y + vy * 3])
                pc = np.array([getattr(r, f"p_cue_{i}") for i in range(N_CLASSES[r.agent_type])])
                hy = hypotheses(r.agent_type, (st.x, st.y, vx, vy, st.yaw), pc, ego_xy, ego_yaw, WidenParams(p_min=0.0))
                errs = {n: float(np.linalg.norm(h[30] - true)) for n, h in hy}
                lab = fut[(fut.clip_token == tok) & (fut.track_id == r.track_id)]
                rows.append({"agent_type": r.agent_type, "target": (tok, r.track_id) in tset, "cv_err": float(np.linalg.norm(cv - true)),
                             "best_hyp_err": min(errs.values()) if errs else np.nan,
                             "best_hyp": min(errs, key=errs.get) if errs else "", "p_keep": pc[CLASSES[r.agent_type].index("KEEP")],
                             "n_hyp_p10": sum(1 for i, p in enumerate(pc) if p >= 0.1 and CLASSES[r.agent_type][i] != "KEEP"),
                             "true_label": CLASSES[r.agent_type][int(lab.label.iloc[0])] if len(lab) else "", "speed": float(np.hypot(vx, vy))})
    d = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(len(d), "표시 객체");
    print(d.groupby(["agent_type", "target"])[["cv_err", "best_hyp_err", "p_keep", "n_hyp_p10", "speed"]].median().round(2).to_string())
    d["hyp_better"] = d.best_hyp_err < d.cv_err - 0.5
    print("\n가설이 등속보다 0.5 m 이상 나은 비율:"); print(d.groupby(["agent_type", "target"]).hyp_better.mean().round(2).to_string())
    print("\n실제 라벨 분포 (표시 객체):"); print(d.groupby("agent_type").true_label.value_counts(normalize=True).round(2).to_string())
    print("\n가장 맞은 가설:"); print(d[d.hyp_better].groupby("agent_type").best_hyp.value_counts().to_string())
main()
