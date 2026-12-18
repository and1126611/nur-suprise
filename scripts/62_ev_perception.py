"""기대 위반 P4c: 인지 탓 vs 행위자 탓 (configs/expviol.yaml perception_attribution, 모사 실시간 인지).

  python scripts/62_ev_perception.py [--workers 10]

K_on: 과거 2 s 이력에 위치 잡음(차량 0.3 m·보행자 0.15 m), 방향 잡음 0.05 rad, 프레임 결측 5%(직전 값 유지),
속도는 잡음 위치의 후방 차분 + 인과 EMA(α 0.5) → 같은 cue_features 로 단서 재계산.
같은 결합 모델(학습 = K_off 단서, 다른 fold)로 V_L1_on. 4칸 분해와 저신호 조건 점검. 점검 부분 보고.
출력 data/runs/expviol/: cue_on.parquet, perception.parquet, perception_summary.csv
"""
from __future__ import annotations

import argparse
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

import zlib

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nursurp.cue.features import cue_features  # noqa: E402
from nursurp.io.loader import load_clip  # noqa: E402
from nursurp.utils.cfg import load_config  # noqa: E402
from nursurp.v2 import expviol as EV  # noqa: E402
from nursurp.v2.clipfeat import _agent_frames  # noqa: E402

OUT = Path("data/runs/expviol")
G = {}
H = 20
NOISE = {"vehicle": 0.3, "pedestrian": 0.15}


def init():
    warnings.filterwarnings("ignore")
    G["schema"] = load_config("configs/surprise_v2.yaml")["schema"]
    cfg = load_config("configs/default.yaml")
    G["lab"], G["static_v"], G["fut_s"] = cfg["labels"], cfg["sampling"]["static_v"], cfg["sampling"]["fut_s"]
    s = pd.read_parquet("data/runs/surprise_v2/longtail/samples.parquet", columns=["sample_id", "clip_token", "track_id", "frame_idx", "agent_type"])
    G["keys"] = {c: g for c, g in s.groupby("clip_token")}


def work(args):
    tok, cdir = args
    keys = G["keys"].get(tok)
    if keys is None:
        return None
    clip = load_clip(cdir, G["schema"], with_reasoning=False)
    a = _agent_frames(clip)
    a = a[a.track_id.isin(set(keys.track_id))]
    by = {t: g.set_index("frame") for t, g in a.groupby("track_id")}
    rows = []
    for r in keys.itertuples(index=False):
        g = by.get(r.track_id)
        fr = np.arange(r.frame_idx - H, r.frame_idx + 1)
        if g is None or not np.isin(fr, g.index).all():
            continue
        h = g.loc[fr]
        rng = np.random.default_rng(zlib.crc32(str(r.sample_id).encode()))  # 고정 hash (2026-12-17 수정, 내장 hash는 실행마다 바뀜)
        s = NOISE[r.agent_type]
        x = h.x.to_numpy(float) + rng.normal(0, s, len(fr)); y = h.y.to_numpy(float) + rng.normal(0, s, len(fr))
        yaw = h.yaw.to_numpy(float) + rng.normal(0, 0.05, len(fr))
        drop = rng.random(len(fr)) < 0.05; drop[0] = drop[-1] = False
        for i in np.flatnonzero(drop):
            x[i], y[i], yaw[i] = x[i - 1], y[i - 1], yaw[i - 1]
        v = np.r_[0.0, np.hypot(np.diff(x), np.diff(y)) * 10]
        v[0] = v[1]
        ema = np.empty_like(v); ema[0] = v[0]
        for i in range(1, len(v)):
            ema[i] = 0.5 * v[i] + 0.5 * ema[i - 1]
        f = cue_features(r.agent_type, np.stack([x, y], 1), ema, yaw, 10.0, blinker="unknown", label_th=G["lab"],
                         horizon_s=G["fut_s"], static_v=G["static_v"])
        rows.append({"sample_id": r.sample_id, **{f"cue_{k}": v_ for k, v_ in f.items()}})
    return pd.DataFrame(rows) if rows else None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=10); a = ap.parse_args()
    clips = pd.read_csv("data/runs/surprise_v2/dev_clips.csv")
    out = []
    with Pool(a.workers, initializer=init) as p:
        for i, r in enumerate(p.imap_unordered(work, list(zip(clips.clip_token, clips.clip_dir)), chunksize=2), 1):
            if r is not None:
                out.append(r)
            if i % 300 == 0:
                print(f"  {i}/{len(clips)}", flush=True)
    on = pd.concat(out, ignore_index=True)
    on.to_parquet(OUT / "cue_on.parquet", index=False)

    import importlib.util
    spec = importlib.util.spec_from_file_location("bk", "scripts/56_ev_bk.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    d, groups = m.load()
    cols_all = [c for v in groups.values() for c in v]
    d = d[d.sample_id.isin(on.sample_id)]
    onx = on.set_index("sample_id")
    lp = lambda x: np.log(np.clip(x[[f"pp_{k}" for k in range(4)]].to_numpy(float), 1e-6, None))
    res = []
    for ty in ["vehicle", "pedestrian"]:
        g = d[d.agent_type == ty]
        cols = [c for c in cols_all if g[c].nunique(dropna=True) > 1 and c in onx.columns]
        for f in sorted(g.model_fold.unique()):
            tr, te = g[g.model_fold != f], g[g.model_fold == f]
            te_on = onx.loc[te.sample_id, cols].reset_index(drop=True)
            te_on.index = te.index
            P_on = EV.joint_proba(lp(tr), tr.label.to_numpy(int), lp(te), tr[cols], te_on)
            P_off = EV.joint_proba(lp(tr), tr.label.to_numpy(int), lp(te), tr[cols], te[cols])
            res.append(pd.DataFrame({"sample_id": te.sample_id.to_numpy(), "V_on": EV.nll(P_on, te.label.to_numpy(int)),
                                     "V_off": EV.nll(P_off, te.label.to_numpy(int))}))
    R = pd.concat(res).merge(d[["sample_id", "agent_type", "part", "log_name", "label"]], on="sample_id")
    rf = pd.read_parquet("data/runs/surprise_v2/risk/risk_feats.parquet", columns=["sample_id", "gap2_now"])
    R = R.merge(rf, on="sample_id", how="left").merge(d[["sample_id", "cue_v0"]], on="sample_id")
    R["hi_on"] = R.groupby("agent_type").V_on.rank(pct=True) >= 0.9
    R["hi_off"] = R.groupby("agent_type").V_off.rank(pct=True) >= 0.9
    R["quad"] = np.select([R.hi_on & R.hi_off, R.hi_on & ~R.hi_off, ~R.hi_on & R.hi_off], ["행위자 배신", "인지 유발", "숨은 위반"], "정상")
    R.to_parquet(OUT / "perception.parquet", index=False)
    from scipy.stats import spearmanr
    c = R[R.part == "check"]
    summ = []
    for ty, g in c.groupby("agent_type"):
        far, slow = g.gap2_now > 40, g.cue_v0 < 1.0
        rec = dict(type=ty, n=len(g), rho_on_off=spearmanr(g.V_on, g.V_off).statistic, mean_V_on=g.V_on.mean(), mean_V_off=g.V_off.mean(),
                   **{f"share_{k}": (g.quad == k).mean() for k in ["행위자 배신", "인지 유발", "숨은 위반"]},
                   top10_overlap=(g.hi_on & g.hi_off).sum() / max(g.hi_off.sum(), 1))
        for nm, cond in [("먼 거리 >40m", far), ("느림 <1m/s", slow)]:
            pi = (g.quad == "인지 유발")
            rec[f"인지유발율_{nm}"] = pi[cond].mean(); rec[f"인지유발율_비{nm}"] = pi[~cond].mean()
        summ.append(rec)
    S = pd.DataFrame(summ); S.to_csv(OUT / "perception_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(S.round(3).T.to_string())


if __name__ == "__main__":
    main()
