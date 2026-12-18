"""기대 위반 P2: 시간 축 — 순간 놀라움 s_t, 갑작스러움 A, 예고 시간 τ (configs/expviol.yaml temporal + decisions 2026-12-16 보완).

  python scripts/58_ev_temporal.py [--workers 10]

0.5 s 격자 구간마다 (인과) 운동 상태와 다음 0.5 s 이동량(트랙 자기 진행 방향 기준 전방·횡), 자차와의 간격·박스 TTC.
혼합 가중치 = 그 시각 이하 가장 최근 샘플의 P_joint (P1 bk.parquet). 출력 data/runs/expviol/: segments.parquet, temporal.parquet, p2_summary.csv
"""
from __future__ import annotations

import argparse
import math
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nursurp.io.loader import load_clip  # noqa: E402
from nursurp.utils.cfg import load_config  # noqa: E402
from nursurp.v2 import expviol as EV  # noqa: E402
from nursurp.v2 import risk as RK  # noqa: E402
from nursurp.v2.clipfeat import _agent_frames, _ego, _wrap  # noqa: E402

OUT = Path("data/runs/expviol")
G = {}
STEP = 5   # 0.5 s


def init():
    warnings.filterwarnings("ignore")
    G["schema"] = load_config("configs/surprise_v2.yaml")["schema"]
    s = pd.read_parquet("data/runs/surprise_v2/longtail/samples.parquet", columns=["clip_token", "track_id", "frame_idx"])
    G["keys"] = {c: g for c, g in s.groupby("clip_token")}


def work(args):
    tok, cdir = args
    keys = G["keys"].get(tok)
    if keys is None:
        return None
    clip = load_clip(cdir, G["schema"], with_reasoning=False)
    E = _ego(clip); a = _agent_frames(clip)
    rng_by = keys.groupby("track_id").frame_idx.agg(["min", "max"])
    a = a[a.track_id.isin(rng_by.index)].sort_values(["track_id", "frame"]).reset_index(drop=True)
    rows = []
    for tid, g in a.groupby("track_id"):
        f = g.frame.to_numpy(int); pos = {fr: i for i, fr in enumerate(f)}
        x, y, yaw = g.x.to_numpy(float), g.y.to_numpy(float), g.yaw.to_numpy(float)
        sp = np.hypot(g.vx.to_numpy(float), g.vy.to_numpy(float))
        lo, hi = rng_by.loc[tid, "min"], rng_by.loc[tid, "max"] + 30
        for t in range(int(lo), int(hi) + 1, STEP):
            i, ib, ib2, inx = pos.get(t), pos.get(t - STEP), pos.get(t - 2 * STEP), pos.get(t + STEP)
            if i is None or ib is None or inx is None:
                continue
            v = float(sp[max(0, i - 4):i + 1].mean())                      # 과거 0.5 s 평균 (인과)
            vb = float(sp[max(0, ib - 4):ib + 1].mean())
            d1 = math.hypot(x[i] - x[ib], y[i] - y[ib])
            h1 = math.atan2(y[i] - y[ib], x[i] - x[ib]) if d1 / 0.5 >= 0.5 else yaw[i]
            w = 0.0
            if ib2 is not None:
                d0 = math.hypot(x[ib] - x[ib2], y[ib] - y[ib2])
                if d1 / 0.5 >= 0.5 and d0 / 0.5 >= 0.5:
                    w = float(_wrap(h1 - math.atan2(y[ib] - y[ib2], x[ib] - x[ib2]))) / 0.5
            dx, dy = x[inx] - x[i], y[inx] - y[i]
            rows.append((tok, tid, g.agent_type.iat[0], t, v, (v - vb) / 0.5, w,
                         dx * math.cos(h1) + dy * math.sin(h1), -dx * math.sin(h1) + dy * math.cos(h1), i))
    if not rows:
        return None
    S = pd.DataFrame(rows, columns=["clip_token", "track_id", "agent_type", "t", "v", "a", "w", "dfwd", "dlat", "_i"])
    # 자차와 간격·박스 TTC (구간 시작 시각)
    sub = a.loc[S.groupby("track_id")._i.transform(lambda s: s).index.map(lambda j: j)] if False else None
    ai = a.set_index(["track_id", "frame"])
    rr = ai.loc[list(zip(S.track_id, S.t))].reset_index()
    gap, _, _, _ = RK.pair_geometry(rr, E)
    ttc = RK.ttc_box(rr, E, gap, np.arange(len(rr)))
    S["gap"], S["ttc"] = gap, ttc
    return S.drop(columns="_i")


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
    S = pd.concat(out, ignore_index=True)
    # 가장 최근 샘플(≤ t, 1 s 격자)의 P_joint·라벨·part
    b = pd.read_parquet(OUT / "bk.parquet")
    smp = pd.read_parquet("data/runs/surprise_v2/longtail/samples.parquet", columns=["sample_id", "clip_token", "track_id", "frame_idx"])
    b = b.merge(smp, on="sample_id")
    S["frame_idx"] = (S.t // 10) * 10
    S = S.merge(b[["clip_token", "track_id", "frame_idx", "sample_id", "label", "part", "log_name"] + [f"pj_{k}" for k in range(4)]],
                on=["clip_token", "track_id", "frame_idx"], how="inner")
    X = EV.design(S.v.to_numpy(), S.a.to_numpy(), S.w.to_numpy())
    Y = S[["dfwd", "dlat"]].to_numpy()
    S["s_t"] = np.nan; S["s_raw"] = np.nan
    thr = {}
    for ty in ["vehicle", "pedestrian"]:
        m = (S.agent_type == ty).to_numpy(); ms = m & (S.part == "select").to_numpy()
        M = EV.fit_motion(X[ms], Y[ms], S.label.to_numpy(int)[ms])
        Wm = S.loc[m, [f"pj_{k}" for k in range(4)]].to_numpy()
        # 초과 놀람: 밀도 기반 놀람은 분산 크기에 좌우되므로 모델이 기대한 놀람(엔트로피)을 뺀다 (decisions 2026-12-16)
        S.loc[m, "s_raw"] = EV.surprise_t(X[m], Y[m], Wm, M)
        S.loc[m, "s_t"] = S.loc[m, "s_raw"] - EV.entropy_t(X[m], Wm, M)
        q = S.loc[ms, "s_t"]
        thr[ty] = dict(med=q.median(), q75=q.quantile(.75), q95=q.quantile(.95))
    S["s_plus"] = np.maximum(0, S.s_t - S.agent_type.map({k: v["med"] for k, v in thr.items()}))
    S["exceed"] = S.s_t > S.agent_type.map({k: v["q95"] for k, v in thr.items()})
    S["respond"] = (S.ttc < 3.0) | (S.gap < 1.0)
    S = S.sort_values(["clip_token", "track_id", "t"]).reset_index(drop=True)
    q75 = S.agent_type.map({k: v["q75"] for k, v in thr.items()})
    prev_lo = S.groupby(["clip_token", "track_id"]).s_t.shift(1) < q75
    next_lo = S.groupby(["clip_token", "track_id"]).s_t.shift(-1) < q75
    S["noise"] = S.exceed & prev_lo & next_lo
    S.to_parquet(OUT / "segments.parquet", index=False)

    # 샘플별 창 W = (t0, t0+3 s] 의 구간 시작 t ∈ [t0, t0+25]
    tr = {k: g for k, g in S.groupby(["clip_token", "track_id"])}
    rows = []
    for r in b.itertuples(index=False):
        g = tr.get((r.clip_token, r.track_id))
        if g is None:
            continue
        w = g[(g.t >= r.frame_idx) & (g.t <= r.frame_idx + 25)]
        if not len(w):
            continue
        sp_ = w.s_plus.to_numpy()
        rec = dict(sample_id=r.sample_id, n_seg=len(w), S_tmax=w.s_t.max(), S_tsum=sp_.sum(), A=EV.abruptness(sp_),
                   exceed=bool(w.exceed.any()), noise_only=bool(w.exceed.any() and (w.exceed == w.noise).all()))
        resp = w[w.respond & (w.t > r.frame_idx)]
        hist = g[(g.t <= r.frame_idx)]
        if len(resp) and not (hist.respond.tail(1).any() if len(hist) else False):
            tr_ = int(resp.t.iloc[0])
            pre = g[(g.t >= tr_ - 30) & (g.t <= tr_) & g.exceed & ~g.noise]
            rec.update(respond_t=tr_, tau=(tr_ - int(pre.t.iloc[0])) / 10 if len(pre) else np.nan)
        rows.append(rec)
    T = pd.DataFrame(rows)
    T.to_parquet(OUT / "temporal.parquet", index=False)
    T = T.merge(b[["sample_id", "agent_type", "part", "V_L1", "V_L1_excess", "label"]], on="sample_id")
    from scipy.stats import spearmanr
    summ = []
    for ty, g in T[T.part == "check"].groupby("agent_type"):
        rsp = g[g.respond_t.notna()] if "respond_t" in g else g.iloc[:0]
        summ.append(dict(type=ty, n=len(g), seg_per_sample=g.n_seg.mean(), thr_q95=thr[ty]["q95"],
                         rho_Stmax_VL1=spearmanr(g.S_tmax, g.V_L1).statistic, rho_A_VL1=spearmanr(g.A, g.V_L1).statistic,
                         rho_A_Stsum=spearmanr(g.A, g.S_tsum).statistic, exceed_rate=g.exceed.mean(), noise_share=(g.noise_only.sum() / max(g.exceed.sum(), 1)),
                         n_respond=len(rsp), detected_before_respond=rsp.tau.notna().mean() if len(rsp) else np.nan,
                         tau_median=rsp.tau.median() if len(rsp) else np.nan, tau_q25=rsp.tau.quantile(.25) if len(rsp) else np.nan))
    summ = pd.DataFrame(summ); summ.to_csv(OUT / "p2_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(f"구간 {len(S)} · 샘플 {len(T)}"); print(summ.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
