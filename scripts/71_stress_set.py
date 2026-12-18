"""용도 전환 c1 — 평가·스트레스 테스트 세트 (reports/repurpose_plan.md 3절, decisions.csv 2026-12-17 사전 고정).

  python scripts/71_stress_set.py

결합 순위(max(V_L1 초과, CTRV 잔차) 유형 안 순위) 상위 5% 를 개발 점검 부분과 eval3 에서 같은 정의로 뽑아
풀·쿼리·잡음·근접·점수를 붙인 세트와 슬라이스, 기준 성적표(새 학습 없음), 클립 목록을 만든다.
출력 data/runs/expviol/stress_set/
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("data/runs/expviol/stress_set")
B = 0.05
VEH_Q = ["sudden_stop", "hard_accel", "cut_in", "pull_out", "u_turn", "reverse", "hesitation", "lane_drift"]
PED_Q = ["sudden_start", "run", "reversal", "path_entry"]
LAB = {"vehicle": ["STOP", "KEEP", "TURN_L", "TURN_R"], "pedestrian": ["STOP", "KEEP", "TURN", "CROSS_START"]}


def load_dev():
    b = pd.read_parquet("data/runs/expviol/bk.parquet", columns=["sample_id", "agent_type", "label", "part", "log_name", "city", "V_L1", "V_L1_excess"] + [f"pj_{k}" for k in range(4)])
    q = pd.read_parquet("data/runs/expviol/queries.parquet")
    tg = pd.read_parquet("data/runs/surprise_v2/srw/targets.parquet", columns=["sample_id", "fut_dx", "fut_dy", "fde_cv", "fde_ctrv"])
    rf = pd.read_parquet("data/runs/surprise_v2/risk/risk_feats.parquet", columns=["sample_id", "gap2_now", "ttc2_now"])
    s = pd.read_parquet("data/cache/samples/4b6d07f307/samples.parquet",
                        columns=["sample_id", "clip_token", "track_id", "frame_idx", "hist_valid_frac", "fut_valid_frac", "cue_v0", "ctx_v_zone", "ctx_p_zone"])
    lf = pd.read_parquet("data/runs/expviol/lane/lane_feats.parquet", columns=["sample_id", "ln_no_lane"])
    cl = pd.read_parquet("data/runs/expviol/mined/clusters_b05.parquet")
    d = (b.merge(q, on="sample_id", how="left").merge(tg, on="sample_id", how="left").merge(rf, on="sample_id", how="left")
         .merge(s, on="sample_id").merge(lf, on="sample_id", how="left").merge(cl, on="sample_id", how="left"))
    d = d[d.part == "check"].reset_index(drop=True)
    disp = np.hypot(d.fut_dx, d.fut_dy)
    d["noise_jump"] = disp > 2 * 3 * np.maximum(d.cue_v0, 1) + 10
    d["noise_offmap"] = (d.agent_type == "vehicle") & ((d.ln_no_lane == 1) | (d.ctx_v_zone == "off_lane"))
    d["source"] = "dev_check"
    return d


def load_eval3():
    e = pd.read_parquet("data/runs/eval3/eval3_samples.parquet")
    e["noise_jump"] = False                       # eval3 표에는 미래 변위가 없어 계산 불가 (README 에 명시)
    e["noise_offmap"] = (e.agent_type == "vehicle") & (e.ctx_v_zone == "off_lane")   # 차로 매칭 특징 없음 → off_lane 만
    e["cluster"] = np.nan
    e["city"] = "las_vegas"
    e["source"] = "eval3"
    return e


def annotate(d, base_rate):
    qc = [f"q_{x}" for x in VEH_Q + PED_Q]
    for c in qc:
        if c not in d:
            d[c] = 0
    d[qc] = d[qc].fillna(0)
    d["near"] = ((d.gap2_now.astype(float) < 10) | (d.ttc2_now.astype(float) < 5)).astype(int)
    d["noise_gap"] = (d.hist_valid_frac < 1) | (d.fut_valid_frac < 1)
    d["noise"] = d[["noise_gap", "noise_jump", "noise_offmap"]].any(axis=1)
    d["zone"] = np.where(d.agent_type == "vehicle", d.ctx_v_zone, d.ctx_p_zone)
    d["label_name"] = [LAB[t][int(y)] for t, y in zip(d.agent_type, d.label)]
    main = []
    for r in d[["agent_type"] + qc].itertuples(index=False):
        ty = r[0]; qs = VEH_Q if ty == "vehicle" else PED_Q
        hits = [x for x in qs if getattr(r, f"q_{x}") == 1]
        main.append(min(hits, key=lambda x: base_rate[(ty, x)]) if hits else "쿼리 없음")
    d["main_query"] = main
    P = d[[f"pj_{k}" for k in range(4)]].to_numpy(float)
    d["pred_ok"] = (P.argmax(1) == d.label.to_numpy(int)).astype(int)
    return d


def select(d, rng):
    d = d.copy()
    for c in ["in_stress", "in_random", "in_prop", "in_res"]:
        d[c] = False
    d["rank_prop"] = np.nan; d["rank_res"] = np.nan
    for ty, g in d.groupby("agent_type"):
        n = int(round(B * len(g)))
        rp = g.V_L1_excess.rank(pct=True).to_numpy(); rr = g.fde_ctrv.rank(pct=True).fillna(0).to_numpy()
        idx = g.index.to_numpy()
        d.loc[idx, "rank_prop"] = rp; d.loc[idx, "rank_res"] = rr
        for col, sc in [("in_prop", rp), ("in_res", rr + 1e-12 * rp), ("in_stress", np.maximum(rp, rr) + 1e-9 * rp), ("in_random", rng.random(len(g)))]:
            d.loc[idx[np.argsort(-sc)[:n]], col] = True
    d["pool"] = np.select([d.in_prop & d.in_res, d.in_prop & ~d.in_res, ~d.in_prop & d.in_res], ["둘 다", "제안만", "잔차만"], "")
    return d


COLS = ["sample_id", "source", "clip_token", "log_name", "track_id", "frame_idx", "agent_type", "label", "label_name", "pool", "main_query",
        "noise", "noise_gap", "noise_jump", "noise_offmap", "near", "zone", "city", "V_L1", "V_L1_excess", "fde_cv", "fde_ctrv", "rank_prop", "rank_res",
        "pred_ok", "cluster"] + [f"q_{x}" for x in VEH_Q + PED_Q]


def scorecard(d, src):
    rows = []
    for ty, g in d.groupby("agent_type"):
        for name, m in [("스트레스 (전체)", g.in_stress), ("스트레스 (깨끗)", g.in_stress & ~g.noise), ("무작위 (같은 크기)", g.in_random), ("바탕 (전체)", pd.Series(True, index=g.index))]:
            h = g[m]
            rows.append(dict(source=src, type=ty, set=name, n=len(h), fde_cv=h.fde_cv.mean(), fde_ctrv=h.fde_ctrv.mean(),
                             nll_joint=h.V_L1.mean(), acc_joint=h.pred_ok.mean(), noise=h.noise.mean(), near=h.near.mean()))
    return pd.DataFrame(rows)


def slices(d, src):
    rows = []
    s = d[d.in_stress & ~d.noise]
    for ty, g in s.groupby("agent_type"):
        for dim in ["main_query", "pool", "label_name"]:
            for v, h in g.groupby(dim):
                rows.append(dict(source=src, type=ty, dim=dim, value=v, n=len(h), small=len(h) < 20, fde_ctrv=h.fde_ctrv.mean(),
                                 nll_joint=h.V_L1.mean(), acc_joint=h.pred_ok.mean(), near=h.near.mean()))
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dev = load_dev()
    base_rate = {}
    for ty, qs in [("vehicle", VEH_Q), ("pedestrian", PED_Q)]:
        g = dev[dev.agent_type == ty]
        for x in qs:
            base_rate[(ty, x)] = float(g[f"q_{x}"].fillna(0).mean()) + 1e-9
    dev = select(annotate(dev, base_rate), np.random.default_rng(0))
    e3 = select(annotate(load_eval3(), base_rate), np.random.default_rng(0))
    for d, name in [(dev, "dev_stress"), (e3, "eval3_stress")]:
        d.loc[d.in_stress, COLS].to_parquet(OUT / f"{name}.parquet", index=False)
    SC = pd.concat([scorecard(dev, "dev_check"), scorecard(e3, "eval3")]); SC.to_csv(OUT / "scorecard.csv", index=False)
    SL = pd.concat([slices(dev, "dev_check"), slices(e3, "eval3")]); SL.to_csv(OUT / "slices.csv", index=False)
    CL = pd.concat([d[d.in_stress].groupby(["source", "clip_token", "log_name"]).agg(n_stress=("sample_id", "size"), n_clean=("noise", lambda x: int((~x).sum())),
                                                                                    n_vehicle=("agent_type", lambda x: int((x == "vehicle").sum())),
                                                                                    n_ped=("agent_type", lambda x: int((x == "pedestrian").sum()))).reset_index() for d in (dev, e3)])
    CL.to_csv(OUT / "clips.csv", index=False)
    pd.set_option("display.width", 220)
    print(SC.round(3).to_string(index=False))
    print(SL[SL.dim == "main_query"].round(3).to_string(index=False))
    print("클립:", CL.groupby("source").agg(clips=("clip_token", "size"), samples=("n_stress", "sum"), clean=("n_clean", "sum")).to_dict())


if __name__ == "__main__":
    main()
