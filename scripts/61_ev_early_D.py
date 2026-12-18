"""기대 위반 P4b: 사전 충돌 D 조기경보 (configs/expviol.yaml early_warning_D + decisions 2026-12-16 보완).

  python scripts/61_ev_early_D.py

유형별 로지스틱 사다리 (select 적합 → check 평가):
  M0 물리 = log1p(rel_w2), log1p(간격), min(TTC,10), 접근 속도
  M1 = M0 + 실시간 단서 H        M2 = M1 + 사전확률 엔트로피        M3 = M2 + D
목표: 기동 시작(유형 쿼리 중 하나 시작) / E1. 임계값 = select 음성 샘플 FPR 5·10%.
사건 재현율(사건 = 클립·트랙, 양성 샘플 중 하나라도 경보), 선행 시간, 샘플 AUC. H-D: FPR 5% 에서 M3 − M2 재현율 하한 > 0.
출력 data/runs/expviol/: early_D.csv, early_D_hd.csv
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

OUT = Path("data/runs/expviol")
VEH = ["sudden_stop", "hard_accel", "cut_in", "pull_out", "u_turn", "reverse", "hesitation", "lane_drift"]
PED = ["sudden_start", "run", "reversal", "path_entry"]
LADDER = {"M0 물리": ["phys_w", "phys_gap", "phys_ttc", "phys_close"]}
LADDER["M1 +단서 H"] = LADDER["M0 물리"] + ["on_cue_raw"]
LADDER["M2 +사전 엔트로피"] = LADDER["M1 +단서 H"] + ["H_prior"]
LADDER["M3 +D"] = LADDER["M2 +사전 엔트로피"] + ["D"]


def main():
    rng = np.random.default_rng(0)
    b = pd.read_parquet(OUT / "bk.parquet")
    q = pd.read_parquet(OUT / "queries.parquet")
    sm = pd.read_parquet("data/runs/surprise_v2/longtail/samples.parquet", columns=["sample_id", "clip_token", "track_id", "frame_idx", "on_cue_raw", "e1_obj"])
    rf = pd.read_parquet("data/runs/surprise_v2/risk/risk_feats.parquet", columns=["sample_id", "rel_w2", "gap2_now", "ttc2_now", "closing"])
    d = b.merge(q, on="sample_id", how="left").merge(sm, on="sample_id").merge(rf, on="sample_id", how="left")
    P = np.clip(d[[f"pn_{k}" for k in range(4)]].to_numpy(float), 1e-9, None)
    d["H_prior"] = -(P * np.log(P)).sum(1)
    d["phys_w"] = np.log1p(d.rel_w2.astype(float)); d["phys_gap"] = np.log1p(d.gap2_now.astype(float).clip(0, 200))
    d["phys_ttc"] = d.ttc2_now.astype(float).clip(0, 10).fillna(10); d["phys_close"] = d.closing.astype(float).fillna(0)
    feats = sorted({c for v in LADDER.values() for c in v})
    d[feats] = d[feats].replace([np.inf, -np.inf], np.nan)
    d = d.dropna(subset=feats)
    d["tgt_onset"] = 0
    for ty, qs in [("vehicle", VEH), ("pedestrian", PED)]:
        m = d.agent_type == ty
        d.loc[m, "tgt_onset"] = (d.loc[m, [f"q_{x}" for x in qs]].fillna(0).sum(1) > 0).astype(int)
    d["tgt_e1"] = d.e1_obj.fillna(0).astype(int)

    rows, hd = [], []
    for ty in ["vehicle", "pedestrian"]:
        g = d[d.agent_type == ty]
        sel, chk = g[g.part == "select"], g[g.part == "check"].copy()
        for tgt in ["tgt_onset", "tgt_e1"]:
            if chk[tgt].sum() < 10:
                continue
            ev = chk[chk[tgt] == 1].groupby(["clip_token", "track_id"])
            ev_ids = {k: h.index.to_numpy() for k, h in ev}
            onset = {k: (h.frame_idx.min() + h.frame_idx.max() + 30) / 2 for k, h in ev}
            logs = {k: h.log_name.iat[0] for k, h in ev}
            ulogs = sorted(set(logs.values())); li = np.array([ulogs.index(logs[k]) for k in ev_ids])
            det_all = {}
            for name, cols in LADDER.items():
                m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")).fit(sel[cols], sel[tgt])
                s_sel = m.decision_function(sel[cols]); s_chk = m.decision_function(chk[cols])
                chk[f"s_{name}"] = s_chk
                auc = roc_auc_score(chk[tgt], s_chk)
                for fpr in [0.05, 0.10]:
                    thr = np.quantile(s_sel[sel[tgt].to_numpy() == 0], 1 - fpr)
                    alarm = pd.Series(s_chk > thr, index=chk.index)
                    det, lead = [], []
                    for k, ids in ev_ids.items():
                        al = alarm.loc[ids]
                        det.append(al.any())
                        if al.any():
                            lead.append((onset[k] - chk.loc[ids[al.to_numpy()], "frame_idx"].min()) / 10)
                    det = np.array(det, float); det_all[(name, fpr)] = det
                    fpr_chk = alarm[chk[tgt] == 0].mean()
                    rows.append(dict(type=ty, target=tgt, model=name, fpr_target=fpr, fpr_check=fpr_chk, events=len(det), recall=det.mean(),
                                     lead_median=np.median(lead) if lead else np.nan, auc=auc))
            # H-D 부트스트랩 (사건의 로그 단위)
            for fpr in [0.05, 0.10]:
                a3, a2, a0 = det_all[("M3 +D", fpr)], det_all[("M2 +사전 엔트로피", fpr)], det_all[("M0 물리", fpr)]
                bs32, bs30 = [], []
                for _ in range(200):
                    w = np.bincount(rng.choice(len(ulogs), len(ulogs)), minlength=len(ulogs))[li].astype(float)
                    if w.sum() == 0:
                        continue
                    bs32.append(((a3 - a2) * w).sum() / w.sum()); bs30.append(((a3 - a0) * w).sum() / w.sum())
                hd.append(dict(type=ty, target=tgt, fpr=fpr, M3_minus_M2=(a3 - a2).mean(), lo=np.quantile(bs32, .025), hi=np.quantile(bs32, .975),
                               M3_minus_M0=(a3 - a0).mean(), lo0=np.quantile(bs30, .025), hi0=np.quantile(bs30, .975)))
    R, H = pd.DataFrame(rows), pd.DataFrame(hd)
    R.to_csv(OUT / "early_D.csv", index=False); H.to_csv(OUT / "early_D_hd.csv", index=False)
    pd.set_option("display.width", 250)
    print(R[R.fpr_target == 0.05].round(3).to_string(index=False))
    print("\n== H-D (FPR 5%·10%) ==\n" + H.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
