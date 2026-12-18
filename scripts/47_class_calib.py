"""영역 맵 선행 실험 B: 클래스별 보정 점검 (개발 세트, 기준은 decisions.csv 2026-12-16 사전 고정).

  python scripts/47_class_calib.py

출력 data/runs/surprise_v2/regionmap/: calib_class.csv (유형·모델·클래스별 ECE·기울기·재현율, 보정 전후),
  calib_nll.csv (보정 전후 점검 NLL), tail_mix.csv (단서 상위 5% 클래스 구성, 사후/실시간, 보정 전후), calib_decision.csv
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nursurp.labels.classes import CLASSES  # noqa: E402
from nursurp.v2 import calib as CB  # noqa: E402
from nursurp.v2 import formulas as F  # noqa: E402
from nursurp.v2.bench import OUT  # noqa: E402

warnings.filterwarnings("ignore")
O = OUT / "regionmap"
MODELS = {"맥락 사전": "pp", "단서": "pc", "결합": "pj"}


def P_(g, pre):
    P = np.clip(g[[f"{pre}_{k}" for k in range(4)]].to_numpy(float), 1e-6, None)
    return P / P.sum(1, keepdims=True)


def main():
    O.mkdir(parents=True, exist_ok=True)
    d = pd.read_parquet(OUT / "sample_table.parquet")
    d = F.attach_probs(d, pd.read_parquet("data/cache/prior/8ab09afbe7/prior_probs.parquet"), pd.read_parquet("data/cache/cue/49464a1d72/cue_probs.parquet"))
    d = d.merge(pd.read_parquet(OUT / "longtail/joint_oof.parquet"), on="sample_id").merge(
        pd.read_parquet(OUT / "longtail/samples.parquet")[["sample_id", "part"]].rename(columns={"part": "split"}), on="sample_id")
    rows, nrows, mix = [], [], []
    for ty in ["vehicle", "pedestrian"]:
        g = d[d.agent_type == ty]
        S, C = g[g.split == "select"], g[g.split == "check"]
        yS, yC = S.label.astype(int).to_numpy(), C.label.astype(int).to_numpy()
        names = CLASSES[ty]
        for mn, pre in MODELS.items():
            PS, PC = P_(S, pre), P_(C, pre)
            vs = CB.VectorScaling().fit(PS, yS)
            QC = vs.transform(PC)
            nrows.append({"type": ty, "model": mn, "nll_raw": CB.nll(PC, yC), "nll_cal": CB.nll(QC, yC),
                          "rel_gain": 1 - CB.nll(QC, yC) / CB.nll(PC, yC), "scale": np.round(vs.w[:4], 3).tolist()})
            for ver, P in [("원래", PC), ("보정", QC)]:
                yh = P.argmax(1)
                for k, nm in enumerate(names):
                    rows.append({"type": ty, "model": mn, "version": ver, "class": nm, "share": (yC == k).mean(),
                                 "mean_p": P[:, k].mean(), "ece": CB.ece_ovr(P, yC, k), "slope": CB.calib_slope(P, yC, k),
                                 "recall": ((yh == k) & (yC == k)).sum() / max((yC == k).sum(), 1),
                                 "precision": ((yh == k) & (yC == k)).sum() / max((yh == k).sum(), 1)})
            if pre == "pc":   # 단서 항 롱테일 구성 (점검 부분)
                for ver, P in [("원래", PC), ("보정", QC)]:
                    retro = -np.log(P[np.arange(len(yC)), yC])
                    online = -(P * np.log(P)).sum(1)
                    for term, s in [("사후 −log P_cue(y)", retro), ("실시간 H(P_cue)", online)]:
                        top = s >= np.quantile(s, 0.95)
                        miss = P.argmax(1) != yC
                        for k, nm in enumerate(names):
                            mix.append({"type": ty, "version": ver, "term": term, "class": nm, "share_all": (yC == k).mean(),
                                        "share_tail": (yC[top] == k).mean(), "lift": (yC[top] == k).mean() / max((yC == k).mean(), 1e-9),
                                        "tail_missed": miss[top].mean()})
    R, N, M = pd.DataFrame(rows), pd.DataFrame(nrows), pd.DataFrame(mix)
    R.to_csv(O / "calib_class.csv", index=False); N.to_csv(O / "calib_nll.csv", index=False); M.to_csv(O / "tail_mix.csv", index=False)
    raw = R[R.version == "원래"]
    raw = raw.assign(flag=(raw.ece > 0.02) | (raw.slope < 0.8) | (raw.slope > 1.25))
    dec = []
    for (ty, mn), g in raw.groupby(["type", "model"]):
        gain = N[(N.type == ty) & (N.model == mn)].rel_gain.iloc[0]
        dec.append({"type": ty, "model": mn, "flagged": ",".join(g[g.flag]["class"]) or "-", "nll_gain": gain,
                    "use_calibrated": bool(g.flag.any() and gain >= 0.005)})
    D = pd.DataFrame(dec); D.to_csv(O / "calib_decision.csv", index=False)
    pd.set_option("display.width", 250)
    print(raw.round(4).to_string(index=False)); print(); print(N.round(4).to_string(index=False)); print()
    print(M[M.version == "원래"].round(3).to_string(index=False)); print(); print(D.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
