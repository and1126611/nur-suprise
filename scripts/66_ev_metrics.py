"""기대 위반 축 — 대시보드용 기술 지표 (사후 보고, 새 가설 아님).

1) 행동 분류: 사전확률 · 단서 · 결합 모델의 정확도, 균형 정확도, macro-F1, NLL, ECE (개발 세트 점검 부분, eval3는 결합만)
2) 혼동 행렬: 결합 모델 argmax vs 실제 행동 (개발 세트 점검 부분 · eval3)
3) 보정 곡선: 결합 모델 최대 확률 10구간의 평균 확신도 vs 실제 정확도
4) 탐지 혼동 행렬: eval3에서 점수 상위 5%(유형 안)를 '양성'으로 했을 때 숨긴 범주 샘플과의 TP/FP/FN/TN

  python scripts/66_ev_metrics.py
출력 data/runs/expviol/: metrics_cls.csv, confusion.csv, calib.csv, detect_confusion.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nursurp.labels.classes import CLASSES  # noqa: E402

OUT = Path("data/runs/expviol")
HID = {"vehicle": ["reverse", "sudden_stop", "hard_accel"], "pedestrian": ["path_entry"]}
METHODS = {"proposed": "V_L1_excess", "residual_ctrv": "fde_ctrv", "maxrank_ctrv": "maxrank_fde_ctrv"}


def cls_metrics(P, y, k):
    P = np.clip(P[:, :k], 1e-12, 1)
    P = P / P.sum(1, keepdims=True)
    pred = P.argmax(1)
    acc = float((pred == y).mean())
    rec = [float((pred[y == c] == c).mean()) for c in range(k) if (y == c).any()]
    f1 = []
    for c in range(k):
        tp = ((pred == c) & (y == c)).sum(); fp = ((pred == c) & (y != c)).sum(); fn = ((pred != c) & (y == c)).sum()
        f1.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
    conf = P.max(1)
    bins = np.minimum((conf * 10).astype(int), 9)
    ece = sum(abs(conf[bins == b].mean() - (pred[bins == b] == y[bins == b]).mean()) * (bins == b).mean() for b in range(10) if (bins == b).any())
    nll = float(-np.log(P[np.arange(len(y)), y]).mean())
    base = float(np.bincount(y, minlength=k).max() / len(y))
    return dict(accuracy=acc, balanced_accuracy=float(np.mean(rec)), macro_f1=float(np.mean(f1)), nll=nll, ece=float(ece), majority_baseline=base, n=len(y)), pred, conf


def main():
    rows, conf_rows, cal_rows, det_rows = [], [], [], []
    bk = pd.read_parquet(OUT / "bk.parquet")
    cue = pd.read_parquet("data/cache/cue/49464a1d72/cue_probs.parquet", columns=["sample_id", "p_0", "p_1", "p_2", "p_3"])
    dev = bk[bk.part == "check"].merge(cue, on="sample_id", how="left")
    e3 = pd.read_parquet("data/runs/eval3/eval3_samples.parquet")
    sets = [("개발 세트 (점검 부분)", dev, {"사전확률": "pn_", "단서": "p_", "결합": "pj_"}),
            ("eval3", e3, {"결합": "pj_"})]
    for dname, d, models in sets:
        for ty, g in d.groupby("agent_type"):
            k = len(CLASSES[ty]); y = g.label.to_numpy().astype(int)
            for mname, pre in models.items():
                cols = [f"{pre}{i}" for i in range(4)]
                if g[cols[0]].isna().any():
                    g2 = g.dropna(subset=cols[:k]); yy = g2.label.to_numpy().astype(int); P = g2[cols].fillna(0).to_numpy()
                else:
                    yy, P = y, g[cols].fillna(0).to_numpy()
                m, pred, conf = cls_metrics(P, yy, k)
                rows.append(dict(dataset=dname, type=ty, model=mname, **m))
                if mname == "결합":
                    cm = pd.crosstab(pd.Series(yy, name="true"), pd.Series(pred, name="pred")).reindex(index=range(k), columns=range(k), fill_value=0)
                    for t in range(k):
                        for p in range(k):
                            conf_rows.append(dict(dataset=dname, type=ty, true=CLASSES[ty][t], pred=CLASSES[ty][p], n=int(cm.iat[t, p]),
                                                  row_share=float(cm.iat[t, p] / max(1, cm.iloc[t].sum()))))
                    bins = np.minimum((conf * 10).astype(int), 9)
                    for b in range(10):
                        mk = bins == b
                        if mk.sum() >= 30:
                            cal_rows.append(dict(dataset=dname, type=ty, bin=b, confidence=float(conf[mk].mean()), accuracy=float((pred[mk] == yy[mk]).mean()), n=int(mk.sum())))
    # 탐지 혼동 행렬 (eval3, 샘플 단위)
    for ty, g in e3.groupby("agent_type"):
        actual = (g[[f"q_{q}" for q in HID[ty]]].fillna(0).sum(1) > 0).to_numpy()
        for mname, col in METHODS.items():
            flag = (g[col].rank(pct=True, method="first") > 0.95).to_numpy()
            tp = int((flag & actual).sum()); fp = int((flag & ~actual).sum()); fn = int((~flag & actual).sum()); tn = int((~flag & ~actual).sum())
            det_rows.append(dict(type=ty, method=mname, TP=tp, FP=fp, FN=fn, TN=tn, precision=tp / max(1, tp + fp), recall=tp / max(1, tp + fn),
                                 accuracy=(tp + tn) / len(g), base_rate=float(actual.mean()), n=len(g)))
    pd.DataFrame(rows).to_csv(OUT / "metrics_cls.csv", index=False)
    pd.DataFrame(conf_rows).to_csv(OUT / "confusion.csv", index=False)
    pd.DataFrame(cal_rows).to_csv(OUT / "calib.csv", index=False)
    pd.DataFrame(det_rows).to_csv(OUT / "detect_confusion.csv", index=False)
    pd.set_option("display.width", 220)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(pd.DataFrame(det_rows).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
