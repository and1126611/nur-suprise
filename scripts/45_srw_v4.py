"""SRW V4 하위 효과: 예측 헤드 가중치(w)로 간단한 궤적 예측기를 다시 학습해 효과 확인 (개발 세트, 탐색).

  python scripts/45_srw_v4.py [--n-boot 300]

- 가중치는 선택(select) 부분에서만 적합한 예측 헤드로 만든다 (점검 부분 누설 방지). 상한 5, 평균 1.
- 예측기: 유형별 능형 회귀(2차 다항, 과거 운동 특징 h_* → 3초 변위 fut_dx, fut_dy). 선택 부분에서 학습, 점검 부분에서 평가.
- 'high' = Surprise 롱테일(맥락·단서·결합 어느 축이든 ≥0.95) & 위험 R1~R4.
- 판정 (사전 고정, 설계 문서 4절): high 에서 오차 차이(가중−무가중) 구간 < 0, 전체 오차 증가 ≤ +2%.
출력: data/runs/surprise_v2/srw/v4.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nursurp.utils.cfg import load_config  # noqa: E402
from nursurp.v2 import srw as W  # noqa: E402

O = Path("data/runs/surprise_v2/srw")
FEATS = ["h_v", "h_v_past", "h_acc", "h_yawrate", "h_moving"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=300)
    a = ap.parse_args()
    p = load_config("configs/surprise_v2.yaml")["v2"]["srw"]
    d = pd.read_parquet(O / "data.parquet")
    t = pd.read_parquet(O / "targets.parquet")[["sample_id"] + FEATS + ["fut_dx", "fut_dy"]]
    d = d.merge(t, on="sample_id", how="inner")
    d = d[d.fde_cv.notna() & d[FEATS + ["fut_dx", "fut_dy"]].notna().all(1)].reset_index(drop=True)
    al = pd.read_csv(O / "alpha.csv").query("head == 'predict' and chosen").alpha.iloc[0]
    S = d[d.part == "select"]
    des, m = W.fit_head(S, "fde_cv", "gamma", al, p["model"]["interaction_scale"])
    w = W.sample_weights(S, W.predict(des, m, S), "conditional", p["weights"]["cap"])
    S = S.assign(w=w)
    C = d[d.part == "check"].copy()
    hi_mask = (C[["ctx_q", "cue_q", "joint_q"]].max(1) >= 0.95) & C.risk.isin(["R1", "R2", "R3", "R4"])
    C["high"] = hi_mask
    for kind in ["u", "w"]:
        C[f"err_{kind}"] = np.nan
    for ty, g in S.groupby("type"):
        cm = C.type == ty
        for kind in ["u", "w"]:
            mdl = make_pipeline(StandardScaler(), PolynomialFeatures(2), Ridge(alpha=1.0))
            mdl.fit(g[FEATS], g[["fut_dx", "fut_dy"]], ridge__sample_weight=None if kind == "u" else g.w.to_numpy())
            pr = mdl.predict(C.loc[cm, FEATS])
            C.loc[cm, f"err_{kind}"] = np.hypot(pr[:, 0] - C.loc[cm, "fut_dx"], pr[:, 1] - C.loc[cm, "fut_dy"])
    C["diff"] = C.err_w - C.err_u
    rng = np.random.default_rng(0)
    logs = C.log_name.unique()
    idx = {lg: np.flatnonzero(C.log_name.to_numpy() == lg) for lg in logs}
    rows = []
    for scope in ["전체", "high", "high·차량", "high·보행자", "나머지"]:
        if scope == "전체":
            mk = np.ones(len(C), bool)
        elif scope == "나머지":
            mk = ~C.high.to_numpy()
        elif scope == "high":
            mk = C.high.to_numpy()
        else:
            mk = C.high.to_numpy() & (C.type == ("vehicle" if "차량" in scope else "pedestrian")).to_numpy()
        dd, eu = C["diff"].to_numpy() * mk, C.err_u.to_numpy() * mk
        B = []
        for _ in range(a.n_boot):
            pk = np.concatenate([idx[lg] for lg in rng.choice(logs, len(logs))])
            n = mk[pk].sum()
            B.append((dd[pk].sum() / max(n, 1), dd[pk].sum() / max(eu[pk].sum(), 1e-9)))
        B = np.array(B)
        n = mk.sum()
        rows.append({"scope": scope, "n": int(n), "err_u": eu.sum() / n, "err_w": (C.err_w.to_numpy() * mk).sum() / n,
                     "diff": dd.sum() / n, "lo": np.quantile(B[:, 0], 0.025), "hi": np.quantile(B[:, 0], 0.975),
                     "rel": dd.sum() / eu.sum(), "rel_lo": np.quantile(B[:, 1], 0.025), "rel_hi": np.quantile(B[:, 1], 0.975)})
    r = pd.DataFrame(rows)
    r.to_csv(O / "v4.csv", index=False)
    lim = p["v4"]["max_overall_increase"]
    hi_r, all_r = r.set_index("scope").loc["high"], r.set_index("scope").loc["전체"]
    passed = bool(hi_r.hi < 0 and all_r.rel <= lim)
    print(r.round(4).to_string(index=False))
    print(f"가중치 범위 {w.min():.2f}~{w.max():.2f}, 점검 high {int(hi_r.n)}개")
    print(f"V4 {'통과' if passed else '불통과'}: high 차이 구간 [{hi_r.lo:.4f}, {hi_r.hi:.4f}] (<0 필요), 전체 증가 {all_r.rel:+.3%} (≤{lim:.0%})")


if __name__ == "__main__":
    main()
