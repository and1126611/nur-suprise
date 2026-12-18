"""영역 맵 M1: 항별 영역 맵 (개발 세트, 기준은 decisions.csv 2026-12-16 'M1 세부 사전 고정').

  python scripts/50_regionmap_m1.py [--n-boot 100]

출력 data/runs/surprise_v2/regionmap/:
  m1_verdict.csv   유형·맵·방법별 R²(점검), V-a(ARI·비율 차), V-b(통과 쌍 비율), 선택 여부
  m1_sep.csv       인접 영역 쌍 분리도
  m1_regions.csv   선택된 방법의 영역 요약 (개발 전체, 선택 부분 적합 모델 배정)
  m1_rules.csv     영역 규칙
  m1_assign.parquet 샘플별 영역(모든 방법), 맥락 칸 키, 희귀 층, 서명 원 특징
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nursurp.context.features import CTX_COLS  # noqa: E402
from nursurp.utils.cfg import load_config  # noqa: E402
from nursurp.v2 import regionmap as RM  # noqa: E402
from nursurp.v2.bench import OUT  # noqa: E402

warnings.filterwarnings("ignore")
O = OUT / "regionmap"
MAPS = {  # 맵 이름: (점수 열, 항, 용도)
    "맥락·실시간": ("on_ctx_raw", "맥락", "주"),
    "단서·실시간": ("on_cue_raw", "단서", "주"),
    "맥락·사후": ("ctx_raw", "맥락", "설명"),
    "단서·사후(초과)": ("cue_excess", "단서", "설명"),
}
SIG = ["cue_v0", "cue_yaw_rate_05", "cue_a_long"]


def load(p):
    lt = pd.read_parquet(OUT / "longtail/samples.parquet")[["sample_id", "agent_type", "label", "part", "city", "log_name",
                                                           "ctx_raw", "cue_raw", "on_ctx_raw", "on_cue_raw"]]
    sm = pd.read_parquet(p["samples"])
    fe = pd.read_csv(p["features"])
    cols = sorted(set(fe[~fe.exclude].feature))
    d = lt.merge(sm[["sample_id"] + cols], on="sample_id")
    mu = d[d.part == "select"].groupby(["agent_type", "label"]).cue_raw.mean()
    d["cue_excess"] = d.cue_raw - [mu[(a, l)] for a, l in zip(d.agent_type, d.label)]
    d["cell"] = ""
    for ty in ["vehicle", "pedestrian"]:
        m = d.agent_type == ty
        d.loc[m, "cell"] = d.loc[m, [f"ctx_{c}" for c in CTX_COLS[ty]]].astype(str).agg("|".join, axis=1)
    cnt = d[d.part == "select"].groupby(["agent_type", "cell"]).size().to_dict()
    n = np.array([cnt.get((a, c), 0) for a, c in zip(d.agent_type, d.cell)])
    d["rarity"] = np.select([n >= 500, n >= 20], ["흔함", "희소"], "매우 희소")
    return d, fe


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n-boot", type=int, default=100); a = ap.parse_args()
    p = load_config("configs/surprise_v2.yaml")["v2"]["regionmap"]
    tp = p["tree"]
    d, fe = load(p)
    print("개발 샘플", len(d), flush=True)
    ver, seps, summ, rules = [], [], [], []
    assign = d[["sample_id", "agent_type", "cell", "rarity"] + SIG].copy()
    for ty in ["vehicle", "pedestrian"]:
        g = d[d.agent_type == ty]
        S, C = g[g.part == "select"], g[g.part == "check"]
        for mp, (sc, term, use) in MAPS.items():
            feats = fe[(fe.type == ty) & (fe.term == term) & ~fe.exclude]
            cat = feats[feats.kind == "범주"].feature.tolist() if term == "맥락" else []
            num = feats.feature.tolist() if term == "단서" else []
            enc = RM.Encoder(cat, num).fit(g)
            XS, XC, XA = enc.transform(S), enc.transform(C), enc.transform(g)
            sS, sC = S[sc].to_numpy(float), C[sc].to_numpy(float)
            res = {}
            for meth, make in {"트리": lambda: RM.TreeRegions(tp["max_leaves"], tp["min_leaf"], tp["max_depth"]),
                               "분위6": lambda: RM.QuantileRegions(6), "군집6": lambda: RM.ClusterRegions(6)}.items():
                t0 = time.time()
                mS = make().fit(XS, sS, enc.names); mC = make().fit(XC, sC, enc.names)
                rC_S, rC_C = RM.assign(mS, XC, sC), RM.assign(mC, XC, sC)
                rS = RM.assign(mS, XS, sS)
                ari, sdiff = RM.stability(rC_S, rC_C, rS)
                sep = RM.separation(sC, rC_S, C.log_name.to_numpy(), n_boot=a.n_boot)
                frac = float((sep.lo > 0).mean()) if len(sep) else np.nan
                va, vb = bool(ari >= 0.6 and sdiff <= 0.2), bool(frac >= 0.8)
                res[meth] = (mS, va and vb, RM.r2(sC, rC_S))
                ver.append({"type": ty, "map": mp, "use": use, "method": meth, "n_regions": int(len(np.unique(rS))), "r2_check": RM.r2(sC, rC_S),
                            "ari": ari, "share_diff": sdiff, "Va": va, "sep_pass_frac": frac, "Vb": vb, "minutes": (time.time() - t0) / 60})
                seps.append(sep.assign(type=ty, map=mp, method=meth))
                assign.loc[g.index, f"{mp}|{meth}"] = RM.assign(mS, XA, g[sc].to_numpy(float))
                print(ty, mp, meth, f"R² {ver[-1]['r2_check']:.3f} ARI {ari:.2f} 비율차 {sdiff:.2f} V-b {frac:.2f}", flush=True)
            ok = [m for m in res if res[m][1]]
            chosen = "트리" if "트리" in ok else (max(ok, key=lambda m: res[m][2]) if ok else max(res, key=lambda m: res[m][2]))
            for v in ver:
                if v["type"] == ty and v["map"] == mp:
                    v["chosen"] = v["method"] == chosen
            col = f"{mp}|{chosen}"
            tail_thr = np.quantile(sS, 0.95)
            sm = RM.region_summary(g.assign(_r=assign.loc[g.index, col].to_numpy()), sc, "_r", tail_thr)
            summ.append(sm.assign(type=ty, map=mp, use=use, method=chosen))
            for r, txt in res[chosen][0].rules().items():
                rules.append({"type": ty, "map": mp, "method": chosen, "region": r, "rule": txt})
    O.mkdir(parents=True, exist_ok=True)
    V = pd.DataFrame(ver); V.to_csv(O / "m1_verdict.csv", index=False)
    pd.concat(seps).to_csv(O / "m1_sep.csv", index=False)
    pd.concat(summ).to_csv(O / "m1_regions.csv", index=False)
    pd.DataFrame(rules).to_csv(O / "m1_rules.csv", index=False)
    assign.to_parquet(O / "m1_assign.parquet", index=False)
    pd.set_option("display.width", 250)
    print(V.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
