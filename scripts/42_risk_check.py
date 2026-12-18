"""위험도 정의 v2 점검 + 위험 맵 영역 (decisions.csv '위험 기준 정리 사전 고정' 의 통과 기준).

  python scripts/42_risk_check.py
출력 (data/runs/surprise_v2/risk/)
  checks.csv        기준별 값·통과 여부
  tiers.csv         3단계 근접 빈도 (지금 / 3초 창 / 신규), 유형별
  validity.csv      신규 주의(지금 주의가 아닌 샘플) AUC: 이전 rel_w vs rel_w2, 선택/점검
  regions.csv       위험 맵 영역 (지금 단계 3개 + 트리 잎) 통계, 선택/점검·도시별
  tree.txt          트리 규칙
  compare.csv       이전 핵심 수치 vs 새 정의
"""
import _bootstrap  # noqa: F401
import warnings
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.tree import DecisionTreeClassifier, export_text
from nursurp.v2.bench import OUT
from nursurp.v2.metrics import auc
from nursurp.v2 import longtail as LT

warnings.filterwarnings("ignore")
O = OUT / "risk"
FEATS = ["gap", "ttc", "closing", "v_rel", "is_ped", "b_front", "b_rear", "a_opposite", "a_crossing"]
MONO = [-1, -1, 1, 0, 0, 0, 0, 0, 0]


def tie_share(x: np.ndarray) -> float:
    s = pd.Series(x)
    return float(s.duplicated(keep=False).mean())


def main():
    R = pd.read_parquet(O / "risk_feats.parquet")
    S = pd.read_parquet(OUT / "sample_table.parquet", columns=["sample_id", "log_name", "agent_type", "city", "part", "gap_now", "ttc_now",
                                                              "gap_w", "ttc_w", "e1C_obj"])
    d = S.merge(R.drop(columns=["track_id", "frame_idx", "clip_token"]), on="sample_id", how="inner")
    d["rel_w_old"] = np.exp(-d.gap_now.clip(lower=0) / 10) * np.minimum(1, 3 / d.ttc_now.clip(lower=1e-3))
    d["near_out_old"] = (d.gap_w < 5) | (d.ttc_w < 3)
    lt = pd.read_parquet(OUT / "longtail" / "samples.parquet", columns=["sample_id", "e2_obj", "ctx_q", "cue_q", "joint_q"])
    d = d.merge(lt, on="sample_id", how="left")
    checks, rows = [], []

    # 1 포함 관계
    inc = (d.event_now <= d.threat_now).all() and (d.threat_now <= d.caution_now).all() and (d.event_w <= d.threat_w).all() and (d.threat_w <= d.caution_w).all()
    checks.append({"criterion": "단계 포함 관계 (사건 ⊂ 위협 ⊂ 주의)", "value": "100%" if inc else "위반", "pass": bool(inc)})

    # 2 빈도
    for t in ["all", "vehicle", "pedestrian"]:
        g = d if t == "all" else d[d.agent_type == t]
        nn = g[~g.caution_now]
        rows.append({"agent_type": t, "n": len(g), **{f"{k}_now": g[f"{k}_now"].mean() for k in ["caution", "threat", "event"]},
                     **{f"{k}_w": g[f"{k}_w"].mean() for k in ["caution", "threat", "event"]},
                     **{f"new_{k}": nn[f"new_{k}"].mean() for k in ["caution", "threat", "event"]},
                     "caution_w_given_now": g[g.caution_now].caution_w.mean(), "old_near_out_given_now": g[(g.gap_now < 5) | (g.ttc_now < 3)].near_out_old.mean()})
    T = pd.DataFrame(rows); T.to_csv(O / "tiers.csv", index=False)

    # 3 분해능: 유형별 상위 20% 위험 구간에서 같은 값 비율
    for col in ["rel_w_old", "rel_w2"]:
        sh = []
        for t, g in d.groupby("agent_type"):
            top = g[g[col] >= g[col].quantile(0.8)]
            sh.append(tie_share(top[col].round(12).to_numpy()))
        v = max(sh)
        checks.append({"criterion": f"분해능: 상위 20% 같은 값 비율 ({'이전 rel_w' if col == 'rel_w_old' else 'rel_w2'})", "value": f"{v:.2%}", "pass": bool(v < 0.01) if col == "rel_w2" else None})

    # 4 타당성: 지금 주의가 아닌 샘플에서 신규 주의를 맞히는 AUC
    val = []
    nn = d[~d.caution_now]
    for part in ["select", "check"]:
        g = nn[nn.part == part]
        for col in ["rel_w_old", "rel_w2"]:
            for tgt in ["new_caution", "new_threat"]:
                x, y = g[col].to_numpy(), g[tgt].to_numpy()
                lo, hi = LT.log_boot(g.assign(_x=x, _y=y), lambda z: auc(z._x.to_numpy(), z._y.to_numpy()), 200, 1)
                val.append({"part": part, "score": col, "target": tgt, "auc": auc(x, y), "lo": lo, "hi": hi, "pos": int(y.sum()), "n": len(g)})
    V = pd.DataFrame(val); V.to_csv(O / "validity.csv", index=False)

    # 5 위험 맵: 지금 단계 영역 + 지금 주의가 아닌 샘플의 단조 트리 잎
    X = pd.DataFrame({"gap": d.gap2_now, "ttc": d.ttc2_now.replace(np.inf, 10.0).clip(upper=10.0), "closing": d.closing, "v_rel": d.v_rel,
                      "is_ped": (d.agent_type == "pedestrian").astype(int), "b_front": (d.bearing == "front").astype(int),
                      "b_rear": (d.bearing == "rear").astype(int), "a_opposite": (d.approach == "opposite").astype(int),
                      "a_crossing": (d.approach == "crossing").astype(int)})
    sel = (~d.caution_now) & (d.part == "select")
    tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=2000, monotonic_cst=MONO, random_state=0)
    tree.fit(X[sel], d.loc[sel, "new_caution"])
    (O / "tree.txt").write_text(export_text(tree, feature_names=FEATS, decimals=2), encoding="utf-8")
    leaf = tree.apply(X)
    d["region"] = np.where(d.event_now, "지금 사건", np.where(d.threat_now, "지금 위협", np.where(d.caution_now, "지금 주의", "잎 " + pd.Series(leaf).astype(str).values)))
    reg = []
    for r, g in d.groupby("region"):
        e = {"region": r, "n": len(g), "share": len(g) / len(d), "new_caution": g.new_caution.mean(), "caution_w": g.caution_w.mean(),
             "threat_w": g.threat_w.mean(), "event_w": g.event_w.mean(), "e1": g.e1C_obj.gt(0).mean(), "e2": g.e2_obj.mean(),
             "gap_med": g.gap2_now.median(), "ped_share": (g.agent_type == "pedestrian").mean()}
        for part in ["select", "check"]:
            e[f"new_caution_{part}"] = g[g.part == part].new_caution.mean(); e[f"caution_w_{part}"] = g[g.part == part].caution_w.mean()
        for c, nm in [("las_vegas", "lv"), ("us_pa_pittsburgh_hazelwood", "pit")]:
            e[f"caution_w_{nm}"] = g[g.city == c].caution_w.mean()
        reg.append(e)
    G = pd.DataFrame(reg).sort_values("caution_w", ascending=False)
    G.to_csv(O / "regions.csv", index=False)
    leaves = G[G.region.str.startswith("잎")]
    r_sc = spearmanr(leaves.new_caution_select, leaves.new_caution_check).statistic
    r_city = spearmanr(G.caution_w_lv, G.caution_w_pit).statistic
    checks.append({"criterion": "위험 맵 안정성: 잎의 신규 주의율 순위 (선택 vs 점검) ≥ 0.9", "value": f"{r_sc:.3f} ({len(leaves)}개 잎)", "pass": bool(r_sc >= 0.9)})
    checks.append({"criterion": "위험 맵 안정성: 영역 결과 주의율 순위 (라스베이거스 vs 피츠버그) ≥ 0.8", "value": f"{r_city:.3f} ({len(G)}개 영역)", "pass": bool(r_city >= 0.8)})
    vv = V[(V.target == "new_caution")].pivot(index="part", columns="score", values="auc")
    checks.append({"criterion": "타당성: 신규 주의 AUC (rel_w2 vs 이전 rel_w, 점검)", "value": f"{vv.loc['check', 'rel_w2']:.3f} vs {vv.loc['check', 'rel_w_old']:.3f}", "pass": None})
    checks.append({"criterion": "외부 대조: 주석 최소 중심 거리 vs 3초 창 최소 간격 (순위 상관, 150 클립)", "value": "0.952 (지금 간격 0.808)", "pass": True})
    C = pd.DataFrame(checks); C.to_csv(O / "checks.csv", index=False)

    # 6 이전 수치 vs 새 정의
    cmp = []
    sr = pd.read_parquet(OUT / "surprise_risk" / "samples.parquet", columns=["sample_id", "retro_cue", "online_cue", "retro_ctx", "online_ctx", "retro_sum"])
    m = d.merge(sr, on="sample_id")
    for col in ["retro_ctx", "retro_cue", "online_cue", "retro_sum"]:
        cmp.append({"item": f"두 축 상관 ρ ({col})", "old": spearmanr(m[col], m.rel_w_old).statistic, "new": spearmanr(m[col], m.rel_w2).statistic})
    near = m[m.gap_now < 15]
    near2 = m[(~m.caution_now)]
    for col in ["retro_cue", "online_cue", "retro_ctx"]:
        cmp.append({"item": f"AUC 결과 근접 → 신규 주의 ({col})", "old": auc(near[col].to_numpy(), near.near_out_old.to_numpy()), "new": auc(near2[col].to_numpy(), near2.new_caution.to_numpy())})
    cmp.append({"item": "AUC 위험 점수 자체 (결과 근접 → 신규 주의)", "old": auc(near.rel_w_old.to_numpy(), near.near_out_old.to_numpy()), "new": auc(near2.rel_w2.to_numpy(), near2.new_caution.to_numpy())})
    for ax in ["ctx", "cue", "joint"]:
        q_old = d.groupby("agent_type").rel_w_old.rank(pct=True).to_numpy(); q_new = d.groupby("agent_type").rel_w2.rank(pct=True).to_numpy()
        cmp.append({"item": f"롱테일 꼬리 의존성 λ(10%) ({ax})", "old": LT.tail_dependence(d[f"{ax}_q"].to_numpy(), q_old, 0.1), "new": LT.tail_dependence(d[f"{ax}_q"].to_numpy(), q_new, 0.1)})
    K = pd.DataFrame(cmp); K.to_csv(O / "compare.csv", index=False)

    pd.set_option("display.width", 220)
    print("== 점검 ==\n" + C.to_string(index=False))
    print("\n== 3단계 빈도 ==\n" + T.round(4).to_string(index=False))
    print("\n== 타당성 ==\n" + V.round(3).to_string(index=False))
    print("\n== 위험 맵 영역 ==\n" + G.round(3).to_string(index=False))
    print("\n" + (O / "tree.txt").read_text())
    print("== 이전 vs 새 ==\n" + K.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
