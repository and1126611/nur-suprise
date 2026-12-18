"""Surprise 와 위험도를 두 축으로 따로 계산하고, Surprise 두 항의 모든 조합별로 위험도와의 관계를 본다 (탐색).

  python scripts/38_surprise_risk.py [--n-boot 300]

정의: src/nursurp/v2/surprise_risk.py, 파라미터: configs/surprise_v2.yaml v2.surprise_risk (결과 보기 전 고정).
대상: 개발 세트 샘플 (블라인드 검토 풀 제외, sample_table.parquet).
출력 (data/runs/surprise_v2/surprise_risk/)
  samples.parquet   샘플마다 Surprise 두 항 원값·조합 7종·2×2 칸 (사후/실시간) + 위험도
  combo_risk.csv    조합 × 유형: 위험도와의 Spearman (독립성), ego 근처 객체의 결과 위험(near_out)·E1 AUC [95% 구간]
  cell_risk.csv     2×2 칸 × 유형: 표본 수·비율, 위험도(지금 높음·결과 근접·E1 비율, 최소 간격 중앙값)
  cell_risk_city.csv  같은 표를 도시별로
  axis_map.csv      조합 × 유형: Surprise 높음/낮음 × 지금 위험 높음/낮음 네 칸의 수와 결과 위험
"""
import _bootstrap  # noqa: F401
import argparse
import warnings
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from nursurp.utils.cfg import load_config
from nursurp.v2.bench import OUT
from nursurp.v2 import formulas as F
from nursurp.v2 import surprise_risk as SR
from nursurp.v2.metrics import auc

warnings.filterwarnings("ignore")
TYPES = ["all", "vehicle", "pedestrian"]


def _sub(d, t):
    return d if t == "all" else d[d.agent_type == t]


def _boot_auc(x, y, logs, n_boot, rng):
    ul, inv = np.unique(logs, return_inverse=True)
    idx = [np.flatnonzero(inv == i) for i in range(len(ul))]
    out = []
    for _ in range(n_boot):
        pick = np.concatenate([idx[i] for i in rng.integers(0, len(ul), len(ul))])
        out.append(auc(x[pick], y[pick]))
    return np.nanpercentile(out, [2.5, 97.5])


def combo_risk(S, p, n_boot, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for mode in ["retro", "online"]:
        for combo in SR.COMBOS:
            col = f"{mode}_{combo}"
            for t in TYPES:
                d = _sub(S, t)
                d = d[d[col].notna()]
                near = d[d.gap_now < p["near_m"]]
                r = {"mode": mode, "combo": combo, "agent_type": t, "n": len(d), "n_near": len(near),
                     "rho_rel_w": spearmanr(d[col], d.rel_w).statistic,
                     "rho_neg_gap_now": spearmanr(d[col], -d.gap_now).statistic}
                for y in ["near_out", "e1_obj"]:
                    yy = near[y].to_numpy()
                    x = near[col].to_numpy()
                    r[f"auc_{y}"] = auc(x, yy)
                    r[f"auc_{y}_lo"], r[f"auc_{y}_hi"] = _boot_auc(x, yy, near.log_name.to_numpy(), n_boot, rng)
                    r[f"n_{y}"] = int(yy.sum())
                rows.append(r)
    # 기준: 위험도 자체 (rel_w) 로 고른 AUC
    for t in TYPES:
        near = _sub(S, t)
        near = near[near.gap_now < p["near_m"]]
        r = {"mode": "risk", "combo": "rel_w", "agent_type": t, "n": len(_sub(S, t)), "n_near": len(near),
             "rho_rel_w": 1.0, "rho_neg_gap_now": spearmanr(_sub(S, t).rel_w, -_sub(S, t).gap_now).statistic}
        for y in ["near_out", "e1_obj"]:
            yy, x = near[y].to_numpy(), near.rel_w.to_numpy()
            r[f"auc_{y}"] = auc(x, yy)
            r[f"auc_{y}_lo"], r[f"auc_{y}_hi"] = _boot_auc(x, yy, near.log_name.to_numpy(), n_boot, rng)
            r[f"n_{y}"] = int(yy.sum())
        rows.append(r)
    return pd.DataFrame(rows)


def _cell_table(S, by):
    rows = []
    for mode in ["retro", "online"]:
        col = f"{mode}_cell"
        d = S[S[col].notna()]
        tots = d.groupby(by).size()
        for key, g in d.groupby(by + [col]):
            tot = tots.loc[key[:-1] if len(by) > 1 else key[0]]
            rows.append({"mode": mode, **dict(zip(by, key[:-1])), "cell": key[-1], "n": len(g),
                         "share": len(g) / tot, "risk_now_high": g.risk_now_high.mean(),
                         "near_out": g.near_out.mean(), "e1_obj": g.e1_obj.mean(),
                         "gap_w_median": g.gap_w.clip(upper=200).median(), "rel_w_mean": g.rel_w.mean()})
    out = pd.DataFrame(rows)
    out["cell"] = pd.Categorical(out["cell"], SR.CELLS)
    return out.sort_values(["mode", *by, "cell"]).reset_index(drop=True)


def axis_map(S, q):
    rows = []
    for mode in ["retro", "online"]:
        for combo in SR.COMBOS:
            col = f"{mode}_{combo}"
            d = S[S[col].notna()]
            hi_s = d.groupby("agent_type")[col].rank(pct=True) >= q
            for t in TYPES:
                m = np.ones(len(d), bool) if t == "all" else (d.agent_type == t).to_numpy()
                for s in [True, False]:
                    for r in [True, False]:
                        g = d[m & (hi_s.to_numpy() == s) & (d.risk_now_high.to_numpy() == r)]
                        rows.append({"mode": mode, "combo": combo, "agent_type": t,
                                     "surprise": "높음" if s else "낮음", "risk_now": "높음" if r else "낮음",
                                     "n": len(g), "share": len(g) / max(m.sum(), 1),
                                     "near_out": g.near_out.mean() if len(g) else np.nan,
                                     "e1_obj": g.e1_obj.mean() if len(g) else np.nan})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=None)
    a = ap.parse_args()
    v = load_config("configs/surprise_v2.yaml")["v2"]
    p = v["surprise_risk"]
    nb = a.n_boot or p["n_boot"]
    d = pd.read_parquet(OUT / "sample_table.parquet")
    d = F.attach_probs(d, pd.read_parquet("data/cache/prior/8ab09afbe7/prior_probs.parquet"),
                       pd.read_parquet("data/cache/cue/49464a1d72/cue_probs.parquet"))
    assert d["pc_0"].notna().all() and d["pp_0"].notna().all()
    S = SR.build(d, p)
    o = OUT / "surprise_risk"
    o.mkdir(parents=True, exist_ok=True)
    S.to_parquet(o / "samples.parquet", index=False)
    print(f"샘플 {len(S)} (차량 {(S.agent_type == 'vehicle').sum()}, 보행자 {(S.agent_type == 'pedestrian').sum()}), "
          f"ego {p['near_m']} m 안 {(S.gap_now < p['near_m']).sum()}")

    cr = combo_risk(S, p, nb, v["seed"])
    cr.to_csv(o / "combo_risk.csv", index=False)
    ct = _cell_table(S, ["agent_type"])
    ct.to_csv(o / "cell_risk.csv", index=False)
    _cell_table(S, ["agent_type", "city"]).to_csv(o / "cell_risk_city.csv", index=False)
    am = axis_map(S, p["cell_q"])
    am.to_csv(o / "axis_map.csv", index=False)

    pd.set_option("display.width", 220)
    f = lambda x: f"{x:.3f}"
    show = cr.assign(**{c: cr[c].map(f) for c in cr.columns if c.startswith(("rho", "auc"))})
    show["AUC 결과근접"] = show.auc_near_out + " [" + show.auc_near_out_lo + ", " + show.auc_near_out_hi + "]"
    show["AUC E1"] = show.auc_e1_obj + " [" + show.auc_e1_obj_lo + ", " + show.auc_e1_obj_hi + "]"
    print("\n== 조합 × 위험도 (ρ: 전체 샘플, AUC: ego 근처 샘플) ==")
    print(show[["mode", "combo", "agent_type", "rho_rel_w", "AUC 결과근접", "AUC E1"]].to_string(index=False))
    print("\n== 2×2 칸 × 위험도 ==")
    print(ct.round(3).to_string(index=False))
    print("\n== Surprise(sum) 높음/낮음 × 지금 위험 높음/낮음 ==")
    print(am[am.combo == "sum"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
