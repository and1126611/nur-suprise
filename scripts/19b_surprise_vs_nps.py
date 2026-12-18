"""사후 분석(판정에 쓰지 않음): 클립별 Surprise 와 V0(반응형) NPS 손실의 관계.
가중 학습 실험의 전제 'Surprise 가 높은 장면 = 플래너가 NPS 를 잃는 장면' 점검.

  python scripts/19b_surprise_vs_nps.py    # 19_clip_surprise_eval2.py 결과 필요
결과: 화면 출력, data/runs/miniloop_posthoc/{sv_corr,sv_top}.csv
"""
import sys, os, warnings; sys.path[:0] = [os.getcwd() + "/src"]; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from nursurp.sim.analysis import prepare
S = "data/runs/miniloop_posthoc"
cs = pd.read_parquet(sys.argv[1] if len(sys.argv) > 1 else f"{S}/clip_surprise.parquet")
print("clip errors:", cs["err"].notna().sum() if "err" in cs else 0)
cs = cs[cs["kind"].isin(["fut", "now"])]
cs["cue_ex"] = cs["nll_cue"] / cs["cue_thr"]          # 임계값 대비 (유형 보정)
cs["js_ex"] = cs["js"] / cs["js_thr"]
def agg(d, near_only):
    d = d[d["near"]] if near_only else d
    f, n = d[d.kind == "fut"], d[d.kind == "now"]
    sfx = "_near" if near_only else "_all"
    a = pd.DataFrame({
        "cue_max" + sfx: f.groupby("clip_dir").cue_ex.max(),
        "cue_n" + sfx: f.assign(x=f.cue_ex >= 1).groupby("clip_dir").x.sum(),
        "jsr_max" + sfx: f.groupby("clip_dir").js_ex.max(),
        "jsnow_max" + sfx: n.groupby("clip_dir").js_ex.max(),
    })
    return a
A = agg(cs, False).join(agg(cs, True), how="outer")
r = prepare(pd.read_parquet("data/runs/miniloop/results.parquet"))
v0 = r[(r.variant == "V0") & (r.agent_mode == "reactive") & ~r.excluded_offroad].set_index("clip_dir")
d = v0.join(A, how="left")
print("NPS 없는 클립:", int(d.nps_log_planning_score.isna().sum()), d.loc[d.nps_log_planning_score.isna(), "nps_error"].astype(str).value_counts().to_dict())
d = d[d.nps_log_planning_score.notna()]
for c in A.columns:
    d[c] = d[c].fillna(0.0)
L = {"NPS 손실": 1 - d.nps_log_planning_score,
     "충돌 관문 손실": 1 - d.nps_log_s_collision,
     "주행영역 0": (d.nps_log_s_driveable < 1).astype(float),
     "사람유사도 손실": 1 - d.nps_log_s_human,
     "진행 손실": 1 - d.nps_log_s_progress,
     "근접 사건(전체)": d.near_event.astype(float),
     "과실 충돌(동적)": d.collision_at_fault_dynamic.astype(float)}
print("clips", len(d), "| LV", (d.city == "las_vegas").sum(), "PIT", (d.city == "pittsburgh").sum())
print("clips with any near-path agent above cue thr:", (d.cue_n_near > 0).mean().round(3))
S_COLS = ["cue_max_near", "cue_max_all", "jsr_max_near", "jsnow_max_near", "jsnow_max_all"]
rng = np.random.default_rng(0)

def sp_ci(x, y, n=1000):
    x, y = np.asarray(x), np.asarray(y); rho = spearmanr(x, y).statistic
    b = []
    for _ in range(n):
        i = rng.integers(0, len(x), len(x)); b.append(spearmanr(x[i], y[i]).statistic)
    return rho, np.nanpercentile(b, 2.5), np.nanpercentile(b, 97.5)

print("\n== Spearman 상관 (Surprise 측정 × 손실), 95% CI")
rows = []
for sc in S_COLS:
    for ln, y in L.items():
        rho, lo, hi = sp_ci(d[sc], y)
        rows.append({"surprise": sc, "loss": ln, "rho": rho, "lo": lo, "hi": hi})
T = pd.DataFrame(rows)
print(T.pivot(index="loss", columns="surprise", values="rho").round(3).loc[list(L)].to_string())
print("\nCI (cue_max_near, jsnow_max_near):")
print(T[T.surprise.isin(["cue_max_near", "jsnow_max_near"])].round(3).to_string(index=False))

print("\n== 도시 안에서의 상관 (cue_max_near / jsnow_max_near × NPS 손실)")
for city, g in d.groupby("city"):
    for sc in ("cue_max_near", "jsnow_max_near"):
        rho, lo, hi = sp_ci(g[sc], 1 - g.nps_log_planning_score)
        print(city, sc, f"{rho:+.3f} [{lo:+.3f},{hi:+.3f}] n={len(g)}")

def top_share(sc, q, n=1000):
    """상위 q 비율 Surprise 클립이 차지하는 손실 몫 / q (=lift), 사건률 비교."""
    k = int(round(len(d) * q))
    out = []
    for ln, y in L.items():
        y = np.asarray(y, float); s = d[sc].to_numpy() + rng.random(len(d)) * 1e-9  # 동점 무작위
        def f(idx):
            ss, yy = s[idx], y[idx]; kk = int(round(len(idx) * q))
            top = np.argsort(-ss)[:kk]
            return yy[top].sum() / max(yy.sum(), 1e-12), yy[top].mean(), np.delete(yy, top).mean()
        sh, mt, mr = f(np.arange(len(d)))
        b = [f(rng.integers(0, len(d), len(d)))[0] / q for _ in range(n)]
        out.append({"surprise": sc, "top": f"{int(q*100)}%", "loss": ln, "share": sh, "lift": sh / q,
                    "lift_lo": np.percentile(b, 2.5), "lift_hi": np.percentile(b, 97.5),
                    "mean_top": mt, "mean_rest": mr})
    return out
rows = []
for sc in ("cue_max_near", "jsnow_max_near", "cue_max_all"):
    for q in (0.1, 0.2):
        rows += top_share(sc, q)
U = pd.DataFrame(rows)
print("\n== 상위 Surprise 클립의 손실 몫 (lift = 몫 / 상위 비율, 1 이면 무작위와 같음)")
print(U.round(3).to_string(index=False))
# 상위 클립이 전체 손실 몇 %를 설명 (NPS 손실, 상위 10/20)
print("\n== 분위수별 평균 NPS 손실 (cue_max_near 5분위)")
d["qbin"] = pd.qcut(d.cue_max_near.rank(method="first"), 5, labels=["Q1 낮음", "Q2", "Q3", "Q4", "Q5 높음"])
print(d.groupby("qbin")[["nps_log_planning_score", "nps_log_s_collision", "nps_log_s_human", "nps_log_s_progress"]].mean().round(3).assign(
    da0=d.groupby("qbin").apply(lambda g: (g.nps_log_s_driveable < 1).mean()).round(3),
    near_event=d.groupby("qbin").near_event.mean().round(3)).to_string())
print("\n== 클립 손실의 '원인 분해': 전체 NPS 손실 중 상위 20% cue 클립 몫 =", round(U[(U.surprise=='cue_max_near')&(U.top=='20%')&(U.loss=='NPS 손실')].share.iloc[0], 3))
T.to_csv(f"{S}/sv_corr.csv", index=False); U.to_csv(f"{S}/sv_top.csv", index=False)

print("\n== 견고성")
nn = cs[(cs.kind == "fut") & cs.near].groupby("clip_dir").size()
d["n_near"] = nn.reindex(d.index).fillna(0)
print("근처 객체 없는 클립(점수 0으로 채움):", int((d.n_near == 0).sum()))
g = d[d.n_near > 0]
for sc in ("cue_max_near", "jsnow_max_near"):
    rho, lo, hi = sp_ci(g[sc], 1 - g.nps_log_planning_score)
    print("근처 객체 있는 클립만", sc, f"{rho:+.3f} [{lo:+.3f},{hi:+.3f}] n={len(g)}")
print("근처 객체 수 × NPS 손실:", round(spearmanr(d.n_near, 1 - d.nps_log_planning_score).statistic, 3),
      "| 근처 객체 수 × cue_max_near:", round(spearmanr(d.n_near, d.cue_max_near).statistic, 3))
d["nbin"] = pd.qcut(d.n_near.rank(method="first"), 4, labels=False)
for b, gb in d.groupby("nbin"):
    print(f"객체 수 4분위 {b} (n_near {int(gb.n_near.min())}-{int(gb.n_near.max())}):",
          f"rho(cue_max_near, NPS 손실) {spearmanr(gb.cue_max_near, 1-gb.nps_log_planning_score).statistic:+.3f}",
          f"| 상위20% vs 나머지 NPS 손실 {np.mean((1-gb.nps_log_planning_score)[gb.cue_max_near>=gb.cue_max_near.quantile(.8)]):.3f} / {np.mean((1-gb.nps_log_planning_score)[gb.cue_max_near<gb.cue_max_near.quantile(.8)]):.3f}")
print("target_clip(미니 폐루프 대상) NPS 손실:", (1-d.nps_log_planning_score).groupby(d.target_clip).mean().round(3).to_dict(), d.target_clip.value_counts().to_dict())
