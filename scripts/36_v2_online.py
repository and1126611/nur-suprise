"""S1 실시간판 + S11: 미래를 보지 않는 Surprise 점수가 근접도 이상으로 E1 사건을 예측하는가.

점수 (모두 t0 시점의 OOF 확률만 사용):
  ent      : H(P_cue)                      단서 예측의 불확실성
  unc      : 1 − max P_cue
  risk     : Σ c_k · P_cue(k)              기대 위험 (c = S4 위험 비용 표)
  dir      : Σ c_k · (P_cue(k) − P_prior(k))  S11 방향성: 동작이 맥락보다 위험한 쪽을 예상
  js       : v1 JS (참고)
객체 단위: t0 에 ego 15 m 안 샘플 → 3초 안에 그 객체가 E1 사건을 일으키는가 (AUC, 로그 부트스트랩 짝 차이)
클립 단위: 점수 × 관련성 가중(σ 10 m) 최댓값의 D1, 가중치만과 짝 차이

  python scripts/36_v2_online.py
"""
import _bootstrap  # noqa: F401
import warnings
import numpy as np, pandas as pd
from nursurp.utils.cfg import load_config
from nursurp.v2.bench import OUT
from nursurp.v2 import formulas as F
from nursurp.v2.metrics import auc, bootstrap, diff_ci

warnings.filterwarnings("ignore")


def online_scores(d):
    Pc, Pp = F._P(d, "pc"), F._P(d, "pp")
    C = np.array([F.RISK_COST[t] for t in d["agent_type"]])
    return {"ent": -(Pc * np.log(Pc)).sum(1), "unc": 1 - Pc.max(1), "risk": (C * Pc).sum(1),
            "dir": (C * (Pc - Pp)).sum(1), "js": d["js"].to_numpy(float)}


def main():
    v = load_config("configs/surprise_v2.yaml")["v2"]
    d = pd.read_parquet(OUT / "sample_table.parquet")
    d = F.attach_probs(d, pd.read_parquet("data/cache/prior/8ab09afbe7/prior_probs.parquet"),
                       pd.read_parquet("data/cache/cue/49464a1d72/cue_probs.parquet"))
    w = F.rel_weight(d, 10.0)
    raw = online_scores(d)
    sc = {k: F.type_pct(d, x) for k, x in raw.items()}
    sc.update({f"{k}×w": sc[k] * w for k in list(raw)})
    sc["w_only"] = w; sc["gap"] = -d["gap_now"].to_numpy(float)
    keys = list(sc)

    # 객체 단위 AUC + 짝 차이
    near = (d["gap_now"] < 15).to_numpy()
    rng = np.random.default_rng(v["seed"])
    rows, prs = [], []
    for part in ["select", "check"]:
        for at in ["all", "vehicle", "pedestrian"]:
            m = near & (d["part"] == part).to_numpy() & ((d["agent_type"] == at).to_numpy() if at != "all" else True)
            y = d.loc[m, "e1C_obj"].fillna(0).to_numpy() > 0
            u, inv = np.unique(d.loc[m, "log_name"].to_numpy(), return_inverse=True)
            mem = [np.flatnonzero(inv == i) for i in range(len(u))]
            B = {k: [] for k in keys}
            for _ in range(500):
                idx = np.concatenate([mem[i] for i in rng.integers(0, len(u), len(u))])
                for k in keys:
                    B[k].append(auc(sc[k][m][idx], y[idx]))
            B = {k: np.array(b) for k, b in B.items()}
            for k in keys:
                rows.append({"part": part, "type": at, "n": int(m.sum()), "pos": int(y.sum()), "score": k,
                             "auc": auc(sc[k][m], y), "lo": np.nanpercentile(B[k], 2.5), "hi": np.nanpercentile(B[k], 97.5)})
            for a in ["ent", "unc", "risk", "dir", "js"]:
                for a2, b2 in [(f"{a}×w", "w_only"), (a, "gap")]:
                    dd = B[a2] - B[b2]
                    prs.append({"part": part, "type": at, "a": a2, "b": b2, "diff": auc(sc[a2][m], y) - auc(sc[b2][m], y),
                                "lo": np.nanpercentile(dd, 2.5), "hi": np.nanpercentile(dd, 97.5)})
    A = pd.DataFrame(rows); A.to_csv(OUT / "online_auc.csv", index=False)
    P = pd.DataFrame(prs); P.to_csv(OUT / "online_auc_paired.csv", index=False)

    # 클립 단위 D1: 점수×가중 vs 가중치만
    c = pd.read_parquet(OUT / "clip_table.parquet").set_index("clip_token")
    S = pd.DataFrame({k: F.clip_score(d, sc[k], "max") for k in ["w_only"] + [f"{a}×w" for a in raw]})
    c = c.join(S)
    for k in S.columns:
        c[k] = c[k].fillna(c[k].min())
    cl = []
    for part in ["select", "check"]:
        x = c[c.part == part].reset_index()
        r = bootstrap(x, list(S.columns), v["top_frac"], v["n_boot"], v["seed"])
        for a in raw:
            e, lo, hi = diff_ci(r, f"{a}×w", "w_only", "D1_lift")
            cl.append({"part": part, "a": f"{a}×w", "b": "w_only", "metric": "D1_lift", "diff": e, "lo": lo, "hi": hi})
    Cdf = pd.DataFrame(cl); Cdf.to_csv(OUT / "online_clip_paired.csv", index=False)

    fmt = lambda q, k="auc": f"{q[k]:.3f} [{q.lo:.2f},{q.hi:.2f}]"
    A["v"] = A.apply(fmt, axis=1)
    print(A[A.type == "all"].pivot_table(index="score", columns="part", values="v", aggfunc="first").to_string())
    P["v"] = P.apply(lambda q: f"{q['diff']:+.3f} [{q.lo:+.2f},{q.hi:+.2f}]", axis=1)
    print("\n객체 AUC 짝 차이"); print(P.pivot_table(index=["a", "b"], columns=["part", "type"], values="v", aggfunc="first").to_string())
    Cdf["v"] = Cdf.apply(lambda q: f"{q['diff']:+.3f} [{q.lo:+.2f},{q.hi:+.2f}]", axis=1)
    print("\n클립 D1 짝 차이 (− 가중치만)"); print(Cdf.pivot_table(index="a", columns="part", values="v", aggfunc="first").to_string())


if __name__ == "__main__":
    main()
