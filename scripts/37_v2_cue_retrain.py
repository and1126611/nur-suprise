"""S8·S9: 상호작용(cue_int_*)·ego 조건(cue_ego_*) 특징으로 단서 모델 재학습 후 비교.

개발 세트(검토 풀 제외) 샘플만으로 4개 변형을 교차적합한다: base / s8 / s9 / s8s9.
평가: 단서 OOF NLL, 객체 AUC(엔트로피·NLL, × 가중 vs 가중치만), 클립 D1 짝 차이.

  python scripts/37_v2_cue_retrain.py            # 학습 + 평가
  python scripts/37_v2_cue_retrain.py --eval-only
출력: data/runs/surprise_v2/cue_retrain/{<variant>.parquet, nll.csv, auc.csv, auc_paired.csv, clip_paired.csv}
"""
import _bootstrap  # noqa: F401
import argparse, time, warnings
import numpy as np, pandas as pd
from nursurp.utils.cfg import load_config
from nursurp.crossfit import crossfit
from nursurp.cue.calibrate import per_sample_nll
from nursurp.v2.bench import OUT
from nursurp.v2 import formulas as F
from nursurp.v2.metrics import auc, bootstrap, diff_ci

warnings.filterwarnings("ignore")
D = OUT / "cue_retrain"
VARIANTS = {"base": ("cue_ego_", "cue_int_"), "s8": ("cue_ego_",), "s9": ("cue_int_",), "s8s9": ()}


def train():
    cfg = load_config("configs/default.yaml")
    dev = set(pd.read_csv(OUT / "dev_clips.csv").clip_token)
    s = pd.read_parquet("data/cache/samples/4b6d07f307/samples.parquet")
    s = s[s.clip_token.isin(dev) & (s.fold >= 0)]
    sf = pd.read_parquet(OUT / "clipfeat" / "sample_feats.parquet")
    new = [c for c in sf.columns if c.startswith(("cue_ego_", "cue_int_"))]
    s = s.drop(columns=[c for c in new if c in s]).merge(sf[["sample_id", *new]], on="sample_id", how="left")
    print(f"샘플 {len(s)}  새 특징 {len(new)}  결측 {s[new].isna().mean().max():.3f}")
    D.mkdir(parents=True, exist_ok=True)
    for v, drop in VARIANTS.items():
        t = time.time()
        x = s.drop(columns=[c for c in s.columns if c.startswith(drop)]) if drop else s
        _, cue, rep = crossfit(x, cfg, models=("cue",), verbose=False)
        cue.to_parquet(D / f"{v}.parquet")
        print(f"{v:5s} 특징 {sum(c.startswith('cue_') for c in x.columns):2d}  "
              + "  ".join(f"{at} NLL {r['nll_cue']:.4f} ECE {r['ece_cue']:.4f}" for at, r in rep.items())
              + f"  {time.time() - t:.0f}s")


def evaluate():
    v = load_config("configs/surprise_v2.yaml")["v2"]
    base = pd.read_parquet(OUT / "sample_table.parquet")
    base = F.attach_probs(base, pd.read_parquet("data/cache/prior/8ab09afbe7/prior_probs.parquet"),
                          pd.read_parquet("data/cache/cue/49464a1d72/cue_probs.parquet"))
    w = F.rel_weight(base, 10.0)
    near = (base["gap_now"] < 15).to_numpy()
    y_obj = base["e1C_obj"].fillna(0).to_numpy() > 0
    yl = base["label"].to_numpy(int); i = np.arange(len(base))
    sc, nll_rows = {"w_only": w}, []
    for var in VARIANTS:
        cu = pd.read_parquet(D / f"{var}.parquet")
        cu = cu[cu.model_fold >= 0].set_index("sample_id").reindex(base.sample_id)
        P = np.clip(cu[[f"p_{k}" for k in range(4)]].to_numpy(float), 1e-6, None); P /= P.sum(1, keepdims=True)
        nll = -np.log(P[i, yl]); ent = -(P * np.log(P)).sum(1)
        for at in ["vehicle", "pedestrian"]:
            m = (base.agent_type == at).to_numpy()
            nll_rows.append({"variant": var, "type": at, "nll": nll[m].mean()})
        base[f"nll_{var}"] = nll
        sc[f"ent_{var}"] = F.type_pct(base, ent); sc[f"ent_{var}×w"] = sc[f"ent_{var}"] * w
        sc[f"nll_{var}×w"] = F.type_pct(base, nll) * w
    N = pd.DataFrame(nll_rows); N.to_csv(D / "nll.csv", index=False)
    # 샘플 NLL 차이 (변형 − base), 로그 부트스트랩
    rng = np.random.default_rng(v["seed"])
    u, inv = np.unique(base.log_name.to_numpy(), return_inverse=True)
    rows = []
    for var in ["s8", "s9", "s8s9"]:
        for at in ["vehicle", "pedestrian"]:
            m = (base.agent_type == at).to_numpy()
            dlt = (base[f"nll_{var}"] - base["nll_base"]).to_numpy()[m]
            g = inv[m]; sums = np.bincount(g, dlt, len(u)); cnts = np.bincount(g, None, len(u))
            bs = [sums[k].sum() / cnts[k].sum() for k in (rng.integers(0, len(u), len(u)) for _ in range(1000))]
            rows.append({"variant": var, "type": at, "d_nll": dlt.mean(), "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5)})
    Nd = pd.DataFrame(rows); Nd.to_csv(D / "nll_diff.csv", index=False)

    # 객체 AUC + 짝 차이
    keys = list(sc); arows, prs = [], []
    for part in ["select", "check"]:
        for at in ["all", "vehicle", "pedestrian"]:
            m = near & (base["part"] == part).to_numpy() & ((base["agent_type"] == at).to_numpy() if at != "all" else True)
            y = y_obj[m]
            uu, ii = np.unique(base.loc[m, "log_name"].to_numpy(), return_inverse=True)
            mem = [np.flatnonzero(ii == k) for k in range(len(uu))]
            B = {k: [] for k in keys}
            for _ in range(500):
                idx = np.concatenate([mem[k] for k in rng.integers(0, len(uu), len(uu))])
                for k in keys:
                    B[k].append(auc(sc[k][m][idx], y[idx]))
            B = {k: np.array(b) for k, b in B.items()}
            for k in keys:
                arows.append({"part": part, "type": at, "score": k, "auc": auc(sc[k][m], y),
                              "lo": np.nanpercentile(B[k], 2.5), "hi": np.nanpercentile(B[k], 97.5)})
            pairs = [(f"ent_{x}×w", "w_only") for x in VARIANTS] + [(f"ent_{x}×w", "ent_base×w") for x in ["s8", "s9", "s8s9"]] \
                  + [(f"nll_{x}×w", "nll_base×w") for x in ["s8", "s9", "s8s9"]]
            for a, b in pairs:
                dd = B[a] - B[b]
                prs.append({"part": part, "type": at, "a": a, "b": b, "diff": auc(sc[a][m], y) - auc(sc[b][m], y),
                            "lo": np.nanpercentile(dd, 2.5), "hi": np.nanpercentile(dd, 97.5)})
    A = pd.DataFrame(arows); A.to_csv(D / "auc.csv", index=False)
    P = pd.DataFrame(prs); P.to_csv(D / "auc_paired.csv", index=False)

    # 클립 D1
    c = pd.read_parquet(OUT / "clip_table.parquet").set_index("clip_token")
    ck = ["w_only"] + [f"{p}_{x}×w" for x in VARIANTS for p in ("ent", "nll")]
    S = pd.DataFrame({k: F.clip_score(base, sc[k], "max") for k in ck}); c = c.join(S)
    for k in S.columns:
        c[k] = c[k].fillna(c[k].min())
    cl = []
    for part in ["select", "check"]:
        x = c[c.part == part].reset_index()
        r = bootstrap(x, ck, v["top_frac"], v["n_boot"], v["seed"])
        for a in ck[1:]:
            for b in ["w_only"] + ([a.split("_")[0] + "_base×w"] if "_base" not in a else []):
                e, lo, hi = diff_ci(r, a, b, "D1_lift")
                cl.append({"part": part, "a": a, "b": b, "diff": e, "lo": lo, "hi": hi})
    C = pd.DataFrame(cl); C.to_csv(D / "clip_paired.csv", index=False)

    f2 = lambda q: f"{q['diff']:+.3f} [{q.lo:+.2f},{q.hi:+.2f}]"
    print("단서 OOF NLL"); print(N.pivot(index="variant", columns="type", values="nll").round(4).to_string())
    Nd["v"] = Nd.apply(lambda q: f"{q.d_nll:+.4f} [{q.lo:+.4f},{q.hi:+.4f}]", axis=1)
    print("\nNLL 차이 (− base)"); print(Nd.pivot(index="variant", columns="type", values="v").to_string())
    A["v"] = A.apply(lambda q: f"{q.auc:.3f} [{q.lo:.2f},{q.hi:.2f}]", axis=1)
    print("\n객체 AUC (all)"); print(A[A.type == "all"].pivot(index="score", columns="part", values="v").to_string())
    P["v"] = P.apply(f2, axis=1)
    print("\n객체 AUC 짝 차이"); print(P.pivot_table(index=["a", "b"], columns=["part", "type"], values="v", aggfunc="first").to_string())
    C["v"] = C.apply(f2, axis=1)
    print("\n클립 D1 짝 차이"); print(C.pivot_table(index=["a", "b"], columns="part", values="v", aggfunc="first").to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--eval-only", action="store_true"); a = ap.parse_args()
    if not a.eval_only:
        train()
    evaluate()
