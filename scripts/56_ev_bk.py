"""기대 위반 P1: 단서 사용 점검(관문 1, H0)과 L2 배신 지수 B_k (configs/expviol.yaml).

  python scripts/56_ev_bk.py [--workers 6] [--smoke]

유형 × fold(5) × 단서 그룹 부분집합(32) 마다 단서·결합 모델을 재적합(학습 = 같은 유형의 다른 fold, 개발 세트만) →
샘플별 s(S) = −log P_joint^S(y) → Shapley B_k. 판정 통계는 check 부분, 로그 부트스트랩.
출력 data/runs/expviol/: bk.parquet, h0.csv, subset_nll.csv, sanity.csv
"""
from __future__ import annotations

import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nursurp.v2 import expviol as EV  # noqa: E402

OUT = Path("data/runs/expviol")
G = {}


def load():
    cfg = yaml.safe_load(open("configs/expviol.yaml"))
    d = pd.read_parquet("data/runs/surprise_v2/longtail/samples.parquet",
                        columns=["sample_id", "log_name", "agent_type", "label", "part", "city", "joint_raw", "ctx_raw", "on_ctx_raw"])
    pr = pd.read_parquet("data/cache/prior/8ab09afbe7/prior_probs.parquet")
    pr = pr[pr.model_fold >= 0][["sample_id"] + [f"p_{k}" for k in range(4)]].rename(columns={f"p_{k}": f"pp_{k}" for k in range(4)})
    cu = pd.read_parquet("data/cache/cue/49464a1d72/cue_probs.parquet")
    cu = cu[cu.model_fold >= 0][["sample_id", "model_fold"]]
    cf = pd.read_parquet("data/cache/samples/4b6d07f307/cue_features.parquet")
    d = d.merge(pr, on="sample_id").merge(cu, on="sample_id").merge(cf, on="sample_id")
    groups = {g: [c for c in cols if c in d.columns] for g, cols in cfg["cue_groups"].items()}
    return d, groups


def init():
    G["d"], G["groups"] = load()


def task(args):
    ty, fold, S = args
    d, groups = G["d"], G["groups"]
    g = d[d.agent_type == ty]
    tr, te = g[g.model_fold != fold], g[g.model_fold == fold]
    lp = lambda x: np.log(np.clip(x[[f"pp_{k}" for k in range(4)]].to_numpy(float), 1e-6, None))
    cols = [c for s in S for c in groups[s]]
    cols = [c for c in cols if g[c].nunique(dropna=True) > 1]
    P = EV.joint_proba(lp(tr), tr.label.to_numpy(int), lp(te), tr[cols] if cols else None, te[cols] if cols else None)
    return ty, fold, S, te.sample_id.to_numpy(), EV.nll(P, te.label.to_numpy(int)), (P if len(S) in (0, len(groups)) else None)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=6); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    d, groups = load()
    gl = list(groups)
    subs = EV.subsets(gl)
    tasks = [(ty, f, S) for ty in ["vehicle", "pedestrian"] for f in sorted(d.model_fold.unique()) for S in subs]
    if a.smoke:
        tasks = [t for t in tasks if t[1] == 0 and len(t[2]) in (0, 1, len(gl))][:4]
    print(f"샘플 {len(d)} · 그룹 {gl} · 작업 {len(tasks)}", flush=True)
    t0 = time.time(); res = []
    with Pool(a.workers, initializer=init) as p:
        for i, r in enumerate(p.imap_unordered(task, tasks), 1):
            res.append(r)
            if i % 20 == 0 or i == len(tasks):
                print(f"  {i}/{len(tasks)} · {time.time() - t0:.0f}s", flush=True)
    if a.smoke:
        for ty, f, S, ids, s, _ in res:
            print(ty, f, S, round(float(s.mean()), 4))
        return

    # 샘플별 s(S) 정렬
    rows = []
    s_by = {}
    Pfull, Pnull = {}, {}
    for ty, f, S, ids, s, P in res:
        s_by.setdefault(S, []).append(pd.Series(s, index=ids))
        if P is not None:
            (Pfull if len(S) == len(gl) else Pnull).setdefault(ty, []).append(pd.DataFrame(P, index=ids, columns=[f"p{k}" for k in range(4)]))
    key = lambda S: "+".join(S) or "_"
    s_df = pd.DataFrame({key(S): pd.concat(v) for S, v in s_by.items()})
    dd = d.set_index("sample_id").loc[s_df.index]
    sh = EV.shapley({S: s_df[key(S)].to_numpy() for S in subs}, gl)
    pf = pd.concat([pd.concat(v) for v in Pfull.values()]).loc[s_df.index].to_numpy()
    pn = pd.concat([pd.concat(v) for v in Pnull.values()]).loc[s_df.index].to_numpy()
    out = pd.DataFrame({"sample_id": s_df.index, "agent_type": dd.agent_type.to_numpy(), "label": dd.label.to_numpy(), "part": dd.part.to_numpy(),
                        "log_name": dd.log_name.to_numpy(), "city": dd.city.to_numpy(),
                        "V_L0": s_df[key(())].to_numpy(), "V_L1": s_df[key(tuple(gl))].to_numpy(),
                        "D": EV.kl(pf, pn), "D_ref": dd.on_ctx_raw.to_numpy(), "joint_raw_ref": dd.joint_raw.to_numpy(), "ctx_raw_ref": dd.ctx_raw.to_numpy(),
                        **{f"B_{g}": sh[g] for g in gl}})
    for k in range(4):
        out[f"pj_{k}"], out[f"pn_{k}"] = pf[:, k], pn[:, k]
    sel = out[out.part == "select"].groupby(["agent_type", "label"]).V_L1.mean().rename("cls_mean").reset_index()
    out = out.merge(sel, on=["agent_type", "label"], how="left")
    out["V_L1_excess"] = out.V_L1 - out.cls_mean
    out["B_max"] = out[[f"B_{g}" for g in gl]].max(1)
    out["B_argmax"] = out[[f"B_{g}" for g in gl]].idxmax(1).str[2:]
    out.to_parquet(OUT / "bk.parquet", index=False)

    # H0: 점검 부분 그룹 기여 = 평균 NLL 감소 몫 = −mean B_k, 로그 부트스트랩
    rng = np.random.default_rng(0)
    h0, sub = [], []
    for ty, g in out[out.part == "check"].groupby("agent_type"):
        logs = g.log_name.unique(); li = g.log_name.map({l: i for i, l in enumerate(logs)}).to_numpy()
        V = -g[[f"B_{x}" for x in gl]].to_numpy()
        boots = []
        for _ in range(200):
            w = np.bincount(rng.choice(len(logs), len(logs)), minlength=len(logs))[li].astype(float)
            boots.append((V * w[:, None]).sum(0) / w.sum())
        boots = np.array(boots)
        for j, x in enumerate(gl):
            h0.append(dict(type=ty, group=x, contrib=V[:, j].mean(), lo=np.quantile(boots[:, j], .025), hi=np.quantile(boots[:, j], .975),
                           share=V[:, j].mean() / V.sum(1).mean(), betray_frac=(g[f"B_{x}"] > 0).mean()))
        for S in subs:
            sub.append(dict(type=ty, subset="+".join(S) or "∅(사전만)", k=len(S), nll=s_df.loc[g.sample_id, key(S)].mean()))
    h0 = pd.DataFrame(h0)
    h0["pass_group"] = h0.lo > 0
    h0.to_csv(OUT / "h0.csv", index=False); pd.DataFrame(sub).to_csv(OUT / "subset_nll.csv", index=False)
    from scipy.stats import spearmanr
    san = [dict(type=ty, rho_V_L1_vs_joint_raw=spearmanr(g.V_L1, g.joint_raw_ref).statistic, rho_V_L0_vs_ctx_raw=spearmanr(g.V_L0, g.ctx_raw_ref).statistic,
                rho_D_vs_on_ctx_raw=spearmanr(g.D, g.D_ref).statistic, mean_V_L0=g.V_L0.mean(), mean_V_L1=g.V_L1.mean()) for ty, g in out[out.part == "check"].groupby("agent_type")]
    pd.DataFrame(san).to_csv(OUT / "sanity.csv", index=False)
    pd.set_option("display.width", 220)
    print("\n== H0 단서 그룹 기여 (점검, nats/샘플) ==\n" + h0.round(4).to_string(index=False))
    print("\n관문 1:", {ty: bool(g.pass_group.any()) for ty, g in h0.groupby("type")})
    print("\n== 재적합 점검 ==\n" + pd.DataFrame(san).round(3).to_string(index=False))
    print(f"\n총 {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
