"""5단계 보조: '예측 넓히기' 플래너 변형 설계 (train 개발 세트만, validation 미사용).

  python scripts/14_widen_dev.py --run widen_dev [--folds 0 1] [--set planning.widen_dev.p_min=0.1 ...]
개발 세트 = 학습 fold k 의 train 클립. fold k 를 뺀 학습 fold 로 적합한 모델(= crossfit 의 fold k 모델과
같은 코드·seed)로 key frame Surprise 와 p_cue 를 계산하므로 개발 클립은 표본 밖이다.
변형
  base           기준 플래너
  sur_cue        12 단계의 여유 규칙 (비교용)
  widen_<s>      s 기준으로 표시된 객체에 다중 가설 궤적 추가 (s = cue / prior)
  rand_widen_<s> 같은 수·같은 유형을 무작위로 표시하고 가설 추가 (대조)
  widen_all      모든 객체에 가설 추가 (무차별 조심의 상한)
  oracle_widen   실제로 나중에 예상 밖으로 움직인 객체(대상)를 표시하고 가설 추가. 미래를 쓰는 진단용 상한이며
                 플래너 후보가 아니다 (표시가 완벽할 때 이 반응 방식으로 얻을 수 있는 이득).
  wpass_<s>      widen_<s> + 표시 객체·가설 옆을 지날 때 서행 (rand_wpass_<s>, wpass_all, oracle_wpass 도)
  oracle_true    대상 객체의 실제 미래 궤적을 플래너에 준다 (진단용: 표시·예측이 완벽할 때 이 플래너의 상한).
지표: NPS 세부 점수 + 상호작용 지표(13 과 같은 대상 정의).
"""
import _bootstrap  # noqa: F401

import numpy as np
import pandas as pd

from nursurp.crossfit import fit_fold_models, usable
from nursurp.labels.classes import N_CLASSES
from nursurp.online.keyframe import KEY_FRAME_INDEX, future_samples, keyframe_samples_part, score_keyframe
from nursurp.planning.flags import clip_flags, oof_scores, thresholds
from nursurp.planning.nps import eval_clip_variants
from nursurp.utils.cache import read_table, write_table
from nursurp.utils.cfg import cfg_hash
from nursurp.utils.cli import base_parser, setup, stage_path
from nursurp.utils.parallel import run_per_clip

METRICS = ["planning_score", "s_collision", "s_progress", "s_human", "min_gap", "min_ttc", "tet", "rear_gap", "progress"]
NEAR = 10.0


def fold_models(s, cfg, k):
    out = {}
    for at in cfg["sampling"]["agent_types"]:
        d = s[(s["agent_type"] == at) & usable(s, cfg["labels"]["drop_ambiguous"])].reset_index(drop=True)
        tr = ((d["fold"] >= 0) & (d["fold"] != k)).to_numpy()
        fm = fit_fold_models(d, d["label"].to_numpy(int), tr, int(k), at, cfg)
        out[at] = (fm["prior"], fm["cue"])
    return out


def boot(x, rng, n):
    x = x[np.isfinite(x)]
    if len(x) < 5:
        return np.nan, np.nan, np.nan, len(x)
    bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return x.mean(), np.quantile(bs, 0.025), np.quantile(bs, 0.975), len(x)


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1])
    a = ap.parse_args()
    cfg, keys, run_dir = setup(a)
    pc = cfg["planning"]
    wd = dict(pc.get("widen_dev") or {})
    variants = {"sur_cue": ("nll_cue", ["vehicle", "pedestrian"]), "widen_cue": ("nll_cue", ["vehicle", "pedestrian"]),
                "widen_prior": ("nll_prior", ["vehicle", "pedestrian"])}
    thr = thresholds(oof_scores(cfg, keys), pc["flag_quantile"])
    smp = stage_path(cfg, "samples", keys["samples"])
    s = read_table(smp / "samples.parquet")
    idx = read_table(smp / "clip_index.parquet")
    cf = s.groupby("clip_token")["fold"].first()
    cache = stage_path(cfg, "widen_dev", cfg_hash(keys["prior"], keys["cue"], KEY_FRAME_INDEX))

    rows = []
    for k in a.folds:
        dev = idx[(idx["split"] == "train") & idx["clip_token"].map(cf).eq(k)]
        kp, fp = cache / f"keyframe_fold{k}.parquet", cache / f"future_fold{k}.parquet"
        if kp.exists() and fp.exists():
            kf, fut = read_table(kp), read_table(fp)
        else:
            print(f"[fold {k}] 개발 클립 {len(dev)}개, fold {k} 를 뺀 모델 적합 중...")
            models = fold_models(s, cfg, k)
            items = [(d, cfg, KEY_FRAME_INDEX) for d in dev["clip_dir"]]
            kf = score_keyframe(pd.concat(run_per_clip(keyframe_samples_part, items, workers=cfg["parallel"]["workers"],
                                                       desc=f"keyframe f{k}"), ignore_index=True), models)
            fut = score_keyframe(pd.concat([p for p in run_per_clip(future_samples, items, workers=cfg["parallel"]["workers"],
                                                                    desc=f"future f{k}") if len(p)], ignore_index=True), models)
            fut = fut[["clip_token", "track_id", "agent_type", "label", "nll_cue"]]
            write_table(kf, kp)
            write_table(fut, fp)
        flags = clip_flags(kf, thr, variants, matched_random=True)
        t = np.array([thr[(at, "nll_cue")] for at in fut["agent_type"]], float)
        tg = fut[fut["nll_cue"].to_numpy(float) >= t].groupby("clip_token")["track_id"].apply(set).to_dict()
        now = kf[kf["kind"] == "now"]
        items = []
        for r in dev.itertuples(index=False):
            fl = flags.get(r.clip_token, {})
            nr = now[now["clip_token"] == r.clip_token]
            pcue = {row.track_id: (row.agent_type, [getattr(row, f"p_cue_{c}") for c in range(N_CLASSES[row.agent_type])])
                    for row in nr.itertuples(index=False)}
            V = {"base": (False, []), "sur_cue": (True, sorted(fl.get("sur_cue", ())))}
            for sname in ("cue", "prior"):
                V[f"widen_{sname}"] = ("widen", sorted(fl.get(f"widen_{sname}", ())))
                V[f"rand_widen_{sname}"] = ("widen", sorted(fl.get(f"rand_widen_{sname}", ())))
            V["widen_all"] = ("widen", sorted(pcue))
            for sname in ("cue", "prior"):
                V[f"wpass_{sname}"] = ("widen_pass", sorted(fl.get(f"widen_{sname}", ())))
                V[f"rand_wpass_{sname}"] = ("widen_pass", sorted(fl.get(f"rand_widen_{sname}", ())))
            V["wpass_all"] = ("widen_pass", sorted(pcue))
            V["oracle_wpass"] = ("widen_pass", sorted(tg.get(r.clip_token, set())))
            V["oracle_widen"] = ("widen", sorted(tg.get(r.clip_token, set())))
            V["oracle_true"] = ("oracle_true", sorted(tg.get(r.clip_token, set())))
            items.append((r.clip_dir, cfg, V, {"widen": wd} if wd else None, tg.get(r.clip_token, set()), NEAR, pcue))
        res = run_per_clip(eval_clip_variants, items, workers=cfg["parallel"]["workers"],
                           failure_log=run_dir / "failures_widen.jsonl", desc=f"plan f{k}")
        df = pd.DataFrame([x for rr in res for x in rr])
        df["dev_fold"] = k
        rows.append(df)
    df = pd.concat(rows, ignore_index=True)
    df.to_parquet(run_dir / "widen_dev_results.parquet")
    ok = df[df["error"].isna()]
    near = ok[ok.variant == "base"].set_index("clip_token")["n_targets_near"]
    has = set(near[near > 0].index)
    pd.set_option("display.width", 230)
    print(f"\n개발 클립 {ok.clip_token.nunique()}개, 대상이 경로 근처인 클립 {len(has)}개, wd={wd}")
    allm = ok.groupby("variant")[METRICS[:4] + ["n_hyp" if "plan_n_hyp" not in ok else "plan_n_hyp"]].mean()
    print("전체 클립 평균:\n" + allm.round(4).to_string())
    rng = np.random.default_rng(cfg["seed"])
    out = []
    for subset, g in (("all", ok), ("near_target", ok[ok.clip_token.isin(has)])):
        for v, ref in (("sur_cue", "base"), ("widen_cue", "base"), ("widen_cue", "rand_widen_cue"),
                       ("widen_prior", "rand_widen_prior"), ("widen_all", "base"), ("widen_cue", "widen_all"),
                       ("oracle_widen", "base"), ("oracle_true", "base"),
                       ("wpass_cue", "base"), ("wpass_cue", "rand_wpass_cue"), ("wpass_prior", "rand_wpass_prior"),
                       ("wpass_all", "base"), ("oracle_wpass", "base")):
            for m in METRICS:
                if subset == "all" and m in ("min_gap", "min_ttc", "tet"):
                    continue
                w = g.pivot_table(index="clip_token", columns="variant", values=m)
                mean, lo, hi, n = boot((w[v] - w[ref]).to_numpy(float), rng, pc["n_boot"])
                out.append({"subset": subset, "variant": v, "ref": ref, "metric": m, "n": n,
                            "delta": mean, "ci_lo": lo, "ci_hi": hi})
    pr = pd.DataFrame(out)
    pr.to_csv(run_dir / "widen_dev_paired.csv", index=False)
    for (sub, v, ref), g in pr.groupby(["subset", "variant", "ref"], sort=False):
        cells = "  ".join(f"{r.metric} {r.delta:+.3f}[{r.ci_lo:+.3f},{r.ci_hi:+.3f}]" for r in g.itertuples())
        print(f"[{sub}] {v} − {ref} (n={g.n.max()}): {cells}")
    h = ok[ok.clip_token.isin(has)].groupby("variant")[["n_targets_near", "n_flag_hits", "n_flagged"]].sum()
    h["hit_rate"] = h.n_flag_hits / h.n_targets_near
    print("\n표시 적중 (경로 근처 대상):\n" + h.round(3).to_string())


if __name__ == "__main__":
    main()
