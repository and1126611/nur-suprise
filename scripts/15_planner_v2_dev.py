"""5단계 보조: 플래너 v2(정적 장애물 + 횡 방향 경로 선택) 설계 (train 개발 세트만, validation 미사용).

  python scripts/15_planner_v2_dev.py --run v2_dev [--set planning.params.static_half=1.5 ...]
14_widen_dev.py 의 개발 세트 캐시(fold 0·1 key frame 점수·대상)를 쓴다. 먼저 14 를 실행해 둘 것.
변형
  v1_base / v2_base                기준 플래너 v1 / v2
  v1_wpass_cue                     v1 + 단서 기준 표시 객체 가설·서행 (14 의 후보)
  v2_wpass_cue / v2_rand_wpass_cue v2 + 같은 반응 + 표시 객체 옆 간격 부족 시 횡 이동 / 같은 수 무작위 대조
  v2_oracle_wpass                  진단용 상한 (실제로 위험해진 객체를 표시, 미래 사용)
"""
import _bootstrap  # noqa: F401

import numpy as np
import pandas as pd

from nursurp.labels.classes import N_CLASSES
from nursurp.online.keyframe import KEY_FRAME_INDEX
from nursurp.planning.flags import clip_flags, oof_scores, thresholds
from nursurp.planning.nps import eval_clip_variants
from nursurp.utils.cache import read_table
from nursurp.utils.cfg import cfg_hash
from nursurp.utils.cli import base_parser, setup, stage_path
from nursurp.utils.parallel import run_per_clip

NEAR = 10.0
FLAG = {"widen": ("nll_cue", ["vehicle", "pedestrian"])}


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
    thr = thresholds(oof_scores(cfg, keys), pc["flag_quantile"])
    smp = stage_path(cfg, "samples", keys["samples"])
    idx = read_table(smp / "clip_index.parquet")
    cf = read_table(smp / "samples.parquet").groupby("clip_token")["fold"].first()
    cache = stage_path(cfg, "widen_dev", cfg_hash(keys["prior"], keys["cue"], KEY_FRAME_INDEX))
    params = dict(pc.get("params") or {})
    rows = []
    for k in a.folds:
        dev = idx[(idx["split"] == "train") & idx["clip_token"].map(cf).eq(k)]
        kf, fut = read_table(cache / f"keyframe_fold{k}.parquet"), read_table(cache / f"future_fold{k}.parquet")
        flags = clip_flags(kf, thr, FLAG, matched_random=True)
        t = np.array([thr[(at, "nll_cue")] for at in fut["agent_type"]], float)
        tg = fut[fut["nll_cue"].to_numpy(float) >= t].groupby("clip_token")["track_id"].apply(set).to_dict()
        now = kf[kf["kind"] == "now"]
        items = []
        for r in dev.itertuples(index=False):
            fl = flags.get(r.clip_token, {})
            nr = now[now["clip_token"] == r.clip_token]
            pcue = {row.track_id: (row.agent_type, [getattr(row, f"p_cue_{c}") for c in range(N_CLASSES[row.agent_type])])
                    for row in nr.itertuples(index=False)}
            f, rf = sorted(fl.get("widen", ())), sorted(fl.get("rand_widen", ()))
            V = {"v1_base": (False, []), "v2_base": ("v2:base", []),
                 "v1_wpass_cue": ("widen_pass", f), "v2_wpass_cue": ("v2:widen_pass", f),
                 "v2_rand_wpass_cue": ("v2:widen_pass", rf),
                 "v2_oracle_wpass": ("v2:widen_pass", sorted(tg.get(r.clip_token, set())))}
            items.append((r.clip_dir, cfg, V, params or None, tg.get(r.clip_token, set()), NEAR, pcue))
        res = run_per_clip(eval_clip_variants, items, workers=cfg["parallel"]["workers"],
                           failure_log=run_dir / "failures_v2.jsonl", desc=f"v2 f{k}")
        df = pd.DataFrame([x for rr in res for x in rr])
        df["dev_fold"] = k
        rows.append(df)
    df = pd.concat(rows, ignore_index=True)
    df.to_parquet(run_dir / "v2_dev_results.parquet")
    ok = df[df["error"].isna()].copy()
    ok["static_fault"] = (ok["collision_target"] == "static").astype(float)
    ok["agent_fault"] = ((ok["s_collision"] < 1) & (ok["collision_target"] != "static")).astype(float)
    pd.set_option("display.width", 230)
    cols = ["planning_score", "s_collision", "static_fault", "agent_fault", "s_driveable", "s_progress", "s_comfort",
            "s_human", "fde"]
    print(f"개발 클립 {ok.clip_token.nunique()}개, params={params}")
    print(ok.groupby("variant")[cols].mean().round(4).to_string())
    v2 = ok[ok.variant == "v2_base"]
    print(f"\nv2_base: 횡 이동 검토 {v2.plan_lat_considered.mean():.3f}, 오프셋 선택 {(v2.plan_lat_offset != 0).mean():.3f}, "
          f"오프셋 분포 {v2.plan_lat_offset.value_counts().sort_index().to_dict()}")
    rng = np.random.default_rng(cfg["seed"])
    near = ok[ok.variant == "v1_base"].set_index("clip_token")["n_targets_near"]
    has = set(near[near > 0].index)
    out = []
    for subset, g in (("all", ok), ("near_target", ok[ok.clip_token.isin(has)])):
        for v, ref in (("v2_base", "v1_base"), ("v2_wpass_cue", "v2_base"), ("v2_wpass_cue", "v2_rand_wpass_cue"),
                       ("v2_oracle_wpass", "v2_base"), ("v1_wpass_cue", "v1_base")):
            for m in ["planning_score", "s_collision", "static_fault", "agent_fault", "s_driveable", "s_progress",
                      "s_human", "min_gap", "min_ttc", "tet", "progress"]:
                if subset == "all" and m in ("min_gap", "min_ttc", "tet"):
                    continue
                w = g.pivot_table(index="clip_token", columns="variant", values=m)
                mean, lo, hi, n = boot((w[v] - w[ref]).to_numpy(float), rng, pc["n_boot"])
                out.append({"subset": subset, "variant": v, "ref": ref, "metric": m, "n": n, "delta": mean,
                            "ci_lo": lo, "ci_hi": hi})
    pr = pd.DataFrame(out)
    pr.to_csv(run_dir / "v2_dev_paired.csv", index=False)
    for (sub, v, ref), g in pr.groupby(["subset", "variant", "ref"], sort=False):
        cells = "  ".join(f"{r.metric} {r.delta:+.3f}[{r.ci_lo:+.3f},{r.ci_hi:+.3f}]" for r in g.itertuples())
        print(f"[{sub}] {v} − {ref} (n={g.n.max()}): {cells}")


if __name__ == "__main__":
    main()
