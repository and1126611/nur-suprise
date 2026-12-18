"""후속 연구 5단계 보조(탐색): 상호작용 지표로 Surprise 변형 평가.

  python scripts/13_interaction.py --run main
대상 객체는 변형과 무관하게 정한다: key frame K 에서 예측하고 (K, K+3s] 의 실제 행동으로 채점했을 때
단서 기준 NLL 이 학습 fold OOF 90% 분위 이상인 객체(= 실제로 나중에 예상 밖으로 움직임) 중,
같은 시각 GT ego 위치에서 10 m 안에 들어온 객체. 지표: 최소 간격, 최소 TTC, TET(TTC<2s), 뒤 간격, 진행.
비교: Surprise 변형 − 같은 수·같은 유형을 무작위로 표시한 대조(rand_<변형>), 클립 짝지은 부트스트랩.
validation 은 NPS 평가(12)에서 이미 본 데이터라 이 결과는 탐색이다.
산출물: data/runs/<run>/interaction_results.parquet, interaction_paired.csv, interaction_hits.csv
"""
import _bootstrap  # noqa: F401

import pickle

import numpy as np
import pandas as pd

from nursurp.labels.classes import N_CLASSES
from nursurp.online.keyframe import KEY_FRAME_INDEX, future_samples, score_keyframe
from nursurp.planning.flags import clip_flags, oof_scores, thresholds
from nursurp.planning.nps import eval_clip_variants
from nursurp.utils.cache import read_table, write_table
from nursurp.utils.cfg import cfg_hash
from nursurp.utils.cli import base_parser, setup, stage_path
from nursurp.utils.parallel import run_per_clip

METRICS = ["min_gap", "min_ttc", "tet", "rear_gap", "progress", "planning_score"]
NEAR_RADIUS = 10.0


def boot(x, rng, n):
    x = x[np.isfinite(x)]
    if len(x) < 5:
        return np.nan, np.nan, np.nan, len(x)
    bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return x.mean(), np.quantile(bs, 0.025), np.quantile(bs, 0.975), len(x)


def main():
    a = base_parser(__doc__).parse_args()
    cfg, keys, run_dir = setup(a)
    pc = cfg["planning"]
    variants = {k: (v[0], list(v[1])) for k, v in pc["variants"].items() if v[0] != "random"}
    thr = thresholds(oof_scores(cfg, keys), pc["flag_quantile"])

    smp = stage_path(cfg, "samples", keys["samples"])
    idx = read_table(smp / "clip_index.parquet")
    val = idx[idx["split"] == "validation"]
    kf = read_table(stage_path(cfg, "keyframe", cfg_hash(keys["samples"], KEY_FRAME_INDEX), "keyframe_scores.parquet"))
    flags = clip_flags(kf, thr, variants, matched_random=True)

    # 대상: 실제로 나중에 예상 밖으로 움직인 객체 (채점 쪽, 미래 사용)
    models = pickle.loads(stage_path(cfg, "deploy", cfg_hash(keys["prior"], keys["cue"]), "models.pkl").read_bytes())
    tpath = stage_path(cfg, "keyframe", cfg_hash(keys["samples"], KEY_FRAME_INDEX), "future_targets.parquet")
    if tpath.exists():
        fut = read_table(tpath)
    else:
        parts = run_per_clip(future_samples, [(d, cfg, KEY_FRAME_INDEX) for d in val["clip_dir"]],
                             workers=cfg["parallel"]["workers"], failure_log=run_dir / "failures_future.jsonl",
                             desc="future")
        fut = score_keyframe(pd.concat([p for p in parts if len(p)], ignore_index=True), models)
        fut = fut[["clip_token", "track_id", "agent_type", "label", "nll_cue", "nll_prior", "js"]]
        write_table(fut, tpath)
    t = np.array([thr[(at, "nll_cue")] for at in fut["agent_type"]], float)
    fut["target"] = fut["nll_cue"].to_numpy(float) >= t
    tg = fut[fut["target"]].groupby("clip_token")["track_id"].apply(set).to_dict()
    print(f"대상 후보(실제로 나중에 예상 밖): {int(fut['target'].sum())} / {len(fut)} 객체, "
          f"클립 {len(tg)}개. 유형별 {fut[fut['target']].agent_type.value_counts().to_dict()}")

    items = []
    for r in val.itertuples(index=False):
        fl = flags.get(r.clip_token, {})
        V = {"base": (False, [])}
        for name in list(variants) + [f"rand_{v}" for v in variants]:
            V[name] = (True, sorted(fl.get(name, set())))
        items.append((r.clip_dir, cfg, V, pc.get("params") or None, tg.get(r.clip_token, set()), NEAR_RADIUS))
    res = run_per_clip(eval_clip_variants, items, workers=cfg["parallel"]["workers"],
                       failure_log=run_dir / "failures_interaction.jsonl", desc="interaction")
    df = pd.DataFrame([x for rr in res for x in rr])
    df = df.merge(val[["clip_dir", "location"]].rename(columns={"location": "city"}), on="clip_dir", how="left")
    df.to_parquet(run_dir / "interaction_results.parquet")
    ok = df[df["error"].isna()]

    # 12 단계와 같은 플래너 출력인지 (base NPS 재현)
    prev = pd.read_parquet(run_dir / "nps_results.parquet")
    pb = prev[prev.variant == "base"].set_index("clip_token")["planning_score"]
    cb = ok[ok.variant == "base"].set_index("clip_token")["planning_score"]
    print(f"base NPS 재현 최대 차이: {float((pb.reindex(cb.index) - cb).abs().max()):.2e}")

    near = ok[ok.variant == "base"].set_index("clip_token")["n_targets_near"]
    has = set(near[near > 0].index)
    print(f"대상이 GT ego 경로 {NEAR_RADIUS:.0f} m 안에 들어온 클립: {len(has)} / {len(near)} "
          f"(도시별 {ok[(ok.variant == 'base') & ok.clip_token.isin(has)].city.value_counts().to_dict()})")

    rng = np.random.default_rng(cfg["seed"])
    rows, hits = [], []
    sub = ok[ok.clip_token.isin(has)]
    for city, g in list(sub.groupby("city")) + [("both", sub)]:
        for v in variants:
            for ref in (f"rand_{v}", "base"):
                for m in METRICS:
                    w = g.pivot_table(index="clip_token", columns="variant", values=m)
                    d = (w[v] - w[ref]).to_numpy(float)
                    mean, lo, hi, n = boot(d, rng, pc["n_boot"])
                    rows.append({"city": city, "variant": v, "ref": ref, "metric": m, "n_clips": n,
                                 "delta": mean, "ci_lo": lo, "ci_hi": hi})
            for name in (v, f"rand_{v}"):
                h = g[g.variant == name]
                hits.append({"city": city, "variant": name, "near_targets": int(h.n_targets_near.sum()),
                             "flag_hits": int(h.n_flag_hits.sum()), "flagged": int(h.n_flagged.sum()),
                             "hit_rate": h.n_flag_hits.sum() / max(h.n_targets_near.sum(), 1),
                             "precision": h.n_flag_hits.sum() / max(h.n_flagged.sum(), 1)})
    pr, ht = pd.DataFrame(rows), pd.DataFrame(hits)
    pr.to_csv(run_dir / "interaction_paired.csv", index=False)
    ht.to_csv(run_dir / "interaction_hits.csv", index=False)
    pd.set_option("display.width", 220)
    print("\n표시 적중 (경로 근처 대상 중 표시된 비율 = hit_rate, 표시 중 대상 비율 = precision):")
    print(ht.round(3).to_string(index=False))
    print("\nSurprise 변형 − 같은 수 무작위 대조 (대상이 경로 근처에 있는 클립):")
    t = pr[pr.ref.str.startswith("rand_")]
    for (city, v), g in t.groupby(["city", "variant"], sort=False):
        cells = "  ".join(f"{r.metric} {r.delta:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]" for r in g.itertuples())
        print(f"  {city[:10]:10s} {v:12s} n={g.n_clips.max()}  {cells}")


if __name__ == "__main__":
    main()
