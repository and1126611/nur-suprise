"""Day 4: JS 점수·사분면·클립 집계·베이스라인 랭킹.

  python scripts/06_score.py --top 20
산출물: data/cache/score/<key>/{scores, clip_scores}.parquet, data/runs/<run>/quadrants.csv, top_clips.csv
"""
import _bootstrap  # noqa: F401

import pandas as pd

from nursurp.eval.metrics import jaccard, rank_corr
from nursurp.score.aggregate import clip_scores, clip_scores_by_type
from nursurp.score.compute import compute_scores
from nursurp.utils.cache import read_table, write_table
from nursurp.utils.cli import base_parser, setup, stage_path


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--top", type=int, default=20)
    a = ap.parse_args()
    cfg, keys, run_dir = setup(a)
    s = read_table(stage_path(cfg, "samples", keys["samples"], "samples.parquet"))
    prior = read_table(stage_path(cfg, "prior", keys["prior"], "prior_probs.parquet"))
    cue = read_table(stage_path(cfg, "cue", keys["cue"], "cue_probs.parquet"))
    if not cfg["score"].get("include_holdout", False):   # 학습 fold out-of-fold 예측만
        prior, cue = prior[prior["model_fold"] >= 0], cue[cue["model_fold"] >= 0]
        print(f"holdout 제외: 사전확률 {len(prior)}행 · 단서 {len(cue)}행 (model_fold ≥ 0)")
    sc = compute_scores(s, prior, cue, cfg["score"]["eps"])
    rank_by = cfg["score"].get("rank_by", "js")
    clips = clip_scores(sc, cfg["score"]["min_samples"], cfg["seed"], cfg["eval"]["n_random_seeds"], rank_by)
    print(f"클립 순위 기준: max {rank_by}")
    out = stage_path(cfg, "score", keys["score"])
    write_table(sc, out / "scores.parquet")
    write_table(clips, out / "clip_scores.parquet")
    bt = clip_scores_by_type(sc, cfg["score"]["min_samples"], cfg["seed"], cfg["eval"]["n_random_seeds"], rank_by)
    write_table(bt, out / "clip_scores_by_type.parquet")
    print(f"유형별 클립 점수: {bt.groupby('stratum').size().to_dict()}")

    q = pd.crosstab(sc["agent_type"], sc["quadrant"], normalize="index").round(4)
    q.to_csv(run_dir / "quadrants.csv")
    print("사분면 비율 (유형별):\n", q.to_string(), "\n")
    k = max(1, int(round(cfg["eval"]["top_frac"] * len(clips))))
    tops = {m: clips.sort_values(f"rank_{m}")["clip_token"].head(k) for m in ("js", "cue_nll", "speed_var", "prior_nll")}
    print(f"상위 {k}개(={cfg['eval']['top_frac']:.0%}) 중복도 Jaccard: "
          + ", ".join(f"js~{m}={jaccard(tops['js'], tops[m]):.2f}" for m in ("cue_nll", "speed_var", "prior_nll")))
    print(f"Spearman(js, cue_nll) = {rank_corr(clips['s_js'], clips['s_cue_nll']):.3f}  (너무 높으면 새 정보 없음)")
    kk = clips.sort_values("rank_js").head(k)
    print(f"상위 {k}개 유형: {kk['arg_agent_type'].value_counts().to_dict()} · 도시: {kk['location'].value_counts().to_dict()}")
    top = clips.sort_values("rank_js").head(a.top)
    cols = ["clip_token", "location", "s_js", "js_raw_max", "arg_quadrant", "arg_agent_type", "arg_sample_id", "s_cue_nll"]
    top[cols].to_csv(run_dir / "top_clips.csv", index=False)
    print(top[cols].to_string(index=False))
    print("\nDay 4 게이트: 위 상위 클립을 BEV 로 훑어 주석·추적 오류만으로 채워지지 않았는지 확인 "
          "(python scripts/03_spotcheck_labels.py 와 render_sample 재사용 가능)")
    print(f"→ {out}")


if __name__ == "__main__":
    main()
