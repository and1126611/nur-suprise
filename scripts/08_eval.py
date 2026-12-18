"""Day 5 오후: 블라인드 해제 → precision@k (H2), 태그 일치율 (H3), reasoning 키워드 lift.

  python scripts/08_eval.py                 # review.csv 완료 후
  python scripts/08_eval.py --keywords-only # 검토 전에도 키워드·시나리오 유형 표는 볼 수 있음
"""
import _bootstrap  # noqa: F401

import json

import pandas as pd

from nursurp.eval.baselines import METHODS
from nursurp.eval.keywords import compile_keywords, hit_matrix, window_text
from nursurp.eval.metrics import h2_verdict, keyword_lift, method_table
from nursurp.eval.interim import check_locked
from nursurp.eval.review import tag_agreement, unblind
from nursurp.io.loader import load_reasoning
from nursurp.utils.cache import read_table
from nursurp.utils.cfg import load_yaml, resolve
from nursurp.utils.cli import base_parser, setup, stage_path


def clip_window_texts(clips, idx, scores, cfg) -> list[str]:
    """각 클립의 argmax 샘플 t0 기준 [t0-1s, t0+3s] reasoning 텍스트."""
    sc = scores.set_index("sample_id")
    texts = []
    for r in clips.itertuples():
        rs = load_reasoning(idx.loc[r.clip_token, "clip_dir"], cfg["schema"])
        f = int(sc.loc[r.arg_sample_id, "frame_idx"])
        texts.append(window_text(rs, f, cfg["sampling"]["hz"]))
    return texts


def keyword_report(clips, idx, scores, cfg, run_dir):
    kw = compile_keywords(load_yaml(resolve(cfg["paths"]["keywords"])))
    n = len(clips)
    k = max(1, int(round(cfg["eval"]["top_frac"] * n)))
    top = clips.sort_values("rank_js").head(k)
    bottom = clips.sort_values("rank_js").tail(n // 2)
    rnd = clips.sort_values("rank_random_0").head(k)
    H = {name: hit_matrix(clip_window_texts(df, idx, scores, cfg), kw)
         for name, df in (("top", top), ("bottom50", bottom), ("random", rnd))}
    rows = []
    for g in list(kw) + ["any"]:
        for ref in ("bottom50", "random"):
            rows.append({"group": g, "ref": ref, **keyword_lift(H["top"][g], H[ref][g])})
    # 사분면별 대응
    for quad, g in (("deceptive_cue", "deceptive_signal"), ("context_violation", "pedestrian_violation")):
        m = (top["arg_quadrant"] == quad).to_numpy()
        if m.any():
            rows.append({"group": f"{g}|top∩{quad}", "ref": "bottom50",
                         **keyword_lift(H["top"][g][m], H["bottom50"][g])})
    out = pd.DataFrame(rows)
    out.to_csv(run_dir / "keyword_lift.csv", index=False)
    print("reasoning 키워드 lift (약한 신호):\n", out.round(3).to_string(index=False))
    st = clips.groupby("scenario_type")["s_js"].agg(["count", "mean", "median"]).sort_values("mean", ascending=False)
    st.to_csv(run_dir / "scenario_type_js.csv")
    print("\n시나리오 유형별 S_clip:\n", st.round(4).head(20).to_string())


def stratified_eval(cfg, keys, run_dir, rv, k):
    """층화 검토 풀: 유형마다 precision@k 와 H2, 그리고 두 유형 단순 평균으로 전체 H2."""
    bt = read_table(stage_path(cfg, "score", keys["score"], "clip_scores_by_type.parquet"))
    tabs, summary = [], {"k_per_type": k, "strata": {}}
    for st, g in bt.groupby("stratum"):
        tab = method_table(g, rv["verdict"], METHODS, k, strict=2, n_boot=cfg["eval"]["n_boot"],
                           ci=cfg["eval"]["ci"], seed=cfg["seed"]).assign(stratum=st)
        tabs.append(tab)
        top = g.sort_values("rank_js").head(k)
        err = {m: float((rv.reindex(g.sort_values(f"rank_{m}")["clip_token"].head(k))["category"]
                         == "주석·추적 오류").mean()) for m in METHODS}
        summary["strata"][st] = {"H2": h2_verdict(tab), "H3": tag_agreement(top, rv), "annotation_error_rate": err}
    tab = pd.concat(tabs, ignore_index=True)
    pooled = tab.groupby("method", sort=False)[["p_at_k_strict", "p_at_k_lenient"]].mean().reset_index()
    summary["pooled_equal_weight"] = {"table": pooled.to_dict("records"), "H2": h2_verdict(pooled)}
    tab.to_csv(run_dir / "precision_at_k.csv", index=False)
    (run_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nprecision@{k} (유형별):\n", tab.round(3).to_string(index=False))
    print("\n두 유형 단순 평균:\n", pooled.round(3).to_string(index=False))
    print("\nH2:", {st: v["H2"] for st, v in summary["strata"].items()}, "| 평균:", summary["pooled_equal_weight"]["H2"])
    print("H3:", {st: v["H3"] for st, v in summary["strata"].items()})


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--keywords-only", action="store_true")
    ap.add_argument("--k", type=int, default=None)
    a = ap.parse_args()
    cfg, keys, run_dir = setup(a)
    clips = read_table(stage_path(cfg, "score", keys["score"], "clip_scores.parquet"))
    scores = read_table(stage_path(cfg, "score", keys["score"], "scores.parquet"))
    idx = read_table(stage_path(cfg, "samples", keys["samples"], "clip_index.parquet")).set_index("clip_token")
    keyword_report(clips, idx, scores, cfg, run_dir)
    if a.keywords_only:
        return
    review = pd.read_csv(run_dir / "review.csv")
    bad = check_locked(review, run_dir)
    if bad:
        raise SystemExit(f"중간 분석 스냅샷 이후 바뀐 잠긴 판정: review_id {bad[:20]} → 스냅샷 값으로 되돌린 뒤 실행")
    key = read_table(run_dir / "_blind_key.parquet")
    rv = unblind(review, key)
    if cfg["eval"].get("stratify_by_type"):
        return stratified_eval(cfg, keys, run_dir, rv, a.k or cfg["eval"]["k_per_type"])
    k = a.k or cfg["eval"]["k"]
    tab = method_table(clips, rv["verdict"], METHODS, k, strict=2, n_boot=cfg["eval"]["n_boot"],
                       ci=cfg["eval"]["ci"], seed=cfg["seed"])
    tab.to_csv(run_dir / "precision_at_k.csv", index=False)
    print(f"\nprecision@{k}:\n", tab.round(3).to_string(index=False))
    h2 = h2_verdict(tab)
    top = clips.sort_values("rank_js").head(k)
    h3 = tag_agreement(top, rv)
    # 거짓 양성 원인: 주석·추적 오류 비율 (방법별)
    err = {m: float((rv.reindex(clips.sort_values(f"rank_{m}")["clip_token"].head(k))["category"]
                     == "주석·추적 오류").mean()) for m in METHODS}
    summary = {"H2": h2, "H3": h3, "annotation_error_rate": err}
    (run_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nH2:", h2, "\nH3:", h3, "\n주석 오류 비율:", {m: round(v, 3) for m, v in err.items()})


if __name__ == "__main__":
    main()
