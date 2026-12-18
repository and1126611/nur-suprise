"""Day 5 오전: 블라인드 검토 풀 생성 + 렌더 (설계서 9.3).

  python scripts/07_render_review.py
산출물 (data/runs/<run>/):
  review/NNN.gif, review/NNN.png   — 점수·방법·지목 agent 표시 없음
  review.csv                       — 검토자가 채울 양식 (verdict 0/1/2, category, key_agent, ego_relevant, note)
  _blind_key.parquet               — 방법 매핑. 검토가 끝날 때까지 열지 않는다.
"""
import _bootstrap  # noqa: F401

from pathlib import Path

from nursurp.eval.baselines import METHODS
from nursurp.eval.render_bev import render_clip_gif, render_clip_summary
from nursurp.eval.review import CATEGORIES, blind_pool, blind_pool_strata
from nursurp.io.loader import load_clip
from nursurp.utils.cache import read_table, write_table
from nursurp.utils.cli import base_parser, setup, stage_path
from nursurp.utils.parallel import run_per_clip


def render_job(args):
    clip_dir, schema, rid, out_dir, step = args
    clip = load_clip(clip_dir, schema, with_reasoning=False)
    gif = Path(out_dir) / f"{rid:03d}.gif"
    if not gif.exists():
        render_clip_gif(clip, gif, frame_step=step, review_id=rid)
    render_clip_summary(clip, Path(out_dir) / f"{rid:03d}.png", review_id=rid)
    return rid


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--k", type=int, default=None, help="기본: eval.k")
    ap.add_argument("--frame-step", type=int, default=2)
    a = ap.parse_args()
    cfg, keys, run_dir = setup(a)
    clips = read_table(stage_path(cfg, "score", keys["score"], "clip_scores.parquet"))
    idx = read_table(stage_path(cfg, "samples", keys["samples"], "clip_index.parquet")).set_index("clip_token")
    if cfg["eval"].get("stratify_by_type"):
        bt = read_table(stage_path(cfg, "score", keys["score"], "clip_scores_by_type.parquet"))
        k = a.k or cfg["eval"]["k_per_type"]
        strata = {st: g.reset_index(drop=True) for st, g in bt.groupby("stratum")}
        review, key = blind_pool_strata(strata, METHODS, k, cfg["seed"])
        print(f"층화 검토 풀: 유형마다 방법별 top-{k} ({', '.join(f'{s} {len(g)}' for s, g in strata.items())} 클립 중)")
        print("  층·방법별 클립 수:", key.groupby(["stratum", "method"]).size().to_dict())
    else:
        k = a.k or cfg["eval"]["k"]
        if k * 4 > len(clips):
            print(f"!! 클립 {len(clips)}개에 k={k} 는 큼 (데모면 --k 로 줄이기)")
        review, key = blind_pool(clips, METHODS, k, cfg["seed"])
    if (run_dir / "review.csv").exists():
        raise SystemExit("review.csv 가 이미 있습니다. 덮어쓰지 않습니다 (새 --run 이름 사용).")
    review.to_csv(run_dir / "review.csv", index=False)
    write_table(key, run_dir / "_blind_key.parquet")
    jobs = [(idx.loc[c, "clip_dir"], cfg["schema"], int(r), str(run_dir / "review"), a.frame_step)
            for c, r in key.drop_duplicates("review_id")[["clip_token", "review_id"]].itertuples(index=False)]
    run_per_clip(render_job, jobs, workers=cfg["parallel"]["workers"],
                 failure_log=run_dir / "failures_render.jsonl", desc="render")
    print(f"검토 대상 {len(review)}개 → {run_dir / 'review'}")
    print("verdict: 0=평범 1=다소 특이 2=명백한 엣지 케이스 | category:", " / ".join(CATEGORIES))
    print("판정 기준(verdict=2): (a) 장면 맥락을 알아도 2초 전에 예상하기 어렵고 (b) 반응을 요구(또는 가까웠다면 요구)")


if __name__ == "__main__":
    main()
