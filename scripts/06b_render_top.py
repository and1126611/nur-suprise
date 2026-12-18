"""Day 4 게이트: 점수 상위 클립의 대표 샘플(arg_sample)을 BEV 3패널로 그린다.

  python scripts/06b_render_top.py --run main --top 20
산출물: data/runs/<run>/top_bev/NN_<유형>_<사분면>.png, top_bev.csv (판정 칸: ok / annot_error / track_error / unsure)
"""
import _bootstrap  # noqa: F401

import pandas as pd

from nursurp.eval.render_bev import render_sample
from nursurp.io.loader import load_clip
from nursurp.utils.cache import read_table
from nursurp.utils.cli import base_parser, setup, stage_path


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--top", type=int, default=20)
    a = ap.parse_args()
    cfg, keys, run_dir = setup(a)
    clips = read_table(stage_path(cfg, "score", keys["score"], "clip_scores.parquet"))
    sc = read_table(stage_path(cfg, "score", keys["score"], "scores.parquet")).set_index("sample_id")
    idx = read_table(stage_path(cfg, "samples", keys["samples"], "clip_index.parquet")).set_index("clip_token")
    out_dir = run_dir / "top_bev"
    out_dir.mkdir(exist_ok=True)
    rows = []
    for i, r in enumerate(clips.sort_values("rank_js").head(a.top).itertuples(), 1):
        s = sc.loc[r.arg_sample_id]
        clip = load_clip(idx.loc[r.clip_token, "clip_dir"], cfg["schema"], with_reasoning=False)
        name = f"{i:02d}_{r.arg_agent_type}_{r.arg_quadrant}.png"
        city = "LV" if "vegas" in r.location else "PIT"
        render_sample(clip, s["track_id"], int(s["frame_idx"]), out_dir / name,
                      title=f"#{i} {city} {r.arg_agent_type} · {r.arg_quadrant} · JS {r.js_raw_max:.3f} "
                            f"(pct {r.s_js:.5f}) · label {int(s['label'])} · prior top {int(s['top_prior'])} / cue top {int(s['top_cue'])}")
        rows.append({"rank": i, "file": f"top_bev/{name}", "clip_token": r.clip_token, "location": r.location,
                     "agent_type": r.arg_agent_type, "quadrant": r.arg_quadrant, "js": r.js_raw_max,
                     "label": int(s["label"]), "top_prior": int(s["top_prior"]), "top_cue": int(s["top_cue"]),
                     "track_id": s["track_id"], "frame_idx": int(s["frame_idx"]), "verdict": "", "note": ""})
        print(f"{i:02d} {name}", flush=True)
    pd.DataFrame(rows).to_csv(run_dir / "top_bev.csv", index=False)
    print(f"→ {out_dir}")


if __name__ == "__main__":
    main()
