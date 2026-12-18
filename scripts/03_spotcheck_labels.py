"""Day 1 게이트: 클래스별 무작위 20개 BEV 렌더 → 눈으로 라벨 확인 (17/20 이상 통과).

  python scripts/03_spotcheck_labels.py --n 20
산출물: data/runs/<run>/spotcheck/<type>_<label>/NN.png 와 spotcheck.csv (correct 열을 y/n 으로 채움)
"""
import _bootstrap  # noqa: F401

import pandas as pd

from nursurp.eval.render_bev import render_sample
from nursurp.io.loader import load_clip
from nursurp.utils.cache import read_table
from nursurp.utils.cli import base_parser, setup, stage_path


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--n", type=int, default=20)
    a = ap.parse_args()
    cfg, keys, run_dir = setup(a)
    s = read_table(stage_path(cfg, "samples", keys["samples"], "samples.parquet"))
    idx = read_table(stage_path(cfg, "samples", keys["samples"], "clip_index.parquet")).set_index("clip_token")
    picks = (s.sample(frac=1.0, random_state=cfg["seed"])
              .groupby(["agent_type", "label_name"]).head(a.n)
              .sort_values("clip_token"))
    hz = cfg["sampling"]["hz"]
    rows, cache = [], {}
    for i, r in enumerate(picks.itertuples()):
        if r.clip_token not in cache:
            cache = {r.clip_token: load_clip(idx.loc[r.clip_token, "clip_dir"], cfg["schema"], with_reasoning=False)}
        clip = cache[r.clip_token]
        out = run_dir / "spotcheck" / f"{r.agent_type}_{r.label_name}" / f"{i:03d}.png"
        render_sample(clip, r.track_id, int(r.frame_idx), out,
                      title=f"{r.agent_type} {r.label_name} amb={r.ambiguous} flags={r.flags}",
                      hist=int(cfg["sampling"]["hist_s"] * hz), fut=int(cfg["sampling"]["fut_s"] * hz))
        rows.append({"file": str(out.relative_to(run_dir)), "sample_id": r.sample_id, "agent_type": r.agent_type,
                     "label": r.label_name, "correct": ""})
    pd.DataFrame(rows).to_csv(run_dir / "spotcheck.csv", index=False)
    print(f"{len(rows)}장 → {run_dir / 'spotcheck'}  (spotcheck.csv 의 correct 를 채우세요)")


if __name__ == "__main__":
    main()
