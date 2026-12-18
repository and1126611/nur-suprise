"""Day 1: 클립 인덱스 → 서브셋 → (병렬) 샘플·라벨·맥락·단서 특징 → fold 배정 → 라벨 분포 점검.

  caffeinate -i python scripts/02_build_samples.py
산출물: data/cache/samples/<key>/{clip_index, samples, context_features, cue_features}.parquet
       data/runs/<run>/label_dist.csv, sample_stats.csv
"""
import _bootstrap  # noqa: F401

import pandas as pd

from nursurp.io.clip_index import build_clip_index, select_subset
from nursurp.folds import assign_folds_holdout
from nursurp.samples import process_clip
from nursurp.utils.cache import read_parts, write_table
from nursurp.utils.cfg import resolve
from nursurp.utils.cli import base_parser, setup, stage_path
from nursurp.utils.parallel import run_per_clip

# 설계서 5.4 기대 범위 (초기 가정)
EXPECTED = {
    ("vehicle", "KEEP"): (0.45, 0.75), ("vehicle", "STOP"): (0.10, 0.35),
    ("vehicle", "TURN_L"): (0.03, 0.12), ("vehicle", "TURN_R"): (0.03, 0.12),
    ("pedestrian", "STOP"): (0.25, 0.60), ("pedestrian", "KEEP"): (0.30, 0.65),
    ("pedestrian", "TURN"): (0.03, 0.15), ("pedestrian", "CROSS_START"): (0.02, 0.12),
}


def label_report(s: pd.DataFrame) -> pd.DataFrame:
    from nursurp.labels.classes import CLASSES
    rows = []
    cnt = s.groupby(["agent_type", "label_name"]).size()
    for at, names in CLASSES.items():
        tot = max(int((s["agent_type"] == at).sum()), 1)
        for name in names:
            n = int(cnt.get((at, name), 0))
            lo, hi = EXPECTED.get((at, name), (0, 1))
            frac = n / tot
            rows.append({"agent_type": at, "label": name, "n": n, "frac": round(frac, 4),
                         "expected": f"{lo:.2f}-{hi:.2f}", "in_range": lo <= frac <= hi,
                         "too_rare": frac < 0.005 or n < 300})
    return pd.DataFrame(rows)


def main():
    a = base_parser(__doc__).parse_args()
    cfg, keys, run_dir = setup(a)
    raw = resolve(cfg["paths"]["raw_root"])
    out = stage_path(cfg, "samples", keys["samples"])
    idx = build_clip_index(raw, cfg["schema"])
    if idx.empty:
        raise SystemExit(f"{raw} 아래에 metadata.json 이 있는 클립이 없습니다")
    sub = select_subset(idx, cfg["data"]["n_clips_max"], cfg["seed"], cfg["odd"]["min_clips_per_city"])
    print(f"클립 {len(idx)} 중 {len(sub)} 선택. location: {sub['location'].value_counts().to_dict()}")
    tzs = cfg["schema"].get("timezones", {})
    missing = sorted(set(sub["location"]) - set(tzs) - {"default"})
    if missing:
        print(f"경고: 타임존 표에 없는 location → {tzs.get('default', 'UTC')} 로 시간대 계산: {missing} "
              f"(configs/schema.yaml timezones 또는 location_aliases 에 추가)")
    if len(sub) < cfg["data"]["n_clips_min"]:
        print(f"!! N={len(sub)} < n_clips_min={cfg['data']['n_clips_min']} (설계서 Day 0 no-go 기준)")
    write_table(sub, out / "clip_index.parquet")

    stats = run_per_clip(process_clip, [(d, cfg, out / "parts") for d in sub["clip_dir"]],
                         workers=cfg["parallel"]["workers"], failure_log=run_dir / "failures_samples.jsonl",
                         desc="samples")
    st = pd.DataFrame([x for x in stats if not x.get("cached")])
    if len(st):
        st.to_csv(run_dir / "sample_stats.csv", index=False)
        print(f"track 연속률 중앙값 {st['track_continuity'].median():.3f} (Day 1 게이트 ≥ 0.8), "
              f"skip valid/jump/parked/static = {st['skip_valid'].sum()}/{st['skip_jump'].sum()}/"
              f"{st['skip_parked'].sum()}/{st['skip_static'].sum()}")
    s = read_parts(out / "parts")
    s = s.merge(sub[["clip_token", "split"]], on="clip_token", how="left")
    hold = cfg["cv"].get("holdout_split")
    if hold and (s["split"] == hold).all():
        print(f"!! 모든 샘플이 holdout split({hold}) → holdout 없이 fold 배정")
    s["fold"] = assign_folds_holdout(s[cfg["cv"]["group"]], s["split"], cfg["cv"]["n_folds"], cfg["seed"], hold)
    if hold and (s["fold"] == -1).any():
        h = s["fold"] == -1
        moved = h & (s["split"] != hold)
        leak = set(s.loc[h, cfg["cv"]["group"]]) & set(s.loc[~h, cfg["cv"]["group"]])
        print(f"holdout({hold}): 샘플 {h.sum()}개 · 클립 {s.loc[h, 'clip_token'].nunique()}개 (fold=-1). "
              f"그중 {hold} 와 같은 {cfg['cv']['group']} 이라 옮긴 다른 split: 샘플 {moved.sum()}개 · "
              f"클립 {s.loc[moved, 'clip_token'].nunique()}개. 학습 fold 와 겹치는 {cfg['cv']['group']}: {len(leak)}")
    write_table(s, out / "samples.parquet")
    write_table(s[["sample_id"] + [c for c in s.columns if c.startswith("ctx_")]], out / "context_features.parquet")
    write_table(s[["sample_id"] + [c for c in s.columns if c.startswith("cue_")]], out / "cue_features.parquet")

    rep = label_report(s)
    rep.to_csv(run_dir / "label_dist.csv", index=False)
    print(rep.to_string(index=False))
    print(f"\n샘플 {len(s)}개, 모호 비율 {s['ambiguous'].mean():.3f} (>0.15 이면 경계 구간 축소), "
          f"fold 크기 {s['fold'].value_counts().sort_index().to_dict()} (-1 = holdout)")
    if rep["too_rare"].any():
        print("!! 희소 클래스:", rep[rep["too_rare"]][["agent_type", "label"]].values.tolist(),
              "→ 설계서 5.4: 병합 고려 (예: P_TURN→P_KEEP)")
    print(f"→ {out}")


if __name__ == "__main__":
    main()
