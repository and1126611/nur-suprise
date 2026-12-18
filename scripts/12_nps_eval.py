"""후속 연구 5단계: 카메라 없는 규칙 기반 플래너와 Surprise 변형을 devkit NPS 로 도시별 평가.

  python scripts/12_nps_eval.py --run main
입력: 4단계 key frame 점수(11_keyframe_surprise.py), 교차 적합 확률(04, 05).
평가 대상: 공식 validation 클립(= holdout, 학습에 쓰지 않음). 플래너는 online.guard 로 감싸 key frame
이후 정보와 정답 미래 궤적을 받지 않는다. 변형 정의·임계값·매개변수는 configs/default.yaml planning 에 고정.
산출물: data/runs/<run>/nps_results.parquet, nps_summary.csv, nps_paired.csv
"""
import _bootstrap  # noqa: F401

import numpy as np
import pandas as pd

from nursurp.planning.nps import SCORE_KEYS, eval_clip_variants
from nursurp.planning.flags import clip_flags, oof_scores, thresholds
from nursurp.utils.cache import read_table
from nursurp.utils.cfg import cfg_hash
from nursurp.utils.cli import base_parser, setup, stage_path
from nursurp.utils.parallel import run_per_clip


def oof_thresholds(cfg, keys, q: float) -> dict:
    """학습 fold(≥0) out-of-fold 점수의 q 분위 (유형별). validation 은 쓰지 않는다."""
    return thresholds(oof_scores(cfg, keys), q)


def paired(df: pd.DataFrame, ref: str, n_boot: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for city, g in df.groupby("city"):
        w = g.pivot_table(index="clip_token", columns="variant", values="planning_score")
        flagged = g.pivot_table(index="clip_token", columns="variant", values="n_flagged")
        for v in w.columns:
            if v == ref:
                continue
            for sub in ("all", "flagged"):
                m = w[[v, ref]].dropna()
                if sub == "flagged":
                    if v in ("constant_velocity",):
                        continue
                    m = m[flagged.loc[m.index, v] > 0]
                if len(m) < 5:
                    continue
                dlt = (m[v] - m[ref]).to_numpy()
                bs = [dlt[rng.integers(0, len(dlt), len(dlt))].mean() for _ in range(n_boot)]
                rows.append({"city": city, "variant": v, "subset": sub, "n_clips": len(m),
                             "delta_nps": dlt.mean(), "ci_lo": np.quantile(bs, 0.025), "ci_hi": np.quantile(bs, 0.975),
                             "frac_changed": float((np.abs(dlt) > 1e-9).mean())})
    return pd.DataFrame(rows)


def main():
    a = base_parser(__doc__).parse_args()
    cfg, keys, run_dir = setup(a)
    pc = cfg["planning"]
    variants = {k: (v[0], list(v[1])) for k, v in pc["variants"].items()}
    thr = oof_thresholds(cfg, keys, pc["flag_quantile"])
    print("임계값 (학습 fold OOF, q = %.2f): " % pc["flag_quantile"] +
          ", ".join(f"{at}/{m}={v:.3f}" for (at, m), v in sorted(thr.items())))

    smp = stage_path(cfg, "samples", keys["samples"])
    idx = read_table(smp / "clip_index.parquet")
    val = idx[idx["split"] == "validation"]
    kf = read_table(stage_path(cfg, "keyframe", cfg_hash(keys["samples"], 100), "keyframe_scores.parquet"))
    flags = clip_flags(kf, thr, variants)

    items = []
    for r in val.itertuples(index=False):
        fl = flags.get(r.clip_token, {})
        V = {"constant_velocity": (False, []), "base": (False, [])}
        V.update({name: (True, sorted(fl.get(name, set()))) for name in variants})
        items.append((r.clip_dir, cfg, V, pc.get("params") or None))
    res = run_per_clip(eval_clip_variants, items, workers=cfg["parallel"]["workers"],
                       failure_log=run_dir / "failures_nps.jsonl", desc="nps")
    df = pd.DataFrame([x for rr in res for x in rr])
    df = df.merge(val[["clip_dir", "location"]].rename(columns={"location": "city"}), on="clip_dir", how="left")
    df.to_parquet(run_dir / "nps_results.parquet")
    err = df[df["error"].notna()]
    ok = df[df["error"].isna()].copy()
    print(f"validation 클립 {len(val)}개, 채점 오류 {err['clip_dir'].nunique()}개 "
          f"({err['error'].value_counts().to_dict()})")

    summ = ok.groupby(["city", "variant"]).agg(
        n=("clip_token", "size"), **{k: (k, "mean") for k in SCORE_KEYS},
        fde=("fde", "mean"), at_fault_rate=("s_collision", lambda x: float((x < 1).mean())),
        clips_flagged=("n_flagged", lambda x: float((x > 0).mean()))).reset_index()
    summ.to_csv(run_dir / "nps_summary.csv", index=False)
    pr = paired(ok, "base", pc["n_boot"], cfg["seed"])
    pr.to_csv(run_dir / "nps_paired.csv", index=False)
    pd.set_option("display.width", 220)
    print(summ.round(4).to_string(index=False))
    print("\n기준 플래너(base) 대비 NPS 차이 (클립 짝지은 부트스트랩 95% CI):")
    print(pr.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
