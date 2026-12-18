"""후속 연구 4단계: 플래닝 key frame(10초) 시점의 인과적 Surprise (NPS 평가 클립 = validation holdout).

  python scripts/11_keyframe_surprise.py --run main
순서
  1) 배포 모델: 학습 fold(≥0) 전체로 사전확률·단서 모델 적합 (= crossfit 이 holdout 을 예측한 모델).
     holdout 예측이 crossfit 결과와 같은지 확인한 뒤 data/cache/deploy/<key>/models.pkl 로 저장.
  2) validation 클립마다 load_clip(max_frame=K) 로 프레임 ≤ K 만 읽어 retro(t0=K-3s, 라벨 있음)·
     now(t0=K, 라벨 없음) 샘플을 만든다.
  3) 점수: p_prior / p_cue / js, retro 는 nll_prior / nll_cue 도.
산출물: data/cache/keyframe/<key>/keyframe_scores.parquet, data/runs/<run>/keyframe_summary.csv
"""
import _bootstrap  # noqa: F401

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from nursurp.crossfit import fit_deploy, usable, ctx_frame
from nursurp.labels.classes import N_CLASSES
from nursurp.online.keyframe import KEY_FRAME_INDEX, keyframe_samples, score_keyframe
from nursurp.utils.cache import exists, read_parts, read_table, write_table
from nursurp.utils.cli import base_parser, setup, stage_path
from nursurp.utils.cfg import cfg_hash
from nursurp.utils.parallel import run_per_clip


def keyframe_part(args: tuple) -> dict:
    clip_dir, cfg, out_dir, key = args
    out = Path(out_dir) / f"part-{Path(clip_dir).name}.parquet"
    if exists(out):
        return {"cached": True}
    df = keyframe_samples(clip_dir, cfg, key)
    write_table(df, out)
    return {"n": len(df)}


def check_deploy(models: dict, s: pd.DataFrame, cfg: dict, keys: dict) -> pd.DataFrame:
    """배포 모델의 holdout 예측 == crossfit holdout 예측(model_fold == -1)."""
    rows = []
    for name, stage, fn in (("prior", "prior", "prior_probs.parquet"), ("cue", "cue", "cue_probs.parquet")):
        ref = read_table(stage_path(cfg, stage, keys[stage], fn))
        for at, (pm, cm) in models.items():
            K = N_CLASSES[at]
            r = ref[(ref["agent_type"] == at) & (ref["model_fold"] == -1)] if "agent_type" in ref else \
                ref[ref["model_fold"] == -1]
            d = s[(s["agent_type"] == at) & usable(s, cfg["labels"]["drop_ambiguous"]) & (s["fold"] == -1)]
            d = d.set_index("sample_id").loc[d["sample_id"].isin(r["sample_id"]).to_numpy()]
            r = r.set_index("sample_id").loc[d.index]
            P = pm.predict_proba(ctx_frame(d.reset_index(), at)) if name == "prior" else cm.predict_proba(d.reset_index())
            R = r[[f"p_{k}" for k in range(K)]].to_numpy()
            rows.append({"model": name, "agent_type": at, "n": len(d), "max_abs_diff": float(np.abs(P - R).max())})
    return pd.DataFrame(rows)


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--key-frame", type=int, default=KEY_FRAME_INDEX)
    a = ap.parse_args()
    cfg, keys, run_dir = setup(a)
    samples = stage_path(cfg, "samples", keys["samples"])
    s = read_table(samples / "samples.parquet")
    idx = read_table(samples / "clip_index.parquet")

    dkey = cfg_hash(keys["prior"], keys["cue"])
    dpath = stage_path(cfg, "deploy", dkey, "models.pkl")
    if dpath.exists():
        models = pickle.loads(dpath.read_bytes())
        print(f"배포 모델 캐시 사용: {dpath}")
    else:
        models = fit_deploy(s, cfg)
        chk = check_deploy(models, s, cfg, keys)
        print("배포 모델 vs crossfit holdout 예측:\n" + chk.to_string(index=False))
        if (chk["max_abs_diff"] > 1e-6).any():
            raise SystemExit("!! 배포 모델이 crossfit holdout 예측과 다릅니다 (재현 실패)")
        dpath.parent.mkdir(parents=True, exist_ok=True)
        dpath.write_bytes(pickle.dumps(models))
        print(f"→ {dpath}")

    val = idx[idx["split"] == "validation"]
    out = stage_path(cfg, "keyframe", cfg_hash(keys["samples"], a.key_frame))
    run_per_clip(keyframe_part, [(d, cfg, out / "parts", a.key_frame) for d in val["clip_dir"]],
                 workers=cfg["parallel"]["workers"], failure_log=run_dir / "failures_keyframe.jsonl",
                 desc="keyframe")
    kf = read_parts(out / "parts")
    kf = kf.merge(idx[["clip_token", "location"]].rename(columns={"location": "city"}), on="clip_token", how="left")
    sc = score_keyframe(kf, models)
    write_table(sc, out / "keyframe_scores.parquet")

    g = sc.groupby(["agent_type", "kind", "city"])
    summ = g.agg(clips=("clip_token", "nunique"), n=("sample_id", "size"), js_mean=("js", "mean"),
                 js_p90=("js", lambda x: x.quantile(0.9)), nll_prior=("nll_prior", "mean"),
                 nll_cue=("nll_cue", "mean")).reset_index()
    summ.to_csv(run_dir / "keyframe_summary.csv", index=False)
    print(f"validation 클립 {len(val)}개 중 key frame 샘플이 있는 클립 {sc['clip_token'].nunique()}개, "
          f"key frame 분포 {sc.groupby('clip_token')['key_frame'].first().value_counts().head(3).to_dict()}")
    print(summ.round(4).to_string(index=False))
    print(f"→ {out / 'keyframe_scores.parquet'}")


if __name__ == "__main__":
    main()
