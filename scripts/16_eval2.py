"""후속 연구 5단계 확인 평가: 새 평가 세트(eval2)에서 플래너 v2 와 Surprise 변형을 한 번 평가한다.

  python scripts/16_eval2.py --run eval2 --set paths.raw_root=data/raw/eval2
사전 등록: reports/prereg_eval2.md (가설·변형·기준·분석이 이 스크립트와 같아야 한다).
- 모델: 배포 모델(학습 fold 전체로 적합, data/cache/deploy/<key>/models.pkl). eval2 클립은 학습에 쓰지 않았다.
- 표시 임계값: 학습 fold OOF 점수의 90% 분위 (기존과 같음).
- 한 번만 실행: 결과 폴더에 eval2.done 이 있으면 거부한다. --smoke N 은 기존 개발 클립 N 개로 파이프라인만
  점검하며(결과는 의미 없음) 잠금을 만들지 않는다.
산출물: data/runs/<run>/eval2_results.parquet, eval2_tests.csv, eval2_verdict.json
"""
import _bootstrap  # noqa: F401

import json
import pickle
import time

import numpy as np
import pandas as pd

from nursurp.io.clip_index import build_clip_index
from nursurp.labels.classes import N_CLASSES
from nursurp.online.keyframe import KEY_FRAME_INDEX, future_samples, keyframe_samples_part, score_keyframe
from nursurp.planning.flags import clip_flags, oof_scores, thresholds
from nursurp.planning.nps import eval_clip_variants
from nursurp.utils.cache import read_table
from nursurp.utils.cfg import cfg_hash, resolve
from nursurp.utils.cfg import load_config
from nursurp.utils.cli import base_parser, setup, stage_keys, stage_path
from nursurp.utils.parallel import run_per_clip

NEAR = 10.0
FLAGS = {"cue": ("nll_cue", ["vehicle", "pedestrian"]), "prior": ("nll_prior", ["vehicle", "pedestrian"])}
NONINF = -0.01          # P3 비열등 한계 (NPS)


def boot_ci(x, rng, n):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 5:
        return np.nan, np.nan, np.nan, len(x)
    bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return float(x.mean()), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975)), len(x)


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--smoke", type=int, default=0, help="기존 개발 클립 N 개로 파이프라인 점검 (잠금 없음)")
    a = ap.parse_args()
    cfg, keys, run_dir = setup(a)
    lock = run_dir / "eval2.done"
    if lock.exists() and not a.smoke:
        raise SystemExit(f"!! 이미 실행됨 ({lock}). 사전 등록상 한 번만 평가한다.")
    pc = cfg["planning"]
    # 표시 임계값·배포 모델은 기존 학습 데이터 기준. 캐시 키에 paths.raw_root 가 들어가므로,
    # 평가 클립 위치(--set paths.raw_root=...)와 상관없이 학습 데이터 위치(configs/default.yaml)로 키를 만든다.
    train_root = load_config(resolve("configs/default.yaml"))["paths"]["raw_root"]
    keys = stage_keys({**cfg, "paths": {**cfg["paths"], "raw_root": train_root}})
    print(f"학습 캐시 키: samples {keys['samples']}, prior {keys['prior']}, cue {keys['cue']}")
    thr = thresholds(oof_scores(cfg, keys), pc["flag_quantile"])
    models = pickle.loads(stage_path(cfg, "deploy", cfg_hash(keys["prior"], keys["cue"]), "models.pkl").read_bytes())

    if a.smoke:
        smp = stage_path(cfg, "samples", keys["samples"])
        idx = read_table(smp / "clip_index.parquet")
        cf = read_table(smp / "samples.parquet").groupby("clip_token")["fold"].first()
        idx = idx[(idx["split"] == "train") & idx["clip_token"].map(cf).eq(0)].head(a.smoke)
    else:
        idx = build_clip_index(resolve(cfg["paths"]["raw_root"]), cfg["schema"])
    if idx.empty:
        raise SystemExit("클립 없음")
    print(f"평가 클립 {len(idx)}개, 도시 {idx['location'].value_counts().to_dict()}")
    W = cfg["parallel"]["workers"]
    items = [(d, cfg, KEY_FRAME_INDEX) for d in idx["clip_dir"]]
    kf = score_keyframe(pd.concat([p for p in run_per_clip(keyframe_samples_part, items, workers=W, desc="keyframe")
                                   if len(p)], ignore_index=True), models)
    fut = score_keyframe(pd.concat([p for p in run_per_clip(future_samples, items, workers=W, desc="future")
                                    if len(p)], ignore_index=True), models)
    flags = clip_flags(kf, thr, FLAGS, matched_random=True)
    t = np.array([thr[(at, "nll_cue")] for at in fut["agent_type"]], float)
    tg = fut[fut["nll_cue"].to_numpy(float) >= t].groupby("clip_token")["track_id"].apply(set).to_dict()
    now = kf[kf["kind"] == "now"]
    jobs = []
    for r in idx.itertuples(index=False):
        fl = flags.get(r.clip_token, {})
        nr = now[now["clip_token"] == r.clip_token]
        pcue = {row.track_id: (row.agent_type, [getattr(row, f"p_cue_{c}") for c in range(N_CLASSES[row.agent_type])])
                for row in nr.itertuples(index=False)}
        V = {"constant_velocity": (False, []), "v1_base": (False, []), "v2_base": ("v2:base", [])}
        for s in FLAGS:
            V[f"v2_wpass_{s}"] = ("v2:widen_pass", sorted(fl.get(s, ())))
            V[f"v2_rand_wpass_{s}"] = ("v2:widen_pass", sorted(fl.get(f"rand_{s}", ())))
        jobs.append((r.clip_dir, cfg, V, pc.get("params") or None, tg.get(r.clip_token, set()), NEAR, pcue))
    t0 = time.time()
    res = run_per_clip(eval_clip_variants, jobs, workers=W, failure_log=run_dir / "failures_eval2.jsonl", desc="eval2")
    df = pd.DataFrame([x for rr in res for x in rr])
    df = df.merge(idx[["clip_dir", "location"]].rename(columns={"location": "city"}), on="clip_dir", how="left")
    df.to_parquet(run_dir / "eval2_results.parquet")
    ok = df[df["error"].isna()].copy()
    ok["static_fault"] = (ok["collision_target"] == "static").astype(float)
    near = ok[ok.variant == "v2_base"].set_index("clip_token")["n_targets_near"]
    has = set(near[near > 0].index)
    print(f"채점 오류 {df[df.error.notna()].clip_dir.nunique()}개, 대상이 경로 근처인 클립 {len(has)}개, {time.time() - t0:.0f}s")

    rng = np.random.default_rng(cfg["seed"])
    tests = []

    def add(tid, kind, city, subset, v, ref, metric, g):
        w = g.pivot_table(index="clip_token", columns="variant", values=metric) if len(g) else pd.DataFrame()
        if v in w.columns and ref in w.columns:
            m, lo, hi, n = boot_ci((w[v] - w[ref]).to_numpy(float), rng, pc["n_boot"])
        else:
            m, lo, hi, n = np.nan, np.nan, np.nan, 0
        tests.append({"test": tid, "kind": kind, "city": city, "subset": subset, "variant": v, "ref": ref,
                      "metric": metric, "n_clips": n, "delta": m, "ci_lo": lo, "ci_hi": hi})

    cities = [("pooled", ok)] + list(ok.groupby("city"))
    nt = ok[ok.clip_token.isin(has)]
    # 주 가설
    for city, g in list(ok.groupby("city")):
        add("P1", "primary", city, "all", "v2_base", "v1_base", "planning_score", g)
    add("P2a", "primary", "pooled", "near_target", "v2_wpass_cue", "v2_rand_wpass_cue", "min_gap", nt)
    add("P2b", "primary", "pooled", "near_target", "v2_wpass_cue", "v2_rand_wpass_cue", "tet", nt)
    add("P3", "primary", "pooled", "all", "v2_wpass_cue", "v2_base", "planning_score", ok)
    # 보조
    for city, g in cities:
        for m in ("static_fault", "s_collision", "s_progress", "s_human"):
            add("S1", "secondary", city, "all", "v2_base", "v1_base", m, g)
        gn = g[g.clip_token.isin(has)]
        for m in ("min_gap", "min_ttc", "tet", "progress", "planning_score"):
            add("S2", "secondary", city, "near_target", "v2_wpass_cue", "v2_rand_wpass_cue", m, gn)
            add("S3", "secondary", city, "near_target", "v2_wpass_prior", "v2_rand_wpass_prior", m, gn)
        add("S4", "secondary", city, "all", "v2_base", "constant_velocity", "planning_score", g)
    tt = pd.DataFrame(tests)
    tt.to_csv(run_dir / "eval2_tests.csv", index=False)

    def row(tid, city="pooled"):
        return tt[(tt.test == tid) & (tt.city == city)].iloc[0]
    p1 = {c: bool(row("P1", c).ci_lo > 0) for c in ok["city"].unique()}
    verdict = {
        "P1_v2_beats_v1_each_city": p1, "P1_pass": all(p1.values()),
        "P2a_min_gap_up": bool(row("P2a").ci_lo > 0), "P2b_tet_down": bool(row("P2b").ci_hi < 0),
        "P2_pass": bool(row("P2a").ci_lo > 0 and row("P2b").ci_hi < 0),
        "P3_noninferior": bool(row("P3").ci_lo > NONINF),
        "n_clips": int(ok.clip_token.nunique()), "n_near_target_clips": len(has), "smoke": bool(a.smoke),
    }
    (run_dir / "eval2_verdict.json").write_text(json.dumps(verdict, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.set_option("display.width", 220)
    print(tt[tt.kind == "primary"].round(4).to_string(index=False))
    print(json.dumps(verdict, indent=2, ensure_ascii=False))
    if not a.smoke:
        lock.write_text(time.strftime("%Y-%m-%d %H:%M:%S"), encoding="utf-8")


if __name__ == "__main__":
    main()
