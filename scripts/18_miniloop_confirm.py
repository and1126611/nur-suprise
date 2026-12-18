"""미니 폐루프 확인 실행: eval2 클립에서 사전 등록(reports/prereg_miniloop.md)대로 한 번만 실행하고 판정한다.

  python scripts/18_miniloop_confirm.py              # 확인 실행 (잠금: data/runs/miniloop/miniloop.done)
  python scripts/18_miniloop_confirm.py --smoke 12   # 개발 클립 12개로 파이프라인만 점검 (data/runs/miniloop_smoke, 잠금 없음)

고정 내용: 변형 V0~V4 (src/nursurp/sim/surprise.py), 상대 모드 reactive(주)·replay·reactive_veh(민감도),
설정 configs/miniloop.yaml, 분석 src/nursurp/sim/analysis.py (주 지표 min_gap_tgt), 부트스트랩 2,000회 seed 20261213.
"""
import _bootstrap  # noqa: F401

import argparse
import json
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from nursurp.sim.analysis import analyze
from nursurp.sim.runner import run_clip
from nursurp.utils.cfg import load_config, resolve

VARIANTS = ["V0", "V1", "V2", "V3", "V4"]
MODES = ["reactive", "replay", "reactive_veh"]
PRIMARY = "min_gap_tgt"
SEED = 20261213
N_BOOT = 2000
NONINF = -0.05


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args()
    cfg = load_config("configs/miniloop.yaml")
    out = resolve("data/runs/miniloop_smoke" if a.smoke else "data/runs/miniloop")
    out.mkdir(parents=True, exist_ok=True)
    lock = out / "miniloop.done"
    if lock.exists() and not a.smoke:
        raise SystemExit(f"!! 이미 실행됨 ({lock}). 사전 등록상 한 번만 실행한다.")
    if a.smoke:
        clips = pd.read_csv(resolve("data/runs/miniloop_dev/dev_clips.csv"))["clip_dir"].head(a.smoke).tolist()
    else:
        from nursurp.io.clip_index import build_clip_index
        idx = build_clip_index(resolve("data/raw/eval2"), cfg["schema"])
        clips = idx["clip_dir"].tolist()
        print(f"eval2 클립 {len(clips)}개, 도시 {idx['location'].value_counts().to_dict()}")
    rows, cols, evs, errs = [], [], [], []
    t0 = time.time()
    with ProcessPoolExecutor(a.workers or int(cfg["miniloop"]["workers"])) as ex:
        futs = {ex.submit(run_clip, (d, VARIANTS, MODES)): d for d in clips}
        for i, fu in enumerate(as_completed(futs), 1):
            try:
                r, c, e = fu.result()
                rows += r
                cols += c
                evs += e
            except Exception:  # noqa: BLE001
                errs.append({"clip_dir": futs[fu], "error": traceback.format_exc()[-2000:]})
            if i % 25 == 0 or i == len(futs):
                print(f"{i}/{len(futs)} 클립, 오류 {len(errs)}, {time.time() - t0:.0f}s", flush=True)
    res, ev = pd.DataFrame(rows), pd.DataFrame(evs)
    res.to_parquet(out / "results.parquet", index=False)
    pd.DataFrame(cols).to_parquet(out / "collisions.parquet", index=False)
    ev.to_parquet(out / "m3_events.parquet", index=False)
    with open(out / "errors.jsonl", "w") as f:
        for e in errs:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    tt, info = analyze(res, ev, seed=SEED, n_boot=N_BOOT, primary_metric=PRIMARY)
    # 민감도: ego 움직임이 어색한 클립 제외, 로그 이탈 10 m 이하 층
    sens = {}
    for name, keep in (("no_implausible", ~res.groupby("clip_token")["implausible"].transform("max").astype(bool)),
                       ("log_dev_le_10m", res.groupby("clip_token")["max_log_dev"].transform("max") <= 10.0)):
        t2, _ = analyze(res[keep], None, seed=SEED, n_boot=N_BOOT, primary_metric=PRIMARY)
        t2["sensitivity"] = name
        sens[name] = t2
    tt.to_csv(out / "tests.csv", index=False)
    pd.concat(sens.values()).to_csv(out / "tests_sensitivity.csv", index=False)

    def get(test, mode="reactive", city="pooled"):
        m = tt[(tt.test == test) & (tt.agent_mode == mode) & (tt.city == city)]
        return m.iloc[0] if len(m) else None
    m1, m2 = get("M1"), get("M2")
    m3 = info.get("M3_reactive", {})
    verdict = {
        "M1_pass": bool(m1 is not None and m1.ci_lo > 0), "M1": None if m1 is None else m1[["delta", "ci_lo", "ci_hi", "n_clips"]].to_dict(),
        "M2_pass": bool(m2 is not None and m2.ci_lo > NONINF), "M2": None if m2 is None else m2[["delta", "ci_lo", "ci_hi", "n_clips"]].to_dict(),
        "M3_pass": bool(m3 and m3.get("ci_lo", -1) > 0), "M3": m3,
        "M4_same_direction": {c: (None if get("M4", city=c) is None else float(np.sign(get("M4", city=c).delta)))
                              for c in ("las_vegas", "pittsburgh")},
        **{k: v for k, v in info.items() if not k.startswith("M3")}, "n_errors": len(errs), "smoke": bool(a.smoke),
    }
    (out / "verdict.json").write_text(json.dumps(verdict, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    pd.set_option("display.width", 220)
    print(tt[tt.kind.isin(["primary", "sensitivity"])].round(4).to_string(index=False))
    print(json.dumps(verdict, indent=2, ensure_ascii=False, default=float))
    if not a.smoke:
        lock.write_text(time.strftime("%Y-%m-%d %H:%M:%S"), encoding="utf-8")


if __name__ == "__main__":
    main()
