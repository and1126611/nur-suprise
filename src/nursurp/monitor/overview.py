"""단순 모니터링 화면(monitoring/monitor.html)용 요약 데이터.

collect_run("main") 결과를 다시 묶고, 미니 폐루프·실행 로그를 더한다. 읽기 전용.
블라인드 검토가 끝나기 전에는 클립별 순위·방법 대응을 담지 않는다 (집계만).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from nursurp.monitor.collect import _clean, _csv, _json, _gates, collect_run, list_runs
from nursurp.monitor.surprise_v2 import collect_method, collect_surprise_v2

CITY = {"las vegas": "LV", "us pa pittsburgh hazelwood": "PIT"}
TYPE = {"vehicle": "차량", "pedestrian": "보행자"}
MINILOOP_RUN = "miniloop"
LOCKS = [("eval2 확인 평가", "eval2/eval2.done"), ("H5 확인 실험", "confirm_h5/h5_confirm.done"),
         ("미니 폐루프 확인", "miniloop/miniloop.done")]

# 단계 묶음: 원 연구 / 후속 연구 / 확장
GROUP = {0: "원 연구", 1: "원 연구", "2–3": "원 연구", 4: "원 연구", 5: "원 연구", 6: "원 연구",
         "후속 3": "후속 연구", "후속 4": "후속 연구", "후속 5": "후속 연구", "eval2": "후속 연구",
         "miniloop": "후속 연구", "다음": "확장"}


def _miniloop(runs_root: Path) -> dict | None:
    d = runs_root / MINILOOP_RUN
    v = _json(d / "verdict.json")
    if not v:
        return None
    out = {"verdict": v, "locked": (d / "miniloop.done").exists(), "tests": _csv(d / "tests.csv"),
           "sensitivity": _csv(d / "tests_sensitivity.csv")}
    rp = d / "results.parquet"
    if rp.exists():
        r = pd.read_parquet(rp, columns=["agent_mode", "variant", "log_offroad_frac", "collision_at_fault", "near_event",
                                         "min_gap_tgt", "progress_ratio", "nps_log_planning_score", "nps_sim_planning_score"])
        r = r[r.log_offroad_frac <= 0.5]
        g = (r.groupby(["agent_mode", "variant"])
             .agg(n=("variant", "size"), at_fault=("collision_at_fault", "mean"), near=("near_event", "mean"),
                  progress=("progress_ratio", "median"), nps_log=("nps_log_planning_score", "mean"),
                  nps_sim=("nps_sim_planning_score", "mean"))
             .reset_index())
        out["variants"] = _clean(g.to_dict("records"))
    return out


def _stages(run: dict, ml: dict | None) -> list[dict]:
    gates = _gates(run)
    if ml:
        v = ml["verdict"]
        ok = [k for k in ("M1_pass", "M2_pass", "M3_pass") if v.get(k)]
        st = "pass" if len(ok) == 3 else ("partial" if ok else "fail")
        g = {"day": "miniloop", "title": "미니 폐루프 확인", "status": st,
             "metric": " · ".join(f"{k[:2]} {'통과' if v.get(k) else '불통과'}" for k in ("M1_pass", "M2_pass", "M3_pass")),
             "detail": f"M1 +{v['M1']['delta']:.3f} m [{v['M1']['ci_lo']:+.3f}, {v['M1']['ci_hi']:+.3f}]", "hint": ""}
        i = next((i for i, x in enumerate(gates) if x["day"] == "다음"), len(gates))
        gates.insert(i, g)
    for x in gates:
        x["group"] = GROUP.get(x["day"], "기타")
    return gates


def _kpis(run: dict, stages: list[dict], ml: dict | None) -> list[dict]:
    s = run.get("samples_summary") or {}
    counts = {k: sum(x["status"] == k for x in stages) for k in ("pass", "partial", "fail", "pending")}
    hc = ((run.get("h5_confirm") or {}).get("verdict") or {}).get("types") or {}
    k = [{"label": "데이터", "value": f"{s.get('n_clips', 0):,} 클립",
          "sub": f"샘플 {s.get('n_samples', 0) / 1e3:,.0f}k · 도시 {len(s.get('clips_by_location', {}))}개"},
         {"label": "단계 판정", "value": f"{counts['pass']} / {len(stages)} 통과",
          "sub": f"부분 {counts['partial']} · 불통과 {counts['fail']} · 대기 {counts['pending']}"}]
    if hc:
        pe = np.mean([v["means"]["G_prior_excess"] for v in hc.values()])
        ce = np.mean([v["means"]["G_cue_excess"] for v in hc.values()])
        k.append({"label": "H5 도시 교체 비용", "value": f"{pe * 1e3:.1f} mnats",
                  "sub": f"사전확률 항 (단서 항 {ce * 1e3:.1f}) · 확인 {sum(v['h5_confirmed'] for v in hc.values())}/{len(hc)} 유형"})
    if ml:
        m1 = ml["verdict"]["M1"]
        k.append({"label": "미니 폐루프 M1", "value": f"{m1['delta']:+.3f} m",
                  "sub": f"95% CI [{m1['ci_lo']:+.3f}, {m1['ci_hi']:+.3f}] · 대상 {m1['n_clips']}개"})
    return k


def _effects(run: dict, ml: dict | None) -> list[dict]:
    """Surprise 반응 − 무작위 반응, 표시 객체 최소 간격 차이 (m)."""
    out = []
    for t in (run.get("eval2") or {}).get("tests") or []:
        if t.get("test") == "P2a" and t.get("city") == "pooled":
            out.append({"label": "eval2 개루프", "group": "개루프", **{k: t[k] for k in ("delta", "ci_lo", "ci_hi", "n_clips")}})
    if ml:
        rows = [r for r in (ml["tests"] or []) if r["test"] == "M1" and r["city"] == "pooled"]
        name = {"reactive": "폐루프 · 반응형 (주)", "reactive_veh": "폐루프 · 차량만 반응", "replay": "폐루프 · 순수 재생"}
        for r in rows:
            out.append({"label": name.get(r["agent_mode"], r["agent_mode"]), "group": "폐루프",
                        "primary": r["kind"] == "primary", **{k: r[k] for k in ("delta", "ci_lo", "ci_hi", "n_clips")}})
    return out


def _decomp(run: dict) -> list[dict]:
    """H5 확인: 도착 도시별 사전확률 항·단서 항 교체 비용."""
    hc = ((run.get("h5_confirm") or {}).get("verdict") or {}).get("types") or {}
    out = []
    for t in ("vehicle", "pedestrian"):
        m = (hc.get(t) or {}).get("means") or {}
        for c, short in CITY.items():
            if f"G_prior_to_{c}" in m:
                out.append({"type": TYPE[t], "city": short, "prior": m[f"G_prior_to_{c}"], "cue": m[f"G_cue_to_{c}"]})
    return out


def _logs(runs_root: Path, n: int = 12) -> list[dict]:
    files = sorted(runs_root.glob("*.log"), key=lambda f: f.stat().st_mtime, reverse=True)[:n]
    out = []
    for f in files:
        try:
            tail = f.read_bytes()[-4000:].decode("utf-8", "replace").replace("\r", "\n").strip().splitlines()
        except OSError:
            tail = []
        tail = [l for l in tail if l.strip() and "it/s]" not in l and "s/it]" not in l][-3:]
        out.append({"file": f.name, "updated": f.stat().st_mtime, "size": f.stat().st_size, "tail": tail})
    return out


def _errors(runs_root: Path) -> list[dict]:
    out = []
    for f in sorted(runs_root.glob("*/errors.jsonl")):
        n = sum(1 for l in f.read_text(encoding="utf-8").splitlines() if l.strip())
        out.append({"run": f.parent.name, "n": n})
    return out


def collect_monitor(runs_root: Path, cache_root: Path, n_clips_min=None) -> dict:
    run = collect_run(runs_root, cache_root, "main", n_clips_min)
    ml = _miniloop(runs_root)
    stages = _stages(run, ml)
    s = run.get("samples_summary") or {}
    sc = run.get("score_summary") or {}
    rv = run.get("review") or {}
    review = None
    if rv:
        last = rv["interim"][-1]["summary"] if rv.get("interim") else {}
        review = {"n_done": rv["n_done"], "n_total": rv["n_total"], "n_locked": rv.get("n_locked", 0),
                  "verdict_counts": rv["verdict_counts"], "complete": rv["complete"],
                  "interim": last.get("pooled_equal_weight")}
    return _clean({
        "generated": time.time(),
        "stages": stages,
        "kpis": _kpis(run, stages, ml),
        "js_hist": sc.get("js_hist"), "js_threshold": sc.get("threshold"), "js_top": {"k": sc.get("k_top"), "frac": sc.get("top_frac"),
                                                                                     "n": sc.get("n_clips")},
        "top_quadrants": sc.get("top_quadrants"),
        "effects": _effects(run, ml),
        "decomp": _decomp(run),
        "data": {"clips_by_city": {CITY.get(k, k): v for k, v in (s.get("clips_by_location") or {}).items()},
                 "samples_by_type": {TYPE.get(k, k): v for k, v in (s.get("n_by_type") or {}).items()},
                 "holdout_samples": s.get("holdout_samples"), "ambiguous_rate": s.get("ambiguous_rate"),
                 "track_continuity": s.get("track_continuity_median"),
                 "label_dist": run.get("label_dist"), "review": review},
        "transfer": {"h5": (run.get("h5_confirm") or {}).get("verdict"), "loco": run.get("loco_summary"), "odd": run.get("odd")},
        "planning": {"eval2": (run.get("eval2") or {}).get("verdict"), "eval2_tests": (run.get("eval2") or {}).get("tests"),
                     "miniloop": ml, "nps_validation": run.get("nps_summary")},
        "surprise_v2": collect_surprise_v2(runs_root),
        "method": collect_method(),
        "log": {"runs": list_runs(runs_root), "logs": _logs(runs_root), "errors": _errors(runs_root),
                "locks": [{"name": n, "path": p, "locked": (runs_root / p).exists(),
                           "time": (runs_root / p).stat().st_mtime if (runs_root / p).exists() else None} for n, p in LOCKS]},
    })
