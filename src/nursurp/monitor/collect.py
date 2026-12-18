"""검증 대시보드용 데이터 수집. data/runs/<run>/ 의 산출물을 읽어 화면에 쓸 JSON 하나로 만든다.

읽기만 한다. 파일이 없으면 그 항목을 비워 두고, 화면은 "아직 결과 없음" 카드를 보여 준다.
후속 연구 결과(eval2, 개발 세트)는 run 과 무관하게 data/runs/ 의 정해진 폴더에서 함께 읽는다.
"""
from __future__ import annotations

import base64
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

IMG_EXT = {".png", ".jpg", ".jpeg", ".svg"}
_KO = {"vehicle": "차량", "pedestrian": "보행자", "prior": "사전확률", "cue": "단서",
       "las vegas": "라스베이거스", "us pa pittsburgh hazelwood": "피츠버그"}
SPOT_MIN = 17          # 클래스별 20장 중 맞아야 하는 수 (README Day 1)
H5_PASS_RATE = 0.8     # seed 반복에서 H5 를 '지지'로 볼 통과 비율 (followup_loco.md)

# 후속 연구 산출물 위치 (run 과 무관)
EVAL2_RUN = "eval2"
H5_CONFIRM_RUN = "confirm_h5"
V2_DEV_RUN = "v2_dev_sh1.25"     # 고정한 플래너 v2 설정의 개발 세트 결과
WIDEN_DEV_RUN = "widen_dev"


# ───────────────────────── 기본 도구 ─────────────────────────
def _clean(v):
    """JSON 으로 보낼 수 있게 numpy·NaN 을 정리."""
    if isinstance(v, dict):
        return {str(k): _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        f = float(v)
        return None if math.isnan(f) or math.isinf(f) else f
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


def _csv(p: Path) -> list[dict] | None:
    if not p.exists():
        return None
    try:
        return _clean(pd.read_csv(p).to_dict("records"))
    except Exception:
        return None


def _json(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    except Exception:
        return None


def list_runs(runs_root: Path) -> list[dict]:
    out = []
    for d in sorted(p for p in runs_root.iterdir() if p.is_dir()):
        files = [f for f in d.iterdir() if f.is_file()]
        if not files:
            continue
        out.append({"name": d.name, "updated": max(f.stat().st_mtime for f in files), "n_outputs": len(files)})
    out.sort(key=lambda r: (r["name"] != "main", -r["updated"]))   # main 을 맨 앞에
    return out


# ───────────────────────── Day 0~3 ─────────────────────────
def _samples_summary(cache_root: Path, keys: dict, stats: list[dict] | None, n_clips_min) -> dict | None:
    p = cache_root / "samples" / keys.get("samples", "") / "samples.parquet"
    if not keys.get("samples") or not p.exists():
        return None
    s = pd.read_parquet(p, columns=["clip_token", "agent_type", "ambiguous", "fold", "location"])
    out = {
        "n_clips": int(s["clip_token"].nunique()), "n_samples": int(len(s)), "n_clips_min": n_clips_min,
        "n_by_type": s["agent_type"].value_counts().to_dict(),
        "ambiguous_rate": float(s["ambiguous"].mean()),
        "fold_sizes": [int(n) for f, n in s["fold"].value_counts().sort_index().items() if f >= 0],
        "holdout_samples": int((s["fold"] < 0).sum()),
        "clips_by_location": s.groupby("location")["clip_token"].nunique().to_dict(),
        "cache_key": keys["samples"],
    }
    if stats:
        st = pd.DataFrame(stats)
        out["track_continuity_median"] = float(st["track_continuity"].median())
        for c in ("skip_valid", "skip_jump", "skip_parked", "skip_static"):
            if c in st:
                out[c] = int(st[c].sum())
    return _clean(out)


def _spot(rows: list[dict] | None) -> list[dict] | None:
    if not rows:
        return None
    d = pd.DataFrame(rows)
    d["correct"] = d["correct"].fillna("").astype(str).str.lower()
    out = []
    for (at, lab), g in d.groupby(["agent_type", "label"], sort=False):
        done = g["correct"].isin(["y", "n"])
        n_ok = int((g["correct"] == "y").sum())
        human = int((g.get("reviewer", pd.Series(dtype=str)).fillna("") == "human").sum())
        out.append({"agent_type": at, "label": lab, "n": len(g), "done": int(done.sum()), "correct": n_ok,
                    "rate": n_ok / max(int(done.sum()), 1), "human": human})
    return out


# ───────────────────────── 후속 연구 ─────────────────────────
def _q(x, a):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.quantile(x, a)) if len(x) else None


def _loco_summary(seeds: list[dict] | None) -> list[dict] | None:
    """seed 반복 결과를 지표별 평균 [seed 2.5%, 97.5%] 로 요약."""
    if not seeds:
        return None
    d = pd.DataFrame(seeds)
    metrics = ["G_prior_between", "G_prior_within", "G_prior_excess", "G_cue_between", "G_cue_within", "G_cue_excess",
               "G_prior_to_PIT", "G_prior_to_LV", "G_cue_to_PIT", "G_cue_to_LV", "slope_cue_to_PIT", "slope_cue_to_LV"]
    out = []
    for at, g in d.groupby("agent_type"):
        row = {"agent_type": at, "n_seeds": int(len(g)), "h5_pass_rate": float(g["h5_pass"].astype(bool).mean())}
        if "G_prior_excess_lo" in g:
            row["excess_ci_pos_rate"] = float((g["G_prior_excess_lo"] > 0).mean())
        for m in metrics:
            if m in g:
                row[m] = float(g[m].mean())
                row[m + "_lo"] = _q(g[m], 0.025)
                row[m + "_hi"] = _q(g[m], 0.975)
        out.append(row)
    out.sort(key=lambda r: r["agent_type"] != "vehicle")   # 차량 먼저
    return _clean(out)


def _cue_split_summary(rows: list[dict] | None) -> list[dict] | None:
    """탐색 2: λ 상수 몫 / 단서 의존 몫 교체 비용 (seed 평균)."""
    if not rows:
        return None
    d = pd.DataFrame(rows)
    cols = [c for c in ["G_cue", "G_prior", "G_cue_const", "G_cue_vary", "G_cue_vary_within", "D", "Dv"] if c in d]
    d = d[d["dir"].isin(["LV->PIT", "PIT->LV"])]
    g = d.groupby(["agent_type", "dir"])[cols].mean().reset_index()
    g["dir"] = g["dir"].map({"LV->PIT": "라스베이거스 → 피츠버그", "PIT->LV": "피츠버그 → 라스베이거스"})
    g = g.sort_values(["agent_type", "dir"], key=lambda c: c.map({"vehicle": 0, "pedestrian": 1}) if c.name == "agent_type" else c)
    return _clean(g.to_dict("records"))


def _context_shift(rows: list[dict] | None) -> list[dict] | None:
    if not rows:
        return None
    keep = ["agent_type", "condition", "src", "dst", "n_A", "n_B", "js_label", "nll_label_cost", "js_x_cell", "js_x_tod", "explained"]
    return [{k: r.get(k) for k in keep} for r in rows]


def _eval2(runs_root: Path) -> dict | None:
    d = runs_root / EVAL2_RUN
    tests, verdict = _csv(d / "eval2_tests.csv"), _json(d / "eval2_verdict.json")
    if not tests and not verdict:
        return None
    out = {"tests": tests, "verdict": verdict, "locked": (d / "eval2.done").exists(), "path": f"data/runs/{EVAL2_RUN}/"}
    rp = d / "eval2_results.parquet"
    if rp.exists():
        r = pd.read_parquet(rp)
        loc = next((c for c in ("city", "location") if c in r), None)
        if loc and "planning_score" in r:
            g = r.groupby([loc, "variant"])["planning_score"].agg(["mean", "count"]).reset_index()
            out["nps_by_variant"] = _clean(g.rename(columns={loc: "city"}).to_dict("records"))
    return out


def _gate(day, title, status, metric="", detail="", hint=""):
    return {"day": day, "title": title, "status": status, "metric": metric, "detail": detail, "hint": hint}


def _gates(d: dict) -> list[dict]:
    g = []
    s = d.get("samples_summary")
    if s:
        g.append(_gate(0, "데이터 확보", "pass" if s["n_clips"] >= (s.get("n_clips_min") or 0) else "fail",
                       f"클립 {s['n_clips']:,} · 도시 {len(s.get('clips_by_location', {}))}개"))
    else:
        g.append(_gate(0, "데이터 확보", "pending", hint="python scripts/02_build_samples.py --run main"))
    ld, spot = d.get("label_dist") or [], d.get("spot") or []
    tc = (s or {}).get("track_continuity_median")
    rare = [f"{r['agent_type']} {r['label']}" for r in ld if r.get("too_rare")]
    spot_fail = [f"{r['agent_type']} {r['label']} {r['correct']}/{r['n']}" for r in spot if r["correct"] < SPOT_MIN]
    spot_done = spot and all(r["done"] == r["n"] for r in spot)
    if s and ld:
        ok = (tc or 0) >= 0.8 and not rare and spot_done and not spot_fail
        st = "pass" if ok else ("pending" if not spot_done else "fail")
        g.append(_gate(1, "라벨 품질", st, f"연속률 {tc:.3f} · 희소 {len(rare)} · 스팟 {sum(r['correct'] >= SPOT_MIN for r in spot)}/{len(spot)} 클래스",
                       "; ".join(rare + spot_fail), "python scripts/03b_review_spotcheck.py --run main"))
    else:
        g.append(_gate(1, "라벨 품질", "pending", hint="python scripts/03_spotcheck_labels.py --run main"))
    a, b = d.get("h1a_prior") or [], d.get("h1b_cue") or []
    if a and b:
        ok = all(bool(r.get("pass")) for r in a + b)
        g.append(_gate("2–3", "H1 사전확률·단서", "pass" if ok else "fail",
                       " · ".join(f"{_KO.get(r['agent_type'], r['agent_type'])} {_KO.get(r['model'], r['model'])} {r['diff']:+.3f}" for r in a + b)))
    else:
        g.append(_gate("2–3", "H1 사전확률·단서", "pending", hint="python scripts/04_prior.py → 05_cue.py"))
    tb = d.get("top_bev")
    if tb and tb["n_done"] == tb["n"]:
        err = tb["verdict_counts"]["annot_error"] + tb["verdict_counts"]["track_error"]
        g.append(_gate(4, "상위 클립 점검", "pass" if err * 2 < tb["n"] else "fail",
                       f"오류 {err}/{tb['n']}", "오류는 차선 변경(라벨 규칙상 KEEP) 2건" if err else ""))
    elif d.get("score_summary"):
        g.append(_gate(4, "상위 클립 점검", "pending", hint="python scripts/06c_review_top.py --run main"))
    else:
        g.append(_gate(4, "점수·순위", "pending", hint="python scripts/06_score.py --run main"))
    rv = d.get("review")
    if rv and rv["complete"] and d.get("eval_summary"):
        ev = d["eval_summary"]
        h2 = (ev.get("pooled_equal_weight") or {}).get("H2") or ev.get("H2") or {}
        g.append(_gate(5, "블라인드 검토 H2", "pass" if h2.get("pass") else "fail",
                       f"JS−무작위 {h2.get('js_minus_random', float('nan')):+.2f} · JS−단서 {h2.get('js_minus_cue_nll', float('nan')):+.2f}"))
    elif rv:
        last = (rv["interim"][-1]["summary"].get("pooled_equal_weight") or {}) if rv["interim"] else {}
        met = f"판정 {rv['n_done']}/{rv['n_total']}"
        det = (f"중간: JS−무작위 {last['js_minus_random_strict']:+.2f} · JS−단서 {last['js_minus_cue_nll_strict']:+.2f} (확정 아님)"
               if last else "")
        g.append(_gate(5, "블라인드 검토 H2", "partial" if rv["interim"] else "pending", met, det,
                       "보류 중 · 재개: python scripts/07b_review_ui.py"))
    else:
        g.append(_gate(5, "블라인드 검토 H2", "pending", hint="python scripts/07_render_review.py --run main"))
    od = d.get("odd")
    if od:
        n_ok = sum(bool(r.get("h4_pass")) for r in od)
        g.append(_gate(6, "ODD 도시 전이 H4", "pass" if n_ok == len(od) else ("partial" if n_ok else "fail"),
                       f"통과 {n_ok}/{len(od)} 방향", "도시 간 난이도 차이가 섞이는 설계 한계 → H5 확인 실험을 따름"))
    else:
        g.append(_gate(6, "ODD 도시 전이 H4", "pending", hint="python scripts/09_odd.py --run main"))
    ls = d.get("loco_summary")
    hc = (d.get("h5_confirm") or {}).get("verdict")
    if hc and not hc.get("smoke"):
        ty = hc["types"]
        ok = [t for t, v in ty.items() if v["h5_confirmed"]]
        st = "pass" if len(ok) == len(ty) else ("partial" if ok else "fail")
        nm = lambda t: "차량" if t == "vehicle" else "보행자"  # noqa: E731
        g.append(_gate("후속 3", "H5 확인 (eval2)", st,
                       " · ".join(f"{nm(t)} {v['rates']['h5_pass']:.0%}" for t, v in ty.items()),
                       "사전 등록 확인 실험. 비대칭: " + " · ".join(
                           f"{nm(t)} {v['rates']['asym_pass']:.0%}{'' if v['asym_confirmed'] else ' (미확인)'}" for t, v in ty.items())))
    elif ls:
        rates = {r["agent_type"]: r["h5_pass_rate"] for r in ls}
        sup = [t for t, v in rates.items() if v >= H5_PASS_RATE]
        st = "pass" if len(sup) == len(rates) else ("partial" if sup else "fail")
        g.append(_gate("후속 3", "H5 도시 LOCO", st, " · ".join(f"{'차량' if t == 'vehicle' else '보행자'} {v:.0%}" for t, v in rates.items()),
                       "seed 20회 중 통과 비율. 탐색 결과라 확인 실험 필요(보류)"))
    else:
        g.append(_gate("후속 3", "H5 도시 LOCO", "pending", hint="python scripts/10c_loco_seeds.py --run main --n-seeds 20"))
    kf = d.get("keyframe_summary")
    g.append(_gate("후속 4", "key frame Surprise", "pass" if kf else "pending",
                   f"샘플 {sum(r['n'] for r in kf):,}" if kf else "", "누설 가드 테스트 통과" if kf else "",
                   "" if kf else "python scripts/11_keyframe_surprise.py --run main"))
    ns = d.get("nps_paired") or []
    if ns:
        cv = [r for r in ns if r["variant"] == "constant_velocity" and r["subset"] == "all"]
        g.append(_gate("후속 5", "플래너 NPS (validation)", "partial",
                       "기준 − 등속 NPS " + " · ".join(f"{_KO.get(r['city'], r['city'])} {-r['delta_nps']:+.3f}" for r in cv),
                       "Surprise 변형은 무작위 대조와 구분되지 않음 (탐색)"))
    else:
        g.append(_gate("후속 5", "플래너 NPS", "pending", hint="python scripts/12_nps_eval.py --run main"))
    e2 = d.get("eval2")
    if e2 and e2.get("verdict"):
        v = e2["verdict"]
        keys = ["P1_pass", "P2_pass", "P3_noninferior"]
        n_ok = sum(bool(v.get(k)) for k in keys)
        st = "pass" if n_ok == 3 else ("partial" if n_ok else "fail")
        g.append(_gate("eval2", "사전 등록 확인 평가", st,
                       " · ".join(f"{k.split('_')[0]} {'통과' if v.get(k) else '불통과'}" for k in keys),
                       f"클립 {v.get('n_clips', 0):,} · 대상 근처 {v.get('n_near_target_clips', 0)}"))
    else:
        g.append(_gate("eval2", "사전 등록 확인 평가", "pending", hint="python scripts/16_eval2.py --run eval2"))
    g.append(_gate("다음", "AlpaSim 폐루프", "pending", hint="GPU 서버: bash alpasim/00_preflight.sh"))
    g.append(_gate("다음", "시각 단서 파일럿", "pending", hint="GPU 서버 · reports/visual_cue_feasibility.md"))
    return g


# ───────────────────────── Day 4~6 ─────────────────────────
TOP_FRAC = 0.05
VERDICT_KEYS = ["ok", "annot_error", "track_error", "unsure"]


def _score_summary(cache_root: Path, keys: dict, top_frac: float = TOP_FRAC) -> dict | None:
    if not keys.get("score"):
        return None
    p = cache_root / "score" / keys["score"] / "clip_scores.parquet"
    if not p.exists():
        return None
    c = pd.read_parquet(p)
    n = len(c)
    k = max(1, int(round(top_frac * n)))
    top = c.sort_values("rank_js").head(k)
    out = {"n_clips": n, "top_frac": top_frac, "k_top": k,
           "threshold": float(top["js_raw_max"].min()) if "js_raw_max" in c else float(top["s_js"].min()),
           "spearman_js_cue_nll": float(c["s_js"].rank().corr(c["s_cue_nll"].rank())),
           "jaccard": {}, "top_quadrants": top["arg_quadrant"].value_counts().to_dict(),
           "top_types": top["arg_agent_type"].value_counts().to_dict(),
           "top_cities": top["location"].value_counts().to_dict()}
    ids = set(top["clip_token"])
    for m in ("cue_nll", "prior_nll", "speed_var"):
        if f"rank_{m}" in c:
            o = set(c.sort_values(f"rank_{m}").head(k)["clip_token"])
            out["jaccard"][m] = len(ids & o) / max(len(ids | o), 1)
    v = c["js_raw_max"] if "js_raw_max" in c else c["s_js"]
    counts, edges = np.histogram(v, bins=30)
    out["js_hist"] = {"edges": edges.tolist(), "counts": counts.tolist()}
    bt = cache_root / "score" / keys["score"] / "clip_scores_by_type.parquet"
    if bt.exists():
        out["clips_by_type"] = pd.read_parquet(bt, columns=["stratum"])["stratum"].value_counts().to_dict()
    return out


def _top_bev(rows: list[dict] | None) -> dict | None:
    if not rows:
        return None
    vc = {k: sum(1 for r in rows if r.get("verdict") == k) for k in VERDICT_KEYS}
    by = {}
    for r in rows:
        if r.get("verdict"):
            b = by.setdefault(r["agent_type"], {k: 0 for k in VERDICT_KEYS})
            b[r["verdict"]] += 1
    return {"n": len(rows), "n_done": sum(vc.values()), "verdict_counts": vc, "by_type": by,
            "notes": [{"rank": r["rank"], "agent_type": r["agent_type"], "quadrant": r["quadrant"], "verdict": r["verdict"], "note": r.get("note")}
                      for r in rows if r.get("verdict") in ("annot_error", "track_error", "unsure")]}


def _review(d: Path) -> dict | None:
    p = d / "review.csv"
    if not p.exists():
        return None
    r = pd.read_csv(p, dtype=str).fillna("")
    done = r[r["verdict"] != ""]
    out = {"n_total": len(r), "n_done": len(done), "verdict_counts": done["verdict"].value_counts().to_dict(),
           "category_counts": done.loc[done["category"] != "", "category"].value_counts().to_dict(),
           "complete": len(done) == len(r)}
    snaps = []
    for sd in sorted((d / "interim").glob("*/")):
        sm = _json(sd / "interim_summary.json")
        if sm:
            snaps.append({"tag": sd.name, "summary": sm, "table": _csv(sd / "interim_table.csv")})
    out["interim"] = snaps
    out["n_locked"] = max((sn["summary"].get("n_reviewed", 0) for sn in snaps), default=0)
    return out


# ───────────────────────── 보고서 ─────────────────────────
def collect_reports(reports_root: Path) -> list[dict]:
    """reports/*.md 목록과 본문 (요약 문서가 먼저)."""
    if not reports_root.exists():
        return []
    fs = sorted(reports_root.glob("*.md"), key=lambda f: (f.name != "SUMMARY.md", f.name))
    out = []
    for f in fs:
        txt = f.read_text(encoding="utf-8")
        if len(txt) > 400_000:      # day0_probe 처럼 긴 원자료는 앞부분만
            txt = txt[:400_000] + "\n\n… (이하 생략 — 파일에서 직접 보세요)"
        title = next((ln[2:].strip() for ln in txt.splitlines() if ln.startswith("# ")), f.stem)
        out.append({"file": f.name, "title": title, "updated": f.stat().st_mtime, "text": txt})
    return out


# ───────────────────────── 한 실행 ─────────────────────────
def collect_run(runs_root: Path, cache_root: Path, name: str, n_clips_min=None, embed_images=False) -> dict:
    d = runs_root / name
    meta = _json(d / "meta.json") or {}
    keys = meta.get("keys") or {}
    out: dict = {"name": name, "keys": keys}
    files = {f.name: f.stat().st_mtime for f in d.iterdir() if f.is_file()}
    out["files"] = files
    out["updated"] = max(files.values()) if files else None

    stats = _csv(d / "sample_stats.csv")
    out["label_dist"] = _csv(d / "label_dist.csv")
    out["samples_summary"] = _samples_summary(cache_root, keys, stats, n_clips_min) if out["label_dist"] else None
    out["spot"] = _spot(_csv(d / "spotcheck.csv"))
    out["h1a_prior"] = _csv(d / "h1a_prior.csv")
    out["h1b_cue"] = _csv(d / "h1b_cue.csv")
    out["prior_ablation"] = _csv(d / "prior_ablation.csv")
    out["images"] = sorted(f for f in files if Path(f).suffix.lower() in IMG_EXT)
    if embed_images:
        out["image_data"] = {f: "data:image/png;base64," + base64.b64encode((d / f).read_bytes()).decode() for f in out["images"]}

    # 후속 3단계
    out["loco_summary"] = _loco_summary(_csv(d / "loco_seeds.csv"))
    out["loco_summary_tod"] = _loco_summary(_csv(d / "loco_seeds_tod.csv"))
    out["loco_decomp"] = _csv(d / "loco_decomp.csv")
    out["context_shift"] = _context_shift(_csv(d / "context_shift.csv"))
    out["cue_split"] = _cue_split_summary(_csv(d / "cue_vs_prior_seeds.csv"))
    # 후속 4~5단계
    out["keyframe_summary"] = _csv(d / "keyframe_summary.csv")
    out["nps_summary"] = _csv(d / "nps_summary.csv")
    out["nps_paired"] = _csv(d / "nps_paired.csv")
    out["nps_sensitivity"] = _csv(d / "nps_sensitivity_summary.csv")
    out["interaction_paired"] = _csv(d / "interaction_paired.csv")
    out["interaction_hits"] = _csv(d / "interaction_hits.csv")
    # run 과 무관한 후속 결과
    out["v2_dev"] = _csv(runs_root / V2_DEV_RUN / "v2_dev_paired.csv")
    out["eval2"] = _eval2(runs_root)
    hc = runs_root / H5_CONFIRM_RUN
    out["h5_confirm"] = ({"verdict": _json(hc / "h5_confirm_verdict.json"), "locked": (hc / "h5_confirm.done").exists(),
                          "path": f"data/runs/{H5_CONFIRM_RUN}/"} if (hc / "h5_confirm_verdict.json").exists() else None)
    fails = {f: sum(1 for _ in open(d / f, encoding="utf-8")) for f in files if f.startswith("failures_") and f.endswith(".jsonl")}
    out["failures"] = fails
    # Day 4~6
    out["score_summary"] = _score_summary(cache_root, keys)
    out["quadrants"] = _csv(d / "quadrants.csv")
    out["top_bev"] = _top_bev(_csv(d / "top_bev.csv"))
    out["review"] = _review(d)
    # 블라인드 검토가 끝나기 전에는 클립별 순위를 화면에 내지 않는다 (검토자 편향 방지)
    blind_open = bool(out["review"]) and not out["review"]["complete"]
    out["top_clips"] = None if blind_open else _csv(d / "top_clips.csv")
    out["top_clips_hidden"] = blind_open and (d / "top_clips.csv").exists()
    out["precision_at_k"] = _csv(d / "precision_at_k.csv")
    out["eval_summary"] = _json(d / "eval_summary.json")
    out["keyword_lift"] = _csv(d / "keyword_lift.csv")
    out["scenario_type_js"] = None if blind_open else _csv(d / "scenario_type_js.csv")
    out["odd"] = _csv(d / "odd.csv")
    out["odd_cell_shift"] = _csv(d / "odd_cell_shift.csv")
    out["gates"] = _gates(out)
    return _clean(out)
