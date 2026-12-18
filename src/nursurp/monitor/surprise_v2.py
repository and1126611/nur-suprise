"""모니터 "Surprise 개선" 탭 데이터: configs/surprise_v2_tracker.yaml(사람이 갱신) + data/runs/surprise_v2 결과(자동).

집계만 담는다. 클립별 점수·순위는 담지 않는다 (블라인드 검토 풀은 개발 세트에서 이미 제외).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

TRACKER = Path(__file__).resolve().parents[3] / "configs" / "surprise_v2_tracker.yaml"
EXPLAIN = TRACKER.with_name("surprise_v2_explain.yaml")
V2 = "surprise_v2"

LABEL = {
    "b_v1_js": "v1 JS 최댓값", "b_v1_js_raw": "v1 JS 원값", "b_v1_cue_nll": "v1 단서 NLL", "b_v1_prior_nll": "v1 사전확률 NLL",
    "b_speed_var": "속도 분산", "b_prox": "근접도만 (t0 최소 간격)", "b_n_near": "근처 객체 수", "b_random": "무작위",
    "one|W10": "관련성 가중치만", "cue_nll|W10": "단서 NLL × 가중", "excess|W10": "초과 놀람 × 가중", "js|W10": "JS × 가중",
    "cue_nll|R|W10": "단서 NLL × 위험 비용 × 가중", "cue_nll|W10|sidak": "단서 NLL × 가중, Šidák 집계",
}
PAIR_NOTE = {
    ("cue_nll|W10", "one|W10"): "Surprise가 근접도 위에 더하는 몫 (S2 순 기여)",
    ("cue_nll|W10", "b_v1_js"): "v2 후보 − v1",
    ("excess|W10", "cue_nll|W10"): "S1 초과 놀람",
    ("cue_nll|R|W10", "cue_nll|W10"): "S4 위험 비용",
    ("cue_nll|W10|sidak", "cue_nll|W10"): "S3 Šidák 집계",
    ("excess|W10", "one|W10"): "초과 놀람의 근접도 위 몫",
    ("js|W10", "one|W10"): "JS의 근접도 위 몫",
    ("one|W10", "b_prox"): "가중치 형태 vs 최소 간격",
}
AUC_LABEL = {"gap_now(−)": "근접도만", "w_only": "관련성 가중치만", "js": "v1 JS (미래 안 봄)", "js×w": "JS × 가중",
             "cue_nll": "단서 NLL (사후)", "cue_nll×w": "단서 NLL × 가중", "excess": "초과 놀람 (사후)", "speed_var": "속도 분산"}


def _read(p: Path) -> pd.DataFrame | None:
    try:
        return pd.read_csv(p) if p.exists() else None
    except Exception:  # noqa: BLE001
        return None


def collect_surprise_v2(runs_root: Path) -> dict | None:
    if not TRACKER.exists():
        return None
    t = yaml.safe_load(TRACKER.read_text(encoding="utf-8")) or {}
    root = runs_root / V2
    out = {"updated": t.get("updated"), "plan": t.get("plan"), "items": t.get("items", []),
           "steps": t.get("steps", []), "decisions": t.get("decisions", [])}
    if EXPLAIN.exists():
        ex = yaml.safe_load(EXPLAIN.read_text(encoding="utf-8")) or {}
        out["explain"] = ex.get("items", {})
        out["comparison"] = ex.get("comparison")

    b = _read(root / "baseline.csv")
    if b is not None:
        b = b[b.metric.isin(["D1_lift", "D3_pcorr_prox", "E2_lift"])]
        out["baseline"] = [{"score": LABEL.get(r.score, r.score), "key": r.score, "part": r.part, "metric": r.metric,
                            "est": r.est, "lo": r.lo, "hi": r.hi} for r in b.itertuples()]

    p = _read(root / "paired.csv")
    if p is not None:
        p = p[p.metric == "D1_lift"]
        out["paired"] = [{"label": f"{LABEL.get(r.a, r.a)} − {LABEL.get(r.b, r.b)}", "note": PAIR_NOTE.get((r.a, r.b), ""),
                          "part": r.part, "delta": r.diff, "lo": r.lo, "hi": r.hi} for r in p.itertuples()]

    a = _read(root / "object_auc.csv")
    if a is not None:
        a = a[a.type == "all"]
        out["object_auc"] = [{"score": AUC_LABEL.get(r.score, r.score), "part": r.part, "auc": r.auc, "lo": r.lo, "hi": r.hi,
                              "n": int(r.n), "pos": int(r.pos)} for r in a.itertuples()]

    sr = root / "surprise_risk"
    cr, ce, am = _read(sr / "combo_risk.csv"), _read(sr / "cell_risk.csv"), _read(sr / "axis_map.csv")
    if cr is not None:
        out["axes"] = {
            "combo": cr.replace({np.nan: None}).to_dict("records"),
            "cells": ce.replace({np.nan: None}).to_dict("records") if ce is not None else [],
            "map": am.replace({np.nan: None}).to_dict("records") if am is not None else [],
        }

    lt = root / "longtail"
    if (lt / "verdict.csv").exists():
        rd = lambda n: (lambda x: x.replace({np.nan: None}).to_dict("records") if x is not None else [])(_read(lt / n))
        out["longtail"] = {k: rd(f"{k}.csv") for k in
                           ["verdict", "overlap", "tail_dep", "regions", "clusters", "relation_grid", "relation_curve", "joint_nll"]}

    sw = root / "srw"
    if (sw / "verdict.csv").exists():
        rd = lambda n: (lambda x: x.replace({np.nan: None}).to_dict("records") if x is not None else [])(_read(sw / n))
        out["srw"] = {k: rd(f"{k}.csv") for k in ["verdict", "deviance", "v4", "v7", "explore_online", "explore_v4"]}
        for h in ["planner", "predict", "robust"]:   # 집계만: 표본 200 이상, 적용 가중치 ≠ 1 상위 12
            c = _read(sw / f"combos_{h}.csv")
            if c is not None:
                c = c[(c.n >= 200) & (c.applied != 1)].sort_values("applied", ascending=False).head(12)
                out["srw"][f"top_{h}"] = c.replace({np.nan: None}).to_dict("records")

    rm = root / "regionmap"
    if (rm / "m3_verdict.csv").exists():   # 영역 맵 실험 (집계만)
        rd = lambda n: (lambda x: x.replace({np.nan: None}).to_dict("records") if x is not None else [])(_read(rm / n))
        out["regionmap"] = {k: rd(f"{k}.csv") for k in
                            ["calib_decision", "power", "m1_verdict", "m2_verdict", "m2_cells", "m3_verdict", "m3_models", "m3_mi", "m3_cells",
                             "rarity_check", "rarity_tiers"]}
        r1 = _read(rm / "m1_regions.csv")
        if r1 is not None:
            keep = [c for c in ["type", "map", "use", "method", "region", "n", "share", "mean", "median", "q90", "q99", "tail_share", "lv_share",
                                "label_0", "label_1", "label_2", "label_3", "rarity_흔함", "rarity_희소", "rarity_매우 희소"] if c in r1]
            out["regionmap"]["m1_regions"] = r1[keep].replace({np.nan: None}).to_dict("records")

    dr = root / "decision_rel"
    if (dr / "eval_B.csv").exists():   # 판단 관련성 잣대 (집계만)
        rd2 = lambda n: (lambda x: x.replace({np.nan: None}).to_dict("records") if x is not None else [])(_read(dr / n))
        out["decision_rel"] = {k: rd2(f"{k}.csv") for k in ["summary", "eval_B", "eval_C", "eval_E"]}
        rv = _read(dr / "review" / "review.csv")
        if rv is not None:
            rv = rv.fillna("")
            out["decision_rel"]["review"] = (rv.groupby(["type", "verdict"]).size().rename("n").reset_index().to_dict("records"))

    ev = root.parent / "expviol"
    if (ev / "h0.csv").exists():   # 기대 위반 축 개발 세트 + eval3 확인 (집계만)
        rd3 = lambda q, n: (lambda x: x.replace({np.nan: None}).to_dict("records") if x is not None else [])(_read(q / n))
        out["expviol"] = {k: rd3(ev, f"{k}.csv") for k in ["h0", "h1", "h3", "p2_summary", "expA_primary", "early_D", "early_D_hd",
                                                         "perception_summary", "hidden", "query_counts",
                                                         "metrics_cls", "confusion", "calib", "detect_confusion"]}
        ar = _read(ev / "expA_recall.csv")
        if ar is not None:
            out["expviol"]["expA_recall"] = ar[ar.budget == 0.05].replace({np.nan: None}).to_dict("records")
        e3 = root.parent / "eval3"
        if (e3 / "eval3_verdict.json").exists():
            import json
            out["expviol"]["eval3"] = {"verdict": json.loads((e3 / "eval3_verdict.json").read_text()),
                                       "results": rd3(e3, "eval3_results.csv"),
                                       "locked": (e3 / "eval3.done").read_text().strip() if (e3 / "eval3.done").exists() else None}
    cg = Path(__file__).resolve().parents[3] / "reports" / "expectation_violation_code_guide.md"
    if cg.exists():
        out["code_guide"] = cg.read_text()
    cs = Path(__file__).resolve().parents[3] / "reports" / "core_summary.md"
    if cs.exists():
        out["core_summary"] = cs.read_text()
    ov = Path(__file__).resolve().parents[3] / "reports" / "ev_results_overview.md"
    if ov.exists():
        out["ev_overview"] = ov.read_text()
    fr = Path(__file__).resolve().parents[3] / "reports" / "expectation_violation_report.md"
    if fr.exists():
        out["final_report"] = fr.read_text()
    du = Path(__file__).resolve().parents[3] / "reports" / "downstream_utility_plan.md"
    if du.exists():
        out["du_plan"] = du.read_text()
    rp = Path(__file__).resolve().parents[3] / "reports" / "repurpose_plan.md"
    if rp.exists():
        out["repurpose_plan"] = rp.read_text()
    cp = Path(__file__).resolve().parents[3] / "reports" / "camera_pilot_plan.md"
    if cp.exists():
        out["camera_plan"] = cp.read_text()
    sv = Path(__file__).resolve().parents[3] / "reports" / "sim_validation_plan.md"
    if sv.exists():
        out["sim_plan"] = sv.read_text()
    mp = Path(__file__).resolve().parents[3] / "reports" / "mined_data_analysis_plan.md"
    if mp.exists():
        out["mined_plan"] = mp.read_text()
    rf = Path(__file__).resolve().parents[3] / "reports" / "refav_external_validation_plan.md"
    if rf.exists():
        out["refav_plan"] = rf.read_text()
    try:
        out["review_screens"] = collect_review_screens()
    except Exception:  # noqa: BLE001
        out["review_screens"] = []
    rt = Path(__file__).resolve().parents[3] / "reports" / "expectation_violation_review_trend.md"
    if rt.exists():
        out["review_trend"] = rt.read_text()
    def _terms(path):
        sec, terms = None, []
        for ln in path.read_text().splitlines():
            if ln.startswith("## "):
                sec = ln[3:].strip()
            elif sec and ln.startswith("| ") and not ln.startswith("| 용어") and not ln.startswith("|---"):
                cells = [c.strip().replace("\\|", "|") for c in ln.strip().strip("|").split(" | ")]
                if len(cells) >= 2:
                    terms.append({"section": sec, "term": cells[0], "desc": " | ".join(cells[1:])})
        return terms
    g = Path(__file__).resolve().parents[3] / "reports" / "glossary.md"
    if g.exists():
        out["glossary"] = _terms(g)
    cf = Path(__file__).resolve().parents[3] / "configs" / "core_flow.yaml"
    if cf.exists():
        out["core_flow"] = yaml.safe_load(cf.read_text())
    cg = Path(__file__).resolve().parents[3] / "reports" / "core_glossary.md"
    if cg.exists():
        out["core_glossary"] = _terms(cg)

    d = _read(root / "decisions.csv")
    if d is not None:
        out["log"] = d.fillna("").to_dict("records")

    c = root / "clipfeat" / "clips.parquet"
    if c.exists():
        cl = pd.read_parquet(c, columns=["e1C"])
        out["bench"] = {"n_clips": len(cl), "e1_rate": float((cl.e1C > 0).mean()), "e1_events": int(cl.e1C.sum())}
    return out


METHOD = TRACKER.with_name("surprise_method.yaml")


def collect_method() -> dict | None:
    """'Surprise 계산 방법' 탭: configs/surprise_method.yaml + 코드 위치 링크용 저장소 경로."""
    if not METHOD.exists():
        return None
    m = yaml.safe_load(METHOD.read_text(encoding="utf-8")) or {}
    m["repo"] = str(TRACKER.parents[1])
    lt = METHOD.with_name("surprise_method_latest.yaml")
    if lt.exists():
        m["latest"] = yaml.safe_load(lt.read_text(encoding="utf-8")) or {}
    return m

REVIEW_SCREENS = [
    dict(name="라벨 스팟 체크", script="scripts/03b_review_spotcheck.py", port=8765, csv="data/runs/main/spotcheck.csv", done="correct",
         stage="원 연구 Day 1", purpose="행동 라벨 규칙이 맞는지 표본 점검", status="완료", blind="—", used="Day 1 라벨 규칙 확정에 사용"),
    dict(name="Day 4 상위 BEV 판정", script="scripts/06c_review_top.py", port=8766, csv="data/runs/main/top_bev.csv", done="verdict",
         stage="원 연구 Day 4", purpose="JS 상위 장면이 엣지 케이스인지 BEV로 판정", status="완료", blind="—", used="Day 4 보고에 사용"),
    dict(name="v1 블라인드 검토", script="scripts/07b_review_ui.py", port=8767, csv="data/runs/main/review.csv", done="verdict",
         stage="원 연구 Day 5 (H2·H3)", purpose="방법별 상위 클립을 출처를 가린 채 0/1/2 판정", status="보류 (96 잠김)", blind="유지 (_blind_key.parquet 미개봉)", used="중간 추세만, 확정 판정 없음"),
    dict(name="판단 관련성 매칭 검토", script="scripts/54_dr_review.py", port=8771, csv="data/runs/surprise_v2/decision_rel/review/review.csv", done="verdict",
         stage="Surprise v2 · 판단 관련성", purpose="reasoning 주석의 핵심 객체와 트랙 매칭이 맞는지 확인", status="완료", blind="—", used="매칭 정확도 97.9% 보고에 사용"),
    dict(name="기대 위반 검토 (P5·P6)", script="scripts/63_ev_review.py", port=8772, csv="data/runs/expviol/review/review.csv", done="rating|explained",
         stage="기대 위반 축", purpose="H2 놀라움 평정 60 + 실험 B 블라인드 검토 75", status="중단 · 이번 실험에서 제외", blind="개봉됨 (더 이상 블라인드 아님)", used="결론에 쓰지 않음, 참고 문서만"),
    dict(name="최종 모델 블라인드 검토", script="scripts/73_final_review.py", port=8773, csv="data/runs/expviol/review_final/review.csv", done="verdict",
         stage="종료 후 · 재검토·확인용", purpose="v1 방식 0/1/2 + 새 유형 · 도로 형상 예상 가능 · 자차 관련 (eval3, 출처 5개)", status="30개로 마감 (표본 120 고정)", blind="유지 (_key.csv 미개봉)", used="향후 확인 실험·재검토용"),
    dict(name="벡터맵 · 기대 위반 · 시간 축 검토", script="scripts/74_vector_review.py", port=8774, csv="data/runs/expviol/review_vector/review.csv", done="vector",
         stage="종료 후 · 재검토·확인용", purpose="상황맥락 항 · 행동단서 항(벡터맵 칸) · 배신 단서 · 종합 위반 · 갑작스러움 · 조짐 (개발 점검, 층 5개)", status="진행 가능 (30개)", blind="유지 (_key.csv 미개봉)", used="향후 확인 실험·재검토용"),
]


def _screen_done(df, rule):
    import pandas as pd  # noqa: F401
    f = df.fillna("").astype(str)
    if rule == "vector":
        req = all(c in f for c in ["ctx", "cue", "overall", "abrupt", "precursor", "betray"])
        if not req:
            return 0
        ok = (f.ctx != "") & (f.cue != "") & (f.overall != "") & (f.abrupt != "") & (f.precursor != "") & ((f.cue == "0") | (f.betray != ""))
        return int(ok.sum())
    cols = [c for c in rule.split("|") if c in f]
    return int((f[cols] != "").any(axis=1).sum()) if cols else 0


def collect_review_screens() -> list:
    """대시보드 '검토 화면' 탭: 화면별 진행 수(판정 파일 집계만, 출처 키는 열지 않음)와 서버 응답 여부."""
    import socket
    import pandas as pd
    root = TRACKER.parents[1]
    out = []
    for sc in REVIEW_SCREENS:
        r = dict(sc)
        p = root / sc["csv"]
        try:
            df = pd.read_csv(p, dtype=str)
            r["n_total"], r["n_done"] = int(len(df)), _screen_done(df, sc["done"])
        except Exception:  # noqa: BLE001
            r["n_total"], r["n_done"] = None, None
        try:
            with socket.create_connection(("127.0.0.1", sc["port"]), timeout=0.2):
                r["live"] = True
        except OSError:
            r["live"] = False
        out.append(r)
    return out
