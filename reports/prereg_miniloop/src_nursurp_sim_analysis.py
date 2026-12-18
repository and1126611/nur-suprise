"""미니 폐루프 판정 분석 (개발과 확인 실행이 같은 코드를 쓴다).

클립 단위 짝 부트스트랩. 분석 대상:
  - 제외: 로그 ego 자체가 주행 가능 영역 밖에 있는 시간이 절반 넘는 클립(지도 범위 밖) → log_offroad_frac > 0.5
  - 대상 클립: 채점용 대상 객체(키 프레임 뒤 3초 동안 실제로 예상 밖 행동을 한 객체)가 로그 ego 경로 10 m 안에
    들어온 클립 (n_targets > 0). eval2 P2 와 같은 정의.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

OFFROAD_EXCLUDE = 0.5


def boot_ci(x, rng, n_boot: int = 2000, alpha: float = 0.05):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 5:
        return np.nan, np.nan, np.nan, len(x)
    idx = rng.integers(0, len(x), (n_boot, len(x)))
    bs = x[idx].mean(axis=1)
    return float(x.mean()), float(np.quantile(bs, alpha / 2)), float(np.quantile(bs, 1 - alpha / 2)), len(x)


def prepare(res: pd.DataFrame) -> pd.DataFrame:
    r = res.copy()
    for c in ("near_event", "near_event_tgt", "collision_at_fault_dynamic", "collision_at_fault"):
        if c in r:
            r[c] = r[c].astype(float)
    keep = r.groupby("clip_token")["log_offroad_frac"].max() <= OFFROAD_EXCLUDE
    r["excluded_offroad"] = ~r["clip_token"].map(keep).fillna(False)
    tg = r[r["variant"] == "V0"].groupby("clip_token")["n_targets"].max()
    r["target_clip"] = r["clip_token"].map(tg).fillna(0) > 0
    r["city"] = np.where(r["location"].str.contains("vegas"), "las_vegas", "pittsburgh")
    return r


def paired(r: pd.DataFrame, v: str, ref: str, metric: str, rng, n_boot=2000):
    w = r.pivot_table(index="clip_token", columns="variant", values=metric, aggfunc="first")
    if v not in w or ref not in w:
        return np.nan, np.nan, np.nan, 0
    return boot_ci((w[v] - w[ref]).to_numpy(float), rng, n_boot)


def m3(ev: pd.DataFrame, rng, n_boot=2000):
    """근접 사건(V0) 중 사건 전 2초 안에 Surprise 로 표시돼 있던 비율 − 무작위 비율. 클립 단위로 묶어 부트스트랩."""
    if ev is None or not len(ev):
        return {"n_events": 0}
    g = ev.groupby("clip_token").agg(s=("hit_sur", "sum"), r=("hit_rand", "sum"), n=("hit_sur", "size"))
    toks = g.index.to_numpy()
    est = (g.s.sum() - g.r.sum()) / g.n.sum()
    bs = []
    for _ in range(n_boot):
        b = g.loc[toks[rng.integers(0, len(toks), len(toks))]]
        bs.append((b.s.sum() - b.r.sum()) / b.n.sum())
    return {"n_events": int(g.n.sum()), "n_clips": len(g), "p_sur": float(g.s.sum() / g.n.sum()),
            "p_rand": float(g.r.sum() / g.n.sum()), "diff": float(est),
            "ci_lo": float(np.quantile(bs, 0.025)), "ci_hi": float(np.quantile(bs, 0.975))}


def analyze(res: pd.DataFrame, ev: pd.DataFrame | None, seed: int = 0, n_boot: int = 2000,
            primary_metric: str = "min_gap_tgt") -> tuple[pd.DataFrame, dict]:
    rng = np.random.default_rng(seed)
    r = prepare(res)
    rows = []

    def add(test, kind, mode, city, subset, v, ref, metric, g):
        m, lo, hi, n = paired(g, v, ref, metric, rng, n_boot)
        rows.append({"test": test, "kind": kind, "agent_mode": mode, "city": city, "subset": subset, "variant": v,
                     "ref": ref, "metric": metric, "n_clips": n, "delta": m, "ci_lo": lo, "ci_hi": hi})

    for mode, gm in r[~r["excluded_offroad"]].groupby("agent_mode"):
        kind = "primary" if mode == "reactive" else "sensitivity"
        tg = gm[gm["target_clip"]]
        add("M1", kind, mode, "pooled", "target_clips", "V1", "V2", primary_metric, tg)
        for met in ("near_event_tgt", "near_event", "min_gap_tgt", "tet_tgt", "collision_at_fault_dynamic",
                    "progress_ratio", "nps_log_planning_score", "nps_sim_planning_score"):
            if met == primary_metric:
                continue
            add("M1s", "secondary", mode, "pooled", "target_clips", "V1", "V2", met, tg)
        add("M2", kind, mode, "pooled", "all", "V1", "V0", "progress_ratio", gm)
        for city, gc in tg.groupby("city"):
            add("M4", "secondary", mode, city, "target_clips", "V1", "V2", primary_metric, gc)
        for v in ("V3", "V4"):
            for met in dict.fromkeys((primary_metric, "near_event_tgt", "tet_tgt")):
                add("X", "exploratory", mode, "pooled", "target_clips", v, "V2", met, tg)
    tt = pd.DataFrame(rows)
    out = {}
    if ev is not None and len(ev):
        e = ev.merge(r[["clip_token", "excluded_offroad"]].drop_duplicates("clip_token"), on="clip_token", how="left")
        e = e[~e["excluded_offroad"].fillna(False)]
        for mode, ge in e.groupby("agent_mode"):
            out[f"M3_{mode}"] = m3(ge, rng, n_boot)
    base = r[(r["variant"] == "V0") & ~r["excluded_offroad"]]
    out["n_clips"] = int(r["clip_token"].nunique())
    out["n_excluded_offroad"] = int(r.loc[r["excluded_offroad"], "clip_token"].nunique())
    out["n_target_clips"] = int(base.loc[base["target_clip"], "clip_token"].nunique())
    return tt, out
