"""ODD 미니 실험: 도시 A 적합 → 도시 B 적용 (설계서 9.5).

가설 H4: 도시가 바뀌면 사전확률 NLL 은 오르고 단서 NLL 은 유지된다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from nursurp.context.features import BACKOFF
from nursurp.crossfit import ctx_frame, usable
from nursurp.cue.calibrate import per_sample_nll
from nursurp.cue.model import CueModel
from nursurp.folds import split_groups
from nursurp.labels.classes import N_CLASSES
from nursurp.prior.table import PriorTable, select_prior_params
from nursurp.score.divergence import js_divergence


def pick_cities(samples: pd.DataFrame, min_clips: int) -> list[str]:
    n = samples.groupby("location")["clip_token"].nunique().sort_values(ascending=False)
    return [c for c in n.index[:2] if n[c] >= min_clips]


def _fit_models(d: pd.DataFrame, at: str, cfg: dict, seed: int):
    K = N_CLASSES[at]
    levels = BACKOFF[at][2:]   # location 키 제거
    g = d[cfg["cv"]["group"]]
    cal = split_groups(g, cfg["cv"]["calib_frac"], seed).to_numpy()
    fit, calb = d[~cal], d[cal]
    yf, yc = fit["label"].to_numpy(int), calb["label"].to_numpy(int)
    sel = select_prior_params(ctx_frame(fit, at), yf, fit[cfg["cv"]["group"]], levels, K, cfg["prior"], seed)
    pm = PriorTable(levels, K, cfg["prior"]["alpha"], sel["beta"], int(sel["n_min"])).fit(ctx_frame(fit, at), yf)
    pm.calibrate(ctx_frame(calb, at), yc)
    cm = CueModel(K, winsor=tuple(cfg["cue"]["winsor"]), max_iter=cfg["cue"]["max_iter"])
    cm.fit(fit, yf, calb, yc, cfg["cue"]["C_grid"])
    marg = np.bincount(yf, minlength=K) + 0.5
    return pm, cm, marg / marg.sum()


def _boot_delta(a_test, b_test, n_boot, seed):
    """a_test/b_test: DataFrame[g, prior, cue]. Δm = mean_B − mean_A. 반환 (Δp−Δc, lo, hi)."""
    rng = np.random.default_rng(seed)

    def agg(df):
        s = df.groupby("g")[["prior", "cue"]].sum()
        return s.to_numpy(), df.groupby("g").size().to_numpy()
    sa, ca = agg(a_test)
    sb, cb = agg(b_test)
    out = []
    for _ in range(n_boot):
        ia = rng.integers(0, len(ca), len(ca))
        ib = rng.integers(0, len(cb), len(cb))
        ma = sa[ia].sum(0) / ca[ia].sum()
        mb = sb[ib].sum(0) / cb[ib].sum()
        out.append((mb[0] - ma[0]) - (mb[1] - ma[1]))
    out = np.array(out)
    return float(np.quantile(out, 0.025)), float(np.quantile(out, 0.975))


def run_direction(samples: pd.DataFrame, src: str, dst: str, at: str, cfg: dict) -> dict:
    oc, seed, gcol = cfg["odd"], cfg["seed"], cfg["cv"]["group"]
    d = samples[(samples["agent_type"] == at) & usable(samples, cfg["labels"]["drop_ambiguous"])]
    A = d[d["location"] == src].reset_index(drop=True)
    B = d[d["location"] == dst].reset_index(drop=True)
    a_test_m = split_groups(A[gcol], oc["test_frac"], seed + 1).to_numpy()
    b_test_m = split_groups(B[gcol], oc["test_frac"], seed + 2).to_numpy()
    A_fit, A_test, B_fit, B_test = A[~a_test_m], A[a_test_m], B[~b_test_m], B[b_test_m]
    pm, cm, margA = _fit_models(A_fit, at, cfg, seed)
    pmB, _, margB = _fit_models(B_fit, at, cfg, seed + 7)   # oracle prior (참고용 상한)
    ya, yb = A_test["label"].to_numpy(int), B_test["label"].to_numpy(int)
    res = {"src": src, "dst": dst, "agent_type": at, "n_A_test": len(A_test), "n_B_test": len(B_test)}
    pa, pb = per_sample_nll(pm.predict_proba(ctx_frame(A_test, at)), ya), per_sample_nll(pm.predict_proba(ctx_frame(B_test, at)), yb)
    Pc_b = cm.predict_proba(B_test)
    ca, cb = per_sample_nll(cm.predict_proba(A_test), ya), per_sample_nll(Pc_b, yb)
    res.update({"nll_prior_A": pa.mean(), "nll_prior_B": pb.mean(), "nll_cue_A": ca.mean(), "nll_cue_B": cb.mean()})
    res["d_prior"] = res["nll_prior_B"] - res["nll_prior_A"]
    res["d_cue"] = res["nll_cue_B"] - res["nll_cue_A"]
    res["d_prior_minus_d_cue"] = res["d_prior"] - res["d_cue"]
    lo, hi = _boot_delta(pd.DataFrame({"g": A_test[gcol].values, "prior": pa, "cue": ca}),
                         pd.DataFrame({"g": B_test[gcol].values, "prior": pb, "cue": cb}), oc["n_boot"], seed)
    res["ci_lo"], res["ci_hi"] = lo, hi
    # 라벨 분포 이동 보정 cue (oracle marginal 비율로 재가중)
    w = margB / margA
    adj = Pc_b * w
    adj /= adj.sum(1, keepdims=True)
    res["nll_cue_B_shiftcorr"] = per_sample_nll(adj, yb).mean()
    res["nll_prior_B_oracle"] = per_sample_nll(pmB.predict_proba(ctx_frame(B_test, at)), yb).mean()
    res["h4_pass"] = bool(lo > 0 and abs(res["d_cue"]) <= 0.02)
    return res


def cell_shift_table(samples: pd.DataFrame, a: str, b: str, at: str, cfg: dict, top: int = 10) -> pd.DataFrame:
    """L3 셀별 도시 간 행동 분포 JS (양쪽 n ≥ min_cell_n)."""
    K = N_CLASSES[at]
    cols = [f"ctx_{c}" for c in BACKOFF[at][3]]
    d = samples[(samples["agent_type"] == at) & usable(samples, cfg["labels"]["drop_ambiguous"])]
    rows = []
    for key, g in d.groupby(cols):
        ga, gb = g[g["location"] == a], g[g["location"] == b]
        if min(len(ga), len(gb)) < cfg["odd"]["min_cell_n"]:
            continue
        pa = (np.bincount(ga["label"], minlength=K) + 0.5) / (len(ga) + 0.5 * K)
        pb = (np.bincount(gb["label"], minlength=K) + 0.5) / (len(gb) + 0.5 * K)
        key = key if isinstance(key, tuple) else (key,)
        rows.append({**dict(zip([c[4:] for c in cols], key)), "n_A": len(ga), "n_B": len(gb),
                     "js": float(js_divergence(pa, pb)[0]),
                     **{f"pA_{k}": pa[k] for k in range(K)}, **{f"pB_{k}": pb[k] for k in range(K)}})
    out = pd.DataFrame(rows)
    return out.sort_values("js", ascending=False).head(top) if len(out) else out
