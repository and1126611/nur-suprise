"""out-of-fold 교차적합: 모든 샘플에 누수 없는 prior/cue 확률을 매긴다 (설계서 7.3).

외부: 로그 단위 fold k 를 제외하고 적합 → fold k 예측
내부: 학습 로그를 80/20 으로 fit / calib (C·β 선택, temperature)
holdout: fold=-1 행(cv.holdout_split)은 어떤 fold 의 학습에도 쓰지 않고, fold≥0 전체로 적합한 모델로만 예측.
         report 의 nll/ece/부트스트랩 배열(H1)은 fold≥0 의 out-of-fold 값만, holdout 은 info["holdout"] 에 따로.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from nursurp.context.features import BACKOFF, CTX_COLS
from nursurp.cue.calibrate import ece, nll, per_sample_nll
from nursurp.cue.model import CueModel
from nursurp.folds import split_groups
from nursurp.labels.classes import N_CLASSES
from nursurp.prior.table import PriorTable, select_prior_params


def ctx_frame(df: pd.DataFrame, at: str) -> pd.DataFrame:
    """ctx_* 열을 접두사 없는 이름으로."""
    return df[[f"ctx_{c}" for c in CTX_COLS[at]]].rename(columns=lambda c: c[4:])


def usable(df: pd.DataFrame, drop_ambiguous: bool) -> pd.Series:
    m = df["label"].notna()
    if drop_ambiguous:
        m &= ~df["ambiguous"].astype(bool)
    return m


def fit_fold_models(d: pd.DataFrame, y: np.ndarray, tr_all: np.ndarray, k: int, at: str, cfg: dict,
                    models: tuple = ("prior", "cue")) -> dict:
    """fold k 의 모델을 tr_all 행으로 적합. crossfit 과 deploy(k = -1, 전체 학습 fold)가 같은 코드를 쓴다."""
    seed, cv = cfg["seed"], cfg["cv"]
    K = N_CLASSES[at]
    cal = split_groups(d.loc[tr_all, cv["group"]], cv["calib_frac"], seed + int(k)).to_numpy()
    idx_tr = np.nonzero(tr_all)[0]
    fit_i, cal_i = idx_tr[~cal], idx_tr[cal]
    out = {"fit_i": fit_i, "cal_i": cal_i}
    if "prior" in models:
        C_fit, C_cal = ctx_frame(d.iloc[fit_i], at), ctx_frame(d.iloc[cal_i], at)
        sel = select_prior_params(C_fit, y[fit_i], d.iloc[fit_i][cv["group"]], BACKOFF[at], K,
                                  cfg["prior"], seed + int(k))
        pm = PriorTable(BACKOFF[at], K, cfg["prior"]["alpha"], sel["beta"], int(sel["n_min"]))
        pm.fit(C_fit, y[fit_i])
        if len(cal_i):
            pm.calibrate(C_cal, y[cal_i])
        out["prior"], out["sel"] = pm, sel
    if "cue" in models:
        cm = CueModel(K, winsor=tuple(cfg["cue"]["winsor"]), interactions=cfg["cue"]["interactions"],
                      max_iter=cfg["cue"]["max_iter"], seed=seed)
        cm.fit(d.iloc[fit_i], y[fit_i], d.iloc[cal_i], y[cal_i], cfg["cue"]["C_grid"])
        out["cue"] = cm
    return out


def fit_deploy(df: pd.DataFrame, cfg: dict) -> dict:
    """배포용 모델: 학습 fold(≥0) 전체로 적합 = crossfit 이 holdout(fold -1)을 예측할 때와 같은 모델.
    반환: {agent_type: (PriorTable, CueModel)}"""
    out = {}
    for at in cfg["sampling"]["agent_types"]:
        d = df[(df["agent_type"] == at) & usable(df, cfg["labels"]["drop_ambiguous"])].reset_index(drop=True)
        if d.empty:
            continue
        tr = (d["fold"] >= 0).to_numpy()
        fm = fit_fold_models(d, d["label"].to_numpy(int), tr, -1, at, cfg)
        out[at] = (fm["prior"], fm["cue"])
    return out


def crossfit(df: pd.DataFrame, cfg: dict, models: tuple = ("prior", "cue"),
             verbose: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """반환: prior_probs, cue_probs (sample_id, p_0.., model_fold, ...), report."""
    seed, cv = cfg["seed"], cfg["cv"]
    prior_rows, cue_rows, report = [], [], {}
    for at in cfg["sampling"]["agent_types"]:
        d = df[(df["agent_type"] == at) & usable(df, cfg["labels"]["drop_ambiguous"])].reset_index(drop=True)
        if d.empty:
            continue
        K = N_CLASSES[at]
        y = d["label"].to_numpy(int)
        P_prior = np.full((len(d), K), np.nan)
        P_cue = np.full((len(d), K), np.nan)
        P_marg = np.full((len(d), K), np.nan)
        info = {"folds": []}
        bl, bn, T_prior = np.zeros(len(d), np.int8), np.zeros(len(d)), np.ones(len(d))
        T_cue = np.ones(len(d))
        for k in sorted(d["fold"].unique()):
            te = (d["fold"] == k).to_numpy()
            tr_all = ~te & (d["fold"] >= 0).to_numpy()
            if not tr_all.any():
                continue
            fm = fit_fold_models(d, y, tr_all, int(k), at, cfg, models)
            fit_i, cal_i = fm["fit_i"], fm["cal_i"]
            cnt = np.bincount(y[fit_i], minlength=K) + 0.5
            P_marg[te] = cnt / cnt.sum()
            fi = {"fold": int(k), "n_fit": len(fit_i), "n_cal": len(cal_i), "n_test": int(te.sum())}
            if "prior" in models:
                pm, C_te = fm["prior"], ctx_frame(d[te], at)
                P_prior[te] = pm.predict_proba(C_te)
                bl[te], bn[te], T_prior[te] = pm.backoff_level(C_te), pm.cell_n(C_te), pm.T
                fi.update({"beta": fm["sel"]["beta"], "n_min": int(fm["sel"]["n_min"]), "T_prior": pm.T})
            if "cue" in models:
                cm = fm["cue"]
                P_cue[te] = cm.predict_proba(d[te])
                T_cue[te] = cm.T
                fi.update({"C": cm.C, "T_cue": cm.T})
            info["folds"].append(fi)
            if verbose:
                print(f"[{at}] fold {k}: {fi}")
        oof = (d["fold"] >= 0).to_numpy()
        ho = ~oof
        if ho.any():
            info["holdout"] = {"n": int(ho.sum()), "nll_marginal": nll(P_marg[ho], y[ho])}
            for name, P in (("prior", P_prior), ("cue", P_cue)):
                if name in models:
                    info["holdout"][f"nll_{name}"] = nll(P[ho], y[ho])
                    info["holdout"][f"ece_{name}"] = ece(P[ho], y[ho])
        info["n"] = int(oof.sum())
        info["label_dist"] = np.bincount(y[oof], minlength=K).tolist()
        info["nll_marginal"] = nll(P_marg[oof], y[oof])
        info["nll_marginal_ps"] = per_sample_nll(P_marg[oof], y[oof])
        base = d[["sample_id", "clip_token", "log_name", "fold"]].copy()
        if "prior" in models:
            info["nll_prior"] = nll(P_prior[oof], y[oof])
            info["nll_prior_ps"] = per_sample_nll(P_prior[oof], y[oof])
            info["ece_prior"] = ece(P_prior[oof], y[oof])
            pr = base.copy()
            for c in range(K):
                pr[f"p_{c}"] = P_prior[:, c]
            pr["model_fold"], pr["backoff_level"], pr["cell_n"], pr["temperature"] = d["fold"], bl, bn, T_prior
            pr["agent_type"] = at
            prior_rows.append(pr)
        if "cue" in models:
            info["nll_cue"] = nll(P_cue[oof], y[oof])
            info["nll_cue_ps"] = per_sample_nll(P_cue[oof], y[oof])
            info["ece_cue"] = ece(P_cue[oof], y[oof])
            cu = base.copy()
            for c in range(K):
                cu[f"p_{c}"] = P_cue[:, c]
            cu["model_fold"], cu["temperature"], cu["agent_type"] = d["fold"], T_cue, at
            cue_rows.append(cu)
        info["groups"] = d.loc[oof, cv["group"]].to_numpy()
        info["y"] = y[oof]
        report[at] = info
    cat = lambda rows: pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()  # noqa: E731
    return cat(prior_rows), cat(cue_rows), report


def bootstrap_diff(a: np.ndarray, b: np.ndarray, groups: np.ndarray, n_boot: int = 1000,
                   seed: int = 0, ci: float = 0.95) -> tuple[float, float, float]:
    """그룹(로그) 단위 부트스트랩: mean(a - b) 와 CI."""
    df = pd.DataFrame({"g": groups, "d": a - b})
    agg = df.groupby("g")["d"].agg(["sum", "count"])
    s, c = agg["sum"].to_numpy(), agg["count"].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(s), size=(n_boot, len(s)))
    boots = s[idx].sum(1) / c[idx].sum(1)
    lo, hi = np.quantile(boots, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return float(s.sum() / c.sum()), float(lo), float(hi)


def h1_summary(report: dict, model: str, n_boot: int = 1000, seed: int = 0) -> pd.DataFrame:
    """H1: NLL(model) < NLL(marginal), 로그 부트스트랩 95% CI 상한 < 0 이면 통과."""
    rows = []
    for at, info in report.items():
        if f"nll_{model}_ps" not in info:
            continue
        m, lo, hi = bootstrap_diff(info[f"nll_{model}_ps"], info["nll_marginal_ps"], info["groups"], n_boot, seed)
        rows.append({"agent_type": at, "model": model, "n": info["n"],
                     f"nll_{model}": info[f"nll_{model}"], "nll_marginal": info["nll_marginal"],
                     "diff": m, "ci_lo": lo, "ci_hi": hi, "ece": info.get(f"ece_{model}"),
                     "pass": bool(hi < 0)})
        ho = info.get("holdout")
        if ho and f"nll_{model}" in ho:   # holdout(validation): train 전체 모델의 외부 검증 (판정에는 안 씀)
            rows[-1].update({"n_holdout": ho["n"], f"nll_{model}_holdout": ho[f"nll_{model}"],
                             "nll_marginal_holdout": ho["nll_marginal"], "ece_holdout": ho[f"ece_{model}"]})
    return pd.DataFrame(rows)
