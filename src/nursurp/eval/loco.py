"""도시 단위 leave-one-city-out(LOCO): Surprise 를 '도시 사전확률 항'과 '동작 단서 항'으로 나눠 전이를 검정.

분해 (샘플마다, y = 실제 라벨):
    p(y | 맥락, 단서) = softmax_y( log π(·|맥락) + λ(·; 단서) )
    S       = −log p(y|맥락,단서)               (Surprise)
    S_prior = −log π(y|맥락)                     (도시 사전확률 항)
    S_cue   = S − S_prior                        (동작 단서 항; 정규화 상수 포함)
λ 는 log π 를 오프셋으로 둔 다항 로지스틱 회귀(OffsetCueModel)로 적합한다. 그래서 λ 는 '사전확률에서
출발해 단서가 로그 오즈를 얼마나 옮기는가'(우도비)이고, 사전확률이 바뀌어도 λ 자체는 그대로 쓸 수 있다.
S_cue 는 정규화 상수를 통해 π 에 의존하므로, 불변성 검정은 S_cue 가 아니라 λ 의 교체 비용으로 한다.

검정 (도착 도시 d 의 test 로그에서, 출발 도시 s 의 모델과 d 자신의 모델을 섞어 NLL 비교):
    G_prior = NLL[log π_s + λ_d] − NLL[log π_d + λ_d]   사전확률만 다른 도시 것으로 바꾼 비용
    G_cue   = NLL[log π_d + λ_s] − NLL[log π_d + λ_d]   단서 항만 다른 도시 것으로 바꾼 비용
    slope a : softmax(log π_d + a·λ_s) 를 d 의 fit 로그에서 맞춘 계수 (1 에 가까우면 λ 가 그대로 통함)
가설 H5: 도시를 바꾸면 G_prior > 0 (CI 하한 > 0) 이고 |G_cue| ≤ cue_tol.
대조: 같은 도시 안에서 차량 단위로 반씩 나눈 '가짜 도시' 쌍에 같은 절차 → G 의 우연 수준.
      도시 간 G_prior 가 도시 안 G_prior 보다 크고(차이 CI 하한 > 0), G_cue 는 차이가 없어야 '도시 효과'.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from nursurp.context.features import BACKOFF
from nursurp.crossfit import ctx_frame, usable
from nursurp.cue.calibrate import per_sample_nll
from nursurp.cue.model import CueModel
from nursurp.folds import assign_folds, split_groups
from nursurp.labels.classes import N_CLASSES
from nursurp.prior.table import PriorTable, select_prior_params

EPS = 1e-6


def loco_levels(at: str, cfg: dict) -> list[list[str]]:
    """도시별로 따로 맞추는 사전확률의 백오프 수준 (location 키 없음).
    loco.with_tod 이면 맨 위에 시간대(tod)를 붙인 수준을 하나 더 둔다 (시간대 분포가 도시마다 크게 달라서)."""
    levels = [list(l) for l in BACKOFF[at][2:]]
    if cfg.get("loco", {}).get("with_tod"):
        levels = [["tod"] + levels[0]] + levels
    return levels


def _log_softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def _nll_ps(logits: np.ndarray, y: np.ndarray) -> np.ndarray:
    return -_log_softmax(logits)[np.arange(len(y)), y]


class OffsetCueModel:
    """softmax(offset + A W + b) 의 다항 로지스틱 회귀. offset = log π (사전확률), L2 는 W 에만 (sklearn 의 C 와 같은 뜻)."""

    def __init__(self, n_classes: int, winsor=(0.01, 0.99), max_iter: int = 500):
        self.K, self.max_iter = n_classes, max_iter
        self._prep = CueModel(n_classes, winsor=winsor)   # 단서 전처리(윈저화·결측 표시·표준화)만 빌려 씀

    def _A(self, X: pd.DataFrame) -> np.ndarray:
        return self._prep.scaler.transform(self._prep._transform(X))

    def _fit_C(self, A, off, y, C, w0=None):
        N, D = A.shape
        K = self.K
        Y = np.eye(K)[y]

        def f(theta):
            W, b = theta[: D * K].reshape(D, K), theta[D * K:]
            z = off + A @ W + b
            ls = _log_softmax(z)
            P = np.exp(ls)
            loss = -(Y * ls).sum() + 0.5 / C * (W ** 2).sum() + 0.5e-6 * (b ** 2).sum()
            G = P - Y
            gW = A.T @ G + W / C
            gb = G.sum(0) + 1e-6 * b
            return loss / N, np.concatenate([gW.ravel(), gb]) / N

        x0 = w0 if w0 is not None else np.zeros(D * K + K)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = minimize(f, x0, jac=True, method="L-BFGS-B", options={"maxiter": self.max_iter})
        return r.x

    def fit(self, X, y, off, X_cal, y_cal, off_cal, C_grid) -> "OffsetCueModel":
        y, y_cal = np.asarray(y, int), np.asarray(y_cal, int)
        self._prep._prep_fit(X)
        from sklearn.preprocessing import StandardScaler
        self._prep.scaler = StandardScaler().fit(self._prep._transform(X))
        A, Ac = self._A(X), self._A(X_cal)
        D = A.shape[1]
        best, self.C_scores = None, {}
        for C in sorted(C_grid):   # 정규화가 강한 쪽부터, 직전 해에서 이어서 출발
            theta = self._fit_C(A, off, y, C, best[2] if best else None)
            W, b = theta[: D * self.K].reshape(D, self.K), theta[D * self.K:]
            s = _nll_ps(off_cal + Ac @ W + b, y_cal).mean() if len(y_cal) else 0.0
            self.C_scores[C] = float(s)
            if best is None or s < best[0]:
                best = (s, C, theta)
        # 고른 C 로 fit+cal 전체 재적합
        A_all, off_all, y_all = np.vstack([A, Ac]), np.vstack([off, off_cal]), np.concatenate([y, y_cal])
        theta = self._fit_C(A_all, off_all, y_all, best[1], best[2])
        self.C = best[1]
        self.W, self.b = theta[: D * self.K].reshape(D, self.K), theta[D * self.K:]
        return self

    def lam(self, X: pd.DataFrame) -> np.ndarray:
        """단서 항 λ(·; 단서): 사전확률 로그 위에 더해지는 로그 오즈 이동."""
        return self._A(X) @ self.W + self.b


class CityModel:
    """한 '도시'(또는 도시 안 절반)의 fit 로그로 맞춘 π(맥락 사전확률, location 키 없음)와 λ(오프셋 단서)."""

    def __init__(self, d: pd.DataFrame, at: str, cfg: dict, seed: int):
        K = N_CLASSES[at]
        self.K, self.at = K, at
        lc = cfg.get("loco", {})
        levels = loco_levels(at, cfg)                  # 도시마다 따로 적합하므로 location 키 제거
        gcol = cfg["cv"]["group"]
        y = d["label"].to_numpy(int)
        C = ctx_frame(d, at)
        sel = select_prior_params(C, y, d[gcol], levels, K, cfg["prior"], seed)
        self.prior_params = sel
        mk = lambda: PriorTable(levels, K, cfg["prior"]["alpha"], sel["beta"], int(sel["n_min"]))  # noqa: E731
        # λ 학습용 오프셋은 out-of-fold π (같은 샘플로 맞춘 π 를 오프셋으로 쓰면 λ 가 작게 추정됨)
        inner = assign_folds(d[gcol].reset_index(drop=True), int(lc.get("inner_folds", 3)), seed).to_numpy()
        off = np.zeros((len(d), K))
        for k in np.unique(inner):
            m = mk().fit(C[inner != k], y[inner != k])
            off[inner == k] = np.log(np.clip(m.predict_proba(C[inner == k], apply_T=False), EPS, 1))
        self.prior = mk().fit(C, y)                    # 평가용 π: fit 로그 전체
        cal = split_groups(d[gcol], cfg["cv"]["calib_frac"], seed + 1).to_numpy()
        self.cue = OffsetCueModel(K, winsor=tuple(cfg["cue"]["winsor"]), max_iter=int(lc.get("max_iter", 500)))
        self.cue.fit(d[~cal], y[~cal], off[~cal], d[cal], y[cal], off[cal], cfg["cue"]["C_grid"])

    def log_prior(self, d: pd.DataFrame) -> np.ndarray:
        return np.log(np.clip(self.prior.predict_proba(ctx_frame(d, self.at), apply_T=False), EPS, 1))


def _slope(lp: np.ndarray, lam: np.ndarray, y: np.ndarray) -> float:
    """softmax(lp + a·lam) 의 NLL 을 최소화하는 a (1차원)."""
    from scipy.optimize import minimize_scalar
    r = minimize_scalar(lambda a: _nll_ps(lp + a * lam, y).mean(), bounds=(0.0, 3.0), method="bounded")
    return float(r.x)


def _fit_intercept(logits: np.ndarray, y: np.ndarray, K: int) -> np.ndarray:
    """softmax(logits + c) 의 NLL 을 최소화하는 클래스별 절편 c (c[0] = 0 고정, K−1 개). 평균 보정(recalibration-in-the-large)."""
    Y = np.eye(K)[y]

    def f(c1):
        c = np.concatenate([[0.0], c1])
        ls = _log_softmax(logits + c)
        return -(Y * ls).sum() / len(y), -(Y - np.exp(ls)).sum(0)[1:] / len(y)
    r = minimize(f, np.zeros(K - 1), jac=True, method="L-BFGS-B")
    return np.concatenate([[0.0], r.x])


def _boot_mean(diff: np.ndarray, groups: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    """그룹(로그) 단위 부트스트랩 평균 분포."""
    df = pd.DataFrame({"g": groups, "d": diff})
    agg = df.groupby("g")["d"].agg(["sum", "count"])
    s, c = agg["sum"].to_numpy(), agg["count"].to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(s), size=(n_boot, len(s)))
    return s[idx].sum(1) / c[idx].sum(1)


def _ci(b: np.ndarray) -> tuple[float, float]:
    lo, hi = np.quantile(b, [0.025, 0.975])
    return float(lo), float(hi)


def split_fit_test(d: pd.DataFrame, cfg: dict, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    m = split_groups(d[cfg["cv"]["group"]], cfg.get("loco", {}).get("test_frac", 0.3), seed).to_numpy()
    return d[~m].reset_index(drop=True), d[m].reset_index(drop=True)


def transfer(src: CityModel, dst: CityModel, dst_fit: pd.DataFrame, dst_test: pd.DataFrame,
             cfg: dict, seed: int) -> tuple[dict, dict]:
    """src → dst. 반환: (요약 dict, 부트스트랩 분포 dict). 부트스트랩은 dst test 로그 단위."""
    lc, gcol = cfg.get("loco", {}), cfg["cv"]["group"]
    y = dst_test["label"].to_numpy(int)
    lp_d, lp_s = dst.log_prior(dst_test), src.log_prior(dst_test)
    lam_d, lam_s = dst.cue.lam(dst_test), src.cue.lam(dst_test)
    # λ 의 클래스별 상수 몫: 두 모델을 같은 입력(d 의 fit 로그) 위에서 평균 → 단서 분포 차이가 섞이지 않음
    m_s, m_d = src.cue.lam(dst_fit).mean(0), dst.cue.lam(dst_fit).mean(0)
    if cfg.get("loco", {}).get("reattribute_const"):
        # 상수 몫을 사전확률 항으로 옮김: log π' = log π + m, λ' = λ − m (전체 모델 log π + λ 는 그대로)
        lp_d, lp_s, lam_d, lam_s = lp_d + m_d, lp_s + m_s, lam_d - m_d, lam_s - m_s
        m_s, m_d = np.zeros_like(m_s), np.zeros_like(m_d)
    own = _nll_ps(lp_d + lam_d, y)
    sw_prior = _nll_ps(lp_s + lam_d, y)
    sw_cue = _nll_ps(lp_d + lam_s, y)
    # 평균 보정 분해 (loco.decomp = recal): s 의 λ 를 d 에 쓸 때 d 의 fit 로그에서 클래스별 절편 c_s 만 다시 맞춘다.
    #   단서 의미 비용  = NLL[log π_d + λ_s + c_s] − NLL[log π_d + λ_d + c_d]   (절편으로 못 고치는 몫)
    #   라벨 비율 몫    = 절편으로 고쳐지는 몫 → 사전확률 항으로: 사전확률 교체 비용 = NLL[log π_s + λ_d − c_s + c_d] − 같은 기준
    # (c_d 는 d 자신의 모델에 같은 보정을 한 것 ≈ 0. 평균이 아니라 최적화라 λ 가 극단값이어도 안정적)
    K = dst.K
    lpf_d0, lamf_s0, lamf_d0 = dst.log_prior(dst_fit), src.cue.lam(dst_fit), dst.cue.lam(dst_fit)
    yf0 = dst_fit["label"].to_numpy(int)
    c_s = _fit_intercept(lpf_d0 + lamf_s0, yf0, K)
    c_d = _fit_intercept(lpf_d0 + lamf_d0, yf0, K)
    own_rc = _nll_ps(lp_d + lam_d + c_d, y)
    sw_cue_rc = _nll_ps(lp_d + lam_s + c_s, y)
    sw_prior_rc = _nll_ps(lp_s + lam_d - c_s + c_d, y)
    if lc.get("decomp", "raw") == "recal":   # 주 지표(G_prior, G_cue)를 평균 보정 정의로
        own, sw_prior, sw_cue = own_rc, sw_prior_rc, sw_cue_rc
    # λ = (클래스별 상수 m) + (단서에 따라 변하는 부분). 상수 몫은 라벨 비율처럼 모든 샘플의 클래스 로그
    # 오즈를 똑같이 옮기므로 사전확률 성격, 변하는 몫이 '단서 의미' 차이.
    sw_cue_const = _nll_ps(lp_d + (lam_d - m_d) + m_s, y)   # 상수만 s 것
    sw_cue_vary = _nll_ps(lp_d + (lam_s - m_s) + m_d, y)    # 변하는 부분만 s 것
    sp_d, sp_s = -lp_d[np.arange(len(y)), y], -lp_s[np.arange(len(y)), y]
    g = dst_test[gcol].to_numpy()
    nb = int(lc.get("n_boot", 1000))
    boots = {"G_prior": _boot_mean(sw_prior - own, g, nb, seed), "G_cue": _boot_mean(sw_cue - own, g, nb, seed)}
    boots["G_prior_minus_G_cue"] = boots["G_prior"] - boots["G_cue"]   # 같은 재표본 → 짝지은 차이
    boots["G_cue_const"] = _boot_mean(sw_cue_const - own, g, nb, seed)
    boots["G_cue_vary"] = _boot_mean(sw_cue_vary - own, g, nb, seed)
    boots["G_prior_minus_G_cue_vary"] = boots["G_prior"] - boots["G_cue_vary"]
    yf = dst_fit["label"].to_numpy(int)
    lpf_d, lamf_s, lamf_d = dst.log_prior(dst_fit), src.cue.lam(dst_fit), dst.cue.lam(dst_fit)
    if cfg.get("loco", {}).get("reattribute_const"):
        ms, md = lamf_s.mean(0), lamf_d.mean(0)
        lpf_d, lamf_s, lamf_d = lpf_d + md, lamf_s - ms, lamf_d - md
    res = {
        "n_test": len(y), "n_test_logs": int(pd.Series(g).nunique()),
        "nll_own": float(own.mean()),
        "S_prior_own": float(sp_d.mean()), "S_prior_src": float(sp_s.mean()),   # 사전확률 항 평균 (d 자신 / s 것)
        "S_cue_own": float((own - sp_d).mean()), "S_cue_src_prior": float((sw_prior - sp_s).mean()),
        "G_prior": float((sw_prior - own).mean()), "G_cue": float((sw_cue - own).mean()),
        "slope_cue": _slope(lpf_d, lamf_s, yf),
        "slope_cue_own": _slope(lpf_d, lamf_d, yf),
        "C_src": src.cue.C, "C_dst": dst.cue.C,
        "beta_src": src.prior_params["beta"], "beta_dst": dst.prior_params["beta"],
    }
    res["G_prior_minus_G_cue"] = res["G_prior"] - res["G_cue"]
    res["decomp"] = lc.get("decomp", "raw")
    res["G_cue_recal_base"] = float((_nll_ps(lp_d + lam_s, y) - own_rc).mean() - (sw_cue_rc - own_rc).mean())  # 절편으로 고쳐진 몫
    res["c_s_maxabs"] = float(np.abs(c_s - c_s.mean()).max())     # 필요한 절편 보정 크기 (로그 오즈)
    res["G_cue_const"], res["G_cue_vary"] = float((sw_cue_const - own).mean()), float((sw_cue_vary - own).mean())
    res["lam_const_diff"] = float(np.abs((m_s - m_s.mean()) - (m_d - m_d.mean())).max())   # 상수 차이의 최대 (로그 오즈)
    # 라벨별 기여 (합 = G): 어느 행동에서 교체 비용이 생기는지
    n = len(y)
    for k in range(dst.K):
        m = y == k
        res[f"G_prior_y{k}"] = float((sw_prior - own)[m].sum() / n)
        res[f"G_cue_y{k}"] = float((sw_cue - own)[m].sum() / n)
        res[f"G_cue_const_y{k}"] = float((sw_cue_const - own)[m].sum() / n)
        res[f"G_cue_vary_y{k}"] = float((sw_cue_vary - own)[m].sum() / n)
        res[f"frac_y{k}"] = float(m.mean())
    for k, b in boots.items():
        res[f"{k}_lo"], res[f"{k}_hi"] = _ci(b)
    return res, boots


def vehicle_halves(d: pd.DataFrame, seed: int) -> pd.Series:
    """같은 도시 안에서 차량(로그 이름의 차량 ID) 단위로 두 절반(0/1). 샘플 수가 비슷하게."""
    ln = d["log_name"].astype(str)
    veh = ln.str.extract(r"^\d{4}(?:\.\d{2}){5}_([A-Za-z0-9]+)")[0].fillna(ln)   # 실제 형식이 아니면 로그 단위
    if veh.nunique() < 2:
        raise ValueError(f"차량 절반 대조를 만들 수 없음: 차량 {veh.nunique()}대")
    # 무작위 순서로 섞은 뒤 샘플이 적은 쪽에 탐욕 배정. (assign_folds 는 큰 그룹부터 정렬해서 그룹 크기가
    # 모두 다르면 seed 와 무관하게 같은 분할이 나온다 → 2026-12-13 이전 탐색의 차량 절반은 seed 마다 같았음)
    w = veh.value_counts()
    order = w.index.to_numpy()[np.random.default_rng(seed).permutation(len(w))]
    load, gmap = np.zeros(2), {}
    for v in order:
        k = int(np.argmin(load))
        gmap[v] = k
        load[k] += w[v]
    return veh.map(gmap).astype("int8")


def run_loco(samples: pd.DataFrame, at: str, cfg: dict, cities: list[str], seed: int,
             verbose: bool = True) -> tuple[pd.DataFrame, dict]:
    """도시 간(LOCO) 두 방향 + 도시마다 차량 절반 대조 두 방향. 반환: 행 = (condition, src, dst)."""
    d = samples[(samples["agent_type"] == at) & usable(samples, cfg["labels"]["drop_ambiguous"])]
    groups = {}
    for i, c in enumerate(cities):
        groups[c] = d[d["location"] == c].reset_index(drop=True)
        h = vehicle_halves(groups[c], seed + 10 + i)
        for k in (0, 1):
            groups[f"{c}#h{k}"] = groups[c][(h == k).to_numpy()].reset_index(drop=True)
    pairs = [("between", cities[0], cities[1]), ("between", cities[1], cities[0])]
    for c in cities:
        pairs += [("within", f"{c}#h0", f"{c}#h1"), ("within", f"{c}#h1", f"{c}#h0")]
    fits, models = {}, {}
    for j, name in enumerate(dict.fromkeys(n for _, a, b in pairs for n in (a, b))):
        fits[name] = split_fit_test(groups[name], cfg, seed + 100 + j)
        models[name] = CityModel(fits[name][0], at, cfg, seed + 200 + j)
        if verbose:
            print(f"  [{at}] fit {name}: n_fit={len(fits[name][0])} n_test={len(fits[name][1])} "
                  f"β={models[name].prior_params['beta']} C={models[name].cue.C}", flush=True)
    rows, boots = [], {}
    for cond, a, b in pairs:
        r, bt = transfer(models[a], models[b], fits[b][0], fits[b][1], cfg, seed + 300)
        rows.append({"agent_type": at, "condition": cond, "src": a, "dst": b, **r})
        boots[(at, cond, a, b)] = bt
    return pd.DataFrame(rows), boots


def h5_summary(res: pd.DataFrame, boots: dict, cfg: dict) -> pd.DataFrame:
    """H5 판정 (유형마다): 도시 간 두 방향 모두 G_prior CI 하한 > 0 이고 |G_cue| ≤ cue_tol,
    그리고 도시 간 평균 − 도시 안 평균: G_prior 차이 CI 하한 > 0, G_cue 차이 CI 가 ±cue_tol 안."""
    tol = float(cfg.get("loco", {}).get("cue_tol", 0.02))
    out = []
    for at, r in res.groupby("agent_type"):
        bt = {k[1:]: v for k, v in boots.items() if k[0] == at}   # 키 = (agent_type, condition, src, dst)

        def pooled(cond, key):
            bs = [v[key] for (c, _, _), v in bt.items() if c == cond]
            return np.mean(bs, axis=0)
        row = {"agent_type": at}
        for key in ("G_prior", "G_cue"):
            bw, bb = pooled("within", key), pooled("between", key)
            row[f"{key}_between"] = float(r.loc[r.condition == "between", key].mean())
            row[f"{key}_within"] = float(r.loc[r.condition == "within", key].mean())
            row[f"{key}_excess"] = row[f"{key}_between"] - row[f"{key}_within"]
            row[f"{key}_excess_lo"], row[f"{key}_excess_hi"] = _ci(bb - bw)   # 서로 다른 test 집합 → 독립 재표본
        btw = r[r.condition == "between"]
        row["dir_prior_pos"] = bool((btw["G_prior_lo"] > 0).all())
        row["dir_cue_small"] = bool((btw["G_cue"].abs() <= tol).all())
        row["excess_prior_pos"] = row["G_prior_excess_lo"] > 0
        row["excess_cue_null"] = (row["G_cue_excess_lo"] >= -tol) and (row["G_cue_excess_hi"] <= tol)
        row["h5_pass"] = bool(row["dir_prior_pos"] and row["dir_cue_small"] and row["excess_prior_pos"]
                              and row["excess_cue_null"])
        out.append(row)
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------------------------
# 확인 실험 (경로 A): 모델은 기존 학습 fold 로만 적합해 고정하고, 새 데이터(eval2)는 평가에만 쓴다.
#   - seed 마다 도시별 학습 데이터를 차량 절반 h0/h1 로 나눠 모델 4개(도시 2 × 절반 2)를 맞춘다.
#   - 도시 간:  S#hk → D#hk (k = 0, 1)       도시 안: D#h(1−k) → D#hk
#     → 같은 도착 모델 D#hk 를 두 조건이 공유하고, 출발 모델만 다르다 (모든 모델이 같은 크기).
#   - 평가는 모두 도착 도시의 eval2 샘플 전체에서. 같은 eval2 로그 재표본을 써서 짝지은 부트스트랩.
# ---------------------------------------------------------------------------------------------

def run_loco_confirm(train: pd.DataFrame, test: pd.DataFrame, at: str, cfg: dict, cities: list[str],
                     seed: int, verbose: bool = False) -> tuple[pd.DataFrame, dict]:
    use = lambda x: x[(x["agent_type"] == at) & usable(x, cfg["labels"]["drop_ambiguous"])]  # noqa: E731
    tr, te = use(train), use(test)
    models, fitdata, tests = {}, {}, {}
    for i, c in enumerate(cities):
        g = tr[tr["location"] == c].reset_index(drop=True)
        h = vehicle_halves(g, seed + 10 + i).to_numpy()
        tests[c] = te[te["location"] == c].reset_index(drop=True)
        if tests[c].empty:
            raise ValueError(f"평가 데이터에 {c} 샘플이 없음")
        for k in (0, 1):
            name = f"{c}#h{k}"
            fitdata[name] = g[h == k].reset_index(drop=True)
            models[name] = CityModel(fitdata[name], at, cfg, seed + 200 + 2 * i + k)
            if verbose:
                print(f"  [{at}] fit {name}: n={len(fitdata[name])} β={models[name].prior_params['beta']} "
                      f"C={models[name].cue.C}", flush=True)
    rows, boots = [], {}
    for s, d in ((cities[0], cities[1]), (cities[1], cities[0])):
        for k in (0, 1):
            dst = f"{d}#h{k}"
            for cond, src in (("between", f"{s}#h{k}"), ("within", f"{d}#h{1 - k}")):
                # 부트스트랩 seed 는 도착 도시마다 같게 → 같은 eval2 로그 재표본 (조건 간 짝지음)
                r, bt = transfer(models[src], models[dst], fitdata[dst], tests[d], cfg, seed + 300 + 7 * cities.index(d))
                rows.append({"agent_type": at, "condition": cond, "src": src, "dst": dst, "dst_city": d, **r})
                boots[(at, cond, src, dst)] = bt
    return pd.DataFrame(rows), boots


def confirm_summary(res: pd.DataFrame, boots: dict, cfg: dict, cities: list[str]) -> pd.DataFrame:
    """사전 등록 기준 (reports/prereg_h5.md), 유형마다 두 방향 평균:
      (a) 도시 간 − 도시 안 G_prior 의 95% CI 하한 > 0
      (b) 도시 간 − 도시 안 G_cue 의 95% CI 가 ±cue_tol 안
      (c) 도시 간 평균 |G_cue| ≤ cue_tol
      보행자 비대칭 (단측): 도시 간 평균 D = G_cue − G_prior 의 95% 단측 상한 < 0
    방향 평균 = 도착 도시 두 곳(각각 절반 k=0,1 평균)의 단순 평균."""
    tol = float(cfg.get("loco", {}).get("cue_tol", 0.02))
    out = []
    for at, r in res.groupby("agent_type"):
        def pooled(cond, key):
            per_city = []
            for d in cities:
                ks = [k for k in boots if k[0] == at and k[1] == cond and k[3].split("#")[0] == d]
                per_city.append(np.mean([boots[k][key] for k in ks], axis=0))
            return np.mean(per_city, axis=0)

        def point(cond, key):
            x = r[r.condition == cond]
            return float(x.groupby("dst_city")[key].mean().mean())
        row = {"agent_type": at}
        for key in ("G_prior", "G_cue"):
            row[f"{key}_between"], row[f"{key}_within"] = point("between", key), point("within", key)
            row[f"{key}_excess"] = row[f"{key}_between"] - row[f"{key}_within"]
            row[f"{key}_excess_lo"], row[f"{key}_excess_hi"] = _ci(pooled("between", key) - pooled("within", key))
            for d in cities:
                x = r[(r.condition == "between") & (r.dst_city == d)]
                row[f"{key}_to_{d}"] = float(x[key].mean())
        bd = pooled("between", "G_cue") - pooled("between", "G_prior")
        row["D_between"] = row["G_cue_between"] - row["G_prior_between"]
        row["D_between_hi95_1s"] = float(np.quantile(bd, 0.95))
        x = r[r.condition == "between"]
        row["slope_cue_between"] = float(x["slope_cue"].mean())
        row["a_prior_excess_pos"] = row["G_prior_excess_lo"] > 0
        row["b_cue_excess_null"] = (row["G_cue_excess_lo"] >= -tol) and (row["G_cue_excess_hi"] <= tol)
        row["c_cue_small"] = abs(row["G_cue_between"]) <= tol
        row["h5_pass"] = bool(row["a_prior_excess_pos"] and row["b_cue_excess_null"] and row["c_cue_small"])
        row["asym_pass"] = row["D_between_hi95_1s"] < 0
        out.append(row)
    return pd.DataFrame(out)
