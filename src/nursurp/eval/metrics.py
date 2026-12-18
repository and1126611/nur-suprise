"""precision@k, Wilson CI, 부트스트랩 차이 CI, 순위 비교 (설계서 9.2)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, norm, spearmanr


def precision_at_k(ranked_ids: list, positives: set, k: int) -> float:
    top = list(ranked_ids)[:k]
    return float(np.mean([i in positives for i in top])) if top else float("nan")


def wilson_ci(successes: int, n: int, ci: float = 0.90) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    z = norm.ppf(1 - (1 - ci) / 2)
    p = successes / n
    den = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return float(c - h), float(c + h)


def bootstrap_prop_diff(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, ci: float = 0.90,
                        seed: int = 0) -> tuple[float, float, float]:
    """두 이진 벡터(각 방법의 top-k 판정)의 비율 차이 a-b 와 CI. 각각 독립 복원추출."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    da = a[rng.integers(0, len(a), (n_boot, len(a)))].mean(1)
    db = b[rng.integers(0, len(b), (n_boot, len(b)))].mean(1)
    lo, hi = np.quantile(da - db, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return float(a.mean() - b.mean()), float(lo), float(hi)


def jaccard(a, b) -> float:
    a, b = set(a), set(b)
    return len(a & b) / max(len(a | b), 1)


def rank_corr(x, y) -> float:
    return float(spearmanr(x, y).statistic)


def keyword_lift(hit_top: np.ndarray, hit_ref: np.ndarray) -> dict:
    a, b = int(np.sum(hit_top)), int(np.sum(hit_ref))
    na, nb = len(hit_top), len(hit_ref)
    rate_t, rate_r = a / max(na, 1), b / max(nb, 1)
    p = fisher_exact([[a, na - a], [b, nb - b]], alternative="greater").pvalue if na and nb else float("nan")
    return {"rate_top": rate_t, "rate_ref": rate_r, "lift": rate_t / rate_r if rate_r > 0 else (float("inf") if rate_t > 0 else float("nan")),
            "fisher_p": float(p), "n_top": na, "n_ref": nb}


def method_table(clips: pd.DataFrame, verdicts: pd.Series, methods: list[str], k: int,
                 strict: int = 2, n_boot: int = 10000, ci: float = 0.90, seed: int = 0) -> pd.DataFrame:
    """verdicts: clip_token → verdict(0/1/2). 각 방법 top-k 의 precision 과 M(js) 대비 차이."""
    rows, hits = [], {}
    for m in methods:
        ids = clips.sort_values(f"rank_{m}")["clip_token"].head(k).tolist()
        v = verdicts.reindex(ids)
        if v.isna().any():
            raise ValueError(f"{m}: 검토되지 않은 클립 {v.isna().sum()}개")
        strict_hit = (v >= strict).to_numpy(float)
        lenient_hit = (v >= 1).to_numpy(float)
        hits[m] = strict_hit
        lo, hi = wilson_ci(int(strict_hit.sum()), len(strict_hit), ci)
        rows.append({"method": m, "k": len(ids), "p_at_k_strict": strict_hit.mean(), "wilson_lo": lo,
                     "wilson_hi": hi, "p_at_k_lenient": lenient_hit.mean()})
    out = pd.DataFrame(rows)
    if "js" in hits:
        diffs = [bootstrap_prop_diff(hits["js"], hits[m], n_boot, ci, seed) if m != "js" else (0.0, 0.0, 0.0)
                 for m in out["method"]]
        out["js_minus_m"] = [d[0] for d in diffs]
        out["js_minus_m_lo"] = [d[1] for d in diffs]
        out["js_minus_m_hi"] = [d[2] for d in diffs]
    return out


def h2_verdict(table: pd.DataFrame, random_method: str = "random_0", margin_random: float = 0.20,
               margin_cue: float = 0.10) -> dict:
    t = table.set_index("method")
    d_r = t.loc["js", "p_at_k_strict"] - t.loc[random_method, "p_at_k_strict"]
    d_c = t.loc["js", "p_at_k_strict"] - t.loc["cue_nll", "p_at_k_strict"]
    return {"js_minus_random": float(d_r), "js_minus_cue_nll": float(d_c),
            "pass": bool(d_r >= margin_random and d_c >= margin_cue)}
