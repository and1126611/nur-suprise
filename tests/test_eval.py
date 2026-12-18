"""Day 5–6: 평가 지표, 블라인드 풀, 키워드, ODD."""
import numpy as np
import pandas as pd
import pytest

from nursurp.crossfit import bootstrap_diff
from nursurp.eval.keywords import compile_keywords, hit_matrix, match_groups, window_text
from nursurp.eval.metrics import bootstrap_prop_diff, h2_verdict, method_table, precision_at_k, wilson_ci
from nursurp.eval.review import blind_pool, unblind
from nursurp.utils.cfg import ROOT, load_yaml


def test_precision_at_k():
    assert precision_at_k(["a", "b", "c", "d"], {"a", "c"}, 2) == 0.5
    assert precision_at_k(["a", "b", "c", "d"], {"a", "c"}, 4) == 0.5
    assert precision_at_k(["a"], {"a"}, 10) == 1.0


def test_wilson_ci_known_values():
    lo, hi = wilson_ci(10, 50, 0.95)
    assert lo == pytest.approx(0.1124, abs=1e-3) and hi == pytest.approx(0.3304, abs=1e-3)
    assert wilson_ci(0, 0) != wilson_ci(0, 0)   # nan


def _clips(n=40, seed=0):
    rng = np.random.default_rng(seed)
    c = pd.DataFrame({"clip_token": [f"c{i}" for i in range(n)]})
    for m in ("js", "random_0", "cue_nll", "speed_var"):
        c[f"rank_{m}"] = rng.permutation(n) + 1
    c["arg_quadrant"] = "agree"
    return c


def test_blind_pool_hides_method():
    review, key = blind_pool(_clips(), ["js", "random_0", "cue_nll", "speed_var"], 5, seed=0)
    assert list(review.columns) == ["review_id", "verdict", "category", "key_agent", "ego_relevant", "note"]
    assert "clip_token" not in review.columns and "method" not in review.columns
    assert set(key["method"]) == {"js", "random_0", "cue_nll", "speed_var"}


def test_blind_pool_dedup():
    c = _clips()
    c["rank_cue_nll"] = c["rank_js"]                 # 두 방법이 같은 top-k
    review, key = blind_pool(c, ["js", "cue_nll"], 5, seed=0)
    assert len(review) == 5 and key["review_id"].nunique() == 5 and len(key) == 10


def test_unblind_and_method_table():
    c = _clips()
    review, key = blind_pool(c, ["js", "random_0", "cue_nll", "speed_var"], 5, seed=0)
    with pytest.raises(ValueError):
        unblind(review, key)
    tok = key.drop_duplicates("review_id").set_index("review_id")["clip_token"]
    js_top = set(c.sort_values("rank_js")["clip_token"].head(5))
    review["verdict"] = [2 if tok[r] in js_top else 0 for r in review["review_id"]]
    rv = unblind(review, key)
    tab = method_table(c, rv["verdict"], ["js", "random_0", "cue_nll", "speed_var"], 5, n_boot=500)
    t = tab.set_index("method")
    assert t.loc["js", "p_at_k_strict"] == 1.0
    v = h2_verdict(tab)
    assert v["js_minus_random"] >= 0.0


def test_bootstrap_prop_diff_ci_contains_point():
    a, b = np.array([1, 1, 1, 0, 1] * 10), np.array([0, 1, 0, 0, 0] * 10)
    d, lo, hi = bootstrap_prop_diff(a, b, 2000)
    assert lo <= d <= hi and d == pytest.approx(0.6)


def test_keyword_matcher_cases():
    kw = compile_keywords(load_yaml(ROOT / "configs" / "keywords.yaml"))
    assert match_groups("A pedestrian is JAYWALKING mid-block", kw)["pedestrian_violation"]
    assert match_groups("the car had its turn signal on", kw)["deceptive_signal"]
    assert match_groups("vehicle signaled left but went straight", kw)["deceptive_signal"]
    assert not match_groups("ego keeps lane", kw)["unexpected"]
    h = hit_matrix(["sudden braking", "nothing"], kw)
    assert h["unexpected"].tolist() == [True, False] and h["any"].tolist() == [True, False]
    assert window_text({0: "a", 5: "b", 50: "c"}, 10, 10.0) == "a b"


def test_bootstrap_ci_shape():
    rng = np.random.default_rng(0)
    g = np.repeat(np.arange(30), 20)
    a, b = rng.normal(1.0, 1, 600), rng.normal(0.0, 1, 600)
    m, lo, hi = bootstrap_diff(a, b, g, 500)
    assert lo < m < hi and lo > 0.5


def test_odd_split_disjoint_locations(samples_df, cfg):
    from nursurp.eval.odd import pick_cities, run_direction
    c = {**cfg, "odd": {**cfg["odd"], "min_clips_per_city": 5, "n_boot": 50},
         "prior": {**cfg["prior"], "beta_grid": [10], "n_min_grid": [5]}, "cue": {**cfg["cue"], "C_grid": [1.0]}}
    cities = pick_cities(samples_df, 5)
    assert len(cities) == 2 and cities[0] != cities[1]
    r = run_direction(samples_df, cities[0], cities[1], "vehicle", c)
    assert r["src"] != r["dst"] and r["n_A_test"] > 0 and r["n_B_test"] > 0
    assert np.isfinite(r["d_prior"]) and r["ci_lo"] <= r["ci_hi"]


def test_label_shift_correction_sums_to_one(rng):
    P = rng.dirichlet(np.ones(4), 100)
    w = np.array([2.0, 0.5, 1.0, 1.0])
    adj = P * w
    adj /= adj.sum(1, keepdims=True)
    assert np.allclose(adj.sum(1), 1)


def test_stratified_pool_and_per_type_scores():
    from nursurp.eval.review import blind_pool_strata
    from nursurp.score.aggregate import clip_scores_by_type
    rng = np.random.default_rng(0)
    rows = []
    for c in range(40):
        for at in ("vehicle", "pedestrian"):
            if at == "pedestrian" and c % 4 == 0:
                continue                                   # 일부 클립엔 보행자 없음
            for j in range(6):
                js = rng.random() * (1.0 if at == "vehicle" else 0.5)   # 보행자 JS 가 전반적으로 작음
                rows.append({"sample_id": f"{c}_{at}_{j}", "clip_token": f"c{c:02d}", "agent_type": at, "js": js,
                             "nll_prior": rng.random(), "nll_cue": rng.random(), "speed_var": rng.random(),
                             "quadrant": "agree"})
    s = pd.DataFrame(rows)
    bt = clip_scores_by_type(s, min_samples=5)
    assert set(bt["stratum"]) == {"vehicle", "pedestrian"}
    assert (bt[bt.stratum == "pedestrian"]["clip_token"].str[1:].astype(int) % 4 != 0).all()
    strata = {st: g for st, g in bt.groupby("stratum")}
    review, key = blind_pool_strata(strata, ["js", "random_0", "cue_nll"], 5, seed=0)
    # 층·방법마다 정확히 k 개, 검토는 클립당 한 번
    assert (key.groupby(["stratum", "method"]).size() == 5).all()
    assert len(review) == key["clip_token"].nunique()
    assert (key.groupby("clip_token")["review_id"].nunique() == 1).all()


def test_interim_partial_and_lock(tmp_path):
    import pandas as pd
    from nursurp.eval.interim import SNAP_NAME, check_locked, interim_table, locked_rows, unblind_partial
    clips = pd.DataFrame({"clip_token": [f"c{i}" for i in range(6)],
                          "rank_js": range(6), "rank_random_0": range(5, -1, -1), "rank_cue_nll": [0, 2, 4, 1, 3, 5]})
    key = pd.DataFrame({"clip_token": [f"c{i}" for i in range(6)], "review_id": range(1, 7)})
    review = pd.DataFrame({"review_id": range(1, 7), "verdict": [2, 2, None, 0, None, 0],
                           "category": ["맥락 위반", "희귀 행동", "", "", "", "주석·추적 오류"],
                           "key_agent": "", "ego_relevant": "", "note": ""})
    rv = unblind_partial(review, key)
    assert len(rv) == 4
    t = interim_table(clips, rv, ["js", "random_0", "cue_nll"], 3, n_boot=200).set_index("method")
    assert t.loc["js", "n_reviewed"] == 2 and t.loc["js", "p_strict"] == 1.0      # c0,c1 판정, c2 미판정
    assert t.loc["random_0", "n_reviewed"] == 2 and t.loc["random_0", "p_strict"] == 0.0  # c5,c3
    assert t.loc["random_0", "annot_error_rate"] == 0.5
    # 잠금
    snap = tmp_path / "interim" / "t1"; snap.mkdir(parents=True)
    review.to_csv(snap / SNAP_NAME, index=False)
    assert set(locked_rows(tmp_path)["review_id"].astype(str)) == {"1", "2", "4", "6"}
    later = review.copy(); later.loc[2, "verdict"] = 1           # 미판정이던 3번 채움 → 허용
    assert check_locked(later, tmp_path) == []
    later.loc[0, "verdict"] = 1                                   # 잠긴 1번 수정 → 걸림
    assert check_locked(later, tmp_path) == ["1"]
