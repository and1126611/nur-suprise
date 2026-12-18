"""Day 4: JS, 사분면, 클립 집계, 베이스라인."""
import numpy as np
import pandas as pd
import pytest

from nursurp.score.aggregate import clip_scores
from nursurp.score.compute import compute_scores
from nursurp.score.divergence import js_divergence
from nursurp.score.quadrant import assign_quadrant


def test_js_zero_for_identical(rng):
    p = rng.dirichlet(np.ones(5), 100)
    assert np.allclose(js_divergence(p, p), 0, atol=1e-9)


def test_js_symmetric(rng):
    p, q = rng.dirichlet(np.ones(4), 50), rng.dirichlet(np.ones(4), 50)
    assert np.allclose(js_divergence(p, q), js_divergence(q, p))


def test_js_upper_bound_ln2():
    p = np.array([[1.0, 0, 0, 0]])
    q = np.array([[0, 1.0, 0, 0]])
    assert js_divergence(p, q)[0] == pytest.approx(np.log(2), abs=1e-4)
    assert (js_divergence(np.random.default_rng(1).dirichlet(np.ones(5), 200),
                          np.random.default_rng(2).dirichlet(np.ones(5), 200)) <= np.log(2) + 1e-12).all()


def test_quadrant_assignment_table():
    pp = np.array([[0.9, 0.1], [0.1, 0.9], [0.9, 0.1], [0.1, 0.9]])
    pc = np.array([[0.9, 0.1], [0.9, 0.1], [0.1, 0.9], [0.1, 0.9]])
    y = np.array([0, 0, 0, 0])
    assert assign_quadrant(pp, pc, y).tolist() == ["agree", "context_violation", "deceptive_cue", "longtail"]


def _scores():
    return pd.DataFrame({
        "sample_id": [f"s{i}" for i in range(9)],
        "clip_token": ["A"] * 6 + ["B"] * 3,
        "agent_type": "vehicle", "quadrant": "agree", "location": "x", "scenario_type": "t", "log_name": "l",
        "js": [0.1, 0.5, 0.3, 0.5, 0.0, 0.2, 0.6, 0.05, 0.05],
        "nll_prior": [0, 1, 0, 3, 0, 0, 0, 0, 0], "nll_cue": [0, 1, 0, 0, 3, 0, 0.1, 0, 0],
        "speed_var": [1, 2, 3, 4, 5, 6, 0.1, 0.1, 0.1],
    })


def test_clip_score_is_max():
    c = clip_scores(_scores(), min_samples=1).set_index("clip_token")
    assert c.loc["A", "s_js"] == 0.5 and c.loc["B", "s_js"] == 0.6
    assert c.loc["A", "s_js_top3"] == pytest.approx((0.5 + 0.5 + 0.3) / 3)
    assert c.loc["A", "s_cue_nll"] == 3 and c.loc["A", "s_speed_var"] == 6


def test_ranking_deterministic_ties():
    c = clip_scores(_scores(), min_samples=1).set_index("clip_token")
    assert c.loc["A", "arg_sample_id"] == "s3"      # js 동점(0.5) → nll 합이 큰 s3
    c2 = clip_scores(_scores().sample(frac=1, random_state=3), min_samples=1).set_index("clip_token")
    assert c2.loc["A", "arg_sample_id"] == "s3" and (c2["rank_js"] == c["rank_js"]).all()


def test_min_samples_filter():
    c = clip_scores(_scores(), min_samples=5)
    assert c["clip_token"].tolist() == ["A"]


def test_baseline_cue_nll_uses_true_label():
    s = pd.DataFrame({"sample_id": ["a", "b"], "clip_token": "c", "log_name": "l", "location": "x",
                      "scenario_type": "t", "agent_type": "pedestrian", "track_id": "t", "t0_us": 0,
                      "frame_idx": 20, "label": [0, 3], "speed_var": 0.0})
    P = pd.DataFrame({"sample_id": ["a", "b"], "agent_type": "pedestrian",
                      "p_0": [0.7, 0.7], "p_1": [0.1, 0.1], "p_2": [0.1, 0.1], "p_3": [0.1, 0.1]})
    sc = compute_scores(s, P, P).set_index("sample_id")
    assert sc.loc["a", "nll_cue"] == pytest.approx(-np.log(0.7))
    assert sc.loc["b", "nll_cue"] == pytest.approx(-np.log(0.1))
    assert sc.loc["a", "js"] == pytest.approx(0.0, abs=1e-9)


def test_clip_scores_rank_by_within_type_percentile():
    import pandas as pd
    from nursurp.score.aggregate import clip_scores
    rows = []
    # 차량 JS 는 꼬리가 길고(0.6) 보행자는 짧지만(0.4), 각자 유형 안에서는 1등
    for clip, at, js, pct in [("V", "vehicle", 0.6, 1.0), ("V", "vehicle", 0.1, 0.5),
                              ("P", "pedestrian", 0.4, 1.0), ("P", "pedestrian", 0.1, 0.5),
                              ("W", "vehicle", 0.5, 0.9), ("W", "vehicle", 0.1, 0.5)]:
        rows.append({"sample_id": f"{clip}{len(rows)}", "clip_token": clip, "agent_type": at, "js": js, "js_pct": pct,
                     "nll_prior": 1.0, "nll_cue": 1.0, "speed_var": 0.0, "quadrant": "agree"})
    s = pd.DataFrame(rows)
    raw = clip_scores(s, min_samples=1).set_index("clip_token")
    pct = clip_scores(s, min_samples=1, rank_by="js_pct").set_index("clip_token")
    assert raw.loc["P", "rank_js"] == 3                     # 원값: 보행자 클립이 꼴찌
    assert pct.loc["P", "rank_js"] <= 2                     # 백분위: 보행자도 1등과 동률권
    assert pct.loc["P", "js_raw_max"] == 0.4 and pct.loc["P", "arg_agent_type"] == "pedestrian"
