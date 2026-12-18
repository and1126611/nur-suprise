"""Day 3: 단서 특징·물리 외삽·보정."""
import numpy as np
import pytest
from scipy.special import softmax

from nursurp.crossfit import crossfit
from nursurp.cue.calibrate import ece, fit_temperature, nll, softmax_T
from nursurp.cue.features import cue_features
from nursurp.cue.physics import ctra_rollout
from nursurp.labels.classes import N_CLASSES
from tests.fixtures.synth import TH


def _hist(speed=8.0, yaw_rate=0.0, n=21, hz=10):
    xy, sp, yw = ctra_rollout(speed, 0.0, yaw_rate, horizon_s=(n - 1) / hz, dt=1 / hz)
    xy = np.vstack([[0, 0], xy])
    yw = np.concatenate([[0], yw])
    return xy, np.full(n, speed), yw


def test_cue_features_ignore_future():
    """특징 함수는 과거 배열만 받는다(미래 인자 없음). 과거를 바꾸면 결과가 바뀌고, 같은 과거면 같다."""
    import inspect
    assert not any("fut" in p for p in inspect.signature(cue_features).parameters)
    xy, v, yw = _hist(8.0, 0.1)
    f1 = cue_features("vehicle", xy, v, yw, label_th=TH)
    assert f1 == cue_features("vehicle", xy.copy(), v.copy(), yw.copy(), label_th=TH)
    xy2 = xy.copy()
    xy2[:12, 1] += 2.0
    assert cue_features("vehicle", xy2, v, yw, label_th=TH)["lat_drift_1s"] != f1["lat_drift_1s"]


def test_cue_features_values():
    xy, v, yw = _hist(8.0, 0.2)
    f = cue_features("vehicle", xy, v, yw, label_th=TH)
    assert f["v0"] == pytest.approx(8.0)
    assert f["yaw_rate_05"] == pytest.approx(0.2, abs=1e-3)
    assert f["dpsi_2s"] == pytest.approx(0.4, abs=1e-3)
    assert f["lat_drift_1s"] < 0      # 좌회전 중: 1초 전 위치가 현재 프레임 +y 쪽 → lat_drift(= -y) < 0
    assert sum(f[f"phys_label_{c}"] for c in range(N_CLASSES["vehicle"])) == 1.0
    assert f["blinker_unknown"] == 1.0


def test_ctra_constant_velocity_straight():
    xy, sp, yw = ctra_rollout(10.0, 0.0, 0.0, 3.0, 0.1)
    assert xy[-1, 0] == pytest.approx(30.0, rel=1e-6) and abs(xy[-1, 1]) < 1e-9 and np.allclose(sp, 10)


def test_ctra_constant_yaw_rate_arc():
    w = np.pi / 2 / 3.0
    xy, sp, yw = ctra_rollout(5.0, 0.0, w, 3.0, 0.1)
    R = 5.0 / w
    assert yw[-1] == pytest.approx(np.pi / 2, abs=1e-6)
    assert xy[-1, 0] == pytest.approx(R, rel=0.01) and xy[-1, 1] == pytest.approx(R, rel=0.01)


def test_ctra_braking_stops():
    xy, sp, _ = ctra_rollout(6.0, -4.0, 0.0, 3.0, 0.1)
    assert sp[-1] == 0.0 and xy[-1, 0] == pytest.approx(36 / 8, rel=0.05)


def test_temperature_lowers_calib_nll(rng):
    n, K = 5000, 4
    true_logits = rng.normal(size=(n, K))
    y = np.array([rng.choice(K, p=p) for p in softmax(true_logits, 1)])
    over = true_logits * 3.0                       # 과신 모델
    T = fit_temperature(over, y)
    assert 2.0 < T < 4.0
    assert nll(softmax_T(over, T), y) < nll(softmax_T(over, 1.0), y)


def test_ece_perfect_calibration_zero(rng):
    n = 20000
    p1 = rng.uniform(0.5, 1.0, n)
    y = (rng.random(n) > p1).astype(int)           # 클래스 0 확률 = p1
    P = np.stack([p1, 1 - p1], 1)
    assert ece(P, y) < 0.02
    assert ece(np.stack([np.ones(n) * 0.99, np.ones(n) * 0.01], 1), y) > 0.1


def test_cue_nll_below_marginal(samples_df, cfg):
    _, _, rep = crossfit(samples_df, {**cfg, "cv": {**cfg["cv"], "n_folds": 3}, "cue": {**cfg["cue"], "C_grid": [1.0]}},
                         models=("cue",), verbose=False)
    for at, info in rep.items():
        assert info["nll_cue"] < info["nll_marginal"], at
        assert info["ece_cue"] < 0.08, at
