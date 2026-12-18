import numpy as np

from nursurp.v2 import queries as Q


def _line(n, v, yaw=0.0):
    f = np.arange(n); t = f / 10
    x, y = v * t * np.cos(yaw), v * t * np.sin(yaw)
    return f, x, y, np.full(n, yaw), np.full(n, v * np.cos(yaw)), np.full(n, v * np.sin(yaw))


def test_sudden_stop_and_none_for_constant():
    n = 80
    v = np.r_[np.full(30, 10.0), np.maximum(10 - 5.0 * np.arange(1, 51) / 10, 0)]
    x = np.cumsum(v) / 10; f = np.arange(n)
    o = Q.vehicle_onsets(f, x, np.zeros(n), np.zeros(n), v, np.zeros(n))
    assert o["sudden_stop"] and 25 <= o["sudden_stop"][0] <= 40
    o2 = Q.vehicle_onsets(*_line(80, 10.0))
    assert all(len(v) == 0 for k, v in o2.items() if k != "cut_in")


def test_reverse_and_ped_run():
    f, x, y, yaw, vx, vy = _line(40, -2.0)          # 진행 방향 yaw=0 인데 −x 로 이동 = 후진
    assert Q.vehicle_onsets(f, x, y, yaw, vx, vy)["reverse"] == [0]
    f, x, y, yaw, vx, vy = _line(40, 3.5)
    assert Q.pedestrian_onsets(f, x, y, yaw, vx, vy)["run"] == [0]


def test_ped_sudden_start_and_window():
    n = 60
    v = np.r_[np.zeros(30), np.full(30, 2.0)]
    x = np.cumsum(v) / 10; f = np.arange(n)
    o = Q.pedestrian_onsets(f, x, np.zeros(n), np.zeros(n), v, np.zeros(n))
    assert o["sudden_start"]
    s = o["sudden_start"][0]
    h = Q.window_hits(o, np.array([s - 10, s, s - 40]))
    assert h["sudden_start"].tolist() == [1, 0, 0]


def test_jitter_is_not_u_turn():
    rng = np.random.default_rng(0)
    n = 100; f = np.arange(n)
    x, y = rng.normal(0, 0.05, n), rng.normal(0, 0.05, n)       # 정지 지터
    vx, vy = np.gradient(x) * 10, np.gradient(y) * 10
    assert Q.vehicle_onsets(f, x, y, np.zeros(n), vx, vy)["u_turn"] == []
    assert Q.pedestrian_onsets(f, x, y, np.zeros(n), vx, vy)["reversal"] == []
