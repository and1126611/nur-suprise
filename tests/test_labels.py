"""Day 1: 행동 라벨러 (설계서 5장) + 샘플 창·기하."""
import numpy as np
import pytest

from nursurp.labels.classes import PED, VEH
from nursurp.labels.labeler import label_pedestrian, label_vehicle
from nursurp.samples import _interp_gaps, build_clip_samples
from nursurp.utils.geometry import AreaRaster, Polygon, wrap
from tests.fixtures.synth import TH, arc, lane_change, line, ped_cross, stop

V = TH["vehicle"]
P = TH["pedestrian"]


def test_heading_wrap_at_pi():
    assert wrap(np.pi) == pytest.approx(np.pi)
    assert wrap(-np.pi) == pytest.approx(np.pi)
    assert wrap(3 * np.pi / 2) == pytest.approx(-np.pi / 2)
    assert wrap(np.radians(179) - np.radians(-179)) == pytest.approx(np.radians(-2))


def test_label_straight_is_keep():
    xy, v = line(8.0)
    r = label_vehicle(xy, v, (0, 0, 0), None, V)
    assert r.label == VEH.KEEP and not r.ambiguous


@pytest.mark.parametrize("dpsi, expected", [(90, VEH.TURN_L), (-90, VEH.TURN_R), (0, VEH.KEEP), (45, VEH.TURN_L)])
def test_vehicle_turns(dpsi, expected):
    xy, v = arc(8.0, dpsi)
    assert label_vehicle(xy, v, (0, 0, 0), None, V).label == expected


def test_label_left_turn():
    xy, v = arc(6.0, 85)
    assert label_vehicle(xy, v, (0, 0, 0), None, V).label == VEH.TURN_L


def test_label_right_turn():
    xy, v = arc(6.0, -85)
    assert label_vehicle(xy, v, (0, 0, 0), None, V).label == VEH.TURN_R


def test_label_stop():
    xy, v = stop(8.0, 2.0)
    assert label_vehicle(xy, v, (0, 0, 0), None, V).label == VEH.STOP


def test_label_lane_change_geom():
    xy, v = lane_change(10.0, 3.5)
    r = label_vehicle(xy, v, (0, 0, 0), None, {**V, "lc_geom_fallback": True})
    assert r.label == VEH.KEEP and {"geom_lc", "lane_change"} <= r.flags
    r = label_vehicle(xy, v, (0, 0, 0), None, {**V, "lc_geom_fallback": False})   # 기본값: 지도 없으면 KEEP
    assert r.label == VEH.KEEP and "geom_lc" in r.flags and "lane_change" not in r.flags


def test_label_lane_change_map(map_fixture):
    xy, v = lane_change(10.0, 3.5)            # synth 지도 L0 → L1 (인접)
    xy[:, 0] -= 60
    r = label_vehicle(xy, v, (-60, 0, 0), map_fixture, V)
    assert r.label == VEH.KEEP and "lane_change" in r.flags and "geom_lc" not in r.flags


def test_label_partial_drift_not_lane_change(map_fixture):
    xy, v = lane_change(10.0, 0.6)
    xy[:, 0] -= 60
    assert label_vehicle(xy, v, (-60, 0, 0), map_fixture, V).label == VEH.KEEP


def test_label_rotation_invariant():
    xy, v = arc(8.0, 90)
    yaw = np.deg2rad(137)
    R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    a = label_vehicle(xy, v, (0, 0, 0), None, V)
    b = label_vehicle(xy @ R.T + [50, -20], v, (50, -20, yaw), None, V)
    assert a.label == b.label == VEH.TURN_L


def test_label_ambiguous_band():
    xy, v = arc(8.0, 25)
    r = label_vehicle(xy, v, (0, 0, 0), None, V)
    assert r.label == VEH.KEEP and r.ambiguous


def test_label_ped_cross_start(map_fixture):
    xy, v, pose = ped_cross(start_offroad_m=1.0, penetrate_m=2.0)
    assert label_pedestrian(xy, v, pose, map_fixture, P).label == PED.CROSS_START


def test_label_ped_curb_stop_is_not_cross(map_fixture):
    xy, v, pose = ped_cross(start_offroad_m=2.0, penetrate_m=-0.8)   # 연석 앞에서 멈춤
    assert label_pedestrian(xy, v, pose, map_fixture, P).label != PED.CROSS_START


def test_label_ped_stop_and_keep():
    xy, v = line(0.1)
    assert label_pedestrian(xy, v, (0, 0, 0), None, P).label == PED.STOP
    xy, v = line(1.4)
    assert label_pedestrian(xy, v, (0, 0, 0), None, P).label == PED.KEEP


def test_area_raster_union_depth():
    a = Polygon(np.array([[0, 0], [10, 0], [10, 3.5], [0, 3.5]]))
    b = Polygon(np.array([[0, 3.5], [10, 3.5], [10, 7], [0, 7]]))
    r = AreaRaster([a, b], res=0.1)
    # 공유 변 근처도 합집합 내부 깊이가 커야 한다
    assert r.depth([[5, 3.5]])[0] > 3.0
    assert r.outside_distance([[5, -2]])[0] == pytest.approx(2.0, abs=0.15)


def test_interp_gaps():
    a = np.array([0, np.nan, np.nan, 3, np.nan, np.nan, np.nan, np.nan, np.nan, 9.0])
    out = _interp_gaps(a, max_gap=3)
    assert np.allclose(out[:4], [0, 1, 2, 3]) and np.isnan(out[5])


def test_sample_window_bounds(clip, cfg):
    df, st = build_clip_samples(clip, cfg)
    H = int(cfg["sampling"]["hist_s"] * clip.hz)
    Fu = int(cfg["sampling"]["fut_s"] * clip.hz)
    assert df["frame_idx"].min() >= H and df["frame_idx"].max() <= clip.n_frames - 1 - Fu
    assert df["sample_id"].is_unique and st["rows"] == len(df)
    assert set(df["agent_type"]) == {"vehicle", "pedestrian"}


def test_velocity_from_positions_when_missing(clip, cfg):
    """vx/vy 없으면 위치 차분으로 속력을 만든다 — 제공된 속력과 비슷해야 한다."""
    from nursurp.samples import prepare_tracks
    a = prepare_tracks(clip, cfg["sampling"])
    c2 = clip.__class__(**{**clip.__dict__, "agents": clip.agents.assign(vx=np.nan, vy=np.nan, yaw=np.nan)})
    b = prepare_tracks(c2, cfg["sampling"])
    tid = next(t for t, tr in a.items() if tr["type"] == "vehicle" and np.nanmean(tr["speed"]) > 5)
    sl = slice(20, 180)
    assert np.nanmedian(np.abs(a[tid]["speed"][sl] - b[tid]["speed"][sl])) < 0.5


@pytest.mark.parametrize("drop", [False, True])
def test_drop_static_vehicles(synth_clips, cfg, drop):
    """hist+fut 내내 정지한 차량은 옵션이 켜지면 제외되고 skip_static 으로 집계된다."""
    import copy
    from nursurp.io.loader import load_clip
    c = copy.deepcopy(cfg)
    c["sampling"]["drop_static_vehicles"] = drop
    n_static = n_skip = 0
    for p in synth_clips:
        df, st = build_clip_samples(load_clip(p, c["schema"], with_reasoning=False), c)
        n_static += int(((df["agent_type"] == "vehicle") & df["static_all"]).sum())
        n_skip += st["skip_static"]
    assert (n_static == 0 and n_skip > 0) if drop else (n_static > 0 and n_skip == 0)


def test_vehicle_jitter_is_not_turn():
    """정지 차량의 위치 떨림(±0.5 m)은 경로 길이를 키워도 회전이 아니다 (Day 1 스팟 체크)."""
    rng = np.random.default_rng(0)
    xy = rng.normal(0, 0.5, (30, 2))
    v = np.full(30, 0.2)
    assert label_vehicle(xy, v, (0, 0, 0), None, TH["vehicle"], v0=0.1).label == VEH.STOP


def test_vehicle_heading_uses_motion_not_yaw():
    """박스 yaw 가 10° 틀어져도 실제로 직진하면 KEEP (과거 궤적 이동 방향 기준)."""
    hist = np.stack([np.linspace(-20, 0, 21), np.zeros(21)], 1)
    xy = np.stack([np.arange(1, 31) * 1.0, np.zeros(30)], 1)
    v = np.full(30, 10.0)
    yaw = np.radians(10)
    assert label_vehicle(xy, v, (0, 0, yaw), None, TH["vehicle"], v0=10, hist_xy=hist).label == VEH.KEEP


def test_ped_started_from_rest_sideways_is_not_turn():
    """서 있던 보행자가 몸 방향(yaw)과 90° 다른 쪽으로 걷기 시작하면 회전이 아니라 KEEP."""
    hist = np.zeros((21, 2))
    xy = np.stack([np.zeros(30), np.arange(1, 31) * 0.1], 1)
    v = np.full(30, 1.0)
    P = TH["pedestrian"]
    assert label_pedestrian(xy, v, (0, 0, 0), None, P, v0=0.0).label == PED.TURN          # yaw 기준 (예전)
    assert label_pedestrian(xy, v, (0, 0, 0), None, P, v0=0.0, hist_xy=hist).label == PED.KEEP


def test_ped_turn_relative_to_walking_direction():
    """걷던 방향(과거 궤적) 기준으로 90° 꺾으면 TURN. 박스 yaw 가 뒤집혀 있어도 같다."""
    hist = np.stack([np.linspace(-2, 0, 21), np.zeros(21)], 1)
    xy = np.stack([np.r_[np.arange(1, 6) * 0.1, np.full(25, 0.5)], np.r_[np.zeros(5), np.arange(1, 26) * 0.1]], 1)
    v = np.full(30, 1.0)
    P = TH["pedestrian"]
    assert label_pedestrian(xy, v, (0, 0, np.pi), None, P, v0=1.0, hist_xy=hist).label == PED.TURN
