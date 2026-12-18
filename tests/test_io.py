"""Day 0–1: 다운로드 필터, 저장소 판별, 스키마, 로더, 트랙."""
import io
import tarfile
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from nursurp.io.fetch import clip_stem, extract_selected, extract_tail, keep_member
from nursurp.io.fields import as_xy, get_field
from nursurp.io.loader import _ego_to_global, track_continuity
from nursurp.io.probe import classify_entries
from nursurp.io.tracking import link_tracks
from nursurp.utils.cfg import ROOT, load_yaml


# ── Day 0 ──
@pytest.mark.parametrize("name, keep", [
    ("clip_x/metadata.json", True), ("metadata.json", True), ("clip_x/map.pkl", True),
    ("clip_x/ego_state/123.pkl", True), ("./clip_x/annotations/1.pkl", True), ("clip_x/reasoning/1.json", True),
    ("clip_x/cameras/CAM_M_FRONT/1.jpg", False), ("clip_x/lidar/1.bin", False), ("clip_x/other.txt", False),
])
def test_keep_member_filters_sensors(name, keep):
    assert keep_member(name) is keep


@pytest.mark.parametrize("stream", [False, True])
def test_extract_selected_from_local_tar(tmp_path, stream):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for n, size in [("c/metadata.json", 10), ("c/cameras/CAM_M_FRONT/1.jpg", 5000),
                        ("c/annotations/1.pkl", 20), ("c/lidar/1.bin", 8000)]:
            ti = tarfile.TarInfo(n)
            ti.size = size
            tf.addfile(ti, io.BytesIO(b"x" * size))
    buf.seek(0)
    r = extract_selected(buf, tmp_path, stream=stream)
    assert r["n_keep"] == 2 and r["n_skip"] == 2
    assert (tmp_path / "c/metadata.json").exists() and not (tmp_path / "c/cameras").exists()


def _tail_tar(clip="c" * 120, sensor_kb=64, n_sensor=40, keep_after=True):
    """실제 저장소 배치를 흉내: 센서 먼저, 비센서는 끝. 긴 클립 이름(>100자)으로 GNU longname 사용."""
    rng = np.random.default_rng(0)
    sensors = [(f"{clip}/cameras/CAM_M_FRONT/{i}.jpg", rng.bytes(sensor_kb * 1024)) for i in range(n_sensor)]
    keeps = [(f"{clip}/reasoning/1.json", b"{}" * 300), (f"{clip}/annotations/1.pkl", b"a" * 3000),
             (f"{clip}/metadata.json", b"{}"), (f"{clip}/map.pkl", b"m" * 2000),
             (f"{clip}/ego_state/1.pkl", b"e" * 700)]
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.GNU_FORMAT) as tf:
        for n, data in [*sensors, *keeps] if keep_after else [*keeps, *sensors]:
            ti = tarfile.TarInfo(n)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
    return buf.getvalue(), clip


@pytest.mark.parametrize("init", [512, 4096, 1 << 20])
def test_extract_tail_reads_only_end(tmp_path, init):
    data, clip = _tail_tar()
    calls = []
    r = extract_tail(lambda s, e: calls.append((s, e)) or data[s:e], len(data), tmp_path, init_bytes=init)
    assert r["n_keep"] == 5 and r["rx_bytes"] == sum(e - s for s, e in calls)
    assert (tmp_path / clip / "metadata.json").read_bytes() == b"{}"
    assert (tmp_path / clip / "ego_state/1.pkl").stat().st_size == 700
    assert not (tmp_path / clip / "cameras").exists()
    assert calls[-1][0] > 0 and r["rx_bytes"] < len(data) / 2   # tar 전체가 아니라 끝부분만 받음
    assert len(calls) == 1 or calls[-1][1] - calls[-1][0] > calls[0][1] - calls[0][0]   # 부족하면 범위 확장


def test_extract_tail_raises_when_keep_not_at_end(tmp_path):
    data, _ = _tail_tar(keep_after=False)
    with pytest.raises(ValueError, match="B2"):
        extract_tail(lambda s, e: data[s:e], len(data), tmp_path, init_bytes=4096, max_bytes=64 * 1024)


@pytest.mark.parametrize("path, stem", [
    ("data/validation/part_1/2026.02.11.18.00.55_PFD_0cd7.tar", "2026.02.11.18.00.55_PFD_0cd7"),
    ("a/clip.tar.gz", "clip"), ("a/clip.tar.zst", "clip"), ("a/clip.tgz", "clip"), ("a/clip", "clip"),
])
def test_clip_stem_keeps_dots_in_name(path, stem):
    assert clip_stem(path) == stem


def test_probe_classifies_dir_vs_tar():
    F = lambda p, s: SimpleNamespace(path=p, size=s, is_dir=False)  # noqa: E731
    D = lambda p: SimpleNamespace(path=p, size=None, is_dir=True)  # noqa: E731
    assert classify_entries([D("a/clip1"), D("a/clip2")])["case"] == "A"
    assert classify_entries([F("a/c1.tar", 10), F("a/c2.tar", 12)])["case"] == "B1_or_B2"
    assert classify_entries([F("a/c1.tar.gz", 10)])["case"] == "B2"
    # 파일명에 날짜 점이 있어도 확장자는 tar (실제 저장소 파일명 형식)
    r = classify_entries([F("a/2026.02.11.18.00.55_PFD_0cd7.tar", 10), F("a/2026.02.11.18.00.55_PFD_4e24.tar", 12)])
    assert r["case"] == "B1_or_B2" and r["ext"] == {"tar": 2}
    assert classify_entries([F("a/2026.02.11_x.tar.zst", 10)])["case"] == "B2"


@pytest.mark.parametrize("name", ["schema.yaml", "schema_synth.yaml"])
def test_schema_yaml_has_required_keys(name):
    s = load_yaml(ROOT / "configs" / name)
    for sec, keys in {"layout": ["metadata", "map", "ego_dir", "ann_dir", "reasoning_dir"],
                      "metadata": ["token", "location", "log_name"],
                      "annotations": ["objects", "category", "x", "y", "coords"],
                      "ego": ["x", "y", "yaw"], "map": ["lanes", "lane_connectors", "crosswalks"]}.items():
        for k in keys:
            assert k in s[sec], f"{sec}.{k}"
    assert all(isinstance(v, str) for v in s["annotations"]["blinker_values"].values()), "YAML off/on 따옴표 확인"


def test_get_field_and_as_xy():
    o = {"a": [{"b": SimpleNamespace(c=3)}]}
    assert get_field(o, "a.0.b.c") == 3 and get_field(o, "a.5.b") is None and get_field(o, None) is None
    assert as_xy({"x": [0, 1], "y": [2, 3]}).shape == (2, 2)
    assert as_xy([SimpleNamespace(x=0, y=1), SimpleNamespace(x=2, y=3)]).tolist() == [[0, 1], [2, 3]]
    assert as_xy(np.zeros((4, 3))).shape == (4, 2)


# ── Day 1 ──
def test_load_clip_fixture(clip):
    assert clip.n_frames == 200 and abs(clip.hz - 10) < 1e-6
    assert set(clip.agents["agent_type"]) == {"vehicle", "pedestrian"}   # bicycle 제외
    assert clip.location.startswith("synth_city") and len(clip.reasoning) == 200
    assert len(clip.map.lanes) == 10 and len(clip.map.crosswalks) == 1
    assert set(clip.tl["status"]) <= {"green", "yellow", "red", "none"}


def test_track_continuity_ratio(clip):
    assert track_continuity(clip.agents) > 0.95   # drop 1% 합성


def test_global_frame_static_object():
    """ego 기준 좌표를 전역으로 바꾸면 정지 객체 위치가 프레임 간 일정해야 한다."""
    F = 10
    ego = pd.DataFrame({"frame": range(F), "x": np.arange(F) * 1.0, "y": np.arange(F) * 0.5,
                        "yaw": np.linspace(0, 0.5, F), "vx": 0.0, "vy": 0.0}).set_index("frame")
    gx, gy = 20.0, 5.0
    rows = []
    for f in range(F):
        c, s = np.cos(ego.loc[f, "yaw"]), np.sin(ego.loc[f, "yaw"])
        dx, dy = gx - ego.loc[f, "x"], gy - ego.loc[f, "y"]
        rows.append({"frame": f, "track_id": "a", "agent_type": "vehicle", "x": c * dx + s * dy,
                     "y": -s * dx + c * dy, "yaw": 0.0, "vx": 0.0, "vy": 0.0, "length": 4, "width": 2,
                     "blinker": "unknown"})
    g = _ego_to_global(pd.DataFrame(rows), ego)
    assert np.allclose(g["x"], gx) and np.allclose(g["y"], gy)


def test_link_tracks_recovers_ids():
    """ID 없는 주석: 4m 간격 평행 주행 차량 5대 + 보행자 3명, 프레임 일부 결측 → 순도 100%."""
    rng = np.random.default_rng(0)
    rows = []
    for f in range(60):
        for k in range(5):
            if rng.random() < 0.05:
                continue
            rows.append({"frame": f, "track_id": f"v{k}", "agent_type": "vehicle", "x": 10.0 * f / 10 + k * 3,
                         "y": 4.0 * k + rng.normal(0, 0.05)})
        for k in range(3):
            rows.append({"frame": f, "track_id": f"p{k}", "agent_type": "pedestrian", "x": -20 + 0.14 * f,
                         "y": 2.0 * k})
    a = pd.DataFrame(rows)
    linked = link_tracks(a.assign(track_id=None))
    purity = linked.assign(truth=a["track_id"].values).groupby("truth")["track_id"].nunique()
    assert (purity == 1).all()
    assert linked["track_id"].nunique() == 8


def test_vehicle_id_and_city_map(tmp_path):
    import json
    from nursurp.io.fetch import vehicle_city_map, vehicle_id
    assert vehicle_id("data/train/part_4/2026.02.11.18.00.55_PFDKB4AE6RF000069_0cd7.tar") == "PFDKB4AE6RF000069"
    assert vehicle_id("clip_000") == ""
    for name, loc in [("2026.01.01.00.00.00_VA_aa", "las vegas"), ("2026.01.02.00.00.00_VA_bb", "las vegas"),
                      ("2026.01.03.00.00.00_VB_cc", "us pa pittsburgh hazelwood"),
                      ("2026.01.04.00.00.00_VX_dd", "las vegas"), ("2026.01.05.00.00.00_VX_ee", "boston")]:
        d = tmp_path / "data" / "train" / "part_1" / name / name
        d.mkdir(parents=True)
        (d / "metadata.json").write_text(json.dumps({"clip_location": loc}))
    m = vehicle_city_map(tmp_path)
    assert m == {"VA": "las vegas", "VB": "us pa pittsburgh hazelwood"}   # 두 도시에 걸친 VX 는 제외


def test_canonical_location_aliases():
    import yaml
    from nursurp.io.loader import canonical_location
    sch = yaml.safe_load(open("configs/schema.yaml", encoding="utf-8"))
    assert canonical_location("us pa pittsburgh demo", sch) == "us pa pittsburgh hazelwood"
    assert canonical_location("las vegas", sch) == "las vegas"
    assert canonical_location("boston", {}) == "boston"
    # 별칭을 적용한 도시 이름은 모두 타임존 표에 있어야 한다
    canon = {canonical_location(k, sch) for k in sch["location_aliases"]} | (set(sch["timezones"]) - {"default"})
    assert canon <= set(sch["timezones"])
