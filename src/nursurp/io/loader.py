"""nuReasoning 클립 폴더 → 내부 표준 형식(Clip).

표준 형식
- agents: DataFrame[frame, track_id, agent_type, x, y, yaw, vx, vy, length, width, blinker]
          전역 좌표. yaw/vx/vy 미제공이면 NaN (samples.py가 차분으로 채움)
- ego:    DataFrame[frame, x, y, yaw, vx, vy]
- tl:     DataFrame[frame, lane_id, status]  status ∈ {green, yellow, red, none}
- map:    MapData (lanes + connectors, crosswalks, intersections, stop_polygons, road_blocks)
- reasoning: {frame: text}

필드명은 configs/schema.yaml 에서 온다 (합성 데이터는 configs/schema_synth.yaml).
annotation pkl 은 devkit 클래스(data_schema.*)를 참조한다. devkit(nureasoning)이 설치돼 있으면
install_schema_aliases() 로 data_schema → nureasoning.common.schema 를 연결해 읽는다.
"""
from __future__ import annotations

import json
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from nursurp.io.fields import as_float, as_list, as_xy, get_field
from nursurp.utils.geometry import Polygon, Polyline, wrap

AGENT_COLS = ["frame", "track_id", "agent_type", "x", "y", "yaw", "vx", "vy",
              "length", "width", "blinker"]


@dataclass
class Lane:
    id: str
    polygon: Polygon | None
    centerline: Polyline | None
    left: str | None = None
    right: str | None = None
    successors: tuple = ()
    is_connector: bool = False
    turn: str | None = None   # 'L' | 'R' | 'S' (connector만)


@dataclass
class MapData:
    lanes: list[Lane] = field(default_factory=list)
    crosswalks: list[Polygon] = field(default_factory=list)
    intersections: list[Polygon] = field(default_factory=list)
    stop_polygons: list[Polygon] = field(default_factory=list)
    road_blocks: list[Polygon] = field(default_factory=list)


@dataclass
class Clip:
    token: str
    path: str
    location: str
    log_name: str
    scenario_type: str
    hz: float
    timestamps_us: np.ndarray
    agents: pd.DataFrame
    ego: pd.DataFrame
    tl: pd.DataFrame
    map: MapData
    reasoning: dict[int, str]

    @property
    def n_frames(self) -> int:
        return len(self.timestamps_us)


# ───────────────────────── helpers ─────────────────────────

def _install_schema_aliases() -> None:
    """devkit 이 있으면 pkl 이 참조하는 data_schema 를 nureasoning.common.schema 로 연결. 없으면 무시."""
    try:
        from nureasoning.common.pickle_io import install_schema_aliases
    except ImportError:
        return
    install_schema_aliases()


def _load_pickle(p: Path) -> Any:
    _install_schema_aliases()
    with open(p, "rb") as f:
        try:
            return pickle.load(f)
        except ModuleNotFoundError as e:  # devkit 클래스 의존
            raise ModuleNotFoundError(
                f"{p} 를 읽으려면 devkit 이 필요합니다 (pip install -e ~/_dev/nureasoning-devkit --no-deps): {e}"
            ) from e


def canonical_location(raw: Any, sch: dict) -> str:
    """metadata 의 지명 → 분석용 도시 이름. schema.location_aliases 에 있으면 바꾸고, 없으면 그대로."""
    raw = str(raw)
    return str((sch.get("location_aliases") or {}).get(raw, raw))


def _agent_type(cat: Any, mapping: dict) -> str | None:
    if cat is None:
        return None
    c = str(getattr(cat, "name", cat)).lower()
    for t, keys in mapping.items():
        if any(k in c for k in keys):
            return t
    return None


def _norm_value(v: Any, mapping: dict | None, default: str) -> str:
    if v is None:
        return default
    s = str(getattr(v, "name", v))
    if mapping:
        for k, out in mapping.items():
            if s.upper() == str(k).upper() or s.upper().endswith("." + str(k).upper()):
                return out
    return s.lower()


def _poly(x: Any) -> Polygon | None:
    xy = as_xy(x)
    if xy is None or len(xy) < 3:
        return None
    try:
        return Polygon(xy)
    except ValueError:
        return None


def _line(x: Any) -> Polyline | None:
    xy = as_xy(x)
    if xy is None or len(xy) < 2:
        return None
    return Polyline(xy)


def _turn_from_line(line: Polyline | None) -> str | None:
    if line is None:
        return None
    d = np.degrees(line.heading_change)
    return "L" if d > 30 else ("R" if d < -30 else "S")


def _ids(v: Any) -> tuple:
    if v is None:
        return ()
    if isinstance(v, (list, tuple, set, np.ndarray)):
        return tuple(str(getattr(x, "id", x)) for x in v)
    return (str(v),)


def load_map(obj: Any, sch: dict) -> MapData:
    m = MapData()
    for layer, is_conn in (("lanes", False), ("lane_connectors", True)):
        ls = sch.get(layer) or {}
        if not ls.get("path"):
            continue
        for key, el in as_list(get_field(obj, ls["path"])):
            lid = get_field(el, ls.get("id"))
            lid = str(lid if lid is not None else key)
            cl = _line(get_field(el, ls.get("centerline")))
            turn = None
            if is_conn:
                raw = get_field(el, ls.get("turn_type"))
                turn = _norm_value(raw, ls.get("turn_values"), "") if raw is not None else None
                turn = turn.upper()[:1] if turn else _turn_from_line(cl)
            left = get_field(el, ls.get("left_neighbor"))
            right = get_field(el, ls.get("right_neighbor"))
            m.lanes.append(Lane(
                id=lid, polygon=_poly(get_field(el, ls.get("polygon"))), centerline=cl,
                left=None if left is None else str(getattr(left, "id", left)),
                right=None if right is None else str(getattr(right, "id", right)),
                successors=_ids(get_field(el, ls.get("successors"))),
                is_connector=is_conn, turn=turn))
    for layer in ("crosswalks", "intersections", "stop_polygons", "road_blocks"):
        ls = sch.get(layer) or {}
        if not ls.get("path"):
            continue
        polys = []
        for _, el in as_list(get_field(obj, ls["path"])):
            p = _poly(get_field(el, ls.get("polygon")) if ls.get("polygon") else el)
            if p is None:
                p = _poly(el)
            if p is not None:
                polys.append(p)
        setattr(m, layer, polys)
    return m


def _frame_timestamps(meta: dict, sch: dict, clip_dir: Path) -> np.ndarray:
    frames = get_field(meta, sch["metadata"].get("frames"))
    key = sch["metadata"].get("frame_timestamp")
    ts = []
    if frames:
        for fr in frames:
            v = get_field(fr, key) if (key and not np.isscalar(fr)) else fr
            try:
                ts.append(int(v))
            except (TypeError, ValueError):
                pass
    if not ts:  # 메타데이터에 없으면 annotation 파일명에서
        ann = clip_dir / sch["layout"]["ann_dir"]
        ts = sorted(int(p.stem) for p in ann.glob("*.pkl") if p.stem.isdigit())
    return np.array(sorted(ts), dtype=np.int64)


def _ego_rows(ego_dir: Path, ts: np.ndarray, sch: dict) -> pd.DataFrame:
    es = sch["ego"]
    rows = []
    for i, t in enumerate(ts):
        p = ego_dir / f"{t}.pkl"
        if not p.exists():
            continue
        e = _load_pickle(p)
        rows.append((i, as_float(get_field(e, es["x"])), as_float(get_field(e, es["y"])),
                     as_float(get_field(e, es["yaw"])), as_float(get_field(e, es.get("vx"))),
                     as_float(get_field(e, es.get("vy")))))
    return pd.DataFrame(rows, columns=["frame", "x", "y", "yaw", "vx", "vy"])


def _ann_rows(ann_dir: Path, ts: np.ndarray, sch: dict, ego: pd.DataFrame):
    a = sch["annotations"]
    cats = sch["categories"]
    agents, tls = [], []
    ego_idx = ego.set_index("frame") if len(ego) else None
    for i, t in enumerate(ts):
        p = ann_dir / f"{t}.pkl"
        if not p.exists():
            continue
        d = _load_pickle(p)
        for key, o in as_list(get_field(d, a["objects"])):
            at = _agent_type(get_field(o, a["category"]), cats)
            if at is None:
                continue
            tid = get_field(o, a.get("track_id"))
            if tid is None:
                tid = key
            bl = get_field(o, a.get("blinker")) if a.get("blinker") else None
            agents.append((i, None if tid is None else str(tid), at,
                           as_float(get_field(o, a["x"])), as_float(get_field(o, a["y"])),
                           as_float(get_field(o, a.get("yaw"))),
                           as_float(get_field(o, a.get("vx"))), as_float(get_field(o, a.get("vy"))),
                           as_float(get_field(o, a.get("length"))), as_float(get_field(o, a.get("width"))),
                           _norm_value(bl, a.get("blinker_values"), "unknown") if a.get("blinker") else "unknown"))
        for _, tl in as_list(get_field(d, a.get("traffic_lights"))):
            tls.append((i, str(get_field(tl, a["tl_lane_id"])),
                        _norm_value(get_field(tl, a["tl_status"]), a.get("tl_status_values"), "none")))
    ag = pd.DataFrame(agents, columns=AGENT_COLS)
    if a.get("coords", "global") == "ego" and ego_idx is not None and len(ag):
        ag = _ego_to_global(ag, ego_idx)
    return ag, pd.DataFrame(tls, columns=["frame", "lane_id", "status"])


def _ego_to_global(ag: pd.DataFrame, ego_idx: pd.DataFrame) -> pd.DataFrame:
    e = ego_idx.reindex(ag["frame"].values)
    c, s = np.cos(e["yaw"].values), np.sin(e["yaw"].values)
    x, y = ag["x"].values, ag["y"].values
    ag = ag.copy()
    ag["x"] = c * x - s * y + e["x"].values
    ag["y"] = s * x + c * y + e["y"].values
    ag["yaw"] = wrap(ag["yaw"].values + e["yaw"].values)
    vx, vy = ag["vx"].values, ag["vy"].values
    ag["vx"] = c * vx - s * vy
    ag["vy"] = s * vx + c * vy
    return ag


def _reasoning(r_dir: Path, ts: np.ndarray, sch: dict) -> dict[int, str]:
    out: dict[int, str] = {}
    paths = sch.get("reasoning", {}).get("text_paths", "*")
    if not r_dir.exists():
        return out
    for i, t in enumerate(ts):
        p = r_dir / f"{t}.json"
        if not p.exists():
            continue
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        if paths == "*":
            out[i] = " ".join(_all_strings(d))
        else:
            out[i] = " ".join(s for q in paths for s in _all_strings(get_field(d, q, "")) if s).strip()
    return out


def _all_strings(d: Any) -> list[str]:
    if isinstance(d, str):
        return [d]
    if isinstance(d, dict):
        return [s for v in d.values() for s in _all_strings(v)]
    if isinstance(d, list):
        return [s for v in d for s in _all_strings(v)]
    return []


# ───────────────────────── public ─────────────────────────

def load_metadata(clip_dir: str | Path, sch: dict) -> dict:
    clip_dir = Path(clip_dir)
    with open(clip_dir / sch["layout"]["metadata"], encoding="utf-8") as f:
        return json.load(f)


def load_clip(clip_dir: str | Path, sch: dict, with_reasoning: bool = True,
              link_tracks: bool | None = None, max_frame: int | None = None) -> Clip:
    """클립 폴더 하나를 읽어 Clip 으로 반환.

    max_frame: 이 프레임 번호(포함)까지만 읽는다 (플래닝 key frame 누설 가드). 그 뒤 프레임의 ego·annotations·
    reasoning 파일은 열지도 않는다. 트랙 연결(link_tracks)도 잘린 프레임만으로 한다.
    """
    clip_dir = Path(clip_dir)
    lay, ms = sch["layout"], sch["metadata"]
    meta = load_metadata(clip_dir, sch)
    ts = _frame_timestamps(meta, sch, clip_dir)
    if max_frame is not None:
        if max_frame < 0:
            raise ValueError(f"max_frame={max_frame} < 0")
        ts = ts[: int(max_frame) + 1]
    hz = as_float(get_field(meta, ms.get("frame_rate")))
    if not np.isfinite(hz) and len(ts) > 1:
        hz = 1e6 / float(np.median(np.diff(ts)))
    ego = _ego_rows(clip_dir / lay["ego_dir"], ts, sch)
    agents, tl = _ann_rows(clip_dir / lay["ann_dir"], ts, sch, ego)
    need_link = link_tracks if link_tracks is not None else sch["annotations"].get("track_id") is None
    if need_link and len(agents):
        from nursurp.io.tracking import link_tracks as _link
        agents = _link(agents)
    mp = clip_dir / lay["map"]
    mapdata = load_map(_load_pickle(mp), sch["map"]) if mp.exists() else MapData()
    token = get_field(meta, ms.get("token")) or clip_dir.name
    return Clip(
        token=str(token), path=str(clip_dir),
        location=canonical_location(get_field(meta, ms.get("location"), "unknown"), sch),
        log_name=str(get_field(meta, ms.get("log_name"), token)),
        scenario_type=str(get_field(meta, ms.get("scenario_type"), "unknown")),
        hz=float(hz), timestamps_us=ts, agents=agents, ego=ego, tl=tl, map=mapdata,
        reasoning=_reasoning(clip_dir / lay["reasoning_dir"], ts, sch) if with_reasoning else {},
    )


def load_reasoning(clip_dir: str | Path, sch: dict) -> dict[int, str]:
    """reasoning 텍스트만 읽기 (키워드 교차 확인용)."""
    clip_dir = Path(clip_dir)
    ts = _frame_timestamps(load_metadata(clip_dir, sch), sch, clip_dir)
    return _reasoning(clip_dir / sch["layout"]["reasoning_dir"], ts, sch)


def track_continuity(agents: pd.DataFrame) -> float:
    """연속 프레임에서 같은 ID가 다시 나타나는 비율 (Day 0/1 게이트, ≥ 0.9 목표)."""
    if agents.empty:
        return float("nan")
    by = agents.groupby("frame")["track_id"].apply(set).sort_index()
    frames = by.index.values
    num = den = 0
    for f0, f1 in zip(frames[:-1], frames[1:]):
        if f1 != f0 + 1:
            continue
        a, b = by[f0], by[f1]
        num += len(a & b)
        den += len(a)
    return num / den if den else float("nan")
