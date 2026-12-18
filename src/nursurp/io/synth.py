"""합성 nuReasoning 형식 클립 생성기.

목적: 데이터 접근 전(Day 0 대기)에도 전체 파이프라인·단위 테스트를 돌리기 위함.
필드명은 configs/schema_synth.yaml 과 일치한다 (실제 데이터용은 configs/schema.yaml).

장면: +x 방향 2차선 도로(L0: y=0, L1: y=3.5) → x=95 정지선 → 교차로(직진/좌/우 connector)
      x=40~44 중간 횡단보도. 보도는 y<-1.75, y>5.25.
도시 B 는 무단횡단·우회전 비율이 높게 설정되어 ODD 실험에서 사전확률 이동이 나타난다.
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np

HZ = 10
DT = 1.0 / HZ
N_FRAMES = 200
W = 3.5


# ───────────────────────── geometry ─────────────────────────

def buffer_polyline(pts: np.ndarray, half_w: float) -> np.ndarray:
    pts = np.asarray(pts, float)
    d = np.gradient(pts, axis=0)
    n = np.stack([-d[:, 1], d[:, 0]], 1)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    left, right = pts + half_w * n, pts - half_w * n
    return np.vstack([left, right[::-1]])


def line(p0, p1, step=1.0) -> np.ndarray:
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    n = max(int(np.linalg.norm(p1 - p0) / step), 2)
    return np.linspace(p0, p1, n)


def arc(center, r, a0, a1, n=40) -> np.ndarray:
    a = np.linspace(a0, a1, n)
    return np.stack([center[0] + r * np.cos(a), center[1] + r * np.sin(a)], 1)


def rect(x0, x1, y0, y1) -> np.ndarray:
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)


def _cat(*parts) -> np.ndarray:
    out = [parts[0]]
    for p in parts[1:]:
        out.append(p[1:] if np.allclose(out[-1][-1], p[0]) else p)
    return np.vstack(out)


PATHS = {
    "L0": line((-150, 0), (95, 0)),
    "L1": line((-150, 3.5), (95, 3.5)),
    "C_S0": line((95, 0), (125, 0)),
    "C_S1": line((95, 3.5), (125, 3.5)),
    "C_L": arc((95, 15), 15, -np.pi / 2, 0),
    "C_R": arc((95, -10), 10, np.pi / 2, 0),
    "E_S0": line((125, 0), (300, 0)),
    "E_S1": line((125, 3.5), (300, 3.5)),
    "E_L": line((110, 15), (110, 200)),
    "E_R": line((105, -10), (105, -200)),
}


def build_map() -> dict:
    def lane(lid, left=None, right=None, out=()):
        c = PATHS[lid]
        return {"id": lid, "polygon": buffer_polyline(c, W / 2), "baseline_path": c,
                "left_lane_id": left, "right_lane_id": right, "outgoing_ids": list(out)}
    lanes = [lane("L0", left="L1", out=("C_S0", "C_L", "C_R")), lane("L1", right="L0", out=("C_S1",)),
             lane("E_S0", left="E_S1"), lane("E_S1", right="E_S0"), lane("E_L"), lane("E_R")]
    turn = {"C_S0": "STRAIGHT", "C_S1": "STRAIGHT", "C_L": "LEFT", "C_R": "RIGHT"}
    conns = []
    for cid, t in turn.items():
        c = PATHS[cid]
        conns.append({"id": cid, "polygon": buffer_polyline(c, W / 2), "baseline_path": c, "turn_type": t})
    return {
        "lanes": lanes,
        "lane_connectors": conns,
        "crosswalks": [{"polygon": rect(40, 44, -2.0, 5.75)}],
        "intersections": [{"polygon": rect(95, 125, -12, 17)}],
        "stop_polygons": [{"polygon": rect(92, 95, -1.75, 5.25)}],
    }


# ───────────────────────── kinematics ─────────────────────────

def _follow(path: np.ndarray, s: np.ndarray):
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    s = np.clip(s, 0, cum[-1])
    x = np.interp(s, cum, path[:, 0])
    y = np.interp(s, cum, path[:, 1])
    h = np.arctan2(np.diff(path[:, 1]), np.diff(path[:, 0]))
    idx = np.clip(np.searchsorted(cum, s, side="right") - 1, 0, len(h) - 1)
    return x, y, h[idx]


def _speed_stop(v0, s0, s_stop, a_max=3.0):
    v = np.empty(N_FRAMES)
    s, cur = s0, v0
    for i in range(N_FRAMES):
        rem = s_stop - s
        if rem <= cur ** 2 / (2 * 2.0) + 0.5:
            a = cur ** 2 / max(2 * rem, 0.5) if rem > 0.2 else a_max
            cur = max(cur - min(a, a_max) * DT, 0.0)
        v[i] = cur
        s += cur * DT
    return v


def _speed_start(k, a=2.0, vmax=8.0):
    t = np.arange(N_FRAMES)
    return np.clip((t - k) * DT * a, 0, vmax)


def _path_traj(path, s0, v):
    s = s0 + np.concatenate([[0], np.cumsum(v[:-1] * DT)])
    return _follow(path, s)


def _veh(rng, kind, city_b):
    """반환: x, y, yaw (F,)"""
    if kind == "keep":
        lane = rng.choice(["L0", "L1"])
        path = _cat(PATHS[lane], PATHS["C_S" + lane[-1]], PATHS["E_S" + lane[-1]])
        v = np.full(N_FRAMES, rng.uniform(7, 12))
        return _path_traj(path, rng.uniform(0, 150), v)
    if kind in ("left", "right", "straight_int"):
        conn = {"left": "C_L", "right": "C_R", "straight_int": "C_S0"}[kind]
        exit_ = {"left": "E_L", "right": "E_R", "straight_int": "E_S0"}[kind]
        path = _cat(PATHS["L0"], PATHS[conn], PATHS[exit_])
        s_stop = 245.0 - 3.0  # L0 길이 245 → 정지선 앞
        if rng.random() < 0.5:   # 정지선에서 대기 후 출발
            k = int(rng.integers(20, 120))
            v = _speed_start(k, vmax=rng.uniform(5, 8))
            return _path_traj(path, s_stop, v)
        v = np.full(N_FRAMES, rng.uniform(5, 8))
        return _path_traj(path, s_stop - rng.uniform(20, 120), v)
    if kind == "stop":
        path = _cat(PATHS["L0"], PATHS["C_S0"], PATHS["E_S0"])
        s0 = rng.uniform(140, 200)
        v = _speed_stop(rng.uniform(6, 10), s0, 242.0)
        return _path_traj(path, s0, v)
    if kind in ("lane_change", "fake_lc"):
        v0 = rng.uniform(8, 12)
        t = np.arange(N_FRAMES) * DT
        x = rng.uniform(-150, -40) + v0 * t
        tc = rng.uniform(3, 14)
        u = np.clip((t - tc) / 4.0, 0, 1)
        if kind == "lane_change":
            y = 3.5 * (3 * u ** 2 - 2 * u ** 3)
        else:  # 기만 단서: 왼쪽으로 1.2m 기울었다가 복귀
            y = 1.2 * np.sin(np.pi * u) ** 2
        yaw = np.arctan2(np.gradient(y), np.gradient(x))
        return x, y, yaw
    raise ValueError(kind)


def _ped(rng, kind):
    t = np.arange(N_FRAMES)
    side = -1 if rng.random() < 0.7 else 1
    curb_y = -2.4 if side < 0 else 5.9
    walk_y = -4.0 if side < 0 else 7.5
    if kind == "walk":
        v = rng.uniform(1.1, 1.6) * rng.choice([-1, 1])
        x = rng.uniform(-80, 80) + v * t * DT
        y = np.full(N_FRAMES, walk_y)
        return x, y, np.full(N_FRAMES, 0.0 if v > 0 else np.pi)
    if kind == "stand":
        x0 = rng.uniform(-80, 90)
        return np.full(N_FRAMES, x0), np.full(N_FRAMES, curb_y), np.full(N_FRAMES, -side * np.pi / 2)
    if kind in ("cross_xwalk", "jaywalk"):
        x0 = rng.uniform(40.8, 43.2) if kind == "cross_xwalk" else rng.choice(
            [rng.uniform(-60, 30), rng.uniform(55, 85)])
        k = int(rng.integers(25, 150))
        v = rng.uniform(1.2, 1.8)
        dy = -side * np.clip((t - k) * DT * v, 0, 12.0)
        y = curb_y + dy
        yaw = np.full(N_FRAMES, -side * np.pi / 2)
        return np.full(N_FRAMES, x0), y, yaw
    if kind == "false_start":  # 도로 쪽으로 걷다가 연석에서 멈춤
        x0 = rng.uniform(-60, 85)
        k = int(rng.integers(25, 140))
        dy = -side * np.clip((t - k) * DT * 1.4, 0, abs(curb_y - walk_y) - 0.2)
        return np.full(N_FRAMES, x0), walk_y + dy, np.full(N_FRAMES, -side * np.pi / 2)
    raise ValueError(kind)


VEH_KINDS = ["keep", "left", "right", "straight_int", "stop", "lane_change", "fake_lc"]
PED_KINDS = ["walk", "stand", "cross_xwalk", "jaywalk", "false_start"]


def _weights(city_b: bool):
    vw = np.array([0.40, 0.10, 0.08, 0.12, 0.18, 0.07, 0.05])
    pw = np.array([0.40, 0.25, 0.20, 0.05, 0.10])
    if city_b:  # 도시 B: 우회전·무단횡단 경향 ↑ (사전확률 이동)
        vw = np.array([0.32, 0.06, 0.20, 0.10, 0.18, 0.08, 0.06])
        pw = np.array([0.30, 0.20, 0.12, 0.28, 0.10])
    return vw / vw.sum(), pw / pw.sum()


# ───────────────────────── writer ─────────────────────────

def make_clip(out_dir: Path, idx: int, rng: np.random.Generator, city: str,
              drop_prob: float = 0.01, noise: float = 0.03) -> Path:
    city_b = city.endswith("_b")
    token = f"synth{idx:05d}"
    d = out_dir / f"clip_{token}"
    for sub in ("ego_state", "annotations", "reasoning"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    base = 1_748_736_000_000_000 + int(rng.integers(0, 365 * 24)) * 3_600_000_000
    ts = base + np.arange(N_FRAMES) * 100_000
    vw, pw = _weights(city_b)
    agents = []
    for j in range(int(rng.integers(8, 15))):
        kind = rng.choice(VEH_KINDS, p=vw)
        agents.append((f"{token}_v{j}", "vehicle.car", kind, *_veh(rng, kind, city_b)))
    for j in range(int(rng.integers(6, 13))):
        kind = rng.choice(PED_KINDS, p=pw)
        agents.append((f"{token}_p{j}", "pedestrian.adult", kind, *_ped(rng, kind)))
    agents.append((f"{token}_b0", "bicycle", "keep", *_veh(rng, "keep", city_b)))  # 제외 대상

    g_end = int(rng.integers(40, 160))
    tl_status = ["GREEN" if f < g_end else ("YELLOW" if f < g_end + 30 else "RED") for f in range(N_FRAMES)]
    ex = -80 + 8.0 * np.arange(N_FRAMES) * DT
    kinds_present = {k for _, _, k, *_ in agents}
    for f in range(N_FRAMES):
        objs = []
        for tid, cat, kind, x, y, yaw in agents:
            if f > 0 and rng.random() < drop_prob:
                continue
            vx = np.gradient(x)[f] * HZ
            vy = np.gradient(y)[f] * HZ
            L, Wd = (4.6, 1.9) if cat.startswith("vehicle") else (0.6, 0.6)
            objs.append({"track_token": tid, "category": cat,
                         "x": float(x[f] + rng.normal(0, noise)), "y": float(y[f] + rng.normal(0, noise)),
                         "yaw": float(yaw[f]), "vx": float(vx), "vy": float(vy),
                         "length": L, "width": Wd})
        tls = [{"lane_connector_id": c, "status": tl_status[f]} for c in ("C_S0", "C_S1", "C_L", "C_R")]
        with open(d / "annotations" / f"{ts[f]}.pkl", "wb") as fh:
            pickle.dump({"objects": objs, "traffic_lights": tls}, fh)
        with open(d / "ego_state" / f"{ts[f]}.pkl", "wb") as fh:
            pickle.dump({"x": float(ex[f]), "y": 3.5, "yaw": 0.0, "vx": 8.0, "vy": 0.0}, fh)
        text = {"spatial": f"Ego drives in the left lane. Signal ahead is {tl_status[f].lower()}.",
                "decision": "Ego keeps lane and speed.", "counterfactual": "If traffic slows, ego brakes."}
        if "jaywalk" in kinds_present and f % 20 == 0:
            text["decision"] = "A pedestrian is jaywalking mid-block; ego should be ready to yield."
        if "fake_lc" in kinds_present and f % 25 == 0:
            text["spatial"] += " A vehicle drifted left with its blinker on but stayed in lane."
        with open(d / "reasoning" / f"{ts[f]}.json", "w", encoding="utf-8") as fh:
            json.dump(text, fh)
    with open(d / "map.pkl", "wb") as fh:
        pickle.dump(build_map(), fh)
    meta = {"clip_token": token, "location": city, "log_name": f"log_{city}_{idx // 4:04d}",
            "scenario_type": "synthetic", "frame_rate": HZ,
            "frames": [{"timestamp_us": int(t)} for t in ts]}
    with open(d / "metadata.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh)
    return d


def write_synth_dataset(root: str | Path, n_clips: int = 40, seed: int = 0,
                        split: str = "validation", part: str = "part_1",
                        cities=("synth_city_a", "synth_city_b")) -> list[Path]:
    """root/data/<split>/<part>/clip_* 를 생성."""
    rng = np.random.default_rng(seed)
    out = Path(root) / "data" / split / part
    out.mkdir(parents=True, exist_ok=True)
    return [make_clip(out, i, rng, cities[i % len(cities)]) for i in range(n_clips)]


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    paths = write_synth_dataset(a.root, a.n, a.seed)
    print(f"wrote {len(paths)} clips under {a.root}")
