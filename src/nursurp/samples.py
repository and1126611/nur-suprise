"""클립 1개 → 샘플 행(agent, t0) + 라벨 + 맥락 특징 + 단서 특징 (설계서 4장).

한 행 = 한 agent 의 한 t0. 열 접두사: ctx_* (맥락), cue_* (단서).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from nursurp.context.features import CTX_COLS, pedestrian_context, time_of_day, vehicle_context
from nursurp.context.map_query import MapQuery
from nursurp.cue.features import cue_features
from nursurp.io.loader import Clip, load_clip
from nursurp.labels.classes import class_name
from nursurp.labels.labeler import label_agent


def _interp_gaps(a: np.ndarray, max_gap: int, angle: bool = False) -> np.ndarray:
    """내부 결측 구간 중 길이 ≤ max_gap 만 선형 보간 (양 끝 결측은 그대로)."""
    a = a.astype(float).copy()
    ok = np.isfinite(a)
    if ok.sum() < 2:
        return a
    idx = np.nonzero(ok)[0]
    src = np.unwrap(a[idx]) if angle else a[idx]
    for p, q in zip(idx[:-1], idx[1:]):
        if 1 < q - p <= max_gap + 1:
            k = np.searchsorted(idx, p)
            t = np.arange(p + 1, q)
            a[t] = np.interp(t, [p, q], [src[k], src[k + 1]])
    if angle:
        a = np.where(np.isfinite(a), np.mod(a + np.pi, 2 * np.pi) - np.pi, a)
    return a


def _runs(ok: np.ndarray):
    """True 연속 구간 [(start, end_exclusive)]."""
    d = np.diff(np.concatenate([[0], ok.astype(int), [0]]))
    return list(zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]))


def _derivative(x: np.ndarray, dt: float, window: int) -> np.ndarray:
    out = np.full_like(x, np.nan)
    for s, e in _runs(np.isfinite(x)):
        seg = x[s:e]
        if e - s >= window:
            out[s:e] = savgol_filter(seg, window, 2, deriv=1, delta=dt)
        elif e - s >= 2:
            out[s:e] = np.gradient(seg, dt)
    return out


def prepare_tracks(clip: Clip, sc: dict) -> dict[str, dict]:
    F, dt = clip.n_frames, 1.0 / clip.hz
    mg, win = sc["max_gap_interp"], sc["smooth_window"]
    tracks = {}
    for tid, g in clip.agents.groupby("track_id"):
        types = g["agent_type"].unique()
        if len(types) != 1 or types[0] not in sc["agent_types"]:
            continue
        g = g.drop_duplicates("frame").sort_values("frame")
        fr = g["frame"].to_numpy()
        obs = np.zeros(F, bool)
        obs[fr] = True

        def col(c, angle=False):
            a = np.full(F, np.nan)
            a[fr] = g[c].to_numpy(dtype=float)
            return _interp_gaps(a, mg, angle)
        x, y = col("x"), col("y")
        vx, vy = col("vx"), col("vy")
        if np.isfinite(vx[fr]).mean() > 0.5 and np.isfinite(vy[fr]).mean() > 0.5:
            speed = np.hypot(vx, vy)
        else:
            vx, vy = _derivative(x, dt, win), _derivative(y, dt, win)
            speed = np.hypot(vx, vy)
        yaw = col("yaw", angle=True)
        if np.isfinite(yaw[fr]).mean() < 0.5:   # yaw 미제공 → 이동 방향 + 저속 유지 규칙
            yaw = np.arctan2(vy, vx)
            last = np.nan
            for i in range(F):
                if np.isfinite(speed[i]) and speed[i] >= 0.5:
                    last = yaw[i]
                elif np.isfinite(last):
                    yaw[i] = last
        bl = np.full(F, "unknown", dtype=object)
        bl[fr] = g["blinker"].to_numpy()
        tracks[str(tid)] = {"type": types[0], "x": x, "y": y, "yaw": yaw, "speed": speed,
                            "obs": obs, "blinker": bl}
    return tracks


def build_clip_samples(clip: Clip, cfg: dict, t0s: list[int] | None = None,
                       online: bool = False) -> tuple[pd.DataFrame, dict]:
    """t0s: 샘플을 만들 프레임 (None 이면 학습용 격자: H, H+stride, ...).
    online=True: t0 이후 프레임이 없어도 되는 '현재 시점' 샘플. 미래 구간 검사·라벨·주차/정지 제외를 하지 않고
    label=-1. 맥락·단서 특징은 학습 때와 같은 함수로 t0 까지의 과거만 써서 계산한다."""
    sc, cc, lab_th = cfg["sampling"], cfg["context"], cfg["labels"]
    tz = cfg["schema"].get("timezones", {})
    hz = clip.hz
    H, Fu = int(round(sc["hist_s"] * hz)), int(round(sc["fut_s"] * hz))
    stride = max(int(round(sc["t0_stride_s"] * hz)), 1)
    F = clip.n_frames
    mq = MapQuery(clip.map, raster_res=cc["raster_res_m"])
    tracks = prepare_tracks(clip, sc)
    tl_by_frame = {f: dict(zip(g["lane_id"], g["status"])) for f, g in clip.tl.groupby("frame")}
    stats = {"clip_token": clip.token, "n_tracks": len(tracks), "skip_valid": 0, "skip_jump": 0,
             "skip_parked": 0, "skip_static": 0, "rows": 0}
    rows = []
    if t0s is None:
        t0s = list(range(H, F - Fu, stride))
    else:
        t0s = [int(t) for t in t0s if H <= t < F and (online or t + Fu < F)]
    ped_pos = {}
    for t0 in t0s:
        pts = [(tid, tr["x"][t0], tr["y"][t0]) for tid, tr in tracks.items()
               if tr["type"] == "pedestrian" and tr["obs"][t0]]
        ped_pos[t0] = pts
    for tid, tr in tracks.items():
        at = tr["type"]
        for t0 in t0s:
            hs, fs = slice(t0 - H, t0 + 1), slice(t0 + 1, t0 + 1 + Fu)
            end = t0 + 1 if online else t0 + 1 + Fu        # online: 과거(t0 포함)만 검사
            hv = tr["obs"][hs].mean()
            fv = np.nan if online else tr["obs"][fs].mean()
            if not tr["obs"][t0]:
                continue
            xs, ys = tr["x"][t0 - H:end], tr["y"][t0 - H:end]
            if hv < sc["min_hist_valid"] or (not online and fv < sc["min_fut_valid"]) or not (
                    np.isfinite(xs).all() and np.isfinite(ys).all() and np.isfinite(tr["speed"][t0 - H:end]).all()
                    and np.isfinite(tr["yaw"][hs]).all()):
                stats["skip_valid"] += 1
                continue
            if np.hypot(np.diff(xs), np.diff(ys)).max() > sc["max_jump_m"]:
                stats["skip_jump"] += 1
                continue
            sp = tr["speed"][t0 - H:end]
            static_all = bool((sp < sc["static_v"]).all())
            x0, y0, yaw0 = float(tr["x"][t0]), float(tr["y"][t0]), float(tr["yaw"][t0])
            if not online and at == "vehicle" and static_all and mq.drivable is not None and \
                    float(mq.drivable.outside_distance([[x0, y0]])[0]) > cc["off_lane_m"]:
                stats["skip_parked"] += 1
                continue
            if not online and at == "vehicle" and static_all and sc.get("drop_static_vehicles", False):
                stats["skip_static"] += 1   # 도로 위에서 hist+fut 내내 정지: 결과가 뻔해 정보가 없음
                continue
            v0 = float(np.mean(tr["speed"][t0 - 2:t0 + 1]))
            hist_xy = np.stack([tr["x"][hs], tr["y"][hs]], 1)
            if online:
                res = None
            else:
                fut_xy = np.stack([tr["x"][fs], tr["y"][fs]], 1)
                res = label_agent(at, fut_xy, tr["speed"][fs], (x0, y0, yaw0), mq, lab_th, v0=v0, hist_xy=hist_xy)
            tl = tl_by_frame.get(t0, {})
            if at == "vehicle":
                ctx = vehicle_context(mq, x0, y0, yaw0, tl, cc)
            else:
                n_near = sum(1 for o, px, py in ped_pos[t0]
                             if o != tid and np.hypot(px - x0, py - y0) <= cc["crowd_radius_m"])
                ctx = pedestrian_context(mq, x0, y0, tl, n_near, cc)
            ctx["location"] = clip.location
            ctx["tod"] = time_of_day(int(clip.timestamps_us[t0]), clip.location, tz, tuple(cc["day_hours"]))
            cue = cue_features(at, hist_xy, tr["speed"][hs], tr["yaw"][hs], hz,
                               blinker=str(tr["blinker"][t0]), label_th=lab_th,
                               horizon_s=sc["fut_s"], static_v=sc["static_v"])
            t0_us = int(clip.timestamps_us[t0])
            row = {
                "sample_id": f"{clip.token}:{tid}:{t0_us}", "clip_token": clip.token,
                "log_name": clip.log_name, "location": clip.location, "scenario_type": clip.scenario_type,
                "track_id": tid, "agent_type": at, "t0_us": t0_us, "frame_idx": t0,
                "x": x0, "y": y0, "yaw": yaw0,
                "hist_valid_frac": float(hv), "fut_valid_frac": float(fv), "static_all": static_all,
                "label": -1 if res is None else int(res.label),
                "label_name": "" if res is None else class_name(at, res.label),
                "ambiguous": False if res is None else bool(res.ambiguous),
                "flags": "" if res is None else ",".join(sorted(res.flags)),
                "speed_var": float(np.var(sp)),
            }
            row.update({f"ctx_{k}": ctx[k] for k in CTX_COLS[at]})
            row.update({f"cue_{k}": v for k, v in cue.items()})
            rows.append(row)
    stats["rows"] = len(rows)
    return pd.DataFrame(rows), stats


def process_clip(args: tuple) -> dict:
    """병렬 작업자용 최상위 함수. args = (clip_dir, cfg, out_dir). part 파일을 쓰고 통계 반환."""
    from nursurp.io.loader import track_continuity
    from nursurp.utils.cache import exists, write_table
    clip_dir, cfg, out_dir = args
    out = Path(out_dir) / f"part-{Path(clip_dir).name}.parquet"
    if exists(out):
        return {"clip_dir": str(clip_dir), "cached": True}
    clip = load_clip(clip_dir, cfg["schema"], with_reasoning=False)
    df, stats = build_clip_samples(clip, cfg)
    write_table(df, out)
    stats["clip_dir"] = str(clip_dir)
    stats["track_continuity"] = track_continuity(clip.agents)
    return stats
