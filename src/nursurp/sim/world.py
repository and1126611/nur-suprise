"""시뮬레이션 세계: 클립 하나의 로그(객체 경로, ego 로그, 정적 객체, 내비게이션)를 담는다.

세계는 시뮬레이터의 '정답'이라 로그 전체(미래 포함)를 읽는다. 플래너와 Surprise 점수는 세계를 직접 보지
않고 observe.py 가 만든 '현재까지의 관측'만 받는다.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from nursurp.io.loader import Clip, load_clip, load_metadata

DT = 0.1


@dataclass
class Track:
    tid: str
    agent_type: str
    length: float
    width: float
    f_lo: int                 # 처음 관측 프레임
    f_hi: int                 # 마지막 관측 프레임
    x: np.ndarray             # (F,) f_lo..f_hi 는 보간으로 채움, 밖은 nan
    y: np.ndarray
    yaw: np.ndarray           # unwrap 된 값
    vx: np.ndarray
    vy: np.ndarray
    S: np.ndarray             # (F,) 로그 경로 누적 길이 (f_lo 에서 0, 단조 비감소)
    moving: bool              # 클립 안에서 1 m 넘게 움직였나 (아니면 반응 대상 아님)

    def interp(self, tau: float) -> tuple[float, float, float, float, float]:
        """로그 시간 tau(프레임, 실수) 의 (x, y, yaw, vx, vy)."""
        tau = min(max(tau, self.f_lo), self.f_hi)
        i = int(np.floor(tau))
        j = min(i + 1, self.f_hi)
        w = tau - i
        f = lambda a: float(a[i] * (1 - w) + a[j] * w)  # noqa: E731
        return f(self.x), f(self.y), f(self.yaw), f(self.vx), f(self.vy)

    def s_at(self, tau: float) -> float:
        tau = min(max(tau, self.f_lo), self.f_hi)
        i = int(np.floor(tau))
        j = min(i + 1, self.f_hi)
        return float(self.S[i] * (1 - (tau - i)) + self.S[j] * (tau - i))

    def tau_for_s(self, s: float, lo: float, hi: float) -> float:
        """[lo, hi] 안에서 S(tau) ≤ s 를 만족하는 가장 큰 tau (S 는 단조 비감소)."""
        hi = min(hi, self.f_hi)
        if self.s_at(hi) <= s + 1e-9:
            return hi
        if self.s_at(lo) >= s:
            return lo
        a, b = lo, hi
        for _ in range(30):
            m = (a + b) / 2
            if self.s_at(m) <= s:
                a = m
            else:
                b = m
        return a


def _fill(a: np.ndarray, obs: np.ndarray) -> np.ndarray:
    idx = np.flatnonzero(obs)
    out = np.full(len(a), np.nan)
    if len(idx) == 0:
        return out
    r = np.arange(idx[0], idx[-1] + 1)
    out[r] = np.interp(r, idx, a[idx])
    return out


def build_tracks(clip: Clip) -> dict[str, Track]:
    F = clip.n_frames
    out = {}
    for tid, g in clip.agents.groupby("track_id", sort=False):
        g = g.sort_values("frame").drop_duplicates("frame")
        fr = g["frame"].to_numpy(int)
        if len(fr) < 2:
            continue
        obs = np.zeros(F, bool)
        obs[fr] = True
        def col(c):
            a = np.zeros(F)
            v = g[c].to_numpy(float)
            a[fr] = np.where(np.isfinite(v), v, 0.0)
            return a
        yaw = np.zeros(F)
        yaw[fr] = np.unwrap(np.nan_to_num(g["yaw"].to_numpy(float)))
        x, y = _fill(col("x"), obs), _fill(col("y"), obs)
        f_lo, f_hi = int(fr[0]), int(fr[-1])
        r = slice(f_lo, f_hi + 1)
        S = np.full(F, np.nan)
        step = np.r_[0.0, np.hypot(np.diff(x[r]), np.diff(y[r]))]
        step[step < 0.02] = 0.0          # 정지 객체의 위치 떨림은 진행으로 세지 않음
        S[r] = np.cumsum(step)
        moving = bool(np.hypot(np.ptp(x[r]), np.ptp(y[r])) > 1.0)
        out[str(tid)] = Track(str(tid), str(g["agent_type"].iloc[0]), float(g["length"].median()),
                              float(g["width"].median()), f_lo, f_hi, x, y, _fill(yaw, obs),
                              _fill(col("vx"), obs), _fill(col("vy"), obs), S, moving)
    return out


@dataclass
class World:
    clip: Clip                        # 로그 전체
    key: int                          # 시작 프레임 (devkit key frame)
    n_steps: int                      # 굴릴 단계 수 (0.1 초 단위)
    tracks: dict[str, Track]
    statics: list                     # [(x, y, l, w, yaw)] key frame 정적 객체 (고정)
    missions: list                    # 프레임별 mission_goal (devkit 이 플래너에 주는 내비게이션 입력)
    ego_log: np.ndarray               # (F, 3) 로그 ego x, y, yaw (base_link)
    ego_state0: object                # key frame ego_state (미래 궤적은 지움)
    meta: dict = field(default_factory=dict)


def load_world(clip_dir, cfg: dict, key: int = 100, horizon_s: float = 10.0) -> World:
    from nursurp.io.fields import get_field
    from nursurp.io.loader import _load_pickle
    from nursurp.online.guard import static_input, strip_future
    from nursurp.online.keyframe import key_frame_idx
    sch = cfg["schema"]
    clip_dir = str(clip_dir)
    clip = load_clip(clip_dir, sch, with_reasoning=False)
    meta = load_metadata(clip_dir, sch)
    frames = get_field(meta, sch["metadata"].get("frames")) or []
    K = key_frame_idx(len(frames), key)
    n_steps = int(min(round(horizon_s / DT), clip.n_frames - 1 - K))
    e = clip.ego.sort_values("frame")
    ego_log = np.full((clip.n_frames, 3), np.nan)
    ego_log[e["frame"].to_numpy(int)] = e[["x", "y", "yaw"]].to_numpy(float)
    ego_state0 = strip_future(_load_pickle(Path(clip_dir) / frames[K]["ego_state"]))
    return World(clip=clip, key=K, n_steps=n_steps, tracks=build_tracks(clip),
                 statics=static_input(clip_dir, sch, K), missions=[f.get("mission_goal") for f in frames],
                 ego_log=ego_log, ego_state0=ego_state0, meta=meta)
