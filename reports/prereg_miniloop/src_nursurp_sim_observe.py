"""관측: 시뮬레이션 시각 f 까지의 이력만 담은 Clip 을 만든다 (플래너와 Surprise 점수의 입력).

  - 프레임 ≤ key: 로그 그대로.
  - key < 프레임 ≤ f: 시뮬레이션 기록. 밀리지 않은 객체는 그 프레임의 로그 행을 그대로 쓰고(로그 관측 공백도
    그대로), 밀린 객체는 시뮬레이션 상태로 새 행을 만든다. ego 는 시뮬레이션 상태.
  - 프레임 > f 는 넣지 않는다. 신호 상태(tl)도 f 까지만.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from nursurp.io.loader import Clip


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


class History:
    """시뮬레이션 기록. frames[f] = {'ego': (x, y, yaw, vx, vy), 'agents': {tid: (x, y, yaw, vx, vy, delayed, tau)}}"""

    def __init__(self, world):
        self.w = world
        c = world.clip
        self.log_agents = c.agents
        self._by_frame = {f: g for f, g in c.agents.groupby("frame")}
        self.frames: dict[int, dict] = {}

    def record(self, f: int, ego: tuple, agents: dict):
        self.frames[f] = {"ego": ego, "agents": agents}

    def agent_rows(self, f: int) -> pd.DataFrame:
        rec = self.frames[f]["agents"]
        log = self._by_frame.get(f)
        parts = []
        if log is not None:     # 밀리지 않은 객체: 로그 행 그대로
            known = self.w.tracks   # 시뮬레이터가 다루지 않는 짧은 트랙(관측 1프레임)은 로그 그대로
            keep = log["track_id"].map(lambda t: (t not in known) or (t in rec and not rec[t][5]))
            parts.append(log[keep.to_numpy(bool)])
        new = []
        for tid, (x, y, yaw, vx, vy, delayed, tau) in rec.items():
            if not delayed:
                continue
            tr = self.w.tracks[tid]
            lf = self._by_frame.get(int(round(tau)))
            bl = "unknown"
            if lf is not None:
                m = lf[lf["track_id"] == tid]
                if len(m) and "blinker" in m:
                    bl = m["blinker"].iloc[0]
            new.append({"frame": f, "track_id": tid, "agent_type": tr.agent_type, "x": x, "y": y, "yaw": _wrap(yaw),
                        "vx": vx, "vy": vy, "length": tr.length, "width": tr.width, "blinker": bl})
        if new:
            parts.append(pd.DataFrame(new))
        return pd.concat(parts, ignore_index=True) if parts else self.log_agents.iloc[:0]


def observation_clip(hist: History, f: int, replay_ego: bool = False) -> Clip:
    w = hist.w
    c = w.clip
    K = w.key
    a_parts = [c.agents[c.agents["frame"] <= K]]
    e_parts = [c.ego[c.ego["frame"] <= K]]
    for g in range(K + 1, f + 1):
        a_parts.append(hist.agent_rows(g))
        if replay_ego:
            e_parts.append(c.ego[c.ego["frame"] == g])
        else:
            x, y, yaw, vx, vy = hist.frames[g]["ego"]
            e_parts.append(pd.DataFrame([{"frame": g, "x": x, "y": y, "yaw": _wrap(yaw), "vx": vx, "vy": vy}]))
    agents = pd.concat(a_parts, ignore_index=True)
    ego = pd.concat(e_parts, ignore_index=True)
    return Clip(token=c.token, path=c.path, location=c.location, log_name=c.log_name,
                scenario_type=c.scenario_type, hz=c.hz, timestamps_us=c.timestamps_us[: f + 1],
                agents=agents, ego=ego, tl=c.tl[c.tl["frame"] <= f], map=c.map, reasoning={})


def online_samples(view: Clip, cfg: dict, f: int) -> pd.DataFrame:
    """관측 Clip 의 시각 f 에서 '현재 시점' 샘플 (맥락·단서 특징, 라벨 없음). 학습 때와 같은 함수."""
    from nursurp.samples import build_clip_samples
    df, _ = build_clip_samples(view, cfg, t0s=[f], online=True)
    return df


def ego_state_like(x, y, yaw, v, a):
    """플래너(_ego_inputs)가 읽는 필드만 가진 ego_state 대용 (속도는 ego 좌표계 vx)."""
    class _E:
        pass
    e = _E()
    e.pose = {"x": float(x), "y": float(y), "yaw": float(yaw)}
    e.velocity = {"vx": float(v), "vy": 0.0}
    e.acceleration = {"ax": float(a), "ay": 0.0}
    e.trajectory_future = None
    return e
