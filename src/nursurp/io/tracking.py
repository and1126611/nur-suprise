"""track ID 가 없을 때 쓰는 간단한 프레임 간 연결기 (헝가리안, 거리 게이트).

[Day 0] 주석에 track token 이 있으면 사용되지 않는다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


def link_tracks(agents: pd.DataFrame, gate_m: float = 2.0, max_miss: int = 3) -> pd.DataFrame:
    """agents[frame, agent_type, x, y, ...] 에 track_id 를 새로 부여한 사본을 반환."""
    df = agents.sort_values("frame", kind="stable").reset_index(drop=True).copy()
    df["track_id"] = None
    next_id = 0
    active: dict[str, dict] = {}   # tid -> {x, y, type, last}
    for f, idx in df.groupby("frame").groups.items():
        rows = df.loc[idx]
        tids = [t for t, s in active.items() if f - s["last"] <= max_miss]
        assigned = {}
        if tids and len(rows):
            P = np.array([[active[t]["x"], active[t]["y"]] for t in tids])
            Q = rows[["x", "y"]].to_numpy()
            C = np.linalg.norm(P[:, None] - Q[None], axis=-1)
            tt = np.array([active[t]["type"] for t in tids])
            C[tt[:, None] != rows["agent_type"].to_numpy()[None]] = 1e6
            r, c = linear_sum_assignment(C)
            for i, j in zip(r, c):
                if C[i, j] <= gate_m * (f - active[tids[i]]["last"]):
                    assigned[rows.index[j]] = tids[i]
        for ri, row in rows.iterrows():
            tid = assigned.get(ri)
            if tid is None:
                tid = f"trk_{next_id:05d}"
                next_id += 1
            df.at[ri, "track_id"] = tid
            active[tid] = {"x": row.x, "y": row.y, "type": row.agent_type, "last": f}
    return df
