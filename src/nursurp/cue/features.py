"""단서 특징 (설계서 7.1): t0 이전 2초 동작만, 지도는 쓰지 않는다."""
from __future__ import annotations

import numpy as np

from nursurp.cue.physics import ctra_rollout
from nursurp.labels.classes import N_CLASSES
from nursurp.labels.labeler import label_agent
from nursurp.utils.geometry import from_agent_frame, to_agent_frame, wrap

BLINKER_VALUES = ("left", "right", "off", "unknown")


def _avg(a, sl):
    v = a[sl]
    v = v[np.isfinite(v)]
    return float(v.mean()) if len(v) else float("nan")


def cue_features(agent_type: str, hist_xy: np.ndarray, hist_speed: np.ndarray, hist_yaw: np.ndarray,
                 hz: float = 10.0, blinker: str = "unknown", label_th: dict | None = None,
                 horizon_s: float = 3.0, static_v: float = 0.3) -> dict[str, float]:
    """hist_* 는 t0 를 마지막 원소로 하는 길이 2초*hz+1 배열 (전역 좌표)."""
    n = len(hist_xy)
    k05, k10 = int(round(0.5 * hz)), int(round(1.0 * hz))
    x0, y0, yaw0 = float(hist_xy[-1, 0]), float(hist_xy[-1, 1]), float(hist_yaw[-1])
    loc = to_agent_frame(hist_xy, x0, y0, yaw0)
    v = np.asarray(hist_speed, float)
    yaw = np.asarray(hist_yaw, float)
    v0 = _avg(v, slice(-3, None))
    v_m1 = _avg(v, slice(n - 1 - k10 - 1, n - 1 - k10 + 2))
    v_m2 = _avg(v, slice(0, 3))
    acc = np.gradient(v) * hz
    a_long = _avg(acc, slice(-k05, None))
    jerk = np.abs(np.diff(acc[-k10 - 1:])) * hz
    yaw_rate_05 = float(wrap(yaw[-1] - yaw[-1 - k05])) * hz / k05
    yaw_rate_10 = float(wrap(yaw[-1] - yaw[-1 - k10])) * hz / k10
    a_lat = v0 * yaw_rate_05
    f = {
        "v0": v0, "v_m1": v_m1, "v_m2": v_m2,
        "a_long": a_long, "a_lat": a_lat,
        "jerk_max": float(np.nanmax(jerk)) if len(jerk) else 0.0,
        "yaw_rate_05": yaw_rate_05, "yaw_rate_10": yaw_rate_10,
        "dpsi_1s": float(wrap(yaw[-1] - yaw[-1 - k10])),
        "dpsi_2s": float(wrap(yaw[-1] - yaw[0])),
        "kappa": yaw_rate_05 / max(v0, 0.5) if agent_type == "vehicle" else 0.0,
        "lat_drift_1s": float(-loc[-1 - k10, 1]),
        "still_frac": float(np.mean(v < static_v)),
        "dv_1s": v0 - v_m1,
    }
    # 물리 외삽 → 같은 라벨러(지도 없이)로 이산화
    pxy, psp, pyaw = ctra_rollout(v0, a_long if np.isfinite(a_long) else 0.0,
                                  yaw_rate_05, horizon_s, 1.0 / hz)
    f["phys_dpsi"] = float(pyaw[-1])
    f["phys_dy"] = float(pxy[-1, 1])
    f["phys_vend"] = float(psp[-1])
    gxy = from_agent_frame(pxy, x0, y0, yaw0)
    lab = label_agent(agent_type, gxy, psp, (x0, y0, yaw0), None, label_th or {}, v0=v0).label
    for c in range(N_CLASSES[agent_type]):
        f[f"phys_label_{c}"] = float(lab == c)
    if agent_type == "vehicle":
        for b in BLINKER_VALUES:
            f[f"blinker_{b}"] = float(blinker == b)
    return f
