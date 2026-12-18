"""판단 관련성 잣대 A: nuReasoning Driving.Critical components(Vehicle·VRU) → 우리 객체 트랙 매칭 (2026-12-16).

기준: data/runs/surprise_v2/decisions.csv '판단 관련성 잣대 사전 고정'.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

ACCEPT, AMBIG, VIOL = 0.5, 0.1, 1.0
QUAL = [(r"very close|immediately|directly (?:ahead|in front|behind|beside)", (0, 10)),
        (r"nearby|close|short distance|near\b|adjacent", (0, 20)),
        (r"mid[- ]?distance|moderate distance|medium distance", (15, 40)),
        (r"\bfar\b|distant|long distance", (30, 120))]
TYPE_MAP = {"Vehicle": "vehicle", "VRU": "pedestrian", "Emergency vehicle": "vehicle"}


def parse_location(text: str) -> dict:
    t = (text or "").lower()
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:m|meters?)\b", t)
    out = {"dist": float(m.group(1)) if m else None, "range": None,
           "front": bool(re.search(r"\bfront|ahead", t)), "rear": bool(re.search(r"\brear|behind", t)),
           "left": bool(re.search(r"\bleft", t)), "right": bool(re.search(r"\bright", t)),
           "same_lane": "same lane" in t, "lane_side": None}
    lm = re.search(r"\b(left|right)(?:-hand)?\s+(?:adjacent\s+)?lane", t) or re.search(r"adjacent\s+(left|right)\s+lane", t)
    if lm:
        out["lane_side"] = lm.group(1)
    if out["dist"] is None:
        for pat, rg in QUAL:
            if re.search(pat, t):
                out["range"] = rg
                break
    return out


def cost(loc: dict, lx: np.ndarray, ly: np.ndarray) -> np.ndarray:
    r = np.hypot(lx, ly)
    if loc["dist"] is not None:
        c = np.abs(r - loc["dist"]) / max(loc["dist"], 5.0)
    elif loc["range"] is not None:
        lo, hi = loc["range"]
        c = np.where(r < lo, (lo - r), np.where(r > hi, (r - hi), 0.0)) / (hi - lo)
    else:
        c = np.full(len(r), np.nan)   # 거리 정보 없음 → 매칭 안 함
    v = np.zeros(len(r))
    if loc["front"] and not loc["rear"]:
        v += lx < 0
    if loc["rear"] and not loc["front"]:
        v += lx > 0
    if loc["left"] and not loc["right"] and not loc["same_lane"]:
        v += ly < -1.0
    if loc["right"] and not loc["left"] and not loc["same_lane"]:
        v += ly > 1.0
    if loc["same_lane"]:
        v += np.abs(ly) >= 2.0
    if loc["lane_side"] == "left":
        v += ~((ly > 1.5) & (ly < 5.5))
    if loc["lane_side"] == "right":
        v += ~((ly < -1.5) & (ly > -5.5))
    return c + VIOL * v


def keyframes(clip_dir: Path, ts: np.ndarray, n_frames: int) -> list[dict]:
    """핵심 시점의 Vehicle·VRU 핵심 요소. 프레임은 가장 가까운 10의 배수로 반올림, 중복 제거(앞 것 유지)."""
    rd = Path(clip_dir) / "reasoning"
    out, seen = [], set()
    for i, t in enumerate(ts):
        p = rd / f"{t}.json"
        if not p.exists():
            continue
        o = json.load(open(p, encoding="utf-8"))
        D = o.get("Driving") or {}
        cc = D.get("Critical components")
        if not cc:
            continue
        k = int(round(i / 10) * 10)
        if k in seen or k >= n_frames:
            continue
        seen.add(k)
        dec = D.get("Driving decision") or {}
        ents = []
        for name, v in cc.items():
            base = re.sub(r"\s+\d+$", "", name)
            if base in TYPE_MAP and isinstance(v, dict):
                ents.append({"name": name, "type": TYPE_MAP[base], "loc": str(v.get("Relative location", "")),
                             "behavior": str(v.get("Behavior", "")), "impact": str(v.get("Impact", ""))})
        out.append({"frame": k, "raw_frame": i, "ents": ents, "long": dec.get("Longitudinal", ""), "lat": dec.get("Lateral", "")})
    return out


def ego_local(a: pd.DataFrame, E: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    f = a["frame"].to_numpy(int)
    dx, dy = a["x"].to_numpy(float) - E[f, 0], a["y"].to_numpy(float) - E[f, 1]
    c, s = np.cos(E[f, 2]), np.sin(E[f, 2])
    return c * dx + s * dy, -s * dx + c * dy


def match_frame(cands: pd.DataFrame, ents: list[dict]) -> list[dict]:
    """한 프레임·한 유형: 후보 트랙(lx, ly) × 핵심 요소. 헝가리안 + 수용·모호 판정."""
    if not ents:
        return []
    if cands.empty:
        return [{"name": e["name"], "track_id": None, "cost": np.nan, "status": "후보 없음", **{k: e[k] for k in ("loc", "behavior")}} for e in ents]
    lx, ly = cands.lx.to_numpy(), cands.ly.to_numpy()
    locs = [parse_location(e["loc"]) for e in ents]
    M = np.vstack([cost(l, lx, ly) for l in locs])
    res = [None] * len(ents)
    ok = ~np.isnan(M).all(1)
    for i in np.flatnonzero(~ok):
        res[i] = {"track_id": None, "cost": np.nan, "status": "거리 정보 없음"}
    if ok.any():
        Mi = np.nan_to_num(M[ok], nan=99.0)
        r, c = linear_sum_assignment(Mi)
        idx = np.flatnonzero(ok)
        for ri, ci in zip(r, c):
            row = Mi[ri]
            second = np.partition(row, 1)[1] if len(row) > 1 else np.inf
            st = "수용" if row[ci] <= ACCEPT else "거부"
            if st == "수용" and second - row[ci] < AMBIG:
                st = "모호"
            res[idx[ri]] = {"track_id": cands.track_id.iloc[ci], "cost": float(row[ci]), "second": float(second), "status": st,
                            "dist_obs": float(np.hypot(lx[ci], ly[ci])), "lx": float(lx[ci]), "ly": float(ly[ci])}
        for i in idx:
            if res[i] is None:
                res[i] = {"track_id": None, "cost": np.nan, "status": "후보 부족"}
    return [{"name": e["name"], "loc": e["loc"], "behavior": e["behavior"], "dist_text": l["dist"], **r_} for e, l, r_ in zip(ents, locs, res)]
