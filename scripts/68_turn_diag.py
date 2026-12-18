"""놓친 회전 E(직진 차로 매칭·차로 곧음) 자동 진단 (decisions.csv 2026-12-17 사전 고정, 사후 진단).

  python scripts/68_turn_diag.py [--workers 10]

F1 시야: 현재 차로 후속을 따라 30~60 m 안에 라벨 방향 회전 연결 차로
F2 매칭: 3.5 m·heading 60° 안의 다른 차로가 라벨 방향 회전 연결 차로이거나, 30 m 안에 그 방향 연결 차로를 가짐
F3 라벨 잡음 후보: 과거 1 s 이동 방향–yaw 차 > 30°, 또는 미래 3 s 직선 이동 < 5 m, 또는 t0 속도 < 1 m/s
배타 배정 F1 → F2 → F3 → 미분류. 비교군 B(회전 연결 차로 위)에도 F3.
출력 data/runs/expviol/lane/turn_diag.parquet, turn_diag_summary.csv
"""
from __future__ import annotations

import argparse
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nursurp.context.map_query import MapQuery  # noqa: E402
from nursurp.io.loader import load_clip  # noqa: E402
from nursurp.utils.cfg import load_config  # noqa: E402
from nursurp.utils.geometry import to_agent_frame, wrap  # noqa: E402
from nursurp.v2.clipfeat import _agent_frames  # noqa: E402

OUT = Path("data/runs/expviol/lane")
G = {}
DIR = {2: "L", 3: "R"}


def init():
    warnings.filterwarnings("ignore")
    cfg = load_config("configs/default.yaml")
    G["schema"], G["cc"] = cfg["schema"], cfg["context"]
    G["keys"] = {c: g for c, g in pd.read_parquet(OUT / "_diag_targets.parquet").groupby("clip_token")}


def _len(l):
    p = l.centerline.p
    return float(np.hypot(*np.diff(p, axis=0).T).sum())


def turn_within(mq, i, x, y, yaw, want, lo, hi):
    """현재 차로 i 끝에서 후속을 따라가며 [lo, hi] m 안에 시작하는 want 방향 연결 차로가 있나."""
    if not mq.has_successors:
        # nuReasoning 지도에는 후속 링크가 없다 → map_query.upcoming_connectors 의 기하 규칙을 시야 [lo, hi] 로 적용
        for b in mq.lanes:
            if not b.is_connector or (b.turn or "S") != want:
                continue
            st = to_agent_frame(b.centerline.p[:1], x, y, yaw)[0]
            if lo <= st[0] <= hi + 5 and abs(st[1]) < 2.0 and abs(wrap(b.centerline.seg_heading[0] - yaw)) < np.radians(45):
                return True
        return False
    a = mq.lanes[i]
    d0 = float(to_agent_frame(a.centerline.p[-1:], x, y, yaw)[0][0])
    if d0 < -2:
        return False
    stack, seen = [(sid, max(d0, 0.0)) for sid in a.successors], set()
    while stack:
        sid, d = stack.pop()
        j = mq.id2idx.get(sid)
        if j is None or sid in seen or d > hi:
            continue
        seen.add(sid)
        b = mq.lanes[j]
        if b.is_connector and (b.turn or "S") == want and lo <= d <= hi:
            return True
        stack += [(s, d + _len(b)) for s in b.successors]
    return False


def other_lane_turn(mq, i, x, y, yaw, want, r=3.5, max_dh=np.pi / 3, look=30.0):
    for k in mq._cands(x, y, r):
        if k == i:
            continue
        b = mq.lanes[k]
        dist, h, _ = b.centerline.project((x, y))
        if dist > r or abs(wrap(h - yaw)) > max_dh:
            continue
        if b.is_connector and (b.turn or "S") == want:
            return True
        if any((c.turn or "S") == want for c in mq.upcoming_connectors(k, x, y, yaw, look)):
            return True
    return False


def work(args):
    tok, cdir = args
    k = G["keys"].get(tok)
    if k is None:
        return None
    clip = load_clip(cdir, G["schema"], with_reasoning=False)
    mq = MapQuery(clip.map, raster_res=G["cc"]["raster_res_m"])
    a = _agent_frames(clip).set_index(["track_id", "frame"])
    rows = []
    for r in k.itertuples():
        want = DIR[int(r.label)]
        i = mq.nearest_lane(r.x, r.y, r.yaw)
        f1 = bool(i is not None and turn_within(mq, i, r.x, r.y, r.yaw, want, 30.0, 60.0))
        f2 = bool(other_lane_turn(mq, i, r.x, r.y, r.yaw, want))
        try:
            g = a.loc[r.track_id]
            p0 = g.loc[r.frame_idx]; pb = g.loc[r.frame_idx - 10] if (r.frame_idx - 10) in g.index else None
            pf = g.loc[r.frame_idx + 30] if (r.frame_idx + 30) in g.index else None
            mh_err = abs(float(wrap(np.arctan2(p0.y - pb.y, p0.x - pb.x) - r.yaw))) if pb is not None and np.hypot(p0.x - pb.x, p0.y - pb.y) > 0.5 else 0.0
            L = float(np.hypot(pf.x - p0.x, pf.y - p0.y)) if pf is not None else np.nan
        except KeyError:
            mh_err, L = 0.0, np.nan
        f3 = bool(mh_err > np.radians(30) or (np.isfinite(L) and L < 5.0) or r.cue_v0 < 1.0)
        rows.append(dict(sample_id=r.sample_id, F1=f1, F2=f2, F3=f3, mh_err_deg=np.degrees(mh_err), L3=L))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=10); a = ap.parse_args()
    lf = pd.read_parquet(OUT / "lane_feats.parquet")
    v = pd.read_parquet(OUT / "variants.parquet", columns=["sample_id", "label", "part", "pred_base", "X_base"])
    s = pd.read_parquet("data/cache/samples/4b6d07f307/samples.parquet",
                        columns=["sample_id", "clip_token", "track_id", "frame_idx", "x", "y", "yaw", "ctx_v_zone", "ctx_lane_turn", "cue_v0"])
    d = v.merge(lf, on="sample_id").merge(s, on="sample_id")
    t = d[d.label.isin([2, 3])].copy()
    off = (t.ln_no_lane == 1) | (t.ctx_v_zone == "off_lane")
    conn_turn = t.ctx_lane_turn.str.startswith("conn_") & (t.ctx_lane_turn != "conn_S")
    opt = t.ctx_lane_turn.isin(["opt_L", "opt_R", "opt_LR"])
    curved = t.ln_dhead_ahead >= np.radians(25)
    t["cat"] = np.select([off, conn_turn, opt, curved], ["A", "B", "C", "D"], "E")
    tg = t[t.cat.isin(["E", "B"])]
    tg.to_parquet(OUT / "_diag_targets.parquet", index=False)
    clips = pd.read_csv("data/runs/surprise_v2/dev_clips.csv")
    clips = clips[clips.clip_token.isin(tg.clip_token)]
    out = []
    with Pool(a.workers, initializer=init) as p:
        for r in p.imap_unordered(work, list(zip(clips.clip_token, clips.clip_dir)), chunksize=2):
            if r is not None:
                out.append(r)
    R = tg.merge(pd.concat(out, ignore_index=True), on="sample_id")
    R["excl"] = np.select([R.F1, R.F2, R.F3], ["F1 시야", "F2 매칭", "F3 라벨 잡음 후보"], "미분류")
    R.to_parquet(OUT / "turn_diag.parquet", index=False)
    (OUT / "_diag_targets.parquet").unlink()

    rows = []
    for cat in ["E", "B"]:
        for sub, m in [("전체", None), ("놓친 회전", "missed")]:
            g = R[R.cat == cat]
            if m:
                g = g[g.pred_base == 1]
            r = dict(cat=cat, subset=sub, n=len(g), F1=g.F1.mean(), F2=g.F2.mean(), F3=g.F3.mean())
            r.update({f"excl_{k}": (g.excl == k).mean() for k in ["F1 시야", "F2 매칭", "F3 라벨 잡음 후보", "미분류"]})
            rows.append(r)
    S = pd.DataFrame(rows)
    S.to_csv(OUT / "turn_diag_summary.csv", index=False)
    pd.set_option("display.width", 220)
    print(S.round(3).to_string(index=False))
    e = S[(S.cat == "E") & (S.subset == "놓친 회전")].iloc[0]
    f12 = e["excl_F1 시야"] + e["excl_F2 매칭"]; f3 = e["excl_F3 라벨 잡음 후보"]
    print(f"\n판단 (E 놓친 회전): F1+F2 배타 {f12:.1%} (기준 ≥ 50%) · F3 배타 {f3:.1%} (기준 ≥ 30%)")
    print("F3 세부 (E 놓친 회전): 방향 불일치", round(float((R[(R.cat == 'E') & (R.pred_base == 1)].mh_err_deg > 30).mean()), 3),
          "· 이동 < 5 m", round(float((R[(R.cat == 'E') & (R.pred_base == 1)].L3 < 5).mean()), 3),
          "· 속도 < 1 m/s", round(float((R[(R.cat == 'E') & (R.pred_base == 1)].cue_v0 < 1).mean()), 3))


if __name__ == "__main__":
    main()
