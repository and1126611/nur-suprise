"""차로 수준 지도 맥락 — 개발 세트 탐색 (decisions.csv 2026-12-17 사전 고정, 확인 증거 아님).

  python scripts/67_lane_explore.py [--workers 10]

1) 차량 샘플마다 t0 위치·방향으로 차로 특징 계산 (장소 고정 = 맥락, 자세 의존 = 단서)
2) 유형 차량, 5-fold OOF 로 결합 모델 변형 비교: base / +lane_ctx / +lane_all(주)
3) check 부분: G1 회전 재현율 +10%p 이상(로그 부트스트랩 하한 > 0), G2 V_L1_excess 상위 5% 회전 비율 ≤ base 절반
출력 data/runs/expviol/lane/: lane_feats.parquet, variants.parquet, summary.csv, gates.json
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nursurp.context.map_query import MapQuery  # noqa: E402
from nursurp.io.loader import load_clip  # noqa: E402
from nursurp.utils.cfg import load_config  # noqa: E402
from nursurp.utils.geometry import to_agent_frame, wrap  # noqa: E402
from nursurp.v2 import expviol as EV  # noqa: E402

OUT = Path("data/runs/expviol/lane")
LANE_CTX = ["ln_dist_end", "ln_is_conn", "ln_has_L", "ln_has_R", "ln_has_S", "ln_turn_only", "ln_dhead_ahead"]
LANE_POSE = ["ln_lat_off", "ln_head_err", "ln_no_lane"]
TURN = [2, 3]          # 차량 TURN_L, TURN_R
KEEP = 1
G = {}


def init():
    warnings.filterwarnings("ignore")
    cfg = load_config("configs/default.yaml")
    G["schema"], G["cc"] = cfg["schema"], cfg["context"]
    s = pd.read_parquet("data/cache/samples/4b6d07f307/samples.parquet", columns=["sample_id", "clip_token", "agent_type", "x", "y", "yaw"])
    s = s[s.agent_type == "vehicle"]
    G["keys"] = {c: g for c, g in s.groupby("clip_token")}


def _dhead_ahead(lane, x, y, yaw, ahead=20.0):
    p = lane.centerline.p
    loc = to_agent_frame(p, x, y, yaw)
    m = (loc[:, 0] >= 0) & (loc[:, 0] <= ahead)
    if lane.is_connector:
        return float(abs(lane.centerline.heading_change))
    if m.sum() < 2:
        return 0.0
    q = p[m]
    h = np.arctan2(np.diff(q[:, 1]), np.diff(q[:, 0]))
    return float(abs(wrap(h[-1] - h[0]))) if len(h) else 0.0


def lane_row(mq: MapQuery, x, y, yaw, cc):
    i = mq.nearest_lane(x, y, yaw)
    if i is None:
        return dict(ln_dist_end=60.0, ln_is_conn=0, ln_has_L=0, ln_has_R=0, ln_has_S=0, ln_turn_only=0, ln_dhead_ahead=0.0,
                    ln_lat_off=0.0, ln_head_err=0.0, ln_no_lane=1)
    lane = mq.lanes[i]
    _, h, lat = lane.centerline.project((x, y))
    end = to_agent_frame(lane.centerline.p[-1:], x, y, yaw)[0]
    conns = mq.upcoming_connectors(i, x, y, yaw, cc["lookahead_m"])
    turns = {c.turn or "S" for c in conns}
    if lane.is_connector:
        turns = {lane.turn or "S"}
    hL, hR, hS = int("L" in turns), int("R" in turns), int("S" in turns)
    return dict(ln_dist_end=0.0 if lane.is_connector else float(np.clip(end[0], 0, 60)), ln_is_conn=int(lane.is_connector),
                ln_has_L=hL, ln_has_R=hR, ln_has_S=hS, ln_turn_only=int((hL or hR) and not hS), ln_dhead_ahead=_dhead_ahead(lane, x, y, yaw),
                ln_lat_off=float(lat), ln_head_err=float(wrap(yaw - h)), ln_no_lane=0)


def work(args):
    tok, cdir = args
    k = G["keys"].get(tok)
    if k is None:
        return None
    clip = load_clip(cdir, G["schema"], with_reasoning=False)
    mq = MapQuery(clip.map, raster_res=G["cc"]["raster_res_m"])
    rows = [dict(sample_id=r.sample_id, **lane_row(mq, r.x, r.y, r.yaw, G["cc"])) for r in k.itertuples()]
    return pd.DataFrame(rows)


def ece(P, y, bins=15):
    conf, pred = P.max(1), P.argmax(1)
    e, edges = 0.0, np.linspace(0, 1, bins + 1)
    for a, b in zip(edges[:-1], edges[1:]):
        m = (conf > a) & (conf <= b)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=10); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    lf_path = OUT / "lane_feats.parquet"
    if not lf_path.exists():
        clips = pd.read_csv("data/runs/surprise_v2/dev_clips.csv")
        out = []
        with Pool(a.workers, initializer=init) as p:
            for i, r in enumerate(p.imap_unordered(work, list(zip(clips.clip_token, clips.clip_dir)), chunksize=2), 1):
                if r is not None:
                    out.append(r)
                if i % 300 == 0:
                    print(f"  지도 {i}/{len(clips)}", flush=True)
        pd.concat(out, ignore_index=True).to_parquet(lf_path, index=False)
    lf = pd.read_parquet(lf_path)

    cfg = yaml.safe_load(open("configs/expviol.yaml"))
    d = pd.read_parquet("data/runs/surprise_v2/longtail/samples.parquet", columns=["sample_id", "log_name", "agent_type", "label", "part"])
    d = d[d.agent_type == "vehicle"]
    pr = pd.read_parquet("data/cache/prior/8ab09afbe7/prior_probs.parquet")
    pr = pr[pr.model_fold >= 0][["sample_id"] + [f"p_{k}" for k in range(4)]].rename(columns={f"p_{k}": f"pp_{k}" for k in range(4)})
    cu = pd.read_parquet("data/cache/cue/49464a1d72/cue_probs.parquet")
    cu = cu[cu.model_fold >= 0][["sample_id", "model_fold"]]
    cf = pd.read_parquet("data/cache/samples/4b6d07f307/cue_features.parquet")
    d = d.merge(pr, on="sample_id").merge(cu, on="sample_id").merge(cf, on="sample_id").merge(lf, on="sample_id", how="left")
    print("차로 특징 결측:", round(float(d.ln_no_lane.isna().mean()), 4), "· 차로 없음 비율:", round(float(d.ln_no_lane.mean()), 4))
    cue_cols = [c for g in cfg["cue_groups"].values() for c in g if c in d.columns and d[c].nunique(dropna=True) > 1]
    variants = {"base": cue_cols, "lane_ctx": cue_cols + LANE_CTX, "lane_all": cue_cols + LANE_CTX + LANE_POSE}
    lp = lambda x: np.log(np.clip(x[[f"pp_{k}" for k in range(4)]].to_numpy(float), 1e-6, None))
    y = d.label.to_numpy(int)
    res = pd.DataFrame({"sample_id": d.sample_id.to_numpy(), "log_name": d.log_name.to_numpy(), "part": d.part.to_numpy(), "label": y})
    for vn, cols in variants.items():
        P = np.zeros((len(d), 4))
        for f in sorted(d.model_fold.unique()):
            tr, te = (d.model_fold != f).to_numpy(), (d.model_fold == f).to_numpy()
            P[te] = EV.joint_proba(lp(d[tr]), y[tr], lp(d[te]), d.loc[tr, cols], d.loc[te, cols])
            print(f"  {vn} fold {f}", flush=True)
        res[f"V_{vn}"] = EV.nll(P, y)
        res[f"pred_{vn}"] = P.argmax(1)
        for k in range(4):
            res[f"p{k}_{vn}"] = P[:, k]
        cm = res[res.part == "select"].groupby("label")[f"V_{vn}"].mean()
        res[f"X_{vn}"] = res[f"V_{vn}"] - res.label.map(cm)
    res.to_parquet(OUT / "variants.parquet", index=False)

    c = res[res.part == "check"].reset_index(drop=True)
    yc = c.label.to_numpy(int)

    def stats(g, vn):
        yy = g.label.to_numpy(int); pr_ = g[f"pred_{vn}"].to_numpy()
        tr = np.isin(yy, TURN)
        turn_rec = np.mean([(pr_[yy == k] == k).mean() for k in TURN])
        n5 = int(round(0.05 * len(g)))
        top = g.nlargest(n5, f"X_{vn}")
        return dict(turn_recall=turn_rec, turn_to_keep=float((pr_[tr] == KEEP).mean()), top5_turn_share=float(np.isin(top.label, TURN).mean()),
                    acc=float((pr_ == yy).mean()), nll=float(g[f"V_{vn}"].mean()))

    rows = []
    for vn in variants:
        P = c[[f"p{k}_{vn}" for k in range(4)]].to_numpy()
        rows.append(dict(variant=vn, **stats(c, vn), ece=ece(P, yc),
                         **{f"recall_{lab}": float((c[f"pred_{vn}"][yc == k] == k).mean()) for k, lab in enumerate(["STOP", "KEEP", "TURN_L", "TURN_R"])}))
    S = pd.DataFrame(rows)

    # 숨긴 범주 재현율 (보고만): 차량 숨긴 쿼리, 제안 단독·max-rank(제안, CTRV)
    q = pd.read_parquet("data/runs/expviol/queries.parquet")
    hid = pd.read_csv("data/runs/expviol/hidden.csv")
    vq = [r.query for r in hid.itertuples() if r.type == "vehicle"]
    tg = pd.read_parquet("data/runs/surprise_v2/srw/targets.parquet")[["sample_id", "fde_ctrv"]]
    sm = pd.read_parquet("data/runs/surprise_v2/longtail/samples.parquet", columns=["sample_id", "clip_token", "track_id"])
    h = c.merge(q[["sample_id"] + [f"q_{x}" for x in vq]], on="sample_id", how="left").merge(tg, on="sample_id", how="left").merge(sm, on="sample_id")
    h[[f"q_{x}" for x in vq]] = h[[f"q_{x}" for x in vq]].fillna(0)
    n5 = int(round(0.05 * len(h)))
    rr = h.fde_ctrv.rank(pct=True).fillna(0).to_numpy()
    for vn in variants:
        rp = h[f"X_{vn}"].rank(pct=True).to_numpy()
        for mn, sc in [("alone", rp), ("maxrank", np.maximum(rp, rr) + 1e-9 * rp)]:
            inb = np.zeros(len(h), bool); inb[np.argsort(-sc)[:n5]] = True
            recs = []
            for x in vq:
                ev = h[h[f"q_{x}"] == 1].groupby(["clip_token", "track_id"]).apply(lambda g: inb[g.index].any(), include_groups=False)
                recs.append(ev.mean() if len(ev) else np.nan)
                S.loc[S.variant == vn, f"hid_{mn}_{x}"] = recs[-1]
            S.loc[S.variant == vn, f"hid_{mn}_mean"] = float(np.nanmean(recs))
    S.to_csv(OUT / "summary.csv", index=False)

    # 관문 (주 변형 lane_all vs base), 로그 부트스트랩 200
    rng = np.random.default_rng(0)
    logs = c.log_name.unique(); byl = {l: g.index.to_numpy() for l, g in c.groupby("log_name")}
    dG1, dG2 = [], []
    for _ in range(200):
        idx = np.concatenate([byl[l] for l in rng.choice(logs, len(logs))])
        g = c.loc[idx]
        sb, sa = stats(g, "base"), stats(g, "lane_all")
        dG1.append(sa["turn_recall"] - sb["turn_recall"]); dG2.append(sa["top5_turn_share"] / max(sb["top5_turn_share"], 1e-9))
    b, la = S.set_index("variant").loc["base"], S.set_index("variant").loc["lane_all"]
    g1 = float(la.turn_recall - b.turn_recall); g1_lo, g1_hi = np.percentile(dG1, [2.5, 97.5])
    g2 = float(la.top5_turn_share / b.top5_turn_share); g2_lo, g2_hi = np.percentile(dG2, [2.5, 97.5])
    gates = dict(G1_turn_recall_gain=g1, G1_ci=[float(g1_lo), float(g1_hi)], G1_pass=bool(g1 >= 0.10 and g1_lo > 0),
                 G2_top5_turn_ratio=g2, G2_ci=[float(g2_lo), float(g2_hi)], G2_pass=bool(g2 <= 0.5),
                 both_pass=bool(g1 >= 0.10 and g1_lo > 0 and g2 <= 0.5), n_check=int(len(c)))
    json.dump(gates, open(OUT / "gates.json", "w"), indent=1, ensure_ascii=False)
    pd.set_option("display.width", 220)
    print(S.round(4).T.to_string())
    print(json.dumps(gates, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
