"""eval3 사전 등록 확인 — 기대 위반 보완 주장 (reports/prereg_eval3.md 와 같아야 한다).

  python scripts/64_ev_eval3.py --run eval3 --samples-key <eval3 샘플 캐시 키>     # 한 번만 (잠금)
  python scripts/64_ev_eval3.py --smoke 30                                       # 개발 클립 30개로 파이프라인 점검 (결과 무의미, 잠금 없음)

동결 모델은 매 실행마다 개발 세트로 다시 적합한다(결정적): 사전확률·단서 배포 모델, 결합 모델, 운동 혼합(A), 조기경보 사다리.
출력 data/runs/<run>/: eval3_samples.parquet, eval3_results.csv, eval3_verdict.json, eval3.done
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import shapely

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nursurp.crossfit import ctx_frame, fit_deploy, usable  # noqa: E402
from nursurp.io.loader import load_clip  # noqa: E402
from nursurp.utils.cfg import load_config  # noqa: E402
from nursurp.v2 import expviol as EV  # noqa: E402
from nursurp.v2 import queries as Q  # noqa: E402
from nursurp.v2 import risk as RK  # noqa: E402
from nursurp.v2 import srw_targets as ST  # noqa: E402
from nursurp.v2.clipfeat import _agent_frames, _ego, _wrap  # noqa: E402

O = Path("data/runs/expviol")
HIDDEN = {"reverse": "vehicle", "sudden_stop": "vehicle", "hard_accel": "vehicle", "path_entry": "pedestrian"}
DEV_SAMPLES = "data/cache/samples/4b6d07f307"
G = {}


def _mod(path, name):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


# ── 클립별 계산: 쿼리·잔차·위험·0.5 s 구간 ──
def init(keys_by_clip):
    warnings.filterwarnings("ignore")
    G["schema"] = load_config("configs/surprise_v2.yaml")["schema"]
    G["keys"] = keys_by_clip


def segments_for(tok, a, rng_by, E):
    rows = []
    for tid, g in a.groupby("track_id"):
        f = g.frame.to_numpy(int); pos = {fr: i for i, fr in enumerate(f)}
        x, y, yaw = g.x.to_numpy(float), g.y.to_numpy(float), g.yaw.to_numpy(float)
        sp = np.hypot(g.vx.to_numpy(float), g.vy.to_numpy(float))
        lo, hi = rng_by.loc[tid, "min"], rng_by.loc[tid, "max"] + 30
        for t in range(int(lo), int(hi) + 1, 5):
            i, ib, ib2, inx = pos.get(t), pos.get(t - 5), pos.get(t - 10), pos.get(t + 5)
            if i is None or ib is None or inx is None:
                continue
            v = float(sp[max(0, i - 4):i + 1].mean()); vb = float(sp[max(0, ib - 4):ib + 1].mean())
            d1 = math.hypot(x[i] - x[ib], y[i] - y[ib])
            h1 = math.atan2(y[i] - y[ib], x[i] - x[ib]) if d1 / 0.5 >= 0.5 else yaw[i]
            w = 0.0
            if ib2 is not None:
                d0 = math.hypot(x[ib] - x[ib2], y[ib] - y[ib2])
                if d1 / 0.5 >= 0.5 and d0 / 0.5 >= 0.5:
                    w = float(_wrap(h1 - math.atan2(y[ib] - y[ib2], x[ib] - x[ib2]))) / 0.5
            dx, dy = x[inx] - x[i], y[inx] - y[i]
            rows.append((tok, tid, g.agent_type.iat[0], t, v, (v - vb) / 0.5, w, dx * math.cos(h1) + dy * math.sin(h1), -dx * math.sin(h1) + dy * math.cos(h1)))
    return pd.DataFrame(rows, columns=["clip_token", "track_id", "agent_type", "t", "v", "a", "w", "dfwd", "dlat"])


def work(args):
    tok, cdir = args
    keys = G["keys"].get(tok)
    if keys is None:
        return None, None, None  # 샘플 없는 클립 (2026-12-17 배관 수정)
    try:
        clip = load_clip(cdir, G["schema"], with_reasoning=False)
        kk = keys[["track_id", "frame_idx"]]
        tg = ST.clip_targets(clip, kk)[["track_id", "frame_idx", "fde_cv", "fde_ctrv"]]
        rk = RK.clip_risk(clip, kk)[["track_id", "frame_idx", "rel_w2", "gap2_now", "ttc2_now", "closing"]]
        E = _ego(clip); a = _agent_frames(clip)
        a = a[a.track_id.isin(set(keys.track_id))]
        n = len(E)
        paths = [shapely.LineString(E[fr:min(n, fr + 51), :2]) if min(n, fr + 51) - fr >= 2 and np.ptp(E[fr:min(n, fr + 51), :2], 0).max() > 0.5
                 else shapely.Point(E[fr, :2]) for fr in range(n)]
        qrows = []
        for tid, g in a.groupby("track_id"):
            g = g.sort_values("frame"); f = g.frame.to_numpy(int)
            x, y, yaw, vx, vy = (g[c].to_numpy(float) for c in ["x", "y", "yaw", "vx", "vy"])
            if g.agent_type.iat[0] == "vehicle":
                dx, dy = x - E[f, 0], y - E[f, 1]
                lx = dx * np.cos(E[f, 2]) + dy * np.sin(E[f, 2]); ly = -dx * np.sin(E[f, 2]) + dy * np.cos(E[f, 2])
                on = Q.vehicle_onsets(f, x, y, yaw, vx, vy, lx, ly)
            else:
                inside = np.array([shapely.distance(paths[fr], p) <= 1.5 for fr, p in zip(f, shapely.points(x, y))])
                on = Q.pedestrian_onsets(f, x, y, yaw, vx, vy, inside)
            k = keys[keys.track_id == tid]
            h = Q.window_hits(on, k.frame_idx.to_numpy(int))
            qrows.append(pd.DataFrame({"track_id": tid, "frame_idx": k.frame_idx.to_numpy(), **{f"q_{q}": v for q, v in h.items()}}))
        qd = pd.concat(qrows) if qrows else pd.DataFrame(columns=["track_id", "frame_idx"])
        rng_by = keys.groupby("track_id").frame_idx.agg(["min", "max"])
        seg = segments_for(tok, a.sort_values(["track_id", "frame"]), rng_by, E)
        out = kk.merge(tg, on=["track_id", "frame_idx"], how="left").merge(rk, on=["track_id", "frame_idx"], how="left").merge(qd, on=["track_id", "frame_idx"], how="left")
        out["clip_token"] = tok
        return out, seg, None
    except Exception as e:  # noqa: BLE001
        return None, None, {"clip_token": tok, "error": repr(e)[:300]}


# ── 동결 모델 (개발 세트) ──
def frozen_models(cfg):
    bkm = _mod("scripts/56_ev_bk.py", "bk")
    dev, groups = bkm.load()                       # 개발 세트 (검토 풀 제외), OOF 사전확률 pp_, 단서 특징
    cols = [c for v in groups.values() for c in v]
    s = pd.read_parquet(f"{DEV_SAMPLES}/samples.parquet")
    s = s[s.sample_id.isin(set(dev.sample_id))].copy(); s["fold"] = 0
    deploy = fit_deploy(s, cfg)                    # 개발 세트 전체로 사전확률·단서 배포 모델
    bk = pd.read_parquet(O / "bk.parquet")
    cls_mean = bk[bk.part == "select"].groupby(["agent_type", "label"]).V_L1.mean().to_dict()
    segd = pd.read_parquet(O / "segments.parquet")
    motion, med = {}, {}
    for ty in ["vehicle", "pedestrian"]:
        g = segd[(segd.agent_type == ty) & (segd.part == "select")]
        motion[ty] = EV.fit_motion(EV.design(g.v.values, g.a.values, g.w.values), g[["dfwd", "dlat"]].values, g.label.values.astype(int))
        med[ty] = float(g.s_t.median())
    return dict(dev=dev, cols=cols, deploy=deploy, cls_mean=cls_mean, motion=motion, med=med)


def score_samples(S, F, cfg):
    """S: eval 샘플(라벨·맥락·단서 특징). 동결 모델로 V_L1, V_L1 초과, 단서 H, 사전 엔트로피."""
    out = []
    dev, cols = F["dev"], F["cols"]
    for ty in ["vehicle", "pedestrian"]:
        e = S[S.agent_type == ty].copy()
        if e.empty:
            continue
        pm, cm = F["deploy"][ty]
        Pp = np.clip(pm.predict_proba(ctx_frame(e, ty)), 1e-6, None); Pp /= Pp.sum(1, keepdims=True)
        Pc = cm.predict_proba(e)
        d = dev[dev.agent_type == ty]
        c = [x for x in cols if d[x].nunique(dropna=True) > 1 and x in e.columns]
        lp_d = np.log(np.clip(d[[f"pp_{k}" for k in range(4)]].to_numpy(float), 1e-6, None))
        Pj = EV.joint_proba(lp_d, d.label.to_numpy(int), np.log(Pp), d[c], e[c])
        y = e.label.to_numpy(int)
        e["V_L1"] = EV.nll(Pj, y)
        e["V_L1_excess"] = e.V_L1 - [F["cls_mean"][(ty, k)] for k in y]
        e["on_cue_raw"] = -(np.clip(Pc, 1e-9, None) * np.log(np.clip(Pc, 1e-9, None))).sum(1)
        e["H_prior"] = -(Pp * np.log(Pp)).sum(1)
        for k in range(4):
            e[f"pj_{k}"] = Pj[:, k]
        out.append(e)
    return pd.concat(out)


def recall_at(d, col, B, qq):
    ty = HIDDEN[qq]
    g = d[d.agent_type == ty]
    r = g[col].rank(pct=True, method="first")
    inb = r > 1 - B
    ev = g[g[f"q_{qq}"] == 1].groupby(["clip_token", "track_id"])
    return {k: bool(inb.loc[h.index].any()) for k, h in ev}, {k: h.log_name.iat[0] for k, h in ev}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", default="eval3"); ap.add_argument("--samples-key"); ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--workers", type=int, default=10); a = ap.parse_args()
    run = Path("data/runs") / (f"{a.run}_smoke" if a.smoke else a.run); run.mkdir(parents=True, exist_ok=True)
    if not a.smoke and (run / "eval3.done").exists():
        sys.exit("eval3.done 이 있다 — 확인 실행은 한 번만.")
    cfg = load_config("configs/default.yaml")
    t0 = time.time()
    if a.smoke:
        dev_clips = pd.read_csv("data/runs/surprise_v2/dev_clips.csv").head(a.smoke)
        S = pd.read_parquet(f"{DEV_SAMPLES}/samples.parquet"); S = S[S.clip_token.isin(set(dev_clips.clip_token))]
        cue = pd.read_parquet(f"{DEV_SAMPLES}/cue_features.parquet"); S = S.merge(cue, on="sample_id", how="left") if "cue_v0" not in S else S
        clips = dev_clips[["clip_token", "clip_dir"]]
    else:
        base = Path(f"data/cache/samples/{a.samples_key}")
        S = pd.read_parquet(base / "samples.parquet")
        cue = pd.read_parquet(base / "cue_features.parquet")
        if "cue_v0" not in S:
            S = S.merge(cue, on="sample_id", how="left")
        clips = pd.read_parquet(base / "clip_index.parquet")[["clip_token", "clip_dir"]]
    S = S[usable(S, cfg["labels"]["drop_ambiguous"]).to_numpy()].copy()
    S["label"] = S.label.astype(int)
    print(f"샘플 {len(S)} · 클립 {S.clip_token.nunique()}", flush=True)
    F = frozen_models(cfg)
    print(f"동결 모델 적합 {time.time() - t0:.0f}s", flush=True)
    S = score_samples(S, F, cfg)

    keys = {c: g[["sample_id", "track_id", "frame_idx"]] for c, g in S.groupby("clip_token")}
    res, segs, errs = [], [], []
    with Pool(a.workers, initializer=init, initargs=(keys,)) as p:
        for i, (o, sg, er) in enumerate(p.imap_unordered(work, list(zip(clips.clip_token, clips.clip_dir)), chunksize=2), 1):
            if er:
                errs.append(er)
            elif o is not None:
                res.append(o); segs.append(sg)
            if i % 300 == 0:
                print(f"  {i}/{len(clips)} · 오류 {len(errs)}", flush=True)
    R = pd.concat(res)
    d = S.merge(R, on=["clip_token", "track_id", "frame_idx"], how="inner")
    qcols = [c for c in d.columns if c.startswith("q_")]
    d[qcols] = d[qcols].fillna(0).astype(int)

    # 갑작스러움 A (S5)
    seg = pd.concat(segs, ignore_index=True)
    seg["frame_idx"] = (seg.t // 10) * 10
    seg = seg.merge(d[["clip_token", "track_id", "frame_idx", "sample_id"] + [f"pj_{k}" for k in range(4)]], on=["clip_token", "track_id", "frame_idx"], how="inner")
    seg["s_t"] = np.nan
    for ty in ["vehicle", "pedestrian"]:
        m = (seg.agent_type == ty).to_numpy()
        if not m.any():
            continue
        X = EV.design(seg.v.values[m], seg.a.values[m], seg.w.values[m]); W = seg.loc[m, [f"pj_{k}" for k in range(4)]].to_numpy()
        seg.loc[m, "s_t"] = EV.surprise_t(X, seg.loc[m, ["dfwd", "dlat"]].to_numpy(), W, F["motion"][ty]) - EV.entropy_t(X, W, F["motion"][ty])
    seg["s_plus"] = np.maximum(0, seg.s_t - seg.agent_type.map(F["med"]))
    tr = {k: g for k, g in seg.groupby(["clip_token", "track_id"])}
    Avals = {}
    for r in d.itertuples(index=False):
        g = tr.get((r.clip_token, r.track_id))
        if g is None:
            continue
        w = g[(g.t >= r.frame_idx) & (g.t <= r.frame_idx + 25)]
        if len(w):
            Avals[r.sample_id] = EV.abruptness(w.s_plus.to_numpy())
    d["A"] = d.sample_id.map(Avals)

    # 결합 순위
    for res_col in ["fde_cv", "fde_ctrv"]:
        rp = d.groupby("agent_type").V_L1_excess.rank(pct=True); rr = d.groupby("agent_type")[res_col].rank(pct=True)
        d[f"maxrank_{res_col}"] = np.maximum(rp, rr) + 1e-9 * rp
    rng = np.random.default_rng(0)
    d["random"] = rng.random(len(d))
    known = [c for c in qcols if c[2:] not in HIDDEN]
    d["rule_known"] = d[known].sum(1) + rng.random(len(d)) * 1e-3
    d.to_parquet(run / "eval3_samples.parquet", index=False)

    # 분석
    methods = {"random": "random", "rule_known": "rule_known", "residual_cv": "fde_cv", "residual_ctrv": "fde_ctrv", "uncertainty": "on_cue_raw",
               "proposed": "V_L1_excess", "maxrank_cv": "maxrank_fde_cv", "maxrank_ctrv": "maxrank_fde_ctrv"}
    found, logs = {}, {}
    for mname, col in methods.items():
        for B in [0.01, 0.05, 0.10]:
            for qq in HIDDEN:
                f_, l_ = recall_at(d.dropna(subset=[col]) if col.startswith("fde") else d, col, B, qq)
                found[(mname, B, qq)] = f_; logs[qq] = l_
    ulogs = sorted(d.log_name.unique()); li = {l: i for i, l in enumerate(ulogs)}
    def mean_recall(mname, B, w=None):
        vals = []
        for qq in HIDDEN:
            ks = list(logs[qq]); 
            if not ks:
                continue
            f_ = np.array([found[(mname, B, qq)].get(k, False) for k in ks], float)
            ww = np.ones(len(ks)) if w is None else w[[li[logs[qq][k]] for k in ks]]
            vals.append((f_ * ww).sum() / ww.sum() if ww.sum() > 0 else np.nan)
        return float(np.nanmean(vals))
    def unique_rate(B, w=None):
        num = den = 0.0
        for qq in HIDDEN:
            for k in logs[qq]:
                ww = 1.0 if w is None else w[li[logs[qq][k]]]
                den += ww; num += ww * (found[("proposed", B, qq)].get(k, False) and not found[("residual_ctrv", B, qq)].get(k, False))
        return num / den if den else np.nan
    boots = [np.bincount(rng.choice(len(ulogs), len(ulogs)), minlength=len(ulogs)).astype(float) for _ in range(200)]
    def ci(fn):
        v = np.array([fn(w) for w in boots]); return float(np.nanquantile(v, .025)), float(np.nanquantile(v, .975))
    rows = []
    for mname in methods:
        for B in [0.01, 0.05, 0.10]:
            lo, hi = ci(lambda w: mean_recall(mname, B, w))
            rows.append(dict(kind="평균 재현율", method=mname, budget=B, value=mean_recall(mname, B), lo=lo, hi=hi))
            for qq in HIDDEN:
                ks = list(logs[qq]); f_ = [found[(mname, B, qq)].get(k, False) for k in ks]
                rows.append(dict(kind=f"재현율 {qq}", method=mname, budget=B, value=float(np.mean(f_)) if ks else np.nan, lo=np.nan, hi=np.nan, n_events=len(ks)))
    verdict = {}
    for name, (m1, m2) in {"P1": ("maxrank_ctrv", "residual_ctrv"), "S1": ("maxrank_cv", "residual_cv"), "S3": ("proposed", "residual_ctrv")}.items():
        diff = mean_recall(m1, 0.05) - mean_recall(m2, 0.05); lo, hi = ci(lambda w: mean_recall(m1, 0.05, w) - mean_recall(m2, 0.05, w))
        verdict[name] = dict(diff=diff, lo=lo, hi=hi, passed=(lo > 0) if name != "S3" else None)
        rows.append(dict(kind=f"{name} 차이", method=f"{m1} − {m2}", budget=0.05, value=diff, lo=lo, hi=hi))
    u = unique_rate(0.05); lo, hi = ci(lambda w: unique_rate(0.05, w))
    verdict["S2"] = dict(value=u, lo=lo, hi=hi, passed=lo > 0)
    # S4 조기경보: 개발 세트 select 로 적합한 사다리, FPR 5% 임계값
    p61 = _mod("scripts/61_ev_early_D.py", "p61")
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    def phys(x):
        x = x.copy(); x["phys_w"] = np.log1p(x.rel_w2.astype(float)); x["phys_gap"] = np.log1p(x.gap2_now.astype(float).clip(0, 200))
        x["phys_ttc"] = x.ttc2_now.astype(float).clip(0, 10).fillna(10); x["phys_close"] = x.closing.astype(float).fillna(0); return x
    bkd = pd.read_parquet(O / "bk.parquet").merge(pd.read_parquet(O / "queries.parquet"), on="sample_id", how="left") \
        .merge(pd.read_parquet("data/runs/surprise_v2/longtail/samples.parquet", columns=["sample_id", "clip_token", "track_id", "frame_idx", "on_cue_raw"]), on="sample_id") \
        .merge(pd.read_parquet("data/runs/surprise_v2/risk/risk_feats.parquet", columns=["sample_id", "rel_w2", "gap2_now", "ttc2_now", "closing"]), on="sample_id", how="left")
    bkd = phys(bkd).replace([np.inf, -np.inf], np.nan); de = phys(d).replace([np.inf, -np.inf], np.nan)
    for ty, qs in [("vehicle", p61.VEH), ("pedestrian", p61.PED)]:
        sel = bkd[(bkd.agent_type == ty) & (bkd.part == "select")].dropna(subset=p61.LADDER["M1 +단서 H"])
        sel = sel.assign(tgt=(sel[[f"q_{x}" for x in qs]].fillna(0).sum(1) > 0).astype(int))
        e = de[de.agent_type == ty].dropna(subset=p61.LADDER["M1 +단서 H"]).copy()
        e["tgt"] = (e[[f"q_{x}" for x in qs]].sum(1) > 0).astype(int)
        det = {}
        for name in ["M0 물리", "M1 +단서 H"]:
            cols = p61.LADDER[name]
            m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")).fit(sel[cols], sel.tgt)
            thr = np.quantile(m.decision_function(sel[cols])[sel.tgt.to_numpy() == 0], 0.95)
            e["al"] = m.decision_function(e[cols]) > thr
            evg = e[e.tgt == 1].groupby(["clip_token", "track_id"])
            det[name] = {k: bool(h.al.any()) for k, h in evg}
            lg = {k: h.log_name.iat[0] for k, h in evg}
            rows.append(dict(kind=f"S4 기동 재현율@FPR5% {ty}", method=name, budget=0.05, value=float(np.mean(list(det[name].values()))) if det[name] else np.nan,
                             lo=np.nan, hi=np.nan, n_events=len(det[name]), fpr_eval=float(e.loc[e.tgt == 0, "al"].mean())))
        ks = list(det["M0 물리"])
        dd = np.array([det["M1 +단서 H"][k] - det["M0 물리"][k] for k in ks], float); lix = np.array([li[lg[k]] for k in ks])
        bs = [((dd * w[lix]).sum() / w[lix].sum()) for w in boots if w[lix].sum() > 0]
        verdict[f"S4_{ty}"] = dict(diff=float(dd.mean()) if len(dd) else np.nan, lo=float(np.quantile(bs, .025)), hi=float(np.quantile(bs, .975)), passed=bool(np.quantile(bs, .025) > 0), n_events=len(ks))
    from scipy.stats import spearmanr
    for ty, g in d.dropna(subset=["A"]).groupby("agent_type"):
        rho = spearmanr(g.A, g.V_L1).statistic
        verdict[f"S5_{ty}"] = dict(rho=float(rho), passed=bool(abs(rho) < 0.1))
    verdict["meta"] = dict(n_samples=len(d), n_clips=int(d.clip_token.nunique()), n_logs=len(ulogs), errors=len(errs), smoke=bool(a.smoke),
                           events={qq: len(logs[qq]) for qq in HIDDEN}, seconds=round(time.time() - t0))
    pd.DataFrame(rows).to_csv(run / "eval3_results.csv", index=False)
    (run / "eval3_verdict.json").write_text(json.dumps(verdict, ensure_ascii=False, indent=1, default=float))
    if not a.smoke:
        (run / "eval3.done").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    print(json.dumps(verdict, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()
