"""판단 관련성 잣대 A: 핵심 시점 Vehicle·VRU → 트랙 매칭과 샘플 라벨 (개발 세트, 검토 풀 제외).

  python scripts/53_decision_rel_match.py [--limit N]

출력 data/runs/surprise_v2/decision_rel/: matches.parquet, labels.parquet (sample_id, crit, key_frame, decision), keyframes.parquet, summary.csv
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nursurp.io.loader import load_clip  # noqa: E402
from nursurp.utils.cfg import load_config, resolve  # noqa: E402
from nursurp.v2 import decision_rel as DR  # noqa: E402
from nursurp.v2.clipfeat import _agent_frames, _ego  # noqa: E402

G = {}


def init():
    cfg = load_config("configs/surprise_v2.yaml")
    s = pd.read_parquet(resolve(cfg["v2"]["out_dir"]) / "sample_table.parquet", columns=["sample_id", "clip_token", "track_id", "frame_idx", "agent_type"])
    G.update(cfg=cfg, keys={k: g for k, g in s.groupby("clip_token")})


def work(row):
    tok, cdir = row
    try:
        warnings.filterwarnings("ignore")
        clip = load_clip(cdir, G["cfg"]["schema"], with_reasoning=False)
        kfs = DR.keyframes(Path(cdir), clip.timestamps_us, clip.n_frames)
        if not kfs:
            return tok, [], [], []
        E, a = _ego(clip), _agent_frames(clip)
        lx, ly = DR.ego_local(a, E)
        a = a.assign(lx=lx, ly=ly)
        keys = G["keys"].get(tok, pd.DataFrame(columns=["sample_id", "track_id", "frame_idx", "agent_type"]))
        M, L, K = [], [], []
        for kf in kfs:
            K.append({"clip_token": tok, "frame": kf["frame"], "n_ents": len(kf["ents"]), "long": kf["long"], "lat": kf["lat"]})
            at = a[a.frame == kf["frame"]]
            bad_types = set()
            crit = set()
            for ty in ["vehicle", "pedestrian"]:
                ents = [e for e in kf["ents"] if e["type"] == ty]
                for r in DR.match_frame(at[at.agent_type == ty][["track_id", "lx", "ly"]], ents):
                    M.append({"clip_token": tok, "frame": kf["frame"], "type": ty, "long": kf["long"], **r})
                    if r["status"] == "모호":
                        bad_types.add(ty)
                    if r["status"] == "수용":
                        crit.add((ty, r["track_id"]))
            ks = keys[keys.frame_idx == kf["frame"]]
            for s in ks.itertuples(index=False):
                if s.agent_type in bad_types:
                    continue
                L.append({"sample_id": s.sample_id, "clip_token": tok, "key_frame": kf["frame"], "crit": int((s.agent_type, s.track_id) in crit),
                          "long": kf["long"], "lat": kf["lat"]})
        return tok, M, L, K
    except Exception as e:  # noqa: BLE001
        return tok, [{"clip_token": tok, "error": repr(e)[:300]}], [], []


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
    cfg = load_config("configs/surprise_v2.yaml")
    base = resolve(cfg["v2"]["out_dir"])
    clips = pd.read_csv(base / "dev_clips.csv")
    if a.limit:
        clips = clips.head(a.limit)
    out = base / ("decision_rel_test" if a.limit else "decision_rel"); out.mkdir(parents=True, exist_ok=True)
    M, L, K, t0 = [], [], [], time.time()
    with Pool(6, initializer=init) as p:
        for i, (tok, m, l, k) in enumerate(p.imap_unordered(work, list(zip(clips.clip_token, clips.clip_dir)), chunksize=2), 1):
            M += m; L += l; K += k
            if i % 300 == 0:
                print(f"{i}/{len(clips)} {(time.time() - t0) / 60:.1f} min", flush=True)
    M, L, K = pd.DataFrame(M), pd.DataFrame(L), pd.DataFrame(K)
    err = M[M.get("error", pd.Series(dtype=str)).notna()] if "error" in M else pd.DataFrame()
    M = M[M["error"].isna()].drop(columns="error") if "error" in M else M
    M.to_parquet(out / "matches.parquet", index=False); L.to_parquet(out / "labels.parquet", index=False); K.to_parquet(out / "keyframes.parquet", index=False)
    summ = M.groupby(["type", "status"]).size().unstack(fill_value=0)
    summ["accept_rate"] = summ.get("수용", 0) / summ.sum(1)
    summ.to_csv(out / "summary.csv")
    acc = M[M.status == "수용"]
    print(f"done {len(clips)} clips, {(time.time() - t0) / 60:.1f} min, errors {len(err)}, keyframes {len(K)}")
    print(summ)
    if len(acc):
        mm = acc[acc.dist_text.notna()]
        print("수용 매칭 거리 문구 vs 관측 중심 거리: 중앙 절대오차", round((mm.dist_text - mm.dist_obs).abs().median(), 2), "m, 상대오차 중앙", round(((mm.dist_text - mm.dist_obs).abs() / mm.dist_text.clip(lower=5)).median(), 3))
    print("라벨 샘플", len(L), "crit 비율", round(L.crit.mean(), 4) if len(L) else None, "crit 수", int(L.crit.sum()) if len(L) else 0)


if __name__ == "__main__":
    main()
