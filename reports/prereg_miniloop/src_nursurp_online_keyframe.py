"""key frame 시점의 인과적 Surprise.

플래너가 key frame K 에서 쓸 수 있는 것은 프레임 ≤ K 뿐이다. 두 종류를 만든다.
  retro (사후): t0 = K − Fu(3초 전)에 예측하고 (t0, K] 에서 실제로 한 행동으로 채점.
                → '이 객체가 방금 예상 밖으로 움직였다'. 라벨이 있으므로 nll_prior / nll_cue / js.
  now   (현재): t0 = K. 라벨 없이 사전확률과 단서 모델의 예측만 → js(사전확률 vs 단서 충돌),
                단서 모델의 행동 예측 분포 p_cue (앞으로 3초).
누설 가드: 클립을 load_clip(max_frame=K) 로 읽어 K 이후 파일은 열지 않는다. ego 의 미래 궤적
(trajectory_future)은 스키마에서 읽지 않는다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from nursurp.crossfit import ctx_frame
from nursurp.io.loader import load_clip, load_metadata
from nursurp.labels.classes import N_CLASSES
from nursurp.samples import build_clip_samples
from nursurp.score.divergence import js_divergence

KEY_FRAME_INDEX = 100   # devkit planning/benchmark.py 와 같음 (10 Hz 에서 10 초)


def key_frame_idx(n_frames: int, key: int = KEY_FRAME_INDEX) -> int:
    """devkit select_key_frame_idx 와 같은 규칙: 짧은 클립은 마지막 프레임으로."""
    return min(max(int(key), 0), n_frames - 1) if n_frames else 0


def n_meta_frames(clip_dir, sch: dict) -> int:
    from nursurp.io.fields import get_field
    frames = get_field(load_metadata(clip_dir, sch), sch["metadata"].get("frames"))
    return len(frames) if frames else 0


def keyframe_samples(clip_dir, cfg: dict, key: int = KEY_FRAME_INDEX) -> pd.DataFrame:
    """클립 폴더 → key frame 의 retro·now 샘플 (점수 전). 프레임 ≤ K 만 읽는다."""
    sch = cfg["schema"]
    K = key_frame_idx(n_meta_frames(clip_dir, sch), key)
    clip = load_clip(clip_dir, sch, with_reasoning=False, max_frame=K)
    assert clip.n_frames == K + 1 and (len(clip.agents) == 0 or clip.agents["frame"].max() <= K)
    Fu = int(round(cfg["sampling"]["fut_s"] * clip.hz))
    retro, _ = build_clip_samples(clip, cfg, t0s=[K - Fu])
    now, _ = build_clip_samples(clip, cfg, t0s=[K], online=True)
    retro["kind"], now["kind"] = "retro", "now"
    out = pd.concat([retro, now], ignore_index=True)
    out["key_frame"] = K
    return out


def score_keyframe(df: pd.DataFrame, models: dict) -> pd.DataFrame:
    """models[at] = (PriorTable, CueModel) → p_prior_*, p_cue_*, js, (retro) nll_prior / nll_cue."""
    out = []
    for at, (pm, cm) in models.items():
        d = df[df["agent_type"] == at].copy()
        if d.empty:
            continue
        K = N_CLASSES[at]
        Pp, Pc = pm.predict_proba(ctx_frame(d, at)), cm.predict_proba(d)
        for k in range(K):
            d[f"p_prior_{k}"], d[f"p_cue_{k}"] = Pp[:, k], Pc[:, k]
        d["js"] = js_divergence(Pp, Pc)
        y = d["label"].to_numpy(int)
        has = y >= 0
        i = np.arange(len(d))
        d["nll_prior"] = np.where(has, -np.log(np.clip(Pp[i, np.clip(y, 0, None)], 1e-12, 1)), np.nan)
        d["nll_cue"] = np.where(has, -np.log(np.clip(Pc[i, np.clip(y, 0, None)], 1e-12, 1)), np.nan)
        out.append(d)
    return pd.concat(out, ignore_index=True) if out else df.iloc[:0]


def future_samples(args: tuple) -> pd.DataFrame:
    """채점용(플래너 입력 아님): key frame K 에서 예측하고 (K, K+3s] 의 실제 행동으로 라벨을 붙인 샘플.
    상호작용 지표의 대상(실제로 나중에 예상 밖으로 움직인 객체)을 정할 때만 쓴다. 클립 전체를 읽는다."""
    clip_dir, cfg, key = args
    sch = cfg["schema"]
    K = key_frame_idx(n_meta_frames(clip_dir, sch), key)
    clip = load_clip(clip_dir, sch, with_reasoning=False)
    df, _ = build_clip_samples(clip, cfg, t0s=[K])
    df["key_frame"] = K
    return df


def keyframe_samples_part(args: tuple) -> pd.DataFrame:
    """병렬 작업자용: (clip_dir, cfg, key) → keyframe_samples."""
    clip_dir, cfg, key = args
    return keyframe_samples(clip_dir, cfg, key)
