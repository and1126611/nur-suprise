"""4단계: key frame 인과적 Surprise 와 누설 가드."""
import shutil
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from nursurp.io.loader import load_clip
from nursurp.online.guard import guarded_provider, strip_future
from nursurp.online.keyframe import key_frame_idx, keyframe_samples
from nursurp.samples import build_clip_samples

KEY = 100


def test_key_frame_idx_matches_devkit():
    assert key_frame_idx(200) == 100 and key_frame_idx(60) == 59 and key_frame_idx(101) == 100


def test_max_frame_truncates(synth_clips, cfg):
    c = load_clip(synth_clips[0], cfg["schema"], with_reasoning=False, max_frame=KEY)
    assert c.n_frames == KEY + 1 and c.agents["frame"].max() <= KEY


def _corrupt_after(clip_dir, cfg, key):
    """key 이후 프레임의 annotation·ego 파일을 깨진 바이트로 덮어쓴다 (열면 예외)."""
    full = load_clip(clip_dir, cfg["schema"], with_reasoning=False)
    stamps = {str(int(t)) for t in np.asarray(full.timestamps_us)[key + 1:]}
    n = 0
    for f in clip_dir.rglob("*"):
        if f.is_file() and f.stem in stamps:
            f.write_bytes(b"\x00not a pickle")
            n += 1
    return n


def test_keyframe_ignores_future_files(synth_clips, cfg, tmp_path):
    src = synth_clips[1]
    ref = keyframe_samples(src, cfg, KEY)
    dst = tmp_path / src.name
    shutil.copytree(src, dst)
    assert _corrupt_after(dst, cfg, KEY) > 0
    with pytest.raises(Exception):
        load_clip(dst, cfg["schema"], with_reasoning=False)       # 전체 로드는 깨진 파일 때문에 실패해야 함
    got = keyframe_samples(dst, cfg, KEY)
    assert len(ref) and set(ref["kind"]) == {"retro", "now"}
    cols = [c for c in ref.columns if c not in ("clip_dir",)]
    pd.testing.assert_frame_equal(ref[cols].reset_index(drop=True), got[cols].reset_index(drop=True))


def test_keyframe_rows(synth_clips, cfg):
    df = keyframe_samples(synth_clips[0], cfg, KEY)
    now, retro = df[df.kind == "now"], df[df.kind == "retro"]
    assert (now["label"] == -1).all() and (retro["label"] >= 0).all()
    assert (now["frame_idx"] == KEY).all() and (retro["frame_idx"] == KEY - 30).all()


def test_retro_matches_full_clip(synth_clips, cfg):
    """retro 샘플(t0 = K-3s)은 클립 전체로 만든 같은 t0 의 샘플과 같아야 한다 (K 까지로 라벨이 닫힘)."""
    full, _ = build_clip_samples(load_clip(synth_clips[0], cfg["schema"], with_reasoning=False), cfg,
                                 t0s=[KEY - 30])
    kf = keyframe_samples(synth_clips[0], cfg, KEY)
    r = kf[kf.kind == "retro"].drop(columns=["kind", "key_frame"])
    cols = [c for c in full.columns if c in r.columns]
    pd.testing.assert_frame_equal(full[cols].reset_index(drop=True), r[cols].reset_index(drop=True))


def test_online_default_unchanged(synth_clips, cfg):
    c = load_clip(synth_clips[0], cfg["schema"], with_reasoning=False)
    a, _ = build_clip_samples(c, cfg)
    b, _ = build_clip_samples(c, cfg, online=False)
    pd.testing.assert_frame_equal(a, b)


def test_guard_strips_future_and_truncates(synth_clips, cfg):
    ego = SimpleNamespace(trajectory_future=np.ones((50, 3)), x=1.0)
    seen = {}

    def planner(clip, ego_state, key, nav):
        seen.update(n=clip.n_frames, fut=ego_state.trajectory_future, key=key)
        return np.zeros((80, 3))

    out = guarded_provider(planner, cfg["schema"])(str(synth_clips[0]), KEY, ego)
    assert out.shape == (80, 3) and seen == {"n": KEY + 1, "fut": None, "key": KEY}
    assert ego.trajectory_future is not None and strip_future(ego).x == 1.0   # 원본은 그대로
