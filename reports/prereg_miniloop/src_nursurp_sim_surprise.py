"""폐루프 안의 온라인 Surprise 표시와 변형별 플래너 (설계 2.4, 2.5).

재계획 시각 f 마다 관측 Clip(프레임 ≤ f)으로 eval2 와 같은 두 종류 샘플을 만든다.
  retro: t0 = f − 3초에 예측하고 (t0, f] 의 실제 행동으로 채점 → nll_cue, nll_prior (과거만 씀, 인과적)
  now  : t0 = f, 라벨 없음 → js, p_cue (다중 가설용)
표시 규칙은 eval2(16_eval2.py)와 같다: 학습 fold OOF 점수의 유형별 90% 분위 이상. 무작위 대조는 같은 시각에
같은 유형·같은 수를 now 객체 풀에서 고른다(seed = 클립 토큰|시각|변형|유형). 한 번 표시된 객체는 hold_s 동안 유지.
"""
from __future__ import annotations

import hashlib
import pickle
from contextlib import contextmanager

import numpy as np
import pandas as pd

from nursurp.labels.classes import N_CLASSES

METRIC = {"cue": ("nll_cue", "retro"), "prior": ("nll_prior", "retro"), "js": ("js", "now")}
TYPES = ("vehicle", "pedestrian")

# 변형: (플래너 모드, 표시 종류, 무작위 대조 여부)
VARIANTS = {
    "V0": ("v2:base", "cue", False),          # 기준. 표시는 기록만 (M3 진단용)
    "V1": ("v2:widen_pass", "cue", False),    # eval2 v2_wpass_cue
    "V2": ("v2:widen_pass", "cue", True),     # eval2 v2_rand_wpass_cue
    "V3": ("v2:widen_pass", "js", False),     # 참고: 현재 시점 JS
    "V4": ("v2:widen_pass", "prior", False),  # 참고: 사전확률 항 (eval2 S3)
}


def load_scoring(cfg: dict):
    """(thresholds, deploy models). eval2 와 같은 학습 캐시."""
    from nursurp.planning.flags import oof_scores, thresholds
    from nursurp.utils.cfg import cfg_hash
    from nursurp.utils.cli import stage_keys, stage_path
    keys = stage_keys(cfg)
    thr = thresholds(oof_scores(cfg, keys), cfg["planning"]["flag_quantile"])
    models = pickle.loads(stage_path(cfg, "deploy", cfg_hash(keys["prior"], keys["cue"]), "models.pkl").read_bytes())
    return thr, models


@contextmanager
def cached_map_query():
    """build_clip_samples 가 부를 때마다 만드는 MapQuery 를 같은 지도 객체면 다시 쓴다 (결과 동일, 속도만)."""
    import nursurp.samples as S
    orig = S.MapQuery
    cache: dict = {}

    def mq(m, raster_res):
        k = (id(m), raster_res)
        if k not in cache or cache[k][0] is not m:
            cache[k] = (m, orig(m, raster_res=raster_res))
        return cache[k][1]

    S.MapQuery = mq
    try:
        yield
    finally:
        S.MapQuery = orig


def score_view(view, cfg: dict, f: int, models) -> pd.DataFrame:
    from nursurp.online.keyframe import score_keyframe
    from nursurp.samples import build_clip_samples
    Fu = int(round(cfg["sampling"]["fut_s"] * view.hz))
    with cached_map_query():
        r, _ = build_clip_samples(view, cfg, t0s=[f - Fu])
        n, _ = build_clip_samples(view, cfg, t0s=[f], online=True)
    r["kind"], n["kind"] = "retro", "now"
    df = pd.concat([r, n], ignore_index=True)
    return score_keyframe(df, models) if len(df) else df


def _rng(*parts) -> np.random.Generator:
    return np.random.default_rng(int(hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()[:8], 16))


def raw_flags(sc: pd.DataFrame, thr: dict, kind: str) -> set:
    if sc is None or not len(sc):
        return set()
    metric, k = METRIC[kind]
    h = sc[(sc["kind"] == k) & sc["agent_type"].isin(TYPES)]
    if not len(h):
        return set()
    t = np.array([thr[(at, metric)] for at in h["agent_type"]], float)
    return set(h.loc[h[metric].to_numpy(float) >= t, "track_id"])


def matched_random(sc: pd.DataFrame, flagged: set, token: str, f: int, kind: str) -> set:
    if sc is None or not len(sc):
        return set()
    now = sc[sc["kind"] == "now"]
    out = set()
    for at in TYPES:
        ids = set(now.loc[now["agent_type"] == at, "track_id"])
        n = len(flagged & ids)
        pool = sorted(ids)
        n = min(n, len(pool))
        if n:
            out |= set(_rng(token, f, kind, at).choice(pool, n, replace=False))
    return out


class Hold:
    """표시 유지: 마지막으로 표시된 뒤 hold 프레임 동안 계속 표시."""

    def __init__(self, hold_frames: int):
        self.h, self.until = hold_frames, {}

    def update(self, f: int, ids: set) -> set:
        for t in ids:
            self.until[t] = f + self.h
        return {t for t, u in self.until.items() if u >= f}


class VariantPolicy:
    """rollout 의 policy. 재계획마다 점수 → 표시 → 플래너. flag_log 에 시각별 표시를 남긴다."""

    def __init__(self, variant: str, cfg: dict, thr: dict, models, token: str, params=None, hold_s: float = 2.0):
        from nursurp.planning.predict import WidenParams
        from nursurp.planning.rule_planner import PlannerParams
        self.variant = variant
        self.mode, self.kind, self.rand = VARIANTS[variant]
        self.cfg, self.thr, self.models, self.token = cfg, thr, models, token
        pkw = dict(params or {})
        self.wparams = WidenParams(**pkw.pop("widen", {}))
        self.params = PlannerParams(**pkw)
        hf = int(round(hold_s * 10))
        self.hold_sur, self.hold_rand, self.hold_used = Hold(hf), Hold(hf), Hold(hf)
        self.flag_log: list[dict] = []
        self.diag_log: list[dict] = []

    def __call__(self, view, es, f, nav, statics):
        from nursurp.planning.nps import make_planner
        sc = score_view(view, self.cfg, f, self.models)
        sur = raw_flags(sc, self.thr, self.kind)
        rnd = matched_random(sc, sur, self.token, f, self.kind)
        used_raw = rnd if self.rand else sur
        used = self.hold_used.update(f, used_raw)
        self.flag_log.append({"frame": f, "sur": self.hold_sur.update(f, sur), "rand": self.hold_rand.update(f, rnd),
                              "used": used if self.mode != "v2:base" else set(), "n_sur_raw": len(sur)})
        pcue = {}
        if len(sc):
            now = sc[sc["kind"] == "now"]
            for r in now.itertuples(index=False):
                pcue[r.track_id] = (r.agent_type, [getattr(r, f"p_cue_{c}") for c in range(N_CLASSES[r.agent_type])])
        diag = {}
        flagged = used if self.mode != "v2:base" else set()
        pl = make_planner(self.params, set(flagged), self.mode, diag, (pcue, self.wparams))
        traj = pl(view, es, f, nav, statics)
        self.diag_log.append({"frame": f, **{k: v for k, v in diag.items() if not isinstance(v, (list, dict))}})
        return traj
