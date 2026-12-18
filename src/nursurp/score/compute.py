"""prior/cue 확률 → 샘플 점수 표 (scores)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from nursurp.labels.classes import N_CLASSES
from nursurp.score.divergence import js_divergence
from nursurp.score.quadrant import assign_quadrant


def _P(df: pd.DataFrame, K: int) -> np.ndarray:
    return df[[f"p_{c}" for c in range(K)]].to_numpy(float)


def compute_scores(samples: pd.DataFrame, prior: pd.DataFrame, cue: pd.DataFrame,
                   eps: float = 1e-6) -> pd.DataFrame:
    keep = ["sample_id", "clip_token", "log_name", "location", "scenario_type", "agent_type",
            "track_id", "t0_us", "frame_idx", "label", "speed_var"]
    out = []
    for at, K in N_CLASSES.items():
        s = samples[samples["agent_type"] == at][keep]
        pr = prior[prior["agent_type"] == at].set_index("sample_id")
        cu = cue[cue["agent_type"] == at].set_index("sample_id")
        s = s[s["sample_id"].isin(pr.index) & s["sample_id"].isin(cu.index)].copy()
        if s.empty:
            continue
        Pp, Pc = _P(pr.loc[s["sample_id"]], K), _P(cu.loc[s["sample_id"]], K)
        y = s["label"].to_numpy(int)
        i = np.arange(len(y))
        s["js"] = js_divergence(Pp, Pc, eps)
        s["nll_prior"] = -np.log(np.clip(Pp[i, y], 1e-12, 1))
        s["nll_cue"] = -np.log(np.clip(Pc[i, y], 1e-12, 1))
        s["top_prior"], s["top_cue"] = Pp.argmax(1), Pc.argmax(1)
        s["prior_ok"], s["cue_ok"] = s["top_prior"] == y, s["top_cue"] == y
        s["quadrant"] = assign_quadrant(Pp, Pc, y)
        # 유형 내 백분위 순위 (민감도 분석용)
        s["js_pct"] = s["js"].rank(pct=True)
        out.append(s)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()
