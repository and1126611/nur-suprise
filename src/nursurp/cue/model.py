"""단서 모델: 다항 로지스틱 회귀 + temperature scaling (설계서 7.2, 7.4)."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from nursurp.cue.calibrate import fit_temperature, nll, softmax_T

INTERACTIONS = [("cue_v0", "cue_yaw_rate_05"), ("cue_v0", "cue_dv_1s")]


def cue_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith("cue_") and df[c].notna().any()]


class CueModel:
    def __init__(self, n_classes: int, C: float = 1.0, winsor=(0.01, 0.99), interactions: bool = False,
                 max_iter: int = 2000, seed: int = 0):
        self.K, self.C, self.winsor = n_classes, C, winsor
        self.interactions, self.max_iter, self.seed = interactions, max_iter, seed
        self.T = 1.0

    # ── 전처리 ──
    def _prep_fit(self, X: pd.DataFrame):
        cols = [c for c in cue_columns(X) if X[c].nunique(dropna=True) > 1]
        self.cols = cols
        Z = X[cols].astype(float)
        self.lo = Z.quantile(self.winsor[0])
        self.hi = Z.quantile(self.winsor[1])
        self.med = Z.median()
        self.na_cols = [c for c in cols if Z[c].isna().any()]

    def _transform(self, X: pd.DataFrame) -> np.ndarray:
        Z = X.reindex(columns=self.cols).astype(float)
        na = Z[self.na_cols].isna().astype(float).add_suffix("_na") if self.na_cols else None
        Z = Z.clip(self.lo, self.hi, axis=1).fillna(self.med)
        if self.interactions:
            for a, b in INTERACTIONS:
                if a in Z and b in Z:
                    Z[f"{a}*{b}"] = Z[a] * Z[b]
        if na is not None:
            Z = pd.concat([Z, na], axis=1)
        return Z.to_numpy()

    # ── 적합 ──
    def _fit_lr(self, A: np.ndarray, y: np.ndarray, C: float):
        lr = LogisticRegression(C=C, max_iter=self.max_iter, solver="lbfgs")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            lr.fit(A, y)
        return lr

    def _logits_full(self, lr, A: np.ndarray) -> np.ndarray:
        """학습에 없던 클래스는 매우 낮은 로짓으로 채워 K열을 맞춘다."""
        z = lr.decision_function(A)
        if z.ndim == 1:  # 2클래스
            z = np.stack([-z / 2, z / 2], 1)
        out = np.full((len(A), self.K), -30.0)
        out[:, lr.classes_.astype(int)] = z
        return out

    def fit(self, X: pd.DataFrame, y: np.ndarray, X_cal: pd.DataFrame, y_cal: np.ndarray,
            C_grid: list[float] | None = None) -> "CueModel":
        y, y_cal = np.asarray(y, int), np.asarray(y_cal, int)
        self._prep_fit(X)
        self.scaler = StandardScaler().fit(self._transform(X))
        A = self.scaler.transform(self._transform(X))
        Ac = self.scaler.transform(self._transform(X_cal))
        self.C_scores = {}
        best = None
        for C in (C_grid or [self.C]):
            lr = self._fit_lr(A, y, C)
            s = nll(softmax_T(self._logits_full(lr, Ac)), y_cal) if len(y_cal) else 0.0
            self.C_scores[C] = s
            if best is None or s < best[0]:
                best = (s, C, lr)
        _, self.C, self.lr = best
        self.T = fit_temperature(self._logits_full(self.lr, Ac), y_cal) if len(y_cal) else 1.0
        return self

    def logits(self, X: pd.DataFrame) -> np.ndarray:
        return self._logits_full(self.lr, self.scaler.transform(self._transform(X)))

    def predict_proba(self, X: pd.DataFrame, apply_T: bool = True) -> np.ndarray:
        return softmax_T(self.logits(X), self.T if apply_T else 1.0)
